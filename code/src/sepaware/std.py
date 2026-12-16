"""SimpleTableDiffusion (STD): the BRACIS 2025 build (v1) and an improved, class-conditional version (v2).

Protocol: experiments/protocol/STD_V2_PROTOCOL.md.

v1 reproduces the non-private TableDiffusion build (Truda 2023; github.com/gianlucatruda/TableDiffusion,
``table_diffusion.py``) in the form the BRACIS paper describes: quantile-transformed numerical columns,
one-hot categorical columns, a dense-skip MLP with GroupNorm (dims 128, 128) that receives no time step,
T = 5 additive noise levels beta_t = (1 - cos(pi t / T)) / 2 + 0.1, x0 prediction with a softmax per one-hot
block, loss = MSE (numerical) + KL to the one-hot target (sum over blocks / number of categories), and the
sampler that applies the network T times to Gaussian noise. Two corrections: the categorical block index
(an off-by-block bug in the reference code) and the label, which v1 generates as one more categorical column
of the same record (the BRACIS notebook attached real labels to synthetic rows by position). Records are
kept per class by rejection until the class quota is filled.

v2 changes (each a standard diffusion component, chosen before any run):
  * a Markov Gaussian forward process with the cosine alpha-bar schedule (Nichol & Dhariwal 2021), T = 50;
  * a sinusoidal time-step embedding, so the network knows the noise level;
  * label conditioning with classifier-free guidance (label dropout 0.1; guidance weight w), so each class
    is sampled directly at its quota;
  * x0 parameterisation: MSE on numerical columns and cross-entropy (= KL to the one-hot target) on each
    categorical block, every column weighted equally;
  * ancestral sampling with posterior noise; categories drawn from the predicted distribution (not argmax);
  * quantile transform to a normal (not uniform) distribution, matching the Gaussian noise;
  * a residual MLP (width 256, depth 3, LayerNorm, SiLU), AdamW with cosine learning-rate decay and an
    exponential moving average (0.999) of the weights for sampling.
The guidance weight and the training length are tuned on inner folds only (protocol section 3).

Everything here is deterministic given the seed on CPU. Nothing reads held-out data.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

# Generator-internal column types for vigitel_smoking (the request's list, restricted to the manifest features).
STD_NUMERICAL = {"vigitel_smoking": ["SANEAMENTO", "SOCIO_ECON", "q6", "adultos", "freq", "q8_anos"]}


@dataclass(frozen=True)
class STDConfig:
    version: str                  # "v1" | "v2"
    steps: int                    # diffusion steps T
    train_steps: int              # optimizer steps
    guidance: float = 1.0         # v2 classifier-free guidance weight (1 = plain conditional)
    batch: int = 256
    lr: float = 1e-3
    width: int = 256
    depth: int = 3
    label_dropout: float = 0.1
    ema: float = 0.999

    @property
    def tag(self) -> str:
        if self.version == "v1":
            return f"v1_T{self.steps}_n{self.train_steps}"
        return f"v2_T{self.steps}_n{self.train_steps}_w{self.guidance:g}"


V1 = STDConfig("v1", steps=5, train_steps=1500, batch=1024, lr=5e-3, width=128, depth=2, label_dropout=0.0, ema=0.0)
V2_GRID = tuple(STDConfig("v2", steps=50, train_steps=n, guidance=w) for n in (2000, 6000) for w in (1.0, 2.0, 3.0))


# --------------------------------------------------------------------------- encoding

class Encoder:
    """Numerical: quantile transform; categorical: one-hot over the training levels."""

    def __init__(self, numerical: list[str], categorical: list[str], output: str, seed: int):
        self.numerical, self.categorical, self.output, self.seed = numerical, categorical, output, seed

    def fit(self, frame: pd.DataFrame) -> "Encoder":
        from sklearn.preprocessing import QuantileTransformer
        self.qt = None
        if self.numerical:
            x = frame[self.numerical].to_numpy(float)
            self.qt = QuantileTransformer(n_quantiles=min(1000, len(frame)), output_distribution=self.output,
                                          random_state=self.seed).fit(x)
            self.lo, self.hi = x.min(axis=0), x.max(axis=0)
            self.integer = np.all(np.isclose(x, np.round(x)), axis=0)
        self.levels = [np.unique(frame[c].to_numpy(float)) for c in self.categorical]
        self.sizes = [len(v) for v in self.levels]
        self.n_num = len(self.numerical)
        self.dim = self.n_num + sum(self.sizes)
        starts = np.cumsum([self.n_num] + self.sizes)
        self.blocks = [(int(a), int(b)) for a, b in zip(starts[:-1], starts[1:])]
        return self

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.n_num:
            parts.append(self.qt.transform(frame[self.numerical].to_numpy(float)))
        for c, levels in zip(self.categorical, self.levels):
            idx = np.searchsorted(levels, frame[c].to_numpy(float))
            parts.append(np.eye(len(levels))[idx])
        return np.hstack(parts).astype(np.float32)

    def decode(self, num: np.ndarray, cat_index: list[np.ndarray]) -> pd.DataFrame:
        out = {}
        if self.n_num:
            values = self.qt.inverse_transform(np.asarray(num, float))
            values = np.clip(values, self.lo, self.hi)
            values[:, self.integer] = np.round(values[:, self.integer])
            out.update({c: values[:, i] for i, c in enumerate(self.numerical)})
        for c, levels, idx in zip(self.categorical, self.levels, cat_index):
            out[c] = levels[idx]
        return pd.DataFrame(out)


# --------------------------------------------------------------------------- networks

def _torch():
    import torch
    return torch


def build_v1_net(dim: int, dims=(128, 128)):
    """TableDiffusion Generator: dense-skip residual blocks Linear -> GroupNorm(1) -> ReLU, concatenated."""
    torch = _torch(); nn = torch.nn

    class Residual(nn.Module):
        def __init__(self, i, o):
            super().__init__(); self.fc = nn.Linear(i, o); self.gn = nn.GroupNorm(1, o); self.relu = nn.ReLU()

        def forward(self, x):
            return torch.cat([self.relu(self.gn(self.fc(x))), x], dim=1)

    layers, d = [], dim
    for h in dims:
        layers.append(Residual(d, h)); d += h
    layers.append(nn.Linear(d, dim))
    return nn.Sequential(*layers)


def build_v2_net(dim: int, width: int, depth: int):
    torch = _torch(); nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(width); self.fc1 = nn.Linear(width, width); self.fc2 = nn.Linear(width, width)
            self.emb = nn.Linear(width, width); self.act = nn.SiLU()

        def forward(self, h, e):
            return h + self.fc2(self.act(self.fc1(self.act(self.norm(h))) + self.emb(e)))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(dim, width)
            self.time = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
            self.label = nn.Embedding(3, width)          # 0, 1, 2 = null (classifier-free guidance)
            self.blocks = nn.ModuleList(Block() for _ in range(depth))
            self.out = nn.Sequential(nn.LayerNorm(width), nn.SiLU(), nn.Linear(width, dim))

        def forward(self, x, t, y):
            half = 64
            freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
            ang = t.float()[:, None] * freqs[None]
            e = self.time(torch.cat([ang.sin(), ang.cos()], dim=1)) + self.label(y)
            h = self.inp(x)
            for b in self.blocks:
                h = b(h, e)
            return self.out(h)

    return Net()


# --------------------------------------------------------------------------- v1 (BRACIS / TableDiffusion)

def v1_beta(t: int, T: int) -> float:
    return (1 - np.cos(np.pi * t / T)) / 2 + 0.1


def _v1_softmax_blocks(out, enc: Encoder):
    torch = _torch()
    parts = [out[:, :enc.n_num]] + [torch.softmax(out[:, a:b], dim=1) for a, b in enc.blocks]
    return torch.cat(parts, dim=1)


def fit_v1(x: np.ndarray, enc: Encoder, cfg: STDConfig, seed: int, log: list):
    torch = _torch()
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = build_v1_net(enc.dim)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, betas=(0.5, 0.999))
    data = torch.from_numpy(x); total_categories = sum(enc.sizes)
    for step in range(cfg.train_steps):
        batch = data[rng.integers(0, len(data), min(cfg.batch, len(data)))]
        loss = 0.0
        for t in range(cfg.steps):
            noised = batch + torch.randn_like(batch) * math.sqrt(v1_beta(t, cfg.steps))
            pred = _v1_softmax_blocks(net(noised), enc)
            mse = torch.mean((pred[:, :enc.n_num] - batch[:, :enc.n_num]) ** 2) if enc.n_num else 0.0
            kl = sum(torch.nn.functional.kl_div(torch.log(pred[:, a:b] + 1e-12), batch[:, a:b], reduction="batchmean")
                     for a, b in enc.blocks) / total_categories
            loss = loss + mse + kl
        loss = loss / cfg.steps
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 500 == 0 or step == cfg.train_steps - 1:
            log.append({"step": step, "loss": float(loss)})
    return net


def sample_v1(net, enc: Encoder, n: int, cfg: STDConfig, seed: int) -> tuple[np.ndarray, list[np.ndarray]]:
    torch = _torch()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        s = torch.randn(n, enc.dim, generator=g)
        for _ in range(cfg.steps):
            s = _v1_softmax_blocks(net(s), enc)
    s = s.numpy()
    return s[:, :enc.n_num], [s[:, a:b].argmax(axis=1) for a, b in enc.blocks]


# --------------------------------------------------------------------------- v2

def cosine_schedule(T: int, s: float = 0.008):
    f = np.cos(((np.arange(T + 1) / T) + s) / (1 + s) * np.pi / 2) ** 2
    abar = f / f[0]
    betas = np.clip(1 - abar[1:] / abar[:-1], 1e-8, 0.999)
    alphas = 1 - betas
    abar = np.cumprod(alphas)                       # abar[t-1] for t = 1..T
    abar_prev = np.r_[1.0, abar[:-1]]
    return {"betas": betas, "alphas": alphas, "abar": abar, "abar_prev": abar_prev,
            "coef_x0": betas * np.sqrt(abar_prev) / (1 - abar), "coef_xt": (1 - abar_prev) * np.sqrt(alphas) / (1 - abar),
            "post_var": betas * (1 - abar_prev) / (1 - abar)}


def _v2_loss(out, x0, enc: Encoder):
    torch = _torch(); F = torch.nn.functional
    terms = []
    if enc.n_num:
        terms.append(((out[:, :enc.n_num] - x0[:, :enc.n_num]) ** 2).mean(dim=0).sum())
    for a, b in enc.blocks:
        terms.append(F.cross_entropy(out[:, a:b], x0[:, a:b].argmax(dim=1)))
    return sum(terms) / (enc.n_num + len(enc.blocks))


def fit_v2(x: np.ndarray, y: np.ndarray, enc: Encoder, cfg: STDConfig, seed: int, log: list):
    torch = _torch()
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    sched = cosine_schedule(cfg.steps)
    sqrt_ab = torch.tensor(np.sqrt(sched["abar"]), dtype=torch.float32)
    sqrt_1m = torch.tensor(np.sqrt(1 - sched["abar"]), dtype=torch.float32)
    net = build_v2_net(enc.dim, cfg.width, cfg.depth)
    ema = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    lr_at = lambda k: cfg.lr * 0.5 * (1 + math.cos(math.pi * k / cfg.train_steps))  # noqa: E731
    data = torch.from_numpy(x); labels = torch.from_numpy(y.astype(np.int64))
    for step in range(cfg.train_steps):
        idx = torch.from_numpy(rng.integers(0, len(data), min(cfg.batch, len(data))))
        x0, lab = data[idx], labels[idx].clone()
        lab[torch.from_numpy(rng.random(len(idx)) < cfg.label_dropout)] = 2
        t = torch.from_numpy(rng.integers(1, cfg.steps + 1, len(idx)))
        noise = torch.randn_like(x0)
        xt = sqrt_ab[t - 1, None] * x0 + sqrt_1m[t - 1, None] * noise
        loss = _v2_loss(net(xt, t, lab), x0, enc)
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()):
                pe.mul_(cfg.ema).add_(pn, alpha=1 - cfg.ema)
        if step % 500 == 0 or step == cfg.train_steps - 1:
            log.append({"step": step, "loss": float(loss)})
    return ema.eval()


def sample_v2(net, enc: Encoder, label: int, n: int, cfg: STDConfig, seed: int) -> tuple[np.ndarray, list[np.ndarray]]:
    torch = _torch()
    sched = cosine_schedule(cfg.steps)
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    nums, cats = [], [[] for _ in enc.blocks]
    for start in range(0, n, 4096):
        m = min(4096, n - start)
        x = torch.randn(m, enc.dim, generator=g)
        cond = torch.full((m,), label, dtype=torch.long); null = torch.full((m,), 2, dtype=torch.long)
        with torch.no_grad():
            for t in range(cfg.steps, 0, -1):
                tt = torch.full((m,), t, dtype=torch.long)
                out = net(x, tt, cond)
                if cfg.guidance != 1.0:
                    out_u = net(x, tt, null)
                    out = out_u + cfg.guidance * (out - out_u)
                num = out[:, :enc.n_num].clamp(-6, 6)
                probs = [torch.softmax(out[:, a:b], dim=1) for a, b in enc.blocks]
                if t == 1:
                    break
                x0_hat = torch.cat([num] + probs, dim=1)
                k = t - 1
                mean = float(sched["coef_x0"][k]) * x0_hat + float(sched["coef_xt"][k]) * x
                x = mean + math.sqrt(float(sched["post_var"][k])) * torch.randn(m, enc.dim, generator=g)
        nums.append(num.numpy())
        for j, p in enumerate(probs):
            p = p.numpy().astype(float); p /= p.sum(axis=1, keepdims=True)
            u = rng.random((m, 1))
            cats[j].append(np.minimum((p.cumsum(axis=1) < u).sum(axis=1), p.shape[1] - 1))
    return np.vstack(nums), [np.concatenate(c) for c in cats]


# --------------------------------------------------------------------------- pool

def std_pool(train: pd.DataFrame, features: list[str], target: str, numerical: list[str], cfg: STDConfig, seed: int,
             multiplier: int = 5, max_draws: int = 2_000_000) -> tuple[pd.DataFrame, dict]:
    """Fit STD on the training partition and return a shuffled class-conditional pool of
    ``multiplier`` x the class quota per class (the methods-sized pool), plus run information.

    Raises RuntimeError if v1 cannot fill a class quota within ``max_draws`` generated records.
    """
    torch = _torch()
    num = [f for f in features if f in numerical]
    cat = [f for f in features if f not in numerical]
    n1 = int(train[target].sum()); n0 = len(train) - n1
    want = {0: multiplier * n0, 1: multiplier * n1}
    log: list = []
    started = time.time()
    if cfg.version == "v1":
        enc = Encoder(num, cat + [target], "uniform", seed).fit(train)
        net = fit_v1(enc.encode(train), enc, cfg, seed, log)
    else:
        enc = Encoder(num, cat, "normal", seed).fit(train)
        net = fit_v2(enc.encode(train), train[target].to_numpy(int), enc, cfg, seed, log)
    fit_seconds = time.time() - started
    started = time.time()
    pieces, drawn = [], 0
    if cfg.version == "v1":
        kept = {0: [], 1: []}; have = {0: 0, 1: 0}; batch = 0
        while min(have[c] - want[c] for c in (0, 1)) < 0:
            if drawn >= max_draws:
                raise RuntimeError(f"v1 filled {have} of {want} after {drawn} draws")
            numv, cats = sample_v1(net, enc, 20000, cfg, seed + 1000 + batch); batch += 1; drawn += 20000
            frame = enc.decode(numv, cats)
            for c in (0, 1):
                part = frame[frame[target] == c]
                kept[c].append(part); have[c] += len(part)
        for c in (0, 1):
            pieces.append(pd.concat(kept[c], ignore_index=True).iloc[:want[c]])
    else:
        for c in (0, 1):
            numv, cats = sample_v2(net, enc, c, want[c], cfg, seed + 1000 + c)
            frame = enc.decode(numv, cats); frame[target] = c
            pieces.append(frame); drawn += want[c]
    for c, frame in enumerate(pieces):   # fixed permutation: any prefix is a random subsample (Standard)
        pieces[c] = frame.iloc[np.random.default_rng(seed + c + 17).permutation(len(frame))][features + [target]]
    pool = pd.concat(pieces, ignore_index=True)
    pool[target] = pool[target].astype(int)
    info = {"config": asdict(cfg), "config_tag": cfg.tag, "generator_seed": seed, "fit_seconds": fit_seconds,
            "sample_seconds": time.time() - started, "records_drawn": drawn, "quota_n0": n0, "quota_n1": n1,
            "pool_n0": int((pool[target] == 0).sum()), "pool_n1": int((pool[target] == 1).sum()),
            "numerical_columns": num, "loss_log": log, "torch": torch.__version__}
    return pool, info
