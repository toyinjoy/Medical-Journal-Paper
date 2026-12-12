#!/usr/bin/env python3
"""TabDDPM class-conditional candidate pools for Experiment 3
(experiments/protocol/REVIEW_EXPERIMENTS_ADDENDUM.md).

Two steps, in two environments:

    # main venv: write the locked training partitions as plain arrays
    .venv/bin/python code/scripts/run_review_ddpm_generate.py --export
    # separate venv with synthcity 0.2.12 / torch 2.2.2: fit TabDDPM and sample pools
    .venv-ddpm/bin/python code/scripts/run_review_ddpm_generate.py --workers 4

One unit = (task, budget in optimizer steps, generator seed). The pool has 5 x quota rows per
class, sampled with the label as the condition, decoded by the plugin's encoder and
post-processed like the CTGAN pools (clip numerical values to the training range, round binary
fields, shuffle each class with the fixed permutation seed + label + 17).

Outputs (git-ignored): results/rebuild/_pools/review_ddpm/<task>/b<steps>_s<seed>.npz and .json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
POOLS = ROOT / "results" / "rebuild" / "_pools" / "review_ddpm"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
BUDGETS = [500, 2000, 8000, 30000]
SEEDS = [0, 1, 2]
STAGE = "locked"
MULTIPLIER = 5
BATCH = 1024
SEED_BASE = 20261124  # manifest study.seed_base (checked in --export)


def stable_seed(base: int, *parts) -> int:  # identical to sepaware.study.stable_seed (no heavy imports here)
    value = "|".join(map(str, (base,) + parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little") % (2**31 - 1)


def export() -> None:
    sys.path.insert(0, str(ROOT / "code" / "src"))
    from sepaware.config import load_manifest
    from sepaware.study import MANIFEST, load_split, stable_seed as reference
    manifest = load_manifest(MANIFEST)
    assert manifest["study"]["seed_base"] == SEED_BASE and reference(SEED_BASE, "x", 1) == stable_seed(SEED_BASE, "x", 1)
    (POOLS / "inputs").mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        s = load_split(task, STAGE, manifest)
        np.savez(POOLS / "inputs" / f"{task}.npz", x=s.train[s.features].to_numpy(float),
                 y=s.train[s.target].to_numpy(int), features=np.array(s.features), target=np.array(s.target))
        print(task, s.train.shape)


def run_unit(task: str, steps: int, seed_index: int) -> str:
    out = POOLS / task / f"b{steps}_s{seed_index}"
    if out.with_suffix(".json").exists():
        return f"{task} b{steps} s{seed_index}: resumed"
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings
    warnings.filterwarnings("ignore")
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    from synthcity.plugins import Plugins
    from synthcity.plugins.core.dataloader import GenericDataLoader
    from synthcity.utils.reproducibility import enable_reproducible_results

    d = np.load(POOLS / "inputs" / f"{task}.npz")
    features = [str(c) for c in d["features"]]; target = str(d["target"])
    train = pd.DataFrame(d["x"], columns=features); train[target] = d["y"]
    n1 = int(train[target].sum()); n0 = len(train) - n1
    epochs = math.ceil(steps / math.ceil(len(train) / BATCH))
    seed = stable_seed(SEED_BASE, task, STAGE, "ddpm_generator", seed_index, steps)
    enable_reproducible_results(seed)
    workspace = POOLS / "workspace" / f"{task}_b{steps}_s{seed_index}"
    plugin = Plugins().get("ddpm", is_classification=True, n_iter=epochs, batch_size=BATCH, random_state=seed,
                           workspace=workspace)
    started = time.time()
    plugin.fit(GenericDataLoader(train, target_column=target))
    fit_seconds = time.time() - started
    started = time.time()
    pieces = []
    for label, rows in ((0, MULTIPLIER * n0), (1, MULTIPLIER * n1)):
        torch.manual_seed(seed + label); np.random.seed(seed + label)
        raw = plugin.model.generate(rows, cond=np.full(rows, label, dtype=int))
        raw = plugin.encoder.inverse_transform(raw)
        raw = raw[features].copy()
        for col in features:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(train[col].median())
            if set(train[col].unique()).issubset({0, 1}):
                raw[col] = raw[col].round().clip(0, 1)
            else:
                raw[col] = raw[col].clip(train[col].min(), train[col].max())
        raw[target] = label
        raw = raw.iloc[np.random.default_rng(seed + label + 17).permutation(len(raw))]
        pieces.append(raw[features + [target]])
    pool = pd.concat(pieces, ignore_index=True)
    sample_seconds = time.time() - started
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), x=pool[features].to_numpy(float), y=pool[target].to_numpy(int))
    history = getattr(plugin, "loss_history", None)
    if isinstance(history, pd.DataFrame) and len(history):
        losses = history.select_dtypes("number").iloc[:, -1].tolist()
    else:
        losses = list(history) if history is not None else []
    info = {"task": task, "steps": steps, "epochs": epochs, "seed_index": seed_index, "generator_seed": seed,
            "fit_seconds": fit_seconds, "sample_seconds": sample_seconds, "quota_n0": n0, "quota_n1": n1,
            "pool_n0": int((pool[target] == 0).sum()), "pool_n1": int((pool[target] == 1).sum()),
            "final_loss": float(losses[-1]) if losses else None, "num_timesteps": getattr(plugin.model, "num_timesteps", None),
            "torch": torch.__version__}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    return f"{task} b{steps} s{seed_index}: fit {fit_seconds:.0f}s sample {sample_seconds:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--budgets", nargs="*", type=int, default=BUDGETS)
    p.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if args.export:
        return export()
    # longest units first
    jobs = sorted(((t, b, s) for t in args.tasks for b in args.budgets for s in args.seeds),
                  key=lambda j: (-j[1], j[0] == "covid_mortality"))
    log = POOLS / "generate_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(run_unit, *j): j for j in jobs}
    for done, fut in enumerate(as_completed(futures), 1):
        try:
            message = fut.result(); status = "ok"
        except Exception:
            message = traceback.format_exc(); status = "failed"; failures += 1
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "unit": list(map(str, futures[fut])), "status": status,
                  "done": done, "total": len(jobs), "message": message}
        with log.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    for process in list(getattr(executor, "_processes", {}).values()):
        process.kill()
    sys.stdout.flush()
    os._exit(1 if failures else 0)


if __name__ == "__main__":
    main()
