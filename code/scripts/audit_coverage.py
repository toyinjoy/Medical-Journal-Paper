#!/usr/bin/env python3
"""Which real positives gain or lose coverage under SepAware (review item 15).

For every task and generator seed on the locked split (CTGAN 30 epochs) the candidate pool and the
Standard / SepAware selections are regenerated with the run seeds through the mechanism code path
(``run_mechanism.regenerate``), and the saved per-seed coverage values in
results/rebuild/mechanism/units/<task>/s<seed>/coverage.csv are reproduced first.

Coverage definition (identical to run_mechanism.coverage_metrics, Naeem et al. 2020):
- predictor space: every predictor z-scored with the real training-partition mean and population SD
  (ddof=0; SD 0 replaced by 1); binary/categorical codes are treated as numbers; missing values are
  training-median imputed (study.preprocess). This is not the mixed block distance used by selection.
- distance: Euclidean, sklearn.metrics.pairwise_distances (dot-product formula, clipped at 0).
- radius of a real training positive: distance to its k-th (k = 5) nearest *other* real training
  positive (self excluded by an infinite diagonal; exact duplicate profiles count as neighbours, so the
  radius is ~0 when a profile occurs >= 6 times among positives).
- a real positive is covered if at least one selected synthetic positive lies within its radius,
  ties inclusive (distance <= radius).

Held-out real positives (fold-0 test positives, standardized with the same training mean/SD):
- primary radius ("train_reference"): distance to the k-th nearest real *training* positive (k = 5),
  i.e. the neighbourhood is defined in the same reference set and with the same k as for training
  positives; the synthetic sets are the same quota-sized Standard and SepAware selections.
- secondary radius ("heldout_internal"): Naeem coverage computed entirely within the held-out
  positives (k-th nearest other held-out positive); reported for completeness, unstable for COVID-19.

Also reported per real positive: k-NN recall membership (Kynkaanniemi et al. 2019): the positive lies
within the k-NN radius of some selected synthetic positive, radius computed among the synthetic set.

Outputs (results/rebuild/audit/):
    coverage_records.csv          one row per task x seed x real positive (train and held-out)
    coverage_random_subsets.csv   coverage of 1,000 random quota-sized subsets of the pool
    coverage_verification.csv     regenerated vs saved precision/recall/density/coverage
    coverage_counts.csv           both / Standard only / SepAware only / neither with bootstrap CIs
    coverage_profiles.csv         predictor means of training positives by gain/loss category

    python code/scripts/audit_coverage.py            # regenerate (12 CTGAN fits) and analyze
    python code/scripts/audit_coverage.py --analyze  # analysis only, from coverage_records.csv
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import binomtest
from sklearn.metrics import pairwise_distances

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_mechanism import K, coverage_metrics, knn_radius, regenerate  # noqa: E402
from run_nested import TASKS, limit_threads  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.study import MANIFEST, load_split  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
MECH = ROOT / "results" / "rebuild" / "mechanism"
SEEDS = (0, 1, 2)
RANDOM_SUBSETS = 1000
BOOT = 5000
CATS = ("both", "standard_only", "sepaware_only", "neither")


def kth_to_reference(x: np.ndarray, ref: np.ndarray, k: int = K) -> np.ndarray:
    return np.sort(pairwise_distances(x, ref), axis=1)[:, k - 1]


def recall_flags(real: np.ndarray, synth: np.ndarray) -> np.ndarray:
    d = pairwise_distances(synth, real)
    return (d <= knn_radius(synth)[:, None]).any(axis=0)


def unit(task: str, seed_index: int):
    limit_threads(1)
    split, sub, labels, chosen, seeds, scale, base, info = regenerate(task, seed_index)
    features, target, train, test = split.features, split.target, split.train, split.test
    mean = train[features].mean().to_numpy(); sd = train[features].std(ddof=0).replace(0, 1).to_numpy()
    z = lambda frame: (frame[features].to_numpy(float) - mean) / sd  # noqa: E731
    tr_mask = train[target].to_numpy(int) == 1; te_mask = test[target].to_numpy(int) == 1
    real_tr = z(train[tr_mask]); real_te = z(test[te_mask])
    ids = {"standard": chosen["standard"][1].chosen, "sepaware": chosen["sepaware"][1].chosen,
           "pool": np.flatnonzero(labels == 1)}
    synth = {m: z(sub.iloc[i]) for m, i in ids.items()}
    r_tr = knn_radius(real_tr)
    r_te = kth_to_reference(real_te, real_tr)
    r_te_int = knn_radius(real_te) if len(real_te) > K else np.full(len(real_te), np.nan)

    # 1. reproduce the saved mechanism coverage (same function, same inputs)
    ver = []
    saved = pd.read_csv(MECH / "units" / task / f"s{seed_index}" / "coverage.csv").set_index("set")
    for m in ("standard", "sepaware", "pool"):
        got = coverage_metrics(real_tr, synth[m], r_tr)
        for metric, v in got.items():
            ver.append({"task": task, "seed_index": seed_index, "set": m, "metric": metric, "regenerated": v,
                        "saved": float(saved.loc[m, metric]), "abs_diff": abs(v - float(saved.loc[m, metric]))})

    # 2. per-record flags
    rows = []
    for part, real, rad, rad_int, row_ids, groups in (
            ("train", real_tr, r_tr, None, split.train_ids[tr_mask], split.train_groups[tr_mask]),
            ("heldout", real_te, r_te, r_te_int, split.test_ids[te_mask], split.test_groups[te_mask])):
        rec = {"task": task, "seed_index": seed_index, "part": part, "row_id": row_ids,
               "group": np.char.add("g", groups.astype(str)), "radius": rad}
        for m in ("standard", "sepaware", "pool"):
            d = pairwise_distances(real, synth[m]).min(axis=1)
            rec[f"dmin_{m}"] = d
            rec[f"cov_{m}"] = d <= rad
            # sensitivity: exact (cdist) distances for both radius and nearest synthetic neighbour
            if part == "train":
                de = cdist(real, real); np.fill_diagonal(de, np.inf); rad_e = np.sort(de, axis=1)[:, K - 1]
            else:
                rad_e = np.sort(cdist(real, real_tr), axis=1)[:, K - 1]
            rec[f"cov_exact_{m}"] = cdist(real, synth[m]).min(axis=1) <= rad_e
            if rad_int is not None:
                rec[f"covint_{m}"] = d <= rad_int
        for m in ("standard", "sepaware"):
            rec[f"rec_{m}"] = recall_flags(real, synth[m])
        if rad_int is not None:
            rec["radius_internal"] = rad_int
        rows.append(pd.DataFrame(rec))
    records = pd.concat(rows, ignore_index=True)

    # 3. coverage of random quota-sized subsets of the same pool (the pool holds 5x the quota)
    rng = np.random.default_rng(1_000_003 + 97 * seed_index + TASKS.index(task))
    q = len(ids["standard"]); n_pool = len(ids["pool"])
    rand = []
    d_tr = pairwise_distances(real_tr, synth["pool"]) <= r_tr[:, None]
    d_te = pairwise_distances(real_te, synth["pool"]) <= r_te[:, None]
    pos_in_pool = {m: np.searchsorted(ids["pool"], ids[m]) for m in ("standard", "sepaware")}
    vals = {"train": [], "heldout": []}
    for _ in range(RANDOM_SUBSETS):
        s = rng.choice(n_pool, q, replace=False)
        vals["train"].append(d_tr[:, s].any(axis=1).mean()); vals["heldout"].append(d_te[:, s].any(axis=1).mean())
    for part, inside in (("train", d_tr), ("heldout", d_te)):
        v = np.array(vals[part])
        obs = {m: inside[:, pos_in_pool[m]].any(axis=1).mean() for m in pos_in_pool}
        rand.append({"task": task, "seed_index": seed_index, "part": part, "quota": q, "pool_size": n_pool,
                     "random_mean": v.mean(), "random_sd": v.std(ddof=1), "random_q025": np.quantile(v, 0.025),
                     "random_q975": np.quantile(v, 0.975), "random_min": v.min(), "random_max": v.max(),
                     "standard": obs["standard"], "sepaware": obs["sepaware"], "pool": inside.any(axis=1).mean(),
                     "standard_percentile": float(np.mean(v <= obs["standard"])),
                     "sepaware_percentile": float(np.mean(v <= obs["sepaware"])),
                     "sepaware_exceeds_all_random": bool(obs["sepaware"] > v.max())})
    return ver, records, rand


# ----------------------------------------------------------------------------- analysis

def boot_index(groups: np.ndarray, rng, by_group: bool) -> list[np.ndarray]:
    n = len(groups)
    if not by_group:
        return [rng.integers(0, n, n) for _ in range(BOOT)]
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    out = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(members), len(members))
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def quantities(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """a = Standard flags, b = SepAware flags (arrays of shape seeds x positives or positives)."""
    return {"cov_standard": a.mean(), "cov_sepaware": b.mean(), "diff": b.mean() - a.mean(),
            "frac_standard_only": (a & ~b).mean(), "frac_sepaware_only": (~a & b).mean()}


def ci_block(a: np.ndarray, b: np.ndarray, groups: np.ndarray, seed: int) -> dict[str, float]:
    """Percentile CIs; a, b have shape (seeds, positives) and the same positives are resampled across seeds."""
    out = {}
    for label, by_group in (("pos", False), ("grp", True)):
        rng = np.random.default_rng(seed)
        draws = {k: [] for k in quantities(a, b)}
        for idx in boot_index(groups, rng, by_group):
            for k, v in quantities(a[:, idx], b[:, idx]).items():
                draws[k].append(v)
        for k, v in draws.items():
            out[f"{k}_lo_{label}"] = float(np.quantile(v, 0.025)); out[f"{k}_hi_{label}"] = float(np.quantile(v, 0.975))
    return out


def counts_table(rec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    defs = [("coverage", "cov"), ("coverage_exact_distance", "cov_exact"), ("recall_membership", "rec"),
            ("coverage_heldout_internal", "covint")]
    for (task, part), g in rec.groupby(["task", "part"], sort=False):
        for d_name, pre in defs:
            if f"{pre}_standard" not in g or g[f"{pre}_standard"].isna().all():
                continue
            if pre == "covint" and part == "train":
                continue
            piv = {m: g.pivot(index="row_id", columns="seed_index", values=f"{pre}_{m}").astype(bool)
                   for m in ("standard", "sepaware")}
            groups = g[g.seed_index == 0].set_index("row_id").loc[piv["standard"].index, "group"].to_numpy()
            a_all = piv["standard"][list(SEEDS)].to_numpy().T; b_all = piv["sepaware"][list(SEEDS)].to_numpy().T
            pool = g.pivot(index="row_id", columns="seed_index", values="cov_pool").astype(bool) if pre == "cov" else None
            seed_ci = 20261210 + 7 * TASKS.index(task) + (0 if part == "train" else 1)
            for s in list(SEEDS) + ["mean"]:
                if s == "mean":
                    a, b = a_all, b_all
                else:
                    a, b = a_all[[s]], b_all[[s]]
                n = a.shape[1]
                both = (a & b).sum(axis=1).mean(); so = (a & ~b).sum(axis=1).mean()
                po = (~a & b).sum(axis=1).mean(); ne = (~a & ~b).sum(axis=1).mean()
                row = {"task": task, "part": part, "definition": d_name, "seed_index": s, "n_positive": n,
                       "n_profile_groups": len(np.unique(groups)),
                       "both": both, "standard_only": so, "sepaware_only": po, "neither": ne,
                       "frac_both": both / n, "frac_standard_only": so / n, "frac_sepaware_only": po / n,
                       "frac_neither": ne / n}
                row.update(quantities(a, b))
                if pool is not None:
                    row["cov_pool"] = pool[list(SEEDS)].to_numpy().T[[s] if s != "mean" else slice(None)].mean()
                if s != "mean":
                    disc = int(so + po)
                    row["mcnemar_exact_p"] = binomtest(int(po), disc, 0.5).pvalue if disc else 1.0
                row.update(ci_block(a, b, groups, seed_ci))
                rows.append(row)
    return pd.DataFrame(rows)


def profiles(rec: pd.DataFrame) -> pd.DataFrame:
    """Raw predictor means of training positives by how often (of 3 seeds) they were Standard-only / SepAware-only."""
    manifest = load_manifest(MANIFEST)
    out = []
    for task, g in rec[rec.part == "train"].groupby("task", sort=False):
        split = load_split(task, "locked", manifest)
        feats = split.features
        x = pd.DataFrame(split.train[feats].to_numpy(), columns=feats); x["row_id"] = split.train_ids
        x = x.set_index("row_id")
        piv = g.assign(so=g.cov_standard & ~g.cov_sepaware, po=~g.cov_standard & g.cov_sepaware,
                       bo=g.cov_standard & g.cov_sepaware, ne=~g.cov_standard & ~g.cov_sepaware)
        agg = piv.groupby("row_id")[["so", "po", "bo", "ne"]].sum()
        cat = np.select([agg["so"] >= 2, agg["po"] >= 2, agg["bo"] >= 2, agg["ne"] >= 2], ["lost(std-only>=2 seeds)",
                        "gained(sep-only>=2 seeds)", "both>=2 seeds", "neither>=2 seeds"], "mixed")
        x = x.loc[agg.index]; x["category"] = cat
        sd = x[feats].std(ddof=0).replace(0, 1)
        allmean = x[feats].mean()
        for c, sub in x.groupby("category"):
            r = {"task": task, "category": c, "n": len(sub)}
            r.update({f: sub[f].mean() for f in feats})
            smd = ((sub[feats].mean() - allmean) / sd).abs().sort_values(ascending=False)
            r["top_smd_vs_all_positives"] = "; ".join(f"{f}:{(sub[f].mean() - allmean[f]) / sd[f]:+.2f}"
                                                      for f in smd.index[:4])
            out.append(r)
    return pd.DataFrame(out)


def analyze() -> None:
    rec = pd.read_csv(OUT / "coverage_records.csv")
    for c in [c for c in rec if c.startswith(("cov_", "covint_", "rec_"))]:
        rec[c] = rec[c].map({True: True, False: False, "True": True, "False": False})
    ver = pd.read_csv(OUT / "coverage_verification.csv")
    summ = pd.read_csv(MECH / "coverage_summary.csv")
    means = ver.groupby(["task", "set", "metric"]).regenerated.mean().reset_index()
    means["saved_summary"] = [float(summ[(summ.task == t) & (summ.set == s)][m].iloc[0])
                              for t, s, m in zip(means.task, means.set, means.metric)]
    print("max |regenerated - saved| per seed:", ver.abs_diff.max())
    print("max |seed mean - coverage_summary|:", (means.regenerated - means.saved_summary).abs().max())
    table = counts_table(rec)
    table.to_csv(OUT / "coverage_counts.csv", index=False)
    profiles(rec).to_csv(OUT / "coverage_profiles.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    cols = ["task", "part", "seed_index", "n_positive", "both", "standard_only", "sepaware_only", "neither",
            "cov_pool", "diff", "diff_lo_pos", "diff_hi_pos", "diff_lo_grp", "diff_hi_grp", "mcnemar_exact_p"]
    t = table[table.definition == "coverage"].copy()
    t["diff"] = t.frac_sepaware_only - t.frac_standard_only
    print(t[cols].round(3).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.analyze:
        jobs = [(t, s) for t in TASKS for s in SEEDS]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(unit, *zip(*jobs)))
        pd.DataFrame([r for v, _, _ in results for r in v]).to_csv(OUT / "coverage_verification.csv", index=False)
        pd.concat([r for _, r, _ in results], ignore_index=True).to_csv(OUT / "coverage_records.csv", index=False)
        pd.DataFrame([r for _, _, v in results for r in v]).to_csv(OUT / "coverage_random_subsets.csv", index=False)
    analyze()


if __name__ == "__main__":
    main()
