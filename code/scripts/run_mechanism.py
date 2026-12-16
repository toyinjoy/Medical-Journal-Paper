#!/usr/bin/env python3
"""Coverage, progressive replacement and task-difficulty diagnostics
(experiments/protocol/MECHANISM_ADDENDUM.md).

One unit = (task, seed) on the locked split at 30 epochs. The pool, geometry and
Standard / SepAware selections are regenerated with the run seeds and checked
against the saved nested-CV logistic-regression probabilities.

    python code/scripts/run_mechanism.py            # run units
    python code/scripts/run_mechanism.py --analyze  # summaries and tests

Outputs: results/rebuild/mechanism/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import pairwise_distances

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import EPOCHS, TASKS, limit_threads  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, diversity, normalize01, select  # noqa: E402
from sepaware.statistics import holm  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

BASE = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
OUT = BASE / "mechanism"
NESTED_PRED = BASE / "_predictions" / "nested"
STAGE = "locked"
K = 5
FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)


def knn_radius(x: np.ndarray, k: int = K) -> np.ndarray:
    d = pairwise_distances(x)
    np.fill_diagonal(d, np.inf)
    return np.sort(d, axis=1)[:, k - 1]


def coverage_metrics(real: np.ndarray, synth: np.ndarray, r_real: np.ndarray) -> dict[str, float]:
    """k-NN precision/recall (Kynkaanniemi 2019) and density/coverage (Naeem 2020)."""
    d = pairwise_distances(synth, real)                     # synth x real
    inside = d <= r_real[None, :]
    r_synth = knn_radius(synth)
    return {"precision": float(inside.any(axis=1).mean()),
            "recall": float((d <= r_synth[:, None]).any(axis=0).mean()),
            "density": float(inside.sum() / (K * len(synth))),
            "coverage": float((d.min(axis=0) <= r_real).mean())}


def regenerate(task: str, seed_index: int):
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(task, STAGE, manifest)
    features, target, train = split.features, split.target, split.train
    seeds = {name: stable_seed(base, task, STAGE, name, seed_index) for name in ("generator", "classifier")}
    seeds.update({name: stable_seed(base, task, STAGE, name, seed_index, EPOCHS) for name in ("geometry", "selection")})
    n1 = int(train[target].sum()); n0 = len(train) - n1
    pool, info = generate_pool(train, features, target, seeds["generator"], EPOCHS,
                               manifest["study"]["candidate_pool_multiplier"], "legacy")
    geometry = compute_geometry(train, pool, features, split.categorical, target, seeds["geometry"], split.train_groups)
    a_raw = anchor_raw(train, pool, target, split.anchors, split.nominal)
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    index = methods_prefix(pool, target, n0, n1)
    sub = pool.iloc[index].reset_index(drop=True)
    labels = sub[target].to_numpy(int)
    geo = geometry.subset(index); a01 = normalize01(a_raw[index])
    chosen = {m: select(m, sub, labels, {0: n0, 1: n1}, geo, a01, scale, features, seeds["selection"], nominal=split.nominal)
              for m in ("standard", "sepaware")}
    return split, sub, labels, chosen, seeds, scale, base, info


def run_unit(task: str, seed_index: int) -> str:
    limit_threads(1)
    path = OUT / "units" / task / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"{task} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    started = time.time()
    split, sub, labels, chosen, seeds, scale, base, info = regenerate(task, seed_index)
    features, target, train, test = split.features, split.target, split.train, split.test
    mean = train[features].mean().to_numpy(); sd = train[features].std(ddof=0).replace(0, 1).to_numpy()
    z = lambda frame: (frame[features].to_numpy(float) - mean) / sd  # noqa: E731

    # reproduction check against the nested run (same stage and seeds)
    saved = np.load(NESTED_PRED / task / f"{STAGE}_s{seed_index}.npz")
    check = {}

    # 1. coverage of real training positives
    real_pos = z(train[train[target] == 1]); real_all = z(train)
    r_real = knn_radius(real_pos)
    pool_pos = np.flatnonzero(labels == 1)
    sets = {"standard": chosen["standard"][1].chosen, "sepaware": chosen["sepaware"][1].chosen, "pool": pool_pos}
    cov_rows = []
    std_div = diversity(sub, sets["standard"], scale, features, seeds["selection"] + 1, split.nominal)
    for name, ids in sets.items():
        synth = z(sub.iloc[ids])
        dcr = pairwise_distances(synth, real_all).min(axis=1)
        cov_rows.append({"task": task, "seed_index": seed_index, "set": name, "n_synthetic_positive": len(ids),
                         "n_real_positive": len(real_pos), **coverage_metrics(real_pos, synth, r_real),
                         "diversity_ratio": diversity(sub, ids, scale, features, seeds["selection"] + 1, split.nominal) / std_div,
                         "dcr_median": float(np.median(dcr)), "exact_match_fraction": float(np.mean(dcr < 1e-9)),
                         "repair_fraction": chosen["sepaware"][1].repair_fraction if name == "sepaware" else 0.0})

    # 2. progressive replacement (f = 0 and 1 are exactly Standard and SepAware)
    rng = np.random.default_rng(stable_seed(base, task, STAGE, "replacement", seed_index))
    rep_rows = []
    for f in FRACTIONS:
        ids = []
        for label in (0, 1):
            std = chosen["standard"][label].chosen; sep = chosen["sepaware"][label].chosen; q = len(std)
            if f == 0.0:
                ids.append(std)
            elif f == 1.0:
                ids.append(sep)
            else:
                k = int(round(f * q))
                a = rng.choice(sep, k, replace=False)
                ids.append(np.concatenate([a, std[~np.isin(std, a)][: q - k]]))
        training = sub.iloc[np.concatenate(ids)].reset_index(drop=True)
        rows, preds = fit_with_training_threshold(training, test, features, target, seeds["classifier"], 1)
        if f in (0.0, 1.0):
            method = "standard" if f == 0.0 else "sepaware"
            check[method] = float(np.max(np.abs(preds["LogisticRegression__probability"]
                                                - saved[f"{method}__LogisticRegression__probability"])))
        for r in rows:
            rep_rows.append({"task": task, "seed_index": seed_index, "fraction": f, "classifier": r["classifier"],
                             "minority_f1": r["minority_f1"], "macro_f1": r["macro_f1"], "auprc": r["auprc"],
                             "threshold": r["threshold"]})

    # 3. task difficulty (real training data; identical across seeds, stored once)
    if seed_index == 0:
        y = train[target].to_numpy(int)
        d = pairwise_distances(real_all); np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1)[:, :K]
        pos = np.flatnonzero(y == 1)
        overlap = float(np.mean((y[nn[pos]] == 0).sum(axis=1) > K / 2))
        pd.DataFrame([{"task": task, "n_train": len(train), "n_train_positive": int(y.sum()),
                       "prevalence": float(y.mean()), "n_features": len(features),
                       "events_per_feature": float(y.sum() / len(features)),
                       "positive_knn_overlap": overlap}]).to_csv(path / "difficulty.csv", index=False)

    pd.DataFrame(cov_rows).to_csv(path / "coverage.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(path / "replacement.csv", index=False)
    reproduced = all(v < 1e-5 for v in check.values())
    (path / "provenance.json").write_text(json.dumps({"task": task, "seed_index": seed_index, "reproduced": reproduced,
        "lr_max_abs_diff": check, "seconds": time.time() - started, **seeds, **info}, indent=2) + "\n")
    (path / "complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return f"{task} s{seed_index}: reproduced={reproduced} {time.time() - started:.0f}s"


def analyze() -> None:
    warnings.filterwarnings("ignore", module="scipy.stats")
    units = OUT / "units"
    cov = pd.concat([pd.read_csv(p) for p in units.glob("*/s*/coverage.csv")])
    rep = pd.concat([pd.read_csv(p) for p in units.glob("*/s*/replacement.csv")])
    dif = pd.concat([pd.read_csv(p) for p in units.glob("*/s0/difficulty.csv")])
    prov = [json.loads(p.read_text()) for p in units.glob("*/s*/provenance.json")]
    cov_summary = cov.groupby(["task", "set"]).mean(numeric_only=True).drop(columns="seed_index").reset_index()
    rep_summary = rep.groupby(["task", "fraction"])[["minority_f1", "macro_f1", "auprc"]].mean().reset_index()
    tests = []
    for task, g in rep.groupby("task"):
        slopes = []
        for _, pair in g.groupby(["seed_index", "classifier"]):
            pair = pair.sort_values("fraction")
            slopes.append(np.polyfit(pair.fraction, pair.minority_f1, 1)[0])
        slopes = np.array(slopes)
        p = 1.0 if np.allclose(slopes, 0) else wilcoxon(slopes, method="exact").pvalue
        tests.append({"task": task, "mean_slope_minority_f1": slopes.mean(), "positive_slopes": int((slopes > 0).sum()),
                      "n_pairs": len(slopes), "p_wilcoxon": p})
    tests = pd.DataFrame(tests); tests["p_holm"] = holm(tests.p_wilcoxon.values)
    cov_summary.to_csv(OUT / "coverage_summary.csv", index=False)
    rep_summary.to_csv(OUT / "replacement_summary.csv", index=False)
    tests.to_csv(OUT / "replacement_tests.csv", index=False)
    dif.to_csv(OUT / "task_difficulty.csv", index=False)
    pd.set_option("display.width", 250)
    print("reproduced:", sum(p["reproduced"] for p in prov), "/", len(prov))
    print(cov_summary.round(3).to_string()); print(rep_summary.round(3).to_string())
    print(tests.round(4).to_string()); print(dif.round(3).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--analyze", action="store_true")
    args = p.parse_args()
    if args.analyze:
        analyze(); return
    jobs = [(t, s) for t in args.tasks for s in args.seeds]
    OUT.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(run_unit, t, s): (t, s) for t, s in jobs}
    for done, fut in enumerate(as_completed(futures), 1):
        try:
            message = fut.result(); status = "ok"
        except Exception:
            message = traceback.format_exc(); status = "failed"; failures += 1
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "unit": list(map(str, futures[fut])), "status": status,
                  "done": done, "total": len(jobs), "message": message}
        with (OUT / "run_log.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    for process in list(getattr(executor, "_processes", {}).values()):
        process.kill()
    sys.stdout.flush()
    os._exit(1 if failures else 0)


if __name__ == "__main__":
    main()
