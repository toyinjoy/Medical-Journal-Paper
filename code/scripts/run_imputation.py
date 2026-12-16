#!/usr/bin/env python3
"""Missing-indicator sensitivity analysis (experiments/protocol/IMPUTATION_ADDENDUM.md).

One unit = (task, seed) on the locked split at 30 epochs, with a binary missing
indicator added for every predictor that has missing values in the task.

    python code/scripts/run_imputation.py            # run units
    python code/scripts/run_imputation.py --analyze  # comparison with median-only

Outputs: results/rebuild/imputation/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import EPOCHS, limit_threads  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.data import load_task  # noqa: E402
from sepaware.evaluation import CLASSIFIERS, fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, prediction_swap_test  # noqa: E402
from sepaware.study import MANIFEST, data_root, load_split, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "imputation"
PRED = {"vigitel_obesity": ROOT / "results" / "rebuild" / "_predictions" / "nested",
        "brfss_obesity": ROOT / "results" / "brfss" / "_predictions" / "nested",
        "brfss_smoking": ROOT / "results" / "brfss" / "_predictions" / "nested"}
TASKS = list(PRED)
STAGE = "locked"
SEEDS = (0, 1, 2)


def with_indicators(task: str, manifest: dict):
    split = load_split(task, STAGE, manifest)
    frame = load_task(task, manifest["tasks"][task], data_root())
    flag = frame[split.features].isna().to_numpy()[split.train_ids]
    missing = [c for i, c in enumerate(split.features) if 0 < flag[:, i].sum() < len(flag)]  # varies in training
    train, test = split.train.copy(), split.test.copy()
    names = []
    for c in missing:
        name = f"{c}__missing"; names.append(name)
        train[name] = frame[c].isna().to_numpy(int)[split.train_ids]
        test[name] = frame[c].isna().to_numpy(int)[split.test_ids]
    return replace(split, features=split.features + names, categorical=split.categorical + names,
                   anchors=split.anchors + names, train=train, test=test), missing


def run_unit(task: str, seed_index: int) -> str:
    limit_threads(1)
    path = OUT / "units" / task / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"{task} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split, missing = with_indicators(task, manifest)
    features, target, train, test = split.features, split.target, split.train, split.test
    seeds = {n: stable_seed(base, task, STAGE, n, seed_index) for n in ("generator", "classifier")}
    seeds.update({n: stable_seed(base, task, STAGE, n, seed_index, EPOCHS) for n in ("geometry", "selection")})
    n1 = int(train[target].sum()); n0 = len(train) - n1
    pool, _ = generate_pool(train, features, target, seeds["generator"], EPOCHS,
                            manifest["study"]["candidate_pool_multiplier"], "legacy")
    geometry = compute_geometry(train, pool, features, split.categorical, target, seeds["geometry"], split.train_groups)
    a_raw = anchor_raw(train, pool, target, split.anchors, split.nominal)
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    index = methods_prefix(pool, target, n0, n1)
    sub = pool.iloc[index].reset_index(drop=True); labels = sub[target].to_numpy(int)
    geo = geometry.subset(index); a01 = normalize01(a_raw[index])
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_groups": split.test_groups}
    for m in ("standard", "sepaware"):
        chosen = select(m, sub, labels, {0: n0, 1: n1}, geo, a01, scale, features, seeds["selection"], nominal=split.nominal)
        ids = np.concatenate([chosen[label].chosen for label in (0, 1)])
        training = sub.iloc[ids].reset_index(drop=True)
        _, preds = fit_with_training_threshold(training, test, features, target, seeds["classifier"], 1)
        arrays.update({f"{m}__{k}": v for k, v in preds.items()})
    np.savez_compressed(path / "predictions.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"task": task, "seed": seed_index, "indicators": missing,
                                                    "seconds": round(time.time() - started, 1)}, indent=2))
    return f"{task} s{seed_index}: done in {time.time() - started:.0f}s ({len(missing)} indicators)"


def analyze() -> None:
    rows = []
    for t_index, task in enumerate(TASKS):
        for variant in ("median_only", "missing_indicator"):
            files = [np.load(PRED[task] / task / f"{STAGE}_s{s}.npz") if variant == "median_only"
                     else np.load(OUT / "units" / task / f"s{s}" / "predictions.npz") for s in SEEDS]
            y = files[0]["y_test"].astype(int); g = files[0]["test_groups"]
            assert all(np.array_equal(f["y_test"].astype(int), y) for f in files)
            std = [f[f"standard__{c}__prediction"].astype(int) for f in files for c in CLASSIFIERS]
            sep = [f[f"sepaware__{c}__prediction"].astype(int) for f in files for c in CLASSIFIERS]
            seed = 20261201 + 10 * t_index + (variant == "missing_indicator")
            diff, p = prediction_swap_test(y, std, sep, permutations=10000, seed=seed)
            lo, hi = group_bootstrap(y, std, sep, g, replicates=5000, seed=seed)
            mac = np.mean([f1_score(y, b, average="macro") - f1_score(y, a, average="macro") for a, b in zip(std, sep)])
            rows.append({"task": task, "variant": variant,
                         "standard_minority_f1": np.mean([f1_score(y, a, zero_division=0) for a in std]),
                         "sepaware_minority_f1": np.mean([f1_score(y, b, zero_division=0) for b in sep]),
                         "difference_minority_f1": diff, "ci_low": lo, "ci_high": hi, "p_swap": p,
                         "wins": int(sum(f1_score(y, b, zero_division=0) > f1_score(y, a, zero_division=0)
                                         for a, b in zip(std, sep))),
                         "difference_macro_f1": mac})
    out = pd.DataFrame(rows)
    for v in out.variant.unique():
        out.loc[out.variant == v, "p_holm"] = holm(out.loc[out.variant == v, "p_swap"].values)
    out.to_csv(OUT / "imputation_comparison.csv", index=False)
    print(out.round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--analyze", action="store_true"); ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.analyze:
        return analyze()
    OUT.mkdir(parents=True, exist_ok=True)
    units = [(t, s) for t in TASKS for s in SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        for fut in as_completed([pool.submit(run_unit, t, s) for t, s in units]):
            print(fut.result(), flush=True)
    analyze()


if __name__ == "__main__":
    main()
