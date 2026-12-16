#!/usr/bin/env python3
"""Label-free check that this package reproduces the 2026-10-19 locked pipeline.

Re-runs Standard CTGAN and threshold-aware SepAware with the original seeds,
original (legacy) pool sizing and two threads, then compares against the
saved artifacts of the original run:
  * the CTGAN candidate pool (pool.parquet), value for value;
  * the training-only thresholds and the binary/probability predictions on the
    locked test *features*.
No locked outcome is read: ``y_test`` in the old archive is never loaded.

Usage:
  SEPAWARE_DATA_ROOT=... SEPAWARE_LEGACY_ROOT=<parent workspace> \
    PYTHONPATH=code/src .venv/bin/python code/scripts/verify_legacy_equivalence.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import CLASSIFIERS, fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

OLD_NAME = {"vigitel_obesity": "vigitel", "covid_mortality": "covid", "vigitel_smoking": "vigitel_smoking",
            "kidney_mortality": "kidney_mortality"}
OLD_SEED_BASE = 20261006
OUT = ROOT / "results" / "rebuild" / "legacy_equivalence"


def check(task: str, seed_index: int, legacy_root: str) -> dict:
    os.environ["OMP_NUM_THREADS"] = "2"
    import torch
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(2); threadpool_limits(limits=2)
    old = OLD_NAME[task]
    artifact = Path(legacy_root) / "experiments/sepaware_mechanism_architecture_study_20261019/locked_threshold_aware_confirmation/artifacts" / old / f"seed_{seed_index}"
    partitions = pd.read_csv(Path(legacy_root) / "experiments/sepaware_improvement_study/macro_f1_locked_study_20261006/artifacts" / f"{old}_partitions.csv")
    split = load_split(task, "locked", load_manifest(MANIFEST), types="frozen")  # legacy run predates the smoking type correction
    f, t, train, test = split.features, split.target, split.train, split.test
    result = {"task": task, "seed_index": seed_index,
              "train_ids_match": bool(np.array_equal(split.train_ids, partitions.row_id[partitions.partition.isin(["screen", "confirmation"])].to_numpy())),
              "group_hashes_match": bool(np.array_equal(split.train_groups.astype(np.uint64), partitions.feature_group.to_numpy(np.uint64)[split.train_ids]))}
    gseed = stable_seed(OLD_SEED_BASE, old, "locked_threshold_aware", "generator", seed_index)
    cseed = stable_seed(OLD_SEED_BASE, old, "locked_threshold_aware", "classifier", seed_index)
    geo_seed = stable_seed(OLD_SEED_BASE, old, "locked_geometry", seed_index)
    pool, _ = generate_pool(train, f, t, gseed, 30, 5, "legacy")
    old_pool = pd.read_parquet(artifact / "pool.parquet")
    result["pool_shape_match"] = pool.shape == old_pool.shape
    old_target = [c for c in old_pool.columns if c not in f][0]  # obesity target was renamed in the old snapshot
    result["pool_max_abs_diff"] = float(np.max(np.abs(pool[f + [t]].to_numpy(float) - old_pool[f + [old_target]].to_numpy(float)))) if result["pool_shape_match"] else None
    geometry = compute_geometry(train, pool, f, split.categorical, t, geo_seed, split.train_groups)
    a01 = normalize01(anchor_raw(train, pool, t, split.anchors, split.nominal))
    scale = train[f].std(ddof=0).replace(0, 1).to_numpy()
    labels = pool[t].to_numpy(int); n1 = int(train[t].sum()); quotas = {0: len(train) - n1, 1: n1}
    with np.load(artifact / "locked_predictions.npz") as archive:
        old_arrays = {k: archive[k] for k in archive.files if k != "y_test"}
    for variant, old_method in (("standard", "standard_ctgan"), ("sepaware", "threshold_aware_sepaware")):
        sel_seed = stable_seed(OLD_SEED_BASE, old, "locked_selection", seed_index, old_method)
        chosen = select(variant, pool, labels, quotas, geometry, a01, scale, f, sel_seed, nominal=split.nominal)
        idx = np.concatenate([chosen[0].chosen, chosen[1].chosen])
        rows, preds = fit_with_training_threshold(pool.iloc[idx].reset_index(drop=True), test, f, t, cseed, threads=2)
        for row, name in zip(rows, CLASSIFIERS):
            new_p = preds[f"{name}__probability"].astype(float); old_p = old_arrays[f"{old_method}__{name}__probability"]
            result[f"{variant}__{name}__threshold_match"] = bool(np.isclose(row["threshold"], float(old_arrays[f"{old_method}__{name}__threshold"][0])))
            result[f"{variant}__{name}__prediction_agreement"] = float(np.mean(preds[f"{name}__prediction"] == old_arrays[f"{old_method}__{name}__prediction"]))
            result[f"{variant}__{name}__probability_max_abs_diff"] = float(np.max(np.abs(new_p - old_p)))
        result[f"{variant}__repair_fraction"] = [chosen[0].repair_fraction, chosen[1].repair_fraction]
    return result


def main():
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=4); args = p.parse_args()
    legacy_root = os.environ.get("SEPAWARE_LEGACY_ROOT")
    if not legacy_root:
        raise SystemExit("Set SEPAWARE_LEGACY_ROOT to the parent research workspace containing experiments/.")
    jobs = [(t, s) for t in OLD_NAME for s in range(3)]
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(check, *zip(*jobs), [legacy_root] * len(jobs)))
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(results)
    frame.to_csv(OUT / "legacy_equivalence.csv", index=False)
    print(frame.T.to_string())


if __name__ == "__main__":
    main()
