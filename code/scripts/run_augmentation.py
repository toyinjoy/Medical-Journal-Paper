#!/usr/bin/env python3
"""Balanced-augmentation analysis (experiments/protocol/AUGMENTATION_ADDENDUM.md).

One unit = (task, stage, generator seed) at the locked 30-epoch budget. The unit
refits the same CTGAN as the TSTR unit (same seed, so the same pool), selects
d = n0 - n1 minority rows (Standard prefix and frozen SepAware), adds them to the
real training rows and scores the held-out real fold with the real-row OOF
threshold. Two generator-free references are run per seed: random oversampling
and balanced class weights. Real-only is the existing TRTR result.

Outputs: results/rebuild/<stage>/augmentation/<task>/s<seed>/scores.csv
Per-record predictions: results/rebuild/_predictions/<stage>/<task>/aug_s<seed>.npz (not committed)

Usage: SEPAWARE_DATA_ROOT=... .venv/bin/python code/scripts/run_augmentation.py --stage dev
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))

from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import fit_augmented_with_real_threshold  # noqa: E402
from sepaware.generate import generate_pool  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

OUT = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
PRED = OUT / "_predictions"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
EPOCHS = 30


def limit_threads(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=threads)


def oversampler(target: str, seed: int):
    """Resample the real minority of the given fitting set up to class balance (inside each inner fold)."""
    def extra(real_part: pd.DataFrame, inner: int) -> pd.DataFrame:
        minority = real_part[real_part[target] == 1]
        deficit = int((real_part[target] == 0).sum() - len(minority))
        rng = np.random.default_rng(seed + inner + 101)
        return minority.iloc[rng.integers(0, len(minority), deficit)]
    return extra


def run_unit(task: str, stage: str, seed_index: int, threads: int) -> str:
    limit_threads(threads)
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    path = OUT / stage / "augmentation" / task / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"AUG {task} {stage} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    split = load_split(task, stage, manifest)
    features, target, train, test = split.features, split.target, split.train, split.test
    gseed = stable_seed(base, task, stage, "generator", seed_index)
    cseed = stable_seed(base, task, stage, "classifier", seed_index)
    geo_seed = stable_seed(base, task, stage, "geometry", seed_index, EPOCHS)
    sel_seed = stable_seed(base, task, stage, "selection", seed_index, EPOCHS)
    n1 = int(train[target].sum()); n0 = len(train) - n1; deficit = n0 - n1

    pool, info = generate_pool(train, features, target, gseed, EPOCHS, manifest["study"]["candidate_pool_multiplier"], "legacy")
    geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a01 = normalize01(anchor_raw(train, pool, target, split.anchors, split.nominal))
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    labels = pool[target].to_numpy(int)

    conditions = {}
    selection_rows = []
    for variant in ("standard", "sepaware"):
        chosen = select(variant, pool, labels, {1: deficit}, geometry, a01, scale, features, sel_seed, nominal=split.nominal)[1]
        rows = pool.iloc[chosen.chosen].reset_index(drop=True)
        conditions[f"aug_{variant}"] = dict(extra=lambda part, inner, rows=rows: rows)
        selection_rows.append({"variant": variant, "quota": deficit, "pool_size": int((labels == 1).sum()),
                               "repair_fraction": chosen.repair_fraction,
                               "diversity_ratio": chosen.diversity / chosen.standard_diversity if chosen.standard_diversity else 1.0,
                               "exact_duplicate_fraction": float(rows[features].duplicated().mean())})
    conditions["aug_oversample"] = dict(extra=oversampler(target, cseed))
    conditions["class_weight"] = dict(balanced=True)

    out, arrays = [], {"y_test": test[target].to_numpy(np.int8)}
    for name, kwargs in conditions.items():
        t0 = time.time()
        metric_rows, preds = fit_augmented_with_real_threshold(train, test, features, target, cseed, threads, **kwargs)
        for r in metric_rows:
            out.append({"task": task, "stage": stage, "epochs": EPOCHS, "seed_index": seed_index,
                        "generator_seed": gseed, "classifier_seed": cseed, "method": name, "n_train_real": len(train),
                        "n_added": deficit if name.startswith("aug") else 0, "n_test": len(test),
                        "seconds": time.time() - t0, **r})
        arrays.update({f"{name}__{k}": v for k, v in preds.items()})

    pd.DataFrame(out).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(path / "selection.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({"task": task, "stage": stage, "seed_index": seed_index,
        "classifier_seed": cseed, "geometry_seed": geo_seed, "selection_seed": sel_seed, "deficit": deficit,
        "train_n": len(train), "train_positives": n1, **info}, indent=2) + "\n")
    pred_dir = PRED / stage / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"aug_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete", "rows": len(out)}) + "\n")
    return f"AUG {task} {stage} s{seed_index}: {len(out)} rows"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["dev", "locked"], required=True)
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--seeds", type=int)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    study = load_manifest(MANIFEST)["study"]
    seeds = args.seeds or study["generator_seeds"]
    threads = study["threads_per_worker"]
    jobs = [(t, args.stage, s) for t in args.tasks for s in range(seeds)]
    log = OUT / args.stage / "augmentation" / "run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(run_unit, t, st, s, threads): (t, st, s) for t, st, s in jobs}
        for fut in as_completed(futures):
            t, st, s = futures[fut]
            try:
                message = fut.result(); status = "ok"
            except Exception:
                message = traceback.format_exc(); status = "failed"; failures += 1
            record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": t, "stage": st, "seed_index": s,
                      "status": status, "message": message}
            with log.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    if failures:
        raise SystemExit(f"{failures} job(s) failed; see {log}")


if __name__ == "__main__":
    main()
