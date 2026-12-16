#!/usr/bin/env python3
"""Nested cross-validation runner (experiments/protocol/NESTED_CV_PROTOCOL.md).

One unit = (task, stage, generator seed) at 30 epochs, where stage is an outer
split (train on four folds, test on the fifth) or an inner split (train on three
folds, test on a fourth, outer fold held out). Each unit fits CTGAN once, takes
the methods-sized pool, and evaluates Standard and every candidate SepAware
configuration with the synthetic-only threshold policy. Seeds, pools and
geometry follow run_pipeline.py exactly, so stages `locked` and `dev` reproduce
the November rebuild for the variants they share.

Outputs: results/rebuild/nested/units/<task>/<stage>/s<seed>/scores.csv
Per-record predictions (not committed): results/rebuild/_predictions/nested/<task>/<stage>_s<seed>.npz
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
from sepaware.evaluation import fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, load_split, nested_stage, stable_seed  # noqa: E402

OUT = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild")) / "nested"
PRED = OUT.parent / "_predictions" / "nested"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
EPOCHS = 30
CANDIDATES = ["sepaware", "sepaware_no_repair", "pareto_rs", "separability_only", "sepaware_minority",
              "separability_minority"]
METHODS = ["standard"] + CANDIDATES


def all_stages() -> list[str]:
    stages = []
    for k in ALL_FOLDS:
        stages.append(nested_stage(k))
        stages += [nested_stage(k, j) for j in ALL_FOLDS if j != k]
    return stages


def limit_threads(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=threads)


def run_unit(task: str, stage: str, seed_index: int, threads: int) -> str:
    limit_threads(threads)
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    path = OUT / "units" / task / stage / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"{task} {stage} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    split = load_split(task, stage, manifest)
    features, target, train, test = split.features, split.target, split.train, split.test
    gseed = stable_seed(base, task, stage, "generator", seed_index)
    cseed = stable_seed(base, task, stage, "classifier", seed_index)
    geo_seed = stable_seed(base, task, stage, "geometry", seed_index, EPOCHS)
    sel_seed = stable_seed(base, task, stage, "selection", seed_index, EPOCHS)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    quotas = {0: n0, 1: n1}

    pool, info = generate_pool(train, features, target, gseed, EPOCHS, manifest["study"]["candidate_pool_multiplier"], "legacy")
    geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a_raw = anchor_raw(train, pool, target, split.anchors, split.nominal)
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    index = methods_prefix(pool, target, n0, n1)
    sub = pool.iloc[index].reset_index(drop=True)
    labels = sub[target].to_numpy(int)
    geo = geometry.subset(index); a01 = normalize01(a_raw[index])

    rows, selection_rows, cache = [], [], {}
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_row_ids": split.test_ids, "test_groups": split.test_groups}
    for method in METHODS:
        chosen = select(method, sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
        ids = np.concatenate([chosen[label].chosen for label in (0, 1)])
        for label in (0, 1):
            c = chosen[label]
            selection_rows.append({"method": method, "label": label, "quota": quotas[label],
                                   "repair_fraction": c.repair_fraction,
                                   "diversity_ratio": c.diversity / c.standard_diversity if c.standard_diversity else 1.0,
                                   "standard_overlap": float(np.isin(c.chosen, c.standard).mean())})
        key = np.sort(ids).tobytes()
        if key not in cache:
            cache[key] = fit_with_training_threshold(sub.iloc[ids].reset_index(drop=True), test, features, target, cseed, threads)
        metric_rows, preds = cache[key]
        for r in metric_rows:
            rows.append({"task": task, "stage": stage, "seed_index": seed_index, "generator_seed": gseed,
                         "classifier_seed": cseed, "method": method, "n_train": len(train), "n_test": len(test), **r})
        arrays.update({f"{method}__{k}": v for k, v in preds.items()})

    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(path / "selection.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({"task": task, "stage": stage, "seed_index": seed_index,
        "classifier_seed": cseed, "geometry_seed": geo_seed, "selection_seed": sel_seed, "train_n": len(train),
        "test_n": len(test), "train_positives": n1, **info}, indent=2) + "\n")
    pred_dir = PRED / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{stage}_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete", "rows": len(rows)}) + "\n")
    return f"{task} {stage} s{seed_index}: {len(rows)} rows, fit {info['fit_seconds']:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--stages", nargs="*")
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    study = load_manifest(MANIFEST)["study"]
    stages = args.stages or all_stages()
    weight = {"kidney_mortality": 4, "vigitel_smoking": 4, "vigitel_obesity": 4, "covid_mortality": 1}
    jobs = sorted(((t, st, s) for t in args.tasks for st in stages for s in range(study["generator_seeds"])),
                  key=lambda j: -weight.get(j[0], 4))
    log = OUT / "run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(run_unit, t, st, s, study["threads_per_worker"]): (t, st, s) for t, st, s in jobs}
    for done, fut in enumerate(as_completed(futures), 1):
        t, st, s = futures[fut]
        try:
            message = fut.result(); status = "ok"
        except Exception:
            message = traceback.format_exc(); status = "failed"; failures += 1
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": t, "stage": st, "seed_index": s,
                  "status": status, "done": done, "total": len(jobs), "message": message}
        with log.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
    for process in list(getattr(executor, "_processes", {}).values()):
        process.kill()
    sys.stdout.flush()
    os._exit(1 if failures else 0)  # worker teardown can hang after CatBoost/torch; all results are on disk


if __name__ == "__main__":
    main()
