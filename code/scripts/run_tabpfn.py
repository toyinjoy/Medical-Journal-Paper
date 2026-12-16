#!/usr/bin/env python3
"""TabPFN sensitivity analysis (experiments/protocol/TABPFN_ADDENDUM.md).

One unit = (task, outer stage, generator seed). It regenerates the nested-CV
pool, geometry and selection with the same seeds and one thread, checks
reproduction by refitting logistic regression on the Standard and SepAware
training sets and comparing with the saved nested-CV predictions, then fits
TabPFN with the synthetic-only threshold rule. `--trtr` instead fits TabPFN on
the real training rows of the locked split.

Outputs: results/rebuild/tabpfn/units/<task>/<stage>/s<seed>/{scores.csv,provenance.json}
Per-record predictions (not committed): results/rebuild/_predictions/tabpfn/<task>/<stage>_s<seed>.npz
"""
from __future__ import annotations

import argparse
import hashlib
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
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import EPOCHS, TASKS, limit_threads  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import TABPFN_WEIGHTS, fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, load_split, nested_stage, stable_seed  # noqa: E402

BASE = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
OUT = BASE / "tabpfn"
PRED = BASE / "_predictions" / "tabpfn"
NESTED_PRED = BASE / "_predictions" / "nested"
METHODS = ["standard", "sepaware"]
STAGES = [nested_stage(k) for k in ALL_FOLDS]


def weights_sha() -> str:
    path = os.environ.get("SEPAWARE_TABPFN_WEIGHTS", str(TABPFN_WEIGHTS))
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_trtr(task: str, threads: int) -> str:
    limit_threads(threads)
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    path = OUT / "trtr" / task
    if (path / "complete.json").exists():
        return f"{task} trtr: resumed"
    path.mkdir(parents=True, exist_ok=True)
    split = load_split(task, "locked", manifest)
    cseed = stable_seed(base, task, "locked", "classifier", 0)
    rows, arrays = fit_with_training_threshold(split.train, split.test, split.features, split.target, cseed, threads,
                                               classifiers=("TabPFN",))
    pd.DataFrame([{"task": task, "stage": "locked", "condition": "trtr", **r} for r in rows]).to_csv(path / "scores.csv", index=False)
    (path / "complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return f"{task} trtr: minority-F1 {rows[0]['minority_f1']:.3f}"


def run_unit(task: str, stage: str, seed_index: int, threads: int) -> str:
    limit_threads(1)  # generation and selection exactly as in the nested run
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    path = OUT / "units" / task / stage / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"{task} {stage} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    started = time.time()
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
    saved = np.load(NESTED_PRED / task / f"{stage}_s{seed_index}.npz")

    rows, check = [], {}
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_row_ids": split.test_ids, "test_groups": split.test_groups}
    for method in METHODS:
        chosen = select(method, sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
        training = sub.iloc[np.concatenate([chosen[label].chosen for label in (0, 1)])].reset_index(drop=True)
        _, lr = fit_with_training_threshold(training, test, features, target, cseed, 1, classifiers=("LogisticRegression",))
        reference = saved[f"{method}__LogisticRegression__probability"]
        check[method] = float(np.max(np.abs(lr["LogisticRegression__probability"] - reference)))
        limit_threads(threads)
        metric_rows, preds = fit_with_training_threshold(training, test, features, target, cseed, threads,
                                                         classifiers=("TabPFN",))
        limit_threads(1)
        for r in metric_rows:
            rows.append({"task": task, "stage": stage, "seed_index": seed_index, "method": method,
                         "n_train": len(train), "n_test": len(test), "lr_max_abs_diff": check[method], **r})
        arrays.update({f"{method}__{k}": v for k, v in preds.items()})

    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({"task": task, "stage": stage, "seed_index": seed_index,
        "classifier_seed": cseed, "reproduced": all(v < 1e-5 for v in check.values()), "lr_max_abs_diff": check,
        "tabpfn_weights_sha256": weights_sha(), "seconds": time.time() - started, **info}, indent=2) + "\n")
    pred_dir = PRED / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{stage}_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return f"{task} {stage} s{seed_index}: reproduced={all(v < 1e-5 for v in check.values())} {time.time() - started:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--stages", nargs="*", default=STAGES)
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--trtr", action="store_true")
    args = p.parse_args()
    weight = {"kidney_mortality": 4, "vigitel_smoking": 4, "vigitel_obesity": 4, "covid_mortality": 1}
    if args.trtr:
        jobs = [(run_trtr, (t, args.threads)) for t in args.tasks]
    else:
        units = sorted(((t, st, s) for t in args.tasks for st in args.stages for s in args.seeds), key=lambda j: -weight[j[0]])
        jobs = [(run_unit, (t, st, s, args.threads)) for t, st, s in units]
    log = OUT / "run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(fn, *a): a for fn, a in jobs}
    for done, fut in enumerate(as_completed(futures), 1):
        try:
            message = fut.result(); status = "ok"
        except Exception:
            message = traceback.format_exc(); status = "failed"; failures += 1
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "unit": list(map(str, futures[fut][:3])),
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
