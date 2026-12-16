#!/usr/bin/env python3
"""Vigitel smoking variable-type correction: paired rerun (experiments/protocol/SMOKING_TYPES_ADDENDUM.md).

Marcos review item 18. The smoking manifest listed SANEAMENTO, SOCIO_ECON (continuous
indices) and q6 (age) as categorical, so the prototype distance compared them by
mismatch, and profile compatibility A and the diversity repair treated multi-level
nominal codes (civil, ...) as numbers. The corrected types are now the manifest
default; the frozen types stay reproducible with load_split(types="frozen").

One unit = (vigitel_smoking, nested stage, generator seed) at 30 epochs, exactly as
run_nested.py: same seeds, same CTGAN pool. The pool is generated once and the
selector runs twice on it, once with the frozen types and once with the corrected
types, so every frozen/corrected difference is paired on identical candidates.
Standard CTGAN does not depend on types and is evaluated once.

Prediction keys in the per-unit npz:
  standard__<clf>__{prediction,probability}
  <method>__<clf>__...            corrected types (manifest default)
  frozen__<method>__<clf>__...    frozen types (should reproduce results/rebuild/_predictions/nested)
  sel__{corrected,frozen}__<method>__<label>   selected pool row ids

Outputs: results/rebuild/smoking_types/units/vigitel_smoking/<stage>/s<seed>/{scores,selection,provenance}.csv/json
Per-record predictions (not committed): results/rebuild/_predictions/smoking_types/vigitel_smoking/<stage>_s<seed>.npz

Run (Mac, data present):
  SEPAWARE_DATA_ROOT=... python code/scripts/run_smoking_types.py --workers 6
then python code/scripts/analyze_smoking_types.py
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
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

BASE = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
OUT = BASE / "smoking_types"
PRED = BASE / "_predictions" / "smoking_types"
TASK = "vigitel_smoking"
EPOCHS = 30
CANDIDATES = ["sepaware", "sepaware_no_repair", "pareto_rs", "separability_only", "sepaware_minority",
              "separability_minority"]          # = run_nested.CANDIDATES
TYPES = {"corrected": "current", "frozen": "frozen"}


def all_stages() -> list[str]:
    from run_nested import all_stages as nested_stages
    return nested_stages()


def limit_threads(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    try:
        import torch
        torch.set_num_threads(threads)
    except ImportError:
        pass
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=threads)


def run_unit(stage: str, seed_index: int, threads: int) -> str:
    limit_threads(threads)
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    path = OUT / "units" / TASK / stage / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"{stage} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    splits = {name: load_split(TASK, stage, manifest, types=mode) for name, mode in TYPES.items()}
    ref = splits["corrected"]
    for other in splits.values():   # the type revision must not change the data, partition or imputation
        if not (np.array_equal(other.train_ids, ref.train_ids) and other.train.equals(ref.train)
                and other.test.equals(ref.test)):
            raise RuntimeError(f"{stage}: frozen and corrected splits differ")
    features, target, train, test = ref.features, ref.target, ref.train, ref.test
    # Seeds identical to run_nested.py, so the pool and the frozen selection reproduce the nested run.
    gseed = stable_seed(base, TASK, stage, "generator", seed_index)
    cseed = stable_seed(base, TASK, stage, "classifier", seed_index)
    geo_seed = stable_seed(base, TASK, stage, "geometry", seed_index, EPOCHS)
    sel_seed = stable_seed(base, TASK, stage, "selection", seed_index, EPOCHS)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    quotas = {0: n0, 1: n1}

    pool, info = generate_pool(train, features, target, gseed, EPOCHS, manifest["study"]["candidate_pool_multiplier"], "legacy")
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    index = methods_prefix(pool, target, n0, n1)
    sub = pool.iloc[index].reset_index(drop=True)
    labels = sub[target].to_numpy(int)

    rows, selection_rows, cache = [], [], {}
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_row_ids": ref.test_ids, "test_groups": ref.test_groups}
    chosen_sets = {}
    for name, split in splits.items():
        geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
        a_raw = anchor_raw(train, pool, target, split.anchors, split.nominal)
        geo = geometry.subset(index); a01 = normalize01(a_raw[index])
        methods = (["standard"] if name == "corrected" else []) + CANDIDATES
        for method in methods:
            chosen = select(method, sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
            key_name = method if (name == "corrected" or method == "standard") else f"frozen__{method}"
            chosen_sets[(name, method)] = chosen
            for label in (0, 1):
                c = chosen[label]
                arrays[f"sel__{name}__{method}__{label}"] = np.sort(c.chosen).astype(np.int32)
                selection_rows.append({"types": name, "method": method, "label": label, "quota": quotas[label],
                                       "nominal": ";".join(split.nominal), "repair_fraction": c.repair_fraction,
                                       "diversity_ratio": c.diversity / c.standard_diversity if c.standard_diversity else 1.0,
                                       "standard_overlap": float(np.isin(c.chosen, c.standard).mean())})
            ids = np.concatenate([chosen[label].chosen for label in (0, 1)])
            key = np.sort(ids).tobytes()
            if key not in cache:
                cache[key] = fit_with_training_threshold(sub.iloc[ids].reset_index(drop=True), test, features, target, cseed, threads)
            metric_rows, preds = cache[key]
            for r in metric_rows:
                rows.append({"task": TASK, "stage": stage, "seed_index": seed_index, "generator_seed": gseed,
                             "classifier_seed": cseed, "types": name, "method": method, "n_train": len(train),
                             "n_test": len(test), **r})
            arrays.update({f"{key_name}__{k}": v for k, v in preds.items()})
    # paired change in the selected sets (same pool, same quota)
    for method in CANDIDATES:
        for label in (0, 1):
            a = chosen_sets[("frozen", method)][label].chosen; b = chosen_sets[("corrected", method)][label].chosen
            inter = len(np.intersect1d(a, b))
            selection_rows.append({"types": "frozen_vs_corrected", "method": method, "label": label,
                                   "quota": quotas[label], "jaccard": inter / len(np.union1d(a, b)),
                                   "shared_fraction": inter / quotas[label]})

    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(path / "selection.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({"task": TASK, "stage": stage, "seed_index": seed_index,
        "classifier_seed": cseed, "geometry_seed": geo_seed, "selection_seed": sel_seed, "train_n": len(train),
        "test_n": len(test), "train_positives": n1, "categorical": {k: s.categorical for k, s in splits.items()},
        "nominal": {k: s.nominal for k, s in splits.items()},
        "training_levels": {f: {"distinct": int(train[f].nunique()), "min": float(train[f].min()),
                                "max": float(train[f].max())} for f in features}, **info}, indent=2) + "\n")
    pred_dir = PRED / TASK; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{stage}_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete", "rows": len(rows)}) + "\n")
    return f"{stage} s{seed_index}: {len(rows)} rows, nominal={splits['corrected'].nominal}, fit {info['fit_seconds']:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stages", nargs="*")
    p.add_argument("--seeds", nargs="*", type=int)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    study = load_manifest(MANIFEST)["study"]
    stages = args.stages or all_stages()
    seeds = args.seeds if args.seeds is not None else list(range(study["generator_seeds"]))
    # outer test stages first so the locked/outer comparison is available early
    stages = sorted(stages, key=lambda s: ("_inner" in s or s == "dev", s))
    jobs = [(st, s) for st in stages for s in seeds]
    log = OUT / "run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(run_unit, st, s, study["threads_per_worker"]): (st, s) for st, s in jobs}
    for done, fut in enumerate(as_completed(futures), 1):
        st, s = futures[fut]
        try:
            message = fut.result(); status = "ok"
        except Exception:
            message = traceback.format_exc(); status = "failed"; failures += 1
        record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": TASK, "stage": st, "seed_index": s,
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
