#!/usr/bin/env python3
"""Generate-Curate-Decide pipeline (Methods §2) for the development and locked stages.

One *unit* = (task, stage, epoch budget, generator seed). Each unit fits one
CTGAN, samples one shuffled class-conditional pool, scores it once and
evaluates Standard CTGAN, SepAware and every ablation on that same pool with
the same classifiers and training-only threshold policy. TRTR (train on real)
is evaluated once per (task, stage, classifier seed).

Outputs (aggregate, committed): results/rebuild/<stage>/units/...
Per-record predictions (patient-level derived, NOT committed): results/rebuild/_predictions/

Usage:
  SEPAWARE_DATA_ROOT=... PYTHONPATH=code/src .venv/bin/python code/scripts/run_pipeline.py --stage dev
  ... --stage locked   (refuses to run until the development decision file exists)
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
from sepaware.evaluation import chance_references, fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import VARIANTS, anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.statistics import jaccard_overlap  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

OUT = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
PRED = OUT / "_predictions"
DECISION = ROOT / "experiments" / "protocol" / "dev_decision.json"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
METHODS_VARIANTS = ["standard"] + list(VARIANTS)


def limit_threads(threads: int) -> None:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch
    torch.set_num_threads(threads)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=threads)


def unit_dir(stage, task, epochs, seed_index):
    return OUT / stage / "units" / task / f"e{epochs}_s{seed_index}"


def run_unit(task: str, stage: str, epochs: int, seed_index: int, threads: int) -> str:
    limit_threads(threads)
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    path = unit_dir(stage, task, epochs, seed_index)
    if (path / "complete.json").exists():
        return f"{task} {stage} e{epochs} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    split = load_split(task, stage, manifest)
    features, target, train, test = split.features, split.target, split.train, split.test
    gseed = stable_seed(base, task, stage, "generator", seed_index)      # shared across budgets
    cseed = stable_seed(base, task, stage, "classifier", seed_index)
    geo_seed = stable_seed(base, task, stage, "geometry", seed_index, epochs)
    sel_seed = stable_seed(base, task, stage, "selection", seed_index, epochs)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    quotas = {0: n0, 1: n1}

    pool, info = generate_pool(train, features, target, gseed, epochs, manifest["study"]["candidate_pool_multiplier"], "legacy")
    started = time.time()
    geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a_raw = anchor_raw(train, pool, target, split.anchors, split.nominal)
    info["geometry_seconds"] = time.time() - started
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()

    pools = {"methods": methods_prefix(pool, target, n0, n1), "legacy": np.arange(len(pool))}
    rows, overlap_rows, selection_rows = [], [], []
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_groups": split.test_groups, "test_row_ids": split.test_ids}
    cache = {}
    for pool_name, index in pools.items():
        sub = pool.iloc[index].reset_index(drop=True)
        labels = sub[target].to_numpy(int)
        geo = geometry.subset(index); a01 = normalize01(a_raw[index])
        variants = METHODS_VARIANTS if pool_name == "methods" else ["standard", "sepaware"]
        selections = {}
        for variant in variants:
            t0 = time.time()
            chosen = select(variant, sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
            select_seconds = time.time() - t0
            selections[variant] = chosen
            global_idx = np.concatenate([index[chosen[label].chosen] for label in (0, 1)])
            for label in (0, 1):
                c = chosen[label]
                selection_rows.append({"pool": pool_name, "variant": variant, "label": label, "quota": quotas[label],
                                       "pool_size": int((labels == label).sum()), "repair_fraction": c.repair_fraction,
                                       "diversity": c.diversity, "standard_diversity": c.standard_diversity,
                                       "diversity_ratio": c.diversity / c.standard_diversity if c.standard_diversity else 1.0,
                                       "select_seconds": select_seconds,
                                       "exact_duplicate_fraction": float(sub.iloc[c.chosen][features].duplicated().mean())})
                if variant != "standard":
                    for kind, ids in (("final", c.chosen), ("pure_order", c.pure_chosen)):
                        overlap_rows.append({"pool": pool_name, "variant": variant, "label": label, "selection": kind,
                                             **jaccard_overlap(c.standard, ids, int((labels == label).sum()))})
            name = f"{pool_name}__{variant}"
            key = global_idx.tobytes()
            if pool_name == "legacy" and variant == "standard":
                assert np.array_equal(np.sort(global_idx), np.sort(np.concatenate(
                    [pools["methods"][selections_m["standard"][l].chosen] for l in (0, 1)]))), "Standard must be identical across pool sizings"
                continue
            if key in cache:
                metric_rows, preds = cache[key]
            else:
                synthetic = pool.iloc[global_idx].reset_index(drop=True)
                t0 = time.time()
                metric_rows, preds = fit_with_training_threshold(synthetic, test, features, target, cseed, threads)
                fit_seconds = time.time() - t0
                for r in metric_rows:
                    r["decide_seconds"] = fit_seconds
                cache[key] = (metric_rows, preds)
            for r in metric_rows:
                rows.append({"task": task, "stage": stage, "epochs": epochs, "seed_index": seed_index,
                             "generator_seed": gseed, "classifier_seed": cseed, "pool": pool_name, "variant": variant,
                             "method": name, "n_train": len(train), "n_test": len(test), "n_synthetic": len(global_idx), **r})
            for k, v in preds.items():
                arrays[f"{name}__{k}"] = v
            arrays[f"{name}__selected"] = global_idx.astype(np.int32)
        if pool_name == "methods":
            selections_m = selections

    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(overlap_rows).to_csv(path / "overlap.csv", index=False)
    pd.DataFrame(selection_rows).to_csv(path / "selection.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({"task": task, "stage": stage, "seed_index": seed_index,
        "classifier_seed": cseed, "geometry_seed": geo_seed, "selection_seed": sel_seed, "threads": threads,
        "train_n": len(train), "test_n": len(test), "train_positives": n1, **info}, indent=2) + "\n")
    pred_dir = PRED / stage / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"e{epochs}_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete", "rows": len(rows)}) + "\n")
    return f"{task} {stage} e{epochs} s{seed_index}: {len(rows)} rows, fit {info['fit_seconds']:.0f}s"


def run_trtr(task: str, stage: str, seed_index: int, threads: int) -> str:
    limit_threads(threads)
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    path = OUT / stage / "trtr" / task / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"TRTR {task} {stage} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    split = load_split(task, stage, manifest)
    cseed = stable_seed(base, task, stage, "classifier", seed_index)
    rows, preds = fit_with_training_threshold(split.train, split.test, split.features, split.target, cseed, threads)
    y = split.test[split.target].to_numpy()
    out = [{"task": task, "stage": stage, "seed_index": seed_index, "classifier_seed": cseed, "method": "trtr",
            "n_train": len(split.train), "n_test": len(split.test), **r} for r in rows]
    pd.DataFrame(out).to_csv(path / "scores.csv", index=False)
    pd.DataFrame([{"task": task, "stage": stage, **chance_references(y)}]).to_csv(path / "chance.csv", index=False)
    pred_dir = PRED / stage / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"trtr_s{seed_index}.npz", y_test=y.astype(np.int8), **preds)
    (path / "complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return f"TRTR {task} {stage} s{seed_index}: done"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["dev", "locked"], required=True)
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--epochs", nargs="*", type=int)
    p.add_argument("--seeds", type=int)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--threads", type=int)
    args = p.parse_args()
    manifest = load_manifest(MANIFEST); study = manifest["study"]
    if args.stage == "locked" and not DECISION.exists():
        raise SystemExit("Locked stage refused: experiments/protocol/dev_decision.json does not exist yet.")
    epochs = args.epochs or study["generator_epochs_candidates"]
    seeds = args.seeds or study["generator_seeds"]
    threads = args.threads or study["threads_per_worker"]
    weight = {"kidney_mortality": 4, "vigitel_smoking": 4, "vigitel_obesity": 4, "covid_mortality": 1}
    jobs = [("unit", t, args.stage, e, s) for e in epochs for t in args.tasks for s in range(seeds)]
    jobs.sort(key=lambda j: -j[3] * weight[j[1]])
    jobs += [("trtr", t, args.stage, None, s) for t in args.tasks for s in range(seeds)]
    log = OUT / args.stage / "run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        for kind, t, st, e, s in jobs:
            fut = pool.submit(run_unit, t, st, e, s, threads) if kind == "unit" else pool.submit(run_trtr, t, st, s, threads)
            futures[fut] = (kind, t, st, e, s)
        for fut in as_completed(futures):
            kind, t, st, e, s = futures[fut]
            try:
                message = fut.result(); status = "ok"
            except Exception:
                message = traceback.format_exc(); status = "failed"; failures += 1
            record = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "task": t, "stage": st,
                      "epochs": e, "seed_index": s, "status": status, "message": message}
            with log.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    if failures:
        raise SystemExit(f"{failures} job(s) failed; see {log}")


if __name__ == "__main__":
    main()
