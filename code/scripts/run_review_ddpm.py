#!/usr/bin/env python3
"""Experiment 3 evaluation (experiments/protocol/REVIEW_EXPERIMENTS_ADDENDUM.md): Standard vs frozen
SepAware on TabDDPM pools at several training budgets, locked split.

Pools come from run_review_ddpm_generate.py (separate venv). One unit = (task, budget, seed).

    python code/scripts/run_review_ddpm.py

Outputs: results/rebuild/review/units/ddpm/<task>/b<steps>/s<seed>/ (git-ignored),
predictions in results/rebuild/_predictions/review/ddpm/ (git-ignored).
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from review_common import privacy  # noqa: E402
from run_nested import TASKS, limit_threads  # noqa: E402
from run_review_ddpm_generate import BUDGETS, POOLS, SEEDS  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import fit_with_training_threshold  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "review" / "units" / "ddpm"
PRED = ROOT / "results" / "rebuild" / "_predictions" / "review" / "ddpm"
STAGE = "locked"


def run_unit(task: str, steps: int, seed_index: int) -> str:
    limit_threads(1)
    path = OUT / task / f"b{steps}" / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"{task} b{steps} s{seed_index}: resumed"
    pool_file = POOLS / task / f"b{steps}_s{seed_index}.npz"
    if not pool_file.with_suffix(".json").exists():
        raise FileNotFoundError(pool_file)
    path.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(task, STAGE, manifest)
    features, target, train, test = split.features, split.target, split.train, split.test
    info = json.loads(pool_file.with_suffix(".json").read_text())
    d = np.load(pool_file)
    pool = pd.DataFrame(d["x"], columns=features); pool[target] = d["y"].astype(int)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    assert (info["quota_n0"], info["quota_n1"]) == (n0, n1)
    quotas = {0: n0, 1: n1}
    cseed = stable_seed(base, task, STAGE, "classifier", seed_index)
    tag = f"ddpm{steps}"
    geo_seed = stable_seed(base, task, STAGE, "geometry", seed_index, tag)
    sel_seed = stable_seed(base, task, STAGE, "selection", seed_index, tag)
    priv_seed = stable_seed(base, task, STAGE, "review_privacy", seed_index)
    geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a01 = normalize01(anchor_raw(train, pool, target, split.anchors, split.nominal))
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    labels = pool[target].to_numpy(int)
    rows, priv_rows, sel_rows = [], [], []
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_row_ids": split.test_ids, "test_groups": split.test_groups}
    proto = np.concatenate([geometry.prototypes[0], geometry.prototypes[1]])
    chosen = {}
    for m in ("standard", "sepaware"):
        sel = select(m, pool, labels, quotas, geometry, a01, scale, features, sel_seed, nominal=split.nominal)
        chosen[m] = sel
        ids = np.concatenate([sel[label].chosen for label in (0, 1)])
        frame = pool.iloc[ids].reset_index(drop=True)
        metric_rows, preds = fit_with_training_threshold(frame, test, features, target, cseed, 1)
        for r in metric_rows:
            rows.append({"task": task, "steps": steps, "seed_index": seed_index, "method": m, **r})
        arrays.update({f"{m}__{k}": v for k, v in preds.items()})
        priv_rows.append({"task": task, "steps": steps, "seed_index": seed_index, "method": m,
                          **privacy(task, train, test, frame, features, target, proto, priv_seed, strong=False)})
        for label in (0, 1):
            c = sel[label]
            sel_rows.append({"task": task, "steps": steps, "seed_index": seed_index, "method": m, "label": label,
                             "repair_fraction": c.repair_fraction,
                             "diversity_ratio": c.diversity / c.standard_diversity if c.standard_diversity else 1.0,
                             "standard_overlap": float(np.isin(c.chosen, c.standard).mean()),
                             "mean_confidence": float(geometry.confidence[c.chosen].mean()),
                             "mean_hit_distance": float(geometry.hit_distance[c.chosen].mean())})
    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(priv_rows).to_csv(path / "privacy.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(path / "selection.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({**info, "classifier_seed": cseed, "geometry_seed": geo_seed,
        "selection_seed": sel_seed, "eval_seconds": time.time() - started}, indent=2) + "\n")
    pred_dir = PRED / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"b{steps}_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return f"{task} b{steps} s{seed_index}: {time.time() - started:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--budgets", nargs="*", type=int, default=BUDGETS)
    p.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    jobs = [(t, b, s) for t in args.tasks for b in args.budgets for s in args.seeds
            if (POOLS / t / f"b{b}_s{s}.json").exists() and not (OUT / t / f"b{b}" / f"s{s}" / "complete.json").exists()]
    log = OUT.parent / "ddpm_run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} units with pools ready", flush=True)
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
