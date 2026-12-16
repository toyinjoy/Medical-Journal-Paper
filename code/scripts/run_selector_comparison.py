#!/usr/bin/env python3
"""Selector comparison (experiments/protocol/SELECTOR_COMPARISON_PROTOCOL.md).

One unit = (task, outer stage, generator seed) with CTGAN at 30 epochs. The pool,
geometry and the Standard / SepAware / S-only selections are regenerated exactly as
in run_nested.py, and reproduction is checked against its saved predictions. Every
comparator chooses the same per-class quotas from the same methods-sized pool, and
every training set is scored with the same classifiers and synthetic-only threshold
rule (sepaware.evaluation.fit_with_training_threshold).

    python code/scripts/run_selector_comparison.py                  # development tasks, 5 outer folds
    SEPAWARE_REBUILD_OUT=results/brfss python code/scripts/run_selector_comparison.py \
        --tasks brfss_obesity brfss_smoking                         # frozen rule on BRFSS

Outputs: <OUT>/selector/units/<task>/<stage>/s<seed>/{scores,selection,coverage}.csv, provenance.json
Per-record predictions (git-ignored): <OUT>/_predictions/selector/<task>/<stage>_s<seed>.npz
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

from run_mechanism import coverage_metrics, knn_radius  # noqa: E402
from run_nested import EPOCHS, TASKS, limit_threads  # noqa: E402
from sepaware import baselines  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import CLASSIFIERS, fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, diversity, normalize01, select  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, load_split, nested_stage, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
BASE = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
if not BASE.is_absolute():
    BASE = ROOT / BASE
OUT = BASE / "selector"
PRED = BASE / "_predictions" / "selector"
REFERENCE = Path(os.environ.get("SEPAWARE_REFERENCE_PRED", BASE / "_predictions" / "nested"))
STAGES = [nested_stage(k) for k in ALL_FOLDS]          # locked, outer1..outer4
METHODS = ["standard", "sepaware", "separability_only", "margin_only", "confidence_only",
           "relabel_random", "hansen_no_hard", "sepaware_negatives"]
REPRODUCED = ("standard", "sepaware", "separability_only")   # also in the saved nested run
TOLERANCE = 1e-5


def run_unit(task: str, stage: str, seed_index: int) -> str:
    limit_threads(1)
    path = OUT / "units" / task / stage / f"s{seed_index}"
    if (path / "complete.json").exists():
        return f"{task} {stage} s{seed_index}: resumed"
    path.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(task, stage, manifest)
    features, target, train, test = split.features, split.target, split.train, split.test
    gseed = stable_seed(base, task, stage, "generator", seed_index)
    cseed = stable_seed(base, task, stage, "classifier", seed_index)
    geo_seed = stable_seed(base, task, stage, "geometry", seed_index, EPOCHS)
    sel_seed = stable_seed(base, task, stage, "selection", seed_index, EPOCHS)
    hansen_seed = stable_seed(base, task, stage, "hansen", seed_index, EPOCHS)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    quotas = {0: n0, 1: n1}
    timing = {}

    t = time.time()
    pool, info = generate_pool(train, features, target, gseed, EPOCHS, manifest["study"]["candidate_pool_multiplier"], "legacy")
    timing["generate_seconds"] = time.time() - t
    t = time.time()
    geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a_raw = anchor_raw(train, pool, target, split.anchors, split.nominal)
    timing["geometry_and_teacher_seconds"] = time.time() - t
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    index = methods_prefix(pool, target, n0, n1)
    sub = pool.iloc[index].reset_index(drop=True)
    labels = sub[target].to_numpy(int)
    if not ((labels == 0).sum() == 5 * n0 and (labels == 1).sum() == 5 * n1):
        raise RuntimeError("Pool is not 5 x quota per class")
    geo = geometry.subset(index); a01 = normalize01(a_raw[index])
    t = time.time()
    quality = baselines.hansen_label_quality(sub, labels, features, hansen_seed)
    timing["hansen_scoring_seconds"] = time.time() - t

    # ---------------------------------------------------------------- selections
    picks: dict[str, dict[int, np.ndarray]] = {}
    extra: dict[str, dict] = {m: {0: {}, 1: {}} for m in METHODS}
    for m in ("standard", "sepaware", "separability_only"):
        t = time.time()
        sel = select(m, sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
        picks[m] = {c: sel[c].chosen for c in (0, 1)}
        for c in (0, 1):
            extra[m][c] = {"repair_fraction": sel[c].repair_fraction, "shortfall": 0}
        timing[f"select_{m}_seconds"] = time.time() - t
    picks["sepaware_negatives"] = {0: picks["sepaware"][0], 1: picks["standard"][1]}
    for c in (0, 1):
        extra["sepaware_negatives"][c] = dict(extra["sepaware" if c == 0 else "standard"][c])
    named = {"margin_only": baselines.margin_only(geo, labels, quotas),
             "confidence_only": baselines.confidence_only(geo, labels, quotas),
             "hansen_no_hard": baselines.hansen_no_hard(quality, labels, quotas)}
    relabelled, relabel_info = baselines.relabel_random(geo, labels, quotas)
    named["relabel_random"] = relabelled
    for m, sel in named.items():
        picks[m] = {c: sel[c].chosen for c in (0, 1)}
        for c in (0, 1):
            extra[m][c] = {"shortfall": sel[c].shortfall, "qualifying": sel[c].qualifying, "repair_fraction": 0.0}

    # ---------------------------------------------------------------- integrity checks
    for m in METHODS:
        for c in (0, 1):
            ids = picks[m][c]
            if len(ids) != quotas[c] or len(np.unique(ids)) != quotas[c]:
                raise RuntimeError(f"{m} class {c}: {len(ids)} rows, {len(np.unique(ids))} unique, quota {quotas[c]}")
            if m != "relabel_random" and not np.all(labels[ids] == c):
                raise RuntimeError(f"{m} class {c}: chose candidates generated with another label")
        if set(picks[m][0]) & set(picks[m][1]):
            raise RuntimeError(f"{m}: a candidate was chosen for both classes")

    # ---------------------------------------------------------------- diagnostics
    mean = train[features].mean().to_numpy(); sd = train[features].std(ddof=0).replace(0, 1).to_numpy()
    z = lambda frame: (frame[features].to_numpy(float) - mean) / sd  # noqa: E731
    real_pos = z(train[train[target] == 1]); r_real = knn_radius(real_pos)
    std_div = {c: diversity(sub, picks["standard"][c], scale, features, sel_seed + c, split.nominal) for c in (0, 1)}
    selection_rows, coverage_rows = [], []
    for m in METHODS:
        for c in (0, 1):
            ids = picks[m][c]
            div = diversity(sub, ids, scale, features, sel_seed + c, split.nominal)
            selection_rows.append({
                "method": m, "label": c, "quota": quotas[c], "pool_class_size": int((labels == c).sum()),
                **extra[m][c],
                "overlap_standard": float(np.isin(ids, picks["standard"][c]).mean()),
                "overlap_sepaware": float(np.isin(ids, picks["sepaware"][c]).mean()),
                "diversity_ratio": div / std_div[c] if std_div[c] else 1.0,
                "mean_teacher_confidence": float(np.mean(np.where(labels[ids] == c, geo.confidence[ids], 1 - geo.confidence[ids]))),
                "mean_margin": float(np.mean(geo.margin[ids])) if m != "relabel_random" else float("nan"),
                "mean_hansen_quality": float(np.mean(np.where(labels[ids] == c, quality[ids], 1 - quality[ids]))),
                "generated_label_differs": float(np.mean(labels[ids] != c)),
                "exact_duplicate_fraction": float(sub.iloc[ids][features].duplicated().mean()),
            })
        coverage_rows.append({"method": m, **coverage_metrics(real_pos, z(sub.iloc[picks[m][1]]), r_real)})

    # ---------------------------------------------------------------- classifiers
    rows, cache = [], {}
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_row_ids": split.test_ids, "test_groups": split.test_groups}
    for m in METHODS:
        ids = np.concatenate([picks[m][0], picks[m][1]])
        y_train = np.r_[np.zeros(quotas[0], int), np.ones(quotas[1], int)]
        frame = sub.iloc[ids].reset_index(drop=True)
        frame[target] = y_train
        key = (np.sort(ids).tobytes(), frame.sort_values(features + [target]).to_numpy().tobytes())
        t = time.time()
        if key not in cache:
            cache[key] = fit_with_training_threshold(frame, test, features, target, cseed, 1)
        timing[f"classifiers_{m}_seconds"] = time.time() - t
        metric_rows, preds = cache[key]
        for r in metric_rows:
            rows.append({"task": task, "stage": stage, "seed_index": seed_index, "generator_seed": gseed,
                         "classifier_seed": cseed, "method": m, "n_train": len(train), "n_test": len(test), **r})
        arrays.update({f"{m}__{k}": v for k, v in preds.items()})

    # ---------------------------------------------------------------- reproduction check
    check = {}
    ref_path = REFERENCE / task / f"{stage}_s{seed_index}.npz"
    if ref_path.exists():
        ref = np.load(ref_path)
        for m in REPRODUCED:
            for c in CLASSIFIERS:
                k = f"{m}__{c}__probability"
                if k in ref.files:
                    check[k] = float(np.max(np.abs(arrays[k] - ref[k])))
    reproduced = bool(check) and all(v < TOLERANCE for v in check.values())

    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(selection_rows).assign(task=task, stage=stage, seed_index=seed_index).to_csv(path / "selection.csv", index=False)
    pd.DataFrame(coverage_rows).assign(task=task, stage=stage, seed_index=seed_index).to_csv(path / "coverage.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({
        "task": task, "stage": stage, "seed_index": seed_index, "generator_seed": gseed, "classifier_seed": cseed,
        "geometry_seed": geo_seed, "selection_seed": sel_seed, "hansen_seed": hansen_seed, "train_n": len(train),
        "test_n": len(test), "train_positives": n1, "quotas": {str(k): v for k, v in quotas.items()},
        "relabel": relabel_info, "hansen_tau": baselines.HANSEN_TAU, "reproduced": reproduced,
        "max_abs_probability_diff": check, "timing": timing, "seconds": time.time() - started, **info}, indent=2) + "\n")
    pred_dir = PRED / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{stage}_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete", "rows": len(rows)}) + "\n")
    return f"{task} {stage} s{seed_index}: reproduced={reproduced} {time.time() - started:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--stages", nargs="*", default=STAGES)
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    weight = {"kidney_mortality": 0, "vigitel_smoking": 1, "vigitel_obesity": 1, "covid_mortality": 3}
    jobs = sorted(((t, st, s) for t in args.tasks for st in args.stages for s in args.seeds),
                  key=lambda j: weight.get(j[0], 0))
    log = OUT / "run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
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
    os._exit(1 if failures else 0)  # worker teardown can hang after CatBoost/torch; all results are on disk


if __name__ == "__main__":
    main()
