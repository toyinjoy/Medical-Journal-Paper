#!/usr/bin/env python3
"""Experiments 1 and 2 of experiments/protocol/REVIEW_EXPERIMENTS_ADDENDUM.md.

One unit = (task, stage, generator seed) with CTGAN at 30 epochs. The pool, geometry and the
Standard / SepAware selections are regenerated exactly as in run_nested.py (reproduction is
checked against its saved logistic-regression probabilities); the competing curation methods
select from the same methods-sized pool; every selection is scored with the synthetic-only
threshold rule and, on the locked stage, evaluated for privacy.

    python code/scripts/run_review_curation.py                       # locked stage
    python code/scripts/run_review_curation.py --stages outer1 outer2 outer3 outer4

Outputs: results/rebuild/review/units/curation/<task>/<stage>/s<seed>/ (git-ignored),
per-record predictions in results/rebuild/_predictions/review/curation/ (git-ignored).
Reference predictions: $SEPAWARE_REFERENCE_PRED (default results/rebuild/_predictions/nested).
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

from review_common import (alpha_scores, alpha_select, cllm_scores, cllm_select, label_agree,  # noqa: E402
                           privacy)
from run_nested import EPOCHS, TASKS, limit_threads  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import fit_with_training_threshold  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "review" / "units" / "curation"
PRED = ROOT / "results" / "rebuild" / "_predictions" / "review" / "curation"
REFERENCE = Path(os.environ.get("SEPAWARE_REFERENCE_PRED", ROOT / "results" / "rebuild" / "_predictions" / "nested"))
METHODS = ["standard", "sepaware", "label_agree", "relabel", "alpha_precision", "alpha_top", "cllm"]


def run_unit(task: str, stage: str, seed_index: int) -> str:
    limit_threads(1)
    path = OUT / task / stage / f"s{seed_index}"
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
    cllm_seed = stable_seed(base, task, stage, "review_cllm", seed_index, EPOCHS)
    priv_seed = stable_seed(base, task, stage, "review_privacy", seed_index)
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
    t_geometry = time.time() - started

    chosen, shortfall = {}, {}
    for m in ("standard", "sepaware"):
        sel = select(m, sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
        chosen[m] = {label: sel[label].chosen for label in (0, 1)}; shortfall[m] = {0: 0, 1: 0}
    chosen["label_agree"], shortfall["label_agree"] = label_agree(labels, quotas, geo)
    a_score = alpha_scores(train, sub, labels, features, target)
    chosen["alpha_precision"], shortfall["alpha_precision"] = alpha_select(a_score, labels, quotas, top=False)
    chosen["alpha_top"], shortfall["alpha_top"] = alpha_select(a_score, labels, quotas, top=True)
    conf, alea = cllm_scores(train, sub, labels, features, target, cllm_seed)
    chosen["cllm"], shortfall["cllm"] = cllm_select(conf, alea, labels, quotas)

    sets = {}
    for m in METHODS:
        if m == "relabel":
            ids = np.concatenate([chosen["standard"][label] for label in (0, 1)])
            frame = sub.iloc[ids].reset_index(drop=True)
            p1 = np.where(labels[ids] == 1, geo.confidence[ids], 1 - geo.confidence[ids])
            frame[target] = (p1 >= 0.5).astype(int)
        else:
            ids = np.concatenate([chosen[m][label] for label in (0, 1)])
            frame = sub.iloc[ids].reset_index(drop=True)
        sets[m] = (ids, frame)

    std_ids = {label: set(chosen["standard"][label]) for label in (0, 1)}
    sep_ids = {label: set(chosen["sepaware"][label]) for label in (0, 1)}
    selection_rows = []
    for m in METHODS:
        if m == "relabel":
            frame = sets[m][1]
            selection_rows.append({"method": m, "label": -1, "quota": len(frame), "n_selected_positive": int(frame[target].sum()),
                                   "n_selected_negative": int((frame[target] == 0).sum()), "shortfall": 0,
                                   "labels_changed": int((frame[target].to_numpy() != labels[sets[m][0]]).sum())})
            continue
        for label in (0, 1):
            ids = chosen[m][label]
            selection_rows.append({"method": m, "label": label, "quota": quotas[label], "shortfall": int(shortfall[m][label]),
                                   "overlap_standard": len(std_ids[label] & set(ids)) / quotas[label],
                                   "overlap_sepaware": len(sep_ids[label] & set(ids)) / quotas[label],
                                   "mean_confidence": float(geo.confidence[ids].mean()),
                                   "mean_alpha_score": float(np.mean(np.minimum(a_score[ids], 10))),
                                   "inside_alpha_support": float(np.mean(a_score[ids] <= 1))})

    rows, cache, check, not_estimable = [], {}, {}, []
    arrays = {"y_test": test[target].to_numpy(np.int8), "test_row_ids": split.test_ids, "test_groups": split.test_groups}
    for m in METHODS:
        ids, frame = sets[m]
        key = (m == "relabel", np.sort(ids).tobytes())
        if m == "relabel" and frame[target].value_counts().reindex([0, 1], fill_value=0).min() < 3:
            # relabeled set has (almost) no rows of one class: classifiers cannot be trained (reported, not tested)
            not_estimable.append(m)
            continue
        if key not in cache:
            cache[key] = fit_with_training_threshold(frame, test, features, target, cseed, 1)
        metric_rows, preds = cache[key]
        for r in metric_rows:
            rows.append({"task": task, "stage": stage, "seed_index": seed_index, "method": m,
                         "n_synthetic": len(frame), "synthetic_positive_rate": float(frame[target].mean()), **r})
        arrays.update({f"{m}__{k}": v for k, v in preds.items()})
    ref_path = REFERENCE / task / f"{stage}_s{seed_index}.npz"
    if ref_path.exists():
        ref = np.load(ref_path)
        for m in ("standard", "sepaware"):
            check[m] = float(np.max(np.abs(arrays[f"{m}__LogisticRegression__probability"]
                                           - ref[f"{m}__LogisticRegression__probability"])))
    reproduced = bool(check) and all(v < 1e-5 for v in check.values())

    priv_rows = []
    if stage == "locked":
        proto = np.concatenate([geometry.prototypes[0], geometry.prototypes[1]])
        for m in METHODS:
            priv_rows.append({"task": task, "seed_index": seed_index, "method": m,
                              **privacy(task, train, test, sets[m][1], features, target, proto, priv_seed)})
        if seed_index == 0:  # real test fold used as the "synthetic" set (reference; seed-independent)
            ref = privacy(task, train, test, test, features, target, proto, priv_seed)
            for k in ("mia_auc", "mia_auc_prototypes", "closer_to_train_share", "exact_match_train_sample", "exact_match_test"):
                ref[k] = float("nan")  # undefined when the test fold itself is the synthetic set
            priv_rows.append({"task": task, "seed_index": seed_index, "method": "holdout_reference", **ref})

    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(selection_rows).assign(task=task, stage=stage, seed_index=seed_index).to_csv(path / "selection.csv", index=False)
    if priv_rows:
        pd.DataFrame(priv_rows).to_csv(path / "privacy.csv", index=False)
    (path / "provenance.json").write_text(json.dumps({"task": task, "stage": stage, "seed_index": seed_index,
        "classifier_seed": cseed, "geometry_seed": geo_seed, "selection_seed": sel_seed, "cllm_seed": cllm_seed,
        "privacy_seed": priv_seed, "not_estimable": not_estimable, "reproduced": reproduced, "lr_max_abs_diff": check, "geometry_seconds": t_geometry,
        "seconds": time.time() - started, **info}, indent=2) + "\n")
    pred_dir = PRED / task; pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(pred_dir / f"{stage}_s{seed_index}.npz", **arrays)
    (path / "complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return f"{task} {stage} s{seed_index}: reproduced={reproduced} {time.time() - started:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--stages", nargs="*", default=["locked"])
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    weight = {"vigitel_smoking": 0, "vigitel_obesity": 1, "kidney_mortality": 2, "covid_mortality": 3}
    jobs = sorted(((t, st, s) for t in args.tasks for st in args.stages for s in args.seeds), key=lambda j: weight[j[0]])
    log = OUT.parent / "curation_run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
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
