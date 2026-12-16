#!/usr/bin/env python3
"""Evaluation for the confirmatory TabDDPM experiments
(experiments/protocol/CONFIRMATORY_DIFFUSION_PROTOCOL.md). Main venv.

    .venv/bin/python code/scripts/run_confirm_ddpm.py --workers 4      # every unit whose pool exists
    .venv/bin/python code/scripts/run_confirm_ddpm.py --experiment A    # filters as in the generator

One unit = (task, stage, size, generator seed). For each unit, the four arms of the protocol are trained
and scored on the full outer test fold, with the same three classifiers, classifier seed and
training-only threshold rule (fit_with_training_threshold):

- real            the real training partition, or the subsample. Full-size units reuse the saved
                  real-data predictions of the cut-off analysis (analyze_cutoff.real_predictions,
                  regenerated with the same seeds if absent); subsample units fit it here.
- ddpm_standard   random quota (per-class prefix of the shuffled TabDDPM pool);
- ddpm_sepaware   frozen SepAware (`sepaware`);
- ddpm_confidence confidence alone (baselines.confidence_only).

Class quotas = the unit's real training class counts. Geometry, selection and diagnostic seeds follow
run_review_ddpm.py with the tag ``ddpm30000`` (plus ``_n<size>`` for subsamples), so the locked
full-size units reproduce the Experiment 3 Standard and SepAware selections.

Unscoreable units: if, for any arm, a grouped inner training fold of the threshold rule (the same
StratifiedGroupKFold split as fit_with_training_threshold) holds a single class, the unit is not scored
(``excluded.json``) and the analysis drops that seed, with its paired real-data models, from the pooled
contrasts that need it.

Outputs: results/rebuild/confirm_ddpm/units/<unit>/{scores,selection,diagnostics}.csv, provenance.json,
complete.json (git-ignored); per-record predictions in results/rebuild/_predictions/confirm_ddpm/<unit>.npz.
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
from sklearn.metrics import average_precision_score, f1_score, pairwise_distances, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from confirm_common import PRED, UNITS, input_path, load_unit_split, pool_path, selection_tag, unit_name  # noqa: E402
from run_confirm_ddpm_generate import select_units  # noqa: E402
from run_nested import limit_threads  # noqa: E402
from sepaware import baselines  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import CLASSIFIERS, fit_with_training_threshold  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")


def single_class_inner_fold(frame: pd.DataFrame, features: list[str], target: str, seed: int) -> bool:
    """True if a grouped 3-fold inner training split (as in fit_with_training_threshold) has one class."""
    x = frame[features]; y = frame[target].to_numpy(int)
    if len(np.unique(y)) < 2:
        return True
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    try:
        splits = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed).split(x, y, groups))
    except ValueError:
        return True
    return any(len(np.unique(y[tr])) < 2 for tr, _ in splits)


def diagnostics(train: pd.DataFrame, test: pd.DataFrame, synth: pd.DataFrame, features: list[str]) -> dict:
    """Exact-match fraction, distance to closest real training record, distance-based membership AUC."""
    mean = train[features].mean().to_numpy(); sd = train[features].std(ddof=0).replace(0, 1).to_numpy()
    z = lambda f: (f[features].to_numpy(float) - mean) / sd  # noqa: E731
    tr, te, sy = z(train), z(test), z(synth)
    d_tr = pairwise_distances(tr, sy).min(axis=1); d_te = pairwise_distances(te, sy).min(axis=1)
    member = np.r_[np.ones(len(d_tr)), np.zeros(len(d_te))]
    dcr = pairwise_distances(sy, tr).min(axis=1)
    return {"mia_auc": float(roc_auc_score(member, -np.r_[d_tr, d_te])), "dcr_median": float(np.median(dcr)),
            "dcr_p05": float(np.quantile(dcr, 0.05)), "exact_match_fraction": float(np.mean(dcr < 1e-9))}


def real_full(task: str, stage: str, seed_index: int, manifest: dict):
    from analyze_cutoff import real_predictions
    return real_predictions(task, stage, seed_index, manifest)


def metric_row(y: np.ndarray, prediction: np.ndarray, probability: np.ndarray) -> dict:
    return {"minority_f1": float(f1_score(y, prediction, zero_division=0)),
            "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
            "auprc": float(average_precision_score(y, probability)),
            "predicted_positive_rate": float(np.mean(prediction))}


def run_unit(task: str, stage: str, size, seed_index: int) -> str:
    limit_threads(1)
    name = unit_name(task, stage, size, seed_index)
    path = UNITS / name
    if (path / "complete.json").exists():
        return f"{name}: resumed"
    started = time.time()
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split, positions = load_unit_split(task, stage, size, manifest)
    features, target, train, test = split.features, split.target, split.train, split.test
    if positions is not None:  # the generator saw exactly these rows
        exported = np.load(input_path(task, stage, size))
        assert np.array_equal(exported["positions"], positions), f"{name}: subsample differs from export"
        assert np.allclose(exported["x"], train[features].to_numpy(float)), f"{name}: training rows differ from export"
    pool_file = pool_path(task, stage, size, seed_index)
    info = json.loads(pool_file.with_suffix(".json").read_text())
    d = np.load(pool_file.with_suffix(".npz"))
    pool = pd.DataFrame(d["x"], columns=features); pool[target] = d["y"].astype(int)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    assert (info["quota_n0"], info["quota_n1"]) == (n0, n1), f"{name}: pool quotas do not match the training rows"
    quotas = {0: n0, 1: n1}
    tag = selection_tag(size)
    cseed = stable_seed(base, task, stage, "classifier", seed_index)
    geo_seed = stable_seed(base, task, stage, "geometry", seed_index, tag)
    sel_seed = stable_seed(base, task, stage, "selection", seed_index, tag)
    geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a01 = normalize01(anchor_raw(train, pool, target, split.anchors, split.nominal))
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    labels = pool[target].to_numpy(int)

    chosen, sel_rows = {}, []
    for arm, variant in (("ddpm_standard", "standard"), ("ddpm_sepaware", "sepaware")):
        sel = select(variant, pool, labels, quotas, geometry, a01, scale, features, sel_seed, nominal=split.nominal)
        chosen[arm] = np.concatenate([sel[label].chosen for label in (0, 1)])
        for label in (0, 1):
            c = sel[label]
            sel_rows.append({"arm": arm, "label": label, "repair_fraction": c.repair_fraction,
                             "diversity_ratio": c.diversity / c.standard_diversity if c.standard_diversity else 1.0,
                             "standard_overlap": float(np.isin(c.chosen, c.standard).mean()),
                             "mean_confidence": float(geometry.confidence[c.chosen].mean()), "shortfall": 0})
    conf = baselines.confidence_only(geometry, labels, quotas)
    chosen["ddpm_confidence"] = np.concatenate([conf[label].chosen for label in (0, 1)])
    for label in (0, 1):
        sel_rows.append({"arm": "ddpm_confidence", "label": label, "repair_fraction": np.nan, "diversity_ratio": np.nan,
                         "standard_overlap": np.nan, "mean_confidence": float(geometry.confidence[conf[label].chosen].mean()),
                         "shortfall": conf[label].shortfall})
    frames = {arm: pool.iloc[ids].reset_index(drop=True) for arm, ids in chosen.items()}
    for arm, frame in frames.items():
        assert frame[target].sum() == n1 and len(frame) == n0 + n1, f"{name}: {arm} breaks the quotas"

    path.mkdir(parents=True, exist_ok=True)
    checked = ([("real", train)] if positions is not None else []) + list(frames.items())
    unscoreable = [arm for arm, frame in checked if single_class_inner_fold(frame, features, target, cseed)]
    provenance = {**info, "unit": name, "classifier_seed": cseed, "geometry_seed": geo_seed, "selection_seed": sel_seed,
                  "n_train": len(train), "n_test": len(test)}
    if unscoreable:
        (path / "excluded.json").write_text(json.dumps({"unit": name, "reason": "single-class inner training fold",
                                                        "arms": unscoreable}, indent=2) + "\n")
        pd.DataFrame(sel_rows).to_csv(path / "selection.csv", index=False)
        (path / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        (path / "complete.json").write_text(json.dumps({"status": "excluded"}) + "\n")
        return f"{name}: excluded ({', '.join(unscoreable)})"

    y = test[target].to_numpy(np.int8)
    arrays = {"y_test": y, "test_row_ids": split.test_ids, "test_groups": split.test_groups}
    rows, diag_rows = [], []
    if positions is None:
        real = real_full(task, stage, seed_index, manifest)
        assert np.array_equal(real["y_test"].astype(int), y.astype(int)), f"{name}: real-data predictions misaligned"
        for c in CLASSIFIERS:
            arrays[f"real__{c}__prediction"] = real[f"{c}__prediction"].astype(np.uint8)
            arrays[f"real__{c}__probability"] = real[f"{c}__probability"].astype(np.float32)
            rows.append({"arm": "real", "classifier": c, "source": "cut-off analysis (trtr_outer)",
                         **metric_row(y, real[f"{c}__prediction"], real[f"{c}__probability"])})
    else:
        metric_rows, preds = fit_with_training_threshold(train, test, features, target, cseed, 1)
        rows += [{"arm": "real", "source": "fitted here", **r} for r in metric_rows]
        arrays.update({f"real__{k}": v for k, v in preds.items()})
    for arm, frame in frames.items():
        metric_rows, preds = fit_with_training_threshold(frame, test, features, target, cseed, 1)
        rows += [{"arm": arm, "source": "synthetic", **r} for r in metric_rows]
        arrays.update({f"{arm}__{k}": v for k, v in preds.items()})
        diag_rows.append({"arm": arm, **diagnostics(train, test, frame, features)})
    for frame in (rows, sel_rows, diag_rows):
        for r in frame:
            r.update({"task": task, "stage": stage, "size": str(size), "seed_index": seed_index})
    pd.DataFrame(rows).to_csv(path / "scores.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(path / "selection.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(path / "diagnostics.csv", index=False)
    PRED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED / f"{name}.npz", **arrays)
    provenance["eval_seconds"] = time.time() - started
    (path / "provenance.json").write_text(json.dumps(provenance, indent=2, default=str) + "\n")
    (path / "complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    return f"{name}: {time.time() - started:.0f}s"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["A", "B"])
    p.add_argument("--tasks", nargs="*")
    p.add_argument("--stages", nargs="*")
    p.add_argument("--sizes", nargs="*")
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    units = select_units(args)
    ready = [u for u in units if pool_path(*u).with_suffix(".json").exists()]
    jobs = [u for u in ready if not (UNITS / unit_name(*u) / "complete.json").exists()]
    print(f"{len(units)} units selected, {len(ready)} with pools, {len(jobs)} to evaluate", flush=True)
    log = UNITS.parent / "run_log.jsonl"; log.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    executor = ProcessPoolExecutor(max_workers=args.workers)
    futures = {executor.submit(run_unit, *u): u for u in jobs}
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
