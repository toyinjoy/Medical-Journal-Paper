#!/usr/bin/env python3
"""Fixed 0.5 cut-off versus the fair (training-only OOF) cut-off, on all patients.

For each task and outer fold of the nested CV, trains the same three classifiers on
the real training rows (train on real, 3 classifier seeds), and loads the saved
Standard CTGAN and frozen SepAware predictions of the nested run. Every model is
scored twice on the same test patients: at a fixed 0.5 cut-off and at its own
cut-off learned from out-of-fold predictions on its training data. Also tests
SepAware (synthetic only) against real-data training at the fair cut-off.

Outputs in results/rebuild/cutoff/: cutoff_summary.csv, sepaware_vs_real.csv
Per-record real-data predictions: results/rebuild/_predictions/trtr_outer/<task>/<stage>_s<seed>.npz
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from analyze_nested import load  # noqa: E402
from run_nested import TASKS  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import CLASSIFIERS, fit_with_training_threshold  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, prediction_swap_test  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, load_split, nested_stage, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "cutoff"
TRTR = ROOT / "results" / "rebuild" / "_predictions" / "trtr_outer"
STAGES = [nested_stage(k) for k in ALL_FOLDS]
SEEDS = (0, 1, 2)


def real_predictions(task: str, stage: str, seed: int, manifest: dict):
    path = TRTR / task / f"{stage}_s{seed}.npz"
    if not path.exists():
        s = load_split(task, stage, manifest)
        cseed = stable_seed(manifest["study"]["seed_base"], task, stage, "classifier", seed)
        _, arrays = fit_with_training_threshold(s.train, s.test, s.features, s.target, cseed, 2)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, y_test=s.test[s.target].to_numpy(np.int8), **arrays)
    return np.load(path)


def pooled(task: str, manifest: dict):
    """{method: {(seed, clf): (y, groups, fair prediction, probability)}} over the five outer folds."""
    out = {m: {} for m in ("real", "standard", "sepaware")}
    for seed in SEEDS:
        files = {st: load(task, st, seed) for st in STAGES}
        real = {st: real_predictions(task, st, seed, manifest) for st in STAGES}
        y = np.concatenate([files[st]["y_test"] for st in STAGES]).astype(int)
        g = np.concatenate([files[st]["test_groups"] for st in STAGES])
        assert np.array_equal(y, np.concatenate([real[st]["y_test"] for st in STAGES]).astype(int))
        for c in CLASSIFIERS:
            out["real"][(seed, c)] = (y, g, np.concatenate([real[st][f"{c}__prediction"] for st in STAGES]).astype(int),
                                      np.concatenate([real[st][f"{c}__probability"] for st in STAGES]))
            for m in ("standard", "sepaware"):
                out[m][(seed, c)] = (y, g, np.concatenate([files[st][f"{m}__{c}__prediction"] for st in STAGES]).astype(int),
                                     np.concatenate([files[st][f"{m}__{c}__probability"] for st in STAGES]))
    return out


def main() -> None:
    manifest = load_manifest(MANIFEST)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, tests = [], []
    for t_index, task in enumerate(TASKS):
        p = pooled(task, manifest)
        for m, preds in p.items():
            for cut in ("fixed_0.5", "fair"):
                mi, ma = [], []
                for (y, _, fair, prob) in preds.values():
                    pred = (prob >= 0.5).astype(int) if cut == "fixed_0.5" else fair
                    mi.append(f1_score(y, pred, pos_label=1, zero_division=0))
                    ma.append(f1_score(y, pred, average="macro", zero_division=0))
                rows.append({"task": task, "method": m, "cutoff": cut, "minority_f1": np.mean(mi), "macro_f1": np.mean(ma),
                             "n": len(y), "positives": int(y.sum())})
        keys = sorted(p["sepaware"])
        y, g = p["sepaware"][keys[0]][:2]
        sep = [p["sepaware"][k][2] for k in keys]; real = [p["real"][k][2] for k in keys]
        diff, pval = prediction_swap_test(y, real, sep, permutations=10000, seed=20261127 + t_index)
        lo, hi = group_bootstrap(y, real, sep, g, replicates=5000, seed=20261127 + t_index)
        wins = sum(f1_score(y, a, zero_division=0) > f1_score(y, b, zero_division=0) for a, b in zip(sep, real))
        dmac = np.mean([f1_score(y, a, average="macro") - f1_score(y, b, average="macro") for a, b in zip(sep, real)])
        lo_m, hi_m = group_bootstrap(y, real, sep, g, replicates=5000, seed=20261227 + t_index, metric="macro")
        tests.append({"task": task, "difference_minority_f1": diff, "ci_low": lo, "ci_high": hi, "wins": int(wins),
                      "p_record_swap": pval, "difference_macro_f1": dmac, "macro_ci_low": lo_m, "macro_ci_high": hi_m})
    tests = pd.DataFrame(tests); tests["p_holm"] = holm(tests.p_record_swap.values)
    pd.DataFrame(rows).to_csv(OUT / "cutoff_summary.csv", index=False)
    tests.to_csv(OUT / "sepaware_vs_real.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).pivot_table(index=["task", "cutoff"], columns="method", values=["macro_f1", "minority_f1"]).round(3))
    print(tests.round(4).to_string())


if __name__ == "__main__":
    main()
