#!/usr/bin/env python3
"""Summarize the balanced-augmentation analysis (AUGMENTATION_ADDENDUM.md).

Writes results/rebuild/<stage>/augmentation_summary.csv (means per condition) and
augmentation_tests.csv (Wilcoxon signed-rank over the 9 seed x classifier pairs,
Holm across the four tasks within each comparison x metric).
The TSTR comparisons (SepAware vs Standard, SepAware vs real-only) are included so
one file holds every macro-F1 / minority-F1 table.
Usage: .venv/bin/python code/scripts/analyze_augmentation.py dev|locked
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore", module="scipy.stats")  # zero differences: scipy drops them (zero_method="wilcox")
ROOT = Path(__file__).resolve().parents[2]
KEY = ["task", "seed_index", "classifier"]
METRICS = ["macro_f1", "minority_f1"]
COMPARISONS = [("aug_sepaware", "trtr"), ("aug_standard", "trtr"), ("aug_sepaware", "aug_standard"),
               ("aug_sepaware", "tstr_sepaware"), ("aug_oversample", "trtr"), ("class_weight", "trtr"),
               ("aug_sepaware", "aug_oversample"), ("aug_sepaware", "class_weight"),
               ("tstr_sepaware", "tstr_standard"), ("tstr_sepaware", "trtr")]


def holm(p) -> np.ndarray:
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); out = np.empty(m); running = 0.0
    for rank, j in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[j])); out[j] = running
    return out


def load(stage: str) -> pd.DataFrame:
    base = ROOT / "results" / "rebuild" / stage
    aug = pd.concat(pd.read_csv(f) for f in base.glob("augmentation/*/s*/scores.csv"))
    trtr = pd.concat(pd.read_csv(f) for f in base.glob("trtr/*/s*/scores.csv")).assign(method="trtr")
    tstr = pd.concat(pd.read_csv(f) for f in base.glob("units/*/e30_s*/scores.csv"))
    tstr = tstr[tstr.method.isin(["methods__standard", "methods__sepaware"])].copy()
    tstr["method"] = tstr.method.map({"methods__standard": "tstr_standard", "methods__sepaware": "tstr_sepaware"})
    return pd.concat([d[KEY + ["method"] + METRICS + ["auprc", "test_predicted_positive_rate"]] for d in (aug, trtr, tstr)])


def main(stage: str) -> None:
    data = load(stage)
    out = ROOT / "results" / "rebuild" / stage
    summary = data.groupby(["task", "method"])[METRICS + ["auprc", "test_predicted_positive_rate"]].mean().reset_index()
    summary.to_csv(out / "augmentation_summary.csv", index=False)
    wide = data.set_index(KEY + ["method"])[METRICS].unstack("method")
    rows = []
    for a, b in COMPARISONS:
        for metric in METRICS:
            for task in sorted(data.task.unique()):
                pair = wide[metric].loc[task][[a, b]].dropna()
                d = pair[a] - pair[b]
                p = 1.0 if np.allclose(d, 0) else wilcoxon(pair[a], pair[b], method="exact").pvalue
                rows.append({"task": task, "method": a, "reference": b, "metric": metric, "n_pairs": len(d),
                             "method_mean": pair[a].mean(), "reference_mean": pair[b].mean(), "difference": d.mean(),
                             "wins": int((d > 0).sum()), "losses": int((d < 0).sum()), "p_wilcoxon": p})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = tests.groupby(["method", "reference", "metric"]).p_wilcoxon.transform(lambda s: holm(s.values))
    tests.to_csv(out / "augmentation_tests.csv", index=False)
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    print(tests.round(4).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
