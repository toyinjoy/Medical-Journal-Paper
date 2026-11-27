#!/usr/bin/env python3
"""Analyze the TabPFN sensitivity analysis (experiments/protocol/TABPFN_ADDENDUM.md).

Frozen SepAware vs Standard CTGAN, per task:
1. TabPFN alone, pooled over the five outer folds (3 seed pairs);
2. all four classifiers, pooled (12 seed-classifier pairs), with exact Wilcoxon;
3. TabPFN alone on the locked fold, with the TabPFN train-on-real reference.

Outputs in results/rebuild/tabpfn/: tabpfn_comparisons.csv, tabpfn_locked.csv.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from analyze_nested import SEEDS, compare, pooled  # noqa: E402
from run_nested import TASKS  # noqa: E402
from sepaware.statistics import holm  # noqa: E402
from sepaware.study import ALL_FOLDS, nested_stage  # noqa: E402

warnings.filterwarnings("ignore", module="scipy.stats")
OUT = ROOT / "results" / "rebuild" / "tabpfn"
PRED = ROOT / "results" / "rebuild" / "_predictions" / "tabpfn"
OUTER = [nested_stage(k) for k in ALL_FOLDS]


def tabpfn_pooled(task: str, stages: list[str], method: str):
    out = {}
    for s in SEEDS:
        files = [np.load(PRED / task / f"{st}_s{s}.npz") for st in stages]
        out[(s, "TabPFN")] = (np.concatenate([f["y_test"] for f in files]).astype(int),
                              np.concatenate([f["test_groups"] for f in files]),
                              np.concatenate([f[f"{method}__TabPFN__prediction"] for f in files]).astype(int),
                              np.concatenate([f[f"{method}__TabPFN__probability"] for f in files]))
    return out


def main() -> None:
    rows, locked = [], []
    for t, task in enumerate(TASKS):
        tab = {m: tabpfn_pooled(task, OUTER, m) for m in ("sepaware", "standard")}
        old = {m: pooled(task, OUTER, m) for m in ("sepaware", "standard")}
        y_old = next(iter(old["standard"].values()))[0]
        assert all(np.array_equal(v[0], y_old) for v in tab["standard"].values()), "test rows misaligned"
        both = {m: {**old[m], **tab[m]} for m in old}
        rows.append({"analysis": "tabpfn_only", **compare(task, "sepaware", tab["sepaware"], "standard", tab["standard"],
                                                          20261126 + 10 * t)})
        rows.append({"analysis": "four_classifiers", **compare(task, "sepaware", both["sepaware"], "standard",
                                                               both["standard"], 20261126 + 10 * t + 1)})
        lk = {m: tabpfn_pooled(task, ["locked"], m) for m in ("sepaware", "standard")}
        rec = compare(task, "sepaware", lk["sepaware"], "standard", lk["standard"], 20261126 + 100 + t)
        trtr = OUT / "trtr" / task / "scores.csv"
        if trtr.exists():
            r = pd.read_csv(trtr).iloc[0]
            rec.update({"trtr_minority_f1": r.minority_f1, "trtr_macro_f1": r.macro_f1, "trtr_auprc": r.auprc})
        locked.append(rec)
    comps = pd.DataFrame(rows)
    comps["p_holm"] = comps.groupby("analysis").p_record_swap.transform(lambda s: holm(s.values))
    comps["p_holm_wilcoxon"] = comps.groupby("analysis").p_wilcoxon.transform(lambda s: holm(s.values))
    comps["p_holm_wilcoxon_macro"] = comps.groupby("analysis").p_wilcoxon_macro.transform(lambda s: holm(s.values))
    locked = pd.DataFrame(locked)
    locked["p_holm"] = holm(locked.p_record_swap.values)
    comps.to_csv(OUT / "tabpfn_comparisons.csv", index=False)
    locked.to_csv(OUT / "tabpfn_locked.csv", index=False)
    cols = ["analysis", "task", "n_test", "reference_minority_f1", "method_minority_f1", "difference_minority_f1",
            "ci_low", "ci_high", "wins", "losses", "p_holm", "p_holm_wilcoxon", "reference_macro_f1", "method_macro_f1",
            "macro_wins", "p_holm_wilcoxon_macro", "reference_auprc", "method_auprc"]
    pd.set_option("display.width", 250)
    print(comps[cols].round(4).to_string())
    print(locked.drop(columns=["method", "reference"]).round(4).to_string())


if __name__ == "__main__":
    main()
