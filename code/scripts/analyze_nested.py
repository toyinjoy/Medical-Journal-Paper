#!/usr/bin/env python3
"""Apply the nested-CV selection rule and evaluate (experiments/protocol/NESTED_CV_PROTOCOL.md).

1. For each outer fold k, score every candidate on pooled inner-test predictions
   (inner stages only) and pick one configuration with the written rule.
2. Pool outer-test predictions over k = 0..4 and compare the selected SepAware,
   the frozen SepAware and Standard CTGAN per task.

Outputs in results/rebuild/nested/: selection_rule.csv, nested_summary.csv,
nested_comparisons.csv, locked_fold_comparisons.csv, nested_decision.json.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import CANDIDATES, TASKS  # noqa: E402
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, prediction_swap_test  # noqa: E402
from sepaware.study import ALL_FOLDS, nested_stage  # noqa: E402

warnings.filterwarnings("ignore", module="scipy.stats")
OUT = ROOT / "results" / "rebuild" / "nested"
PRED = ROOT / "results" / "rebuild" / "_predictions" / "nested"
SEEDS = (0, 1, 2)
TIE = 0.005
TIE_ORDER = ["separability_only", "separability_minority", "pareto_rs", "sepaware_no_repair", "sepaware_minority"]
PERMUTATIONS, REPLICATES = 10000, 5000


def load(task: str, stage: str, seed: int):
    return np.load(PRED / task / f"{stage}_s{seed}.npz")


def pooled(task: str, stages: list[str], method: str):
    """Per (seed, classifier): concatenated predictions and probabilities over the given stages."""
    out = {}
    for s in SEEDS:
        files = [load(task, st, s) for st in stages]
        y = np.concatenate([f["y_test"] for f in files]).astype(int)
        groups = np.concatenate([f["test_groups"] for f in files])
        for c in CLASSIFIERS:
            out[(s, c)] = (y, groups, np.concatenate([f[f"{method}__{c}__prediction"] for f in files]).astype(int),
                           np.concatenate([f[f"{method}__{c}__probability"] for f in files]))
    return out


def minority(y, p):
    return f1_score(y, p, pos_label=1, zero_division=0)


def choose(scores: dict[str, float]) -> str:
    best = max(scores.values())
    near = [m for m, v in scores.items() if v >= best - TIE]
    if "sepaware" in near:
        return "sepaware"
    return next(m for m in TIE_ORDER if m in near)


def selection_rule() -> tuple[pd.DataFrame, dict[int, str]]:
    rows, chosen = [], {}
    for k in ALL_FOLDS:
        inner = [nested_stage(k, j) for j in ALL_FOLDS if j != k]
        diffs = {m: [] for m in CANDIDATES}
        for task in TASKS:
            std = pooled(task, inner, "standard")
            base = np.mean([minority(y, p) for (y, _, p, _) in std.values()])
            for m in CANDIDATES:
                val = np.mean([minority(y, p) for (y, _, p, _) in pooled(task, inner, m).values()])
                diffs[m].append(val - base)
                rows.append({"outer_fold": k, "task": task, "method": m, "inner_pooled_minority_f1": val,
                             "inner_pooled_standard_minority_f1": base, "difference": val - base})
        scores = {m: float(np.mean(v)) for m, v in diffs.items()}
        chosen[k] = choose(scores)
        for m, v in scores.items():
            rows.append({"outer_fold": k, "task": "MEAN", "method": m, "difference": v, "selected": m == chosen[k]})
    return pd.DataFrame(rows), chosen


def outer_predictions(task: str, chosen: dict[int, str]):
    """Pooled outer predictions; 'selected' uses each fold's chosen configuration."""
    methods = ["standard"] + CANDIDATES
    per = {m: pooled(task, [nested_stage(k) for k in ALL_FOLDS], m) for m in methods}
    sel = {}
    for key in per["standard"]:
        parts_p, parts_q = [], []
        for k in ALL_FOLDS:
            f = load(task, nested_stage(k), key[0])
            m = chosen[k]
            parts_p.append(f[f"{m}__{key[1]}__prediction"].astype(int)); parts_q.append(f[f"{m}__{key[1]}__probability"])
        y, g = per["standard"][key][:2]
        sel[key] = (y, g, np.concatenate(parts_p), np.concatenate(parts_q))
    per["selected"] = sel
    return per


def compare(task, a_name, a, b_name, b, seed):
    keys = sorted(a)
    y, groups = a[keys[0]][0], a[keys[0]][1]
    pa = [a[k][2] for k in keys]; pb = [b[k][2] for k in keys]
    fa = np.array([minority(y, p) for p in pa]); fb = np.array([minority(y, p) for p in pb])
    ma = np.array([f1_score(y, p, average="macro") for p in pa]); mb = np.array([f1_score(y, p, average="macro") for p in pb])
    aa = np.array([average_precision_score(y, a[k][3]) for k in keys]); ab = np.array([average_precision_score(y, b[k][3]) for k in keys])
    _, p_rec = prediction_swap_test(y, pb, pa, permutations=PERMUTATIONS, seed=seed)
    _, p_grp = prediction_swap_test(y, pb, pa, permutations=PERMUTATIONS, seed=seed, groups=groups)
    lo, hi = group_bootstrap(y, pb, pa, groups, replicates=REPLICATES, seed=seed)
    d = fa - fb
    p_w = 1.0 if np.allclose(d, 0) else wilcoxon(fa, fb, method="exact").pvalue
    dm = ma - mb
    p_wm = 1.0 if np.allclose(dm, 0) else wilcoxon(ma, mb, method="exact").pvalue
    return {"task": task, "method": a_name, "reference": b_name, "n_test": len(y), "n_positive": int(y.sum()),
            "method_minority_f1": fa.mean(), "reference_minority_f1": fb.mean(), "difference_minority_f1": d.mean(),
            "ci_low": lo, "ci_high": hi, "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "p_record_swap": p_rec, "p_group_swap": p_grp, "p_wilcoxon": p_w,
            "method_macro_f1": ma.mean(), "reference_macro_f1": mb.mean(), "difference_macro_f1": dm.mean(),
            "macro_wins": int((dm > 0).sum()), "p_wilcoxon_macro": p_wm,
            "method_auprc": aa.mean(), "reference_auprc": ab.mean(), "difference_auprc": (aa - ab).mean()}


def main() -> None:
    rule, chosen = selection_rule()
    rule.to_csv(OUT / "selection_rule.csv", index=False)
    summary, comps, locked = [], [], []
    for t_index, task in enumerate(TASKS):
        per = outer_predictions(task, chosen)
        for m, preds in per.items():
            y = next(iter(preds.values()))[0]
            summary.append({"task": task, "method": m,
                            "minority_f1": np.mean([minority(y, v[2]) for v in preds.values()]),
                            "macro_f1": np.mean([f1_score(y, v[2], average="macro") for v in preds.values()]),
                            "auprc": np.mean([average_precision_score(y, v[3]) for v in preds.values()])})
        for i, (a, b) in enumerate([("selected", "standard"), ("sepaware", "standard"), ("selected", "sepaware")]):
            comps.append(compare(task, a, per[a], b, per[b], 20261125 + 10 * t_index + i))
        fold0 = {m: pooled(task, ["locked"], m if m != "selected" else chosen[0]) for m in ("standard", "selected")}
        locked.append(compare(task, f"selected:{chosen[0]}", fold0["selected"], "standard", fold0["standard"],
                              20261125 + 100 + t_index))
    comps = pd.DataFrame(comps)
    comps["p_holm"] = comps.groupby(["method", "reference"]).p_record_swap.transform(lambda s: holm(s.values))
    comps["p_holm_macro_wilcoxon"] = comps.groupby(["method", "reference"]).p_wilcoxon_macro.transform(lambda s: holm(s.values))
    locked = pd.DataFrame(locked)
    locked["p_holm"] = holm(locked.p_record_swap.values)
    pd.DataFrame(summary).to_csv(OUT / "nested_summary.csv", index=False)
    comps.to_csv(OUT / "nested_comparisons.csv", index=False)
    locked.to_csv(OUT / "locked_fold_comparisons.csv", index=False)
    (OUT / "nested_decision.json").write_text(json.dumps({"selected_by_outer_fold": chosen}, indent=2) + "\n")
    pd.set_option("display.width", 250)
    print("chosen:", chosen)
    print(rule[rule.task == "MEAN"].pivot(index="method", columns="outer_fold", values="difference").round(4))
    print(pd.DataFrame(summary).pivot(index="task", columns="method", values="minority_f1").round(3))
    print(pd.DataFrame(summary).pivot(index="task", columns="method", values="macro_f1").round(3))
    print(comps.round(4).to_string())
    print(locked.round(4).to_string())


if __name__ == "__main__":
    main()
