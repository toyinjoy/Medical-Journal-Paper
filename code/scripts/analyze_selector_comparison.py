#!/usr/bin/env python3
"""Analysis of the selector comparison (experiments/protocol/SELECTOR_COMPARISON_PROTOCOL.md).

    python code/scripts/analyze_selector_comparison.py                 # development tasks
    SEPAWARE_REBUILD_OUT=results/brfss python code/scripts/analyze_selector_comparison.py \
        --tasks brfss_obesity brfss_smoking --strongest <arm chosen on the development tasks>

Outputs in <OUT>/selector/: selector_absolute.csv, selector_contrasts.csv, selector_locked.csv,
selector_selection.csv, selector_coverage.csv, selector_timing.csv, selector_reproduction.csv,
selector_decision.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

import analyze_nested  # noqa: E402
from analyze_nested import compare, pooled  # noqa: E402
from run_nested import TASKS  # noqa: E402
from run_selector_comparison import BASE, METHODS, OUT, PRED, STAGES  # noqa: E402
from sepaware.statistics import holm  # noqa: E402

warnings.filterwarnings("ignore")
analyze_nested.PRED = PRED
FILTERS = ["margin_only", "confidence_only", "relabel_random", "hansen_no_hard"]
ALPHA = 0.05


def absolute(task: str, per: dict) -> list[dict]:
    rows = []
    for m, preds in per.items():
        f1 = [f1_score(y, p, pos_label=1, zero_division=0) for (y, _, p, _) in preds.values()]
        macro = [f1_score(y, p, average="macro", zero_division=0) for (y, _, p, _) in preds.values()]
        ap = [average_precision_score(y, q) for (y, _, _, q) in preds.values()]
        y = next(iter(preds.values()))[0]
        rows.append({"task": task, "method": m, "n_test": len(y), "n_positive": int(y.sum()),
                     "minority_f1": float(np.mean(f1)), "minority_f1_sd": float(np.std(f1, ddof=1)),
                     "macro_f1": float(np.mean(macro)), "auprc": float(np.mean(ap)),
                     "prevalence": float(y.mean()), "all_positive_f1": float(2 * y.mean() / (1 + y.mean()))})
    return rows


def contrasts(task: str, per: dict, against: list[str], seed: int) -> list[dict]:
    rows = []
    for m in against:
        r = compare(task, "sepaware", per["sepaware"], m, per[m], seed)
        keys = sorted(per[m])
        y = per[m][keys[0]][0]
        aa = np.array([average_precision_score(y, per["sepaware"][k][3]) for k in keys])
        ab = np.array([average_precision_score(y, per[m][k][3]) for k in keys])
        r["p_wilcoxon_auprc"] = 1.0 if np.allclose(aa, ab) else float(wilcoxon(aa, ab, method="exact").pvalue)
        rows.append(r)
    return rows


def decide(table: pd.DataFrame, strongest: str) -> dict:
    sub = table[table.reference == strongest]
    better = ((sub.ci_low > 0) & (sub.p_holm < ALPHA)).sum()
    worse = ((sub.ci_high < 0) & (sub.p_holm < ALPHA)).sum()
    if better >= 3 and worse == 0:
        verdict = "sepaware_adds"
    elif better <= 1:
        verdict = "filter_matches_or_beats"
    else:
        verdict = "mixed"
    return {"strongest_filter": strongest, "tasks_sepaware_better": int(better), "tasks_sepaware_worse": int(worse),
            "verdict": verdict}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=TASKS)
    p.add_argument("--strongest", help="BRFSS only: the strongest filter chosen on the development tasks")
    args = p.parse_args()
    units = sorted((OUT / "units").glob("*/*/s*/provenance.json"))
    prov = [json.loads(u.read_text()) for u in units]
    repro = pd.DataFrame([{"task": q["task"], "stage": q["stage"], "seed_index": q["seed_index"],
                           "reproduced": q["reproduced"],
                           "max_abs_diff": max(q["max_abs_probability_diff"].values(), default=np.nan)} for q in prov])
    expected = len(args.tasks) * len(STAGES) * 3
    have = repro[repro.task.isin(args.tasks)]
    if len(have) != expected:
        raise SystemExit(f"{len(have)} of {expected} units complete")

    abs_rows, con_rows, locked_rows = [], [], []
    for i, task in enumerate(args.tasks):
        per = {m: pooled(task, STAGES, m) for m in METHODS}
        abs_rows += absolute(task, per)
        con_rows += contrasts(task, per, [m for m in METHODS if m != "sepaware"], seed=1000 + i)
        fold0 = {m: pooled(task, ["locked"], m) for m in METHODS}
        locked_rows += [dict(r, design="locked") for r in absolute(task, fold0)]
    table = pd.DataFrame(con_rows)
    for col, out in (("p_group_swap", "p_holm"), ("p_record_swap", "p_holm_record")):
        table[out] = np.nan
        for ref, idx in table.groupby("reference").groups.items():
            table.loc[idx, out] = holm(table.loc[idx, col].to_numpy())
    absolute_table = pd.DataFrame(abs_rows)

    if args.strongest:
        strongest = args.strongest
        if strongest not in FILTERS:
            raise SystemExit(f"--strongest must be one of {FILTERS}")
    else:
        means = absolute_table[absolute_table.method.isin(FILTERS)].groupby("method").minority_f1.mean()
        strongest = str(means.idxmax())
    decision = decide(table, strongest) if not args.strongest else {"strongest_filter": strongest}
    decision["tasks"] = args.tasks
    decision["units_reproduced"] = int(have.reproduced.sum()); decision["units"] = int(len(have))

    sel = pd.concat([pd.read_csv(u.parent / "selection.csv") for u in units])
    sel = sel[sel.task.isin(args.tasks)]
    cov = pd.concat([pd.read_csv(u.parent / "coverage.csv") for u in units])
    cov = cov[cov.task.isin(args.tasks)]
    timing = pd.DataFrame([{"task": q["task"], "stage": q["stage"], "seed_index": q["seed_index"], **q["timing"]}
                           for q in prov if q["task"] in args.tasks])
    sel_summary = sel.groupby(["task", "method", "label"]).mean(numeric_only=True).drop(columns="seed_index").reset_index()
    cov_summary = cov.groupby(["task", "method"]).mean(numeric_only=True).drop(columns="seed_index").reset_index()

    dest = OUT
    absolute_table.to_csv(dest / "selector_absolute.csv", index=False)
    table.to_csv(dest / "selector_contrasts.csv", index=False)
    pd.DataFrame(locked_rows).to_csv(dest / "selector_locked.csv", index=False)
    sel_summary.to_csv(dest / "selector_selection.csv", index=False)
    cov_summary.to_csv(dest / "selector_coverage.csv", index=False)
    timing.groupby("task").mean(numeric_only=True).drop(columns="seed_index").to_csv(dest / "selector_timing.csv")
    repro.to_csv(dest / "selector_reproduction.csv", index=False)
    (dest / "selector_decision.json").write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
