#!/usr/bin/env python3
"""Aggregate run_pipeline.py outputs.

  analyze_pipeline.py dev     -> applies the frozen development rule, writes experiments/protocol/dev_decision.json
  analyze_pipeline.py locked  -> locked inference, TRTR/chance references, ablations, overlap, comparison with
                                 results/ctgan_locked, results/rebuild/locked/*.csv
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, mean_pair_difference, prediction_swap_test  # noqa: E402

OUT = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
PRED = OUT / "_predictions"
PROTOCOL = ROOT / "experiments" / "protocol"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
PRIMARY_CANDIDATES = ["sepaware", "sepaware_no_repair", "pareto_rs", "weighted_rsa"]
BUDGETS = [30, 100, 300]
TIE = 0.005
METRICS = ["minority_f1", "macro_f1", "minority_precision", "minority_recall", "balanced_accuracy", "auprc", "auroc",
           "brier", "ece", "calibration_intercept", "calibration_slope", "threshold", "test_predicted_positive_rate"]
OLD_NAME = {"covid": "covid_mortality", "vigitel": "vigitel_obesity", "vigitel_smoking": "vigitel_smoking",
            "kidney_mortality": "kidney_mortality"}


def git_head() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_scores(stage: str) -> pd.DataFrame:
    files = sorted((OUT / stage / "units").glob("*/*/scores.csv"))
    if not files:
        raise SystemExit(f"No unit scores for stage {stage}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def load_glob(stage: str, pattern: str) -> pd.DataFrame:
    files = sorted((OUT / stage).glob(pattern))
    return pd.concat([pd.read_csv(f).assign(_file=str(f.relative_to(OUT))) for f in files], ignore_index=True) if files else pd.DataFrame()


def completeness(scores: pd.DataFrame, stage: str) -> None:
    expected = len(TASKS) * len(BUDGETS) * 3
    units = scores.groupby(["task", "epochs", "seed_index"]).ngroups
    if units != expected:
        raise SystemExit(f"{stage}: {units} of {expected} units complete; refusing to analyze a partial run")


# --------------------------------------------------------------------------- development

def dev() -> None:
    decision_path = PROTOCOL / "dev_decision.json"
    if decision_path.exists():
        raise SystemExit("dev_decision.json already exists; the development decision is final.")
    scores = load_scores("dev"); completeness(scores, "dev")
    methods = scores[scores.pool.eq("methods")]
    task_means = methods.groupby(["epochs", "variant", "task"]).minority_f1.mean().unstack("task")
    standard = task_means.xs("standard", level="variant")
    table = []
    for (epochs, variant), row in task_means.iterrows():
        gains = row - standard.loc[epochs]
        table.append({"epochs": epochs, "variant": variant, "candidate": variant in PRIMARY_CANDIDATES,
                      "score_mean_task_minority_f1": float(row[TASKS].mean()),
                      **{f"minority_f1__{t}": float(row[t]) for t in TASKS},
                      **{f"gain_vs_standard__{t}": float(gains[t]) for t in TASKS}})
    table = pd.DataFrame(table)
    cand = table[table.candidate].copy()
    best = cand.score_mean_task_minority_f1.max()
    cand["tied_with_best"] = cand.score_mean_task_minority_f1 >= best - TIE
    cand["variant_rank"] = cand.variant.map({v: i for i, v in enumerate(PRIMARY_CANDIDATES)})
    chosen = cand[cand.tied_with_best].sort_values(["epochs", "variant_rank"]).iloc[0]
    (OUT / "dev").mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "dev" / "dev_candidate_table.csv", index=False)
    summary = methods.groupby(["task", "epochs", "variant"])[METRICS].mean().reset_index()
    summary.to_csv(OUT / "dev" / "dev_summary.csv", index=False)
    trtr = load_glob("dev", "trtr/*/*/scores.csv")
    if len(trtr):
        trtr.groupby("task")[METRICS].mean().reset_index().to_csv(OUT / "dev" / "dev_trtr_summary.csv", index=False)
    decision = {
        "rule": "REBUILD_PROTOCOL.md §3: maximize the equal-weight mean over four tasks of the mean development "
                "minority-F1 (9 models per task) among budgets {30,100,300} x variants "
                f"{PRIMARY_CANDIDATES}; candidates within {TIE} of the best are tied; prefer smaller budget, then list order.",
        "chosen_epochs": int(chosen.epochs), "chosen_variant": str(chosen.variant),
        "chosen_score": float(chosen.score_mean_task_minority_f1), "best_score": float(best),
        "tied_candidates": cand[cand.tied_with_best][["epochs", "variant", "score_mean_task_minority_f1"]].to_dict("records"),
        "candidates": cand.drop(columns=["candidate", "variant_rank"]).to_dict("records"),
        "code_commit": git_head(),
    }
    PROTOCOL.mkdir(parents=True, exist_ok=True)
    decision_path.write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps({k: decision[k] for k in ("chosen_epochs", "chosen_variant", "chosen_score", "tied_candidates")}, indent=2))


# --------------------------------------------------------------------------- locked

def predictions(stage: str, task: str, epochs: int, method: str):
    y = groups = None; out = []
    for seed in range(3):
        with np.load(PRED / stage / task / f"e{epochs}_s{seed}.npz", allow_pickle=False) as a:
            if y is None:
                y = a["y_test"].astype(int); groups = a["test_groups"]
            for c in CLASSIFIERS:
                out.append(a[f"{method}__{c}__prediction"].astype(int))
    return y, groups, out


def infer(stage: str, task: str, epochs: int, method: str, seed: int) -> dict:
    y, groups, std = predictions(stage, task, epochs, "methods__standard")
    _, _, sep = predictions(stage, task, epochs, method)
    observed, p_record = prediction_swap_test(y, std, sep, permutations=10000, seed=seed)
    _, p_group = prediction_swap_test(y, std, sep, permutations=10000, seed=seed + 1, groups=groups)
    lo, hi = group_bootstrap(y, std, sep, groups, replicates=5000, seed=seed + 2)
    mlo, mhi = group_bootstrap(y, std, sep, groups, replicates=5000, seed=seed + 3, metric="macro")
    return {"observed_mean_difference_minority_f1": observed, "p_record_swap": p_record, "p_group_swap": p_group,
            "ci_low": lo, "ci_high": hi, "macro_f1_ci_low": mlo, "macro_f1_ci_high": mhi,
            "check_macro_difference": mean_pair_difference(y, std, sep, "macro")}


def locked() -> None:
    decision = json.loads((PROTOCOL / "dev_decision.json").read_text())
    E, V = decision["chosen_epochs"], decision["chosen_variant"]
    scores = load_scores("locked"); completeness(scores, "locked")
    dest = OUT / "locked"
    trtr = load_glob("locked", "trtr/*/*/scores.csv"); chance = load_glob("locked", "trtr/*/s0/chance.csv")
    chance = chance.drop(columns=["_file", "stage"]).set_index("task")

    summary = scores.groupby(["task", "epochs", "method"])[METRICS].mean().reset_index()
    summary.to_csv(dest / "locked_summary_all.csv", index=False)
    scores.groupby(["task", "epochs", "method", "classifier"])[METRICS].mean().reset_index().to_csv(dest / "locked_by_classifier.csv", index=False)
    trtr_summary = trtr.groupby("task")[METRICS].mean()
    trtr_summary.reset_index().to_csv(dest / "trtr_summary.csv", index=False)
    chance.reset_index().to_csv(dest / "chance_references.csv", index=False)

    # paired differences per model, all comparisons vs Standard at the same budget
    std = scores[scores.method.eq("methods__standard")]
    keys = ["task", "epochs", "seed_index", "classifier"]
    rows = []
    for method in sorted(scores.method.unique()):
        if method == "methods__standard":
            continue
        other = scores[scores.method.eq(method)]
        paired = other.merge(std, on=keys, suffixes=("", "_std"), validate="one_to_one")
        for (task, epochs), g in paired.groupby(["task", "epochs"]):
            d = g.minority_f1 - g.minority_f1_std
            rows.append({"task": task, "epochs": epochs, "method": method,
                         "primary": bool(epochs == E and method == f"methods__{V}"),
                         "standard_minority_f1": g.minority_f1_std.mean(), "method_minority_f1": g.minority_f1.mean(),
                         "mean_difference_minority_f1": d.mean(), "paired_wins": int((d > 0).sum()), "paired_losses": int((d < 0).sum()),
                         **{f"mean_difference_{m}": float((g[m] - g[f"{m}_std"]).mean()) for m in
                            ("macro_f1", "auprc", "balanced_accuracy", "brier", "ece", "calibration_slope")}})
    comp = pd.DataFrame(rows)
    inference = []
    for i, r in comp.iterrows():
        inference.append(infer("locked", r.task, int(r.epochs), r.method, 20261124 + 97 * TASKS.index(r.task) + i))
    comp = pd.concat([comp, pd.DataFrame(inference)], axis=1)
    primary = comp.primary
    comp.loc[primary, "p_holm"] = holm(comp.loc[primary, "p_record_swap"].to_numpy())
    comp["p_holm_within_cell"] = np.nan
    for (epochs, method), idx in comp.groupby(["epochs", "method"]).groups.items():
        comp.loc[idx, "p_holm_within_cell"] = holm(comp.loc[idx, "p_record_swap"].to_numpy())
    comp.to_csv(dest / "locked_comparisons.csv", index=False)

    prim = comp[primary].set_index("task")
    rule = {t: bool(prim.loc[t, "mean_difference_minority_f1"] > 0 and prim.loc[t, "mean_difference_macro_f1"] > 0
                    and prim.loc[t, "paired_wins"] >= 6 and prim.loc[t, "p_holm"] < 0.05)
            for t in ("vigitel_obesity", "vigitel_smoking")}
    (dest / "locked_decision.json").write_text(json.dumps({
        "chosen_epochs": E, "chosen_variant": V, "vigitel_rule": rule, "operating_regime_confirmed": all(rule.values()),
        "success_rule": "both Vigitel tasks: positive minority-F1 and Macro-F1 differences, >=6/9 wins, Holm p<.05",
        "code_commit": git_head()}, indent=2) + "\n")

    # references and utility-gap recovery
    ref = []
    for task in TASKS:
        pi = chance.loc[task, "prevalence"]
        tr = trtr_summary.loc[task]
        for (epochs, method), g in summary[summary.task.eq(task)].groupby(["epochs", "method"]):
            row = g.iloc[0]
            ref.append({"task": task, "epochs": epochs, "method": method, "prevalence": pi,
                        "all_positive_minority_f1": chance.loc[task, "all_positive_minority_f1"],
                        "trtr_minority_f1": tr.minority_f1, "trtr_auprc": tr.auprc,
                        "minority_f1": row.minority_f1, "auprc": row.auprc,
                        "gap_recovery_minority_f1": (row.minority_f1 - pi) / (tr.minority_f1 - pi),
                        "gap_recovery_auprc": (row.auprc - pi) / (tr.auprc - pi)})
    pd.DataFrame(ref).to_csv(dest / "utility_gap_recovery.csv", index=False)

    # overlap and timing
    overlap = load_glob("locked", "units/*/*/overlap.csv")
    meta = overlap._file.str.extract(r"units/(?P<task>[^/]+)/e(?P<epochs>\d+)_s(?P<seed_index>\d)")
    overlap = pd.concat([overlap.drop(columns="_file"), meta.astype({"epochs": int, "seed_index": int})], axis=1)
    overlap.groupby(["task", "epochs", "pool", "variant", "label", "selection"])[
        ["pool_size", "selected", "shared", "expected_shared", "jaccard", "expected_jaccard"]].mean().reset_index().to_csv(
        dest / "selection_overlap.csv", index=False)
    selection = load_glob("locked", "units/*/*/selection.csv")
    meta = selection._file.str.extract(r"units/(?P<task>[^/]+)/e(?P<epochs>\d+)_s(?P<seed_index>\d)")
    selection = pd.concat([selection.drop(columns="_file"), meta.astype({"epochs": int, "seed_index": int})], axis=1)
    selection.groupby(["task", "epochs", "pool", "variant", "label"])[
        ["quota", "pool_size", "repair_fraction", "diversity_ratio", "exact_duplicate_fraction"]].mean().reset_index().to_csv(
        dest / "selection_diagnostics.csv", index=False)
    prov = [json.loads(p.read_text()) for p in sorted((OUT / "locked" / "units").glob("*/*/provenance.json"))]
    timing = pd.DataFrame(prov)[["task", "epochs", "seed_index", "fit_seconds", "sample_seconds", "geometry_seconds",
                                 "train_n", "test_n", "train_positives", "pool_n0", "pool_n1", "quota_n0", "quota_n1"]]
    decide = scores.groupby(["task", "epochs", "seed_index", "method"]).decide_seconds.first().unstack("method")
    timing = timing.merge(decide[["methods__standard", "methods__sepaware"]].rename(
        columns=lambda c: c.replace("methods__", "decide_seconds_")).reset_index(), on=["task", "epochs", "seed_index"])
    timing.to_csv(dest / "timing.csv", index=False)

    # comparison with the original locked run
    old = pd.read_csv(ROOT / "results" / "ctgan_locked" / "locked_summary.csv")
    old_inf = pd.read_csv(ROOT / "results" / "ctgan_locked" / "locked_inference.csv")
    old["task"] = old.dataset.map(OLD_NAME); old_inf["task"] = old_inf.dataset.map(OLD_NAME)
    cmp_rows = []
    for task in TASKS:
        o_std = old[(old.task == task) & (old.method == "standard_ctgan")].iloc[0]
        o_sep = old[(old.task == task) & (old.method == "threshold_aware_sepaware")].iloc[0]
        oi = old_inf[old_inf.task == task].iloc[0]
        for epochs in BUDGETS:
            s = summary[(summary.task == task) & (summary.epochs == epochs)].set_index("method")
            c = comp[(comp.task == task) & (comp.epochs == epochs)].set_index("method")
            for label, method in (("new_methods_pool", f"methods__{V}"), ("new_legacy_pool", "legacy__sepaware")):
                cmp_rows.append({"task": task, "epochs": epochs, "new_selector": label,
                                 "old_standard_minority_f1": o_std.minority_f1, "new_standard_minority_f1": s.loc["methods__standard", "minority_f1"],
                                 "old_sepaware_minority_f1": o_sep.minority_f1, "new_sepaware_minority_f1": s.loc[method, "minority_f1"],
                                 "old_difference": oi.mean_difference_minority_f1, "new_difference": c.loc[method, "mean_difference_minority_f1"],
                                 "old_ci": f"[{oi.ci_low:.3f}, {oi.ci_high:.3f}]", "new_ci": f"[{c.loc[method, 'ci_low']:.3f}, {c.loc[method, 'ci_high']:.3f}]",
                                 "old_wins": int(oi.paired_model_wins), "new_wins": int(c.loc[method, "paired_wins"]),
                                 "old_p_holm": oi.p_holm, "new_p_record": c.loc[method, "p_record_swap"],
                                 "old_standard_auprc": o_std.auprc, "new_standard_auprc": s.loc["methods__standard", "auprc"],
                                 "old_sepaware_auprc": o_sep.auprc, "new_sepaware_auprc": s.loc[method, "auprc"]})
    pd.DataFrame(cmp_rows).to_csv(dest / "comparison_with_ctgan_locked.csv", index=False)
    print(json.loads((dest / "locked_decision.json").read_text()))


def main():
    p = argparse.ArgumentParser(); p.add_argument("stage", choices=["dev", "locked"]); a = p.parse_args()
    dev() if a.stage == "dev" else locked()


if __name__ == "__main__":
    main()
