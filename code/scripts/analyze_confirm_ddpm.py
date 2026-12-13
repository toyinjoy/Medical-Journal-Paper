#!/usr/bin/env python3
"""Tests and decision rules of the confirmatory TabDDPM experiments
(experiments/protocol/CONFIRMATORY_DIFFUSION_PROTOCOL.md). Main venv; reads saved predictions only.

    .venv/bin/python code/scripts/analyze_confirm_ddpm.py              # A and B, whatever is complete
    .venv/bin/python code/scripts/analyze_confirm_ddpm.py --experiment A

Pooling: for a contrast over several outer folds, each (seed, classifier) model contributes its
predictions on every fold's test records (each record tested once). A seed enters a pooled contrast
only if all its units for those folds are scored; a seed with an excluded or missing unit is dropped
together with its paired real-data models and listed in confirm_exclusions.csv.

Inference (9 model pairs kept together, conditional on the fitted models):
- minority-class F1 and macro-F1: group-level paired swap test (feature-profile groups, 10,000
  permutations; the test of the protocol), record-level swap (descriptive), group-bootstrap 95% CI
  (5,000 replicates);
- AUPRC: mean paired difference, group-bootstrap 95% CI (5,000 replicates; decision rule (ii)) and
  group-level swap test on within-model rank percentiles (audit_benchmarks.ap_swap_test).

Families: A primary = one contrast, no adjustment; A secondary = 4 contrasts, Holm within metric.
B primary = 6 contrasts (2 tasks x n = 250/500/1,000), Holm within metric; B secondary = Holm within
metric across all B secondary contrasts.

Outputs (results/rebuild/confirm_ddpm/): confirm_contrasts.csv, confirm_summary.csv,
confirm_per_fold.csv, confirm_decisions.csv, confirm_diagnostics.csv, confirm_timing.csv,
confirm_exclusions.csv, REPORT.md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from audit_benchmarks import ap_swap_test, ap_weighted, group_weights  # noqa: E402
from confirm_common import (ALL_STAGES, ARMS, OUT, POOLS, PRED, SEEDS, SIZES, TASK_A, TASKS_B,  # noqa: E402
                            UNITS, UNTOUCHED_STAGES, size_tag, stable_seed, unit_name)
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, prediction_swap_test  # noqa: E402

warnings.filterwarnings("ignore")
TEST_BASE = 20261213
PERMUTATIONS, REPLICATES = 10000, 5000
ALPHA = 0.05
EXCLUSIONS: list[dict] = []


# --------------------------------------------------------------------------- loading

def unit_status(task, stage, size, seed) -> str:
    done = UNITS / unit_name(task, stage, size, seed) / "complete.json"
    return json.loads(done.read_text())["status"] if done.exists() else "missing"


def pooled(task: str, size, stages, context: str):
    """y, groups, {arm: [predictions]}, {arm: [probabilities]}, seeds used; None if no seed is complete."""
    seeds, files = [], []
    for s in SEEDS:
        status = {st: unit_status(task, st, size, s) for st in stages}
        if all(v == "complete" for v in status.values()):
            seeds.append(s); files.append([np.load(PRED / f"{unit_name(task, st, size, s)}.npz") for st in stages])
        else:
            EXCLUSIONS.append({"context": context, "task": task, "size": str(size), "seed_index": s,
                               "stages": " ".join(f"{st}:{v}" for st, v in status.items() if v != "complete")})
    if not seeds:
        return None
    y = np.concatenate([f["y_test"] for f in files[0]]).astype(int)
    g = np.concatenate([f["test_groups"] for f in files[0]])
    ids = np.concatenate([f["test_row_ids"] for f in files[0]])
    preds = {a: [] for a in ARMS}; probs = {a: [] for a in ARMS}
    for stage_files in files:
        assert np.array_equal(ids, np.concatenate([f["test_row_ids"] for f in stage_files])), "test rows misaligned"
        for c in CLASSIFIERS:
            for a in ARMS:
                preds[a].append(np.concatenate([f[f"{a}__{c}__prediction"] for f in stage_files]).astype(int))
                probs[a].append(np.concatenate([f[f"{a}__{c}__probability"] for f in stage_files]).astype(float))
    assert len(np.unique(ids)) == len(ids), "a test record appears twice"
    return y, g, preds, probs, seeds


# --------------------------------------------------------------------------- statistics

def benchmarks(y: np.ndarray) -> dict:
    p = float(y.mean())
    return {"n_test": len(y), "n_positive": int(y.sum()), "prevalence": p, "all_positive_f1": 2 * p / (1 + p),
            "random_f1": p}


def arm_summary(y, preds, probs) -> list[dict]:
    rows = []
    for a in ARMS:
        rows.append({"arm": a,
                     "minority_f1": np.mean([f1_score(y, q, zero_division=0) for q in preds[a]]),
                     "macro_f1": np.mean([f1_score(y, q, average="macro", zero_division=0) for q in preds[a]]),
                     "auprc": np.mean([average_precision_score(y, q) for q in probs[a]]),
                     "sensitivity": np.mean([recall_score(y, q, zero_division=0) for q in preds[a]]),
                     "precision": np.mean([precision_score(y, q, zero_division=0) for q in preds[a]]),
                     "predicted_positive_rate": np.mean([q.mean() for q in preds[a]])})
    return rows


def auprc_bootstrap(y, first: list, second: list, groups, seed: int) -> tuple[float, float]:
    values = []
    for w in group_weights(groups, REPLICATES, seed):
        values.append(np.mean([ap_weighted(a, y, w) - ap_weighted(b, y, w) for a, b in zip(first, second)], axis=0))
    values = np.concatenate(values)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def contrast(y, g, preds, probs, a: str, b: str, seed_parts) -> dict:
    """a minus b."""
    row = {}
    for metric in ("minority", "macro"):
        seed = stable_seed(TEST_BASE, *seed_parts, a, b, metric)
        diff, p_grp = prediction_swap_test(y, preds[b], preds[a], permutations=PERMUTATIONS, seed=seed, groups=g,
                                           metric=metric)
        _, p_rec = prediction_swap_test(y, preds[b], preds[a], permutations=PERMUTATIONS, seed=seed + 1, metric=metric)
        lo, hi = group_bootstrap(y, preds[b], preds[a], g, replicates=REPLICATES, seed=seed + 2, metric=metric)
        kw = {"average": "macro"} if metric == "macro" else {}
        per = [f1_score(y, u, zero_division=0, **kw) - f1_score(y, v, zero_division=0, **kw)
               for u, v in zip(preds[a], preds[b])]
        row.update({f"{metric}_diff": diff, f"{metric}_ci_low": lo, f"{metric}_ci_high": hi,
                    f"{metric}_p_group": p_grp, f"{metric}_p_record": p_rec,
                    f"{metric}_wins": int(np.sum(np.array(per) > 0)), f"{metric}_losses": int(np.sum(np.array(per) < 0))})
    seed = stable_seed(TEST_BASE, *seed_parts, a, b, "auprc")
    diff, p_grp = ap_swap_test(y, probs[a], probs[b], groups=g, permutations=PERMUTATIONS, seed=seed)
    lo, hi = auprc_bootstrap(y, probs[a], probs[b], g, seed + 2)
    per = [average_precision_score(y, u) - average_precision_score(y, v) for u, v in zip(probs[a], probs[b])]
    row.update({"auprc_diff": diff, "auprc_ci_low": lo, "auprc_ci_high": hi, "auprc_p_group": p_grp,
                "auprc_wins": int(np.sum(np.array(per) > 0)), "auprc_losses": int(np.sum(np.array(per) < 0))})
    return row


def add_holm(frame: pd.DataFrame, family_column: str) -> pd.DataFrame:
    for metric in ("minority", "macro", "auprc"):
        frame[f"{metric}_p_holm"] = np.nan
    for _, idx in frame.dropna(subset=["minority_p_group"]).groupby(family_column).groups.items():
        for metric in ("minority", "macro", "auprc"):
            frame.loc[idx, f"{metric}_p_holm"] = holm(frame.loc[idx, f"{metric}_p_group"].values)
    return frame


# --------------------------------------------------------------------------- experiments

def run_contrasts(specs: list[dict]):
    """specs: experiment, family, role, task, size, stages, label, a, b. Returns contrasts and summaries."""
    rows, summary, cache = [], [], {}
    for sp in specs:
        key = (sp["task"], sp["size"], tuple(sp["stages"]))
        if key not in cache:
            data = pooled(sp["task"], sp["size"], sp["stages"], sp["label"])
            cache[key] = data
            if data is not None:
                y, g, preds, probs, seeds = data
                for r in arm_summary(y, preds, probs):
                    summary.append({"task": sp["task"], "size": str(sp["size"]), "folds": sp["label"],
                                    "n_seeds": len(seeds), **benchmarks(y), **r})
        data = cache[key]
        base = {k: (str(v) if k == "size" else v) for k, v in sp.items() if k not in ("stages",)}
        if data is None:
            rows.append({**base, "n_seeds": 0, "note": "no complete seed"})
            continue
        y, g, preds, probs, seeds = data
        print(f"  {sp['experiment']} {sp['role']:9s} {sp['task']} {size_tag(sp['size'])} {sp['label']}: "
              f"{sp['a']} - {sp['b']}", flush=True)
        rows.append({**base, "n_seeds": len(seeds), "seeds": ",".join(map(str, seeds)), **benchmarks(y),
                     **contrast(y, g, preds, probs, sp["a"], sp["b"],
                                (sp["experiment"], sp["task"], size_tag(sp["size"]), sp["label"]))})
    return pd.DataFrame(rows), pd.DataFrame(summary)


def specs_a() -> list[dict]:
    u, al = list(UNTOUCHED_STAGES), list(ALL_STAGES)
    common = {"experiment": "A", "task": TASK_A, "size": "full"}
    out = [{**common, "family": "A_primary", "role": "primary", "stages": u, "label": "outer1-4",
            "a": "ddpm_sepaware", "b": "real"}]
    for stages, label, a, b in ((al, "outer0-4", "ddpm_sepaware", "real"), (u, "outer1-4", "ddpm_standard", "real"),
                                (u, "outer1-4", "ddpm_confidence", "real"), (u, "outer1-4", "ddpm_sepaware", "ddpm_standard")):
        out.append({**common, "family": "A_secondary", "role": "secondary", "stages": stages, "label": label, "a": a, "b": b})
    return out


def specs_b() -> list[dict]:
    al = list(ALL_STAGES); out = []
    for task in TASKS_B:
        for n in SIZES:
            out.append({"experiment": "B", "family": "B_primary", "role": "primary", "task": task, "size": n,
                        "stages": al, "label": "outer0-4", "a": "ddpm_sepaware", "b": "real"})
    for task in TASKS_B:
        out.append({"experiment": "B", "family": "B_secondary", "role": "secondary", "task": task, "size": "full",
                    "stages": al, "label": "outer0-4", "a": "ddpm_sepaware", "b": "real"})
        for n in list(SIZES) + ["full"]:
            for a, b in (("ddpm_standard", "real"), ("ddpm_confidence", "real"), ("ddpm_sepaware", "ddpm_standard")):
                out.append({"experiment": "B", "family": "B_secondary", "role": "secondary", "task": task, "size": n,
                            "stages": al, "label": "outer0-4", "a": a, "b": b})
    return out


def decide(contrasts: pd.DataFrame) -> list[dict]:
    out = []
    a = contrasts[contrasts.family == "A_primary"]
    if len(a) and pd.notna(a.iloc[0].get("minority_diff", np.nan)):
        r = a.iloc[0]
        i = bool(r.minority_diff > 0 and r.minority_p_group < ALPHA); ii = bool(r.auprc_ci_low > 0)
        verdict = ("Training on curated TabDDPM data outperformed training on the real data" if i and ii else
                   "Threshold-dependent gain (minority F1 only; AUPRC CI includes or lies below 0)" if i else
                   "Not established")
        out.append({"experiment": "A", "rule_i_minority_f1": i, "rule_ii_auprc": ii, "n_seeds": int(r.n_seeds),
                    "verdict": verdict})
    primary_b = contrasts[contrasts.family == "B_primary"]
    b = primary_b[primary_b["size"] == "250"]
    # decided only once all six primary contrasts exist, so that the Holm family is the protocol's
    if len(primary_b) == len(TASKS_B) * len(SIZES) and primary_b.minority_diff.notna().all():
        per_task = {r.task: bool(r.minority_diff > 0 and r.minority_p_holm < ALPHA and r.auprc_ci_low > 0)
                    for r in b.itertuples()}
        met = all(per_task.values())
        out.append({"experiment": "B", "rule_i_minority_f1": all(bool(r.minority_diff > 0 and r.minority_p_holm < ALPHA)
                                                                  for r in b.itertuples()),
                    "rule_ii_auprc": all(bool(r.auprc_ci_low > 0) for r in b.itertuples()),
                    "n_seeds": int(b.n_seeds.min()), "per_task_n250": json.dumps(per_task),
                    "verdict": "A scarcity advantage for curated synthetic training" if met
                    else "No scarcity advantage at these sizes"})
    return out


def per_fold(task: str, sizes, stages) -> list[dict]:
    rows = []
    for n in sizes:
        for st in stages:
            data = pooled(task, n, [st], f"per-fold {st}")
            if data is None:
                continue
            y, g, preds, probs, seeds = data
            for r in arm_summary(y, preds, probs):
                rows.append({"task": task, "size": str(n), "stage": st, "n_seeds": len(seeds), **benchmarks(y), **r})
    return rows


def unit_tables():
    diag, timing, excluded = [], [], []
    for path in sorted(UNITS.glob("*")):
        if (path / "diagnostics.csv").exists():
            diag.append(pd.read_csv(path / "diagnostics.csv"))
        if (path / "excluded.json").exists():
            excluded.append(json.loads((path / "excluded.json").read_text()))
    for path in sorted(POOLS.glob("*/*.json")):
        info = json.loads(path.read_text())
        timing.append({k: info.get(k) for k in ("task", "stage", "size", "seed_index", "n_train", "epochs", "fit_seconds",
                                                "sample_seconds", "final_loss", "device", "reused_from")})
    return (pd.concat(diag) if diag else pd.DataFrame()), pd.DataFrame(timing), pd.DataFrame(excluded)


def fmt(frame: pd.DataFrame, columns: list[str]) -> str:
    cols = [c for c in columns if c in frame.columns]
    return "```\n" + frame[cols].round(3).to_string(index=False) + "\n```\n" if len(frame) else "(none)\n"


def report(contrasts, summary, decisions, diag, timing, exclusions, experiments) -> str:
    lines = ["# Confirmatory TabDDPM experiments: report", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `code/scripts/analyze_confirm_ddpm.py` from the saved "
             "predictions. Protocol: `experiments/protocol/CONFIRMATORY_DIFFUSION_PROTOCOL.md`. All intervals and tests "
             "condition on the fitted generators and models.", "", "## Decisions (rules fixed in the protocol)", "",
             fmt(pd.DataFrame(decisions), ["experiment", "verdict", "rule_i_minority_f1", "rule_ii_auprc", "n_seeds",
                                           "per_task_n250"])]
    cols = ["family", "task", "size", "label", "a", "b", "n_seeds", "minority_diff", "minority_ci_low", "minority_ci_high",
            "minority_p_group", "minority_p_holm", "auprc_diff", "auprc_ci_low", "auprc_ci_high", "macro_diff"]
    for e in experiments:
        sub = contrasts[contrasts.experiment == e] if len(contrasts) else contrasts
        lines += [f"## Experiment {e}: contrasts (first arm minus second)", "", fmt(sub, cols)]
        s = summary[summary.task.isin([TASK_A] if e == "A" else list(TASKS_B))] if len(summary) else summary
        lines += [f"## Experiment {e}: arms and benchmarks", "",
                  fmt(s, ["task", "size", "folds", "arm", "n_seeds", "minority_f1", "auprc", "macro_f1", "sensitivity",
                          "precision", "prevalence", "all_positive_f1"])]
    if len(diag):
        d = diag.groupby(["task", "size", "arm"])[["exact_match_fraction", "dcr_median", "mia_auc"]].mean().reset_index()
        lines += ["## Memorization diagnostics (mean over units)", "", fmt(d, list(d.columns))]
    if len(timing):
        t = timing.groupby(["task", "size"])[["fit_seconds", "sample_seconds"]].mean().reset_index()
        lines += ["## Generator time per fit (seconds, mean)", "", fmt(t, list(t.columns)),
                  f"Devices: {', '.join(sorted(map(str, timing.device.dropna().unique())))}", ""]
    lines += ["## Exclusions", "", fmt(exclusions, list(exclusions.columns)) if len(exclusions) else "None.\n"]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["A", "B"])
    args = p.parse_args()
    experiments = [args.experiment] if args.experiment else ["A", "B"]
    OUT.mkdir(parents=True, exist_ok=True)
    specs = (specs_a() if "A" in experiments else []) + (specs_b() if "B" in experiments else [])
    contrasts, summary = run_contrasts(specs)
    if len(contrasts) and "minority_p_group" in contrasts:
        contrasts = add_holm(contrasts, "family")
    decisions = decide(contrasts) if len(contrasts) and "minority_diff" in contrasts else []
    folds = []
    if "A" in experiments:
        folds += per_fold(TASK_A, ["full"], ALL_STAGES)
    if "B" in experiments:
        for task in TASKS_B:
            folds += per_fold(task, list(SIZES) + ["full"], ALL_STAGES)
    diag, timing, excluded = unit_tables()
    exclusions = pd.concat([pd.DataFrame(EXCLUSIONS).drop_duplicates(), excluded.astype(str)], ignore_index=True) \
        if len(excluded) else pd.DataFrame(EXCLUSIONS).drop_duplicates()
    contrasts.to_csv(OUT / "confirm_contrasts.csv", index=False)
    summary.to_csv(OUT / "confirm_summary.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "confirm_per_fold.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / "confirm_decisions.csv", index=False)
    diag.to_csv(OUT / "confirm_diagnostics.csv", index=False)
    timing.to_csv(OUT / "confirm_timing.csv", index=False)
    exclusions.to_csv(OUT / "confirm_exclusions.csv", index=False)
    (OUT / "REPORT.md").write_text(report(contrasts, summary, decisions, diag, timing, exclusions, experiments))
    print(pd.DataFrame(decisions).to_string(index=False) if decisions else "no decision yet (primary units incomplete)")


if __name__ == "__main__":
    main()
