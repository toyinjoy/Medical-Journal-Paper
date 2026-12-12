#!/usr/bin/env python3
"""Inference for the reviewer-anticipation experiments
(experiments/protocol/REVIEW_EXPERIMENTS_ADDENDUM.md).

    python code/scripts/analyze_review.py [--skip-nested] [--skip-ddpm]

Reads the git-ignored unit outputs and per-record predictions of run_review_curation.py and
run_review_ddpm.py and writes summary CSVs to results/rebuild/review/:

- exp1_locked_summary.csv, exp1_locked_tests.csv, exp1_selection.csv
- exp1_nested_tests.csv (if the outer folds were run)
- exp2_privacy_summary.csv, exp2_privacy_differences.csv, exp2_privacy_overall.csv
- exp3_ddpm_summary.csv, exp3_ddpm_tests.csv, exp3_ddpm_timing.csv, exp3_ddpm_privacy.csv
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import TASKS  # noqa: E402
from sepaware.evaluation import CLASSIFIERS, fit_with_training_threshold  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, prediction_swap_test  # noqa: E402
from sepaware.study import stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "review"
UNITS = OUT / "units"
PRED = ROOT / "results" / "rebuild" / "_predictions" / "review"
TRTR = Path(os.environ.get("SEPAWARE_TRTR_PRED", ROOT / "results" / "rebuild" / "_predictions" / "trtr_outer"))
SEEDS = (0, 1, 2)
TEST_BASE = 20261207
OUTER = ["locked", "outer1", "outer2", "outer3", "outer4"]
BASELINES = ["label_agree", "relabel", "alpha_precision", "alpha_top", "cllm"]
PRIMARY_BASELINES = ["label_agree", "alpha_precision", "cllm"]
CONTRASTS = ([("sepaware", "standard")] + [(b, "standard") for b in BASELINES] + [("sepaware", b) for b in BASELINES])
PRIVACY_METRICS = ["dp_score", "dp_strong_score", "mia_auc", "mia_auc_prototypes", "dcr_median", "exact_match_fraction",
                   "closer_to_train_share"]


def t_ci(values) -> tuple[float, float, float]:
    v = np.asarray(values, float); v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    m = float(v.mean())
    if len(v) < 2 or np.allclose(v, m):
        return m, m, m
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def wilcoxon_p(diffs) -> float:
    d = np.asarray(diffs, float)
    return 1.0 if np.allclose(d, 0) else float(stats.wilcoxon(d, method="exact").pvalue)


def contrast_tests(y, groups, preds: dict, probs: dict, a: str, b: str, seed_parts) -> dict:
    """a minus b: minority / macro F1 (swap test + group bootstrap), AUPRC (mean diff + Wilcoxon over pairs)."""
    row = {}
    for i, (metric, kw) in enumerate((("minority", dict(pos_label=1)), ("macro", dict(average="macro")))):
        seed = stable_seed(TEST_BASE, *seed_parts, a, b, metric)
        diff, p = prediction_swap_test(y, preds[b], preds[a], permutations=10000, seed=seed, metric=metric)
        lo, hi = group_bootstrap(y, preds[b], preds[a], groups, replicates=5000, seed=seed, metric=metric)
        per = [f1_score(y, u, zero_division=0, **kw) - f1_score(y, v, zero_division=0, **kw) for u, v in zip(preds[a], preds[b])]
        row.update({f"{metric}_first": float(np.mean([f1_score(y, u, zero_division=0, **kw) for u in preds[a]])),
                    f"{metric}_second": float(np.mean([f1_score(y, v, zero_division=0, **kw) for v in preds[b]])),
                    f"{metric}_diff": diff, f"{metric}_ci_low": lo, f"{metric}_ci_high": hi, f"{metric}_p_swap": p,
                    f"{metric}_wins": int(np.sum(np.array(per) > 0)), f"{metric}_losses": int(np.sum(np.array(per) < 0))})
    per = [average_precision_score(y, u) - average_precision_score(y, v) for u, v in zip(probs[a], probs[b])]
    row.update({"auprc_first": float(np.mean([average_precision_score(y, u) for u in probs[a]])),
                "auprc_second": float(np.mean([average_precision_score(y, v) for v in probs[b]])),
                "auprc_diff": float(np.mean(per)), "auprc_p_wilcoxon": wilcoxon_p(per),
                "auprc_wins": int(np.sum(np.array(per) > 0))})
    return row


def add_holm(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Holm across tasks within each group; non-estimable rows (NaN p) are left out of the family."""
    for _, idx in frame.dropna(subset=["minority_p_swap"]).groupby(by).groups.items():
        for metric in ("minority", "macro"):
            frame.loc[idx, f"{metric}_p_holm"] = holm(frame.loc[idx, f"{metric}_p_swap"].values)
        frame.loc[idx, "auprc_p_holm"] = holm(frame.loc[idx, "auprc_p_wilcoxon"].values)
    return frame


def load_preds(files: list, methods: list[str]):
    """{method: [prediction per (seed, classifier)]}, same for probabilities; files concatenated over stages."""
    preds = {m: [] for m in methods}; probs = {m: [] for m in methods}
    for stage_files in files:  # one entry per seed: list of npz over stages
        for c in CLASSIFIERS:
            for m in methods:
                preds[m].append(np.concatenate([f[f"{m}__{c}__prediction"] for f in stage_files]).astype(int))
                probs[m].append(np.concatenate([f[f"{m}__{c}__probability"] for f in stage_files]).astype(float))
    y = np.concatenate([f["y_test"] for f in files[0]]).astype(int)
    g = np.concatenate([f["test_groups"] for f in files[0]])
    for stage_files in files:
        assert np.array_equal(y, np.concatenate([f["y_test"] for f in stage_files]).astype(int))
    return y, g, preds, probs


# --------------------------------------------------------------------------- experiment 1

def exp1(nested: bool) -> None:
    methods = ["standard", "sepaware"] + BASELINES
    scores = pd.concat([pd.read_csv(p) for p in (UNITS / "curation").glob("*/locked/s*/scores.csv")])
    summary = scores.groupby(["task", "method"])[["minority_f1", "macro_f1", "auprc", "auroc", "minority_precision",
                                                 "minority_recall", "synthetic_positive_rate"]].mean().reset_index()
    summary.to_csv(OUT / "exp1_locked_summary.csv", index=False)
    sel = pd.concat([pd.read_csv(p) for p in (UNITS / "curation").glob("*/locked/s*/selection.csv")])
    sel.groupby(["task", "method", "label"]).mean(numeric_only=True).drop(columns="seed_index").reset_index() \
        .to_csv(OUT / "exp1_selection.csv", index=False)
    rows = []
    for task in TASKS:
        files = [[np.load(PRED / "curation" / task / f"locked_s{s}.npz")] for s in SEEDS]
        present = [m for m in methods if all(f"{m}__LogisticRegression__prediction" in f[0] for f in files)]
        y, g, preds, probs = load_preds(files, present)
        for a, b in CONTRASTS:
            if a not in present or b not in present:
                rows.append({"design": "locked", "task": task, "contrast": f"{a}_vs_{b}", "first": a, "second": b,
                             "note": "not estimable: relabeled set lacks one class in at least one seed"})
                continue
            rows.append({"design": "locked", "task": task, "contrast": f"{a}_vs_{b}", "first": a, "second": b,
                         **contrast_tests(y, g, preds, probs, a, b, ("exp1", "locked", task))})
    out = add_holm(pd.DataFrame(rows), ["contrast"])
    out.to_csv(OUT / "exp1_locked_tests.csv", index=False)
    print(out[["task", "contrast", "minority_first", "minority_second", "minority_diff", "minority_ci_low",
               "minority_ci_high", "minority_p_holm", "macro_diff", "macro_p_holm", "auprc_diff"]].round(4).to_string())
    if not nested:
        return
    available = all((PRED / "curation" / t / f"{st}_s{s}.npz").exists() for t in TASKS for st in OUTER for s in SEEDS)
    if not available:
        print("nested outer folds incomplete; skipped"); return
    rows = []
    for task in TASKS:
        files = [[np.load(PRED / "curation" / task / f"{st}_s{s}.npz") for st in OUTER] for s in SEEDS]
        present = [m for m in methods if all(f"{m}__LogisticRegression__prediction" in f for fs in files for f in fs)]
        y, g, preds, probs = load_preds(files, present)
        for a, b in CONTRASTS:
            if a not in present or b not in present:
                continue
            rows.append({"design": "nested_outer", "task": task, "contrast": f"{a}_vs_{b}", "first": a, "second": b,
                         "n_test": len(y), **contrast_tests(y, g, preds, probs, a, b, ("exp1", "nested", task))})
    out = add_holm(pd.DataFrame(rows), ["contrast"])
    out.to_csv(OUT / "exp1_nested_tests.csv", index=False)
    print(out[["task", "contrast", "minority_first", "minority_second", "minority_diff", "minority_ci_low",
               "minority_ci_high", "minority_p_holm", "macro_diff", "macro_p_holm"]].round(4).to_string())


# --------------------------------------------------------------------------- experiment 2

def privacy_tables(priv: pd.DataFrame, keys: list[str], reference: str, prefix: str) -> None:
    metrics = [m for m in PRIVACY_METRICS if m in priv]
    summary = []
    for key, g in priv.groupby(keys + ["method"]):
        row = dict(zip(keys + ["method"], key if isinstance(key, tuple) else (key,)))
        for m in metrics:
            row[m], row[m + "_ci_low"], row[m + "_ci_high"] = t_ci(g[m])
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT / f"{prefix}_summary.csv", index=False)
    ref = priv[priv.method == reference].set_index(keys + ["seed_index"])
    diffs, overall = [], []
    outer_keys = [k for k in keys if k != "task"]
    for method in sorted(set(priv.method) - {reference, "holdout_reference"}):
        cur = priv[priv.method == method].set_index(keys + ["seed_index"])
        joined = cur[metrics].sub(ref[metrics]).dropna(how="all").reset_index()
        for key, g in joined.groupby(keys):
            row = dict(zip(keys, key if isinstance(key, tuple) else (key,))); row["method"] = method
            for m in metrics:
                row[m + "_diff"], row[m + "_diff_ci_low"], row[m + "_diff_ci_high"] = t_ci(g[m])
            diffs.append(row)
        for key, g in (joined.groupby(outer_keys) if outer_keys else [((), joined)]):
            row = dict(zip(outer_keys, key if isinstance(key, tuple) else (key,))); row["method"] = method
            row["n_pairs"] = len(g)
            for m in metrics:
                row[m + "_diff"], row[m + "_diff_ci_low"], row[m + "_diff_ci_high"] = t_ci(g[m])
                row[m + "_p_wilcoxon"] = wilcoxon_p(g[m].dropna())
            overall.append(row)
    pd.DataFrame(diffs).to_csv(OUT / f"{prefix}_differences.csv", index=False)
    pd.DataFrame(overall).to_csv(OUT / f"{prefix}_overall.csv", index=False)
    print(pd.DataFrame(overall)[outer_keys + ["method", "n_pairs"] + [m + "_diff" for m in metrics]
                                + ["dp_score_p_wilcoxon", "mia_auc_p_wilcoxon"]].round(4).to_string())


def exp2() -> None:
    priv = pd.concat([pd.read_csv(p) for p in (UNITS / "curation").glob("*/locked/s*/privacy.csv")])
    privacy_tables(priv, ["task"], "standard", "exp2_privacy")


# --------------------------------------------------------------------------- experiment 3

def real_reference(task: str, seed: int):
    path = TRTR / task / f"locked_s{seed}.npz"
    if path.exists():
        return np.load(path)
    from sepaware.config import load_manifest
    from sepaware.study import MANIFEST, load_split
    manifest = load_manifest(MANIFEST)
    s = load_split(task, "locked", manifest)
    cseed = stable_seed(manifest["study"]["seed_base"], task, "locked", "classifier", seed)
    _, arrays = fit_with_training_threshold(s.train, s.test, s.features, s.target, cseed, 2)
    local = PRED / "trtr" / task; local.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(local / f"locked_s{seed}.npz", y_test=s.test[s.target].to_numpy(np.int8), **arrays)
    return np.load(local / f"locked_s{seed}.npz")


def exp3() -> None:
    from run_review_ddpm_generate import BUDGETS
    scores = pd.concat([pd.read_csv(p) for p in (UNITS / "ddpm").glob("*/b*/s*/scores.csv")])
    budgets = [b for b in BUDGETS if (scores.steps == b).any()]
    rows, summary = [], []
    for task in TASKS:
        real = [real_reference(task, s) for s in SEEDS]
        ctgan = [np.load(PRED / "curation" / task / f"locked_s{s}.npz") for s in SEEDS]
        y = ctgan[0]["y_test"].astype(int); g = ctgan[0]["test_groups"]
        ref_preds = {"real": [r[f"{c}__prediction"].astype(int) for r in real for c in CLASSIFIERS],
                     "ctgan30_standard": [f[f"standard__{c}__prediction"].astype(int) for f in ctgan for c in CLASSIFIERS],
                     "ctgan30_sepaware": [f[f"sepaware__{c}__prediction"].astype(int) for f in ctgan for c in CLASSIFIERS]}
        ref_probs = {"real": [r[f"{c}__probability"] for r in real for c in CLASSIFIERS],
                     "ctgan30_standard": [f[f"standard__{c}__probability"] for f in ctgan for c in CLASSIFIERS],
                     "ctgan30_sepaware": [f[f"sepaware__{c}__probability"] for f in ctgan for c in CLASSIFIERS]}
        for name in ref_preds:
            summary.append({"task": task, "generator": name, "steps": np.nan,
                            "minority_f1": np.mean([f1_score(y, p, zero_division=0) for p in ref_preds[name]]),
                            "macro_f1": np.mean([f1_score(y, p, average="macro") for p in ref_preds[name]]),
                            "auprc": np.mean([average_precision_score(y, p) for p in ref_probs[name]])})
        for b in budgets:
            # A unit that could not be scored (e.g. covid b500 s1: an inner training fold had no positives,
            # see exp3_ddpm_degenerate_units.csv) is dropped together with its paired references.
            seeds = [s for s in SEEDS if (PRED / "ddpm" / task / f"b{b}_s{s}.npz").exists()]
            excluded = [s for s in SEEDS if s not in seeds]
            if not seeds:
                continue
            files = [[np.load(PRED / "ddpm" / task / f"b{b}_s{s}.npz")] for s in seeds]
            yy, gg, preds, probs = load_preds(files, ["standard", "sepaware"])
            assert np.array_equal(yy, y)
            keep = [SEEDS.index(s) * len(CLASSIFIERS) + k for s in seeds for k in range(len(CLASSIFIERS))]
            preds.update({n: [v[i] for i in keep] for n, v in ref_preds.items()})
            probs.update({n: [v[i] for i in keep] for n, v in ref_probs.items()})
            extra = {"n_seeds": len(seeds), "excluded_seeds": ",".join(map(str, excluded))}
            for m in ("standard", "sepaware"):
                summary.append({"task": task, "generator": f"ddpm_{m}", "steps": b, **extra,
                                "minority_f1": np.mean([f1_score(y, p, zero_division=0) for p in preds[m]]),
                                "macro_f1": np.mean([f1_score(y, p, average="macro") for p in preds[m]]),
                                "auprc": np.mean([average_precision_score(y, p) for p in probs[m]])})
            for a, c in (("sepaware", "standard"), ("sepaware", "real"), ("standard", "real")):
                rows.append({"task": task, "steps": b, "contrast": f"ddpm_{a}_vs_{c}", **extra,
                             **contrast_tests(y, g, preds, probs, a, c, ("exp3", task, b))})
    out = add_holm(pd.DataFrame(rows), ["steps", "contrast"])
    out.to_csv(OUT / "exp3_ddpm_tests.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "exp3_ddpm_summary.csv", index=False)
    prov = pd.concat([pd.json_normalize(__import__("json").loads(p.read_text()))
                      for p in (UNITS / "ddpm").glob("*/b*/s*/provenance.json")])
    prov.groupby(["task", "steps"])[["epochs", "fit_seconds", "sample_seconds", "final_loss"]].mean().reset_index() \
        .to_csv(OUT / "exp3_ddpm_timing.csv", index=False)
    priv = pd.concat([pd.read_csv(p) for p in (UNITS / "ddpm").glob("*/b*/s*/privacy.csv")
                      if (p.parent / "complete.json").exists()])
    privacy_tables(priv, ["task", "steps"], "standard", "exp3_ddpm_privacy")
    print(out[["task", "steps", "contrast", "minority_first", "minority_second", "minority_diff", "minority_ci_low",
               "minority_ci_high", "minority_p_holm", "macro_diff", "auprc_diff"]].round(4).to_string())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--skip-nested", action="store_true")
    p.add_argument("--skip-ddpm", action="store_true")
    p.add_argument("--only", choices=["exp1", "exp2", "exp3"])
    args = p.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if args.only in (None, "exp1"):
        exp1(not args.skip_nested)
    if args.only in (None, "exp2"):
        exp2()
    if args.only in (None, "exp3") and not args.skip_ddpm:
        exp3()


if __name__ == "__main__":
    main()
