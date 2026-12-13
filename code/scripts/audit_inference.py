#!/usr/bin/env python3
"""Review item 16: unit of inference, dependence among model pairs and Holm families.

For the locked design (fold 0, 30 epochs), the nested design (outer folds pooled; selected and frozen SepAware)
and BRFSS (folds pooled), SepAware - Standard contrasts are recomputed for minority F1, macro-F1 and AUPRC with
tests that keep the nine (seed x classifier) models together:

- record-level paired swap: each test record's pair of outputs swapped with probability 1/2, jointly for all
  nine pairs (predictions for F1; for AUPRC, probabilities converted to within-model rank percentiles, which
  leaves each model's AUPRC unchanged and puts both methods on one scale); 10,000 permutations;
- group-level paired swap: the same, but whole feature-profile groups are swapped;
- feature-profile-group bootstrap 95% CI of the mean paired difference (5,000 resamples, all models evaluated
  on the same resample);
- exact Wilcoxon signed-rank test over the nine per-model differences (descriptive: the nine models share
  generators, test records and, within a seed, training data).

Holm adjustment is applied across the tasks of each (design, comparison, metric, test) family. Published
p-values from the existing result files are placed next to the recomputed ones. All tests condition on the
fitted models: they do not represent variability from refitting generators or classifiers, nor the dependence
induced by overlapping training sets across nested-CV folds.

The script also writes the inventory of every Holm family used in the analysis scripts and manuscript.

Outputs (results/rebuild/audit/): inference_group_contrasts.csv, inference_holm_families.csv
    audit_inference.py [locked nested brfss] [--combine-only]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))
from audit_benchmarks import DESIGN_TASKS, ap_swap_test, ap_weighted, group_weights, load_design, redo_auprc_swap  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, prediction_swap_test  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
CACHE = OUT / "_cache"
PERMUTATIONS, REPLICATES = 10000, 5000
COMPARISONS = {"locked": [("sepaware", "standard")], "nested": [("selected", "standard"), ("sepaware", "standard")],
               "brfss": [("sepaware", "standard")]}
METRICS = ("minority_f1", "macro_f1", "auprc")


def ap_bootstrap(y, first, second, groups, seed):
    """Percentile 95% CI of the mean AUPRC difference (first - second), resampling feature-profile groups."""
    vals = []
    for w in group_weights(groups, REPLICATES, seed):
        vals.append(np.mean([ap_weighted(np.asarray(a, float), y, w) - ap_weighted(np.asarray(b, float), y, w)
                             for a, b in zip(first, second)], axis=0))
    vals = np.concatenate(vals)
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def published(design: str, task: str, method: str, metric: str) -> dict:
    """p-values already reported in the existing result files for this contrast (NaN where none exists)."""
    r = {"published_p_record_swap": np.nan, "published_p_record_swap_holm": np.nan, "published_p_group_swap": np.nan,
         "published_p_wilcoxon": np.nan, "published_p_wilcoxon_holm": np.nan, "published_ci_low": np.nan,
         "published_ci_high": np.nan, "published_source": ""}
    if design == "locked":
        c = pd.read_csv(ROOT / "results/rebuild/locked/locked_comparisons.csv")
        c = c[(c.task == task) & (c.epochs == 30) & (c.method == "methods__sepaware")].iloc[0]
        w = pd.read_csv(ROOT / "results/rebuild/locked/augmentation_tests.csv")
        w = w[(w.task == task) & (w.method == "tstr_sepaware") & (w.reference == "tstr_standard")].set_index("metric")
        if metric == "minority_f1":
            r.update(published_p_record_swap=c.p_record_swap, published_p_record_swap_holm=c.p_holm,
                     published_p_group_swap=c.p_group_swap, published_ci_low=c.ci_low, published_ci_high=c.ci_high)
        if metric == "macro_f1":
            r.update(published_ci_low=c.macro_f1_ci_low, published_ci_high=c.macro_f1_ci_high)
        if metric in w.index:
            r.update(published_p_wilcoxon=w.loc[metric, "p_wilcoxon"], published_p_wilcoxon_holm=w.loc[metric, "p_holm"])
        r["published_source"] = "locked_comparisons.csv; augmentation_tests.csv (= macro_minority_wilcoxon_holm.csv)"
    elif design == "nested":
        c = pd.read_csv(ROOT / "results/rebuild/nested/nested_comparisons.csv")
        c = c[(c.task == task) & (c.method == method) & (c.reference == "standard")].iloc[0]
        if metric == "minority_f1":
            r.update(published_p_record_swap=c.p_record_swap, published_p_record_swap_holm=c.p_holm,
                     published_p_group_swap=c.p_group_swap, published_p_wilcoxon=c.p_wilcoxon,
                     published_ci_low=c.ci_low, published_ci_high=c.ci_high)
        if metric == "macro_f1":
            r.update(published_p_wilcoxon=c.p_wilcoxon_macro, published_p_wilcoxon_holm=c.p_holm_macro_wilcoxon)
        r["published_source"] = "nested_comparisons.csv"
    else:
        c = pd.read_csv(ROOT / "results/brfss/brfss_comparisons.csv").set_index("task").loc[task]
        if metric == "minority_f1":
            r.update(published_p_record_swap=c.p_record_swap, published_p_record_swap_holm=c.p_holm,
                     published_p_group_swap=c.p_group_swap, published_p_wilcoxon=c.p_wilcoxon,
                     published_ci_low=c.ci_low, published_ci_high=c.ci_high)
        if metric == "macro_f1":
            r.update(published_p_wilcoxon=c.p_wilcoxon_macro, published_p_wilcoxon_holm=c.p_holm_wilcoxon_macro)
        r["published_source"] = "brfss_comparisons.csv"
    return r


def run_design(design: str, tasks=None) -> None:
    d_index = list(DESIGN_TASKS).index(design)
    for t_index, task in enumerate(DESIGN_TASKS[design]):
        if tasks and task not in tasks:
            continue
        rows = []
        d = load_design(design, task, with_trtr=False)
        y, g = d["y"], d["groups"]
        for c_index, (a, b) in enumerate(COMPARISONS[design]):
            for m_index, metric in enumerate(METRICS):
                seed = 20261216 + 10000 * d_index + 1000 * t_index + 100 * c_index + 10 * m_index
                if metric == "auprc":
                    first, second = d["prob"][a], d["prob"][b]
                    diff, p_rec = ap_swap_test(y, first, second, seed=seed)
                    _, p_grp = ap_swap_test(y, first, second, groups=g, seed=seed + 1)
                    lo, hi = ap_bootstrap(y, first, second, g, seed + 2)
                    va = np.array([average_precision_score(y, u) for u in first])
                    vb = np.array([average_precision_score(y, v) for v in second])
                else:
                    m = "minority" if metric == "minority_f1" else "macro"
                    kw = dict(pos_label=1) if m == "minority" else dict(average="macro")
                    first, second = d["pred"][a], d["pred"][b]
                    diff, p_rec = prediction_swap_test(y, second, first, permutations=PERMUTATIONS, seed=seed, metric=m)
                    _, p_grp = prediction_swap_test(y, second, first, permutations=PERMUTATIONS, seed=seed + 1,
                                                    groups=g, metric=m)
                    lo, hi = group_bootstrap(y, second, first, g, replicates=REPLICATES, seed=seed + 2, metric=m)
                    va = np.array([f1_score(y, u, zero_division=0, **kw) for u in first])
                    vb = np.array([f1_score(y, v, zero_division=0, **kw) for v in second])
                per = va - vb
                p_w = 1.0 if np.allclose(per, 0) else float(wilcoxon(per, method="exact").pvalue)
                rows.append({"design": design, "comparison": f"{a}_vs_{b}", "task": task, "metric": metric,
                             "n_test": len(y), "n_positive": int(y.sum()), "n_groups": len(np.unique(g)),
                             "n_model_pairs": len(per), "first": va.mean(), "second": vb.mean(), "difference": diff,
                             "group_bootstrap_ci_low": lo, "group_bootstrap_ci_high": hi,
                             "p_record_swap": p_rec, "p_group_swap": p_grp, "p_wilcoxon": p_w,
                             "wins": int((per > 0).sum()), "losses": int((per < 0).sum()), "seed": seed,
                             **published(design, task, a, metric)})
                print(f"[inference] {design} {a}-{b} {task} {metric}: diff={diff:.4f} p_rec={p_rec:.4f} "
                      f"p_grp={p_grp:.4f} p_W={p_w:.4f}", flush=True)
        CACHE.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows); frame["auprc_swap_scale"] = np.where(frame.metric == "auprc", "rank", "")
        frame.to_csv(CACHE / f"inference_{design}__{task}.csv", index=False)


# --------------------------------------------------------------------------- Holm family inventory

def F(fid, script, output, location, comparison, metric, test, unit, size, role, note=""):
    return {"family_id": fid, "script": script, "output_file": output, "manuscript_location": location,
            "comparison": comparison, "metric": metric, "test_type": test, "inference_unit": unit,
            "members": size, "role": role, "note": note}


REC = "record-level paired swap (9 pairs swapped jointly)"
GRP = "group-level paired swap (whole feature-profile groups, 9 pairs jointly)"
WIL = "exact Wilcoxon signed-rank over model pairs"
U_REC = "test record (conditional on fitted models)"
U_GRP = "feature-profile group (conditional on fitted models)"
U_PAIR = "fitted model pair (9 correlated pairs; descriptive)"
T4 = "4 tasks (obesity, smoking, kidney, COVID-19)"


def families() -> pd.DataFrame:
    rows = [
        F("L1", "analyze_pipeline.py", "results/rebuild/locked/locked_comparisons.csv (p_holm)", "Table locked_primary; abstract; Sec. 4.1",
          "SepAware vs Standard, 30 epochs", "minority F1", REC, U_REC, T4,
          "confirmatory (primary; Vigitel success rule; kidney/COVID-19 boundary tasks share the family)"),
        F("L1g", "analyze_pipeline.py", "locked_comparisons.csv (p_group_swap)", "Sec. 4.1 text (unadjusted 0.0001, 0.0001, 0.003, 0.455)",
          "SepAware vs Standard, 30 epochs", "minority F1", GRP, U_GRP, T4, "sensitivity, unadjusted (no Holm applied)"),
        F("L2", "analyze_pipeline.py", "locked_comparisons.csv (p_holm_within_cell)", "not cited (app_budget reports unadjusted p)",
          "each (budget, method) cell vs Standard: 3 budgets x 9 non-Standard methods = 27 families", "minority F1", REC, U_REC, T4,
          "descriptive (budget sensitivity, ablation, legacy pool)"),
        F("L3", "analyze_augmentation.py", "results/rebuild/locked/augmentation_tests.csv; macro_minority_wilcoxon_holm.csv is the tstr_* subset",
          "Sec. 4 augmentation text and Table augmentation", "10 comparisons (aug_sepaware/aug_standard/oversample/class_weight/tstr vs trtr, etc.) x 2 metrics = 20 families",
          "macro-F1; minority F1", WIL, U_PAIR, T4, "descriptive", "no producing script for macro_minority_wilcoxon_holm.csv; it equals the tstr_sepaware rows of augmentation_tests.csv"),
        F("N1", "analyze_nested.py", "results/rebuild/nested/nested_comparisons.csv (p_holm, selected vs standard)", "Table nested; Sec. 4.2",
          "Selected vs Standard (outer folds pooled)", "minority F1", REC, U_REC, T4, "prespecified primary nested comparison (robustness analysis)"),
        F("N2", "analyze_nested.py", "nested_comparisons.csv (p_holm, sepaware vs standard)", "Table nested (COVID-19 0.018)",
          "Frozen SepAware vs Standard", "minority F1", REC, U_REC, T4, "descriptive"),
        F("N3", "analyze_nested.py", "nested_comparisons.csv (p_holm, selected vs sepaware)", "Sec. 4.2 ('did not differ materially')",
          "Selected vs frozen SepAware", "minority F1", REC, U_REC, T4, "descriptive"),
        F("N4", "analyze_nested.py", "nested_comparisons.csv (p_holm_macro_wilcoxon), one family per comparison (3)", "Table nested macro-F1 Holm p",
          "Selected/Frozen vs Standard; Selected vs Frozen", "macro-F1", WIL, U_PAIR, T4, "descriptive"),
        F("N5", "analyze_nested.py", "results/rebuild/nested/locked_fold_comparisons.csv (p_holm)", "not cited",
          "fold-0 selected (sepaware_no_repair) vs Standard", "minority F1", REC, U_REC, T4, "descriptive"),
        F("B1", "analyze_brfss.py", "results/brfss/brfss_comparisons.csv (p_holm)", "Table brfss; Sec. 4.3",
          "Frozen SepAware vs Standard (5 folds pooled)", "minority F1", REC, U_REC, "2 tasks (BRFSS obesity, smoking)",
          "confirmatory for the prespecified replication criterion"),
        F("B2", "analyze_brfss.py", "brfss_comparisons.csv (p_holm_wilcoxon_macro)", "Sec. 4.3 text (p = 0.008)",
          "Frozen SepAware vs Standard", "macro-F1", WIL, U_PAIR, "2 tasks", "descriptive"),
        F("C1", "analyze_cutoff.py", "results/rebuild/cutoff/sepaware_vs_real.csv (p_holm)", "Table real_vs_sepa (minority p); Sec. 4.6",
          "Frozen SepAware vs real-data training (TRTR), learned threshold", "minority F1", REC, U_REC, T4, "descriptive"),
        F("C2", "analyze_cutoff_tests.py", "results/rebuild/cutoff/cutoff_tests.csv (p_holm)", "Table app_cutoff superscripts; Table real_vs_sepa macro p",
          "3 comparisons (SepAware-Std, SepAware-Real, Real-Std) x 2 thresholds x 2 metrics = 12 families", "minority F1; macro-F1", REC, U_REC, T4, "descriptive"),
        F("C3", "analyze_cutoff_tests.py", "cutoff_tests.csv (p_holm_wilcoxon)", "not cited",
          "same 12 families", "minority F1; macro-F1", WIL, U_PAIR, T4, "descriptive"),
        F("T1", "analyze_tabpfn.py", "results/rebuild/tabpfn/tabpfn_comparisons.csv (p_holm), per analysis (TabPFN only; four learners)", "Table app_tabpfn p_swap",
          "Frozen SepAware vs Standard", "minority F1", REC, U_REC, T4, "descriptive (sensitivity)"),
        F("T2", "analyze_tabpfn.py", "tabpfn_comparisons.csv (p_holm_wilcoxon, p_holm_wilcoxon_macro), per analysis", "Table app_tabpfn p_W (12 pairs)",
          "Frozen SepAware vs Standard", "minority F1; macro-F1", WIL, "fitted model pair (3 or 12 pairs)", T4, "descriptive"),
        F("T3", "analyze_tabpfn.py", "results/rebuild/tabpfn/tabpfn_locked.csv (p_holm)", "Sec. results_tabpfn (locked)",
          "TabPFN SepAware vs Standard, locked fold", "minority F1", "record-level paired swap (3 pairs jointly)", U_REC, T4, "descriptive"),
        F("M1", "run_mechanism.py", "results/rebuild/mechanism/replacement_tests.csv (p_holm)", "Sec. results_drivers (p = 0.016, 0.055, 0.129)",
          "progressive-replacement slope > 0", "minority F1 slope", "exact Wilcoxon signed-rank over 9 per-model slopes", U_PAIR, T4, "descriptive"),
        F("I1", "run_imputation.py", "results/rebuild/imputation/imputation_comparison.csv (p_holm), per variant", "Table app_imputation",
          "SepAware vs Standard under median / median+indicator imputation", "minority F1", REC, U_REC, "3 tasks with missing values", "descriptive (sensitivity)"),
        F("E1", "earlier implementation (results/ctgan_locked/locked_inference.csv)", "results/ctgan_locked/locked_inference.csv (p_holm)", "Table app_earlier",
          "earlier SepAware vs Standard run", "minority F1", "as in earlier implementation (record-level swap)", U_REC, T4, "descriptive (provenance)"),
        F("S1", "analyze_selector_comparison.py", "results/rebuild/selector/selector_contrasts.csv (p_holm = group swap; p_holm_record)", "not in current manuscript",
          "SepAware vs each alternative selector", "minority F1", "group-level swap (primary there) and record-level swap", "group / record", "tasks per run", "not reported"),
        F("R1", "analyze_review.py", "results/rebuild/review/exp1_*_tests.csv, exp3_ddpm_tests.csv (per contrast)", "not in current manuscript",
          "SepAware/baselines vs Standard; DDPM contrasts", "minority F1; macro-F1 (swap); AUPRC (Wilcoxon)", "record-level swap; Wilcoxon for AUPRC", "record / model pair", T4, "not reported"),
        F("A1", "audit_inference.py (this audit)", "results/rebuild/audit/inference_group_contrasts.csv (p_holm_group_swap)", "proposed",
          "SepAware vs Standard: locked; nested selected and frozen; BRFSS", "minority F1; macro-F1; AUPRC", GRP, U_GRP, "4 tasks (BRFSS: 2) per design x comparison x metric",
          "proposed secondary inference (replaces Wilcoxon for macro-F1/AUPRC)",
          "AUPRC swaps use within-model rank percentiles; raw-probability swaps (conservative when calibration differs) kept as *_raw_scale where recomputed"),
        F("A2", "audit_inference.py (this audit)", "inference_group_contrasts.csv (p_holm_record_swap, p_holm_wilcoxon)", "proposed",
          "same contrasts", "minority F1; macro-F1; AUPRC", REC + "; " + WIL, "record / model pair", "as A1", "record-level shown for comparison; Wilcoxon descriptive"),
        F("A3", "audit_benchmarks.py (this audit)", "results/rebuild/audit/benchmarks_sepaware_vs_trtr.csv (p_holm_record_swap, p_holm_group_swap)", "proposed",
          "SepAware vs TRTR: locked, nested, BRFSS", "minority F1; macro-F1; AUPRC", REC + "; " + GRP, "record / group", "4 tasks (BRFSS: 2) per design x metric", "descriptive"),
    ]
    return pd.DataFrame(rows)


def combine() -> None:
    parts = [pd.read_csv(p) for d in DESIGN_TASKS for p in sorted(CACHE.glob(f"inference_{d}*.csv"))]
    out = pd.concat(parts, ignore_index=True)
    order = {t: i for ts in DESIGN_TASKS.values() for i, t in enumerate(ts)}
    out = out.assign(_d=out.design.map({d: i for i, d in enumerate(DESIGN_TASKS)}), _t=out.task.map(order),
                     _m=out.metric.map({m: i for i, m in enumerate(METRICS)}))
    out = out.sort_values(["_d", "comparison", "_t", "_m"], ascending=[True, False, True, True]).drop(columns=["_d", "_t", "_m"])
    for col in ("p_record_swap", "p_group_swap", "p_wilcoxon"):
        out["p_holm_" + col[2:]] = out.groupby(["design", "comparison", "metric"])[col].transform(lambda s: holm(s.values))
    out.to_csv(OUT / "inference_group_contrasts.csv", index=False)
    families().to_csv(OUT / "inference_holm_families.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(out[["design", "comparison", "task", "metric", "difference", "group_bootstrap_ci_low", "group_bootstrap_ci_high",
               "p_holm_record_swap", "p_holm_group_swap", "p_holm_wilcoxon", "published_p_wilcoxon_holm"]].round(4).to_string())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="*", choices=list(DESIGN_TASKS), help="default: all designs")
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--tasks", nargs="*", help="restrict to these tasks (one cache file per task)")
    ap.add_argument("--redo-auprc-swap", action="store_true", help="recompute cached AUPRC swap p-values on the rank scale")
    args = ap.parse_args()
    if args.redo_auprc_swap:
        for design in args.designs or list(DESIGN_TASKS):
            redo_auprc_swap(design, "inference")
    elif not args.combine_only:
        for design in args.designs or list(DESIGN_TASKS):
            run_design(design, args.tasks)
    combine()


if __name__ == "__main__":
    main()
