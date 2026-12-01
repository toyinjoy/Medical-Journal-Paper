#!/usr/bin/env python3
"""Appendix tables for the manuscript (repository root), generated from results/rebuild."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "rebuild"
OUT = ROOT / "tables"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
LABEL = {"vigitel_obesity": "Obesity", "vigitel_smoking": "Smoking", "kidney_mortality": "Kidney", "covid_mortality": "COVID-19"}
CLF = {"LogisticRegression": "Logistic regression", "RandomForest": "Random forest", "CatBoost": "CatBoost"}


def f(x, d=3):
    return f"{x:.{d}f}".replace("-", "$-$")


def p(x):
    return "$<$0.001" if x < 0.001 else f"{x:.3f}"


def table(name, caption, label, header, rows, spec, sep=4):
    body = "\n".join(" & ".join(r) + r"\\" for r in rows)
    (OUT / f"{name}.tex").write_text(
        "\\begin{table}[htbp]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\small\n"
        + (f"\\begin{{tabularx}}{{\\textwidth}}{{{spec}}}" if "X" in spec else f"\\setlength{{\\tabcolsep}}{{{sep}pt}}\n\\begin{{tabular}}{{{spec}}}")
        + f"\n\\toprule\n{header}\\\\\n\\midrule\n{body}\n\\bottomrule\n"
        + ("\\end{tabularx}" if "X" in spec else "\\end{tabular}") + "\n\\end{table}\n")


def by_classifier():
    b = pd.read_csv(RES / "locked" / "locked_by_classifier.csv")
    b = b[b.epochs == 30]
    tp = pd.read_csv(RES / "tabpfn" / "tabpfn_locked.csv")
    rows = []
    for t in TASKS:
        for c in CLF:
            s = b[(b.task == t) & (b.classifier == c) & (b.method == "methods__standard")].iloc[0]
            a = b[(b.task == t) & (b.classifier == c) & (b.method == "methods__sepaware")].iloc[0]
            rows.append([LABEL[t] if c == "LogisticRegression" else "", CLF[c], f(s.minority_f1), f(a.minority_f1),
                         f(s.macro_f1), f(a.macro_f1), f(s.auprc), f(a.auprc)])
        k = tp[tp.task == t].iloc[0]
        rows.append(["", "TabPFN$^{\\mathrm{a}}$", f(k.reference_minority_f1), f(k.method_minority_f1), f(k.reference_macro_f1),
                     f(k.method_macro_f1), f(k.reference_auprc), f(k.method_auprc)])
    table("app_by_classifier", "Locked results by downstream classifier (30 epochs; mean of three generator seeds). "
          "$^{\\mathrm{a}}$TabPFN was added after the locked evaluation as a sensitivity analysis of the downstream learner "
          "(Section~\\ref{sec:res-tabpfn}); it was trained on the same Standard and \\sepa{} training sets and is not part of "
          "the prespecified primary analysis.",
          "tab:app-classifier", "Task & Classifier & \\multicolumn{2}{c}{Minority-class F1} & \\multicolumn{2}{c}{Macro-F1} & "
          "\\multicolumn{2}{c}{AUPRC}\\\\\n & & Std & \\sepa{} & Std & \\sepa{} & Std & \\sepa{}", rows, "llcccccc")


def budget():
    c = pd.read_csv(RES / "locked" / "locked_comparisons.csv")
    c = c[c.method == "methods__sepaware"]
    rows = []
    for t in TASKS:
        for e in (30, 100, 300):
            r = c[(c.task == t) & (c.epochs == e)].iloc[0]
            rows.append([LABEL[t] if e == 30 else "", str(e), f(r.standard_minority_f1), f(r.method_minority_f1),
                         f"{f(r.mean_difference_minority_f1)} ({f(r.ci_low)}, {f(r.ci_high)})", f"{int(r.paired_wins)}",
                         p(r.p_record_swap), f(r.mean_difference_auprc)])
    table("app_budget", "Generator-budget sensitivity on the locked fold. Only the 30-epoch comparison is confirmatory; "
          "$p$ values are unadjusted record-level prediction-swap tests.", "tab:app-budget",
          "Task & Epochs & Std & \\sepa{} & Difference (95\\% CI) & Wins/9 & $p$ & $\\Delta$AUPRC", rows, "lrrrlrrr")


def inner_scores():
    r = pd.read_csv(RES / "nested" / "selection_rule.csv")
    r = r[r.task == "MEAN"]
    names = {"sepaware": "\\sepa{} (frozen)", "sepaware_no_repair": "Without repair", "pareto_rs": "Pareto $R,S$",
             "separability_only": "$S$ only", "sepaware_minority": "\\sepa{}, positives only",
             "separability_minority": "$S$ only, positives only"}
    rows = []
    for m, nm in names.items():
        vals = []
        for k in range(5):
            x = r[(r.method == m) & (r.outer_fold == k)].iloc[0]
            v = f(x.difference)
            vals.append(f"\\textbf{{{v}}}" if bool(x.selected) else v)
        rows.append([nm] + vals)
    table("app_inner", "Inner-loop scores of the nested cross-validation: mean improvement in pooled inner minority-class F1 "
          "over Standard CTGAN, averaged over tasks, for each outer fold. Bold: configuration chosen by the rule.",
          "tab:app-inner", "Configuration & Fold 0 & Fold 1 & Fold 2 & Fold 3 & Fold 4", rows, "Xccccc")


def earlier():
    rows = [["Vigitel obesity", "0.112 (0.074, 0.150), 9/9, $<$0.001", "0.125 (0.087, 0.163), 9/9, $<$0.001"],
            ["Vigitel smoking", "0.143 (0.096, 0.190), 9/9, $<$0.001", "0.122 (0.079, 0.164), 9/9, $<$0.001"],
            ["Kidney mortality", "0.056 (0.013, 0.107), 8/9, 0.057", "0.087 (0.036, 0.139), 8/9, 0.010"],
            ["COVID-19 mortality", "0.006 ($-$0.121, 0.131), 5/9, 0.925", "0.053 ($-$0.093, 0.191), 7/9, 0.449"]]
    table("app_earlier", "Locked minority-class F1 differences in the earlier implementation of the frozen configuration "
          "and in the present reimplementation: difference (95\\% CI), paired wins, Holm-adjusted $p$. The two runs used "
          "different generator seeds; the earlier run also sized the minority candidate pool as five times the larger of "
          "$q_1$ and $q_0-q_1$, which with the present seeds changes the Vigitel effects by less than 0.01.",
          "tab:app-earlier", "Task & Earlier implementation & Present analysis", rows, "lXX")


def tabpfn():
    path = RES / "tabpfn" / "tabpfn_comparisons.csv"
    if not path.exists():
        return
    c = pd.read_csv(path)
    rows = []
    for a, name in (("tabpfn_only", "TabPFN"), ("four_classifiers", "All four learners")):
        for t in TASKS:
            r = c[(c.analysis == a) & (c.task == t)].iloc[0]
            n = int(r.wins + r.losses + (0 if (r.wins + r.losses) else 0))
            rows.append([name if t == TASKS[0] else "", LABEL[t], f(r.reference_minority_f1), f(r.method_minority_f1),
                         f"{f(r.difference_minority_f1)} ({f(r.ci_low)}, {f(r.ci_high)})",
                         f"{int(r.wins)}/{3 if a == 'tabpfn_only' else 12}", p(r.p_holm),
                         p(r.p_holm_wilcoxon) if a == "four_classifiers" else "--",
                         f"{f(r.reference_macro_f1)} $\\rightarrow$ {f(r.method_macro_f1)}"])
    table("app_tabpfn", "Nested cross-validation with TabPFN as the downstream learner, alone (three seed pairs) and pooled "
          "with the three original classifiers (twelve seed--learner pairs). $p_{\\mathrm{swap}}$: Holm-adjusted record-level "
          "prediction-swap test; $p_{\\mathrm{W}}$: Holm-adjusted exact Wilcoxon test over twelve pairs; with three pairs the smallest "
          "attainable two-sided value is 0.25, so it is not reported (--). Macro-F1: Standard $\\rightarrow$ \\sepa{}.", "tab:app-tabpfn",
          "Learners & Task & Std & \\sepa{} & Difference (95\\% CI) & Wins & $p_{\\mathrm{swap}}$ & $p_{\\mathrm{W}}$ & Macro-F1", rows,
          "llrrlrrrl", sep=2.5)


def cutoff():
    s = pd.read_csv(RES / "cutoff" / "cutoff_summary.csv")
    v = pd.read_csv(RES / "cutoff" / "sepaware_vs_real.csv")
    tt = pd.read_csv(RES / "cutoff" / "cutoff_tests.csv")
    q = lambda t, comp, c, m: tt[(tt.task == t) & (tt.comparison == comp) & (tt.cutoff == c) & (tt.metric == m)].iloc[0].p_holm
    g = lambda t, m, c, k: s[(s.task == t) & (s.method == m) & (s.cutoff == c)][k].iloc[0]
    rows = []
    for t in TASKS:
        r = v[v.task == t].iloc[0]
        rows.append([LABEL[t], f(g(t, "real", "fair", "minority_f1")),
                     f(g(t, "sepaware", "fair", "minority_f1")), f"{f(r.difference_minority_f1)} ({f(r.ci_low)}, {f(r.ci_high)})",
                     p(r.p_holm), f"{f(r.difference_macro_f1)} ({f(r.macro_ci_low)}, {f(r.macro_ci_high)})",
                     p(q(t, "sepaware_vs_real", "fair", "macro"))])
    table("real_vs_sepa", "Synthetic-only training compared with training on the real records, all records tested once "
          "(five outer folds). Real: the same three classifiers and the same training-only threshold rule fitted to the real "
          "training rows of each outer fold. Standard CTGAN values are given in Table~\\ref{tab:app-cutoff}. Values are means over nine models (three seeds $\\times$ three classifiers). "
          "Differences are \\sepa{} minus Real with feature-group bootstrap 95\\% CIs; $p$: Holm-adjusted record-level "
          "prediction-swap test.", "tab:real",
          " & \\multicolumn{4}{c}{Minority-class F1} & \\multicolumn{2}{c}{Macro-F1}\\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\n"
          "Task & Real & \\sepa{} & \\sepa{} $-$ Real (95\\% CI) & $p$ & \\sepa{} $-$ Real (95\\% CI) & $p$", rows, "lrrlrlr", sep=2)
    def mark(t, m, c, metric):
        s = {"real": [("real_vs_standard", "a")], "standard": [],
             "sepaware": [("sepaware_vs_standard", "a"), ("sepaware_vs_real", "b")]}[m]
        k = "".join(sym for comp, sym in s if q(t, comp, c, metric) < 0.05)
        return f"\\textsuperscript{{{k}}}" if k else "\\phantom{\\textsuperscript{a}}"
    rows = []
    for t in TASKS:
        for c, name in (("fixed_0.5", "Fixed 0.5"), ("fair", "Learned")):
            rows.append([LABEL[t] if c == "fixed_0.5" else "", name]
                        + [f(g(t, m, c, k)) + mark(t, m, c, k.split("_")[0]) for k in ("minority_f1", "macro_f1")
                           for m in ("real", "standard", "sepaware")])
    table("app_cutoff", "Effect of the decision threshold, all records tested once. Fixed 0.5: every model classifies at a "
          "predicted probability of 0.5. Learned: each model's threshold is learned from out-of-fold predictions on its own "
          "training data, as in all analyses of this paper. Real: trained on the real training rows; Std and \\sepa{}: "
          "trained on synthetic records only. Holm-adjusted record-level prediction-swap test, $p<0.05$: \\textsuperscript{a} versus Std; \\textsuperscript{b} \\sepa{} versus Real. In the kidney task at 0.5, almost no model predicted any death, and the significant differences there are below 0.01.", "tab:app-cutoff",
          " & & \\multicolumn{3}{c}{Minority-class F1} & \\multicolumn{3}{c}{Macro-F1}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\n"
          "Task & Threshold & Real & Std & \\sepa{} & Real & Std & \\sepa{}", rows, "llrrrrrr")


def imputation():
    d = pd.read_csv(RES / "imputation" / "imputation_comparison.csv")
    names = {"vigitel_obesity": "Vigitel obesity", "brfss_obesity": "BRFSS obesity", "brfss_smoking": "BRFSS smoking"}
    rows = []
    for t in names:
        for v, label in (("median_only", "Median (primary)"), ("missing_indicator", "+ indicators")):
            r = d[(d.task == t) & (d.variant == v)].iloc[0]
            rows.append([names[t] if v == "median_only" else "", label, f(r.standard_minority_f1), f(r.sepaware_minority_f1),
                         f"{f(r.difference_minority_f1)} ({f(r.ci_low)}, {f(r.ci_high)})", f"{int(r.wins)}/9", p(r.p_holm),
                         f(r.difference_macro_f1)])
    table("app_imputation", "Missing-data sensitivity analysis on the locked partition of the three tasks with missing predictor "
          "values. Median: training-partition median imputation, as in all other analyses. Median + indicators: the same "
          "imputation with a binary missing-value indicator added for every incomplete predictor (3, 9 and 14 indicators). "
          "Difference: \\sepa{} minus Standard minority-class F1, mean of nine paired models, with feature-group bootstrap 95\\% CI; "
          "$p$: Holm-adjusted record-level prediction-swap test.", "tab:app-imputation",
          "Task & Imputation & Std & \\sepa{} & Difference (95\\% CI) & Wins & $p$ & $\\Delta$Macro-F1", rows, "llrrlrrr", sep=3)


if __name__ == "__main__":
    by_classifier(); budget(); inner_scores(); earlier(); tabpfn(); cutoff(); imputation()
