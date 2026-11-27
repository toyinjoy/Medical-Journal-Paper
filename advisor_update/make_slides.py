#!/usr/bin/env python3
"""Two-page results summary (fixed 0.5 cut-off vs fair cut-off) from results/rebuild/cutoff/cutoff_summary.csv."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
TASKS = [("vigitel_obesity", "Vigitel obesity"), ("vigitel_smoking", "Vigitel smoking"),
         ("kidney_mortality", "Kidney 365-day mortality"), ("covid_mortality", "COVID-19 mortality")]
METHODS = [("real", "Real data"), ("standard", "Pure CTGAN"), ("sepaware", "SepAware")]
TITLES = {"fixed_0.5": "Results with a fixed cut-off of 0.5 for every model",
          "fair": "Results with a fair cut-off: each model sets its own from its training data"}


def sig(tests: pd.DataFrame, task: str, comparison: str, cut: str, metric: str) -> bool:
    r = tests[(tests.task == task) & (tests.comparison == comparison) & (tests.cutoff == cut) & (tests.metric == metric)]
    return bool(r.p_holm.iloc[0] < 0.05)


def table(df: pd.DataFrame, tests: pd.DataFrame, cut: str) -> str:
    lines = []
    for key, label in TASKS:
        cells = []
        for metric in ("macro_f1", "minority_f1"):
            tm = metric.split("_")[0]
            vals = {m: df[(df.task == key) & (df.method == m) & (df.cutoff == cut)][metric].iloc[0] for m, _ in METHODS}
            best = max(vals.values())
            marks = {"real": "*" if sig(tests, key, "real_vs_standard", cut, tm) else "",
                     "standard": "",
                     "sepaware": ("*" if sig(tests, key, "sepaware_vs_standard", cut, tm) else "")
                                 + ("\\dagger" if sig(tests, key, "sepaware_vs_real", cut, tm) else "")}
            for m, _ in METHODS:
                v = f"\\textbf{{{vals[m]:.3f}}}" if abs(vals[m] - best) < 5e-4 else f"{vals[m]:.3f}"
                cells.append(v + (f"$^{{{marks[m]}}}$" if marks[m] else "\\phantom{$^{*}$}"))
        lines.append(label + " & " + " & ".join(cells) + r"\\")
    return "\n".join(lines)


def p_text(x: float) -> str:
    return "\\textless{}0.001" if x < 0.001 else f"{x:.3f}"


def tests_page(tests: pd.DataFrame) -> str:
    names = {"sepaware_vs_standard": "SepAware $-$ Pure CTGAN", "sepaware_vs_real": "SepAware $-$ Real data",
             "real_vs_standard": "Real data $-$ Pure CTGAN"}
    lines = []
    for key, label in TASKS:
        for i, (comp, name) in enumerate(names.items()):
            cells = []
            for cut in ("fixed_0.5", "fair"):
                for metric in ("macro", "minority"):
                    r = tests[(tests.task == key) & (tests.comparison == comp) & (tests.cutoff == cut) & (tests.metric == metric)].iloc[0]
                    d = f"{r.difference:+.3f}".replace("-", "$-$")
                    cells += [f"\\textbf{{{d}}}" if r.p_holm < 0.05 else d, p_text(r.p_holm)]
            lines.append((label if i == 0 else "") + " & " + name + " & " + " & ".join(cells) + r"\\")
        lines.append(r"\addlinespace[4pt]")
    return rf"""
\noindent\colorbox{{bar}}{{\parbox{{\dimexpr\textwidth-2\fboxsep}}{{\vspace{{6pt}}\color{{white}}\LARGE\bfseries Statistical tests for both cut-offs\vspace{{6pt}}}}}}

\vspace*{{\fill}}
\begin{{center}}
\normalsize
\renewcommand{{\arraystretch}}{{1.15}}
\setlength{{\tabcolsep}}{{7pt}}
\begin{{tabular}}{{ll rr rr @{{\hspace{{20pt}}}} rr rr}}
\toprule
 & & \multicolumn{{4}}{{c}}{{\textbf{{Fixed cut-off 0.5}}}} & \multicolumn{{4}}{{c}}{{\textbf{{Fair cut-off}}}}\\
\cmidrule(r{{14pt}}){{3-6}}\cmidrule{{7-10}}
 & & \multicolumn{{2}}{{c}}{{Macro-F1}} & \multicolumn{{2}}{{c}}{{Minority F1}} & \multicolumn{{2}}{{c}}{{Macro-F1}} & \multicolumn{{2}}{{c}}{{Minority F1}}\\
\textbf{{Dataset}} & \textbf{{Comparison}} & Diff. & \textit{{p}} & Diff. & \textit{{p}} & Diff. & \textit{{p}} & Diff. & \textit{{p}}\\
\midrule
{chr(10).join(lines[:-1])}
\bottomrule
\end{{tabular}}
\end{{center}}
\vspace*{{\fill}}

\noindent{{\color{{muted}}\normalsize Diff.: mean paired difference over 9 model pairs (same seed and classifier). \textit{{p}}: two-sided paired permutation test (10{{,}}000 random swaps of the two models' predictions per patient), Holm-adjusted across the four datasets. Bold: \textit{{p}}\,\textless{{}}\,0.05. Kidney at 0.5: nearly every model predicts no deaths, so the differences are close to zero.}}
"""


def page(df: pd.DataFrame, tests: pd.DataFrame, cut: str) -> str:
    head = " & ".join(name for _, name in METHODS)
    return rf"""
\noindent\colorbox{{bar}}{{\parbox{{\dimexpr\textwidth-2\fboxsep}}{{\vspace{{6pt}}\color{{white}}\LARGE\bfseries {TITLES[cut]}\vspace{{6pt}}}}}}

\vspace*{{\fill}}
\begin{{center}}
\large
\renewcommand{{\arraystretch}}{{1.6}}
\setlength{{\tabcolsep}}{{11pt}}
\begin{{tabular}}{{lccc@{{\hspace{{26pt}}}}ccc}}
\toprule
 & \multicolumn{{3}}{{c}}{{\textbf{{Macro-F1}}}} & \multicolumn{{3}}{{c}}{{\textbf{{Minority-class F1}}}}\\
\cmidrule(r{{18pt}}){{2-4}}\cmidrule{{5-7}}
\textbf{{Dataset}} & {head} & {head}\\
\midrule
{table(df, tests, cut)}
\bottomrule
\end{{tabular}}
\end{{center}}
\vspace*{{\fill}}

\noindent{{\color{{muted}}\normalsize All patients tested once (five-fold cross-validation). Each value is the mean of 9 models (3 generator seeds $\times$ 3 classifiers). Best value per dataset and metric in bold. Pure CTGAN and SepAware are trained on synthetic data only. Significant difference (Holm-adjusted paired permutation test, \textit{{p}}\,\textless{{}}\,0.05): * vs Pure CTGAN; $\dagger$ vs Real data.}}
"""


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "rebuild" / "cutoff" / "cutoff_summary.csv")
    tests = pd.read_csv(ROOT / "results" / "rebuild" / "cutoff" / "cutoff_tests.csv")
    tex = r"""\documentclass[12pt]{article}
\usepackage[paperwidth=13.333in,paperheight=7.5in,margin=0.6in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{booktabs}
\usepackage{xcolor}
\definecolor{bar}{HTML}{1F4E79}
\definecolor{muted}{HTML}{52514E}
\pagestyle{empty}
\setlength{\parindent}{0pt}
\begin{document}
""" + page(df, tests, "fixed_0.5") + "\n\\newpage\n" + page(df, tests, "fair") + "\n\\newpage\n" + tests_page(tests) + "\n\\end{document}\n"
    (HERE / "cutoff_results.tex").write_text(tex)
    subprocess.run(["tectonic", "--only-cached", "cutoff_results.tex"], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
