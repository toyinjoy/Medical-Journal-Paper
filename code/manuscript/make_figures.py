#!/usr/bin/env python3
"""Figures for the manuscript (repository root) from results/rebuild (no new modeling).

fig2_effects.pdf     minority-F1 difference (SepAware - Standard): locked fold, nested pooled, per outer fold
fig3_budget.pdf      minority-F1 vs CTGAN epochs (locked), with train-on-real and all-positive references
fig4_mechanism.pdf   progressive replacement and minority-class coverage (if mechanism results exist)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))
from analyze_nested import minority, pooled  # noqa: E402

RES = ROOT / "results" / "rebuild"
OUT = ROOT / "figures"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
LABEL = {"vigitel_obesity": "Vigitel obesity", "vigitel_smoking": "Vigitel smoking",
         "kidney_mortality": "Kidney mortality", "covid_mortality": "COVID-19 mortality"}
SEP, STD = "#2a78d6", "#eb6834"          # categorical slots 1 and 2 (validated pair)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STAGES = ["locked", "outer1", "outer2", "outer3", "outer4"]

plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "pdf.fonttype": 42})


def fold_differences(task):
    out = []
    for st in STAGES:
        a = pooled(task, [st], "sepaware"); b = pooled(task, [st], "standard")
        out.append(np.mean([minority(a[k][0], a[k][2]) - minority(b[k][0], b[k][2]) for k in a]))
    return out


def fig2():
    locked = pd.read_csv(RES / "locked" / "locked_comparisons.csv")
    locked = locked[locked.primary == True].set_index("task")  # noqa: E712
    nested = pd.read_csv(RES / "nested" / "nested_comparisons.csv")
    nested = nested[(nested.method == "sepaware") & (nested.reference == "standard")].set_index("task")
    tab = RES / "tabpfn" / "tabpfn_comparisons.csv"
    tab = pd.read_csv(tab) if tab.exists() else None
    brfss = ROOT / "results" / "brfss"
    br = pd.read_csv(brfss / "brfss_comparisons.csv").set_index("task") if (brfss / "brfss_comparisons.csv").exists() else None
    extra = ["brfss_obesity", "brfss_smoking"] if br is not None else []
    n_rows = len(TASKS) + len(extra)
    fig, ax = plt.subplots(figsize=(6.3, 3.0 + 0.6 * len(extra)))
    rows = []
    for j, t in enumerate(extra):
        y0 = len(extra) - 1 - j
        rows.append(y0)
        r = br.loc[t]
        ax.plot([r.ci_low, r.ci_high], [y0] * 2, color=SEP, lw=2.0, solid_capstyle="round")
        ax.plot(r.difference_minority_f1, y0, "o", color=SEP, mec="white", mew=1.0, ms=7, zorder=3)
        f = pd.read_csv(brfss / "brfss_folds.csv"); f = f[f.task == t].difference_minority_f1
        ax.scatter(f, [y0 - 0.2] * len(f), s=14, color=SEP, alpha=0.45, lw=0, zorder=2)
    if extra:
        ax.axhline(len(extra) - 0.5, color=GRID, lw=1.0)
    for i, t in enumerate(TASKS):
        y0 = n_rows - 1 - i
        rows.append(y0)
        lk = locked.loc[t]; ns = nested.loc[t]
        ax.plot([lk.ci_low, lk.ci_high], [y0 + 0.22] * 2, color=MUTED, lw=1.6, solid_capstyle="round")
        ax.plot(lk.mean_difference_minority_f1, y0 + 0.22, "s", color="white", mec=INK, mew=1.2, ms=6, zorder=3)
        ax.plot([ns.ci_low, ns.ci_high], [y0] * 2, color=SEP, lw=2.0, solid_capstyle="round")
        ax.plot(ns.difference_minority_f1, y0, "o", color=SEP, mec="white", mew=1.0, ms=7, zorder=3)
        ax.scatter(fold_differences(t), [y0 - 0.2] * 5, s=14, color=SEP, alpha=0.45, lw=0, zorder=2)
        if tab is not None:
            r = tab[(tab.analysis == "tabpfn_only") & (tab.task == t)].iloc[0]
            ax.plot([r.ci_low, r.ci_high], [y0 - 0.38] * 2, color=STD, lw=1.6, solid_capstyle="round")
            ax.plot(r.difference_minority_f1, y0 - 0.38, "D", color=STD, mec="white", mew=0.8, ms=5, zorder=3)
    ax.axvline(0, color=MUTED, lw=0.8)
    names = [LABEL[t] for t in TASKS] + ["BRFSS obesity", "BRFSS smoking"][:len(extra)]
    order = list(range(len(TASKS))) + list(range(len(TASKS), len(TASKS) + len(extra)))
    ypos = [n_rows - 1 - i for i in range(len(TASKS))] + [len(extra) - 1 - j for j in range(len(extra))]
    ax.set_yticks(ypos); ax.set_yticklabels(names)
    ax.set_xlabel("Difference in minority-class F1 (SepAware $-$ Standard CTGAN)")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="s", color=MUTED, mfc="white", mec=INK, ls="-", label="Locked fold (95% CI)"),
               plt.Line2D([], [], marker="o", color=SEP, mec="white", ls="-", label="Nested CV, all records (95% CI)"),
               plt.Line2D([], [], marker="o", color=SEP, alpha=0.45, ls="", label="Individual outer folds")]
    if tab is not None:
        handles.append(plt.Line2D([], [], marker="D", color=STD, mec="white", ls="-", label="TabPFN, nested CV (95% CI)"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT / "fig2_effects.pdf", bbox_inches="tight"); plt.close(fig)


def fig3():
    s = pd.read_csv(RES / "locked" / "locked_summary_all.csv")
    trtr = pd.read_csv(RES / "locked" / "trtr_summary.csv").set_index("task")
    chance = pd.read_csv(RES / "locked" / "chance_references.csv").set_index("task")
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 2.2), sharex=True)
    for ax, t in zip(axes, TASKS):
        for method, color, name in (("methods__standard", STD, "Standard CTGAN"), ("methods__sepaware", SEP, "SepAware")):
            d = s[(s.task == t) & (s.method == method)].sort_values("epochs")
            ax.plot(d.epochs, d.minority_f1, "-o", color=color, lw=2, ms=4.5, mec="white", mew=0.8, label=name)
        ax.axhline(trtr.loc[t, "minority_f1"], color=INK, lw=1, ls="--", label="Train on real")
        ax.axhline(chance.loc[t, "all_positive_minority_f1"], color=MUTED, lw=0.9, ls=":", label="Predict all positive")
        ax.set_xscale("log"); ax.set_xticks([30, 100, 300]); ax.set_xticklabels(["30", "100", "300"])
        ax.minorticks_off(); ax.set_title(LABEL[t], fontsize=8.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("Minority-class F1 (locked)")
    fig.supxlabel("CTGAN training epochs", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(); fig.savefig(OUT / "fig3_budget.pdf", bbox_inches="tight"); plt.close(fig)


def fig4():
    mech = RES / "mechanism"
    if not (mech / "replacement_summary.csv").exists():
        print("fig4 skipped: mechanism results missing"); return
    rep = pd.read_csv(mech / "replacement_summary.csv"); cov = pd.read_csv(mech / "coverage_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    ax = axes[0]
    markers = dict(zip(TASKS, ["o", "s", "^", "D"]))
    short = {"vigitel_obesity": "Obesity", "vigitel_smoking": "Smoking", "kidney_mortality": "Kidney", "covid_mortality": "COVID-19"}
    for t in TASKS:
        d = rep[rep.task == t].sort_values("fraction")
        gain = d.minority_f1 - d.minority_f1.iloc[0]
        ax.plot(d.fraction, gain, "-", marker=markers[t], color=SEP, lw=1.5, ms=4.5, mec="white", mew=0.7)
        nudge = {"vigitel_obesity": 4, "vigitel_smoking": -4}.get(t, 0)
        ax.annotate(short[t], (1.0, gain.iloc[-1]), xytext=(4, nudge), textcoords="offset points", va="center",
                    fontsize=7, color=INK)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xlim(-0.04, 1.42); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_xlabel("Fraction of records from SepAware")
    ax.set_ylabel("Minority-class F1 gain vs Standard")
    ax.set_title("(a) Progressive replacement", fontsize=8.5, color=INK, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for ax, ykey, ylabel, title in ((axes[1], "recall", "$k$-NN recall", "(b) Precision and recall"),
                                    (axes[2], "coverage", "Coverage", "(c) Precision and coverage")):
        for t in TASKS:
            a = cov[(cov.task == t) & (cov.set == "standard")].iloc[0]; b = cov[(cov.task == t) & (cov.set == "sepaware")].iloc[0]
            ax.annotate("", xy=(b.precision, b[ykey]), xytext=(a.precision, a[ykey]),
                        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.9, shrinkA=4, shrinkB=4))
            ax.plot(a.precision, a[ykey], marker=markers[t], color=STD, ms=6, mec="white", mew=0.7, ls="")
            ax.plot(b.precision, b[ykey], marker=markers[t], color=SEP, ms=6, mec="white", mew=0.7, ls="")
        ax.set_xlabel("$k$-NN precision"); ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8.5, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", color=STD, ls="", label="Standard CTGAN"),
               plt.Line2D([], [], marker="o", color=SEP, ls="", label="SepAware")]
    handles += [plt.Line2D([], [], marker=markers[t], color=MUTED, ls="", label=short[t]) for t in TASKS]
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=7.2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(); fig.savefig(OUT / "fig4_mechanism.pdf", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig2(); fig3(); fig4()
