#!/usr/bin/env python3
"""SimpleTableDiffusion v2 vs CTGAN vs real data on Vigitel smoking (experiments/protocol/STD_V2_PROTOCOL.md).

Arms, pooled over the five outer test folds (each record tested once) x 3 seeds x 3 classifiers:
  real              trained on the real training partition (results/rebuild/_predictions/trtr_outer)
  ctgan_standard    CTGAN, random quota          } corrected-type smoking run
  ctgan_sepaware    CTGAN + SepAware             } (results/rebuild/_predictions/smoking_types)
  std_standard      STD v2, random quota          } run_std.py --phase outer
  std_sepaware      STD v2 + SepAware             }
  std_v1_standard   STD v1 (BRACIS build, label generated with the record), random quota

Contrasts and tests are those of analyze_confirm_ddpm.py (group-level swap test, group bootstrap, AUPRC
bootstrap). Primary family (4 contrasts, Holm within metric): std_sepaware - real, std_standard - real,
std_standard - ctgan_standard, std_sepaware - ctgan_sepaware. Secondary family: everything else listed in
SECONDARY. Decision rules in the protocol, section 5.

Outputs in results/rebuild/std/: std_contrasts.csv, std_summary.csv, std_per_fold.csv, std_decisions.csv,
std_diagnostics.csv, std_tuning.csv (copy of tuning.csv), REPORT.md
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

import analyze_confirm_ddpm as ACD  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, nested_stage  # noqa: E402

warnings.filterwarnings("ignore")
BASE = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
OUT = BASE / "std"
STD_PRED = BASE / "_predictions" / "std" / "outer"
CTGAN_PRED = BASE / "_predictions" / "smoking_types" / "vigitel_smoking"
TASK = "vigitel_smoking"
SEEDS = (0, 1, 2)
STAGES = [nested_stage(k) for k in ALL_FOLDS]
ARMS = ["real", "ctgan_standard", "ctgan_sepaware", "std_standard", "std_sepaware", "std_v1_standard"]
PRIMARY = [("std_sepaware", "real"), ("std_standard", "real"), ("std_standard", "ctgan_standard"),
           ("std_sepaware", "ctgan_sepaware")]
SECONDARY = [("std_sepaware", "std_standard"), ("std_standard", "std_v1_standard"), ("std_v1_standard", "ctgan_standard"),
             ("ctgan_sepaware", "real"), ("ctgan_standard", "real"), ("ctgan_sepaware", "ctgan_standard")]
ALPHA = 0.05
MISSING: list[str] = []


def stage_arrays(stage: str, seed: int, manifest: dict) -> dict | None:
    """{arm__clf__prediction/probability, y, g, ids} for one outer fold and seed; None if a source is missing."""
    from analyze_cutoff import real_predictions
    std_file = STD_PRED / f"{stage}_s{seed}.npz"
    ctgan_file = CTGAN_PRED / f"{stage}_s{seed}.npz"
    if not std_file.exists():
        MISSING.append(f"STD outer unit {stage} s{seed}"); return None
    s = np.load(std_file)
    out = {"y": s["y_test"].astype(int), "g": s["test_groups"], "ids": s["test_row_ids"]}
    real = real_predictions(TASK, stage, seed, manifest)
    assert np.array_equal(real["y_test"].astype(int), out["y"]), f"{stage}: real-data predictions misaligned"
    sources = {"real": (real, "")}
    if ctgan_file.exists():
        c = np.load(ctgan_file)
        assert np.array_equal(c["test_row_ids"], out["ids"]), f"{stage}: CTGAN predictions misaligned"
        sources.update({"ctgan_standard": (c, "standard__"), "ctgan_sepaware": (c, "sepaware__")})
    else:
        MISSING.append(f"CTGAN corrected-type predictions {stage} s{seed} (run_smoking_types.py)")
    for arm in ("std_standard", "std_sepaware", "std_v1_standard"):
        if f"{arm}__{CLASSIFIERS[0]}__prediction" in s:
            sources[arm] = (s, f"{arm}__")
        else:
            MISSING.append(f"{arm} {stage} s{seed} (generator failed: see provenance.json)")
    for arm, (src, prefix) in sources.items():
        for c in CLASSIFIERS:
            out[f"{arm}__{c}__prediction"] = src[f"{prefix}{c}__prediction"].astype(int)
            out[f"{arm}__{c}__probability"] = src[f"{prefix}{c}__probability"].astype(float)
    return out


def pooled(stages: list[str], manifest: dict):
    """y, g, {arm: [9 predictions]}, {arm: [9 probabilities]}, seeds; arms missing anywhere are dropped."""
    seeds, per_seed = [], []
    for s in SEEDS:
        parts = [stage_arrays(st, s, manifest) for st in stages]
        if all(p is not None for p in parts):
            seeds.append(s); per_seed.append(parts)
    if not seeds:
        return None
    first = per_seed[0]
    y = np.concatenate([p["y"] for p in first]); g = np.concatenate([p["g"] for p in first])
    ids = np.concatenate([p["ids"] for p in first])
    assert len(np.unique(ids)) == len(ids)
    arms = [a for a in ARMS if all(f"{a}__{CLASSIFIERS[0]}__prediction" in p for parts in per_seed for p in parts)]
    preds = {a: [] for a in arms}; probs = {a: [] for a in arms}
    for parts in per_seed:
        assert np.array_equal(ids, np.concatenate([p["ids"] for p in parts]))
        for c in CLASSIFIERS:
            for a in arms:
                preds[a].append(np.concatenate([p[f"{a}__{c}__prediction"] for p in parts]))
                probs[a].append(np.concatenate([p[f"{a}__{c}__probability"] for p in parts]))
    return y, g, preds, probs, seeds


def summary_rows(y, preds, probs, label: str) -> list[dict]:
    rows = []
    for a in preds:
        rows.append({"folds": label, "arm": a, **ACD.benchmarks(y),
                     "minority_f1": np.mean([f1_score(y, q, zero_division=0) for q in preds[a]]),
                     "macro_f1": np.mean([f1_score(y, q, average="macro", zero_division=0) for q in preds[a]]),
                     "auprc": np.mean([average_precision_score(y, q) for q in probs[a]]),
                     "sensitivity": np.mean([recall_score(y, q, zero_division=0) for q in preds[a]]),
                     "precision": np.mean([precision_score(y, q, zero_division=0) for q in preds[a]]),
                     "predicted_positive_rate": np.mean([q.mean() for q in preds[a]])})
    return rows


def status(row) -> str:
    i = bool(row.minority_diff > 0 and row.minority_p_holm < ALPHA)
    ii = bool(row.auprc_ci_low > 0)
    return "established" if i and ii else "threshold-dependent gain" if i else "not established"


def decide(contrasts: pd.DataFrame) -> list[dict]:
    prim = contrasts[contrasts.family == "primary"].set_index(["a", "b"])
    if len(prim) < len(PRIMARY) or prim.minority_diff.isna().any():
        return [{"question": "all", "verdict": "undecided: primary contrasts incomplete"}]
    st = {k: status(prim.loc[k]) for k in PRIMARY}
    out = []
    for question, keys in (("Beats real data", PRIMARY[:2]), ("Beats CTGAN", PRIMARY[2:])):
        verdicts = {f"{a} - {b}": st[(a, b)] for a, b in keys}
        best = ("established" if "established" in verdicts.values() else
                "threshold-dependent gain only" if "threshold-dependent gain" in verdicts.values() else "not established")
        out.append({"question": question, "verdict": best, "contrasts": json.dumps(verdicts)})
    return out


def main() -> None:
    manifest = load_manifest(MANIFEST)
    OUT.mkdir(parents=True, exist_ok=True)
    data = pooled(STAGES, manifest)
    if data is None:
        raise SystemExit("No complete seed: run run_std.py --phase outer first.\n" + "\n".join(MISSING))
    y, g, preds, probs, seeds = data
    rows = []
    for family, pairs in (("primary", PRIMARY), ("secondary", SECONDARY)):
        for a, b in pairs:
            if a in preds and b in preds:
                print(f"  {family}: {a} - {b}", flush=True)
                rows.append({"family": family, "a": a, "b": b, "n_seeds": len(seeds), **ACD.benchmarks(y),
                             **ACD.contrast(y, g, preds, probs, a, b, ("STD", TASK, "outer0-4"))})
            else:
                rows.append({"family": family, "a": a, "b": b, "n_seeds": len(seeds), "note": "arm missing"})
    contrasts = pd.DataFrame(rows)
    if "minority_p_group" in contrasts:
        contrasts = ACD.add_holm(contrasts, "family")
    decisions = decide(contrasts) if "minority_diff" in contrasts else []
    summary = pd.DataFrame(summary_rows(y, preds, probs, "outer0-4"))
    folds = []
    for st in STAGES:
        d = pooled([st], manifest)
        if d is not None:
            folds += [{"stage": st, **r} for r in summary_rows(d[0], d[2], d[3], st)]
    diag = [pd.read_csv(p) for p in sorted((OUT / "units").glob("*/diagnostics.csv"))]
    diag = pd.concat(diag) if diag else pd.DataFrame()
    tuning = pd.read_csv(OUT / "tuning.csv") if (OUT / "tuning.csv").exists() else pd.DataFrame()
    contrasts.to_csv(OUT / "std_contrasts.csv", index=False); summary.to_csv(OUT / "std_summary.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "std_per_fold.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / "std_decisions.csv", index=False)
    diag.to_csv(OUT / "std_diagnostics.csv", index=False)

    cols = ["family", "a", "b", "n_seeds", "minority_diff", "minority_ci_low", "minority_ci_high", "minority_p_group",
            "minority_p_holm", "auprc_diff", "auprc_ci_low", "auprc_ci_high", "macro_diff"]
    lines = ["# SimpleTableDiffusion v2 on Vigitel smoking: report", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `code/scripts/analyze_std.py`. Protocol: "
             "`experiments/protocol/STD_V2_PROTOCOL.md`. Five outer folds pooled; intervals and tests condition on the "
             "fitted generators and models.", "", "## Decisions (rules fixed in the protocol)", "",
             ACD.fmt(pd.DataFrame(decisions), ["question", "verdict", "contrasts"]),
             "## Contrasts (first arm minus second)", "", ACD.fmt(contrasts, cols),
             "## Arms (mean of models)", "",
             ACD.fmt(summary, ["arm", "minority_f1", "auprc", "macro_f1", "sensitivity", "precision",
                               "predicted_positive_rate", "prevalence", "all_positive_f1"]),
             "## Per outer fold (minority F1)", ""]
    if folds:
        pf = pd.DataFrame(folds).pivot(index="stage", columns="arm", values="minority_f1").reset_index()
        lines.append(ACD.fmt(pf, list(pf.columns)))
    if len(tuning):
        tv = tuning.pivot(index="config", columns="outer_fold", values="inner_pooled_minority_f1").reset_index()
        chosen = tuning[tuning.selected.astype(bool)][["outer_fold", "config"]]
        lines += ["## Tuning (inner folds only; pooled inner-test minority F1 of STD v2 Standard, seed 0)", "",
                  ACD.fmt(tv, list(tv.columns)), ACD.fmt(chosen, ["outer_fold", "config"])]
    if len(diag):
        d = diag.groupby("arm")[["exact_match_fraction", "dcr_median", "dcr_p05", "mia_auc"]].mean().reset_index()
        lines += ["## Memorization diagnostics (STD arms; mean over units)", "", ACD.fmt(d, list(d.columns))]
    lines += ["## Missing inputs", "", ("\n".join(f"- {m}" for m in sorted(set(MISSING))) or "None.") + "\n"]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    print(pd.DataFrame(decisions).to_string(index=False))


if __name__ == "__main__":
    main()
