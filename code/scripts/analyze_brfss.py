#!/usr/bin/env python3
"""Analysis of the BRFSS 2023 replication (experiments/protocol/BRFSS_REPLICATION_PROTOCOL.md).

Pools the five outer folds (every respondent tested once per seed and classifier),
compares frozen SepAware with Standard CTGAN, applies the prespecified success
rule, and adds train-on-real and chance references.

Outputs in results/brfss/: brfss_comparisons.csv, brfss_folds.csv, brfss_summary.csv, brfss_references.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

import analyze_nested  # noqa: E402
from analyze_nested import compare, minority, pooled  # noqa: E402
from run_nested import CANDIDATES  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import fit_with_training_threshold  # noqa: E402
from sepaware.statistics import holm  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, load_split, nested_stage, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "brfss"
analyze_nested.PRED = OUT / "_predictions" / "nested"
TASKS = ["brfss_obesity", "brfss_smoking"]
STAGES = [nested_stage(k) for k in ALL_FOLDS]


def trtr(task: str):
    """Train on real, test on real, pooled over the five outer folds (3 classifiers)."""
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    ys, preds, probs = [], {}, {}
    for st in STAGES:
        s = load_split(task, st, manifest)
        rows, arrays = fit_with_training_threshold(s.train, s.test, s.features, s.target,
                                                   stable_seed(base, task, st, "classifier", 0), 4)
        ys.append(s.test[s.target].to_numpy(int))
        for name in ("LogisticRegression", "RandomForest", "CatBoost"):
            preds.setdefault(name, []).append(arrays[f"{name}__prediction"]); probs.setdefault(name, []).append(arrays[f"{name}__probability"])
    y = np.concatenate(ys)
    out = [(minority(y, np.concatenate(preds[n])), f1_score(y, np.concatenate(preds[n]), average="macro"),
            average_precision_score(y, np.concatenate(probs[n]))) for n in preds]
    return y, np.mean(out, axis=0)


def main() -> None:
    comps, folds, summary, refs = [], [], [], []
    for i, task in enumerate(TASKS):
        sep = pooled(task, STAGES, "sepaware"); std = pooled(task, STAGES, "standard")
        comps.append(compare(task, "sepaware", sep, "standard", std, 20261127 + i))
        for st in STAGES:
            a = pooled(task, [st], "sepaware"); b = pooled(task, [st], "standard")
            folds.append({"task": task, "stage": st,
                          "difference_minority_f1": np.mean([minority(a[k][0], a[k][2]) - minority(b[k][0], b[k][2]) for k in a])})
        for m in ["standard"] + CANDIDATES:
            p = pooled(task, STAGES, m); y = next(iter(p.values()))[0]
            summary.append({"task": task, "method": m, "minority_f1": np.mean([minority(y, v[2]) for v in p.values()]),
                            "macro_f1": np.mean([f1_score(y, v[2], average="macro") for v in p.values()]),
                            "auprc": np.mean([average_precision_score(y, v[3]) for v in p.values()])})
        y, (t_f1, t_macro, t_auprc) = trtr(task)
        prev = y.mean()
        refs.append({"task": task, "n": len(y), "positives": int(y.sum()), "prevalence": prev,
                     "all_positive_minority_f1": 2 * prev / (1 + prev), "trtr_minority_f1": t_f1, "trtr_macro_f1": t_macro,
                     "trtr_auprc": t_auprc})
    comps = pd.DataFrame(comps)
    comps["p_holm"] = holm(comps.p_record_swap.values)
    comps["p_holm_wilcoxon_macro"] = holm(comps.p_wilcoxon_macro.values)
    comps["replicated"] = (comps.difference_minority_f1 > 0) & (comps.wins >= 6) & (comps.p_holm < 0.05)
    refs = pd.DataFrame(refs).merge(comps[["task", "reference_minority_f1", "method_minority_f1", "reference_auprc", "method_auprc"]], on="task")
    for metric in ("minority_f1", "auprc"):
        chance = refs.prevalence
        trtr_v = refs[f"trtr_{metric}"]
        refs[f"gap_standard_{metric}"] = (refs[f"reference_{metric}"] - chance) / (trtr_v - chance)
        refs[f"gap_sepaware_{metric}"] = (refs[f"method_{metric}"] - chance) / (trtr_v - chance)
    comps.to_csv(OUT / "brfss_comparisons.csv", index=False)
    pd.DataFrame(folds).to_csv(OUT / "brfss_folds.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "brfss_summary.csv", index=False)
    refs.to_csv(OUT / "brfss_references.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(comps.round(4).to_string()); print(pd.DataFrame(folds).round(3).to_string())
    print(pd.DataFrame(summary).round(3).to_string()); print(refs.round(3).to_string())


if __name__ == "__main__":
    main()
