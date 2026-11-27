#!/usr/bin/env python3
"""Significance tests for both threshold scenarios (fixed 0.5 and learned), all records tested once.

Reuses the pooled outer-fold predictions of analyze_cutoff.py (real-data, Standard CTGAN
and frozen SepAware models; 3 seeds x 3 classifiers per method). For every task, threshold
scenario, metric (minority-class F1, macro-F1) and pairwise comparison
(SepAware vs Standard, SepAware vs Real, Real vs Standard), it reports:

- mean paired difference over the nine (seed, classifier) pairs;
- record-level prediction-swap permutation test (10,000 permutations, two-sided);
- feature-group bootstrap 95% CI (5,000 replicates);
- exact Wilcoxon signed-rank test over the nine pairs and the number of pairs favoring the first method;
- Holm adjustment across the four tasks within each comparison x scenario x metric.

Output: results/rebuild/cutoff/cutoff_tests.csv
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from analyze_cutoff import OUT, pooled  # noqa: E402
from run_nested import TASKS  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, prediction_swap_test  # noqa: E402
from sepaware.study import MANIFEST  # noqa: E402

warnings.filterwarnings("ignore")
COMPARISONS = [("sepaware", "standard"), ("sepaware", "real"), ("real", "standard")]
SCENARIOS = ("fixed_0.5", "fair")
METRICS = {"minority": dict(pos_label=1), "macro": dict(average="macro")}


def main() -> None:
    manifest = load_manifest(MANIFEST)
    rows = []
    for t_index, task in enumerate(TASKS):
        p = pooled(task, manifest)
        keys = sorted(p["sepaware"])
        y, g = p["sepaware"][keys[0]][:2]
        preds = {(m, cut): [(p[m][k][3] >= 0.5).astype(int) if cut == "fixed_0.5" else p[m][k][2] for k in keys]
                 for m in p for cut in SCENARIOS}
        for c_index, (a, b) in enumerate(COMPARISONS):
            for s_index, cut in enumerate(SCENARIOS):
                for m_index, (metric, kw) in enumerate(METRICS.items()):
                    seed = 20261128 + 1000 * t_index + 100 * c_index + 10 * s_index + m_index
                    first, second = preds[(a, cut)], preds[(b, cut)]
                    diff, pval = prediction_swap_test(y, second, first, permutations=10000, seed=seed, metric=metric)
                    lo, hi = group_bootstrap(y, second, first, g, replicates=5000, seed=seed, metric=metric)
                    per_pair = np.array([f1_score(y, u, zero_division=0, **kw) - f1_score(y, v, zero_division=0, **kw)
                                         for u, v in zip(first, second)])
                    p_w = 1.0 if np.allclose(per_pair, 0) else wilcoxon(per_pair, method="exact").pvalue
                    rows.append({"task": task, "comparison": f"{a}_vs_{b}", "cutoff": cut, "metric": metric,
                                 "first": float(np.mean([f1_score(y, u, zero_division=0, **kw) for u in first])),
                                 "second": float(np.mean([f1_score(y, v, zero_division=0, **kw) for v in second])),
                                 "difference": diff, "ci_low": lo, "ci_high": hi, "p_swap": pval,
                                 "wins": int((per_pair > 0).sum()), "losses": int((per_pair < 0).sum()), "p_wilcoxon": p_w})
    out = pd.DataFrame(rows)
    for _, idx in out.groupby(["comparison", "cutoff", "metric"]).groups.items():
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_swap"].values)
        out.loc[idx, "p_holm_wilcoxon"] = holm(out.loc[idx, "p_wilcoxon"].values)
    out.to_csv(OUT / "cutoff_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
