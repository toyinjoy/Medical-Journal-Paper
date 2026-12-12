#!/usr/bin/env python3
"""Progressive-replacement mixtures: candidate-ID overlap and the fraction actually replaced (review item 09).

Regenerates the locked 30-epoch methods-sized pools and the Standard / SepAware selections
(audit_repair.regenerate, same seeds as run_mechanism.py), checks them against the saved
locked run, and rebuilds every progressive-replacement mixture exactly as
run_mechanism.run_unit does (same replacement seed and the same order of random draws:
f = 0.25, 0.5, 0.75, class 0 then class 1). For every task x class x seed x f it reports

- overlap between the full Standard and SepAware selections (shared candidate IDs);
- k = round(f q) rows drawn from the SepAware selection, how many of them were already in
  the Standard selection, and therefore the actual number / fraction of rows that differ
  from the Standard set (nominal f vs actual);
- distinct IDs and exact duplicate feature rows in the mixture.

It then re-expresses the saved mechanism results (results/rebuild/mechanism/units/*/replacement.csv)
on the actual-replacement axis and compares the dose-response slopes.

    python code/scripts/audit_mixtures.py

Outputs: results/rebuild/audit/mixture_*.csv
"""
from __future__ import annotations

import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from audit_repair import TASKS, dup_rows, regenerate  # noqa: E402
from run_mechanism import FRACTIONS  # noqa: E402
from run_nested import limit_threads  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
MECH = ROOT / "results" / "rebuild" / "mechanism" / "units"


def audit_unit(task: str, seed_index: int) -> list[dict]:
    limit_threads(1)
    r = regenerate(task, seed_index)
    sub, features = r["sub"], r["split"].features
    chosen = r["chosen"]
    rng = np.random.default_rng(r["seeds"]["replacement"])      # run_mechanism.py line 122
    rows = []
    for f in FRACTIONS:                                           # run_mechanism.py lines 124-135, verbatim order
        per_class = {}
        for label in (0, 1):
            std = chosen["standard"][label].chosen; sep = chosen["sepaware"][label].chosen; q = len(std)
            if f == 0.0:
                a = np.empty(0, dtype=std.dtype); mix = std
            elif f == 1.0:
                a = sep; mix = sep
            else:
                k = int(round(f * q))
                a = rng.choice(sep, k, replace=False)
                mix = np.concatenate([a, std[~np.isin(std, a)][: q - k]])
            per_class[label] = (std, sep, a, mix, q)
        for label, (std, sep, a, mix, q) in per_class.items():
            shared = int(np.isin(sep, std).sum())
            new = int((~np.isin(mix, std)).sum())
            rows.append({"task": task, "seed_index": seed_index, "label": label, "fraction_nominal": f, "quota": q,
                         "selection_matches_saved_run": bool(r["matches_saved"].get("standard") and r["matches_saved"].get("sepaware")),
                         "repair_fraction_sepaware": chosen["sepaware"][label].repair_fraction,
                         "standard_sepaware_shared": shared, "standard_sepaware_overlap_fraction": shared / q,
                         "k_drawn_from_sepaware": len(a), "drawn_already_in_standard": int(np.isin(a, std).sum()),
                         "rows_differing_from_standard": new, "fraction_actual": new / q,
                         "max_achievable_fraction": 1 - shared / q,
                         "actual_over_nominal": (new / q) / f if f > 0 else np.nan,
                         "distinct_ids": int(len(np.unique(mix))), "ids_equal_quota": bool(len(np.unique(mix)) == q == len(mix)),
                         "exact_dup_rows_mixture": dup_rows(sub, mix, features),
                         "exact_dup_rows_standard": dup_rows(sub, std, features),
                         "exact_dup_rows_sepaware": dup_rows(sub, sep, features)})
        tot_q = sum(v[4] for v in per_class.values())
        tot_new = sum(int((~np.isin(v[3], v[0])).sum()) for v in per_class.values())
        tot_shared = sum(int(np.isin(v[1], v[0]).sum()) for v in per_class.values())
        tot_k = sum(len(v[2]) for v in per_class.values())
        rows.append({"task": task, "seed_index": seed_index, "label": "all", "fraction_nominal": f, "quota": tot_q,
                     "standard_sepaware_shared": tot_shared, "standard_sepaware_overlap_fraction": tot_shared / tot_q,
                     "k_drawn_from_sepaware": tot_k, "rows_differing_from_standard": tot_new, "fraction_actual": tot_new / tot_q,
                     "max_achievable_fraction": 1 - tot_shared / tot_q,
                     "actual_over_nominal": (tot_new / tot_q) / f if f > 0 else np.nan,
                     "distinct_ids": int(sum(len(np.unique(v[3])) for v in per_class.values()))})
    return rows


def dose(units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rep = pd.concat([pd.read_csv(p) for p in MECH.glob("*/s*/replacement.csv")], ignore_index=True)
    ax = units[units.label.eq("all")][["task", "seed_index", "fraction_nominal", "fraction_actual"]]
    minority = units[units.label.eq(1)][["task", "seed_index", "fraction_nominal", "fraction_actual"]].rename(
        columns={"fraction_actual": "fraction_actual_minority"})
    rep = rep.merge(ax, left_on=["task", "seed_index", "fraction"], right_on=["task", "seed_index", "fraction_nominal"],
                    validate="many_to_one").merge(minority, on=["task", "seed_index", "fraction_nominal"], validate="many_to_one")
    out = []
    for task, g in rep.groupby("task"):
        slopes = {"nominal": [], "actual_all": [], "actual_minority": []}
        for _, pair in g.groupby(["seed_index", "classifier"]):
            pair = pair.sort_values("fraction")
            slopes["nominal"].append(np.polyfit(pair.fraction, pair.minority_f1, 1)[0])
            slopes["actual_all"].append(np.polyfit(pair.fraction_actual, pair.minority_f1, 1)[0])
            slopes["actual_minority"].append(np.polyfit(pair.fraction_actual_minority, pair.minority_f1, 1)[0])
        row = {"task": task, "n_pairs": len(slopes["nominal"])}
        for k, v in slopes.items():
            v = np.array(v)
            row[f"mean_slope_{k}"] = v.mean(); row[f"positive_slopes_{k}"] = int((v > 0).sum())
            row[f"p_wilcoxon_{k}"] = 1.0 if np.allclose(v, 0) else float(wilcoxon(v, method="exact").pvalue)
        fa = ax[ax.task.eq(task)].groupby("fraction_nominal").fraction_actual.agg(["mean", "min", "max"])
        for f in (0.25, 0.5, 0.75, 1.0):
            row[f"actual_at_{f}"] = f"{fa.loc[f, 'mean']:.3f} [{fa.loc[f, 'min']:.3f}, {fa.loc[f, 'max']:.3f}]"
        out.append(row)
    return pd.DataFrame(out), rep


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=4); args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(t, s) for t in TASKS for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        units = pd.DataFrame([r for part in ex.map(audit_unit, *zip(*jobs)) for r in part])
    units.to_csv(OUT / "mixture_overlap_units.csv", index=False)
    summary = units.groupby(["task", "label", "fraction_nominal"], sort=False).agg(
        quota=("quota", "first"), overlap_fraction=("standard_sepaware_overlap_fraction", "mean"),
        fraction_actual_mean=("fraction_actual", "mean"), fraction_actual_min=("fraction_actual", "min"),
        fraction_actual_max=("fraction_actual", "max"), max_achievable=("max_achievable_fraction", "mean"),
        distinct_ids_min=("distinct_ids", "min")).reset_index()
    summary.to_csv(OUT / "mixture_overlap_summary.csv", index=False)
    slopes, rep = dose(units)
    slopes.to_csv(OUT / "mixture_dose_slopes.csv", index=False)
    rep.to_csv(OUT / "mixture_dose_points.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("all selections match saved run:", bool(units.selection_matches_saved_run.dropna().all()))
    print("all mixtures have q distinct IDs:", bool(units.ids_equal_quota.dropna().all()))
    print(summary.round(3).to_string()); print(slopes.round(4).to_string())


if __name__ == "__main__":
    main()
