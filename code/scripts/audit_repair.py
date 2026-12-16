#!/usr/bin/env python3
"""Diversity-repair and scoring audit (review item 18).

1. Regenerates the locked 30-epoch methods-sized pools (same seeds as run_pipeline.py /
   run_mechanism.py), recomputes Standard, SepAware and SepAware-without-repair, checks the
   selections against the saved locked run (``methods__<variant>__selected`` in the saved
   prediction archives), and records every repair step for every task x class x seed:
   diversity ratio at each step, whether repair was triggered, rows actually changed,
   distinct IDs, overlap with Standard and exact duplicate feature rows. It also records
   how often each scoring edge case occurs (zero MAD, IQR fallback, clipping, grid
   boundaries, ties at the quota boundary).
2. Summarizes repair from saved files only (no regeneration) for the locked 100/300-epoch
   units and for all 300 nested-CV units.
3. Estimates the effect of repair on test performance: SepAware vs SepAware-without-repair,
   paired over the 9 models per task, from the saved locked predictions (30/100/300 epochs).

    python code/scripts/audit_repair.py            # all parts (part 1 regenerates 12 CTGAN-30 pools)
    python code/scripts/audit_repair.py --saved    # parts 2-3 only

Outputs: results/rebuild/audit/repair_*.csv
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
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import EPOCHS, TASKS, limit_threads  # noqa: E402
from sepaware import selection as S  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.statistics import group_bootstrap, holm, mean_pair_difference, minority_f1, prediction_swap_test  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
REBUILD = ROOT / "results" / "rebuild"
PRED = REBUILD / "_predictions" / "locked"
STAGE = "locked"
VARIANTS = ("standard", "sepaware", "sepaware_no_repair")


# --------------------------------------------------------------------------- regeneration (shared with audit_mixtures)

def regenerate(task: str, seed_index: int, epochs: int = EPOCHS) -> dict:
    """Locked-split pool, geometry and selections with the run seeds (run_pipeline.run_unit, methods pool)."""
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(task, STAGE, manifest, types="frozen")  # reproduces the saved pre-correction run
    features, target, train = split.features, split.target, split.train
    gseed = stable_seed(base, task, STAGE, "generator", seed_index)
    geo_seed = stable_seed(base, task, STAGE, "geometry", seed_index, epochs)
    sel_seed = stable_seed(base, task, STAGE, "selection", seed_index, epochs)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    pool, info = generate_pool(train, features, target, gseed, epochs, manifest["study"]["candidate_pool_multiplier"], "legacy")
    geometry = S.compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a_raw = S.anchor_raw(train, pool, target, split.anchors, split.nominal)
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    index = methods_prefix(pool, target, n0, n1)
    sub = pool.iloc[index].reset_index(drop=True)
    labels = sub[target].to_numpy(int)
    geo = geometry.subset(index); a01 = S.normalize01(a_raw[index])
    chosen = {v: S.select(v, sub, labels, {0: n0, 1: n1}, geo, a01, scale, features, sel_seed, nominal=split.nominal) for v in VARIANTS}
    # reproduction check against the saved locked run
    saved = PRED / task / f"e{epochs}_s{seed_index}.npz"
    match = {}
    if saved.exists():
        with np.load(saved) as a:
            for v in VARIANTS:
                mine = np.concatenate([index[chosen[v][c].chosen] for c in (0, 1)])
                match[v] = bool(np.array_equal(mine, a[f"methods__{v}__selected"]))
    return {"task": task, "seed_index": seed_index, "split": split, "sub": sub, "labels": labels, "geo": geo,
            "a01": a01, "a_raw": a_raw[index], "scale": scale, "chosen": chosen, "index": index, "seeds":
            {"generator": gseed, "geometry": geo_seed, "selection": sel_seed,
             "replacement": stable_seed(base, task, STAGE, "replacement", seed_index)},
            "quotas": {0: n0, 1: n1}, "matches_saved": match, "info": info}


def dup_rows(sub: pd.DataFrame, ids: np.ndarray, features: list[str]) -> int:
    return int(sub.iloc[ids][features].duplicated().sum())


# --------------------------------------------------------------------------- part 1

def edge_cases(values: np.ndarray, prefix: str) -> dict:
    x = np.asarray(values, float)
    med = np.median(x); mad = np.median(np.abs(x - med))
    iqr = np.quantile(x, 0.75) - np.quantile(x, 0.25)
    spread = 1.4826 * mad if 1.4826 * mad >= 1e-12 else iqr / 1.349
    z = (x - med) / spread if spread >= 1e-12 else np.zeros_like(x)
    return {f"{prefix}_mad_zero": bool(1.4826 * mad < 1e-12), f"{prefix}_iqr_fallback_zero": bool(1.4826 * mad < 1e-12 and iqr / 1.349 < 1e-12),
            f"{prefix}_frac_clipped_low": float(np.mean(z < -3)), f"{prefix}_frac_clipped_high": float(np.mean(z > 3))}


def audit_unit(task: str, seed_index: int) -> tuple[list[dict], list[dict]]:
    limit_threads(1)
    r = regenerate(task, seed_index)
    sub, labels, geo, a01, scale = r["sub"], r["labels"], r["geo"], r["a01"], r["scale"]
    features = r["split"].features; sel_seed = r["seeds"]["selection"]
    rows, steps = [], []
    for c, q in r["quotas"].items():
        ids = np.flatnonzero(labels == c); m = len(ids)
        sep = r["chosen"]["sepaware"][c]; nor = r["chosen"]["sepaware_no_repair"][c]; std = r["chosen"]["standard"][c]
        pure, standard = sep.pure_chosen, sep.standard
        dseed = sel_seed + c
        reference = S.diversity(sub, standard, scale, features, dseed, split.nominal)
        accepted = None
        for mix in S.REPAIR_STEPS:                           # replicate selection.repair (lines 202-212)
            replaced = int(round(q * mix)); kept = pure[: q - replaced]
            fill = standard[~np.isin(standard, kept)][:replaced]
            attempt = np.concatenate([kept, fill])
            ratio = S.diversity(sub, attempt, scale, features, dseed, split.nominal) / reference if reference else 1.0
            steps.append({"task": task, "seed_index": seed_index, "label": c, "quota": q, "mix": mix, "replaced_nominal": replaced,
                          "fill_rows_already_in_pure": int(np.isin(fill, pure).sum()),
                          "changed_vs_pure": int((~np.isin(attempt, pure)).sum()),
                          "shared_with_standard": int(np.isin(attempt, standard).sum()),
                          "distinct_ids": int(len(np.unique(attempt))), "diversity_ratio": ratio,
                          "passes_floor": bool(reference == 0 or ratio >= S.DIVERSITY_FLOOR),
                          "evaluated": accepted is None})
            if accepted is None and (reference == 0 or ratio >= S.DIVERSITY_FLOOR):
                accepted = (mix, attempt, ratio)
        mix, attempt, ratio = accepted
        assert np.array_equal(attempt, sep.chosen) and np.isclose(mix, sep.repair_fraction), "repair replication mismatch"
        assert np.array_equal(pure, nor.chosen)
        obj = S.class_objectives(geo, a01, ids)
        cells = np.stack([np.minimum((obj[k] * S.GRID).astype(int), S.GRID - 1) for k in ("R", "S", "A")], 1)
        prod = np.stack([obj[k] * S.GRID for k in ("R", "S", "A")], 1)
        near_boundary = np.abs(prod - np.round(prod)) < 1e-9
        truncated_down = near_boundary & (np.floor(prod) < np.round(prod)) & (np.round(prod) < S.GRID)
        order = S.pareto_order(obj["R"], obj["S"], obj["A"])
        # dominator count recomputed by brute force over occupied cells (checks the cumulative-sum implementation)
        occ = np.unique(cells, axis=0)
        dom = np.array([int(np.sum(np.all(occ >= cell, axis=1)) - 1) for cell in cells])
        key = np.column_stack([dom, -obj["R"], -obj["S"], -obj["A"]])[order]
        boundary_tie = bool(q < m and np.array_equal(key[q - 1], key[q]))
        rows.append({
            "task": task, "seed_index": seed_index, "label": c, "quota": q, "pool_size": m,
            "selection_matches_saved_run": all(r["matches_saved"].values()) if r["matches_saved"] else None,
            "repair_triggered": bool(sep.repair_fraction > 0), "repair_fraction": sep.repair_fraction,
            "pure_diversity_ratio": nor.diversity / nor.standard_diversity if nor.standard_diversity else 1.0,
            "final_diversity_ratio": sep.diversity / sep.standard_diversity if sep.standard_diversity else 1.0,
            "diversity_floor": S.DIVERSITY_FLOOR, "diversity_sample": min(S.DIVERSITY_SAMPLE_CAP, q),
            "final_changed_vs_pure": int((~np.isin(sep.chosen, pure)).sum()),
            "final_fraction_changed_vs_pure": float(np.mean(~np.isin(sep.chosen, pure))),
            "distinct_ids_final": int(len(np.unique(sep.chosen))),
            "shared_with_standard_pure": int(np.isin(pure, standard).sum()),
            "shared_with_standard_final": int(np.isin(sep.chosen, standard).sum()),
            "expected_shared_random": q * q / m,
            "exact_dup_rows_standard": dup_rows(sub, standard, features),
            "exact_dup_rows_pure": dup_rows(sub, pure, features),
            "exact_dup_rows_final": dup_rows(sub, sep.chosen, features),
            **edge_cases(geo.hit_distance[ids], "hit"), **edge_cases(geo.margin[ids], "margin"),
            **edge_cases(geo.confidence[ids], "confidence"),
            "A_frac_at_0": float(np.mean(obj["A"] == 0)), "A_frac_at_1": float(np.mean(obj["A"] == 1)),
            "occupied_cells": int(len(occ)), "candidates_per_occupied_cell": m / len(occ),
            "frac_nondominated_cells": float(np.mean(dom == 0)),
            "frac_values_on_grid_boundary": float(near_boundary.any(axis=1).mean()),
            "n_values_truncated_below_boundary": int(truncated_down.sum()),
            "order_matches_bruteforce_dominators": bool(np.array_equal(order, np.lexsort((-obj["A"], -obj["S"], -obj["R"], dom)))),
            "max_dominators_selected": int(dom[order][:q].max()), "dominators_at_quota_boundary": int(dom[order][q - 1]),
            "full_key_tie_at_quota_boundary": boundary_tie,
            "candidates_with_full_key_ties": int(len(key) - len(np.unique(key, axis=0))),
        })
    return rows, steps


def check_dominator_implementation(n_trials: int = 200, seed: int = 0) -> bool:
    """pareto_order's primary key equals a brute-force count of other occupied cells that weakly dominate the cell."""
    rng = np.random.default_rng(seed)
    for _ in range(n_trials):
        n = int(rng.integers(5, 60)); k = int(rng.integers(1, 4))
        obj = [np.round(rng.random(n), int(rng.integers(1, 3))) for _ in range(k)]
        cells = np.stack([np.minimum((o * S.GRID).astype(int), S.GRID - 1) for o in obj], 1)
        occ = np.unique(cells, axis=0)
        dom = np.array([int(np.sum(np.all(occ >= c, axis=1)) - 1) for c in cells])
        order = S.pareto_order(*obj)
        expected = np.lexsort(tuple(-o for o in reversed(obj)) + (dom,))
        if not np.array_equal(order, expected):
            return False
    return True


# --------------------------------------------------------------------------- part 2 (saved files)

def saved_locked() -> pd.DataFrame:
    rows = []
    for f in sorted((REBUILD / "locked" / "units").glob("*/e*_s*/selection.csv")):
        d = pd.read_csv(f); task = f.parent.parent.name; e, s = f.parent.name[1:].split("_s")
        d = d[d.pool.eq("methods") & d.variant.eq("sepaware")]
        ov = pd.read_csv(f.parent / "overlap.csv")
        ov = ov[ov.pool.eq("methods") & ov.variant.eq("sepaware") & ov.selection.eq("final")].set_index("label")
        for _, x in d.iterrows():
            rows.append({"task": task, "epochs": int(e), "seed_index": int(s), "label": int(x.label), "quota": int(x.quota),
                         "repair_triggered": bool(x.repair_fraction > 0), "repair_fraction": x.repair_fraction,
                         "final_diversity_ratio": x.diversity_ratio, "exact_duplicate_fraction": x.exact_duplicate_fraction,
                         "shared_with_standard_final": int(ov.loc[x.label, "shared"])})
    return pd.DataFrame(rows)


def saved_nested() -> pd.DataFrame:
    rows = []
    for f in sorted((REBUILD / "nested" / "units").glob("*/*/s*/selection.csv")):
        d = pd.read_csv(f); d = d[d.method.eq("sepaware")]
        task, stage, s = f.parts[-4], f.parts[-3], int(f.parts[-2][1:])
        for _, x in d.iterrows():
            outer = stage == "locked" or (stage.startswith("outer") and "inner" not in stage)   # "dev" = outer0_inner1
            rows.append({"task": task, "stage": stage, "outer": outer, "seed_index": s, "label": int(x.label),
                         "quota": int(x.quota), "repair_triggered": bool(x.repair_fraction > 0), "repair_fraction": x.repair_fraction,
                         "final_diversity_ratio": x.diversity_ratio, "standard_overlap": x.standard_overlap})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- part 3 (F1 effect of repair)

def load_preds(task: str, epochs: int, method: str):
    y = groups = None; pred, prob, keys = [], [], []
    for s in range(3):
        with np.load(PRED / task / f"e{epochs}_s{s}.npz") as a:
            y = a["y_test"].astype(int); groups = a["test_groups"]
            for c in CLASSIFIERS:
                pred.append(a[f"methods__{method}__{c}__prediction"].astype(int))
                prob.append(a[f"methods__{method}__{c}__probability"].astype(float)); keys.append((s, c))
    return y, groups, pred, prob, keys


def f1_effect(locked_saved: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary, per_model = [], []
    for ti, task in enumerate(TASKS):
        for epochs in (30, 100, 300):
            y, groups, base, bprob, keys = load_preds(task, epochs, "sepaware_no_repair")
            _, _, rep, rprob, _ = load_preds(task, epochs, "sepaware")
            seed = 20261210 + 31 * ti + epochs
            d_min = [mean_pair_difference(y, [a], [b]) for a, b in zip(base, rep)]
            d_mac = [mean_pair_difference(y, [a], [b], "macro") for a, b in zip(base, rep)]
            d_ap = [average_precision_score(y, b) - average_precision_score(y, a) for a, b in zip(bprob, rprob)]
            identical = [bool(np.array_equal(a, b)) for a, b in zip(bprob, rprob)]
            trig = locked_saved[(locked_saved.task == task) & (locked_saved.epochs == epochs)]
            for (s, c), dm, dc, da, same in zip(keys, d_min, d_mac, d_ap, identical):
                t = trig[trig.seed_index == s].set_index("label").repair_fraction
                per_model.append({"task": task, "epochs": epochs, "seed_index": s, "classifier": c,
                                  "repair_fraction_class0": t.get(0), "repair_fraction_class1": t.get(1),
                                  "identical_probabilities": same, "diff_minority_f1": dm, "diff_macro_f1": dc, "diff_auprc": da})
            if all(identical):
                obs, p, lo, hi = 0.0, 1.0, 0.0, 0.0
            else:
                obs, p = prediction_swap_test(y, base, rep, permutations=10000, seed=seed)
                lo, hi = group_bootstrap(y, base, rep, groups, replicates=5000, seed=seed + 1)
            nz = [x for x in d_min if abs(x) > 0]
            summary.append({"task": task, "epochs": epochs, "seeds_with_repair": int(trig.groupby("seed_index").repair_triggered.any().sum()),
                            "models_changed_by_repair": int(9 - sum(identical)),
                            "no_repair_minority_f1": float(np.mean([minority_f1(y, a) for a in base])),
                            "sepaware_minority_f1": float(np.mean([minority_f1(y, b) for b in rep])),
                            "diff_minority_f1": obs, "ci_low": lo, "ci_high": hi, "p_record_swap": p,
                            "wins": int(sum(x > 0 for x in d_min)), "losses": int(sum(x < 0 for x in d_min)),
                            "p_wilcoxon": float(wilcoxon(nz).pvalue) if len(nz) >= 2 else np.nan,
                            "diff_macro_f1": float(np.mean(d_mac)), "diff_auprc": float(np.mean(d_ap))})
    out = pd.DataFrame(summary)
    for e, idx in out.groupby("epochs").groups.items():
        out.loc[idx, "p_holm_within_budget"] = holm(out.loc[idx, "p_record_swap"].to_numpy())
    return out, pd.DataFrame(per_model)


def pseudocode_check() -> str:
    """Run the reference implementation in docs/SEPAWARE_PSEUDOCODE.md (section 9) against selection.select."""
    text = (ROOT / "docs" / "SEPAWARE_PSEUDOCODE.md").read_text()
    code = text.split("```python", 1)[1].split("```", 1)[0]
    ns: dict = {}; exec(code, ns)
    lines = []
    rng = np.random.default_rng(2026)
    ok_random = repaired = 0
    for trial in range(20):
        n, m0, m1 = 300, 400, 250
        def frame(k, positive_rate):
            d = pd.DataFrame({"num1": rng.normal(size=k), "num2": rng.integers(0, 30, k).astype(float),
                              "const": np.ones(k), "bin": rng.integers(0, 2, k).astype(float),
                              "nom3": rng.integers(1, 4, k).astype(float),
                              "rare": (rng.random(k) < 0.03).astype(float)})
            d["y"] = (rng.random(k) < positive_rate).astype(int)
            return d
        train = frame(n, 0.25)
        pool = pd.concat([frame(m0, 0).assign(y=0), frame(m1, 1).assign(y=1)], ignore_index=True)
        if trial % 3 == 0:                      # many exact ties / zero-MAD cases
            pool[["num1"]] = 0.0
        F = ["num1", "num2", "const", "bin", "nom3", "rare"]; C = ["bin", "nom3"] if trial % 2 else []
        groups = S.feature_groups(train, F); q = {0: int((train.y == 0).sum()) // 2, 1: int(train.y.sum())}
        q = {0: min(q[0], m0), 1: min(q[1], m1)}
        geo = S.compute_geometry(train, pool, F, C, "y", 11 + trial, groups)
        a01 = S.normalize01(S.anchor_raw(train, pool, "y", F)); scale = train[F].std(ddof=0).replace(0, 1).to_numpy()
        labels = pool.y.to_numpy(int)
        ref = S.select("sepaware", pool, labels, q, geo, a01, scale, F, 99 + trial)
        mine = ns["sepaware"](train, pool, F, C, F, "y", q, 11 + trial, 99 + trial, groups)
        ok_random += all(np.array_equal(ref[c].chosen, mine[c]) for c in (0, 1))
        repaired += any(ref[c].repair_fraction > 0 for c in (0, 1))
    lines.append(f"random data sets: reference == selection.select in {ok_random}/20 (repair triggered in {repaired} of them)")
    limit_threads(1)                         # single thread: required for bit-identical CTGAN pools
    r = regenerate("covid_mortality", 1)
    sp = r["split"]; sub = r["sub"]
    mine = ns["sepaware"](sp.train, sub, sp.features, sp.categorical, sp.anchors, sp.target, r["quotas"],
                          r["seeds"]["geometry"], r["seeds"]["selection"], sp.train_groups)
    same = all(np.array_equal(mine[c], r["chosen"]["sepaware"][c].chosen) for c in (0, 1))
    lines.append(f"regenerated locked unit covid_mortality e30 s1 (class-0 repair 25%; geometry recomputed on the methods pool): reference == selection.select: {same}")
    lines.append(f"  (that unit's selection also matches the saved locked run: {r['matches_saved']})")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--saved", action="store_true"); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--pseudocode-check", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.pseudocode_check:
        result = pseudocode_check(); print(result)
        (OUT / "repair_pseudocode_check.txt").write_text(result + "\n"); return
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    if not args.saved:
        print("dominator-count implementation equals brute force:", check_dominator_implementation())
        jobs = [(t, s) for t in TASKS for s in (0, 1, 2)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            parts = list(ex.map(audit_unit, *zip(*jobs)))
        units = pd.DataFrame([r for rows, _ in parts for r in rows])
        steps = pd.DataFrame([r for _, st in parts for r in st])
        units.to_csv(OUT / "repair_locked_e30_units.csv", index=False)
        steps.to_csv(OUT / "repair_locked_e30_steps.csv", index=False)
        print(units[["task", "seed_index", "label", "quota", "selection_matches_saved_run", "repair_triggered", "repair_fraction",
                     "pure_diversity_ratio", "final_diversity_ratio", "final_fraction_changed_vs_pure", "distinct_ids_final",
                     "shared_with_standard_final", "exact_dup_rows_final"]].round(3).to_string())
    locked = saved_locked(); locked.to_csv(OUT / "repair_locked_saved_all_budgets.csv", index=False)
    nested = saved_nested(); nested.to_csv(OUT / "repair_nested_saved_units.csv", index=False)
    ns = nested.groupby(["task", "label", "seed_index"]).agg(
        units=("repair_triggered", "size"), triggered=("repair_triggered", "sum"),
        outer_triggered=("repair_triggered", lambda s: int(s[nested.loc[s.index, "outer"]].sum())),
        mean_repair_fraction=("repair_fraction", "mean"), max_repair_fraction=("repair_fraction", "max"),
        mean_final_ratio=("final_diversity_ratio", "mean"), min_final_ratio=("final_diversity_ratio", "min"),
        mean_standard_overlap=("standard_overlap", "mean")).reset_index()
    ns.to_csv(OUT / "repair_nested_summary.csv", index=False)
    effect, per_model = f1_effect(locked)
    effect.to_csv(OUT / "repair_f1_effect.csv", index=False); per_model.to_csv(OUT / "repair_f1_effect_by_model.csv", index=False)
    print(locked.pivot_table(index=["task", "epochs"], columns="label", values="repair_triggered", aggfunc="sum"))
    print(ns.round(3).to_string()); print(effect.round(4).to_string())


if __name__ == "__main__":
    main()
