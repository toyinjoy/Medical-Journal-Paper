#!/usr/bin/env python3
"""Quota and pool reconciliation (review item 04).

For every development task and generator seed on the locked split, regenerates the
CTGAN-30 candidate pool with the run seeds and reconstructs:

- the primary TSTR selection: quotas q_c (real class counts), methods pool 5 q_c per class;
- the augmentation selection: q_0 - q_1 positives from the 5 (q_0 - q_1) positive candidates.

It verifies that every selection has exactly its quota of distinct candidate indices with the
right generated label, and that the regenerated repair fractions and diversity ratios equal
the values saved by the original runs (results/rebuild/nested and results/rebuild/locked/augmentation).

    python code/scripts/audit_quotas.py

Output: results/rebuild/audit/quota_reconciliation.csv
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import EPOCHS, TASKS, limit_threads  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.generate import generate_pool, methods_prefix  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
SAVED = ROOT / "results" / "rebuild"
STAGE = "locked"


def saved_selection(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def audit(task: str, seed_index: int) -> list[dict]:
    limit_threads(1)
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(task, STAGE, manifest, types="frozen")  # compares against the saved pre-correction nested run
    features, target, train = split.features, split.target, split.train
    gseed = stable_seed(base, task, STAGE, "generator", seed_index)
    geo_seed = stable_seed(base, task, STAGE, "geometry", seed_index, EPOCHS)
    sel_seed = stable_seed(base, task, STAGE, "selection", seed_index, EPOCHS)
    n1 = int(train[target].sum()); n0 = len(train) - n1; deficit = n0 - n1
    pool, _ = generate_pool(train, features, target, gseed, EPOCHS, manifest["study"]["candidate_pool_multiplier"], "legacy")
    labels_all = pool[target].to_numpy(int)
    geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    a_raw = anchor_raw(train, pool, target, split.anchors, split.nominal)
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()

    rows = []
    # primary TSTR: methods-sized pool
    index = methods_prefix(pool, target, n0, n1)
    sub = pool.iloc[index].reset_index(drop=True); labels = sub[target].to_numpy(int)
    sel = {m: select(m, sub, labels, {0: n0, 1: n1}, geometry.subset(index), normalize01(a_raw[index]), scale,
                     features, sel_seed, nominal=split.nominal) for m in ("standard", "sepaware")}
    saved = saved_selection(SAVED / "nested" / "units" / task / STAGE / f"s{seed_index}" / "selection.csv")
    for m, s in sel.items():
        for c, quota in ((0, n0), (1, n1)):
            ids = s[c].chosen
            ratio = s[c].diversity / s[c].standard_diversity if s[c].standard_diversity else 1.0
            ref = None if saved is None else saved[(saved.method == m) & (saved.label == c)].iloc[0]
            rows.append({"task": task, "seed_index": seed_index, "analysis": "primary_tstr", "method": m, "label": c,
                         "real_class_count": quota, "quota": quota, "pool_class_size": int((labels == c).sum()),
                         "selected": len(ids), "unique_selected": len(np.unique(ids)),
                         "label_matches": bool(np.all(labels[ids] == c)),
                         "exact_duplicate_rows": int(sub.iloc[ids][features].duplicated().sum()),
                         "repair_fraction": s[c].repair_fraction, "diversity_ratio": ratio,
                         "matches_saved_run": None if ref is None else bool(
                             np.isclose(ref.repair_fraction, s[c].repair_fraction) and np.isclose(ref.diversity_ratio, ratio))})
    # augmentation: deficit positives from the full (legacy) positive pool
    a01 = normalize01(a_raw)
    saved = saved_selection(SAVED / "locked" / "augmentation" / task / f"s{seed_index}" / "selection.csv")
    for m in ("standard", "sepaware"):
        s = select(m, pool, labels_all, {1: deficit}, geometry, a01, scale, features, sel_seed, nominal=split.nominal)[1]
        ids = s.chosen
        ratio = s.diversity / s.standard_diversity if s.standard_diversity else 1.0
        dup = float(pool.iloc[ids][features].duplicated().mean())
        ref = None if saved is None else saved[saved.variant == m].iloc[0]
        rows.append({"task": task, "seed_index": seed_index, "analysis": "augmentation", "method": m, "label": 1,
                     "real_class_count": n1, "quota": deficit, "pool_class_size": int((labels_all == 1).sum()),
                     "selected": len(ids), "unique_selected": len(np.unique(ids)),
                     "label_matches": bool(np.all(labels_all[ids] == 1)),
                     "exact_duplicate_rows": int(pool.iloc[ids][features].duplicated().sum()),
                     "repair_fraction": s.repair_fraction, "diversity_ratio": ratio,
                     "matches_saved_run": None if ref is None else bool(
                         int(ref.quota) == deficit and int(ref.pool_size) == int((labels_all == 1).sum())
                         and np.isclose(ref.repair_fraction, s.repair_fraction) and np.isclose(ref.diversity_ratio, ratio)
                         and np.isclose(ref.exact_duplicate_fraction, dup))})
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(t, s) for t in TASKS for s in (0, 1, 2)]
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = [r for part in ex.map(audit, *zip(*jobs)) for r in part]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "quota_reconciliation.csv", index=False)
    ok = (table.selected.eq(table.quota) & table.unique_selected.eq(table.quota) & table.label_matches
          & table.pool_class_size.eq(5 * table.quota) & table.matches_saved_run.fillna(False).astype(bool))
    print(table.groupby(["analysis", "task"]).agg(quota=("quota", "first"), pool=("pool_class_size", "first"),
                                                   all_ok=("selected", lambda s: bool(ok[s.index].all()))))
    print("ALL CHECKS PASS" if ok.all() else f"{(~ok).sum()} rows FAILED")


if __name__ == "__main__":
    main()
