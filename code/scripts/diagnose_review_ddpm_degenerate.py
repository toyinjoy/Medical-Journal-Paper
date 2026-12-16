#!/usr/bin/env python3
"""Experiment 3 diagnostic: why covid_mortality / 500 steps / seed 1 could not be scored.

Rebuilds the Standard and SepAware selections for the covid 500-step TabDDPM pools exactly as
run_review_ddpm.py does, and counts generated positives, distinct positive profiles and the positives
left in each grouped inner training fold of fit_with_training_threshold (rows are grouped by
feature-profile hash). Writes results/rebuild/review/exp3_ddpm_degenerate_units.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))
from run_review_ddpm_generate import POOLS, SEEDS  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.selection import anchor_raw, compute_geometry, normalize01, select  # noqa: E402
from sepaware.study import MANIFEST, load_split, stable_seed  # noqa: E402

TASK, STEPS, STAGE = "covid_mortality", 500, "locked"


def main() -> None:
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    split = load_split(TASK, STAGE, manifest)
    features, target, train = split.features, split.target, split.train
    n1 = int(train[target].sum()); quotas = {0: len(train) - n1, 1: n1}
    rows = []
    for s in SEEDS:
        d = np.load(POOLS / TASK / f"b{STEPS}_s{s}.npz")
        pool = pd.DataFrame(d["x"], columns=features); pool[target] = d["y"].astype(int)
        labels = pool[target].to_numpy(int); tag = f"ddpm{STEPS}"
        geometry = compute_geometry(train, pool, features, split.categorical, target,
                                    stable_seed(base, TASK, STAGE, "geometry", s, tag), split.train_groups)
        a01 = normalize01(anchor_raw(train, pool, target, split.anchors, split.nominal))
        scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
        cseed = stable_seed(base, TASK, STAGE, "classifier", s)
        for method in ("standard", "sepaware"):
            sel = select(method, pool, labels, quotas, geometry, a01, scale, features,
                         stable_seed(base, TASK, STAGE, "selection", s, tag), nominal=split.nominal)
            frame = pool.iloc[np.concatenate([sel[0].chosen, sel[1].chosen])].reset_index(drop=True)
            x = frame[features]; y = frame[target].to_numpy(int)
            groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
            sizes = pd.Series(groups[y == 1]).value_counts()
            folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=cseed).split(x, y, groups)
            fold_pos = [int(y[tr].sum()) for tr, _ in folds]
            rows.append({"task": TASK, "steps": STEPS, "seed_index": s, "method": method,
                         "pool_positives": int(labels.sum()),
                         "pool_distinct_positive_profiles": int(len(pool.loc[labels == 1, features].drop_duplicates())),
                         "pool_distinct_negative_profiles": int(len(pool.loc[labels == 0, features].drop_duplicates())),
                         "selected_positives": int(y.sum()), "selected_distinct_positive_profiles": int(len(sizes)),
                         "largest_positive_profile_share": float(sizes.iloc[0] / y.sum()),
                         "inner_train_fold_positives": "/".join(map(str, fold_pos)),
                         "scoreable": min(fold_pos) > 0})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "rebuild" / "review" / "exp3_ddpm_degenerate_units.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
