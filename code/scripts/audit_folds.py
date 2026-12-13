#!/usr/bin/env python3
"""Fold audit and class-overlap baselines (review item 17).

(a) Per task x fold (stratified group 5-fold on exact feature profiles): size, events, prevalence,
    profile groups, largest group (size, share, events) and confusion counts of Standard, frozen
    SepAware and the nested-selected configuration from the saved outer-fold predictions
    (results/rebuild/_predictions/nested/<task>/{locked,outer1..4}_s<seed>.npz, read only).
(b) Fold-specific minority-F1 effects (mean over the 9 seed x classifier pairs) against the pooled
    estimate (F1 on the 5 concatenated outer folds, mean over pairs; reproduces nested_comparisons.csv),
    leave-one-fold-out pooled estimates and exclusion of test records in the largest profile groups.
(c) k-NN class overlap of real training positives (locked split; reproduces task_difficulty.csv) with
    the binomial / hypergeometric expectation, a record-level label permutation null, a group-level
    permutation null (label vectors permuted among equal-size profile groups) and a tie-inclusive variant.
(d) Vigitel: shared respondents between the obesity and smoking analytic samples (no common identifier
    exists; exact matching on shared variables with decoy keys as the chance baseline) and fold alignment.

    python code/scripts/audit_folds.py

Outputs: results/rebuild/audit/folds_*.csv
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom
from sklearn.metrics import f1_score, pairwise_distances

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from run_nested import TASKS  # noqa: E402
from sepaware.config import data_root, load_manifest  # noqa: E402
from sepaware.data import _binary, load_task  # noqa: E402
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.selection import feature_groups  # noqa: E402
from sepaware.statistics import _pair_differences  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, assign_partitions, load_split, nested_stage  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
BASE = ROOT / "results" / "rebuild"
PRED = BASE / "_predictions" / "nested"
SEEDS = (0, 1, 2)
K = 5
PERMS = 1000
REPS = 2000
METHODS = ("standard", "sepaware", "selected")


# ----------------------------------------------------------------------------- shared helpers

def task_frame(task: str, manifest: dict):
    spec = manifest["tasks"][task]
    frame = load_task(task, spec, data_root())
    folds = assign_partitions(frame, spec["features"], spec["outcome"],
                              manifest["study"]["partition_seed_base"] + spec["partition_index"])
    return spec, frame, folds, feature_groups(frame, spec["features"])


def predictions(task: str, chosen: dict[int, str]):
    """{(seed, clf): {method: per-fold prediction arrays}} plus per-fold y, groups and row ids."""
    preds, meta = {}, {}
    for s in SEEDS:
        for k in ALL_FOLDS:
            f = np.load(PRED / task / f"{nested_stage(k)}_s{s}.npz")
            meta[k] = (f["y_test"].astype(int), f["test_groups"], f["test_row_ids"])
            for c in CLASSIFIERS:
                for m in METHODS:
                    name = chosen[k] if m == "selected" else m
                    preds.setdefault((s, c), {}).setdefault(m, {})[k] = f[f"{name}__{c}__prediction"].astype(int)
    return preds, meta


def mean_f1(y, plist):
    return float(np.mean([f1_score(y, p, pos_label=1, zero_division=0) for p in plist]))


def group_bootstrap(y, standard, other, groups, replicates, seed, chunk=250):
    """Percentile 95% CI of the mean paired minority-F1 difference, resampling feature-profile groups.

    Same estimand and resampling scheme as sepaware.statistics.group_bootstrap (groups drawn uniformly with
    replacement); replicate counts are drawn with a multinomial, which is O(groups) instead of O(groups^2).
    """
    y = np.asarray(y, float)
    _, unit = np.unique(groups, return_inverse=True); n_units = unit.max() + 1
    rng = np.random.default_rng(seed); values = []; done = 0
    while done < replicates:
        size = min(chunk, replicates - done)
        counts = rng.multinomial(n_units, np.full(n_units, 1 / n_units), size=size).astype(float)
        values.append(_pair_differences(counts[:, unit], y, standard, other, "minority").mean(axis=1))
        done += size
    values = np.concatenate(values)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def effect(y, groups, std, other, seed, ci=True, reps=None):
    d = np.array([f1_score(y, b, zero_division=0) - f1_score(y, a, zero_division=0) for a, b in zip(std, other)])
    out = {"n": len(y), "events": int(y.sum()), "f1_standard": mean_f1(y, std), "f1_method": mean_f1(y, other),
           "difference": float(d.mean()), "pairs_positive": int((d > 0).sum()), "pairs_negative": int((d < 0).sum())}
    if ci and y.sum() > 0:
        out["ci_low"], out["ci_high"] = group_bootstrap(y, std, other, groups, reps or REPS, seed)
    return out


# ----------------------------------------------------------------------------- (a) + (b)

def folds_and_effects(manifest: dict, chosen: dict[int, str]):
    structure, confusion, effects, sens = [], [], [], []
    nested = pd.read_csv(BASE / "nested" / "nested_comparisons.csv")
    for ti, task in enumerate(TASKS):
        print('folds/effects', task, flush=True)
        spec, frame, folds, groups = task_frame(task, manifest)
        y_all = frame[spec["outcome"]].to_numpy(int)
        gsize = pd.Series(groups).value_counts()
        top = list(gsize.index[:5])
        for k in ALL_FOLDS:
            idx = np.flatnonzero(folds == k)
            g = pd.Series(groups[idx]).value_counts()
            big = g.index[0]; inbig = idx[groups[idx] == big]
            structure.append({"task": task, "fold": k, "n": len(idx), "events": int(y_all[idx].sum()),
                              "prevalence": y_all[idx].mean(), "profile_groups": len(g),
                              "singleton_groups": int((g == 1).sum()), "largest_group_size": int(g.iloc[0]),
                              "largest_group_share": g.iloc[0] / len(idx), "largest_group_events": int(y_all[inbig].sum()),
                              "largest_group_prevalence": y_all[inbig].mean(),
                              "largest_group_rank_in_task": int(list(gsize.index).index(big) + 1),
                              "records_in_task_top5_groups": int(np.isin(groups[idx], top).sum())})
        preds, meta = predictions(task, chosen)
        # checks: saved predictions are exactly the partition's folds
        for k in ALL_FOLDS:
            assert np.array_equal(meta[k][2], np.flatnonzero(folds == k)), (task, k)
            assert np.array_equal(meta[k][0], y_all[meta[k][2]])
        keys = sorted(preds)
        for k in ALL_FOLDS:
            y = meta[k][0]
            for m in METHODS:
                tp = fp = fn = tn = 0
                for key in keys:
                    p = preds[key][m][k]
                    tp += int(((p == 1) & (y == 1)).sum()); fp += int(((p == 1) & (y == 0)).sum())
                    fn += int(((p == 0) & (y == 1)).sum()); tn += int(((p == 0) & (y == 0)).sum())
                confusion.append({"task": task, "fold": k, "method": m, "configuration": chosen[k] if m == "selected" else m,
                                  "n": len(y), "events": int(y.sum()), "TP_sum9": tp, "FP_sum9": fp, "FN_sum9": fn,
                                  "TN_sum9": tn, "TP_mean": tp / 9, "FP_mean": fp / 9, "FN_mean": fn / 9, "TN_mean": tn / 9,
                                  "minority_f1_mean": mean_f1(y, [preds[key][m][k] for key in keys])})
        # pooled (concatenated folds) and fold-specific effects
        cat = lambda m, ks: [np.concatenate([preds[key][m][k] for k in ks]) for key in keys]  # noqa: E731
        y_cat = lambda ks: np.concatenate([meta[k][0] for k in ks])  # noqa: E731
        g_cat = lambda ks: np.concatenate([meta[k][1] for k in ks])  # noqa: E731
        for mi, m in enumerate(("sepaware", "selected")):
            seed = 20261210 + 10 * ti + mi
            pooled = effect(y_cat(ALL_FOLDS), g_cat(ALL_FOLDS), cat("standard", ALL_FOLDS), cat(m, ALL_FOLDS), seed, ci=False)
            ref = nested[(nested.task == task) & (nested.method == m) & (nested.reference == "standard")].iloc[0]
            pooled.update(ci_low=ref.ci_low, ci_high=ref.ci_high)
            assert abs(pooled["difference"] - ref.difference_minority_f1) < 1e-12, (task, m)
            effects.append({"task": task, "method": m, "scope": "pooled_all_folds", "fold": "all", **pooled})
            fold_d = []
            for k in ALL_FOLDS:
                e = effect(meta[k][0], meta[k][1], cat("standard", [k]), cat(m, [k]), seed + 100 + k)
                fold_d.append(e)
                effects.append({"task": task, "method": m, "scope": "fold", "fold": k,
                                "configuration": chosen[k] if m == "selected" else m, **e})
            d = np.array([e["difference"] for e in fold_d]); n = np.array([e["n"] for e in fold_d])
            ev = np.array([e["events"] for e in fold_d])
            effects.append({"task": task, "method": m, "scope": "fold_summary", "fold": "summary",
                            "difference": d.mean(), "fold_sd": d.std(ddof=1), "fold_min": d.min(), "fold_max": d.max(),
                            "folds_positive": int((d > 0).sum()), "n_weighted_mean": float(np.sum(d * n) / n.sum()),
                            "event_weighted_mean": float(np.sum(d * ev) / ev.sum()),
                            "pooled_minus_fold_mean": pooled["difference"] - d.mean()})
            # leave-one-fold-out pooled estimates
            for k in ALL_FOLDS:
                ks = [j for j in ALL_FOLDS if j != k]
                e = effect(y_cat(ks), g_cat(ks), cat("standard", ks), cat(m, ks), seed + 200 + k)
                sens.append({"task": task, "method": m, "analysis": f"leave_out_fold_{k}", **e})
            # exclusion of test records in the largest profile groups of the task
            gall = g_cat(ALL_FOLDS); rows_all = np.concatenate([meta[k][2] for k in ALL_FOLDS])
            for top_n in (1, 3, 5):
                drop = np.isin(groups[rows_all], gsize.index[:top_n])
                keep = ~drop
                e = effect(y_cat(ALL_FOLDS)[keep], gall[keep], [p[keep] for p in cat("standard", ALL_FOLDS)],
                           [p[keep] for p in cat(m, ALL_FOLDS)], seed + 300 + top_n)
                sens.append({"task": task, "method": m, "analysis": f"exclude_top{top_n}_profile_groups",
                             "records_removed": int(drop.sum()), "events_removed": int(y_cat(ALL_FOLDS)[drop].sum()),
                             "removed_group_sizes": ",".join(map(str, gsize.iloc[:top_n].tolist())), **e})
    return (pd.DataFrame(structure), pd.DataFrame(confusion), pd.DataFrame(effects), pd.DataFrame(sens))


# ----------------------------------------------------------------------------- (c) overlap

def overlap_stat(y: np.ndarray, nn: np.ndarray) -> float:
    pos = np.flatnonzero(y == 1)
    return float(np.mean((y[nn[pos]] == 0).sum(axis=1) > K / 2))


def pos_neighbour_frac(y: np.ndarray, nn: np.ndarray) -> float:
    pos = np.flatnonzero(y == 1)
    return float(np.mean(y[nn[pos]]))


def tie_stat(y: np.ndarray, nbr_ptr, nbr_idx) -> float:
    """Negative-majority among all neighbours within the k-th NN distance (ties inclusive)."""
    pos = np.flatnonzero(y == 1)
    fr = np.array([np.mean(y[nbr_idx[nbr_ptr[i]:nbr_ptr[i + 1]]] == 0) for i in pos])
    return float(np.mean(fr > 0.5))


def size_blocks(groups: np.ndarray) -> list[list[np.ndarray]]:
    """Record indices of each profile group, collected by group size."""
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable"); bounds = np.flatnonzero(np.diff(inv[order])) + 1
    members = np.split(order, bounds)
    by_size: dict[int, list[np.ndarray]] = {}
    for m in members:
        by_size.setdefault(len(m), []).append(m)
    return list(by_size.values())


def group_permutation(y: np.ndarray, blocks: list[list[np.ndarray]], rng) -> np.ndarray:
    """Permute whole label vectors among profile groups of identical size (unique sizes stay fixed)."""
    out = y.copy()
    for same in blocks:
        if len(same) < 2:
            continue
        order = rng.permutation(len(same))
        if len(same[0]) == 1:
            flat = np.concatenate(same); out[flat] = y[flat[order]]
        else:
            for dst, src in zip(same, order):
                out[dst] = y[same[src]]
    return out


def overlap(manifest: dict) -> pd.DataFrame:
    rows = []
    saved = pd.read_csv(BASE / "mechanism" / "task_difficulty.csv").set_index("task")
    for ti, task in enumerate(TASKS):
        split = load_split(task, "locked", manifest)
        feats, target, train = split.features, split.target, split.train
        mean = train[feats].mean().to_numpy(); sd = train[feats].std(ddof=0).replace(0, 1).to_numpy()
        x = (train[feats].to_numpy(float) - mean) / sd
        y = train[target].to_numpy(int)
        d = pairwise_distances(x); np.fill_diagonal(d, np.inf)
        nn = np.argsort(d, axis=1)[:, :K]                      # same call as run_mechanism (tie order arbitrary)
        kth = np.sort(d, axis=1)[:, K - 1]
        tie_sets = [np.flatnonzero(d[i] <= kth[i] + 1e-6) for i in range(len(y))]
        ptr = np.concatenate([[0], np.cumsum([len(t) for t in tie_sets])]); idx = np.concatenate(tie_sets)
        n, n1 = len(y), int(y.sum()); prev = n1 / n
        obs = overlap_stat(y, nn); obs_pf = pos_neighbour_frac(y, nn); obs_tie = tie_stat(y, ptr, idx)
        assert abs(obs - saved.loc[task, "positive_knn_overlap"]) < 1e-12, task
        rng = np.random.default_rng(20261211 + ti)
        blocks = size_blocks(split.train_groups)
        fixed = sum(len(b[0]) for b in blocks if len(b) == 1)
        null = {"record": [], "group": []}; null_pf = {"record": [], "group": []}; null_tie = {"record": [], "group": []}
        for b in range(PERMS):
            for kind in ("record", "group"):
                yp = rng.permutation(y) if kind == "record" else group_permutation(y, blocks, rng)
                null[kind].append(overlap_stat(yp, nn)); null_pf[kind].append(pos_neighbour_frac(yp, nn))
                if b < 200:  # tie-inclusive statistic is slower; 200 permutations
                    null_tie[kind].append(tie_stat(yp, ptr, idx))
        gs = pd.Series(split.train_groups).value_counts()
        base = {"task": task, "n_train": n, "n_train_positive": n1, "prevalence": prev,
                "profile_groups": len(gs), "records_fixed_under_group_permutation": int(fixed), "records_in_duplicated_profiles": int(gs[gs > 1].sum()),
                "positives_with_duplicate_at_distance0": int(np.sum(np.sort(d[y == 1], axis=1)[:, 0] < 1e-6)),
                "positives_with_zero_kth_distance": int(np.sum(kth[y == 1] < 1e-6)),
                "binomial_expectation": float(binom.sf(K // 2, K, 1 - prev)),     # P(>=3 of 5 negatives)
                "hypergeometric_expectation": float(hypergeom.cdf(K // 2, n - 1, n1 - 1, K))}  # P(<=2 positives)
        for stat, o, nl, nb in (("negative_majority_5nn", obs, null, PERMS),
                                ("positive_neighbour_fraction", obs_pf, null_pf, PERMS),
                                ("negative_majority_tie_inclusive", obs_tie, null_tie, 200)):
            for kind in ("record", "group"):
                v = np.array(nl[kind])
                rows.append({**base, "statistic": stat, "null": f"{kind}_permutation", "permutations": nb,
                             "observed": o, "null_mean": v.mean(), "null_sd": v.std(ddof=1),
                             "null_q025": np.quantile(v, 0.025), "null_q975": np.quantile(v, 0.975),
                             "excess": o - v.mean(), "z": (o - v.mean()) / v.std(ddof=1) if v.std() > 0 else np.nan,
                             "p_null_le_observed": (1 + np.sum(v <= o)) / (len(v) + 1),
                             "p_null_ge_observed": (1 + np.sum(v >= o)) / (len(v) + 1),
                             "ratio_to_null_mean": o / v.mean() if v.mean() > 0 else np.nan})
        print(task, "overlap", round(obs, 4), flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- (d) Vigitel respondents

def analytic_rows(task: str, spec: dict) -> pd.DataFrame:
    """Raw source rows (original index) of the analytic sample, replicating data.load_task."""
    path = data_root() / spec["path"]
    raw = pd.read_parquet(path) if spec["loader"] == "parquet" else pd.DataFrame(pd.read_pickle(path))
    target, feats = spec["outcome"], spec["features"]
    frame = raw[feats + [target]].copy()
    for c in feats + [target]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame[target] = _binary(frame[target]).round()
    frame = frame.dropna(subset=[target]); frame[target] = frame[target].astype(int)
    for c in spec["categorical"]:
        frame[c] = _binary(frame[c])
    n = spec["sample_n"]; pieces = []
    for label, g in frame.groupby(target):
        pieces.append(g.sample(n=int(round(n * len(g) / len(frame))), random_state=42 + int(label)))
    frame = pd.concat(pieces).sample(frac=1, random_state=42).head(n)
    check = load_task(task, spec, data_root())
    assert np.allclose(frame[feats].to_numpy(float), check[feats].to_numpy(float), equal_nan=True), task
    return raw.loc[frame.index]


KEY_O = ["age", "sex", "years_schooling", "alcabu", "hortareg", "frutareg", "flvreco", "tv_d_3", "hart", "diab",
         "saruim", "fumante"]
KEY_S = ["q6", "q7", "q8_anos", "alcabu", "hortareg", "frutareg", "flvreco", "tv_d_3", "hart", "diab", "saruim",
         "fumante"]


def key_frame(df: pd.DataFrame, cols: list[str], sex_flip: bool, age_shift: int = 0, marital: bool = False) -> pd.DataFrame:
    """Shared-variable key; smoking q7 = 1 - obesity sex, q6 = age, q8_anos = years_schooling, civil - 1 = marital."""
    k = df[cols].copy(); k.columns = KEY_O
    k["years_schooling"] = k["years_schooling"].astype(float).round(4)
    if sex_flip:
        k["sex"] = 1 - k["sex"]
    k["age"] = k["age"] + age_shift
    if marital:
        k["marital"] = (df["civil"] - 1).replace({887: np.nan}) if "civil" in df else df["marital"]
    return k.astype(float).reset_index(drop=True)


def match_counts(left: pd.DataFrame, right: pd.DataFrame) -> np.ndarray:
    cols = list(left.columns.intersection(right.columns))
    counts = right.groupby(cols, dropna=False).size().rename("n_match").reset_index()
    return left.merge(counts, on=cols, how="left")["n_match"].fillna(0).to_numpy()


def vigitel(manifest: dict) -> tuple[pd.DataFrame, dict]:
    so, ss = manifest["tasks"]["vigitel_obesity"], manifest["tasks"]["vigitel_smoking"]
    full_o = pd.read_parquet(data_root() / so["path"]); full_s = pd.DataFrame(pd.read_pickle(data_root() / ss["path"]))
    ao, as_ = analytic_rows("vigitel_obesity", so), analytic_rows("vigitel_smoking", ss)
    flip_rates = {f: float(np.mean(match_counts(key_frame(full_s, KEY_S, f), key_frame(full_o, KEY_O, False)) > 0))
                  for f in (False, True)}
    flip = max(flip_rates, key=flip_rates.get)
    city2 = full_o[full_o.cidade == 2]
    others = full_o[full_o.cidade != 2].sample(len(city2), random_state=1)
    rows = []

    def add(name, left_df, right_df, marital=False):
        for shift in (0, -1, 1):
            h = match_counts(key_frame(left_df, KEY_S, flip, shift, marital), key_frame(right_df, KEY_O, False, 0, marital))
            rows.append({"comparison": name, "key": "real" if shift == 0 else f"decoy_age{shift:+d}",
                         "key_variables": len(KEY_O) + int(marital), "n_left": len(left_df), "n_right": len(right_df),
                         "left_rows_with_match": int((h > 0).sum()), "match_rate": float(np.mean(h > 0)),
                         "left_rows_with_unique_match": int((h == 1).sum()),
                         "mean_matches_per_matched_row": float(h[h > 0].mean()) if (h > 0).any() else 0.0})
    frac = (full_s.q8_anos % 1) != 0
    add("smoking source vs obesity source (all cities)", full_s, full_o)
    add("smoking source vs obesity city 2", full_s, city2)
    add("smoking source vs obesity other cities (size-matched sample)", full_s, others)
    add("smoking rows with fractional (imputed) schooling vs obesity source", full_s[frac], full_o)
    city2_window = city2[city2.ano.between(2008, 2018)]
    ao_c2 = ao[(ao.cidade == 2) & ao.ano.between(2008, 2018)]
    add("smoking source vs obesity city 2, 2008-2018 (+marital)", full_s, city2_window, True)
    add("smoking analytic vs obesity analytic (all)", as_, ao, True)
    add("smoking analytic vs obesity analytic restricted to city 2, 2008-2018", as_, ao_c2, True)
    table = pd.DataFrame(rows)
    # city / year of the fractional-schooling fingerprint matches and of unique city-2 matches
    kf = key_frame(full_o, KEY_O, False).assign(ano=full_o.ano.to_numpy(), cidade=full_o.cidade.to_numpy())
    fp = key_frame(full_s[frac], KEY_S, flip).merge(kf, on=KEY_O)
    kc = key_frame(city2, KEY_O, False).assign(ano=city2.ano.to_numpy())
    cnt = kc.groupby(KEY_O).size().rename("n").reset_index()
    uniq = key_frame(full_s, KEY_S, flip).merge(cnt[cnt.n == 1], on=KEY_O).merge(kc, on=KEY_O)
    # fold alignment of candidate shared respondents (analytic samples)
    fo_folds = assign_partitions(load_task("vigitel_obesity", so, data_root()), so["features"], so["outcome"],
                                 manifest["study"]["partition_seed_base"] + so["partition_index"])
    fs_folds = assign_partitions(load_task("vigitel_smoking", ss, data_root()), ss["features"], ss["outcome"],
                                 manifest["study"]["partition_seed_base"] + ss["partition_index"])
    left = key_frame(as_, KEY_S, flip, 0, True).assign(fold_s=fs_folds)
    right = key_frame(ao, KEY_O, False, 0, True).assign(fold_o=fo_folds, cidade=ao.cidade.to_numpy(), ano=ao.ano.to_numpy())
    right = right[(right.cidade == 2) & right.ano.between(2008, 2018)]
    cols = KEY_O + ["marital"]
    pairs = left.merge(right, on=cols)
    lc = left.groupby(cols).size().rename("nl").reset_index(); rc = right.groupby(cols).size().rename("nr").reset_index()
    pairs = pairs.merge(lc, on=cols).merge(rc, on=cols)
    one = pairs[(pairs.nl == 1) & (pairs.nr == 1)]
    info = {"sex_orientation_match_rates": {f"q7_is_1_minus_sex={k}": v for k, v in flip_rates.items()},
            "obesity_source_rows": len(full_o), "obesity_years": [int(full_o.ano.min()), int(full_o.ano.max())],
            "smoking_source_rows": len(full_s),
            "identifier_fields": {"smoking": "idx (row index of samples.pkl), cluster_hier_str_setor_num/label (area clusters); no year, city or respondent key",
                                  "obesity": f"chave (non-null in {int(full_o.chave.notna().sum())} rows, {int(full_o.chave.nunique())} distinct), ano, cidade"},
            "fractional_schooling_rows_smoking": int(frac.sum()),
            "fractional_schooling_unique_matches_city_year": {f"cidade{int(c)}_{int(y)}": int(n) for (c, y), n in
                                                               fp.groupby(["cidade", "ano"]).size().items()},
            "obesity_city2_rows_by_year": city2.ano.value_counts().sort_index().astype(int).pipe(lambda v: {int(a): int(b) for a, b in v.items()}),
            "smoking_unique_matches_in_city2_by_year": uniq.ano.value_counts().sort_index().astype(int).pipe(lambda v: {int(a): int(b) for a, b in v.items()}),
            "obesity_city2_2008_2018_rows": len(city2_window),
            "obesity_analytic_rows_city2_2008_2018": len(ao_c2),
            "expected_shared_analytic_respondents": len(ao_c2) * len(as_) / len(full_s),
            "analytic_candidate_pairs_city2_window": int(len(pairs)),
            "analytic_one_to_one_pairs_city2_window": int(len(one)),
            "one_to_one_pairs_same_fold": int((one.fold_s == one.fold_o).sum()),
            "one_to_one_pairs_fold_crosstab": {f"obesity_fold{a}": {f"smoking_fold{b}": int(n) for b, n in r.items()} for a, r in pd.crosstab(one.fold_o, one.fold_s).iterrows()} if len(one) else {},
            "same_fold_expected_if_independent": 0.2,
            "obesity_uses_smoking_outcome_as_predictor": "fumante" in so["features"],
            "partition_seeds": {"vigitel_obesity": manifest["study"]["partition_seed_base"] + so["partition_index"],
                                "vigitel_smoking": manifest["study"]["partition_seed_base"] + ss["partition_index"]},
            "partition_grouping_features_differ": so["features"] != ss["features"]}
    return table, info


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(MANIFEST)
    chosen = {int(k): v for k, v in json.loads((BASE / "nested" / "nested_decision.json").read_text())
              ["selected_by_outer_fold"].items()}
    vt, vinfo = vigitel(manifest)
    vt.to_csv(OUT / "folds_vigitel_matching.csv", index=False)
    (OUT / "folds_vigitel_matching.json").write_text(json.dumps(vinfo, indent=2, default=str) + "\n")
    print(vt.to_string()); print(json.dumps(vinfo, indent=1, default=str))
    st, cf, ef, se = folds_and_effects(manifest, chosen)
    st.to_csv(OUT / "folds_structure.csv", index=False); cf.to_csv(OUT / "folds_confusion.csv", index=False)
    ef.to_csv(OUT / "folds_effects.csv", index=False); se.to_csv(OUT / "folds_sensitivity.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(st.round(3).to_string()); print(ef.round(4).to_string()); print(se.round(4).to_string())
    ov = overlap(manifest)
    ov.to_csv(OUT / "folds_overlap.csv", index=False)
    print(ov.round(4).to_string())


if __name__ == "__main__":
    main()
