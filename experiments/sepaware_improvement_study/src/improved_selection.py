from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans


def robust_unit(values, clip=3.0, epsilon=1e-12):
    x = np.asarray(values, float)
    center = np.nanmedian(x)
    scale = 1.4826 * np.nanmedian(np.abs(x - center))
    if not np.isfinite(scale) or scale <= epsilon:
        q25, q75 = np.nanpercentile(x, [25, 75])
        scale = (q75 - q25) / 1.349
    if not np.isfinite(scale) or scale <= epsilon:
        return np.full(len(x), 0.5)
    return (np.clip((x - center) / scale, -clip, clip) + clip) / (2 * clip)


@dataclass
class DistanceSpace:
    real_num: np.ndarray
    candidate_num: np.ndarray
    real_cat: np.ndarray
    candidate_cat: np.ndarray
    numeric_ranges: np.ndarray
    precision: np.ndarray | None = None


def fit_space(real, candidates, numerical, categorical):
    if numerical:
        scaler = StandardScaler().fit(real[numerical])
        rn = scaler.transform(real[numerical])
        cn = scaler.transform(candidates[numerical])
        ranges = np.ptp(real[numerical].to_numpy(float), axis=0)
        ranges[ranges == 0] = 1.0
        lw = LedoitWolf().fit(rn)
        precision = lw.precision_
    else:
        rn = np.empty((len(real), 0)); cn = np.empty((len(candidates), 0))
        ranges = np.empty(0); precision = None
    rc = real[categorical].to_numpy() if categorical else np.empty((len(real), 0))
    cc = candidates[categorical].to_numpy() if categorical else np.empty((len(candidates), 0))
    return DistanceSpace(rn, cn, rc, cc, ranges, precision)


def pairwise(space: DistanceSpace, metric: str, candidate_indices=None, real_indices=None):
    ci = np.arange(len(space.candidate_num)) if candidate_indices is None else np.asarray(candidate_indices)
    ri = np.arange(len(space.real_num)) if real_indices is None else np.asarray(real_indices)
    cn, rn = space.candidate_num[ci], space.real_num[ri]
    cc, rc = space.candidate_cat[ci], space.real_cat[ri]
    if len(cn) and cn.shape[1]:
        delta = cn[:, None, :] - rn[None, :, :]
        if metric == "shrinkage_mahalanobis_categorical":
            nd = np.sqrt(np.maximum(0, np.einsum("cni,ij,cnj->cn", delta, space.precision, delta)))
        elif metric == "gower":
            # Undo standard scaling only up to a constant per feature by range-normalizing
            raw_range_scaled = np.ptp(space.real_num, axis=0); raw_range_scaled[raw_range_scaled == 0] = 1
            nd = np.mean(np.abs(delta) / raw_range_scaled, axis=2)
        else:
            nd = np.sqrt(np.sum(delta ** 2, axis=2))
    else:
        nd = np.zeros((len(ci), len(ri)))
    cd = np.mean(cc[:, None, :] != rc[None, :, :], axis=2) if cc.shape[1] else np.zeros_like(nd)
    if metric == "standardized_euclidean":
        if cc.shape[1]:
            encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(space.real_cat)
            eco = encoder.transform(cc); ero = encoder.transform(rc)
            return np.sqrt(nd ** 2 + np.sum((eco[:, None, :] - ero[None, :, :]) ** 2, axis=2))
        return nd
    if metric == "gower":
        blocks = (1 if cn.shape[1] else 0) + (1 if cc.shape[1] else 0)
        return (nd + cd) / max(1, blocks)
    if metric == "block_weighted":
        num = nd / np.sqrt(max(1, cn.shape[1]))
        return 0.5 * num + 0.5 * cd if cc.shape[1] and cn.shape[1] else num + cd
    if metric == "shrinkage_mahalanobis_categorical":
        num = nd / np.sqrt(max(1, cn.shape[1]))
        return 0.5 * num + 0.5 * cd if cc.shape[1] and cn.shape[1] else num + cd
    raise ValueError(metric)


def nearest_by_class(space, metric, real_y, candidate_y, chunk_size=512):
    nearest_all = np.empty(len(candidate_y)); hit = np.empty(len(candidate_y)); miss = np.empty(len(candidate_y))
    for start in range(0, len(candidate_y), chunk_size):
        ix = np.arange(start, min(start + chunk_size, len(candidate_y)))
        distances = pairwise(space, metric, candidate_indices=ix)
        nearest_all[ix] = distances.min(axis=1)
        for label in np.unique(candidate_y[ix]):
            local = np.flatnonzero(candidate_y[ix] == label)
            hit[ix[local]] = distances[local][:, real_y == label].min(axis=1)
            miss[ix[local]] = distances[local][:, real_y != label].min(axis=1)
    return nearest_all, hit, miss


def candidate_to_candidate(space, left_indices, right_indices, metric="block_weighted"):
    derived = DistanceSpace(space.candidate_num, space.candidate_num, space.candidate_cat,
                            space.candidate_cat, space.numeric_ranges, space.precision)
    return pairwise(derived, metric, candidate_indices=left_indices, real_indices=right_indices)


def confidence_probability(real_x, real_y, candidate_x, candidate_y, kind, seed):
    def model(which, model_seed):
        if which in ("in_sample_random_forest", "cross_fitted_random_forest"):
            return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=model_seed, n_jobs=1)
        if which == "logistic_regression":
            return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=model_seed)
        if which == "catboost":
            return CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05, verbose=False, random_seed=model_seed, thread_count=1, auto_class_weights="Balanced")
        raise ValueError(which)
    if kind == "cross_fitted_random_forest":
        estimates = []
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (tr, _) in enumerate(cv.split(real_x, real_y)):
            fitted = model(kind, seed + fold).fit(real_x[tr], real_y[tr])
            estimates.append(fitted.predict_proba(candidate_x))
        probabilities = np.mean(estimates, axis=0)
        classes = np.array([0, 1])
    else:
        fitted = model(kind, seed).fit(real_x, real_y)
        probabilities = fitted.predict_proba(candidate_x)
        classes = fitted.classes_
    columns = {int(label): i for i, label in enumerate(classes)}
    return np.array([probabilities[i, columns[int(label)]] for i, label in enumerate(candidate_y)])


def score_candidates(candidates, real, features, numerical, categorical, target, seed,
                     metric="standardized_euclidean", same_class_realism=False,
                     confidence="in_sample_random_forest", lambda_sep=1.0):
    space = fit_space(real, candidates, numerical, categorical)
    ry = real[target].to_numpy(int); cy = candidates[target].to_numpy(int)
    nearest_all, hit, miss = nearest_by_class(space, metric, ry, cy)
    # Confidence models use the current standardized numeric plus one-hot representation.
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(space.real_cat) if categorical else None
    rx = space.real_num
    cx = space.candidate_num
    if encoder is not None:
        rx = np.c_[rx, encoder.transform(space.real_cat)]
        cx = np.c_[cx, encoder.transform(space.candidate_cat)]
    probability_raw = confidence_probability(rx, ry, cx, cy, confidence, seed)
    realism_distance = hit if same_class_realism else nearest_all
    output = candidates.reset_index(drop=True).copy()
    output["candidate_index"] = np.arange(len(output))
    output["nearest_real_distance"] = realism_distance
    output["nearest_hit_distance"] = hit
    output["nearest_miss_distance"] = miss
    output["margin_raw"] = miss - hit
    output["probability_raw"] = probability_raw
    output["realism"] = 1 - robust_unit(realism_distance)
    output["margin"] = robust_unit(output.margin_raw)
    output["probability"] = robust_unit(probability_raw)
    output["separability"] = 0.5 * output.margin + 0.5 * output.probability
    output["score"] = output.realism + lambda_sep * output.separability
    return output, space


def top_select(scored, target, quotas):
    pieces = []
    for label, quota in sorted(quotas.items()):
        available = scored[scored[target].eq(label)]
        pieces.append(available.sort_values(["score", "candidate_index"], ascending=[False, True], kind="mergesort").head(quota))
    return pd.concat(pieces, ignore_index=True)


def diversity_select(scored, space, target, quotas, lambda_div):
    pieces = []
    for label, quota in sorted(quotas.items()):
        available = np.flatnonzero(scored[target].to_numpy() == label)
        chosen = []
        minimum = np.full(len(available), np.inf)
        while len(chosen) < quota and len(chosen) < len(available):
            mask = ~np.isin(available, np.asarray(chosen, int))
            remaining = available[mask]
            bonus = np.zeros(len(remaining)) if not chosen else minimum[mask]
            values = scored.iloc[remaining].score.to_numpy() + lambda_div * robust_unit(bonus)
            best = remaining[np.lexsort((scored.iloc[remaining].candidate_index.to_numpy(), -values))[0]]
            chosen.append(int(best))
            minimum = np.minimum(minimum, candidate_to_candidate(space, available, [best]).ravel())
        pieces.append(scored.iloc[chosen])
    return pd.concat(pieces, ignore_index=True)


def boundary_select(scored, target, quotas, fractions):
    pieces = []
    for label, total in sorted(quotas.items()):
        available = scored[scored[target].eq(label)].copy()
        q1, q2 = available.probability_raw.quantile([1/3, 2/3])
        strata = {
            "boundary": available[available.probability_raw <= q1],
            "intermediate": available[(available.probability_raw > q1) & (available.probability_raw <= q2)],
            "core": available[available.probability_raw > q2],
        }
        counts = {k: int(np.floor(total * fractions[k])) for k in fractions}
        counts["core"] += total - sum(counts.values())
        selected = []
        for name in ("core", "intermediate", "boundary"):
            selected.append(strata[name].sort_values(["score", "candidate_index"], ascending=[False, True]).head(counts[name]))
        chosen = pd.concat(selected)
        if len(chosen) < total:
            remainder = available[~available.candidate_index.isin(chosen.candidate_index)].sort_values(["score", "candidate_index"], ascending=[False, True]).head(total-len(chosen))
            chosen = pd.concat([chosen, remainder])
        pieces.append(chosen)
    return pd.concat(pieces, ignore_index=True)


def constrained_select(scored, space, target, quotas, method, seed):
    pieces = []
    for label, quota in sorted(quotas.items()):
        available = np.flatnonzero(scored[target].to_numpy() == label)
        order = available[np.argsort(-scored.iloc[available].score.to_numpy(), kind="stable")]
        if method == "minimum_distance":
            rng = np.random.default_rng(seed + int(label))
            sample_n = min(2000, len(available))
            sample = rng.choice(available, size=sample_n, replace=False)
            pairs_left = rng.choice(sample, size=min(10000, sample_n * 5), replace=True)
            pairs_right = rng.choice(sample, size=len(pairs_left), replace=True)
            sampled_distances = candidate_to_candidate(space, pairs_left, pairs_right).diagonal()
            threshold = np.quantile(sampled_distances[sampled_distances > 0], 0.10) if np.any(sampled_distances > 0) else 0
            chosen = []
            for idx in order:
                if not chosen or candidate_to_candidate(space, [idx], chosen).min() >= threshold:
                    chosen.append(int(idx))
                if len(chosen) == quota: break
            if len(chosen) < quota:
                chosen.extend([int(i) for i in order if i not in chosen][:quota-len(chosen)])
        elif method == "cluster_aware":
            k = min(5, quota, len(available))
            matrix = np.c_[space.candidate_num[available], space.candidate_cat[available].astype(float)]
            clusters = KMeans(k, random_state=seed, n_init=10).fit_predict(matrix)
            chosen = []
            for cluster in range(k):
                members = available[clusters == cluster]
                chosen.append(int(members[np.argmax(scored.iloc[members].score.to_numpy())]))
            chosen.extend([int(i) for i in order if i not in chosen][:quota-len(chosen)])
        else:
            raise ValueError(method)
        pieces.append(scored.iloc[chosen[:quota]])
    return pd.concat(pieces, ignore_index=True)
