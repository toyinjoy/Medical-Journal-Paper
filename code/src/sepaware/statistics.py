"""Locked-test inference: paired prediction-swap permutation, group bootstrap, Holm.

All procedures condition on the fitted model pairs (3 generator seeds x 3
classifiers per task). Inputs are binary prediction vectors on one test set.
"""
from __future__ import annotations

import numpy as np


def _f1(tp, fp, fn):
    denominator = 2 * tp + fp + fn
    return np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1e-12), 0.0)


def _counts(weights: np.ndarray, prediction: np.ndarray, y: np.ndarray):
    """Weighted confusion counts; ``weights`` is (replicates x n)."""
    tp = weights @ (prediction * y); fp = weights @ (prediction * (1 - y))
    fn = weights @ ((1 - prediction) * y); tn = weights @ ((1 - prediction) * (1 - y))
    return tp, fp, fn, tn


def minority_f1(y, prediction) -> float:
    y = np.asarray(y, float); p = np.asarray(prediction, float)
    return float(_f1(np.sum(p * y), np.sum(p * (1 - y)), np.sum((1 - p) * y)))


def mean_pair_difference(y, standard: list, sepaware: list, metric: str = "minority") -> float:
    w = np.ones((1, len(y)))
    return float(_pair_differences(w, np.asarray(y, float), standard, sepaware, metric).mean(axis=1)[0])


def _pair_differences(weights, y, standard, sepaware, metric):
    diffs = []
    for a, b in zip(standard, sepaware):
        a = np.asarray(a, float); b = np.asarray(b, float)
        ta, fa, na, ua = _counts(weights, a, y); tb, fb, nb, ub = _counts(weights, b, y)
        if metric == "minority":
            diffs.append(_f1(tb, fb, nb) - _f1(ta, fa, na))
        else:  # macro-F1: mean of positive- and negative-class F1
            diffs.append((_f1(tb, fb, nb) + _f1(ub, nb, fb)) / 2 - (_f1(ta, fa, na) + _f1(ua, na, fa)) / 2)
    return np.vstack(diffs).T  # replicates x pairs


def prediction_swap_test(y, standard: list, sepaware: list, *, permutations: int = 10000, seed: int = 0,
                         groups: np.ndarray | None = None, chunk: int = 1000,
                         metric: str = "minority") -> tuple[float, float]:
    """Two-sided paired prediction-swap permutation test of the mean minority-F1 (or macro-F1) difference.

    Under H0 the two methods are exchangeable per test record, so each record's
    (Standard, SepAware) predictions are swapped with probability 1/2, jointly
    for all model pairs. With ``groups`` the swap unit is a feature-profile group.
    Returns (observed mean difference, p-value with the +1 correction).
    """
    y = np.asarray(y, float); n = len(y)
    observed = mean_pair_difference(y, standard, sepaware, metric)
    rng = np.random.default_rng(seed)
    if groups is None:
        unit = np.arange(n); n_units = n
    else:
        _, unit = np.unique(groups, return_inverse=True); n_units = unit.max() + 1
    deltas = [(np.asarray(b, float) - np.asarray(a, float)) for a, b in zip(standard, sepaware)]
    base = []
    for a, b in zip(standard, sepaware):
        a = np.asarray(a, float); b = np.asarray(b, float)
        base.append((np.sum(a * y), np.sum(a * (1 - y)), np.sum(b * y), np.sum(b * (1 - y))))
    positives = y.sum()
    exceed = 0; done = 0
    while done < permutations:
        size = min(chunk, permutations - done)
        swap = rng.integers(0, 2, size=(size, n_units)).astype(np.float64)[:, unit]
        stats = np.zeros(size)
        for d, (tpa, fpa, tpb, fpb) in zip(deltas, base):
            su = swap @ (d * y); sv = swap @ (d * (1 - y))
            tpa_s, fpa_s = tpa + su, fpa + sv          # Standard gets SepAware's prediction where swapped
            tpb_s, fpb_s = tpb - su, fpb - sv
            fb = _f1(tpb_s, fpb_s, positives - tpb_s); fa = _f1(tpa_s, fpa_s, positives - tpa_s)
            if metric != "minority":  # negative class: tp = negatives - fp, fp = positives - tp, fn = fp
                fb = (fb + _f1(n - positives - fpb_s, positives - tpb_s, fpb_s)) / 2
                fa = (fa + _f1(n - positives - fpa_s, positives - tpa_s, fpa_s)) / 2
            stats += fb - fa
        stats /= len(deltas)
        exceed += int(np.sum(np.abs(stats) >= abs(observed) - 1e-12))
        done += size
    return observed, (1 + exceed) / (permutations + 1)


def group_bootstrap(y, standard: list, sepaware: list, groups, *, replicates: int = 5000, seed: int = 0,
                    metric: str = "minority", chunk: int = 500) -> tuple[float, float]:
    """Percentile 95% CI of the mean paired difference, resampling test feature groups."""
    y = np.asarray(y, float)
    _, unit = np.unique(groups, return_inverse=True); n_units = unit.max() + 1
    rng = np.random.default_rng(seed)
    values = []
    done = 0
    while done < replicates:
        size = min(chunk, replicates - done)
        draws = rng.integers(0, n_units, size=(size, n_units))
        counts = np.zeros((size, n_units))
        np.add.at(counts, (np.repeat(np.arange(size), n_units), draws.ravel()), 1)
        weights = counts[:, unit]
        values.append(_pair_differences(weights, y, standard, sepaware, metric).mean(axis=1))
        done += size
    values = np.concatenate(values)
    return float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def holm(p_values) -> np.ndarray:
    p = np.asarray(p_values, float); order = np.argsort(p)
    adjusted = np.empty(len(p)); running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def jaccard_overlap(a: np.ndarray, b: np.ndarray, pool_size: int) -> dict[str, float]:
    """Observed overlap of two equal-size selections and its random-draw expectation.

    If ``b`` were a uniform random q-subset of a pool of size m, the expected
    shared count is q^2/m (hypergeometric mean).
    """
    a = np.unique(a); b = np.unique(b); q = len(b)
    shared = len(np.intersect1d(a, b))
    expected = len(a) * q / pool_size
    return {"pool_size": int(pool_size), "selected": int(q), "shared": int(shared), "expected_shared": float(expected),
            "overlap_fraction": shared / q if q else np.nan, "jaccard": shared / len(np.union1d(a, b)) if q else np.nan,
            "expected_jaccard": expected / (len(a) + q - expected) if q else np.nan}
