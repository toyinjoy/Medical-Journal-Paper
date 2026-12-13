"""Comparator selectors for the selector-comparison experiment
(experiments/protocol/SELECTOR_COMPARISON_PROTOCOL.md).

Every selector receives the same methods-sized candidate pool (``labels`` are the
generated labels, candidates are in the pool's fixed random order) and the same
per-class quotas as Standard CTGAN and SepAware, and returns, per class, the
indices of the chosen candidates plus the class label each chosen row carries in
the synthetic training set. Ties are always broken by pool position, which is a
random order fixed by the generator seed, so every selector is deterministic.

Nothing here reads held-out data. ``geometry`` comes from
:func:`sepaware.selection.compute_geometry` (real training partition only);
the Hansen filter uses only the synthetic candidate pool, as in its source.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .selection import Geometry

# Hansen et al. (NeurIPS 2023), Sec. 3.1.3 "no_hard" post-generation filtering with
# Cleanlab label quality (self-confidence) and the threshold used in their main
# experiments (App. C.3: tau = 0.2). Cleanlab's CleanLearning obtains out-of-fold
# predicted probabilities with 5-fold cross-validation; the profiling model is
# XGBoost with library defaults, written out here so a library update cannot change it.
HANSEN_TAU = 0.2
HANSEN_FOLDS = 5
XGB_DEFAULTS = dict(n_estimators=100, max_depth=6, learning_rate=0.3, subsample=1.0, colsample_bytree=1.0,
                    min_child_weight=1.0, reg_lambda=1.0, tree_method="hist")
RELABEL_THRESHOLD = 0.5


@dataclass
class BaselineSelection:
    chosen: np.ndarray        # candidate indices (into the pool) for this class
    label: int                # label the rows carry in the training set
    shortfall: int            # rows taken from outside the qualifying set to fill the quota
    qualifying: int           # candidates that met the selector's criterion for this class


def _check(labels: np.ndarray, quotas: dict[int, int], target_labels: np.ndarray | None = None) -> None:
    lab = labels if target_labels is None else target_labels
    for label, quota in quotas.items():
        if quota < 0 or quota > len(lab):
            raise ValueError(f"Invalid quota {quota} for class {label}")


def top_by_score(score: np.ndarray, labels: np.ndarray, quotas: dict[int, int]) -> dict[int, BaselineSelection]:
    """Per class, the ``quota`` candidates with the highest score (ties: earlier pool position)."""
    _check(labels, quotas)
    out = {}
    for label, quota in quotas.items():
        ids = np.flatnonzero(labels == label)
        if len(ids) < quota:
            raise RuntimeError(f"Candidate shortfall for class {label}: {len(ids)} < {quota}")
        order = np.argsort(-np.asarray(score, float)[ids], kind="stable")
        out[label] = BaselineSelection(ids[order[:quota]], label, 0, len(ids))
    return out


def fill_in_order(ids: np.ndarray, keep: np.ndarray, quota: int, fallback_key: np.ndarray) -> tuple[np.ndarray, int]:
    """Qualifying ids (``keep``) in pool order up to ``quota``; any shortfall is filled with the
    non-qualifying ids in ascending ``fallback_key`` (ties: pool order)."""
    chosen = ids[keep][:quota]
    shortfall = quota - len(chosen)
    if shortfall > 0:
        rest = ids[~keep]
        if len(rest) < shortfall:
            raise RuntimeError(f"Cannot fill quota {quota} from {len(ids)} candidates")
        rest = rest[np.argsort(np.asarray(fallback_key)[~keep], kind="stable")][:shortfall]
        chosen = np.concatenate([chosen, rest])
    return chosen, max(shortfall, 0)


def margin_only(geometry: Geometry, labels: np.ndarray, quotas: dict[int, int]) -> dict[int, BaselineSelection]:
    """Geometric margin alone: d(nearest other-class prototype) - d(nearest same-class prototype)."""
    return top_by_score(geometry.margin, labels, quotas)


def confidence_only(geometry: Geometry, labels: np.ndarray, quotas: dict[int, int]) -> dict[int, BaselineSelection]:
    """Teacher confidence alone: cross-fitted random-forest probability of the generated label."""
    return top_by_score(geometry.confidence, labels, quotas)


def teacher_probability_positive(geometry: Geometry, labels: np.ndarray) -> np.ndarray:
    """P(y = 1 | x) from the cross-fitted forests, recovered from the label-specific confidence."""
    return np.where(labels == 1, geometry.confidence, 1.0 - geometry.confidence)


def relabel_random(geometry: Geometry, labels: np.ndarray, quotas: dict[int, int]) -> tuple[dict[int, BaselineSelection], dict]:
    """Relabel every candidate with the teacher (P(y=1|x) >= 0.5), then draw each class's quota at random.

    The draw takes relabelled candidates in pool order (a uniform random sample, because the pool order
    is random). If a class has fewer relabelled candidates than its quota, the shortfall is filled with
    the candidates closest to that class (highest P(y=1|x) for class 1, lowest for class 0), which then
    carry that class label. Quotas are therefore identical to Standard's.
    """
    _check(labels, quotas)
    if sum(quotas.values()) > len(labels):
        raise RuntimeError("Quotas exceed the pool")
    p1 = teacher_probability_positive(geometry, labels)
    new = (p1 >= RELABEL_THRESHOLD).astype(int)
    # First pass: each class takes its relabelled candidates in pool order (disjoint by construction).
    primary = {label: np.flatnonzero(new == label)[:quota] for label, quota in quotas.items()}
    used = np.zeros(len(labels), bool)
    for ids in primary.values():
        used[ids] = True
    out = {}
    # Second pass: shortfalls are filled from still-unused candidates closest to the class.
    for label, quota in quotas.items():
        chosen = primary[label]
        shortfall = quota - len(chosen)
        if shortfall > 0:
            key = -p1 if label == 1 else p1
            rest = np.flatnonzero(~used)
            rest = rest[np.argsort(key[rest], kind="stable")][:shortfall]
            used[rest] = True
            chosen = np.concatenate([chosen, rest])
        out[label] = BaselineSelection(chosen, label, max(shortfall, 0), int((new == label).sum()))
    if set(out[0].chosen) & set(out[1].chosen):
        raise RuntimeError("relabel_random chose a candidate for both classes")
    info = {"labels_changed_pool": float(np.mean(new != labels)),
            "labels_changed_selected": float(np.mean(np.r_[labels[out[0].chosen] != 0, labels[out[1].chosen] != 1]))}
    return out, info


def hansen_label_quality(pool: pd.DataFrame, labels: np.ndarray, features: list[str], seed: int,
                         threads: int = 1) -> np.ndarray:
    """Out-of-fold self-confidence (Cleanlab label quality) of each candidate's generated label.

    A default XGBoost classifier is cross-fitted on the synthetic candidate pool itself (5 stratified
    folds), and the score is the out-of-fold predicted probability of the candidate's own label.
    This equals ``cleanlab.rank.get_label_quality_scores(labels, pred_probs, method="self_confidence")``.
    """
    from xgboost import XGBClassifier
    x = pool[features].to_numpy(float)
    pred = np.full(len(labels), np.nan)
    splitter = StratifiedKFold(HANSEN_FOLDS, shuffle=True, random_state=seed)
    for fold, (tr, va) in enumerate(splitter.split(x, labels)):
        model = XGBClassifier(**XGB_DEFAULTS, random_state=seed + fold, n_jobs=threads, verbosity=0)
        model.fit(x[tr], labels[tr])
        pred[va] = model.predict_proba(x[va])[:, 1]
    if np.isnan(pred).any():
        raise RuntimeError("Missing out-of-fold predictions")
    return np.where(labels == 1, pred, 1.0 - pred)


def hansen_no_hard(quality: np.ndarray, labels: np.ndarray, quotas: dict[int, int]) -> dict[int, BaselineSelection]:
    """Remove 'hard' candidates (label quality <= tau), then draw each class's quota at random.

    Remaining candidates are taken in pool order (uniform random sample). If too few remain, the
    shortfall is filled with the hard candidates of highest label quality.
    """
    _check(labels, quotas)
    out = {}
    for label, quota in quotas.items():
        ids = np.flatnonzero(labels == label)
        if len(ids) < quota:
            raise RuntimeError(f"Candidate shortfall for class {label}: {len(ids)} < {quota}")
        keep = quality[ids] > HANSEN_TAU
        chosen, shortfall = fill_in_order(ids, keep, quota, -quality[ids])
        out[label] = BaselineSelection(chosen, label, shortfall, int(keep.sum()))
    return out
