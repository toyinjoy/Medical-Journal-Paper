"""SepAware curation: geometry, objectives, epsilon-Pareto ordering and diversity repair.

This module implements the selector described in ``sections/03_methods.tex``
(Curate stage). It is a line-for-line reimplementation of the selector that
produced ``results/ctgan_locked`` (parent workspace, frozen 2026-10-19), so the
same seeds reproduce the original pools and predictions; see
``code/scripts/verify_legacy_equivalence.py``.

All functions are pure given their inputs and seeds. Nothing here reads
held-out data.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

PROTOTYPES_PER_CLASS = 128
CONFIDENCE_FOLDS = 3
CONFIDENCE_TREES = 100
DIVERSITY_SAMPLE_CAP = 512
DIVERSITY_FLOOR = 0.8
REPAIR_STEPS = (0.0, 0.25, 0.5, 0.75, 1.0)
GRID = 100


# --------------------------------------------------------------------------- transforms

def robust_unit(values) -> np.ndarray:
    """Median/MAD z-score clipped to +-3 robust SD and mapped to [0, 1] (U in the paper)."""
    x = np.asarray(values, dtype=float)
    center = np.median(x)
    spread = 1.4826 * np.median(np.abs(x - center))
    if spread < 1e-12:
        spread = (np.quantile(x, 0.75) - np.quantile(x, 0.25)) / 1.349
    if spread < 1e-12:
        return np.full(len(x), 0.5)
    return (np.clip((x - center) / spread, -3, 3) + 3) / 6


def normalize01(values) -> np.ndarray:
    """1st-99th percentile min-max scaling used for profile compatibility."""
    x = np.asarray(values, dtype=float)
    lo, hi = np.nanpercentile(x, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.full(len(x), 0.5)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def feature_groups(frame: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Exact feature-profile groups (leakage safeguard, not patient identity)."""
    return pd.util.hash_pandas_object(frame[features], index=False).to_numpy()


# --------------------------------------------------------------------------- geometry

def block_distance(x: np.ndarray, ref: np.ndarray, num: list[int], cat: list[int], ranges: np.ndarray) -> np.ndarray:
    """Mixed-type distance; numerical and categorical blocks have equal weight.

    Numerical block: mean range-normalised absolute difference (capped at 1).
    Categorical block: mismatch rate. High-cardinality numeric-looking fields are
    listed as numerical in the manifest and so never enter the categorical block.
    """
    nd = np.zeros((len(x), len(ref)))
    for j, r in zip(num, ranges):
        nd += np.minimum(np.abs(x[:, j, None] - ref[None, :, j]) / r, 1)
    cd = np.zeros_like(nd)
    for j in cat:
        cd += x[:, j, None] != ref[None, :, j]
    parts = []
    if num:
        parts.append(nd / len(num))
    if cat:
        parts.append(cd / len(cat))
    return sum(parts) / len(parts)


@dataclass
class Geometry:
    hit_distance: np.ndarray        # distance to nearest same-class prototype
    margin: np.ndarray              # d_miss - d_hit
    confidence: np.ndarray          # cross-fitted P(candidate label | x)
    prototypes: dict[int, np.ndarray]

    def subset(self, index: np.ndarray) -> "Geometry":
        return Geometry(self.hit_distance[index], self.margin[index], self.confidence[index], self.prototypes)


def compute_geometry(train: pd.DataFrame, pool: pd.DataFrame, features: list[str], categorical: list[str],
                     target: str, seed: int, train_groups: np.ndarray) -> Geometry:
    """Prototype distances and cross-fitted confidence for every pool candidate."""
    real = train[features].to_numpy(dtype=float)
    x = pool[features].to_numpy(dtype=float)
    y = train[target].to_numpy(dtype=int)
    cy = pool[target].to_numpy(dtype=int)
    cat = [features.index(c) for c in categorical]
    num = [i for i in range(len(features)) if i not in cat]
    ranges = np.ptp(real[:, num], axis=0) if num else np.empty(0)
    ranges = np.where(ranges > 0, ranges, 1)
    rng = np.random.default_rng(seed)
    prototypes = {label: rng.choice(np.flatnonzero(y == label), min(PROTOTYPES_PER_CLASS, int((y == label).sum())), replace=False)
                  for label in (0, 1)}
    hit = np.empty(len(x)); miss = np.empty(len(x))
    for start in range(0, len(x), 512):
        stop = min(start + 512, len(x)); batch = x[start:stop]
        d0 = block_distance(batch, real[prototypes[0]], num, cat, ranges).min(axis=1)
        d1 = block_distance(batch, real[prototypes[1]], num, cat, ranges).min(axis=1)
        labels = cy[start:stop]
        hit[start:stop] = np.where(labels == 0, d0, d1)
        miss[start:stop] = np.where(labels == 0, d1, d0)
    # Three class-balanced forests, each fitted on the complement of one real
    # training group fold (cross-fitting); their mean predicts every candidate.
    probability = np.zeros(len(x))
    splitter = StratifiedGroupKFold(CONFIDENCE_FOLDS, shuffle=True, random_state=seed)
    for fold, (tr, _) in enumerate(splitter.split(real, y, train_groups)):
        forest = RandomForestClassifier(n_estimators=CONFIDENCE_TREES, min_samples_leaf=3, class_weight="balanced",
                                        random_state=seed + fold + 1, n_jobs=1).fit(real[tr], y[tr])
        probability += forest.predict_proba(x)[:, 1] / CONFIDENCE_FOLDS
    confidence = np.where(cy == 1, probability, 1 - probability)
    return Geometry(hit, miss - hit, confidence, prototypes)


def anchor_raw(train: pd.DataFrame, pool: pd.DataFrame, target: str, anchors: list[str],
               nominal: list[str] | tuple = ()) -> np.ndarray:
    """Profile compatibility A before scaling (anchor definitions from the anchor registry).

    Fields with <=2 distinct training values, and fields listed in ``nominal``
    (multi-level unordered codes), use P(y=1 | value) for positives and 1-P for
    negatives; other fields use exp(-|x - class mean| / class SD). ``nominal`` is
    empty for every task except where the manifest declares a nominal rule
    (experiments/protocol/SMOKING_TYPES_ADDENDUM.md), so other tasks are unchanged.
    """
    terms = []
    y = pool[target].to_numpy(dtype=int)
    for anchor in anchors:
        if anchor in nominal or train[anchor].dropna().nunique() <= 2:
            probabilities = train.groupby(anchor)[target].mean().to_dict()
            p = pool[anchor].map(probabilities).fillna(0.5).to_numpy(dtype=float)
            terms.append(np.where(y == 1, p, 1 - p))
        else:
            stats = train.groupby(target)[anchor].agg(["mean", "std"])
            values = pool[anchor].to_numpy(dtype=float)
            score = np.full(len(pool), 0.5)
            for label in (0, 1):
                if label not in stats.index:
                    continue
                mean, std = float(stats.loc[label, "mean"]), float(stats.loc[label, "std"])
                if np.isfinite(mean) and np.isfinite(std) and std > 0:
                    idx = y == label
                    score[idx] = np.exp(-np.abs(values[idx] - mean) / std)
            terms.append(score)
    return np.mean(np.vstack(terms), axis=0) if terms else np.full(len(pool), 0.5)


# --------------------------------------------------------------------------- ordering

def pareto_order(*objectives: np.ndarray) -> np.ndarray:
    """Epsilon-Pareto order on a fixed 100^k grid.

    Candidates are ranked by the number of occupied grid cells that weakly
    dominate their own cell (excluding it), then by each objective in the given
    order (descending), then by stable candidate index.
    """
    cells = tuple(np.minimum((np.asarray(o) * GRID).astype(int), GRID - 1) for o in objectives)
    occupied = np.zeros((GRID,) * len(objectives), dtype=np.int32)
    occupied[cells] = 1
    flip = (slice(None, None, -1),) * len(objectives)
    counts = occupied[flip]
    for axis in range(len(objectives)):
        counts = counts.cumsum(axis)
    dominators = counts[flip] - 1
    keys = tuple(-np.asarray(o) for o in reversed(objectives)) + (dominators[cells],)
    return np.lexsort(keys)


def diversity(pool: pd.DataFrame, index: np.ndarray, scale: np.ndarray, features: list[str], seed: int,
              nominal: list[str] | tuple = ()) -> float:
    """Mean pairwise standardized distance in a seeded sample (<=512) of a selected class.

    Without ``nominal`` this is the Euclidean distance on values divided by the
    training SD (the frozen definition). Fields in ``nominal`` contribute a 0/1
    mismatch instead of a scaled code difference:
    d = sqrt(sum_numeric ((x-x')/sd)^2 + sum_nominal 1[x != x']).
    """
    if len(index) < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    chosen = rng.choice(index, min(DIVERSITY_SAMPLE_CAP, len(index)), replace=False)
    if not len(nominal):
        return float(np.mean(pdist(pool.iloc[chosen][features].to_numpy() / scale)))
    rows = pool.iloc[chosen]
    num = [i for i, f in enumerate(features) if f not in nominal]
    nom = [f for f in features if f in nominal]
    squared = pdist(rows[[features[i] for i in num]].to_numpy(dtype=float) / np.asarray(scale)[num], "sqeuclidean")
    squared += pdist(rows[nom].to_numpy(dtype=float), "hamming") * len(nom)
    return float(np.mean(np.sqrt(squared)))


@dataclass
class ClassSelection:
    chosen: np.ndarray
    standard: np.ndarray
    repair_fraction: float
    diversity: float
    standard_diversity: float
    pure_chosen: np.ndarray


def repair(order_ids: np.ndarray, standard: np.ndarray, quota: int, pool: pd.DataFrame, scale: np.ndarray,
           features: list[str], seed: int, enabled: bool, nominal: list[str] | tuple = ()) -> ClassSelection:
    """Replace the lowest-ranked 25% increments with nonoverlapping Standard rows until diversity >= 80%."""
    pure = order_ids[:quota]
    reference = diversity(pool, standard, scale, features, seed, nominal)
    chosen, fraction = pure, 0.0
    chosen_div = diversity(pool, pure, scale, features, seed, nominal)
    if enabled:
        for mix in REPAIR_STEPS:
            replaced = int(round(quota * mix))
            kept = pure[: quota - replaced]
            attempt = np.concatenate([kept, standard[~np.isin(standard, kept)][:replaced]])
            if len(attempt) != quota:
                raise RuntimeError("Diversity repair could not fill quota")
            attempt_div = diversity(pool, attempt, scale, features, seed, nominal)
            if reference == 0 or attempt_div / reference >= DIVERSITY_FLOOR:
                chosen, fraction, chosen_div = attempt, mix, attempt_div
                break
    return ClassSelection(chosen, standard, fraction, chosen_div, reference, pure)


# --------------------------------------------------------------------------- variants

VARIANTS = {
    # name: (objectives, ordering, repair)
    "sepaware": (("R", "S", "A"), "pareto", True),          # frozen method (Methods §Curate)
    "sepaware_no_repair": (("R", "S", "A"), "pareto", False),
    "pareto_rs": (("R", "S"), "pareto", True),
    "weighted_rsa": (("R", "S", "A"), "weighted", False),     # v0.1: R + 1*S + 0.5*A
    "realism_only": (("R",), "top", False),
    "separability_only": (("S",), "top", False),
    "anchor_only": (("A",), "top", False),
}
WEIGHTS = {"R": 1.0, "S": 1.0, "A": 0.5}
# Minority-only curation: the base variant on the minority class, Standard rows for the majority.
MINORITY_ONLY = {"sepaware_minority": "sepaware", "separability_minority": "separability_only"}


def class_objectives(geometry: Geometry, anchor01: np.ndarray, ids: np.ndarray) -> dict[str, np.ndarray]:
    """Per-class objective values in [0, 1] for the candidate ids of one class."""
    realism = 1 - robust_unit(geometry.hit_distance[ids])
    separability = 0.5 * robust_unit(geometry.margin[ids]) + 0.5 * robust_unit(geometry.confidence[ids])
    return {"R": realism, "S": separability, "A": anchor01[ids]}


def select(variant: str, pool: pd.DataFrame, labels: np.ndarray, quotas: dict[int, int], geometry: Geometry,
           anchor01: np.ndarray, scale: np.ndarray, features: list[str], seed: int,
           nominal: list[str] | tuple = ()) -> dict[int, ClassSelection]:
    """Select quota rows per class from ``pool``; Standard is the per-class prefix."""
    out = {}
    for label, quota in quotas.items():
        ids = np.flatnonzero(labels == label)
        if len(ids) < quota:
            raise RuntimeError(f"Candidate shortfall for class {label}: {len(ids)} < {quota}")
        standard = ids[:quota]
        effective = variant
        if variant in MINORITY_ONLY:
            effective = MINORITY_ONLY[variant] if label == 1 else "standard"
        if effective == "standard":
            div = diversity(pool, standard, scale, features, seed + label, nominal)
            out[label] = ClassSelection(standard, standard, 0.0, div, div, standard)
            continue
        names, ordering, use_repair = VARIANTS[effective]
        obj = class_objectives(geometry, anchor01, ids)
        values = [obj[n] for n in names]
        if ordering == "pareto":
            order = pareto_order(*values)
        elif ordering == "weighted":
            order = np.argsort(-sum(WEIGHTS[n] * obj[n] for n in names), kind="stable")
        else:
            order = np.argsort(-values[0], kind="stable")
        out[label] = repair(ids[order], standard, quota, pool, scale, features, seed + label, use_repair, nominal)
    return out
