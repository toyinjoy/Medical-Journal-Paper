"""Shared pieces of the reviewer-anticipation experiments
(experiments/protocol/REVIEW_EXPERIMENTS_ADDENDUM.md).

- competing curation selectors (label agreement / relabel, alpha-precision, CLLM-style);
- privacy evaluation (SDMetrics Disclosure Protection, distance-based membership inference,
  DCR / exact-match diagnostics);
- pool -> selections -> classifiers -> predictions for one unit.

Everything here sees only the real training partition except the final test-fold scoring
and the membership-inference attack, which uses the test fold as non-members by design.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances, roc_auc_score

from sepaware.selection import Geometry

ALPHA = 0.95
K_NN = 5
CLLM_CHECKPOINT_EVERY = 10

CAP_COLUMNS = {
    "vigitel_obesity": ["age", "sex", "years_schooling"],
    "vigitel_smoking": ["q6", "q7", "civil", "q8_anos"],
    "kidney_mortality": ["baseline_active_days", "diagnosis_count", "hospitalization_count"],
    "covid_mortality": ["idade", "sexo", "n_comorbidades"],
}
BASELINES = ["label_agree", "relabel", "alpha_precision", "alpha_top", "cllm"]


# --------------------------------------------------------------------------- helpers

def zscore(train: pd.DataFrame, features: list[str]):
    mean = train[features].mean().to_numpy()
    sd = train[features].std(ddof=0).replace(0, 1).to_numpy()
    return lambda frame: (frame[features].to_numpy(float) - mean) / sd


def take_in_order(ids: np.ndarray, keep: np.ndarray, quota: int, fallback_rank: np.ndarray) -> tuple[np.ndarray, int]:
    """Kept candidates in pool order to the quota; shortfall filled by ``fallback_rank`` (ascending = better)."""
    chosen = ids[keep][:quota]
    shortfall = quota - len(chosen)
    if shortfall > 0:
        rest = ids[~keep]
        rest = rest[np.argsort(fallback_rank[~keep], kind="stable")][:shortfall]
        chosen = np.concatenate([chosen, rest])
    return chosen, max(shortfall, 0)


# --------------------------------------------------------------------------- selectors

def label_agree(labels: np.ndarray, quotas: dict, geometry: Geometry):
    out, info = {}, {}
    for label, quota in quotas.items():
        ids = np.flatnonzero(labels == label)
        conf = geometry.confidence[ids]
        out[label], info[label] = take_in_order(ids, conf >= 0.5, quota, -conf)
    return out, info


def alpha_scores(train: pd.DataFrame, sub: pd.DataFrame, labels: np.ndarray, features: list[str], target: str) -> np.ndarray:
    """min_j d(x, r_j) / radius_j over the retained (alpha-support) real records of the candidate's class."""
    z = zscore(train, features)
    real = z(train); y = train[target].to_numpy(int); x = z(sub)
    score = np.full(len(sub), np.inf)
    for label in (0, 1):
        r = real[y == label]
        d = pairwise_distances(r); np.fill_diagonal(d, np.inf)
        radius = np.sort(d, axis=1)[:, K_NN - 1]
        kept = radius <= np.quantile(radius, ALPHA)
        r, radius = r[kept], np.maximum(radius[kept], 1e-9)
        ids = np.flatnonzero(labels == label)
        for start in range(0, len(ids), 2000):
            batch = ids[start:start + 2000]
            score[batch] = (pairwise_distances(x[batch], r) / radius[None, :]).min(axis=1)
    return score


def alpha_select(score: np.ndarray, labels: np.ndarray, quotas: dict, top: bool):
    out, info = {}, {}
    for label, quota in quotas.items():
        ids = np.flatnonzero(labels == label)
        s = score[ids]
        if top:
            out[label] = ids[np.argsort(s, kind="stable")[:quota]]; info[label] = 0
        else:
            out[label], info[label] = take_in_order(ids, s <= 1.0, quota, s)
    return out, info


def cllm_scores(train: pd.DataFrame, sub: pd.DataFrame, labels: np.ndarray, features: list[str], target: str,
                seed: int, threads: int = 1):
    """Data-IQ confidence and aleatoric uncertainty of each candidate's generated label over CatBoost checkpoints."""
    from catboost import CatBoostClassifier
    model = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, loss_function="Logloss",
                               random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False,
                               auto_class_weights="Balanced")
    model.fit(train[features], train[target].to_numpy(int))
    probs = []
    for i, p in enumerate(model.staged_predict_proba(sub[features], eval_period=1), 1):
        if i % CLLM_CHECKPOINT_EVERY == 0:
            probs.append(p[:, 1])
    p1 = np.vstack(probs)                               # checkpoints x candidates
    p = np.where(labels[None, :] == 1, p1, 1 - p1)
    return p.mean(axis=0), (p * (1 - p)).mean(axis=0)


def cllm_select(confidence: np.ndarray, aleatoric: np.ndarray, labels: np.ndarray, quotas: dict):
    out, info = {}, {}
    for label, quota in quotas.items():
        ids = np.flatnonzero(labels == label)
        c, a = confidence[ids], aleatoric[ids]
        easy = (c >= 0.5) & (a <= np.median(a))
        out[label], info[label] = take_in_order(ids, easy, quota, -c)
    return out, info


# --------------------------------------------------------------------------- privacy

def _continuous(train: pd.DataFrame, columns: list[str]) -> list[str]:
    return [c for c in columns if train[c].nunique() > 10]


def disclosure(train: pd.DataFrame, synth: pd.DataFrame, known: list[str], target: str, method: str = "cap") -> dict:
    from sdmetrics.single_table import DisclosureProtection
    cols = known + [target]
    real = train[cols].reset_index(drop=True).copy(); syn = synth[cols].reset_index(drop=True).copy()
    for c in cols:  # same dtype on both sides so categories compare equal
        real[c] = real[c].astype(float); syn[c] = syn[c].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = DisclosureProtection.compute_breakdown(real, syn, known_column_names=known, sensitive_column_names=[target],
                                                     computation_method=method,
                                                     continuous_column_names=_continuous(train, known) or None,
                                                     num_discrete_bins=10)
    return {k: float(v) for k, v in out.items()}


def privacy(task: str, train: pd.DataFrame, test: pd.DataFrame, synth: pd.DataFrame, features: list[str], target: str,
            prototype_rows: np.ndarray, seed: int, strong: bool = True) -> dict:
    z = zscore(train, features)
    tr, te, sy = z(train), z(test), z(synth)
    out = {}
    cap = disclosure(train, synth, CAP_COLUMNS[task], target, "cap")
    out.update({"dp_score": cap["score"], "dp_cap_protection": cap["cap_protection"],
                "dp_baseline_protection": cap["baseline_protection"]})
    if strong:
        g = disclosure(train, synth, features, target, "generalized_cap")
        out.update({"dp_strong_score": g["score"], "dp_strong_cap_protection": g["cap_protection"]})
    d_tr = pairwise_distances(tr, sy).min(axis=1)          # each real member -> closest synthetic
    d_te = pairwise_distances(te, sy).min(axis=1)
    member = np.r_[np.ones(len(d_tr)), np.zeros(len(d_te))]
    out["mia_auc"] = float(roc_auc_score(member, -np.r_[d_tr, d_te]))
    d_pr = d_tr[prototype_rows]
    out["mia_auc_prototypes"] = float(roc_auc_score(np.r_[np.ones(len(d_pr)), np.zeros(len(d_te))], -np.r_[d_pr, d_te]))
    dcr = pairwise_distances(sy, tr).min(axis=1)
    out["dcr_median"] = float(np.median(dcr))
    out["dcr_p05"] = float(np.quantile(dcr, 0.05))
    out["exact_match_fraction"] = float(np.mean(dcr < 1e-9))
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(tr), len(te), replace=False)
    a = pairwise_distances(sy, tr[sample]).min(axis=1); b = pairwise_distances(sy, te).min(axis=1)
    out["closer_to_train_share"] = float(np.mean(a < b) + 0.5 * np.mean(a == b))
    out["exact_match_train_sample"] = float(np.mean(a < 1e-9)); out["exact_match_test"] = float(np.mean(b < 1e-9))
    return out
