"""Decide stage: downstream classifiers, synthetic-training-only thresholds and metrics."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSIFIERS = ("LogisticRegression", "RandomForest", "CatBoost")
TABPFN_WEIGHTS = Path.home() / "Library" / "Caches" / "tabpfn" / "tabpfn-v2.6-classifier-v2.6_default.ckpt"


def models(seed: int, threads: int = 1, balanced: bool = False) -> dict:
    """LR (L2, C=1, standardized), RF (300 trees, min leaf 3), CatBoost (300 it., depth 4, lr 0.05).

    Unweighted by default; ``balanced`` applies balanced class weights (reference condition only).
    """
    from catboost import CatBoostClassifier
    weight = "balanced" if balanced else None
    return {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed,
                                                                                 class_weight=weight)),
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=1, random_state=seed,
                                               class_weight=weight),
        "CatBoost": CatBoostClassifier(iterations=300, depth=4, learning_rate=0.05, loss_function="Logloss",
                                       random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False,
                                       auto_class_weights="Balanced" if balanced else None),
    }


def tabpfn(seed: int, threads: int = 1):
    """TabPFN v2.6 on CPU, 8 estimators, otherwise default (sensitivity analysis only).

    Weights come from ``SEPAWARE_TABPFN_WEIGHTS`` or the local TabPFN cache; nothing is downloaded.
    """
    os.environ.setdefault("TABPFN_ALLOW_CPU_LARGE_DATASET", "1")
    os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")
    from tabpfn import TabPFNClassifier
    weights = os.environ.get("SEPAWARE_TABPFN_WEIGHTS", str(TABPFN_WEIGHTS))
    return TabPFNClassifier(model_path=weights, device="cpu", n_estimators=8, random_state=seed, n_jobs=threads)


def make_model(name: str, seed: int, threads: int = 1, balanced: bool = False):
    return tabpfn(seed, threads) if name == "TabPFN" else models(seed, threads, balanced)[name]


def ece(y, probability) -> float:
    """Expected calibration error with 10 equal-width bins."""
    y = np.asarray(y); p = np.asarray(probability)
    bins = np.minimum((p * 10).astype(int), 9)
    return float(sum(np.mean(bins == i) * abs(y[bins == i].mean() - p[bins == i].mean()) for i in range(10) if np.any(bins == i)))


def calibration_parameters(y, probability) -> tuple[float, float]:
    """Calibration intercept and slope (logistic recalibration on the logit scale)."""
    x = logit(np.clip(np.asarray(probability, float), 1e-6, 1 - 1e-6)).reshape(-1, 1)
    try:
        fit = LogisticRegression(C=1e6, max_iter=2000).fit(x, np.asarray(y, int))
        return float(fit.intercept_[0]), float(fit.coef_[0, 0])
    except Exception:
        return float("nan"), float("nan")


def select_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, float, float, float]:
    """Maximize OOF minority-F1 over the 1st-99th percentiles plus 0.5.

    Eligible thresholds give a predicted-positive rate in [0.5, 2] x training
    prevalence. Ties: balanced accuracy, then proximity to 0.5. Falls back to 0.5.
    """
    prevalence = float(y.mean())
    candidates = np.unique(np.r_[np.quantile(probability, np.linspace(0.01, 0.99, 99)), 0.5])
    records = []
    for threshold in candidates:
        prediction = probability >= threshold
        rate = float(prediction.mean())
        if not 0.5 * prevalence <= rate <= min(1.0, 2.0 * prevalence):
            continue
        records.append((float(f1_score(y, prediction, pos_label=1, zero_division=0)),
                        float(balanced_accuracy_score(y, prediction)), -abs(float(threshold) - 0.5), float(threshold), rate))
    if not records:
        return 0.5, 0.0, 0.5, prevalence
    best = max(records)
    return best[3], best[0], best[1], best[4]


def test_metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = probability >= threshold
    intercept, slope = calibration_parameters(y, probability)
    return {
        "minority_f1": float(f1_score(y, prediction, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "minority_precision": float(precision_score(y, prediction, pos_label=1, zero_division=0)),
        "minority_recall": float(recall_score(y, prediction, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "auprc": float(average_precision_score(y, probability)),
        "auroc": float(roc_auc_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "ece": ece(y, probability),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
        "test_predicted_positive_rate": float(prediction.mean()),
    }


def fit_with_training_threshold(train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str,
                                seed: int, threads: int = 1, classifiers=CLASSIFIERS):
    """Grouped 3-fold OOF threshold on the training set, refit on all of it, score the test set once."""
    x = train[features]; y = train[target].to_numpy(dtype=int)
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    test_x = test[features]; test_y = test[target].to_numpy(dtype=int)
    rows, arrays = [], {}
    for name in classifiers:
        oof = np.full(len(train), np.nan)
        for inner, (tr, va) in enumerate(splitter.split(x, y, groups)):
            model = make_model(name, seed + inner + 1, threads)
            model.fit(x.iloc[tr], y[tr])
            oof[va] = model.predict_proba(x.iloc[va])[:, 1]
        threshold, oof_f1, oof_ba, oof_rate = select_threshold(y, oof)
        model = make_model(name, seed, threads)
        model.fit(x, y)
        probability = model.predict_proba(test_x)[:, 1]
        rows.append({"classifier": name, "threshold": threshold, "training_oof_minority_f1": oof_f1,
                     "training_oof_balanced_accuracy": oof_ba, "training_predicted_positive_rate": oof_rate,
                     **test_metrics(test_y, probability, threshold)})
        arrays[name + "__probability"] = probability.astype(np.float32)
        arrays[name + "__prediction"] = (probability >= threshold).astype(np.uint8)
    return rows, arrays


def fit_augmented_with_real_threshold(train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str,
                                      seed: int, threads: int = 1, extra=None, balanced: bool = False):
    """Augmentation analysis: train on real rows plus extra rows, threshold from real-row OOF predictions.

    ``extra(real_fold)`` returns the rows added to a fitting set built from ``real_fold``
    (fixed synthetic rows ignore the argument; oversampling resamples it). The OOF folds
    are those of :func:`fit_with_training_threshold` on the same real training set, and
    the threshold rule is :func:`select_threshold` on real rows, so the prevalence window
    is the real training prevalence.
    """
    x = train[features]; y = train[target].to_numpy(dtype=int)
    groups = pd.util.hash_pandas_object(x, index=False).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    test_x = test[features]; test_y = test[target].to_numpy(dtype=int)
    folds = list(splitter.split(x, y, groups))

    def fitting_set(real_part: pd.DataFrame, inner: int) -> pd.DataFrame:
        added = extra(real_part, inner) if extra is not None else None
        return real_part if added is None or len(added) == 0 else pd.concat([real_part, added[features + [target]]],
                                                                             ignore_index=True)

    fitting = [fitting_set(train.iloc[tr], inner) for inner, (tr, _) in enumerate(folds)]
    full = fitting_set(train, -1)
    rows, arrays = [], {}
    for name in CLASSIFIERS:
        oof = np.full(len(train), np.nan)
        for inner, (_, va) in enumerate(folds):
            model = models(seed + inner + 1, threads, balanced)[name]
            model.fit(fitting[inner][features], fitting[inner][target].to_numpy(int))
            oof[va] = model.predict_proba(x.iloc[va])[:, 1]
        threshold, oof_f1, oof_ba, oof_rate = select_threshold(y, oof)
        model = models(seed, threads, balanced)[name]
        model.fit(full[features], full[target].to_numpy(int))
        probability = model.predict_proba(test_x)[:, 1]
        rows.append({"classifier": name, "threshold": threshold, "training_oof_minority_f1": oof_f1,
                     "training_oof_balanced_accuracy": oof_ba, "training_predicted_positive_rate": oof_rate,
                     "n_fit": len(full), "fit_positive_rate": float(full[target].mean()),
                     **test_metrics(test_y, probability, threshold)})
        arrays[name + "__probability"] = probability.astype(np.float32)
        arrays[name + "__prediction"] = (probability >= threshold).astype(np.uint8)
    return rows, arrays


def chance_references(y: np.ndarray) -> dict[str, float]:
    """Reference values for a test set with prevalence pi."""
    pi = float(np.mean(y))
    f1_all = 2 * pi / (1 + pi)
    return {"test_n": int(len(y)), "test_positives": int(np.sum(y)), "prevalence": pi,
            "chance_auprc": pi, "chance_auroc": 0.5, "chance_balanced_accuracy": 0.5,
            "all_positive_minority_f1": f1_all, "all_positive_macro_f1": f1_all / 2,
            "prevalence_matched_random_minority_f1": pi}
