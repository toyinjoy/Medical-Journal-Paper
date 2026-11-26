"""Study context: tasks, partitions, preprocessing and seeds for the locked pipeline."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import data_root, load_manifest, repository_root, validate_source
from .data import load_task
from .selection import feature_groups

MANIFEST = repository_root() / "code" / "configs" / "experiment_manifest.yaml"
STAGES = {
    # stage: (training folds, test fold)
    "dev": ((2, 3, 4), 1),
    "locked": ((1, 2, 3, 4), 0),
}


ALL_FOLDS = (0, 1, 2, 3, 4)


def nested_stage(outer: int, inner: int | None = None) -> str:
    """Stage name for nested CV. Outer 0 is the locked split and its inner fold 1 the development split."""
    if inner is None:
        return "locked" if outer == 0 else f"outer{outer}"
    if outer == 0 and inner == 1:
        return "dev"
    return f"outer{outer}_inner{inner}"


def stage_folds(stage: str) -> tuple[tuple[int, ...], int]:
    """(training folds, test fold) for a named stage, including nested-CV stages."""
    if stage in STAGES:
        return STAGES[stage]
    if stage.startswith("outer"):
        parts = stage[5:].split("_inner")
        outer = int(parts[0])
        if len(parts) == 1:
            return tuple(f for f in ALL_FOLDS if f != outer), outer
        inner = int(parts[1])
        if inner == outer:
            raise ValueError(stage)
        return tuple(f for f in ALL_FOLDS if f not in (outer, inner)), inner
    raise KeyError(stage)


def stable_seed(base: int, *parts) -> int:
    value = "|".join(map(str, (base,) + parts)).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little") % (2**31 - 1)


def assign_partitions(frame: pd.DataFrame, features: list[str], target: str, seed: int) -> np.ndarray:
    """Five-way stratified group split on exact feature-profile groups; returns fold per row."""
    groups = feature_groups(frame, features)
    folds = np.full(len(frame), -1)
    splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    for fold, (_, test) in enumerate(splitter.split(frame, frame[target].to_numpy(int), groups)):
        folds[test] = fold
    return folds


def preprocess(train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str):
    """Training-median imputation applied to both partitions."""
    a = train[features + [target]].copy(); b = test[features + [target]].copy()
    for col in features:
        median = a[col].median()
        if not np.isfinite(median):
            median = 0
        a[col] = a[col].fillna(median); b[col] = b[col].fillna(median)
    return a.reset_index(drop=True), b.reset_index(drop=True)


@dataclass
class Split:
    task: str
    stage: str
    features: list[str]
    categorical: list[str]
    anchors: list[str]
    target: str
    train: pd.DataFrame
    test: pd.DataFrame
    train_groups: np.ndarray
    test_groups: np.ndarray
    train_ids: np.ndarray
    test_ids: np.ndarray


def load_split(task_key: str, stage: str, manifest: dict | None = None, root: Path | None = None) -> Split:
    manifest = manifest or load_manifest(MANIFEST)
    root = root or data_root()
    task = manifest["tasks"][task_key]
    validate_source(root / task["path"], task["sha1"])
    frame = load_task(task_key, task, root)
    features, target = task["features"], task["outcome"]
    seed = manifest["study"]["partition_seed_base"] + task["partition_index"]
    folds = assign_partitions(frame, features, target, seed)
    digest = hashlib.sha256(folds.astype(np.int8).tobytes()).hexdigest()
    if digest != task["partition_sha256"]:
        raise ValueError(f"Partition changed for {task_key}: {digest}")
    groups = feature_groups(frame, features)
    train_folds, test_fold = stage_folds(stage)
    train_ids = np.flatnonzero(np.isin(folds, train_folds)); test_ids = np.flatnonzero(folds == test_fold)
    train, test = preprocess(frame.iloc[train_ids], frame.iloc[test_ids], features, target)
    return Split(task_key, stage, features, task["categorical"], task["anchors"], target, train, test,
                 groups[train_ids], groups[test_ids], train_ids, test_ids)
