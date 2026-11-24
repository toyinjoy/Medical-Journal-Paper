"""Generate stage: CTGAN fitted inside the training partition and class-conditional pools."""
from __future__ import annotations

import gc
import random
import time
import warnings

import numpy as np
import pandas as pd


def seed_all(seed: int) -> None:
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def pool_sizes(n0: int, n1: int, multiplier: int, sizing: str) -> dict[int, int]:
    """Rows to sample per class.

    ``methods``: multiplier x the class quota (Methods: "five times larger than the
    required synthetic quota").
    ``legacy``: the sizing used by the 2026-10-19 locked run, where the minority
    pool was multiplier x max(n1, n0 - n1) because the pool was shared with the
    augmentation pipeline. The methods pool is always a per-class prefix of the
    legacy pool, so both can be evaluated from one sample.
    """
    if sizing == "methods":
        return {0: multiplier * n0, 1: multiplier * n1}
    if sizing == "legacy":
        return {0: multiplier * n0, 1: multiplier * max(n1, n0 - n1)}
    raise ValueError(sizing)


def generate_pool(train: pd.DataFrame, features: list[str], target: str, seed: int, epochs: int,
                  multiplier: int = 5, sizing: str = "legacy") -> tuple[pd.DataFrame, dict]:
    """Fit CTGAN on the real training partition and sample a shuffled class-conditional pool.

    SDV 1.17.2 has no native conditional sampling for CTGAN, so
    ``sample_from_conditions`` uses rejection sampling: unconditional rows are
    drawn and those whose generated label equals the requested class are kept.
    Numerical values are clipped to the training range; binary fields are
    rounded to {0, 1}. Each class is shuffled with a fixed permutation so any
    prefix is a random subsample (Standard CTGAN = first quota rows).
    """
    from sdv.metadata import SingleTableMetadata
    from sdv.sampling import Condition
    from sdv.single_table import CTGANSynthesizer

    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="sdv")
    seed_all(seed)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(train)
    metadata.update_column(column_name=target, sdtype="categorical")
    for col in features:
        if train[col].nunique() <= 10 and np.allclose(train[col], train[col].round()):
            metadata.update_column(column_name=col, sdtype="categorical")
    started = time.time()
    model = CTGANSynthesizer(metadata, epochs=epochs, verbose=False, cuda=False)
    model.fit(train)
    fit_seconds = time.time() - started
    model._set_random_state(seed)
    started = time.time()
    pieces = []
    for label, rows in pool_sizes(n0, n1, multiplier, sizing).items():
        raw = model.sample_from_conditions([Condition({target: label}, num_rows=rows)],
                                           max_tries_per_batch=500, batch_size=10000)
        raw[target] = label
        for col in features:
            raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(train[col].median())
            if set(train[col].unique()).issubset({0, 1}):
                raw[col] = raw[col].round().clip(0, 1)
            else:
                raw[col] = raw[col].clip(train[col].min(), train[col].max())
        raw = raw.iloc[np.random.default_rng(seed + label + 17).permutation(len(raw))]
        pieces.append(raw[features + [target]])
    pool = pd.concat(pieces, ignore_index=True)
    info = {"epochs": epochs, "generator_seed": seed, "fit_seconds": fit_seconds,
            "sample_seconds": time.time() - started, "pool_n0": int((pool[target] == 0).sum()),
            "pool_n1": int((pool[target] == 1).sum()), "quota_n0": n0, "quota_n1": n1, "sizing": sizing}
    del model; gc.collect()
    return pool, info


def methods_prefix(pool: pd.DataFrame, target: str, n0: int, n1: int, multiplier: int = 5) -> np.ndarray:
    """Row indices of the methods-sized pool (per-class prefix of the shuffled legacy pool)."""
    y = pool[target].to_numpy(dtype=int)
    return np.concatenate([np.flatnonzero(y == 0)[: multiplier * n0], np.flatnonzero(y == 1)[: multiplier * n1]])
