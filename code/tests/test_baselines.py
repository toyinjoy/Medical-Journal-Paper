"""Unit tests for the comparator selectors (code/src/sepaware/baselines.py)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sepaware import baselines as b  # noqa: E402
from sepaware.selection import Geometry  # noqa: E402


def geometry(margin, confidence):
    margin = np.asarray(margin, float); confidence = np.asarray(confidence, float)
    return Geometry(np.zeros(len(margin)), margin, confidence, {0: np.array([]), 1: np.array([])})


def test_top_by_score_picks_highest_within_class_and_breaks_ties_by_pool_order():
    labels = np.array([0, 1, 0, 1, 0, 1, 1])
    score = np.array([0.1, 0.9, 0.5, 0.9, 0.5, 0.2, 0.95])
    out = b.top_by_score(score, labels, {0: 2, 1: 2})
    assert list(out[1].chosen) == [6, 1]          # 0.95, then the earlier of the two 0.9s
    assert list(out[0].chosen) == [2, 4]          # tie at 0.5 kept in pool order
    assert all(labels[out[c].chosen].tolist() == [c] * 2 for c in (0, 1))


def test_top_by_score_refuses_shortfall():
    with pytest.raises(RuntimeError):
        b.top_by_score(np.ones(3), np.array([0, 0, 1]), {0: 1, 1: 2})


def test_margin_and_confidence_use_their_own_component():
    labels = np.array([1, 1, 1, 0, 0])
    g = geometry(margin=[3, 2, 1, 5, 4], confidence=[0.1, 0.2, 0.9, 0.3, 0.8])
    assert list(b.margin_only(g, labels, {0: 1, 1: 1})[1].chosen) == [0]
    assert list(b.confidence_only(g, labels, {0: 1, 1: 1})[1].chosen) == [2]
    assert list(b.confidence_only(g, labels, {0: 1, 1: 1})[0].chosen) == [4]


def test_relabel_random_keeps_quotas_and_assigns_teacher_labels():
    labels = np.array([1, 1, 0, 0, 0, 0, 1, 0])
    # P(y=1|x) = conf for generated positives, 1 - conf for generated negatives
    conf = np.array([0.9, 0.2, 0.3, 0.9, 0.4, 0.8, 0.7, 0.95])
    p1 = np.where(labels == 1, conf, 1 - conf)    # [0.9, 0.2, 0.7, 0.1, 0.6, 0.2, 0.7, 0.05]
    out, info = b.relabel_random(geometry(np.zeros(8), conf), labels, {0: 3, 1: 2})
    assert list(out[1].chosen) == [0, 2]          # first two with p1 >= 0.5, pool order
    assert list(out[0].chosen) == [1, 3, 5]       # first three with p1 < 0.5
    assert out[0].label == 0 and out[1].label == 1
    assert out[1].shortfall == 0 and out[0].shortfall == 0
    assert info["labels_changed_pool"] == pytest.approx(np.mean((p1 >= 0.5).astype(int) != labels))


def test_relabel_random_fills_shortfall_from_closest_unused_candidates():
    labels = np.array([0, 0, 0, 0, 0, 1])
    conf = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.9])   # p1 = [0.1, 0.2, 0.3, 0.4, 0.45, 0.9]
    out, _ = b.relabel_random(geometry(np.zeros(6), conf), labels, {0: 2, 1: 3})
    assert list(out[0].chosen) == [0, 1]
    assert list(out[1].chosen) == [5, 4, 3]       # 1 qualifying + 2 highest-p1 unused negatives
    assert out[1].shortfall == 2
    assert not set(out[0].chosen) & set(out[1].chosen)


def test_hansen_no_hard_removes_hard_and_fills_by_quality():
    labels = np.array([1, 1, 1, 1, 0, 0, 0])
    quality = np.array([0.1, 0.5, 0.15, 0.9, 0.3, 0.05, 0.8])
    out = b.hansen_no_hard(quality, labels, {1: 3, 0: 2})
    assert list(out[1].chosen) == [1, 3, 2]       # non-hard in pool order, then best hard (0.15 > 0.1)
    assert out[1].shortfall == 1 and out[1].qualifying == 2
    assert list(out[0].chosen) == [4, 6] and out[0].shortfall == 0


def test_hansen_label_quality_is_out_of_fold_self_confidence():
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=(n, 3))
    labels = (x[:, 0] + 0.2 * rng.normal(size=n) > 0).astype(int)
    flipped = rng.choice(n, 30, replace=False)
    noisy = labels.copy(); noisy[flipped] = 1 - noisy[flipped]
    frame = pd.DataFrame(x, columns=["a", "b", "c"])
    q = b.hansen_label_quality(frame, noisy, ["a", "b", "c"], seed=1)
    assert q.shape == (n,) and np.all((q >= 0) & (q <= 1))
    # deterministic given the seed
    assert np.array_equal(q, b.hansen_label_quality(frame, noisy, ["a", "b", "c"], seed=1))
    # flipped (wrong) labels get much lower self-confidence than the rest
    assert np.median(q[flipped]) < 0.3 < np.median(np.delete(q, flipped))
