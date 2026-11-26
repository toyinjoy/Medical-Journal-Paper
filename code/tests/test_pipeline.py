import numpy as np
import pandas as pd

from sepaware.evaluation import chance_references, ece, select_threshold
from sepaware.generate import pool_sizes
from sepaware.selection import (Geometry, diversity, normalize01, pareto_order, repair, robust_unit, select)
from sepaware.statistics import group_bootstrap, holm, jaccard_overlap, mean_pair_difference, prediction_swap_test


def test_robust_unit_range_and_constant_input():
    assert np.allclose(robust_unit([2, 2, 2]), 0.5)
    v = robust_unit([0, 1, 2, 100])
    assert np.all((v >= 0) & (v <= 1)) and v[-1] == 1.0


def test_normalize01_clips_to_unit_interval():
    v = normalize01(np.arange(1000.0))
    assert v.min() == 0 and v.max() == 1


def test_pareto_order_ranks_nondominated_first_and_breaks_ties_stably():
    r = np.array([0.9, 0.1, 0.5, 0.5, 0.95])
    s = np.array([0.9, 0.1, 0.5, 0.5, 0.20])
    order = pareto_order(r, s)
    # 0 and 4 are non-dominated; 2 and 3 share a cell and keep index order; 1 is dominated by all
    assert set(order[:2]) == {0, 4}
    assert list(order[2:4]) == [2, 3] and order[-1] == 1


def test_pareto_order_three_objectives_counts_dominating_cells():
    r = np.array([0.5, 0.6, 0.6]); s = np.array([0.5, 0.6, 0.6]); a = np.array([0.5, 0.6, 0.1])
    order = pareto_order(r, s, a)
    assert order[0] == 1 and order[-1] in (0, 2)


def test_methods_and_legacy_pool_sizes():
    assert pool_sizes(3000, 200, 5, "methods") == {0: 15000, 1: 1000}
    assert pool_sizes(3000, 200, 5, "legacy") == {0: 15000, 1: 14000}


def test_repair_reaches_floor_or_falls_back_to_standard():
    rng = np.random.default_rng(0)
    pool = pd.DataFrame({"x": np.r_[np.zeros(50), rng.normal(size=50)]})
    order = np.arange(100)            # the 50 identical rows rank first -> zero diversity
    standard = np.arange(50, 100)
    out = repair(order, standard, 20, pool, np.array([1.0]), ["x"], 1, enabled=True)
    assert out.repair_fraction > 0 and out.diversity >= 0.8 * out.standard_diversity
    assert len(np.unique(out.chosen)) == 20
    off = repair(order, standard, 20, pool, np.array([1.0]), ["x"], 1, enabled=False)
    assert off.repair_fraction == 0 and np.array_equal(off.chosen, order[:20])


def test_select_respects_quotas_and_standard_is_prefix():
    rng = np.random.default_rng(1)
    n = 200
    pool = pd.DataFrame({"x": rng.normal(size=n), "y": np.r_[np.zeros(150, int), np.ones(50, int)]})
    geo = Geometry(rng.random(n), rng.normal(size=n), rng.random(n), {})
    a01 = rng.random(n); labels = pool.y.to_numpy()
    for variant in ("standard", "sepaware", "pareto_rs", "weighted_rsa", "realism_only", "separability_only", "anchor_only"):
        out = select(variant, pool, labels, {0: 30, 1: 10}, geo, a01, np.array([1.0]), ["x"], 3)
        assert len(out[0].chosen) == 30 and len(out[1].chosen) == 10
        assert np.all(labels[out[1].chosen] == 1)
        assert np.array_equal(out[1].standard, np.flatnonzero(labels == 1)[:10])


def test_threshold_policy_respects_rate_window():
    rng = np.random.default_rng(2)
    y = (rng.random(500) < 0.1).astype(int)
    p = np.clip(0.1 + 0.3 * y + rng.normal(0, 0.1, 500), 0, 1)
    threshold, _, _, rate = select_threshold(y, p)
    assert 0.05 <= rate <= 0.2 and 0 < threshold < 1


def test_chance_references_and_ece():
    ref = chance_references(np.array([1, 0, 0, 0]))
    assert ref["prevalence"] == 0.25 and np.isclose(ref["all_positive_minority_f1"], 0.4)
    assert ece(np.array([0, 1]), np.array([0.0, 1.0])) == 0


def test_swap_test_identical_predictions_gives_p_one_and_bootstrap_zero():
    rng = np.random.default_rng(3)
    y = (rng.random(300) < 0.2).astype(int)
    preds = [(rng.random(300) < 0.3).astype(int) for _ in range(3)]
    obs, p = prediction_swap_test(y, preds, preds, permutations=200, seed=0)
    assert obs == 0 and p == 1.0
    lo, hi = group_bootstrap(y, preds, preds, np.arange(300), replicates=100, seed=0)
    assert lo == hi == 0


def test_swap_test_detects_a_clear_improvement():
    rng = np.random.default_rng(4)
    y = (rng.random(400) < 0.2).astype(int)
    bad = [(rng.random(400) < 0.2).astype(int) for _ in range(3)]
    good = [np.where(rng.random(400) < 0.8, y, b) for b in bad]
    obs, p = prediction_swap_test(y, bad, good, permutations=500, seed=0)
    assert obs > 0.3 and p < 0.01
    assert np.isclose(obs, mean_pair_difference(y, bad, good))


def test_holm_and_jaccard_expectation():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    j = jaccard_overlap(np.arange(10), np.arange(5, 15), pool_size=50)
    assert j["shared"] == 5 and np.isclose(j["expected_shared"], 2.0)
    assert np.isclose(j["expected_jaccard"], 2 / 18)


def test_nested_stage_folds():
    from sepaware.study import ALL_FOLDS, nested_stage, stage_folds
    assert stage_folds(nested_stage(0)) == ((1, 2, 3, 4), 0)
    assert stage_folds(nested_stage(0, 1)) == ((2, 3, 4), 1)
    assert stage_folds(nested_stage(3, 1)) == ((0, 2, 4), 1)
    for k in ALL_FOLDS:
        tested = {stage_folds(nested_stage(k, j))[1] for j in ALL_FOLDS if j != k}
        assert tested == set(ALL_FOLDS) - {k}


def test_minority_only_keeps_standard_majority():
    import numpy as np
    import pandas as pd
    from sepaware.selection import Geometry, select
    rng = np.random.default_rng(0)
    pool = pd.DataFrame({"a": rng.normal(size=60), "b": rng.normal(size=60), "y": [0] * 40 + [1] * 20})
    labels = pool["y"].to_numpy()
    geo = Geometry(rng.random(60), rng.random(60), rng.random(60), {})
    a01 = rng.random(60); scale = np.ones(2)
    std = select("standard", pool, labels, {0: 8, 1: 4}, geo, a01, scale, ["a", "b"], 1)
    mino = select("separability_minority", pool, labels, {0: 8, 1: 4}, geo, a01, scale, ["a", "b"], 1)
    full = select("separability_only", pool, labels, {0: 8, 1: 4}, geo, a01, scale, ["a", "b"], 1)
    assert np.array_equal(mino[0].chosen, std[0].chosen)
    assert np.array_equal(mino[1].chosen, full[1].chosen)
