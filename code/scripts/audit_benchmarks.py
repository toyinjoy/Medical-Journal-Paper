#!/usr/bin/env python3
"""Review items 12 and 13: absolute scores, chance / all-positive / real-data benchmarks and gap recovery.

For each design (locked fold 0 at 30 epochs; nested CV with the five outer folds pooled; BRFSS with the five
folds pooled) and task, this script reports from the saved per-record predictions:

- test prevalence pi and the three baselines: all-positive minority F1 = 2 pi / (1 + pi), random-classifier
  minority F1 = pi (population F1 of labelling a random fraction pi positive), random-ranking AUPRC = pi;
  the macro-F1 counterparts (all positive: pi / (1 + pi); random at rate pi: 0.5);
- absolute minority F1, macro-F1 and AUPRC (mean of nine models: 3 seeds x 3 classifiers) for Standard CTGAN,
  frozen SepAware and TRTR (same classifiers and training-only threshold rule fitted to the real training rows);
- raw ratios x / TRTR and gap recovery (x - baseline) / (TRTR - baseline), with numerator and denominator,
  for minority F1 against pi and against the all-positive F1, and for AUPRC against pi;
- feature-profile-group bootstrap 95% CIs (5,000 replicates, all 27 models evaluated on the same resample,
  baselines recomputed from the resampled prevalence) for every quantity;
- stability criterion: a gap recovery is reported only if the lower 2.5% bootstrap bound of its denominator
  (TRTR - baseline) is above 0; otherwise "not estimable";
- SepAware - TRTR differences in minority F1, macro-F1 and AUPRC with group-bootstrap CIs, record- and
  group-level paired swap tests and Holm adjustment across tasks within design x metric x test.

All inference conditions on the fitted models. Saved predictions are read only. BRFSS TRTR predictions were
not saved by analyze_brfss.py (one classifier seed, in memory); they are refitted here for seeds 0-2 with the
same seed derivation and cached under results/rebuild/audit/_cache/brfss_trtr/.

Outputs (results/rebuild/audit/): benchmarks_locked.csv, benchmarks_nested.csv, benchmarks_brfss.csv,
benchmarks_gap_recovery.csv, benchmarks_sepaware_vs_trtr.csv, benchmarks_brfss_trtr_check.csv
"""
from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.statistics import _counts, _f1, group_bootstrap, holm, prediction_swap_test  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
PRED = ROOT / "results" / "rebuild" / "_predictions"
BRFSS_PRED = ROOT / "results" / "brfss" / "_predictions" / "nested"
CACHE = OUT / "_cache" / "brfss_trtr"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
BRFSS_TASKS = ["brfss_obesity", "brfss_smoking"]
STAGES = ["locked", "outer1", "outer2", "outer3", "outer4"]
SEEDS = (0, 1, 2)
REPLICATES, PERMUTATIONS = 5000, 10000
DESIGN_TASKS = {"locked": TASKS, "nested": TASKS, "brfss": BRFSS_TASKS}


# --------------------------------------------------------------------------- loading

def _stack(files, key):
    return np.concatenate([f[key] for f in files])


def load_design(design: str, task: str, with_trtr: bool = True) -> dict:
    """{'y', 'groups', 'pred': {method: [9 arrays]}, 'prob': {method: [9 arrays]}} in (seed, classifier) order."""
    pred = {m: [] for m in ("standard", "sepaware", "trtr")}; prob = {m: [] for m in pred}
    y = groups = None
    if design == "nested":
        pred["selected"] = []; prob["selected"] = []
        chosen = json.loads((ROOT / "results" / "rebuild" / "nested" / "nested_decision.json").read_text())["selected_by_outer_fold"]
    for s in SEEDS:
        if design == "locked":
            syn = [np.load(PRED / "locked" / task / f"e30_s{s}.npz")]
            real = [np.load(PRED / "locked" / task / f"trtr_s{s}.npz")] if with_trtr else []
            prefix = {"standard": "methods__standard", "sepaware": "methods__sepaware"}
        elif design == "nested":
            syn = [np.load(PRED / "nested" / task / f"{st}_s{s}.npz") for st in STAGES]
            real = [np.load(PRED / "trtr_outer" / task / f"{st}_s{s}.npz") for st in STAGES] if with_trtr else []
            prefix = {"standard": "standard", "sepaware": "sepaware"}
        else:
            syn = [np.load(BRFSS_PRED / task / f"{st}_s{s}.npz") for st in STAGES]
            real = [brfss_trtr(task, st, s) for st in STAGES] if with_trtr else []
            prefix = {"standard": "standard", "sepaware": "sepaware"}
        yy = _stack(syn, "y_test").astype(int); gg = _stack(syn, "test_groups")
        assert not real or np.array_equal(yy, _stack(real, "y_test").astype(int)), f"{design} {task}: TRTR rows misaligned"
        if y is None:
            y, groups = yy, gg
        assert np.array_equal(y, yy)
        for c in CLASSIFIERS:
            for m, p in prefix.items():
                pred[m].append(_stack(syn, f"{p}__{c}__prediction").astype(int))
                prob[m].append(_stack(syn, f"{p}__{c}__probability").astype(float))
            if real:
                pred["trtr"].append(_stack(real, f"{c}__prediction").astype(int))
                prob["trtr"].append(_stack(real, f"{c}__probability").astype(float))
            if design == "nested":
                ks = [str(k) for k in range(5)]
                pred["selected"].append(np.concatenate([f[f"{chosen[k]}__{c}__prediction"] for f, k in zip(syn, ks)]).astype(int))
                prob["selected"].append(np.concatenate([f[f"{chosen[k]}__{c}__probability"] for f, k in zip(syn, ks)]).astype(float))
    return {"y": y, "groups": groups, "pred": pred, "prob": prob}


def brfss_trtr(task: str, stage: str, seed: int):
    """Train-on-real predictions for one BRFSS fold and classifier seed (refitted once, then cached)."""
    path = CACHE / task / f"{stage}_s{seed}.npz"
    if not path.exists():
        from sepaware.config import load_manifest
        from sepaware.evaluation import fit_with_training_threshold
        from sepaware.study import MANIFEST, load_split, stable_seed
        manifest = load_manifest(MANIFEST)
        split = load_split(task, stage, manifest)
        cseed = stable_seed(manifest["study"]["seed_base"], task, stage, "classifier", seed)
        _, arrays = fit_with_training_threshold(split.train, split.test, split.features, split.target, cseed, 4)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".partial.npz")
        np.savez_compressed(tmp, y_test=split.test[split.target].to_numpy(np.int8), **arrays)
        os.replace(tmp, path)
    return np.load(path)


# --------------------------------------------------------------------------- metrics

def ap_weighted(score: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Average precision (sklearn definition, ties grouped) for one score vector under many weight vectors."""
    order = np.argsort(-score, kind="stable")
    s = score[order]; yy = y[order].astype(float); w = weights[:, order]
    ends = np.r_[np.nonzero(s[:-1] != s[1:])[0], len(s) - 1]
    tp = np.cumsum(w * yy, axis=1)[:, ends]; fp = np.cumsum(w * (1 - yy), axis=1)[:, ends]
    denom = tp + fp
    precision = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    step = np.diff(tp, axis=1, prepend=0.0)
    return (step * precision).sum(axis=1) / np.maximum(tp[:, -1], 1e-12)


def ap_rows(scores: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Average precision of each row of ``scores`` (rows x n) against one label vector, ties grouped."""
    order = np.argsort(-scores, axis=1, kind="stable")
    s = np.take_along_axis(scores, order, axis=1); yy = y[order].astype(float)
    tp = np.cumsum(yy, axis=1); precision = tp / np.arange(1, scores.shape[1] + 1)
    end = np.ones_like(s, dtype=bool); end[:, :-1] = s[:, :-1] != s[:, 1:]
    last = np.maximum.accumulate(np.where(end, tp, 0.0), axis=1)
    prev = np.zeros_like(last); prev[:, 1:] = last[:, :-1]
    return (end * (tp - prev) * precision).sum(axis=1) / y.sum()


def f1_weighted(prediction, y, weights):
    """(minority F1, macro-F1) under each weight vector."""
    tp, fp, fn, tn = _counts(weights, np.asarray(prediction, float), np.asarray(y, float))
    pos = _f1(tp, fp, fn); neg = _f1(tn, fn, fp)
    return pos, (pos + neg) / 2


def group_weights(groups, replicates, seed, chunk=250):
    """Yield (chunk x n) bootstrap count weights from resampling feature-profile groups with replacement."""
    _, unit = np.unique(groups, return_inverse=True); n_units = unit.max() + 1
    rng = np.random.default_rng(seed); done = 0
    while done < replicates:
        size = min(chunk, replicates - done)
        draws = rng.integers(0, n_units, size=(size, n_units))
        counts = np.zeros((size, n_units))
        np.add.at(counts, (np.repeat(np.arange(size), n_units), draws.ravel()), 1)
        yield counts[:, unit]
        done += size


def method_metrics(d: dict, methods, weights) -> dict:
    """{(method, metric): (replicates,) mean over the nine models} plus prevalence."""
    y = d["y"].astype(float); out = {}
    for m in methods:
        mi, ma, ap = [], [], []
        for p, q in zip(d["pred"][m], d["prob"][m]):
            a, b = f1_weighted(p, y, weights); mi.append(a); ma.append(b); ap.append(ap_weighted(q, y, weights))
        out[(m, "minority_f1")] = np.mean(mi, axis=0); out[(m, "macro_f1")] = np.mean(ma, axis=0)
        out[(m, "auprc")] = np.mean(ap, axis=0)
    out["pi"] = (weights @ y) / weights.sum(axis=1)
    return out


def derived(v: dict, methods) -> dict:
    """Baselines, ratios, gap recovery numerators/denominators from metric arrays (point or replicate)."""
    pi = v["pi"]; r = {"prevalence": pi, "all_positive_f1": 2 * pi / (1 + pi), "random_f1": pi, "chance_auprc": pi,
                       "all_positive_macro_f1": pi / (1 + pi), "random_macro_f1": 0.5 + 0 * pi}
    for m in methods:
        for metric in ("minority_f1", "macro_f1", "auprc"):
            r[f"{m}_{metric}"] = v[(m, metric)]
    base = {"f1_vs_random": ("minority_f1", r["random_f1"]), "f1_vs_all_positive": ("minority_f1", r["all_positive_f1"]),
            "auprc_vs_random": ("auprc", r["chance_auprc"])}
    for key, (metric, b) in base.items():
        r[f"denominator_{key}"] = v[("trtr", metric)] - b
        for m in methods:
            if m == "trtr":
                continue
            r[f"numerator_{key}_{m}"] = v[(m, metric)] - b
            r[f"gap_{key}_{m}"] = (v[(m, metric)] - b) / (v[("trtr", metric)] - b)
    for m in methods:
        if m == "trtr":
            continue
        for metric in ("minority_f1", "macro_f1", "auprc"):
            r[f"ratio_{metric}_{m}"] = v[(m, metric)] / v[("trtr", metric)]
        r[f"diff_vs_trtr_minority_f1_{m}"] = v[(m, "minority_f1")] - v[("trtr", "minority_f1")]
        r[f"diff_vs_trtr_macro_f1_{m}"] = v[(m, "macro_f1")] - v[("trtr", "macro_f1")]
        r[f"diff_vs_trtr_auprc_{m}"] = v[(m, "auprc")] - v[("trtr", "auprc")]
    return r


def bootstrap(d: dict, methods, seed: int) -> pd.DataFrame:
    reps = [pd.DataFrame(derived(method_metrics(d, methods, w), methods)) for w in group_weights(d["groups"], REPLICATES, seed)]
    return pd.concat(reps, ignore_index=True)


def point(d: dict, methods) -> dict:
    """Point estimates with sklearn (cross-checks the weighted implementation)."""
    y = d["y"]; v = {}
    for m in methods:
        v[(m, "minority_f1")] = np.mean([f1_score(y, p, zero_division=0) for p in d["pred"][m]])
        v[(m, "macro_f1")] = np.mean([f1_score(y, p, average="macro", zero_division=0) for p in d["pred"][m]])
        v[(m, "auprc")] = np.mean([average_precision_score(y, q) for q in d["prob"][m]])
    v["pi"] = y.mean()
    check = method_metrics(d, methods, np.ones((1, len(y))))
    for k in v:
        assert abs(float(np.ravel(check[k])[0]) - v[k]) < 1e-9, (k, check[k], v[k])
    return derived(v, methods)


# --------------------------------------------------------------------------- SepAware - TRTR tests

def ap_swap_test(y, first: list, second: list, groups=None, permutations=PERMUTATIONS, seed=0, chunk=200,
                 rank: bool = True):
    """Two-sided paired swap test of the mean AUPRC difference (first - second) over model pairs.

    Scores of the two methods are swapped with probability 1/2 per record (or per feature-profile group),
    jointly for all pairs. Returns (observed, p with +1 correction).

    With ``rank`` (default) each model's probabilities are first replaced by within-model rank percentiles
    (average ranks / n). This leaves every model's AUPRC unchanged but puts the two models of a pair on a common
    scale, so that a swapped record keeps its position relative to the other model's records. Swapping raw
    probabilities of differently calibrated models (e.g. SepAware's inflated risks against TRTR) mixes scales,
    inflates the permutation variance and makes the test conservative; rank=False reproduces that variant.

    Implementation: the 2n scores of a pair are sorted once; a permuted score vector is a selection of n of them,
    so its precision-recall steps follow from cumulative sums over the presorted list (ties are grouped by the
    blocks of equal values of the full list, which contain the tie blocks of every selection). Identical to
    sklearn's average_precision_score on the permuted vectors (checked by ap_swap_test_reference).
    """
    y = np.asarray(y, int); n = len(y); positives = y.sum()
    observed = float(np.mean([average_precision_score(y, a) - average_precision_score(y, b) for a, b in zip(first, second)]))
    if groups is None:
        unit = np.arange(n); n_units = n
    else:
        _, unit = np.unique(groups, return_inverse=True); n_units = unit.max() + 1
    prepared = []
    for a, b in zip(first, second):
        if rank:
            a = rankdata(a) / n; b = rankdata(b) / n
        vals = np.r_[np.asarray(a, float), np.asarray(b, float)]
        order = np.argsort(-vals, kind="stable"); sv = vals[order]
        ends = np.r_[np.nonzero(sv[:-1] != sv[1:])[0], 2 * n - 1]
        prepared.append((np.r_[y, y][order].astype(float), unit[order % n], order >= n, ends))

    def ap_sel(sel, ys, ends):
        tp = np.cumsum(sel * ys, axis=1)[:, ends]; cnt = np.cumsum(sel, axis=1)[:, ends]
        return (np.diff(tp, axis=1, prepend=0.0) * tp / np.maximum(cnt, 1)).sum(axis=1) / positives

    rng = np.random.default_rng(seed); exceed = 0; done = 0
    while done < permutations:
        size = min(chunk, permutations - done)
        swap = rng.integers(0, 2, size=(size, n_units)).astype(bool)
        stat = np.zeros(size)
        for ys, src_unit, from_b, ends in prepared:
            sw = swap[:, src_unit]
            sel_first = np.where(from_b, sw, ~sw).astype(float)   # first method's vector takes b where swapped
            stat += ap_sel(sel_first, ys, ends) - ap_sel(1.0 - sel_first, ys, ends)
        stat /= len(prepared)
        exceed += int(np.sum(np.abs(stat) >= abs(observed) - 1e-12)); done += size
    return observed, (1 + exceed) / (permutations + 1)


def ap_swap_test_reference(y, first: list, second: list, groups=None, permutations=PERMUTATIONS, seed=0, chunk=200):
    """Direct (re-sorting) version of ap_swap_test; same random draws, used only to verify it."""
    y = np.asarray(y, int); n = len(y)
    observed = float(np.mean([average_precision_score(y, a) - average_precision_score(y, b) for a, b in zip(first, second)]))
    if groups is None:
        unit = np.arange(n); n_units = n
    else:
        _, unit = np.unique(groups, return_inverse=True); n_units = unit.max() + 1
    rng = np.random.default_rng(seed); exceed = 0; done = 0
    A = [np.asarray(a, float) for a in first]; B = [np.asarray(b, float) for b in second]
    while done < permutations:
        size = min(chunk, permutations - done)
        swap = rng.integers(0, 2, size=(size, n_units)).astype(bool)[:, unit]
        stat = np.zeros(size)
        for a, b in zip(A, B):
            stat += ap_rows(np.where(swap, b, a), y) - ap_rows(np.where(swap, a, b), y)
        stat /= len(A)
        exceed += int(np.sum(np.abs(stat) >= abs(observed) - 1e-12)); done += size
    return observed, (1 + exceed) / (permutations + 1)


def sepaware_vs_trtr(design: str, t_index: int, task: str, d: dict, boot: pd.DataFrame) -> list[dict]:
    y, g = d["y"], d["groups"]; sep = d["pred"]["sepaware"]; real = d["pred"]["trtr"]
    rows = []
    for metric in ("minority_f1", "macro_f1", "auprc"):
        if design == "nested":  # seeds of analyze_cutoff.py / analyze_cutoff_tests.py, so published values reproduce
            s_swap = 20261127 + t_index if metric == "minority_f1" else 20261128 + 1000 * t_index + 111
            s_boot = 20261127 + t_index if metric == "minority_f1" else 20261227 + t_index
        else:
            s_swap = s_boot = 20261210 + 100 * list(DESIGN_TASKS).index(design) + 10 * t_index + ("minority_f1", "macro_f1", "auprc").index(metric)
        if metric == "auprc":
            diff, p_rec = ap_swap_test(y, d["prob"]["sepaware"], d["prob"]["trtr"], seed=s_swap)
            _, p_grp = ap_swap_test(y, d["prob"]["sepaware"], d["prob"]["trtr"], groups=g, seed=s_swap + 1)
            lo, hi = np.quantile(boot["diff_vs_trtr_auprc_sepaware"], [0.025, 0.975])
            per = [average_precision_score(y, a) - average_precision_score(y, b) for a, b in zip(d["prob"]["sepaware"], d["prob"]["trtr"])]
        else:
            m = "minority" if metric == "minority_f1" else "macro"
            diff, p_rec = prediction_swap_test(y, real, sep, permutations=PERMUTATIONS, seed=s_swap, metric=m)
            _, p_grp = prediction_swap_test(y, real, sep, permutations=PERMUTATIONS, seed=s_swap + 1, groups=g, metric=m)
            lo, hi = group_bootstrap(y, real, sep, g, replicates=REPLICATES, seed=s_boot, metric=m)
            kw = dict(pos_label=1) if m == "minority" else dict(average="macro")
            per = [f1_score(y, a, zero_division=0, **kw) - f1_score(y, b, zero_division=0, **kw) for a, b in zip(sep, real)]
        per = np.asarray(per)
        rows.append({"design": design, "task": task, "metric": metric, "n_test": len(y), "n_positive": int(y.sum()),
                     "sepaware": float(boot_point_cache[(design, task)][f"sepaware_{metric}"]),
                     "trtr": float(boot_point_cache[(design, task)][f"trtr_{metric}"]),
                     "difference": diff, "ci_low": lo, "ci_high": hi, "p_record_swap": p_rec, "p_group_swap": p_grp,
                     "wins": int((per > 0).sum()), "losses": int((per < 0).sum()),
                     "swap_seed": s_swap, "bootstrap_seed": s_boot if metric != "auprc" else "shared benchmark bootstrap"})
    return rows


boot_point_cache: dict = {}


# --------------------------------------------------------------------------- main

def fmt_gap(est, lo, hi, stable):
    return f"{est:.1%} ({lo:.1%}, {hi:.1%})" if stable else "not estimable"


def run_design(design: str) -> None:
    """Master table for one design; gap-recovery, test and check rows go to _cache/ for combine()."""
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "_cache").mkdir(exist_ok=True)
    gap_rows, test_rows, check_rows = [], [], []
    d_index = list(DESIGN_TASKS).index(design)
    for tasks in [DESIGN_TASKS[design]]:
        master = []
        for t_index, task in enumerate(tasks):
            d = load_design(design, task)
            methods = ["standard", "sepaware", "trtr"]
            pt = point(d, methods)
            boot_point_cache[(design, task)] = pt
            bs = bootstrap(d, methods, seed=20261210 + 1000 * d_index + t_index)
            ci = lambda k: tuple(np.quantile(bs[k].to_numpy(), [0.025, 0.975]))  # noqa: E731
            row = {"design": design, "task": task, "n_test": len(d["y"]), "n_positive": int(d["y"].sum()),
                   "n_groups": len(np.unique(d["groups"])), "prevalence": pt["prevalence"],
                   "all_positive_minority_f1": pt["all_positive_f1"], "random_classifier_minority_f1": pt["random_f1"],
                   "chance_auprc": pt["chance_auprc"], "all_positive_macro_f1": pt["all_positive_macro_f1"],
                   "random_classifier_macro_f1": 0.5}
            for metric in ("minority_f1", "macro_f1", "auprc"):
                for m in methods:
                    row[f"{m}_{metric}"] = pt[f"{m}_{metric}"]
                    row[f"{m}_{metric}_ci_low"], row[f"{m}_{metric}_ci_high"] = ci(f"{m}_{metric}")
                for m in ("standard", "sepaware"):
                    row[f"ratio_{metric}_{m}_over_trtr"] = pt[f"ratio_{metric}_{m}"]
                    row[f"ratio_{metric}_{m}_ci_low"], row[f"ratio_{metric}_{m}_ci_high"] = ci(f"ratio_{metric}_{m}")
            for key, label in (("f1_vs_random", "minority F1, baseline pi"),
                               ("f1_vs_all_positive", "minority F1, baseline 2pi/(1+pi)"),
                               ("auprc_vs_random", "AUPRC, baseline pi")):
                dlo, dhi = ci(f"denominator_{key}")
                stable = bool(dlo > 0)
                share_nonpos = float(np.mean(bs[f"denominator_{key}"] <= 0))
                row[f"denominator_{key}"] = pt[f"denominator_{key}"]
                row[f"denominator_{key}_ci_low"], row[f"denominator_{key}_ci_high"] = dlo, dhi
                row[f"stable_{key}"] = stable
                for m in ("standard", "sepaware"):
                    lo, hi = ci(f"gap_{key}_{m}")
                    row[f"gap_{key}_{m}"] = pt[f"gap_{key}_{m}"]
                    row[f"gap_{key}_{m}_ci_low"], row[f"gap_{key}_{m}_ci_high"] = lo, hi
                    row[f"gap_{key}_{m}_reported"] = fmt_gap(pt[f"gap_{key}_{m}"], lo, hi, stable)
                    nlo, nhi = ci(f"numerator_{key}_{m}")
                    gap_rows.append({"design": design, "task": task, "method": m, "metric_baseline": label, "key": key,
                                     "baseline": pt["prevalence"] if key != "f1_vs_all_positive" else pt["all_positive_f1"],
                                     "trtr": pt["trtr_" + ("auprc" if key.startswith("auprc") else "minority_f1")],
                                     "score": pt[f"{m}_" + ("auprc" if key.startswith("auprc") else "minority_f1")],
                                     "numerator": pt[f"numerator_{key}_{m}"], "numerator_ci_low": nlo, "numerator_ci_high": nhi,
                                     "denominator": pt[f"denominator_{key}"], "denominator_ci_low": dlo, "denominator_ci_high": dhi,
                                     "share_replicates_denominator_le_0": share_nonpos,
                                     "gap_recovery": pt[f"gap_{key}_{m}"], "gap_ci_low": lo, "gap_ci_high": hi,
                                     "stable": stable, "reported": fmt_gap(pt[f"gap_{key}_{m}"], lo, hi, stable)})
            master.append(row)
            print(f"[benchmarks] {design} {task}: done bootstrap", flush=True)
            test_rows += sepaware_vs_trtr(design, t_index, task, d, bs)
            print(f"[benchmarks] {design} {task}: done SepAware-TRTR tests", flush=True)
            if design == "brfss":
                ref = pd.read_csv(ROOT / "results" / "brfss" / "brfss_references.csv").set_index("task").loc[task]
                y = d["y"]; s0 = slice(0, len(CLASSIFIERS))
                check_rows.append({"task": task,
                                   "seed0_trtr_minority_f1": np.mean([f1_score(y, p) for p in d["pred"]["trtr"][s0]]),
                                   "published_trtr_minority_f1": ref.trtr_minority_f1,
                                   "seed0_trtr_auprc": np.mean([average_precision_score(y, q) for q in d["prob"]["trtr"][s0]]),
                                   "published_trtr_auprc": ref.trtr_auprc,
                                   "three_seed_trtr_minority_f1": pt["trtr_minority_f1"], "three_seed_trtr_auprc": pt["trtr_auprc"]})
        pd.DataFrame(master).to_csv(OUT / f"benchmarks_{design}.csv", index=False)
    pd.DataFrame(test_rows).to_csv(OUT / "_cache" / f"benchmarks_tests_{design}.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(OUT / "_cache" / f"benchmarks_gap_{design}.csv", index=False)
    if check_rows:
        pd.DataFrame(check_rows).to_csv(OUT / "benchmarks_brfss_trtr_check.csv", index=False)


def redo_auprc_swap(design: str, kind: str) -> None:
    """Recompute the AUPRC swap p-values of a cached result file with rank-percentile scores (same seeds).

    The raw-probability p-values are kept as p_record_swap_raw_scale / p_group_swap_raw_scale.
    kind: 'benchmarks' (SepAware - TRTR, _cache/benchmarks_tests_<design>.csv) or 'inference'
    (SepAware - Standard, _cache/inference_<design>*.csv).
    """
    files = ([OUT / "_cache" / f"benchmarks_tests_{design}.csv"] if kind == "benchmarks"
             else sorted((OUT / "_cache").glob(f"inference_{design}*.csv")))
    for path in files:
        t = pd.read_csv(path)
        if "auprc_swap_scale" in t.columns and (t.loc[t.metric == "auprc", "auprc_swap_scale"] == "rank").all():
            continue
        t["auprc_swap_scale"] = np.where(t.metric == "auprc", "rank", "")
        for col in ("p_record_swap_raw_scale", "p_group_swap_raw_scale"):
            if col not in t.columns:
                t[col] = np.nan
        for task in t.task.unique():
            d = load_design(design, task, with_trtr=(kind == "benchmarks"))
            for i in t.index[(t.task == task) & (t.metric == "auprc")]:
                if kind == "benchmarks":
                    first, second, seed = d["prob"]["sepaware"], d["prob"]["trtr"], int(t.at[i, "swap_seed"])
                else:
                    a, b = t.at[i, "comparison"].split("_vs_")
                    first, second, seed = d["prob"][a], d["prob"][b], int(t.at[i, "seed"])
                t.at[i, "p_record_swap_raw_scale"] = t.at[i, "p_record_swap"]
                t.at[i, "p_group_swap_raw_scale"] = t.at[i, "p_group_swap"]
                _, t.at[i, "p_record_swap"] = ap_swap_test(d["y"], first, second, seed=seed)
                _, t.at[i, "p_group_swap"] = ap_swap_test(d["y"], first, second, groups=d["groups"], seed=seed + 1)
                print(f"[redo auprc] {kind} {design} {task} {t.at[i, 'comparison'] if 'comparison' in t else ''}: "
                      f"raw {t.at[i, 'p_record_swap_raw_scale']:.4f}/{t.at[i, 'p_group_swap_raw_scale']:.4f} -> "
                      f"rank {t.at[i, 'p_record_swap']:.4f}/{t.at[i, 'p_group_swap']:.4f}", flush=True)
        t.to_csv(path, index=False)


def combine() -> None:
    """Concatenate per-design partial results and apply Holm across tasks within design x metric x test."""
    parts = lambda kind: pd.concat([pd.read_csv(OUT / "_cache" / f"benchmarks_{kind}_{d}.csv")  # noqa: E731
                                    for d in DESIGN_TASKS if (OUT / "_cache" / f"benchmarks_{kind}_{d}.csv").exists()],
                                   ignore_index=True)
    tests = parts("tests")
    for col in ("p_record_swap", "p_group_swap"):
        tests["p_holm_" + col[2:]] = tests.groupby(["design", "metric"])[col].transform(lambda s: holm(s.values))
    tests.to_csv(OUT / "benchmarks_sepaware_vs_trtr.csv", index=False)
    gaps = parts("gap")
    gaps.to_csv(OUT / "benchmarks_gap_recovery.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(gaps[["design", "task", "method", "key", "numerator", "denominator", "denominator_ci_low", "reported"]].to_string())
    print(tests.round(4).to_string())


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("designs", nargs="*", choices=list(DESIGN_TASKS), help="default: all designs")
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--redo-auprc-swap", action="store_true", help="recompute cached AUPRC swap p-values on the rank scale")
    args = ap.parse_args()
    if args.redo_auprc_swap:
        for design in args.designs or list(DESIGN_TASKS):
            redo_auprc_swap(design, "benchmarks")
    elif not args.combine_only:
        for design in args.designs or list(DESIGN_TASKS):
            run_design(design)
    combine()


if __name__ == "__main__":
    main()
