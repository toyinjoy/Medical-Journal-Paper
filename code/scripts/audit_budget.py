#!/usr/bin/env python3
"""Generator budget: absolute performance, paired budget contrasts and per-stage timing (review item 10).

    python code/scripts/audit_budget.py --time      # re-measure every stage, seed 0 per task, 30/100/300 epochs,
                                                    # one process, one thread (writes budget_timing_measured.csv)
    python code/scripts/audit_budget.py             # tables from saved predictions + saved/measured timings

Analysis outputs (results/rebuild/audit/):
  budget_absolute.csv        Standard and SepAware minority-F1, macro-F1, AUPRC (mean of 9 models) at 30/100/300
                             epochs with paired differences, 95% group-bootstrap CIs and prediction-swap p values
  budget_contrasts.csv       paired contrasts across budgets (e.g. SepAware@30 - Standard@300) and the
                             budget x method interaction (gain@300 - gain@30)
  budget_timing_saved.csv    per-stage times saved by the locked run (mean of 3 seeds)
  budget_timing_measured.csv per-stage times re-measured here (seed 0) -- written by --time
  budget_timing_compare.csv  end-to-end time per arm and budget, saved vs measured

Pairing across budgets: the generator seed and classifier seed of a replicate do not depend on the
budget (run_pipeline.py lines 69-70), so model (seed s, classifier c) at 30 epochs is paired with
model (s, c) at 300 epochs. Each budget has its own CTGAN fit; as in the primary analysis, the
inference conditions on the fitted models and resamples only test records.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src")); sys.path.insert(0, str(ROOT / "code" / "scripts"))

from sepaware import selection as S  # noqa: E402
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.statistics import _f1, group_bootstrap, holm, prediction_swap_test  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "rebuild" / "audit"
REBUILD = ROOT / "results" / "rebuild"
PRED = REBUILD / "_predictions" / "locked"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
BUDGETS = (30, 100, 300)
ARMS = {"Standard": "methods__standard", "SepAware": "methods__sepaware"}
REPLICATES = 5000


# --------------------------------------------------------------------------- predictions and bootstrap

def load(task: str, epochs: int, method: str):
    pred, prob = [], []
    for s in range(3):
        with np.load(PRED / task / f"e{epochs}_s{s}.npz") as a:
            y = a["y_test"].astype(float); groups = a["test_groups"]
            for c in CLASSIFIERS:
                pred.append(a[f"{method}__{c}__prediction"].astype(float))
                prob.append(a[f"{method}__{c}__probability"].astype(float))
    return y, groups, pred, prob


def boot_weights(groups, replicates: int, seed: int, chunk: int = 500):
    """Same draws as statistics.group_bootstrap (feature-group resampling, chunks of 500)."""
    _, unit = np.unique(groups, return_inverse=True); n_units = unit.max() + 1
    rng = np.random.default_rng(seed); done = 0
    while done < replicates:
        size = min(chunk, replicates - done)
        draws = rng.integers(0, n_units, size=(size, n_units))
        counts = np.zeros((size, n_units))
        np.add.at(counts, (np.repeat(np.arange(size), n_units), draws.ravel()), 1)
        yield counts[:, unit]
        done += size


def weighted_f1(w, pred, y, metric):
    tp = w @ (pred * y); fp = w @ (pred * (1 - y)); fn = w @ ((1 - pred) * y); tn = w @ ((1 - pred) * (1 - y))
    pos = _f1(tp, fp, fn)
    return pos if metric == "minority" else (pos + _f1(tn, fn, fp)) / 2


def weighted_ap(w, prob, y):
    """Average precision (sklearn definition, ties grouped) for each row of the weight matrix ``w``."""
    order = np.argsort(-prob, kind="mergesort"); p = prob[order]; ys = y[order]; ws = w[:, order]
    ends = np.r_[np.flatnonzero(np.diff(p) != 0), len(p) - 1]
    tp = np.cumsum(ws * ys, axis=1)[:, ends]; tot = np.cumsum(ws, axis=1)[:, ends]
    precision = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
    recall = tp / np.maximum(tp[:, -1:], 1e-300)
    return np.sum(np.diff(np.c_[np.zeros(len(w)), recall], axis=1) * precision, axis=1)


def stat(w, y, sets, metric):
    """Mean over models of sum_i sign_i * metric(set_i); ``sets`` = [(sign, pred_list, prob_list)]."""
    total = 0
    for sign, preds, probs in sets:
        vals = [weighted_ap(w, p, y) for p in probs] if metric == "auprc" else [weighted_f1(w, p, y, metric) for p in preds]
        total = total + sign * np.mean(vals, axis=0)
    return total


def contrast(y, groups, sets, metric, seed):
    point = float(stat(np.ones((1, len(y))), y, sets, metric)[0])
    values = np.concatenate([stat(w, y, sets, metric) for w in boot_weights(groups, REPLICATES, seed)])
    return point, float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def per_model(y, a, b, metric):
    """Per-model paired differences b - a (lists of preds or probs)."""
    if metric == "auprc":
        return np.array([average_precision_score(y, q) - average_precision_score(y, p) for p, q in zip(a, b)])
    one = np.ones((1, len(y)))
    return np.array([weighted_f1(one, q, y, metric)[0] - weighted_f1(one, p, y, metric)[0] for p, q in zip(a, b)])


def safe_wilcoxon(d):
    d = np.asarray(d)
    return 1.0 if np.allclose(d, 0) else float(wilcoxon(d, method="exact").pvalue)


def self_check() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300).astype(float); prob = np.round(rng.random(300), 2); w = rng.integers(0, 3, (4, 300)).astype(float)
    mine = weighted_ap(w, prob, y)
    ref = [average_precision_score(y, prob, sample_weight=row) for row in w]
    assert np.allclose(mine, ref), (mine, ref)
    g = rng.integers(0, 120, 300); a = [rng.integers(0, 2, 300).astype(float) for _ in range(3)]
    b = [rng.integers(0, 2, 300).astype(float) for _ in range(3)]
    lo, hi = group_bootstrap(y, a, b, g, replicates=1000, seed=7)
    vals = np.concatenate([stat(wt, y, [(1, b, None), (-1, a, None)], "minority") for wt in boot_weights(g, 1000, 7)])
    assert np.isclose(lo, np.quantile(vals, 0.025)) and np.isclose(hi, np.quantile(vals, 0.975))


# --------------------------------------------------------------------------- absolute table and contrasts

def absolute_table() -> pd.DataFrame:
    comp = pd.read_csv(REBUILD / "locked" / "locked_comparisons.csv")
    comp = comp[comp.method.eq("methods__sepaware")].set_index(["task", "epochs"])
    summ = pd.read_csv(REBUILD / "locked" / "locked_summary_all.csv").set_index(["task", "epochs", "method"])
    rows = []
    for ti, task in enumerate(TASKS):
        for epochs in BUDGETS:
            y, groups, sp, sq = load(task, epochs, ARMS["Standard"]); _, _, cp, cq = load(task, epochs, ARMS["SepAware"])
            c = comp.loc[(task, epochs)]
            seed = 20261210 + 1000 * ti + epochs
            # recomputed from the saved predictions; must equal the saved summary (check columns)
            std_f1 = float(np.mean([weighted_f1(np.ones((1, len(y))), p, y, "minority")[0] for p in sp]))
            sep_f1 = float(np.mean([weighted_f1(np.ones((1, len(y))), p, y, "minority")[0] for p in cp]))
            _, mp = prediction_swap_test(y, sp, cp, permutations=10000, seed=seed, metric="macro")
            ap, ap_lo, ap_hi = contrast(y, groups, [(1, None, cq), (-1, None, sq)], "auprc", seed + 1)
            d = {m: per_model(y, sp if m != "auprc" else sq, cp if m != "auprc" else cq, m) for m in ("minority", "macro", "auprc")}
            rows.append({
                "task": task, "epochs": epochs,
                "standard_minority_f1": summ.loc[(task, epochs, ARMS["Standard"]), "minority_f1"],
                "sepaware_minority_f1": summ.loc[(task, epochs, ARMS["SepAware"]), "minority_f1"],
                "diff_minority_f1": c.mean_difference_minority_f1, "ci_minority_f1": f"({c.ci_low:.3f}, {c.ci_high:.3f})",
                "ci_low_minority_f1": c.ci_low, "ci_high_minority_f1": c.ci_high,
                "p_record_swap_minority_f1": c.p_record_swap, "p_group_swap_minority_f1": c.p_group_swap,
                "wins_minority_f1": int(c.paired_wins),
                "standard_macro_f1": summ.loc[(task, epochs, ARMS["Standard"]), "macro_f1"],
                "sepaware_macro_f1": summ.loc[(task, epochs, ARMS["SepAware"]), "macro_f1"],
                "diff_macro_f1": c.mean_difference_macro_f1, "ci_low_macro_f1": c.macro_f1_ci_low, "ci_high_macro_f1": c.macro_f1_ci_high,
                "p_record_swap_macro_f1": mp, "p_wilcoxon_macro_f1": safe_wilcoxon(d["macro"]),
                "wins_macro_f1": int((d["macro"] > 0).sum()),
                "standard_auprc": summ.loc[(task, epochs, ARMS["Standard"]), "auprc"],
                "sepaware_auprc": summ.loc[(task, epochs, ARMS["SepAware"]), "auprc"],
                "diff_auprc": ap, "ci_low_auprc": ap_lo, "ci_high_auprc": ap_hi, "p_wilcoxon_auprc": safe_wilcoxon(d["auprc"]),
                "wins_auprc": int((d["auprc"] > 0).sum()),
                "check_recomputed_standard_minority_f1": std_f1, "check_recomputed_sepaware_minority_f1": sep_f1,
                "check_saved_auprc_diff": c.mean_difference_auprc,
            })
    return pd.DataFrame(rows)


CONTRASTS = [
    # name, B (arm, epochs), A (arm, epochs): estimate = B - A
    ("SepAware@30 - Standard@300", ("SepAware", 30), ("Standard", 300)),
    ("SepAware@100 - Standard@300", ("SepAware", 100), ("Standard", 300)),
    ("SepAware@30 - Standard@100", ("SepAware", 30), ("Standard", 100)),
    ("Standard@100 - Standard@30", ("Standard", 100), ("Standard", 30)),
    ("Standard@300 - Standard@30", ("Standard", 300), ("Standard", 30)),
    ("SepAware@100 - SepAware@30", ("SepAware", 100), ("SepAware", 30)),
    ("SepAware@300 - SepAware@30", ("SepAware", 300), ("SepAware", 30)),
    ("SepAware@300 - SepAware@100", ("SepAware", 300), ("SepAware", 100)),
]
INTERACTIONS = [("gain@100 - gain@30", 100, 30), ("gain@300 - gain@30", 300, 30), ("gain@300 - gain@100", 300, 100)]


def contrasts_table() -> pd.DataFrame:
    rows = []
    for ti, task in enumerate(TASKS):
        data = {(arm, e): load(task, e, m) for arm, m in ARMS.items() for e in BUDGETS}
        y, groups = data[("Standard", 30)][0], data[("Standard", 30)][1]
        for ci, (name, b, a) in enumerate(CONTRASTS):
            seed = 20261211 + 1000 * ti + 10 * ci
            _, _, ap, aq = data[a]; _, _, bp, bq = data[b]
            row = {"task": task, "contrast": name, "type": "paired across budgets"}
            obs, p = prediction_swap_test(y, ap, bp, permutations=10000, seed=seed)
            for metric, seeds in (("minority_f1", 1), ("macro_f1", 2), ("auprc", 3)):
                m = {"minority_f1": "minority", "macro_f1": "macro", "auprc": "auprc"}[metric]
                est, lo, hi = contrast(y, groups, [(1, bp, bq), (-1, ap, aq)], m, seed + seeds)
                d = per_model(y, aq if m == "auprc" else ap, bq if m == "auprc" else bp, m)
                row.update({f"estimate_{metric}": est, f"ci_low_{metric}": lo, f"ci_high_{metric}": hi,
                            f"wins_{metric}": int((d > 0).sum()), f"p_wilcoxon_{metric}": safe_wilcoxon(d)})
            row["p_record_swap_minority_f1"] = p
            rows.append(row)
        for ii, (name, hi_e, lo_e) in enumerate(INTERACTIONS):
            seed = 20261212 + 1000 * ti + 10 * ii
            row = {"task": task, "contrast": name, "type": "budget x method interaction (difference of paired gains)"}
            for metric, k in (("minority_f1", 1), ("macro_f1", 2), ("auprc", 3)):
                m = {"minority_f1": "minority", "macro_f1": "macro", "auprc": "auprc"}[metric]
                sets = [(1, data[("SepAware", hi_e)][2], data[("SepAware", hi_e)][3]),
                        (-1, data[("Standard", hi_e)][2], data[("Standard", hi_e)][3]),
                        (-1, data[("SepAware", lo_e)][2], data[("SepAware", lo_e)][3]),
                        (1, data[("Standard", lo_e)][2], data[("Standard", lo_e)][3])]
                est, lo, hi = contrast(y, groups, sets, m, seed + k)
                gh = per_model(y, data[("Standard", hi_e)][3 if m == "auprc" else 2], data[("SepAware", hi_e)][3 if m == "auprc" else 2], m)
                gl = per_model(y, data[("Standard", lo_e)][3 if m == "auprc" else 2], data[("SepAware", lo_e)][3 if m == "auprc" else 2], m)
                row.update({f"estimate_{metric}": est, f"ci_low_{metric}": lo, f"ci_high_{metric}": hi,
                            f"wins_{metric}": int((gh - gl > 0).sum()), f"p_wilcoxon_{metric}": safe_wilcoxon(gh - gl)})
            rows.append(row)
    out = pd.DataFrame(rows)
    out["p_holm_record_swap_within_contrast"] = np.nan
    for name, idx in out[out.p_record_swap_minority_f1.notna()].groupby("contrast").groups.items():
        out.loc[idx, "p_holm_record_swap_within_contrast"] = holm(out.loc[idx, "p_record_swap_minority_f1"].to_numpy())
    return out


# --------------------------------------------------------------------------- timing

def hardware() -> dict:
    def sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
        except Exception:
            return ""
    import catboost, sdv, sklearn, torch  # noqa: E401
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": sysctl("machdep.cpu.brand_string"),
            "logical_cpus": sysctl("hw.ncpu"), "performance_cores": sysctl("hw.perflevel0.physicalcpu"),
            "efficiency_cores": sysctl("hw.perflevel1.physicalcpu"), "memory_bytes": sysctl("hw.memsize"),
            "python": platform.python_version(), "sdv": sdv.__version__, "torch": torch.__version__,
            "sklearn": sklearn.__version__, "catboost": catboost.__version__, "threads": 1, "processes": 1}


class Clock:
    """Wall-clock and process CPU time. CPU time is reported because other jobs share the machine."""
    def __init__(self):
        self.wall, self.cpu = time.perf_counter(), time.process_time()

    def since(self):
        return np.array([time.perf_counter() - self.wall, time.process_time() - self.cpu])


def rec(t: dict, name: str, t0: "Clock") -> None:
    w, c = t0.since(); t[name] = float(w); t[name + "_cpu"] = float(c)


def generate_pool_timed(train, features, target, seed, epochs, multiplier=5):
    """Verbatim copy of generate.generate_pool with finer timers and the fitted model kept for one extra
    measurement (sampling only the q_c rows per class a non-curated Standard arm would need).
    The pool is checked downstream: the regenerated classifiers must reproduce the saved predictions."""
    from sdv.metadata import SingleTableMetadata
    from sdv.sampling import Condition
    from sdv.single_table import CTGANSynthesizer
    from sepaware.generate import pool_sizes, seed_all
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="sdv")
    seed_all(seed)
    n1 = int(train[target].sum()); n0 = len(train) - n1
    t = {}
    t0 = Clock()
    metadata = SingleTableMetadata(); metadata.detect_from_dataframe(train)
    metadata.update_column(column_name=target, sdtype="categorical")
    for col in features:
        if train[col].nunique() <= 10 and np.allclose(train[col], train[col].round()):
            metadata.update_column(column_name=col, sdtype="categorical")
    rec(t, "metadata", t0)
    t0 = Clock()
    model = CTGANSynthesizer(metadata, epochs=epochs, verbose=False, cuda=False)
    model.fit(train)
    rec(t, "generator_fit", t0)
    model._set_random_state(seed)
    t0 = Clock()
    pieces = []
    for label, rows in pool_sizes(n0, n1, multiplier, "legacy").items():
        raw = model.sample_from_conditions([Condition({target: label}, num_rows=rows)], max_tries_per_batch=500, batch_size=10000)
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
    rec(t, "sampling_pool_with_rejection", t0)
    # extra: rows a Standard arm needs if it did not share the 5x pool (q_c per class)
    t0 = Clock()
    for label, rows in {0: n0, 1: n1}.items():
        model.sample_from_conditions([Condition({target: label}, num_rows=rows)], max_tries_per_batch=500, batch_size=10000)
    rec(t, "sampling_quota_only_extra", t0)
    del model
    return pool, t, {"pool_rows": len(pool), "quota_rows": len(train)}


def geometry_timed(train, pool, features, categorical, target, seed, train_groups):
    """compute_geometry split into its two stages (prototype distances; teacher forests). Asserted equal below."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    t = {}
    t0 = Clock()
    real = train[features].to_numpy(dtype=float); x = pool[features].to_numpy(dtype=float)
    y = train[target].to_numpy(dtype=int); cy = pool[target].to_numpy(dtype=int)
    cat = [features.index(c) for c in categorical]; num = [i for i in range(len(features)) if i not in cat]
    ranges = np.ptp(real[:, num], axis=0) if num else np.empty(0); ranges = np.where(ranges > 0, ranges, 1)
    rng = np.random.default_rng(seed)
    prototypes = {label: rng.choice(np.flatnonzero(y == label), min(S.PROTOTYPES_PER_CLASS, int((y == label).sum())), replace=False)
                  for label in (0, 1)}
    hit = np.empty(len(x)); miss = np.empty(len(x))
    for start in range(0, len(x), 512):
        stop = min(start + 512, len(x)); batch = x[start:stop]
        d0 = S.block_distance(batch, real[prototypes[0]], num, cat, ranges).min(axis=1)
        d1 = S.block_distance(batch, real[prototypes[1]], num, cat, ranges).min(axis=1)
        labels = cy[start:stop]
        hit[start:stop] = np.where(labels == 0, d0, d1); miss[start:stop] = np.where(labels == 0, d1, d0)
    rec(t, "geometry_prototype_distances", t0)
    t0 = Clock()
    probability = np.zeros(len(x))
    splitter = StratifiedGroupKFold(S.CONFIDENCE_FOLDS, shuffle=True, random_state=seed)
    for fold, (tr, _) in enumerate(splitter.split(real, y, train_groups)):
        forest = RandomForestClassifier(n_estimators=S.CONFIDENCE_TREES, min_samples_leaf=3, class_weight="balanced",
                                        random_state=seed + fold + 1, n_jobs=1).fit(real[tr], y[tr])
        probability += forest.predict_proba(x)[:, 1] / S.CONFIDENCE_FOLDS
    confidence = np.where(cy == 1, probability, 1 - probability)
    rec(t, "geometry_teacher_forests", t0)
    return S.Geometry(hit, miss - hit, confidence, prototypes), t


def time_unit(task: str, epochs: int, seed_index: int = 0) -> dict:
    from run_pipeline import limit_threads
    from sepaware.config import load_manifest
    from sepaware.evaluation import fit_with_training_threshold
    from sepaware.generate import methods_prefix
    from sepaware.study import MANIFEST, load_split, stable_seed
    limit_threads(1)
    stage = "locked"
    load1 = os.getloadavg()[0]; wall0 = time.perf_counter()
    cpu0 = time.process_time()
    manifest = load_manifest(MANIFEST); base = manifest["study"]["seed_base"]
    t0 = Clock(); split = load_split(task, stage, manifest); t_load = t0.since()
    features, target, train, test = split.features, split.target, split.train, split.test
    gseed = stable_seed(base, task, stage, "generator", seed_index); cseed = stable_seed(base, task, stage, "classifier", seed_index)
    geo_seed = stable_seed(base, task, stage, "geometry", seed_index, epochs); sel_seed = stable_seed(base, task, stage, "selection", seed_index, epochs)
    n1 = int(train[target].sum()); n0 = len(train) - n1; quotas = {0: n0, 1: n1}
    pool, t, sizes = generate_pool_timed(train, features, target, gseed, epochs, manifest["study"]["candidate_pool_multiplier"])
    t["data_load_split"], t["data_load_split_cpu"] = t_load
    geometry, tg = geometry_timed(train, pool, features, split.categorical, target, geo_seed, split.train_groups); t.update(tg)
    t0 = Clock(); a_raw = S.anchor_raw(train, pool, target, split.anchors, split.nominal); rec(t, "anchor_profile_scores", t0)
    ref = S.compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
    assert np.array_equal(ref.hit_distance, geometry.hit_distance) and np.array_equal(ref.confidence, geometry.confidence)
    scale = train[features].std(ddof=0).replace(0, 1).to_numpy()
    index = methods_prefix(pool, target, n0, n1); sub = pool.iloc[index].reset_index(drop=True); labels = sub[target].to_numpy(int)
    geo = geometry.subset(index)
    t0 = Clock(); a01 = S.normalize01(a_raw[index]); t_norm = t0.since()
    t0 = Clock(); std = S.select("standard", sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
    rec(t, "select_standard", t0)
    # SepAware selection split into objectives (U transform), Pareto ordering and diversity repair (mirrors select())
    t_obj = t_par = t_rep = np.zeros(2); sep = {}
    for label, quota in quotas.items():
        ids = np.flatnonzero(labels == label)
        t0 = Clock(); obj = S.class_objectives(geo, a01, ids); t_obj = t_obj + t0.since()
        t0 = Clock(); order = S.pareto_order(obj["R"], obj["S"], obj["A"]); t_par = t_par + t0.since()
        t0 = Clock(); sep[label] = S.repair(ids[order], ids[:quota], quota, sub, scale, features, sel_seed + label, True, split.nominal)
        t_rep = t_rep + t0.since()
    ref_sel = S.select("sepaware", sub, labels, quotas, geo, a01, scale, features, sel_seed, nominal=split.nominal)
    assert all(np.array_equal(ref_sel[c].chosen, sep[c].chosen) for c in (0, 1))
    for k, v in (("select_objectives_U", t_obj + t_norm), ("select_pareto", t_par), ("select_diversity_repair", t_rep)):
        t[k], t[k + "_cpu"] = float(v[0]), float(v[1])
    out = {"task": task, "epochs": epochs, "seed_index": seed_index}
    check = {}
    with np.load(PRED / task / f"e{epochs}_s{seed_index}.npz") as saved:
        for arm, chosen in (("standard", std), ("sepaware", sep)):
            idx = np.concatenate([index[chosen[c].chosen] for c in (0, 1)])
            synthetic = pool.iloc[idx].reset_index(drop=True)
            for clf in CLASSIFIERS:
                t0 = Clock()
                _, preds = fit_with_training_threshold(synthetic, test, features, target, cseed, 1, classifiers=(clf,))
                rec(t, f"decide_{arm}_{clf}", t0)
                check[f"{arm}_{clf}"] = float(np.max(np.abs(preds[f"{clf}__probability"] - saved[f"methods__{arm}__{clf}__probability"])))
            t[f"decide_{arm}_total"] = sum(t[f"decide_{arm}_{c}"] for c in CLASSIFIERS)
            t[f"decide_{arm}_total_cpu"] = sum(t[f"decide_{arm}_{c}_cpu"] for c in CLASSIFIERS)
    out.update(t); out.update(sizes)
    out["reproduces_saved_predictions"] = bool(max(check.values()) < 1e-5)
    out["max_abs_prob_diff_vs_saved"] = max(check.values())
    out["loadavg_1min_start"] = load1; out["loadavg_1min_end"] = os.getloadavg()[0]
    out["unit_wall_seconds"] = time.perf_counter() - wall0
    out["unit_cpu_seconds"] = time.process_time() - cpu0
    return out


def run_timing() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "budget_timing_hardware.json").write_text(json.dumps(hardware(), indent=2) + "\n")
    path = OUT / "budget_timing_measured.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    for task in ["covid_mortality", "kidney_mortality", "vigitel_obesity", "vigitel_smoking"]:
        for epochs in BUDGETS:
            if len(done) and ((done.task == task) & (done.epochs == epochs)).any():
                continue
            row = time_unit(task, epochs)
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(path, index=False)
            print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)


STAGES = ["generator_fit", "sampling_pool_with_rejection", "geometry_prototype_distances", "geometry_teacher_forests",
          "anchor_profile_scores", "select_objectives_U", "select_pareto", "select_diversity_repair"]


def timing_tables() -> None:
    prov = pd.DataFrame([json.loads(p.read_text()) for p in sorted((REBUILD / "locked" / "units").glob("*/*/provenance.json"))])
    sel, dec = [], []
    for f in sorted((REBUILD / "locked" / "units").glob("*/*/selection.csv")):
        d = pd.read_csv(f); task = f.parent.parent.name; e, s = f.parent.name[1:].split("_s")
        d = d[d.pool.eq("methods")].groupby("variant").select_seconds.first()
        sel.append({"task": task, "epochs": int(e), "seed_index": int(s), "select_standard": d["standard"], "select_sepaware": d["sepaware"]})
        sc = pd.read_csv(f.parent / "scores.csv"); sc = sc[sc.pool.eq("methods")].groupby("variant").decide_seconds.first()
        dec.append({"task": task, "epochs": int(e), "seed_index": int(s), "decide_standard_total": sc["standard"],
                    "decide_sepaware_total": sc["sepaware"]})
    saved = prov[["task", "epochs", "seed_index", "fit_seconds", "sample_seconds", "geometry_seconds", "threads"]].merge(
        pd.DataFrame(sel), on=["task", "epochs", "seed_index"]).merge(pd.DataFrame(dec), on=["task", "epochs", "seed_index"])
    saved = saved.rename(columns={"fit_seconds": "generator_fit", "sample_seconds": "sampling_pool_with_rejection",
                                  "geometry_seconds": "geometry_plus_anchor"})
    saved_mean = saved.groupby(["task", "epochs"]).mean(numeric_only=True).drop(columns="seed_index").reset_index()
    saved_mean["standard_end_to_end"] = saved_mean[["generator_fit", "sampling_pool_with_rejection", "select_standard", "decide_standard_total"]].sum(axis=1)
    saved_mean["sepaware_end_to_end"] = saved_mean[["generator_fit", "sampling_pool_with_rejection", "geometry_plus_anchor",
                                                    "select_sepaware", "decide_sepaware_total"]].sum(axis=1)
    saved_mean["manuscript_style_partial_30_or_fit_only"] = np.where(
        saved_mean.epochs.eq(30), saved_mean[["generator_fit", "sampling_pool_with_rejection", "geometry_plus_anchor"]].sum(axis=1),
        saved_mean.generator_fit)
    saved_mean.to_csv(OUT / "budget_timing_saved.csv", index=False)
    path = OUT / "budget_timing_measured.csv"
    rows = []
    if path.exists():
        m = pd.read_csv(path)
        for sfx in ("", "_cpu"):
            col = lambda names: [n + sfx for n in names]  # noqa: E731
            m["geometry_plus_anchor" + sfx] = m[col(["geometry_prototype_distances", "geometry_teacher_forests", "anchor_profile_scores"])].sum(axis=1)
            m["select_sepaware" + sfx] = m[col(["select_objectives_U", "select_pareto", "select_diversity_repair"])].sum(axis=1)
            m["standard_end_to_end" + sfx] = m[col(["generator_fit", "sampling_pool_with_rejection", "select_standard", "decide_standard_total"])].sum(axis=1)
            m["standard_end_to_end_quota_sampling" + sfx] = m[col(["generator_fit", "sampling_quota_only_extra", "decide_standard_total"])].sum(axis=1)
            m["sepaware_end_to_end" + sfx] = m[col(["generator_fit", "sampling_pool_with_rejection", "geometry_plus_anchor", "select_sepaware",
                                                     "decide_sepaware_total"])].sum(axis=1)
        m.to_csv(path, index=False)
        keys = ("generator_fit", "sampling_pool_with_rejection", "geometry_plus_anchor", "select_standard", "select_sepaware",
                "decide_standard_total", "decide_sepaware_total", "standard_end_to_end", "sepaware_end_to_end")
        for _, r in m.iterrows():
            s = saved_mean[(saved_mean.task == r.task) & (saved_mean.epochs == r.epochs)].iloc[0]
            rows.append({"task": r.task, "epochs": r.epochs, "source": "measured_seed0_wall", **{k: r[k] for k in keys},
                         "loadavg_1min_start": r.loadavg_1min_start, "loadavg_1min_end": r.loadavg_1min_end})
            rows.append({"task": r.task, "epochs": r.epochs, "source": "measured_seed0_cpu", **{k: r[k + "_cpu"] for k in keys}})
            rows.append({"task": r.task, "epochs": r.epochs, "source": "saved_mean3_wall", **{k: s[k] for k in keys}})
        pd.DataFrame(rows).to_csv(OUT / "budget_timing_compare.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser(); p.add_argument("--time", action="store_true"); p.add_argument("--timing-tables", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    if args.time:
        run_timing(); timing_tables(); return
    if args.timing_tables:
        timing_tables(); return
    self_check()
    absolute = absolute_table(); absolute.to_csv(OUT / "budget_absolute.csv", index=False)
    print(absolute.round(3).to_string())
    contrasts = contrasts_table(); contrasts.to_csv(OUT / "budget_contrasts.csv", index=False)
    print(contrasts.round(3).to_string())
    timing_tables()


if __name__ == "__main__":
    main()
