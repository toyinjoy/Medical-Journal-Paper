#!/usr/bin/env python3
"""Review item 14: mean calibration audit from saved per-record predictions (no refitting).

How Table 9 was computed (code/src/sepaware/evaluation.py::calibration_parameters):
  x = logit(clip(p, 1e-6, 1-1e-6)); LogisticRegression(C=1e6).fit(x, y)
  -> intercept and slope estimated JOINTLY (one unpenalised logistic fit with logit(p) as the
     sole covariate). Table 9 reports the mean of these over the 9 models (3 seeds x 3 classifiers).
  When the slope is ~0 the joint intercept collapses to ~logit(observed prevalence), so a negative
  joint intercept alone says nothing about whether mean predicted risk exceeds the event rate.

This script reports, per task x arm x model and summarised over the 9 models:
  mean predicted risk, observed event rate, their difference and O/E ratio,
  calibration-in-the-large intercept (slope fixed at 1: logit P(y=1) = a + logit(p)),
  free slope and joint intercept (reconciled with the stored Table 9 values),
  Brier score, ECE (10 equal-width bins, as in the paper), AUPRC (average precision), AUROC.
Scopes: locked fold (Standard, SepAware, TRTR) and nested CV pooled over the five outer test folds
(Standard, SepAware from results/rebuild/_predictions/nested, TRTR from .../trtr_outer).
Uncertainty: percentile 95% CIs from a bootstrap of test feature-profile groups (same resample for all
9 models), for the 9-model mean of (mean predicted - observed) and of the CITL intercept, and for the
pooled calibration curves (10 quantile bins of the pooled predictions of the 9 models).

Outputs: results/rebuild/audit/calib_by_model.csv, calib_summary.csv, calib_curve_bins.csv,
         figures/audit_calibration.pdf
Usage: PYTHONPATH=code/src SEPAWARE_DATA_ROOT=... .venv/bin/python code/scripts/audit_calibration.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
from sepaware.evaluation import CLASSIFIERS, calibration_parameters, ece  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = ROOT / "results" / "rebuild"
PRED = RESULTS / "_predictions"
OUT = RESULTS / "audit"
FIG = ROOT / "figures" / "audit_calibration.pdf"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
LABEL = {"vigitel_obesity": "Obesity", "vigitel_smoking": "Smoking", "kidney_mortality": "Kidney",
         "covid_mortality": "COVID-19"}
ARMS = ["standard", "sepaware", "trtr"]
ARM_LABEL = {"standard": "Standard CTGAN", "sepaware": "SepAware", "trtr": "TRTR (real)"}
SEEDS = (0, 1, 2)
STAGES = ["locked", "outer1", "outer2", "outer3", "outer4"]
import os
B = int(os.environ.get("AUDIT_BOOTSTRAP", 2000))
EPS = 1e-6


def offset(p):
    return logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))


def citl(y, p, weights=None, iterations=50):
    """Calibration-in-the-large intercept a: logit P(y=1) = a + logit(p) (slope fixed at 1).

    ``weights`` may be (R x n) for vectorised bootstrap replicates; Newton-Raphson on a scalar per row.
    """
    o = offset(p); y = np.asarray(y, float)
    w = np.ones((1, len(y))) if weights is None else np.atleast_2d(weights)
    a = np.zeros(w.shape[0])
    for _ in range(iterations):
        mu = expit(a[:, None] + o[None, :])
        grad = (w * (y[None, :] - mu)).sum(1)
        hess = (w * mu * (1 - mu)).sum(1)
        step = grad / np.maximum(hess, 1e-12)
        a = a + step
        if np.all(np.abs(step) < 1e-8):
            break
    return a if weights is not None else float(a[0])


def joint_unpenalised(y, p):
    """Joint intercept and slope, fully unpenalised (statsmodels Logit); sklearn C=1e6 is the stored version."""
    import statsmodels.api as sm
    x = sm.add_constant(offset(p))
    try:
        fit = sm.Logit(np.asarray(y, float), x).fit(disp=0, maxiter=200)
        return float(fit.params[0]), float(fit.params[1])
    except Exception:
        return np.nan, np.nan


def model_metrics(y, p):
    y = np.asarray(y, int); p = np.asarray(p, float)
    joint_sk = calibration_parameters(y, p)
    joint_sm = joint_unpenalised(y, p)
    prev = y.mean(); mp = p.mean()
    return {"n": len(y), "observed_rate": prev, "mean_predicted": mp, "mean_pred_minus_observed": mp - prev,
            "observed_over_expected": prev / mp if mp > 0 else np.nan, "logit_observed_rate": float(logit(prev)),
            "citl_intercept_slope1": citl(y, p),
            "joint_intercept": joint_sk[0], "free_slope": joint_sk[1],
            "joint_intercept_unpenalised": joint_sm[0], "free_slope_unpenalised": joint_sm[1],
            "brier": float(brier_score_loss(y, p)), "ece": ece(y, p),
            "auprc_average_precision": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
            "share_pred_ge_0.5": float(np.mean(p >= 0.5))}


# ----------------------------------------------------------------------------- loading

def locked_models(task):
    """{arm: [(seed, clf, y, groups, p)]} on the locked test fold."""
    out = {a: [] for a in ARMS}
    for s in SEEDS:
        d = np.load(PRED / "locked" / task / f"e30_s{s}.npz")
        t = np.load(PRED / "locked" / task / f"trtr_s{s}.npz")
        y = d["y_test"].astype(int); g = d["test_groups"]
        assert np.array_equal(y, t["y_test"].astype(int))
        for c in CLASSIFIERS:
            out["standard"].append((s, c, y, g, d[f"methods__standard__{c}__probability"].astype(float)))
            out["sepaware"].append((s, c, y, g, d[f"methods__sepaware__{c}__probability"].astype(float)))
            out["trtr"].append((s, c, y, g, t[f"{c}__probability"].astype(float)))
    return out


def nested_models(task):
    """Same structure, predictions concatenated over the five outer test folds (every record once)."""
    out = {a: [] for a in ARMS}
    for s in SEEDS:
        files = [np.load(PRED / "nested" / task / f"{st}_s{s}.npz") for st in STAGES]
        real = [np.load(PRED / "trtr_outer" / task / f"{st}_s{s}.npz") for st in STAGES]
        y = np.concatenate([f["y_test"] for f in files]).astype(int)
        g = np.concatenate([np.char.add(f"{k}_", f["test_groups"].astype(str)) for k, f in enumerate(files)])
        assert np.array_equal(y, np.concatenate([r["y_test"] for r in real]).astype(int))
        for c in CLASSIFIERS:
            for arm in ("standard", "sepaware"):
                out[arm].append((s, c, y, g, np.concatenate([f[f"{arm}__{c}__probability"] for f in files]).astype(float)))
            out["trtr"].append((s, c, y, g, np.concatenate([r[f"{c}__probability"] for r in real]).astype(float)))
    return out


def stored_table9(task):
    """Stored joint intercept/slope from scores.csv, keyed by (arm, seed, clf)."""
    rows = {}
    for s in SEEDS:
        sc = pd.read_csv(RESULTS / "locked" / "units" / task / f"e30_s{s}" / "scores.csv")
        sc = sc[sc["pool"].eq("methods") & sc["variant"].isin(["standard", "sepaware"])]
        for r in sc.itertuples():
            rows[(r.variant, s, r.classifier)] = (r.calibration_intercept, r.calibration_slope, r.ece, r.brier)
        tr = pd.read_csv(RESULTS / "locked" / "trtr" / task / f"s{s}" / "scores.csv")
        for r in tr.itertuples():
            rows[("trtr", s, r.classifier)] = (r.calibration_intercept, r.calibration_slope, r.ece, r.brier)
    return rows


# ----------------------------------------------------------------------------- bootstrap

def group_weights(groups, replicates, seed):
    _, unit = np.unique(groups, return_inverse=True); k = unit.max() + 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(replicates, k))
    counts = np.zeros((replicates, k))
    np.add.at(counts, (np.repeat(np.arange(replicates), k), draws.ravel()), 1)
    return counts[:, unit]


def bootstrap_means(models, seed):
    """95% CIs for the 9-model mean of (mean predicted - observed) and of the CITL intercept."""
    y, g = models[0][2], models[0][3]
    w = group_weights(g, B, seed)
    diff, a = [], []
    for (_, _, yy, _, p) in models:
        tot = w.sum(1)
        diff.append((w @ p) / tot - (w @ yy) / tot)
        a.append(citl(yy, p, w))
    diff = np.mean(diff, 0); a = np.mean(a, 0)
    q = lambda v: (float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975)))
    return {"mean_pred_minus_observed_ci": q(diff), "citl_intercept_ci": q(a)}


def curve(models, seed, bins=10):
    """Pooled (9 models stacked) calibration curve on quantile bins with group-bootstrap 95% bands."""
    y = np.concatenate([m[2] for m in models]).astype(float)
    p = np.concatenate([m[4] for m in models])
    g = models[0][3]
    n = len(models[0][2])
    _, unit = np.unique(g, return_inverse=True); k = unit.max() + 1
    unit = np.tile(unit, len(models))                              # same resample for every model
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(B, k))
    counts = np.zeros((B, k))
    np.add.at(counts, (np.repeat(np.arange(B), k), draws.ravel()), 1)   # times each group is drawn
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        cnt = np.bincount(unit[m], minlength=k); sy = np.bincount(unit[m], y[m], k); sp = np.bincount(unit[m], p[m], k)
        tot = counts @ cnt
        ok = tot > 0
        obs = (counts @ sy)[ok] / tot[ok]; pr = (counts @ sp)[ok] / tot[ok]
        rows.append({"bin": b, "lower": edges[b], "upper": edges[b + 1], "n_records_x_models": int(m.sum()),
                     "mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean()),
                     "observed_ci_low": float(np.quantile(obs, 0.025)), "observed_ci_high": float(np.quantile(obs, 0.975)),
                     "predicted_ci_low": float(np.quantile(pr, 0.025)), "predicted_ci_high": float(np.quantile(pr, 0.975))})
    return rows, n


# ----------------------------------------------------------------------------- main

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    by_model, summary, curves = [], [], []
    keys = ["observed_rate", "mean_predicted", "mean_pred_minus_observed", "observed_over_expected",
            "citl_intercept_slope1", "joint_intercept", "free_slope", "joint_intercept_unpenalised",
            "free_slope_unpenalised", "brier", "ece", "auprc_average_precision", "auroc", "share_pred_ge_0.5"]
    for ti, task in enumerate(TASKS):
        stored = stored_table9(task)
        for scope, loader in (("locked", locked_models), ("nested_pooled", nested_models)):
            models = loader(task)
            for ai, arm in enumerate(ARMS):
                rows = []
                for (s, c, y, g, p) in models[arm]:
                    r = {"scope": scope, "task": task, "arm": arm, "seed": s, "classifier": c, **model_metrics(y, p)}
                    if scope == "locked":
                        si, ss, se, sb = stored[(arm, s, c)]
                        r.update({"stored_table9_intercept": si, "stored_table9_slope": ss,
                                  "stored_ece": se, "stored_brier": sb})
                    rows.append(r)
                by_model += rows
                df = pd.DataFrame(rows)
                ci = bootstrap_means(models[arm], 1000 + 10 * ti + ai + (0 if scope == "locked" else 500))
                srow = {"scope": scope, "task": task, "arm": arm, "n_models": len(df), "n_test": int(df.n.iloc[0])}
                for k in keys:
                    srow[f"{k}_mean"] = df[k].mean(); srow[f"{k}_sd"] = df[k].std(ddof=1)
                    srow[f"{k}_min"] = df[k].min(); srow[f"{k}_max"] = df[k].max()
                srow["n_models_mean_pred_gt_observed"] = int((df.mean_predicted > df.observed_rate).sum())
                srow["n_models_citl_negative"] = int((df.citl_intercept_slope1 < 0).sum())
                srow["mean_pred_minus_observed_ci_low"], srow["mean_pred_minus_observed_ci_high"] = ci["mean_pred_minus_observed_ci"]
                srow["citl_intercept_ci_low"], srow["citl_intercept_ci_high"] = ci["citl_intercept_ci"]
                if scope == "locked":
                    srow["stored_table9_intercept_mean"] = df.stored_table9_intercept.mean()
                    srow["stored_table9_slope_mean"] = df.stored_table9_slope.mean()
                summary.append(srow)
                bins, _ = curve(models[arm], 2000 + 10 * ti + ai + (0 if scope == "locked" else 500))
                curves += [{"scope": scope, "task": task, "arm": arm, **b} for b in bins]
        print(f"{task}: done", flush=True)
    bm = pd.DataFrame(by_model); sm = pd.DataFrame(summary); cv = pd.DataFrame(curves)
    bm.to_csv(OUT / "calib_by_model.csv", index=False)
    sm.to_csv(OUT / "calib_summary.csv", index=False)
    cv.to_csv(OUT / "calib_curve_bins.csv", index=False)
    lk = bm[bm.scope.eq("locked")]
    print("max |joint intercept - stored|:", float((lk.joint_intercept - lk.stored_table9_intercept).abs().max()),
          " max |slope - stored|:", float((lk.free_slope - lk.stored_table9_slope).abs().max()))
    plot(cv, sm)


def plot(cv, sm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"standard": "#7f7f7f", "sepaware": "#d62728", "trtr": "#1f77b4"}
    markers = {"standard": "o", "sepaware": "s", "trtr": "^"}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.6))
    for r, scope in enumerate(("locked", "nested_pooled")):
        for c, task in enumerate(TASKS):
            ax = axes[r, c]
            sub = cv[cv.scope.eq(scope) & cv.task.eq(task)]
            hi = max(sub.mean_predicted.max(), sub.observed_ci_high.max()) * 1.05
            ax.plot([0, hi], [0, hi], color="black", lw=0.8, ls=":")
            for arm in ARMS:
                a = sub[sub.arm.eq(arm)]
                s = sm[sm.scope.eq(scope) & sm.task.eq(task) & sm.arm.eq(arm)].iloc[0]
                lab = f"{ARM_LABEL[arm]} (mean p {s.mean_predicted_mean:.3f})"
                ax.errorbar(a.mean_predicted, a.observed_rate,
                            yerr=[a.observed_rate - a.observed_ci_low, a.observed_ci_high - a.observed_rate],
                            color=colors[arm], marker=markers[arm], ms=4, lw=1, capsize=2, label=lab)
            prev = sm[sm.scope.eq(scope) & sm.task.eq(task)].observed_rate_mean.iloc[0]
            ax.axhline(prev, color="black", lw=0.6, ls="--")
            ax.set_xlim(0, hi); ax.set_ylim(0, hi)
            ax.set_title(f"{LABEL[task]} — {'locked fold' if scope == 'locked' else 'nested CV, all records'}"
                         f"\nobserved rate {prev:.3f}", fontsize=9)
            ax.set_xlabel("Mean predicted risk (decile of pooled predictions)", fontsize=8)
            if c == 0:
                ax.set_ylabel("Observed event rate (95% group-bootstrap CI)", fontsize=8)
            ax.tick_params(labelsize=7); ax.legend(fontsize=6.5, loc="upper left")
    fig.suptitle("Calibration curves pooled over 9 models (3 generator/classifier seeds x 3 classifiers); "
                 "dotted: identity; dashed: observed event rate", fontsize=10)
    fig.tight_layout()
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    print("wrote", FIG)


if __name__ == "__main__":
    main()
