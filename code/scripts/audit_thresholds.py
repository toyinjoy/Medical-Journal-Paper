#!/usr/bin/env python3
"""Review item 21: audit of the threshold rule and the resulting operating points (saved outputs only).

Threshold rule (code/src/sepaware/evaluation.py::select_threshold, applied to grouped 3-fold OOF predictions
on the training set: synthetic rows for Standard/SepAware, real rows for TRTR and the augmentation analysis):
  candidates  = unique({1st, 2nd, ..., 99th percentile of the OOF probabilities} U {0.5})
  eligible    = OOF predicted-positive rate (p >= t) in [0.5 * pi_train, min(1, 2 * pi_train)]
  choice      = max over eligible of the tuple (OOF minority F1, OOF balanced accuracy, -|t - 0.5|, t)
                i.e. F1, then balanced accuracy, then proximity to 0.5, then (last resort) the larger threshold
  fallback    = if no candidate is eligible: t = 0.5, and the stored OOF F1 = 0, OOF BA = 0.5 and
                "training_predicted_positive_rate" = pi_train (a placeholder, NOT the realised OOF rate)
A fallback is identified in scores.csv by (threshold == 0.5, OOF F1 == 0, OOF BA == 0.5); a genuinely selected
threshold cannot produce that triple (F1 = 0 with a non-zero positive rate implies BA < 0.5).

AUPRC in the paper = sklearn.metrics.average_precision_score (step-wise average precision,
sum_n (R_n - R_{n-1}) P_n; no interpolation). The trapezoidal area sklearn.metrics.auc(recall, precision) is
reported alongside for comparison.

Outputs (results/rebuild/audit/):
  threshold_by_model.csv          per scope x task x arm x seed x classifier: threshold, OOF stats, fallback flag,
                                  eligibility band, test predicted-positive rate, TP/FP/FN/TN, precision,
                                  sensitivity, specificity, F1, AUPRC (AP and trapezoid), AUROC, checks vs scores.csv
  threshold_summary.csv           per scope x task x arm: fallback count, threshold range, rates, mean counts
  threshold_fallback_counts.csv   fallback counts across locked e30/e100/e300, TRTR, augmentation and nested units
  threshold_paired_differences.csv per task: SepAware - Standard per model pair and their mean, dF1 vs dAUPRC,
                                  group-bootstrap 95% CIs (locked) and nested pooled values
  threshold_augmentation_oof_gap.csv  OOF vs test F1 / positive rate by augmentation condition (leakage diagnostic)
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
from sepaware.evaluation import CLASSIFIERS  # noqa: E402

warnings.filterwarnings("ignore")
RESULTS = ROOT / "results" / "rebuild"
PRED = RESULTS / "_predictions"
OUT = RESULTS / "audit"
TASKS = ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality"]
SEEDS = (0, 1, 2)
STAGES = ["locked", "outer1", "outer2", "outer3", "outer4"]
B = 2000


def is_fallback(df):
    return (df.threshold.eq(0.5) & df.training_oof_minority_f1.eq(0.0) & df.training_oof_balanced_accuracy.eq(0.5))


def operating_point(y, p, pred):
    y = np.asarray(y, int); pred = np.asarray(pred, int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec, rec = precision_recall_curve(y, p)[:2]
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "test_predicted_positive_rate": pred.mean(),
            "precision": tp / (tp + fp) if tp + fp else 0.0, "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
            "specificity": tn / (tn + fp) if tn + fp else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
            "auprc_average_precision": float(average_precision_score(y, p)),
            "auprc_trapezoid": float(auc(rec, prec)), "auroc": float(roc_auc_score(y, p))}


def provenance_prevalence(task):
    import json
    prov = json.loads((RESULTS / "locked" / "units" / task / "e30_s0" / "provenance.json").read_text())
    return prov["train_positives"] / prov["train_n"]


def locked_rows():
    rows = []
    for task in TASKS:
        pi = provenance_prevalence(task)
        for s in SEEDS:
            d = np.load(PRED / "locked" / task / f"e30_s{s}.npz")
            t = np.load(PRED / "locked" / task / f"trtr_s{s}.npz")
            a = np.load(PRED / "locked" / task / f"aug_s{s}.npz")
            y = d["y_test"].astype(int)
            sc = pd.read_csv(RESULTS / "locked" / "units" / task / f"e30_s{s}" / "scores.csv")
            sc = sc[sc["pool"].eq("methods") & sc.variant.isin(["standard", "sepaware"])]
            tr = pd.read_csv(RESULTS / "locked" / "trtr" / task / f"s{s}" / "scores.csv")
            au = pd.read_csv(RESULTS / "locked" / "augmentation" / task / f"s{s}" / "scores.csv")
            sources = [("tstr", arm, sc[sc.variant.eq(arm)], d, f"methods__{arm}__") for arm in ("standard", "sepaware")]
            sources += [("trtr", "trtr", tr, t, "")]
            sources += [("augmentation", m, au[au.method.eq(m)], a, f"{m}__") for m in au.method.unique()]
            for scope, arm, frame, arr, prefix in sources:
                for r in frame.itertuples():
                    c = r.classifier
                    p = arr[f"{prefix}{c}__probability"].astype(float); pred = arr[f"{prefix}{c}__prediction"]
                    op = operating_point(y, p, pred)
                    fb = (r.threshold == 0.5 and r.training_oof_minority_f1 == 0 and r.training_oof_balanced_accuracy == 0.5)
                    rows.append({"scope": scope, "task": task, "arm": arm, "seed": s, "classifier": c,
                                 "threshold": r.threshold, "fallback_0.5": fb,
                                 "train_prevalence": pi, "eligible_rate_low": 0.5 * pi, "eligible_rate_high": min(1, 2 * pi),
                                 "train_oof_minority_f1": r.training_oof_minority_f1,
                                 "train_oof_balanced_accuracy": r.training_oof_balanced_accuracy,
                                 "train_oof_predicted_positive_rate": r.training_predicted_positive_rate,
                                 "test_prevalence": y.mean(), "n_test": len(y), **op,
                                 "check_pred_equals_p_ge_threshold": bool(np.array_equal(pred.astype(bool), p >= np.float32(r.threshold)) or
                                                                         np.array_equal(pred.astype(bool), p >= r.threshold)),
                                 "check_f1_vs_scores": op["f1"] - r.minority_f1,
                                 "check_auprc_vs_scores": op["auprc_average_precision"] - r.auprc,
                                 "check_ppr_vs_scores": op["test_predicted_positive_rate"] - r.test_predicted_positive_rate})
    return pd.DataFrame(rows)


def fallback_counts():
    """Fallback counts in every saved scores.csv that uses select_threshold."""
    out = []
    specs = [("locked_units", RESULTS / "locked" / "units", "*/*/scores.csv"),
             ("locked_trtr", RESULTS / "locked" / "trtr", "*/*/scores.csv"),
             ("locked_augmentation", RESULTS / "locked" / "augmentation", "*/*/scores.csv"),
             ("nested_units", RESULTS / "nested" / "units", "*/*/*/scores.csv")]
    for name, base, pattern in specs:
        files = sorted(base.glob(pattern))
        if not files:
            continue
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if "pool" in df:
            df = df[df["pool"].eq("methods")]
        df["fallback"] = is_fallback(df)
        key = [k for k in ("epochs", "variant", "method") if k in df.columns][:2]
        if "stage" in df and name == "nested_units":
            df["stage_kind"] = np.where(df.stage.str.contains("inner") | df.stage.eq("dev"), "inner", "outer")
            key = ["stage_kind", "method"]
        g = df.groupby(["task"] + key).agg(n_models=("fallback", "size"), n_fallback=("fallback", "sum"),
                                           threshold_min=("threshold", "min"), threshold_max=("threshold", "max"),
                                           n_threshold_exactly_0_5=("threshold", lambda v: int((v == 0.5).sum())))
        g = g.reset_index(); g.insert(0, "source", name)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def summarise(df):
    def agg(g):
        return pd.Series({
            "n_models": len(g), "n_fallback": int(g["fallback_0.5"].sum()),
            "tie_rule": "max (OOF F1, OOF balanced accuracy, -|t-0.5|, t)",
            "threshold_min": g.threshold.min(), "threshold_median": g.threshold.median(), "threshold_max": g.threshold.max(),
            "eligible_rate_band": f"[{g.eligible_rate_low.iloc[0]:.4f}, {g.eligible_rate_high.iloc[0]:.4f}]",
            "train_oof_ppr_min": g.train_oof_predicted_positive_rate.min(),
            "train_oof_ppr_max": g.train_oof_predicted_positive_rate.max(),
            "n_train_oof_ppr_at_upper_band": int((g.train_oof_predicted_positive_rate >= 0.95 * g.eligible_rate_high).sum()),
            "n_train_oof_ppr_at_lower_band": int((g.train_oof_predicted_positive_rate <= 1.05 * g.eligible_rate_low).sum()),
            "test_prevalence": g.test_prevalence.iloc[0],
            "test_ppr_mean": g.test_predicted_positive_rate.mean(), "test_ppr_min": g.test_predicted_positive_rate.min(),
            "test_ppr_max": g.test_predicted_positive_rate.max(),
            "TP_mean": g.TP.mean(), "FP_mean": g.FP.mean(), "FN_mean": g.FN.mean(), "TN_mean": g.TN.mean(),
            "precision_mean": g.precision.mean(), "sensitivity_mean": g.sensitivity.mean(),
            "specificity_mean": g.specificity.mean(), "f1_mean": g.f1.mean(),
            "auprc_ap_mean": g.auprc_average_precision.mean(), "auprc_trapz_mean": g.auprc_trapezoid.mean(),
            "auroc_mean": g.auroc.mean()})
    return df.groupby(["scope", "task", "arm"], sort=False).apply(agg).reset_index()


# --------------------------------------------------------------------------- paired differences

def counts_matrix(groups, seed):
    _, unit = np.unique(groups, return_inverse=True); k = unit.max() + 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, k, size=(B, k))
    c = np.zeros((B, k)); np.add.at(c, (np.repeat(np.arange(B), k), draws.ravel()), 1)
    return c[:, unit]


def f1_w(w, y, pred):
    tp = w @ (pred * y); fp = w @ (pred * (1 - y)); fn = w @ ((1 - pred) * y)
    d = 2 * tp + fp + fn
    return np.where(d > 0, 2 * tp / np.maximum(d, 1e-12), 0.0)


def ap_w(w, y, p):
    """Weighted average precision for each replicate row of w (integer weights = bootstrap counts)."""
    order = np.argsort(-p, kind="mergesort"); ys = y[order]; ps = p[order]
    last = np.r_[np.flatnonzero(np.diff(ps) != 0), len(ps) - 1]   # end of each tied block
    ws = w[:, order]
    tp = np.cumsum(ws * ys, 1)[:, last]; fp = np.cumsum(ws * (1 - ys), 1)[:, last]
    pos = tp[:, -1:]
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 0)
    rec = tp / np.maximum(pos, 1e-12)
    drec = np.diff(np.c_[np.zeros(len(w)), rec], axis=1)
    return (drec * prec).sum(1)


def paired_block(task, scope, models, seed):
    """models: list of (seed, clf, y, groups, std_p, std_pred, sep_p, sep_pred)."""
    rows = []
    y, g = models[0][2].astype(float), models[0][3]
    w = counts_matrix(g, seed)
    one = np.ones((1, len(y)))
    df1, dap, dprec, dsens = [], [], [], []
    for (s, c, yy, _, sp, sd, ep, ed) in models:
        sd = sd.astype(float); ed = ed.astype(float)
        a = operating_point(yy, sp, sd); b = operating_point(yy, ep, ed)
        assert abs(ap_w(one, y, ep)[0] - b["auprc_average_precision"]) < 1e-9
        rows.append({"scope": scope, "task": task, "seed": s, "classifier": c,
                     "f1_standard": a["f1"], "f1_sepaware": b["f1"], "delta_f1": b["f1"] - a["f1"],
                     "auprc_standard": a["auprc_average_precision"], "auprc_sepaware": b["auprc_average_precision"],
                     "delta_auprc": b["auprc_average_precision"] - a["auprc_average_precision"],
                     "delta_auprc_trapezoid": b["auprc_trapezoid"] - a["auprc_trapezoid"],
                     "delta_auroc": b["auroc"] - a["auroc"],
                     "delta_precision": b["precision"] - a["precision"], "delta_sensitivity": b["sensitivity"] - a["sensitivity"],
                     "delta_test_ppr": b["test_predicted_positive_rate"] - a["test_predicted_positive_rate"]})
        df1.append(f1_w(w, y, ed) - f1_w(w, y, sd)); dap.append(ap_w(w, y, ep) - ap_w(w, y, sp))
    df1 = np.mean(df1, 0); dap = np.mean(dap, 0)
    d = pd.DataFrame(rows)
    q = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))
    mean = {"scope": scope, "task": task, "seed": "mean", "classifier": "all 9",
            **{k: d[k].mean() for k in d.columns if k not in ("scope", "task", "seed", "classifier")}}
    mean["n_pairs_delta_f1_pos"] = int((d.delta_f1 > 0).sum()); mean["n_pairs_delta_auprc_pos"] = int((d.delta_auprc > 0).sum())
    mean["delta_f1_ci_low"], mean["delta_f1_ci_high"] = q(df1)
    mean["delta_auprc_ci_low"], mean["delta_auprc_ci_high"] = q(dap)
    return rows + [mean]


def paired_differences():
    out = []
    for ti, task in enumerate(TASKS):
        locked = []
        for s in SEEDS:
            d = np.load(PRED / "locked" / task / f"e30_s{s}.npz")
            for c in CLASSIFIERS:
                locked.append((s, c, d["y_test"].astype(int), d["test_groups"],
                               d[f"methods__standard__{c}__probability"].astype(float), d[f"methods__standard__{c}__prediction"],
                               d[f"methods__sepaware__{c}__probability"].astype(float), d[f"methods__sepaware__{c}__prediction"]))
        out += paired_block(task, "locked", locked, 3000 + ti)
        nested = []
        for s in SEEDS:
            files = [np.load(PRED / "nested" / task / f"{st}_s{s}.npz") for st in STAGES]
            y = np.concatenate([f["y_test"] for f in files]).astype(int)
            g = np.concatenate([np.char.add(f"{k}_", f["test_groups"].astype(str)) for k, f in enumerate(files)])
            cat = lambda key: np.concatenate([f[key] for f in files])
            for c in CLASSIFIERS:
                nested.append((s, c, y, g, cat(f"standard__{c}__probability").astype(float), cat(f"standard__{c}__prediction"),
                               cat(f"sepaware__{c}__probability").astype(float), cat(f"sepaware__{c}__prediction")))
        out += paired_block(task, "nested_pooled", nested, 4000 + ti)
        print(f"paired {task}: done", flush=True)
    return pd.DataFrame(out)


def augmentation_gap(df):
    a = df[df.scope.isin(["augmentation", "trtr"])].copy()
    a["oof_minus_test_f1"] = a.train_oof_minority_f1 - a.f1
    a["oof_minus_test_ppr"] = a.train_oof_predicted_positive_rate - a.test_predicted_positive_rate
    return a.groupby(["task", "arm"]).agg(n=("f1", "size"), train_oof_f1=("train_oof_minority_f1", "mean"),
                                          test_f1=("f1", "mean"), oof_minus_test_f1=("oof_minus_test_f1", "mean"),
                                          train_oof_ppr=("train_oof_predicted_positive_rate", "mean"),
                                          test_ppr=("test_predicted_positive_rate", "mean"),
                                          threshold_mean=("threshold", "mean"),
                                          n_fallback=("fallback_0.5", "sum")).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = locked_rows()
    df.to_csv(OUT / "threshold_by_model.csv", index=False)
    print("checks: pred==p>=t all:", bool(df.check_pred_equals_p_ge_threshold.all()),
          " max|dF1|", df.check_f1_vs_scores.abs().max(), " max|dAUPRC|", df.check_auprc_vs_scores.abs().max(),
          " max|dPPR|", df.check_ppr_vs_scores.abs().max(), flush=True)
    summarise(df).to_csv(OUT / "threshold_summary.csv", index=False)
    fallback_counts().to_csv(OUT / "threshold_fallback_counts.csv", index=False)
    augmentation_gap(df).to_csv(OUT / "threshold_augmentation_oof_gap.csv", index=False)
    paired_differences().to_csv(OUT / "threshold_paired_differences.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
