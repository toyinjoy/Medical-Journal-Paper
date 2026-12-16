#!/usr/bin/env python3
"""Frozen vs corrected smoking variable types (experiments/protocol/SMOKING_TYPES_ADDENDUM.md).

Reads the paired units of run_smoking_types.py and reports:
  1. reproduction: frozen-type and Standard predictions vs the original nested run
     (results/rebuild/_predictions/nested/vigitel_smoking), if those files are present;
  2. which fields the nominal rule marked, and how much the selected sets changed;
  3. the nested-CV selection rule re-applied with smoking's corrected inner predictions
     (other tasks unchanged, read from the original nested predictions);
  4. smoking contrasts on the locked fold and pooled over the five outer folds, frozen and
     corrected side by side, with the same tests as analyze_nested.py;
  5. the prespecified materiality decision that triggers the secondary reruns.

Outputs in results/rebuild/smoking_types/: reproduction.csv, selection_change.csv,
selection_rule.csv, comparisons.csv, summary.csv, decision.json, REPORT.md.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
sys.path.insert(0, str(ROOT / "code" / "scripts"))

import analyze_nested as AN  # noqa: E402
from sepaware.evaluation import CLASSIFIERS  # noqa: E402
from sepaware.statistics import holm  # noqa: E402
from sepaware.config import load_manifest  # noqa: E402
from sepaware.study import ALL_FOLDS, MANIFEST, nested_stage  # noqa: E402

BASE = Path(os.environ.get("SEPAWARE_REBUILD_OUT", ROOT / "results" / "rebuild"))
OUT = BASE / "smoking_types"
NEW = BASE / "_predictions" / "smoking_types" / "vigitel_smoking"
ORIG = ROOT / "results" / "rebuild" / "_predictions" / "nested"
ORIG_DECISION = ROOT / "results" / "rebuild" / "nested" / "nested_decision.json"
TASK = "vigitel_smoking"
SEEDS = AN.SEEDS
CANDIDATES = AN.CANDIDATES
MATERIAL_F1 = 0.01
SENTINELS: dict[str, float] = {}


def new_key(method: str, types: str) -> str:
    return method if (types == "corrected" or method == "standard") else f"frozen__{method}"


def load_new(stage: str, seed: int):
    return np.load(NEW / f"{stage}_s{seed}.npz")


def pooled_new(stages: list[str], method: str, types: str):
    key = new_key(method, types)
    out = {}
    for s in SEEDS:
        files = [load_new(st, s) for st in stages]
        y = np.concatenate([f["y_test"] for f in files]).astype(int)
        g = np.concatenate([f["test_groups"] for f in files])
        for c in CLASSIFIERS:
            out[(s, c)] = (y, g, np.concatenate([f[f"{key}__{c}__prediction"] for f in files]).astype(int),
                           np.concatenate([f[f"{key}__{c}__probability"] for f in files]))
    return out


def mean_minority(preds) -> float:
    return float(np.mean([AN.minority(y, p) for (y, _, p, _) in preds.values()]))


# --------------------------------------------------------------------------- 1. reproduction

def reproduction() -> pd.DataFrame:
    rows = []
    for f in sorted(NEW.glob("*_s*.npz")):
        stage, seed = f.stem.rsplit("_s", 1)
        orig = ORIG / TASK / f.name
        if not orig.exists():
            continue
        with np.load(f) as a, np.load(orig) as b:
            if not np.array_equal(a["test_row_ids"], b["test_row_ids"]):
                rows.append({"stage": stage, "seed_index": int(seed), "method": "ALL", "identical": False,
                             "note": "test rows differ"})
                continue
            for m in ["standard"] + CANDIDATES:
                for c in CLASSIFIERS:
                    pa = a[f"{new_key(m, 'frozen')}__{c}__prediction"]; pb = b[f"{m}__{c}__prediction"]
                    qa = a[f"{new_key(m, 'frozen')}__{c}__probability"]; qb = b[f"{m}__{c}__probability"]
                    rows.append({"stage": stage, "seed_index": int(seed), "method": m, "classifier": c,
                                 "identical": bool(np.array_equal(pa, pb)),
                                 "max_abs_probability_diff": float(np.max(np.abs(qa - qb)))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 2. selection change

def selection_change() -> tuple[pd.DataFrame, list[str]]:
    frames, nominal = [], set()
    numerical = load_manifest(MANIFEST)["tasks"][TASK]["numerical"]
    for f in sorted((OUT / "units" / TASK).glob("*/s*/selection.csv")):
        d = pd.read_csv(f); d["stage"] = f.parent.parent.name; d["seed_index"] = int(f.parent.name[1:])
        frames.append(d)
        prov = json.loads((f.parent / "provenance.json").read_text())
        nominal.update(prov["nominal"]["corrected"])
        for f in numerical:   # survey "don't know"/"not applicable" codes left inside numerical fields
            top = prov.get("training_levels", {}).get(f, {}).get("max", 0)
            if top >= 777:
                SENTINELS[f] = max(SENTINELS.get(f, 0), top)
    sel = pd.concat(frames, ignore_index=True)
    pairs = sel[sel.types == "frozen_vs_corrected"]
    change = pairs.groupby(["method", "label"]).agg(units=("jaccard", "size"), mean_jaccard=("jaccard", "mean"),
                                                    min_jaccard=("jaccard", "min"),
                                                    mean_shared_fraction=("shared_fraction", "mean")).reset_index()
    rep = sel[sel.types.isin(["frozen", "corrected"])].pivot_table(index=["method", "label"], columns="types",
                                                                     values="repair_fraction", aggfunc="mean")
    rep.columns = [f"mean_repair_fraction_{c}" for c in rep.columns]
    return change.merge(rep.reset_index(), on=["method", "label"], how="left"), sorted(nominal)


# --------------------------------------------------------------------------- 3. selection rule

def selection_rule(types: str) -> tuple[pd.DataFrame | None, dict[int, str] | None]:
    """analyze_nested.selection_rule with smoking read from the paired run (frozen or corrected)."""
    rows, chosen = [], {}
    for k in ALL_FOLDS:
        inner = [nested_stage(k, j) for j in ALL_FOLDS if j != k]
        diffs = {m: [] for m in CANDIDATES}
        for task in AN.TASKS:
            try:
                if task == TASK:
                    get = lambda m: pooled_new(inner, m, types)  # noqa: E731
                else:
                    get = lambda m: AN.pooled(task, inner, m)  # noqa: E731
                base = mean_minority(get("standard"))
                vals = {m: mean_minority(get(m)) for m in CANDIDATES}
            except FileNotFoundError:
                return None, None
            for m in CANDIDATES:
                diffs[m].append(vals[m] - base)
                rows.append({"types": types, "outer_fold": k, "task": task, "method": m,
                             "inner_pooled_minority_f1": vals[m], "inner_pooled_standard_minority_f1": base,
                             "difference": vals[m] - base})
        scores = {m: float(np.mean(v)) for m, v in diffs.items()}
        chosen[k] = AN.choose(scores)
        for m, v in scores.items():
            rows.append({"types": types, "outer_fold": k, "task": "MEAN", "method": m, "difference": v,
                         "selected": m == chosen[k]})
    return pd.DataFrame(rows), chosen


# --------------------------------------------------------------------------- 4. contrasts

def selected(stages_by_fold: dict[int, str], chosen: dict[int, str], types: str):
    out = {}
    for s in SEEDS:
        files = {k: load_new(st, s) for k, st in stages_by_fold.items()}
        y = np.concatenate([files[k]["y_test"] for k in files]).astype(int)
        g = np.concatenate([files[k]["test_groups"] for k in files])
        for c in CLASSIFIERS:
            p = [files[k][f"{new_key(chosen[k], types)}__{c}__prediction"].astype(int) for k in files]
            q = [files[k][f"{new_key(chosen[k], types)}__{c}__probability"] for k in files]
            out[(s, c)] = (y, g, np.concatenate(p), np.concatenate(q))
    return out


def summarize(name: str, preds, scope: str) -> dict:
    y = next(iter(preds.values()))[0]
    return {"scope": scope, "arm": name, "minority_f1": mean_minority(preds),
            "macro_f1": float(np.mean([f1_score(y, v[2], average="macro") for v in preds.values()])),
            "auprc": float(np.mean([average_precision_score(y, v[3]) for v in preds.values()]))}


def contrasts(chosen: dict[str, dict[int, str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    comps, summary = [], []
    scopes = {"pooled_outer": {k: nested_stage(k) for k in ALL_FOLDS}, "locked_fold": {0: "locked"}}
    for si, (scope, by_fold) in enumerate(scopes.items()):
        stages = list(by_fold.values())
        arms = {"standard": pooled_new(stages, "standard", "corrected")}
        for t in ("frozen", "corrected"):
            arms[f"sepaware[{t}]"] = pooled_new(stages, "sepaware", t)
            arms[f"selected[{t}]"] = selected(by_fold, chosen[t], t)
        for name, preds in arms.items():
            summary.append(summarize(name, preds, scope))
        pairs = [("sepaware[corrected]", "standard"), ("sepaware[frozen]", "standard"),
                 ("selected[corrected]", "standard"), ("selected[frozen]", "standard"),
                 ("sepaware[corrected]", "sepaware[frozen]"), ("selected[corrected]", "selected[frozen]")]
        for i, (a, b) in enumerate(pairs):
            row = AN.compare(TASK, a, arms[a], b, arms[b], 20261216 + 100 * si + i)
            row["scope"] = scope
            comps.append(row)
    comps = pd.DataFrame(comps)
    comps["family"] = np.where(comps.reference == "standard", "vs_standard", "corrected_vs_frozen")
    comps["p_holm_group_swap"] = comps.groupby(["scope", "family"]).p_group_swap.transform(lambda s: holm(s.values))
    return comps, pd.DataFrame(summary)


def status(row) -> str:
    """Decision status vs the reference: group swap p < 0.05 with the CI excluding zero."""
    if row.p_group_swap < 0.05 and row.ci_low > 0:
        return "better"
    if row.p_group_swap < 0.05 and row.ci_high < 0:
        return "worse"
    return "not_different"


# --------------------------------------------------------------------------- report

def fmt(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rep = reproduction(); rep.to_csv(OUT / "reproduction.csv", index=False)
    change, nominal = selection_change(); change.to_csv(OUT / "selection_change.csv", index=False)
    original = {int(k): v for k, v in json.loads(ORIG_DECISION.read_text())["selected_by_outer_fold"].items()}
    rules, chosen, rule_source = [], {}, {}
    for t in ("frozen", "corrected"):
        r, c = selection_rule(t)
        if c is None:   # other tasks' inner predictions not available: keep the committed rule outcome
            chosen[t], rule_source[t] = dict(original), "committed nested_decision.json (inner predictions missing)"
        else:
            chosen[t], rule_source[t] = c, "recomputed"
            rules.append(r)
    if rules:
        pd.concat(rules).to_csv(OUT / "selection_rule.csv", index=False)
    comps, summary = contrasts(chosen)
    comps.to_csv(OUT / "comparisons.csv", index=False); summary.to_csv(OUT / "summary.csv", index=False)

    def get(scope, a, b):
        return comps[(comps.scope == scope) & (comps.method == a) & (comps.reference == b)].iloc[0]

    delta = get("pooled_outer", "sepaware[corrected]", "sepaware[frozen]")
    changed_conclusion = []
    for scope in ("pooled_outer", "locked_fold"):
        for arm in ("sepaware", "selected"):
            f, c = status(get(scope, f"{arm}[frozen]", "standard")), status(get(scope, f"{arm}[corrected]", "standard"))
            if f != c:
                changed_conclusion.append(f"{scope}:{arm} {f} -> {c}")
    rule_changed = [k for k in ALL_FOLDS if chosen["frozen"][k] != chosen["corrected"][k]]
    material = bool(abs(delta.difference_minority_f1) >= MATERIAL_F1 or changed_conclusion or rule_changed)
    reproduced = None if rep.empty else bool(rep.identical.all())
    decision = {"nominal_fields": nominal, "numerical_sentinel_codes": SENTINELS, "selection_rule_source": rule_source,
                "chosen": {t: {str(k): v for k, v in c.items()} for t, c in chosen.items()},
                "rule_changed_folds": rule_changed, "conclusion_changed": changed_conclusion,
                "pooled_outer_sepaware_corrected_minus_frozen": float(delta.difference_minority_f1),
                "material_change": material, "secondary_reruns_triggered": material,
                "frozen_reproduces_original": reproduced}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2) + "\n")

    L = ["# Vigitel smoking: frozen vs corrected variable types", "",
         "Protocol: `experiments/protocol/SMOKING_TYPES_ADDENDUM.md` (Marcos review item 18). Generated by "
         "`code/scripts/analyze_smoking_types.py` from `run_smoking_types.py` units; each unit selects from one CTGAN pool "
         "twice (frozen types, corrected types), so differences are paired.", "",
         "## What changed in the types", "",
         "- Numerical (was categorical): SANEAMENTO, SOCIO_ECON, q6 (age).",
         f"- Nominal by the prespecified rule (categorical with >2 training levels): {', '.join(nominal) or 'none'}.",
         "  These now use P(y|level) in profile compatibility A and a 0/1 mismatch in the diversity repair.",
         f"- Numerical fields whose training maximum is a survey code >= 777 (reported only, not changed): "
         f"{', '.join(f'{k} (max {v:g})' for k, v in SENTINELS.items()) or 'none'}.", "",
         "## Reproduction check", ""]
    if reproduced is None:
        L.append("Original nested predictions not found; reproduction not checked.")
    else:
        L.append(f"Frozen-type and Standard predictions identical to the original nested run in "
                 f"{int(rep.identical.sum())}/{len(rep)} (unit, method, classifier) cells "
                 f"({'reproduced exactly' if reproduced else 'NOT fully reproduced: see reproduction.csv'}).")
    L += ["", "## Results (minority-class F1, mean of 9 models)", "",
          "| Scope | Standard | SepAware frozen | SepAware corrected | Selected frozen | Selected corrected |",
          "|---|---|---|---|---|---|"]
    for scope in ("locked_fold", "pooled_outer"):
        s = summary[summary.scope == scope].set_index("arm").minority_f1
        L.append(f"| {scope} | {fmt(s['standard'])} | {fmt(s['sepaware[frozen]'])} | {fmt(s['sepaware[corrected]'])} | "
                 f"{fmt(s['selected[frozen]'])} | {fmt(s['selected[corrected]'])} |")
    L += ["", "## Contrasts", "",
          "| Scope | Arm | Reference | Diff | 95% CI | Wins/9 | p group swap | Holm | AUPRC diff |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in comps.iterrows():
        L.append(f"| {r.scope} | {r.method} | {r.reference} | {r.difference_minority_f1:+.3f} | "
                 f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}] | {r.wins} | {r.p_group_swap:.4f} | {r.p_holm_group_swap:.4f} | "
                 f"{r.difference_auprc:+.3f} |")
    L += ["", "## Nested selection rule", "",
          f"Frozen ({rule_source['frozen']}): {chosen['frozen']}",
          f"Corrected ({rule_source['corrected']}): {chosen['corrected']}",
          f"Folds whose chosen configuration changed: {rule_changed or 'none'}", "",
          "## Selected sets (frozen vs corrected, same pool)", "",
          "| Method | Class | Mean Jaccard | Min Jaccard | Repair frozen | Repair corrected |", "|---|---|---|---|---|---|"]
    for _, r in change.iterrows():
        L.append(f"| {r.method} | {r.label} | {r.mean_jaccard:.3f} | {r.min_jaccard:.3f} | "
                 f"{fmt(r.get('mean_repair_fraction_frozen'), 2)} | {fmt(r.get('mean_repair_fraction_corrected'), 2)} |")
    L += ["", "## Decision (prespecified)", "",
          f"- Pooled outer SepAware corrected minus frozen: {delta.difference_minority_f1:+.3f} "
          f"(threshold for a material change: |diff| >= {MATERIAL_F1}).",
          f"- Conclusions vs Standard that changed: {changed_conclusion or 'none'}.",
          f"- Nested rule changes: {rule_changed or 'none'}.",
          f"- **Material change: {'YES: run the secondary smoking reruns (addendum section 5)' if material else 'NO: secondary analyses keep frozen-type results, discrepancy reported'}.**", ""]
    (OUT / "REPORT.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
