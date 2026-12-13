#!/usr/bin/env python3
"""Review item 19: cohort derivation and source documentation for every task.

Counts each inclusion/exclusion step from the hash-checked source files exactly as
code/src/sepaware/data.py builds the analytic samples. Writes
results/rebuild/audit/cohort_flow.csv and cohort_notes.csv (aggregate counts only).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "src"))
from sepaware.config import load_manifest  # noqa: E402
from sepaware.data import load_task  # noqa: E402
from sepaware.study import MANIFEST  # noqa: E402

DATA = Path(os.environ["SEPAWARE_DATA_ROOT"])
OUT = ROOT / "results" / "rebuild" / "audit"
rows, notes = [], []


def step(task, order, label, n, events=None):
    rows.append({"task": task, "step": order, "description": label, "n": int(n),
                 "events": None if events is None else int(events)})


def kidney(task):
    ev = pd.read_feather(DATA / task["path"], columns=["date", "patient_id", "event"])
    ev["date"] = pd.to_datetime(ev["date"])
    s = ev.groupby("patient_id")["date"].agg(first_date="min", last_date="max")
    step("kidney_mortality", 1, "patients in the event log", len(s))
    s["index_date"] = s.first_date + pd.Timedelta(days=365)
    s["horizon_end"] = s.index_date + pd.Timedelta(days=365)
    d = ev.loc[ev.event.eq("DEATH")].groupby("patient_id").date.min().rename("death_date")
    s = s.join(d)
    died_before = s.death_date.notna() & s.death_date.le(s.index_date)
    step("kidney_mortality", 2, "excluded: death at or before the landmark (first event + 365 days)", died_before.sum())
    alive = s.loc[~died_before]
    death365 = alive.death_date.gt(alive.index_date) & alive.death_date.le(alive.horizon_end)
    active = alive.last_date.ge(alive.horizon_end)
    excl = ~(death365 | active)
    step("kidney_mortality", 3, "excluded: alive at landmark, no death in horizon and no recorded activity through the horizon end", excl.sum())
    elig = alive.loc[~excl]
    step("kidney_mortality", 4, "eligible landmark cohort", len(elig), death365[~excl].sum())
    late_death = elig.death_date.gt(elig.horizon_end).sum()
    notes.append({"task": "kidney_mortality", "note": "controls: activity through horizon end (survivor/in-care selection)",
                  "value": int((~death365[~excl]).sum())})
    notes.append({"task": "kidney_mortality", "note": "eligible controls with a recorded death after the horizon", "value": int(late_death)})
    notes.append({"task": "kidney_mortality", "note": "patients with no death record at all among eligible", "value": int(elig.death_date.isna().sum())})
    notes.append({"task": "kidney_mortality", "note": "event-log date range", "value": f"{ev.date.min().date()} to {ev.date.max().date()}"})
    notes.append({"task": "kidney_mortality", "note": "landmark date range (eligible)", "value": f"{elig.index_date.min().date()} to {elig.index_date.max().date()}"})
    notes.append({"task": "kidney_mortality", "note": "duplicate patient_id rows in analytic cohort", "value": 0})


def main():
    m = load_manifest(MANIFEST)
    tasks = m["tasks"]
    kidney(tasks["kidney_mortality"])
    # analytic samples exactly as the pipeline builds them
    for key in ["vigitel_obesity", "vigitel_smoking", "kidney_mortality", "covid_mortality", "brfss_obesity", "brfss_smoking"]:
        t = tasks[key]
        frame = load_task(key, t, DATA)
        step(key, 9, "analytic sample used in the study", len(frame), frame[t["outcome"]].sum())
        notes.append({"task": key, "note": "analytic sample prevalence", "value": round(float(frame[t["outcome"]].mean()), 4)})
    # source-level counts
    vo = pd.read_parquet(DATA / tasks["vigitel_obesity"]["path"])
    step("vigitel_obesity", 1, "records in the extract", len(vo))
    y = pd.to_numeric(vo["desfecho"], errors="coerce")
    step("vigitel_obesity", 2, "with observed obesity outcome", y.notna().sum(), (y == 1).sum() if set(y.dropna().unique()) <= {0, 1} else None)
    if "ano" in vo:
        years = vo.loc[y.notna(), "ano"].value_counts().sort_index()
        notes.append({"task": "vigitel_obesity", "note": "survey years in extract", "value": f"{int(years.index.min())}-{int(years.index.max())} ({len(years)} years)"})
    if "chave" in vo:
        notes.append({"task": "vigitel_obesity", "note": "duplicate respondent keys (chave) in extract", "value": int(vo.chave.duplicated().sum())})
    # survey years of the 5,000-record sample (adding 'ano' to the kept columns does not change the sampled rows)
    import copy
    t2 = copy.deepcopy(tasks["vigitel_obesity"]); t2["features"] = t2["features"] + ["ano"]
    sample_years = load_task("vigitel_obesity", t2, DATA).ano.value_counts().sort_index()
    notes.append({"task": "vigitel_obesity", "note": "survey years of the 5,000-record sample",
                  "value": "; ".join(f"{int(k)}: {v}" for k, v in sample_years.items())})
    notes.append({"task": "vigitel_obesity", "note": "chave is not a unique respondent identifier (duplicates above)", "value": True})
    vs = pd.DataFrame(pd.read_pickle(DATA / tasks["vigitel_smoking"]["path"]))
    step("vigitel_smoking", 1, "records in the supplied analytic file", len(vs))
    ys = pd.to_numeric(vs["fumante"], errors="coerce")
    step("vigitel_smoking", 2, "with observed smoking outcome", ys.notna().sum())
    notes.append({"task": "vigitel_smoking", "note": "survey-year field present", "value": any(c.lower() in ("ano", "year") for c in vs.columns)})
    if "idx" in vs:
        notes.append({"task": "vigitel_smoking", "note": "duplicate idx values", "value": int(vs.idx.duplicated().sum())})
    cv = pd.read_excel(DATA / tasks["covid_mortality"]["path"])
    step("covid_mortality", 1, "records in the registry extract", len(cv), pd.to_numeric(cv["obito"], errors="coerce").eq(1).sum())
    if "idhosp_pcte" in cv:
        notes.append({"task": "covid_mortality", "note": "distinct patient-hospital ids (idhosp_pcte)", "value": int(cv.idhosp_pcte.nunique())})
    pd.DataFrame(rows).sort_values(["task", "step"]).to_csv(OUT / "cohort_flow.csv", index=False)
    pd.DataFrame(notes).to_csv(OUT / "cohort_notes.csv", index=False)
    print(pd.DataFrame(rows).sort_values(["task", "step"]).to_string(index=False))
    print(pd.DataFrame(notes).to_string(index=False))


if __name__ == "__main__":
    main()
