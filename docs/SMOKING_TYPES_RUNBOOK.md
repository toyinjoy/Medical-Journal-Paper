# Runbook: smoking variable-type correction (Marcos review item 18)

Protocol: `experiments/protocol/SMOKING_TYPES_ADDENDUM.md`, committed before any corrected-type run. Run on
the Mac that holds the data (`SEPAWARE_DATA_ROOT`) and the main `.venv`. TabDDPM is not needed.

## 0. Branch and environment

```sh
git fetch origin claude/jolly-lovelace-hci0b3
git checkout claude/jolly-lovelace-hci0b3
git pull
export SEPAWARE_DATA_ROOT=/authorized/data/directory
```

## 1. Smoke test (one unit, about 20-40 minutes)

```sh
.venv/bin/python code/scripts/run_smoking_types.py --stages locked --seeds 0 --workers 1
```

Check `results/rebuild/smoking_types/run_log.jsonl` shows `"status": "ok"` and that the message lists
the nominal fields (for example `nominal=['civil', ...]`). Don't read the scores yet.

## 2. Full run (75 CTGAN fits; roughly 5-8 hours with 6 workers)

Rerunning step 2 after an interruption resumes where it stopped; the smoke-test unit is reused.

```sh
caffeinate -i .venv/bin/python code/scripts/run_smoking_types.py --workers 6
```

Then:

```sh
.venv/bin/python code/scripts/analyze_smoking_types.py
```

The analysis needs the original nested predictions in `results/rebuild/_predictions/nested/` (they are
already on the Mac from the nested-CV run). With them it checks reproduction and re-applies the nested rule;
without them it falls back to the committed `nested_decision.json` and says so in the report.

## 3. Commit the aggregate results only

```sh
git add results/rebuild/smoking_types/*.csv results/rebuild/smoking_types/decision.json results/rebuild/smoking_types/REPORT.md
git commit -m "Smoking type correction: paired frozen vs corrected rerun (SMOKING_TYPES_ADDENDUM)"
git push origin claude/jolly-lovelace-hci0b3
```

Unit folders and per-record predictions stay out of git (`results/rebuild/_predictions/` is ignored; do not
add `results/rebuild/smoking_types/units/`).

## 4. After the run

`REPORT.md` ends with the prespecified materiality decision. If it says YES, the secondary smoking analyses
(addendum section 5) are rerun next, with a separate runbook.
