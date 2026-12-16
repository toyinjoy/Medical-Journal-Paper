# Runbook: SimpleTableDiffusion v2 on Vigitel smoking

Protocol: `experiments/protocol/STD_V2_PROTOCOL.md`, committed before any STD fit on the real data. Run on
the Mac that holds the data, with the main `.venv` (it already has torch for CTGAN). No GPU is needed.

The CTGAN arms come from the smoking type-correction run (`docs/SMOKING_TYPES_RUNBOOK.md`). The STD steps
below don't depend on it and can run before, after, or alongside it (give each about half the cores).
Only the final analysis needs both.

## 0. Branch and environment

```sh
git fetch origin claude/jolly-lovelace-hci0b3
git checkout claude/jolly-lovelace-hci0b3
git pull
export SEPAWARE_DATA_ROOT=/authorized/data/directory
```

## 1. Smoke test (a few minutes)

```sh
.venv/bin/python code/scripts/run_std.py --phase tune --outer 1 --configs v2_T50_n2000_w1 --workers 1
```

Check that `results/rebuild/std/tune_log.jsonl` shows `"status": "ok"` for four inner splits. Don't read the
scores.

## 2. Tuning on inner folds (120 fits; about 1-3 hours with 6 workers)

```sh
caffeinate -i .venv/bin/python code/scripts/run_std.py --phase tune --workers 6
.venv/bin/python code/scripts/run_std.py --phase choose
```

`choose` writes `results/rebuild/std/tuning_decision.json`: one configuration per outer fold, picked by the rule
in the protocol.

## 3. Outer evaluation (30 fits; about 1 hour)

```sh
caffeinate -i .venv/bin/python code/scripts/run_std.py --phase outer --workers 6
```

## 4. Analysis (after the smoking type-correction run has finished)

```sh
.venv/bin/python code/scripts/analyze_std.py
```

`results/rebuild/std/REPORT.md` answers "beats real data" and "beats CTGAN" by the protocol's rules. Its
"Missing inputs" section lists anything that wasn't there (for example the CTGAN predictions).

## 5. Commit the aggregate results only

```sh
git add results/rebuild/std/*.csv results/rebuild/std/*.json results/rebuild/std/REPORT.md
git commit -m "STD v2 vs CTGAN vs real on smoking (STD_V2_PROTOCOL)"
git push origin claude/jolly-lovelace-hci0b3
```

Unit folders (`results/rebuild/std/units/`, `results/rebuild/std/tune/`) and `results/rebuild/_predictions/`
stay out of git.
