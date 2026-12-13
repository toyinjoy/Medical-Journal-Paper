# Runbook: confirmatory TabDDPM experiments

Protocol: `experiments/protocol/CONFIRMATORY_DIFFUSION_PROTOCOL.md` (commit 83ae2aa, written before
any run). Run on the machine that holds the data (`SEPAWARE_DATA_ROOT`), the main `.venv`, the TabDDPM
environment `.venv-ddpm` (synthcity 0.2.12, torch 2.2.2) and the Experiment 3 outputs:

- `results/rebuild/_pools/review_ddpm/<task>/b30000_s{0,1,2}.{npz,json}`: reused for the locked full-size
  units (otherwise refitted with the same seed, which takes longer);
- `results/rebuild/_predictions/trtr_outer/`: real-data predictions of the cut-off analysis (regenerated
  with the same seeds if absent).

Do not change the protocol, the budget, the sizes or the arms. Anything extra goes in a new addendum.

## 0. Branch and environment

```sh
git fetch origin claude/jolly-lovelace-hci0b3
git checkout claude/jolly-lovelace-hci0b3
export SEPAWARE_DATA_ROOT=/authorized/data/directory
export PYTHONPATH=code/src
```

## 1. Smoke test (one unit, about 15-30 minutes)

```sh
.venv/bin/python code/scripts/run_confirm_ddpm_generate.py --export
.venv-ddpm/bin/python code/scripts/run_confirm_ddpm_generate.py --experiment A --stages outer1 --seeds 0 --workers 1
.venv/bin/python code/scripts/run_confirm_ddpm.py --experiment A --stages outer1 --seeds 0 --workers 1
```

Check `results/rebuild/confirm_ddpm/units/covid_mortality__outer1__full__s0/` has `scores.csv`,
`diagnostics.csv` and `complete.json`. Do **not** look at or report its scores beyond checking that the
files exist and the numbers are finite: the primary analysis is decided only by the full run.

## 2. Full run (126 TabDDPM fits; roughly 6-10 hours with 4-6 workers)

`caffeinate -i` keeps a Mac awake. Every step resumes where it stopped if interrupted.

```sh
caffeinate -i .venv-ddpm/bin/python code/scripts/run_confirm_ddpm_generate.py --workers 5
.venv/bin/python code/scripts/run_confirm_ddpm.py --workers 4
.venv/bin/python code/scripts/analyze_confirm_ddpm.py
```

To finish Experiment A first (12 fits), add `--experiment A` to the first two commands, then run them
again without it for B. Logs: `results/rebuild/_pools/confirm_ddpm/generate_log.jsonl` and
`results/rebuild/confirm_ddpm/run_log.jsonl` (a failed unit prints its traceback there).

## 3. Commit the aggregate results only

```sh
git add results/rebuild/confirm_ddpm/*.csv results/rebuild/confirm_ddpm/REPORT.md
git commit -m "Confirmatory TabDDPM results (protocol 83ae2aa)"
git push origin claude/jolly-lovelace-hci0b3
```

Pools, unit folders and per-record predictions are git-ignored and must stay out of the repository.
