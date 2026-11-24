# Reproducing the SepAware study

## Environment

Python 3.12. From the repository root:

```sh
python3.12 -m venv .venv
.venv/bin/pip install -e 'code[test]'
```

`pyproject.toml` pins the generator stack (SDV 1.17.2, ctgan 0.10.2, rdt 1.20.0, torch 2.5.1) to the versions that reproduce the original locked run bit for bit. Runs are on CPU, one thread per worker.

## Data

Sources are not committed. Point `SEPAWARE_DATA_ROOT` at a directory containing:

```text
banco_covidIH.xlsx
vigitel2006_2023_obesidade_exclusoes.parquet
Vigitel_Dataset/samples.pkl
tidy_event_data.feather
```

`configs/experiment_manifest.yaml` records each file's SHA-1, schema, outcome, features, anchors and expected counts, plus a SHA-256 of each task's fold vector. Loading fails on any mismatch.

```sh
export SEPAWARE_DATA_ROOT=/authorized/data/directory
export PYTHONPATH=code/src
.venv/bin/python code/scripts/validate_data.py
.venv/bin/python -m pytest code/tests -q
```

## Run

```sh
# development: folds 2-4 -> fold 1, budgets 30/100/300, all variants, TRTR (~15 min on 7 cores)
.venv/bin/python code/scripts/run_pipeline.py --stage dev
.venv/bin/python code/scripts/analyze_pipeline.py dev       # writes experiments/protocol/dev_decision.json once

# locked: folds 1-4 -> fold 0 (refuses to start until dev_decision.json exists)
.venv/bin/python code/scripts/run_pipeline.py --stage locked
.venv/bin/python code/scripts/analyze_pipeline.py locked
```

Units are resumable (`complete.json`). Aggregate outputs go to `results/rebuild/<stage>/`; per-record predictions go to `results/rebuild/_predictions/`, which is git-ignored because it contains test labels.

## Equivalence with the original locked run

```sh
SEPAWARE_LEGACY_ROOT=/path/to/parent/workspace \
  .venv/bin/python code/scripts/verify_legacy_equivalence.py
```

This reruns Standard CTGAN and SepAware with the original seeds and the original (legacy) pool sizing, then compares pools, thresholds and locked-test predictions with the saved artifacts. It never loads locked outcomes. Output: `results/rebuild/legacy_equivalence/legacy_equivalence.csv`.

## Seeds

Partitions: seed 20261006 + task index. Generator, classifier, geometry and selection seeds come from SHA-256 of (20261124, task, stage, role, seed index[, budget]). Generator seeds are shared across budgets, so budgets are paired.

## Known limitations

- SDV's CTGAN has no native conditional sampling; class-conditional pools come from rejection sampling.
- Feature-profile groups are leakage safeguards, not patient identifiers. Kidney groups are very unequal in size.
- The locked fold was already used by the 2026-10-19 study; it is locked only with respect to the choices made in this rebuild.
