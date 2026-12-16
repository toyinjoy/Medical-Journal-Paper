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

## End-to-end example on public data (BRFSS 2023)

<!-- Marcos review item 23 -->
BRFSS is public, so reviewers can run the whole pipeline without restricted data.

1. Download the 2023 BRFSS annual data, SAS transport format, from the CDC:
   `https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip`.
   The file used here had SHA-1 `ce441d71231e85e73170ef0690f3e4771766b986`. The CDC may reissue the file; check the hash before you run.
   Unzip it to `$SEPAWARE_DATA_ROOT/BRFSS_2023/LLCP2023.XPT`.
2. Build the two extracts. The script checks the resulting SHA-1 values recorded in `configs/experiment_manifest.yaml`:
   ```sh
   python -I code/scripts/prepare_brfss.py "$SEPAWARE_DATA_ROOT/BRFSS_2023/LLCP2023.XPT"
   ```
3. Run the replication (5 outer folds × 3 seeds, frozen configuration; about 25 min on 7 cores), then analyse it:
   ```sh
   SEPAWARE_REBUILD_OUT=results/brfss .venv/bin/python code/scripts/run_nested.py \
       --tasks brfss_obesity brfss_smoking --stages locked outer1 outer2 outer3 outer4
   .venv/bin/python code/scripts/analyze_brfss.py
   ```
4. Run the selector comparison on BRFSS (Table `tab:selector`):
   ```sh
   SEPAWARE_REBUILD_OUT=results/brfss .venv/bin/python code/scripts/run_selector_comparison.py --tasks brfss_obesity brfss_smoking
   SEPAWARE_REBUILD_OUT=results/brfss .venv/bin/python code/scripts/analyze_selector_comparison.py \
       --tasks brfss_obesity brfss_smoking --strongest confidence_only
   ```

The outputs should match `results/brfss/` to the printed precision.

## All analyses in the manuscript

| Analysis | Protocol (`experiments/protocol/`) | Run | Analyse | Output |
|---|---|---|---|---|
| Development and locked | `REBUILD_PROTOCOL.md` | `run_pipeline.py --stage dev/locked` | `analyze_pipeline.py dev/locked` | `results/rebuild/{dev,locked}` |
| Nested CV | nested addendum | `run_nested.py` | `analyze_nested.py` | `results/rebuild/nested` |
| BRFSS | `BRFSS_REPLICATION_PROTOCOL.md` | see above | `analyze_brfss.py` | `results/brfss` |
| Augmentation | augmentation addendum | `run_augmentation.py --stage locked` | `analyze_augmentation.py` | `results/rebuild/locked/augmentation` |
| TabPFN | TabPFN addendum | `run_tabpfn.py` (and `--trtr`) | `analyze_tabpfn.py` | `results/rebuild/tabpfn` |
| Mechanism | mechanism addendum | `run_mechanism.py` | `run_mechanism.py --analyze` | `results/rebuild/mechanism` |
| Missing data | imputation addendum | `run_imputation.py` | `run_imputation.py --analyze` | `results/rebuild/imputation` |
| Further selectors, privacy, TabDDPM | reviewer-anticipation addendum | `run_review_curation.py`, `run_review_ddpm.py` (separate venv `.venv-ddpm`, synthcity 0.2.12) | `analyze_review.py` | `results/rebuild/review` |
| Confirmatory TabDDPM (COVID-19 outer folds 1-4; training-size curve) | `CONFIRMATORY_DIFFUSION_PROTOCOL.md` | `run_confirm_ddpm_generate.py --export` (main venv), `run_confirm_ddpm_generate.py` (`.venv-ddpm`), `run_confirm_ddpm.py` | `analyze_confirm_ddpm.py` | `results/rebuild/confirm_ddpm` |
| Smoking variable-type correction (Marcos item 18): frozen vs corrected types, paired on the same pools | `SMOKING_TYPES_ADDENDUM.md` | `run_smoking_types.py` | `analyze_smoking_types.py` | `results/rebuild/smoking_types` |
| SimpleTableDiffusion v1/v2 vs CTGAN vs real (smoking; nested tuning) | `STD_V2_PROTOCOL.md` | `run_std.py --phase tune / choose / outer` | `analyze_std.py` | `results/rebuild/std` |
| Selector comparison | `SELECTOR_COMPARISON_PROTOCOL.md` | `run_selector_comparison.py` | `analyze_selector_comparison.py` | `results/rebuild/selector`, `results/brfss/selector` |
| Review audits (Dec 2026) | none: descriptive re-analysis of saved outputs | `code/scripts/audit_*.py` | same | `results/rebuild/audit` |
| Manuscript tables | none | `code/manuscript/make_appendix_tables.py`, `make_review_tables.py`, `make_figures.py` | none | `tables/`, `figures/` |

Provenance of every analysis, with commit and run times, is in `docs/PROVENANCE_TIMELINE.md`. The algorithm is specified step by step in `docs/SEPAWARE_PSEUDOCODE.md`.

## What is and is not distributed

- Committed: code, manifests (SHA-1 of every source file, SHA-256 of every fold vector), dated protocols, seeds (derived as above), per-model-pair aggregate results and scripts for every table and figure.
- Not committed: source data and per-record predictions (`results/rebuild/_predictions/`, git-ignored because they contain test labels). The COVID-19 registry and kidney cohort are restricted; only aggregate results are shared. Vigitel microdata are public from the Brazilian Ministry of Health, but the extracts used here were supplied by the authors' institution. TODO(Joy): confirm whether the Vigitel extracts can be redistributed.
- TabPFN: package `tabpfn` 10.3.0, classifier checkpoint v2.6 (downloaded on first use).
