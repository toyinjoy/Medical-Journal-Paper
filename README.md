# SepAware CTGAN curation study

This repository supports the manuscript **“Separability-Aware Curation of Synthetic Health Data: Conditional Utility, Coverage, and Calibration in Minority-Class Prediction.”** The paper asks a deliberately narrow question: when the generator and candidate pool are fixed, can post-generation curation improve synthetic-to-real minority classification? CTGAN is a controlled infrastructure component, not a model-comparison factor.

The outcome tasks are Vigitel obesity, COVID-19 hospital mortality, Vigitel current smoking, and kidney-cohort 365-day mortality. The two Vigitel tasks share one surveillance source and are not independent cohorts.

## Pipeline (Generate–Curate–Decide)

`code/src/sepaware/` implements the method in `sections/03_methods.tex`; `code/README.md` gives commands.

| Stage | Module | What it does |
|---|---|---|
| Data, partitions | `study.py`, `data.py` | Hash-checked sources; five-way stratified group split (fold 0 locked, fold 1 development test, folds 2–4 development training) |
| Generate | `generate.py` | CTGAN, three seeds, class-conditional pool of 5× each class quota |
| Curate | `selection.py` | Prototype realism, cross-fitted separability, profile compatibility, 100³ epsilon-Pareto order, 80% diversity repair, ablations |
| Decide | `evaluation.py` | LR / RF / CatBoost trained on synthetic rows; threshold from synthetic out-of-fold predictions; TRTR and chance references |
| Inference | `statistics.py` | Record-level prediction-swap permutation test, feature-group bootstrap, Holm |

`code/scripts/verify_legacy_equivalence.py` reruns the configuration that produced `results/ctgan_locked/` and reproduces its pools, thresholds and locked-test predictions exactly, without reading locked outcomes.

## Evidence

- `experiments/protocol/REBUILD_PROTOCOL.md`: the protocol, committed before any development or locked run.
- `experiments/protocol/dev_decision.json`: the development-fold choice of generator budget and SepAware variant, committed before the locked run.
- `results/rebuild/dev/`, `results/rebuild/locked/`: development and locked results (all budgets, variants, TRTR, chance references, overlap, timing, comparison with the original lock). `results/rebuild/REPORT.md` summarizes them.
- `results/ctgan_locked/`: the original 2026-10-19 locked results reported by the previous manuscript (`archive/manuscript_v1/`).
- `results/rebuild/_predictions/` (not committed): per-record predictions with test labels, needed only to recompute the permutation tests.
- `results/run_units.tar.gz`: the per-run outputs (`units/` folders of the development, locked, nested, TabPFN, mechanism, imputation and BRFSS runs; 1,921 files). They are stored as one archive so the repository stays under Overleaf's file limit. Restore them in place with `tar -xzf results/run_units.tar.gz` before rerunning or re-analyzing those runs.

## Repository map

- `main.tex`, `sections/`, `tables/`, `figures/`, `references.bib`: manuscript (version 2; supplementary results are in its appendix).
- `code/manuscript/`: scripts that regenerate the manuscript's appendix tables and figures from `results/`.
- `archive/manuscript_v1/`: previous manuscript, with the co-author review notes kept as LaTeX comments.
- `code/`: package, scripts, tests, manifest.
- `experiments/protocol/`: protocol and decisions.
- `results/`: evidence described above.
- `review/`: pre-submission reviewer report and suggested edits (not merged).
- `archive/`: v0.1 pipeline and results, unused figures/tables, notes (see `archive/README.md`).
- `CHANGELOG.md`, `MANUSCRIPT_UNRESOLVED_COMMENTS.md`, `docs/PAPER_EVIDENCE_SCOPE.md`.

## Manuscript

```sh
python code/manuscript/make_appendix_tables.py
python code/manuscript/make_figures.py
tectonic main.tex
```

Ethics identifiers, funding, competing interests, CRediT roles, data-access wording, and a permanent repository license/URL still need author confirmation before submission.
