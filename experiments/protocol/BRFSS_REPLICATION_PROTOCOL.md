# External replication on BRFSS 2023

Written 2026-11-26, after downloading the data and listing its variable names,
and before any model was fitted or any outcome-related result was computed on
BRFSS. Committed to the repository before the run.

## Purpose

The locked partition of the four original tasks had been evaluated in an
earlier implementation, and folds 1-4 were used during method development;
the two Vigitel tasks also share one source. BRFSS has not been used at any
point of this study. Running the frozen method once, unchanged, on BRFSS
obesity and current smoking tests whether the Vigitel results replicate in an
independent survey from a different country.

## Data

Behavioral Risk Factor Surveillance System (BRFSS) 2023, Centers for Disease
Control and Prevention, public file `LLCP2023XPT.zip` (SHA-1
ce441d71231e85e73170ef0690f3e4771766b986). Extracts are built by
`code/scripts/prepare_brfss.py`. Don't-know/refused/not-asked codes are set to
missing (training-median imputation in the pipeline); survey weights are not
used, as for Vigitel.

## Tasks (predictor domains mirror the Vigitel tasks where BRFSS 2023 has them)

- **BRFSS obesity**: outcome BMI >= 30 kg/m2 (`_BMI5CAT` = 4) versus BMI < 30.
  11 predictors: age, sex, current smoking, former smoking, no leisure-time
  physical activity, meets aerobic guideline, meets muscle-strengthening
  guideline, diabetes, hypertension, high cholesterol, education. BRFSS 2023
  has no diet module, so the four Vigitel diet indicators have no counterpart.
- **BRFSS current smoking**: outcome current smoker (`_RFSMOK3` = 2) versus not.
  16 predictors: age, sex, marital status, education, income, home tenure,
  employment, adults in household, binge drinking, heavy drinking, no
  leisure-time physical activity, meets aerobic guideline, diabetes,
  hypertension, fair or poor self-rated health, health insurance. No tobacco,
  e-cigarette, cannabis or smoking-related disease variables are used.

Each task: a class-stratified sample of 5,000 respondents with an observed
outcome (same sampling routine and seed as the Vigitel tasks), then the same
five-way stratified group partition on exact feature profiles.

## Method (frozen, no changes)

Exactly the locked configuration: CTGAN 30 epochs, 3 generator seeds, 5 x
class-quota pool, Standard CTGAN versus frozen SepAware (Pareto R/S/A with 80%
diversity repair; profile compatibility over all predictors, as for the other
tasks without clinical anchors), LR / RF / CatBoost, synthetic-only grouped OOF
threshold. Run with `code/scripts/run_nested.py` on the five outer splits only
(stages `locked`, `outer1`..`outer4`); no inner loop, because nothing is
selected. The other configurations computed by the runner are descriptive.

## Primary analysis and success rule

Per task, outer-fold predictions pooled so that every respondent is tested
once per seed and classifier (9 pairs). Primary: frozen SepAware vs Standard,
mean minority-class F1 difference; record-level joint prediction-swap test
(10,000 permutations), Holm across the two BRFSS tasks; feature-group bootstrap
95% CI (5,000). Replication succeeds for a task if the difference is positive,
at least 6 of 9 pairs favor SepAware and Holm-adjusted p < 0.05.

Secondary: macro-F1 and AUPRC (exact Wilcoxon, Holm), per-fold differences,
group-level swap test, train-on-real reference (same classifiers and threshold
rule, real training rows) and chance references. Results are reported whatever
their direction.
