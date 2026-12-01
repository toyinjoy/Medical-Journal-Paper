# Missing-data sensitivity analysis (addendum)

Written 2026-12-01, before any result of this analysis existed, in response to
the co-author review note asking what supports training-median imputation.
It changes nothing in the primary, nested, TabPFN, mechanism or BRFSS analyses.

## Why

Three tasks have missing predictor values (all other tasks have none):

- Vigitel obesity: `dislipidemia` 46.8% missing, `ati_livre` 21.3%,
  `years_schooling` <0.1%; outcome prevalence differs by missingness
  (dyslipidemia missing 18.2% vs observed 16.0%; leisure activity missing
  13.2% vs observed 18.1%).
- BRFSS obesity: 9 predictors with missing values, up to 12.7%.
- BRFSS smoking: 14 predictors with missing values, up to 17.2%.

The primary analysis imputes the training-partition median (for a binary
predictor, its most frequent value). Because missingness is related to the
outcome, single-value imputation discards information and could change the
SepAware effect.

## Fixed

- Tasks: `vigitel_obesity`, `brfss_obesity`, `brfss_smoking`.
- Split: stage `locked` (train folds 1-4, test fold 0), same partitions.
- Variant: missing-indicator method. For every predictor with any missing
  value in the training partition, a binary indicator `<name>__missing` (1 = missing in the
  source record) is added as a predictor; the original predictor keeps the
  training-median imputation. Indicators are treated as categorical, and are
  added to the profile-compatibility anchors because all three tasks use all
  predictors as anchors.
- Everything else frozen: CTGAN 30 epochs, 3 generator seeds, fivefold pool,
  frozen SepAware (with diversity repair), LR / RF / CatBoost, synthetic-only
  OOF threshold rule, same seed derivation.
- Reference: the saved median-only predictions of the same stage and seeds.

## Analysis

Per task: SepAware minus Standard minority-class F1 and macro-F1 under the
indicator variant (9 seed-classifier pairs; record-level prediction-swap test,
10,000 permutations; feature-group bootstrap 95% CI), shown next to the
median-only result. The conclusion "imputation choice does not change the
SepAware effect" is drawn if the indicator-variant difference has the same
sign, its CI excludes zero, and it lies within the median-only CI.
Reported whatever the result.
