# Pre-experiment audit

## Scope and repository state

- Repository: `Medical-Journal-Paper`
- Audited commit: `89898a7fd75b8d8b59c5aef2a06612e6872ee3ec`
- Initial Git status: clean (`## main...origin/main`)
- Isolation rule: all work for this study is confined to `experiments/sepaware_improvement_study/`.
- Protected artifacts: no manuscript, Overleaf, LaTeX, paper PDF, existing paper table, or existing paper figure will be modified.

## Current SepAware implementation

The authoritative selection implementation is `code/src/sepaware/selection.py`. For candidate \(\tilde{x}\) with generated label \(y\), it computes

\[
S(\tilde{x}) = R(\tilde{x}) + \lambda_{\mathrm{sep}}\left[0.5M(\tilde{x}) + 0.5P(\tilde{x})\right] + \lambda_{\mathrm{anchor}}A(\tilde{x}),
\]

where each component is mapped to `[0,1]` using a median/MAD robust z-score, clipped at three robust standard deviations. The current study sets \(\lambda_{\mathrm{sep}}=1\) and \(\lambda_{\mathrm{anchor}}=0\).

- **Realism:** `1 - robust_unit(d_nearest_real)`, where the nearest neighbor search includes all real training records, irrespective of outcome class.
- **Margin:** `robust_unit(d_nearest_opposite_class - d_nearest_same_class)`.
- **Classifier probability:** the probability assigned to the candidate's generated class by a random forest with 300 trees, minimum leaf size 3, balanced class weights, and one CPU thread.
- **Separability:** equal-weight average of the normalized neighbor margin and normalized classifier probability.
- **Anchor term:** zero in the current strengthened experiment.

## Distance and feature preprocessing

The current score uses Euclidean distance after a fold-fitted `ColumnTransformer`:

- numerical variables: `StandardScaler`, fitted on the outer training fold;
- categorical variables: dense one-hot encoding with unknown categories ignored, fitted on the outer training fold;
- mixed distance: ordinary Euclidean distance in the concatenated standardized-numeric and one-hot-categorical space;
- missing values: numeric medians and categorical modes learned from the outer training fold before scoring and generation; the kidney event-count task uses structural zeros by construction.

Because a categorical field with many one-hot columns contributes through its encoded block, the current metric does not explicitly equalize numerical and categorical blocks or individual categorical variables.

## Leakage and confidence audit

- All preprocessing, generator fitting, candidate scoring, and training-set resampling occur inside the outer training fold.
- The held-out fold is used only for final predictive evaluation and diagnostics that explicitly compare training members with held-out nonmembers.
- Realism currently uses all outer-training records, not same-class records.
- The scoring random forest fits on the complete outer training fold and predicts candidate records. Its candidate probabilities are out-of-sample with respect to the generated candidates but are **not cross-fitted estimates of the real training records**. The implementation therefore represents in-sample model fitting at the training-fold level, not an out-of-fold confidence model.
- No inner split tunes \(\lambda_{\mathrm{sep}}\) in the current implementation.

## Ranking and diversity

- Candidates are ranked in descending scalar `score` order.
- Exact score ties are broken by ascending stable `candidate_index` using stable mergesort.
- Selection is quota-based by generated class in TSTR and positive-class-only in augmentation.
- The current selector has no diversity reward, minimum-distance constraint, cluster representation rule, or boundary quota.
- Diversity is measured after selection but does not affect selection.

## Candidate pool and generator settings

- Candidate-pool multiplier: 5x in the full study.
- The final selected count is fixed: augmentation adds enough positive records to balance the training fold; TSTR preserves each training-fold class count.
- Augmentation implementation (`experiments/run_strengthened_experiments.py`) uses 100 epochs in `--mode full`, even though the manifest records 30 epochs. The committed full augmentation outputs therefore follow the executable's 100-epoch setting.
- TSTR implementation (`code/scripts/run_tstr.py`) uses the manifest setting of 30 epochs.
- CTGAN uses outcome-conditional rejection sampling. TVAE uses a class-conditional model because SDV 1.17.2 lacks native conditional TVAE sampling.

## Cross-validation protocol

- Three repeated stratified five-fold partitions.
- Partition seeds: 42, 43, and 44.
- Three downstream classifiers: logistic regression, random forest, and CatBoost.
- Standard and SepAware variants share the same generator candidate pool within a fold.
- Predictive comparisons therefore have 45 fold-classifier rows per task and condition, but dependence-aware inference averages classifiers within each repeated-CV fold and applies the Nadeau-Bengio correction to 15 fold summaries.
- The two Vigitel tasks share a surveillance source and must not be interpreted as independent external cohorts.

## Authoritative outputs and regime separation

The repository README designates `results/raw/` fold-level files as authoritative.

### Augmentation

- `results/raw/predictive_metrics_long.csv`: authoritative fold-level predictive metrics for real-only, conventional baselines, standard generators, and SepAware generators.
- `results/raw/synthetic_diagnostics_long.csv`: authoritative augmentation diagnostics for standard and SepAware generator conditions.
- `results/raw/*_checkpoint.csv`: recovery artifacts, not preferred when the completed long-form output exists.

### TSTR

- `results/raw/tstr_fold_metrics.csv`: authoritative fold-level TSTR predictive metrics.
- `results/raw/tstr_diagnostics.csv`: authoritative fold-level TSTR diagnostics.
- TSTR checkpoint files are recovery artifacts.

Augmentation and TSTR outputs use separate files and must remain separate in analysis and reporting.

## Baseline output gaps relevant to this study

The current authoritative result files contain fold-level metrics, seeds, and aggregate generator runtime, but they do not export row-level held-out predictions, selected candidate indices, complete software-version metadata, peak memory, or candidate shortfall logs. The isolated study must add these without changing the current implementation or overwriting existing outputs.

## Audit conclusion

The current method combines all-class realism, same/opposite-class neighbor margin, and a training-fold random-forest confidence term under standardized Euclidean geometry. It uses fixed top-score selection with a 5x pool and fixed \(\lambda_{\mathrm{sep}}=1\). The proposed variants directly address identifiable limitations in the current implementation. Improvement experiments may proceed only in the isolated study directory.
