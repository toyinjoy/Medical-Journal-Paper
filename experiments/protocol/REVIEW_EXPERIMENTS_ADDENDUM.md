# Reviewer-anticipation experiments (addendum)

Written 2026-12-07, before any result of these analyses existed. They answer
three objections an internal review expects from journal reviewers:
(1) SepAware is compared only with random selection, not with other
post-generation curation methods; (2) there is no privacy evaluation although
curated records may lie closer to real ones; (3) only one generator (CTGAN) is
used, so "train longer or use a better generator" is unanswered. Nothing here
changes the primary, nested, TabPFN, mechanism, imputation or BRFSS analyses.
Results are reported whatever they show.

The only things looked at before writing this file were timing smoke tests of
the TabDDPM implementation on the locked training partition (fit time and
sampling time; no synthetic data was evaluated, no test fold was read).

## Fixed elements (all experiments)

- Tasks: `vigitel_obesity`, `vigitel_smoking`, `kidney_mortality`,
  `covid_mortality`.
- Split: stage `locked` (train folds 1-4, test fold 0), same partitions.
- 3 generator seeds; fivefold class-conditional candidate pool (methods
  sizing: 5 x class quota); class quotas = real training class counts;
  Standard = random quota (per-class prefix of the shuffled pool).
- SepAware frozen (`sepaware`: R, S, A epsilon-Pareto with diversity repair).
- Classifiers LR / RF / CatBoost; synthetic-only grouped 3-fold OOF threshold
  rule (`fit_with_training_threshold`), refit on the full synthetic set,
  one evaluation on the test fold.
- Seeds from `stable_seed`; the CTGAN pools, geometry and Standard / SepAware
  selections are those of the nested run (`run_nested.py`), and reproduction is
  checked against its saved logistic-regression probabilities.
- Inference for every pairwise contrast: mean paired difference over the 9
  (seed, classifier) pairs; two-sided record-level prediction-swap test
  (10,000 permutations); feature-group bootstrap 95% CI (5,000 replicates);
  Holm across the 4 tasks within each contrast x metric. Primary metric
  minority-class F1; secondary macro-F1 (same tests) and AUPRC (mean paired
  difference and exact Wilcoxon signed-rank over the 9 pairs, because the
  swap test is defined on binary predictions).

## Experiment 1: competing curation methods on the same CTGAN pools

CTGAN, 30 epochs, the same pools as Standard and SepAware. Every method
selects exactly the per-class quota from the same methods-sized pool unless
stated. All real-data models are fitted on the real training partition only.

(a) `label_agree` - label agreement / relabeling filter. Real-data scorer: the
    cross-fitted, class-balanced random forests already used in SepAware's
    confidence term (3 forests x 100 trees, each fitted on two of three real
    training group folds; mean probability). A candidate agrees if the scorer
    gives its generated label probability >= 0.5. Per class, agreeing
    candidates are taken in pool order (a random order) to the quota; if fewer
    agree than the quota, the shortfall is filled with the highest-probability
    non-agreeing candidates (shortfall reported).
    `relabel` (secondary) - Standard's records with labels replaced by the
    scorer's label (probability >= 0.5); class counts therefore differ from the
    quotas and are reported.

(b) `alpha_precision` - alpha-precision support filter (Alaa et al., ICML
    2022), nonparametric k-NN implementation. Features z-scored with real
    training means and SDs; Euclidean distance; k = 5; alpha = 0.95. For each
    class, the alpha-support of the real records of that class is the union of
    balls centred on those records with radius equal to their 5-NN distance
    within the class, after discarding the 5% of records with the largest radii
    (the least dense, so that the support has mass about alpha). A candidate's
    fidelity score is min_j d(x, r_j) / radius_j over retained real records j of
    its generated class; it is inside the support if the score <= 1. Per class,
    inside candidates are taken in pool order to the quota (pure filter);
    shortfall filled by ascending score.
    `alpha_top` (secondary) - per class, the quota candidates with the lowest
    fidelity score ("most faithful").

(c) `cllm` - confidence / aleatoric-uncertainty curation (Seedat et al., ICML
    2024, CLLM, using the Data-IQ learning-dynamics scores). Real-data model:
    CatBoost with the downstream settings (300 iterations, depth 4, learning
    rate 0.05) and balanced class weights, fitted on the real training
    partition; checkpoints every 10 iterations (30 checkpoints). For each
    candidate, p_e = checkpoint-e probability of its generated label;
    confidence = mean_e p_e; aleatoric uncertainty = mean_e p_e (1 - p_e).
    "Easy" candidates: confidence >= 0.5 and aleatoric uncertainty <= the
    median among the candidates of the same class. Per class, easy candidates
    are taken in pool order to the quota; shortfall filled by descending
    confidence. (Adaptation: CLLM thresholds are applied per class so that the
    quota rule of this study holds; balanced weights keep 0.5 meaningful for
    the minority class.)

Contrasts (minority-F1 primary): each baseline vs Standard, and SepAware vs
each baseline. Primary comparison set: SepAware vs `label_agree`,
`alpha_precision`, `cllm` (Holm across the 4 tasks within each). Also
reported: selection overlap with SepAware and with Standard, and class balance
of `relabel`.

Secondary, if computing time allows: the same methods in the outer folds of
the nested design (stages `locked`, `outer1`-`outer4`, all records tested
once), with the same tests on the pooled outer-fold predictions.

## Experiment 2: privacy of curated vs random selections

Computed for every selection of Experiment 1 (Standard, SepAware, each
baseline) on the locked split, per task and seed (and for the Experiment 3
selections as a secondary analysis).

Primary - Disclosure Protection score as in Omole et al. (Section 4.3):
SDMetrics 0.33.0 `DisclosureProtection` (CAP, Hittmeir et al. 2020),
score = min(CAP protection / baseline protection, 1), where the baseline is
the protection of uniformly random data (1 - 1/number of sensitive-value
combinations). Real data = the real training partition (the records whose
attributes could be disclosed); synthetic data = the selected training set.
Columns with more than 10 distinct training values are discretized into 10
bins (SDMetrics default). Known columns (attacker background knowledge,
demographic or administrative attributes) and sensitive column (the health
outcome):

| task | known | sensitive |
|---|---|---|
| vigitel_obesity | age, sex, years_schooling | desfecho (obesity) |
| vigitel_smoking | q6 (age), q7 (sex), civil, q8_anos (schooling) | fumante |
| kidney_mortality | baseline_active_days, diagnosis_count, hospitalization_count | death_365d |
| covid_mortality | idade, sexo, n_comorbidades | obito |

Secondary CAP variant (strong attacker): all predictors known, sensitive =
outcome, `generalized_cap` (closest-match CAP, defined when no exact key match
exists). Reference: the same scores with the real test fold used as the
"synthetic" set (new real people from the same population).

Reported as in the earlier paper: mean and 95% CI (t-interval over the 3
seeds) per task and method; and the paired difference SepAware - Standard
(and baseline - Standard) per task with a t-interval over seeds and over all
12 task-seed pairs, plus an exact Wilcoxon signed-rank test over the 12 pairs.

Secondary - distance-based membership inference: members = real training
records, non-members = real test-fold records; attack score = minus the
distance to the closest synthetic record (z-scored features, Euclidean);
attack AUC (0.5 = no membership signal). Also for the 256 SepAware prototype
records (128 per class, used by the realism term) vs non-members, because the
selector looks at them directly. Diagnostics: median distance to closest
training record (DCR), fraction of synthetic records exactly matching a
training record, and the share of synthetic records closer to a size-matched
random subsample of training records than to the test fold (0.5 = no
memorization signal; ties count one half).

Interpretation thresholds (fixed now): a privacy cost of curation is called
material if the mean Disclosure Protection score is lower than Standard's by
more than 0.05 (5 points on the earlier paper's 0-100 scale) or the
membership-inference AUC exceeds Standard's by more than 0.05.

## Experiment 3: diffusion generator (TabDDPM) at several training budgets

Generator: TabDDPM (Kotelnikov et al., ICML 2023) as implemented in synthcity
0.2.12 (`ddpm` plugin, class-conditional: `is_classification=True`), in a
separate virtual environment (`.venv-ddpm`, torch 2.2.2) so the main
environment is unchanged. Library defaults except: training budget; batch
size 1024 (default); 1,000 diffusion timesteps (default); MLP denoiser
(default); quantile encoder for continuous columns (default). The generator
sees the real training partition (median-imputed predictors, as for CTGAN).

Budgets, in optimizer steps (synthcity's `n_iter` counts epochs; epochs =
ceil(steps / batches per epoch)): 500, 2,000, 8,000 and 30,000 steps, from
clearly under-trained to the upper end of the TabDDPM tuning range. Fit and
sampling wall-clock times are recorded (single thread).

Pool: class-conditional sampling with the label as the condition (exact, no
rejection), 5 x quota rows per class, decoded with the plugin's encoder and
post-processed exactly like the CTGAN pools (numerical values clipped to the
training range, binary fields rounded to {0, 1}, each class shuffled with the
fixed permutation seed + label + 17). The model's raw output is used without
synthcity's constraint-based rejection loop, which would act as an
unreported filter.

At each budget: Standard (random quota) vs SepAware (frozen configuration,
geometry and selection seeds derived as for CTGAN with the budget appended),
same classifiers, threshold rule and inference (Holm across tasks within each
budget). Reference: train-on-real with the same classifiers and threshold rule
(saved locked-stage predictions of the cut-off analysis, regenerated if
absent), and CTGAN-30 Standard / SepAware on the same split. Question: does
curation still help when the generator is a well-trained diffusion model?
The trend over budgets of the SepAware - Standard difference is described; no
formal trend test.

## Outputs

Scripts: `code/scripts/run_review_curation.py` (Experiments 1 and 2),
`code/scripts/run_review_ddpm_generate.py` (TabDDPM pools, separate venv),
`code/scripts/run_review_ddpm.py` (Experiment 3 evaluation),
`code/scripts/analyze_review.py` (all tests). Summary CSVs and
`REPORT.md` in `results/rebuild/review/`. Per-record predictions and pools stay
in git-ignored folders.
