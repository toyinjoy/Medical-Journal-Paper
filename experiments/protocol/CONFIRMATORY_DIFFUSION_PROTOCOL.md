# Confirmatory protocol: synthetic versus real training under data scarcity (TabDDPM)

Written 13 December 2026, before any run of the experiments below. This file is
committed on its own; the runner and analysis scripts are added in later commits,
and no unit is started before those commits exist. Each run log records the commit
it ran from. Results are reported whatever they show.

## Why this protocol exists

In Experiment 3 of `REVIEW_EXPERIMENTS_ADDENDUM.md` (locked fold only), training on
a TabDDPM pool curated with frozen SepAware beat training on the real data for
COVID-19 mortality, the smallest task (about 267 training patients): minority-class
F1 0.391 vs 0.290 at 30,000 steps (record-level swap, Holm p = 0.020) and 0.389 vs
0.290 at 8,000 steps (p = 0.013). CTGAN-30 with SepAware showed the same direction
on the same fold (0.365 vs 0.290). On the three larger tasks, real-data training was
better or equal.

That comparison was not the question Experiment 3 was designed to answer (real-data
training was a reference there). It comes from one test fold with about 13 deaths,
it was observed at four budgets, and the real-data model on that fold is itself below
the all-positive F1 benchmark (0.398). It is therefore a hypothesis, not a result.
This protocol tests it in two ways:

- **Experiment A** repeats the COVID-19 comparison on the outer folds where TabDDPM
  has never been run.
- **Experiment B** tests the underlying explanation, data scarcity, on two large
  tasks by shrinking their training sets to COVID-like sizes.

## What was known before writing this file

- Experiment 3 results for all four tasks, locked fold (outer fold 0), all four
  budgets: `results/rebuild/review/exp3_ddpm_*.csv`.
- Real-data training (TRTR) predictions and the SepAware-vs-real comparison for
  CTGAN-30 on all five outer folds (cut-off analysis, `results/rebuild/cutoff/`),
  and the CTGAN nested-CV results.
- No TabDDPM model has been fitted on outer folds 1-4 of any task, and no TabDDPM
  model has been fitted on a subsample of any task.

The choice of COVID-19, of 30,000 steps and of the scarcity hypothesis were all
motivated by the locked-fold results. For that reason outer fold 0 is excluded from
the primary analysis of Experiment A (see below).

## Fixed elements (both experiments)

- **Generator.** TabDDPM (Kotelnikov et al., ICML 2023) as in Experiment 3: synthcity
  0.2.12 `ddpm` plugin, class-conditional (`is_classification=True`), library
  defaults (1,000 diffusion timesteps, MLP denoiser, quantile encoder), batch size
  1,024, separate environment (`.venv-ddpm`). **One budget only: 30,000 optimizer
  steps** (epochs = ceil(30000 / ceil(n_train / 1024))). No other budget, no tuning.
- **Pool.** 5 x quota rows per class, sampled with the label as the condition, decoded
  and post-processed exactly as in `code/scripts/run_review_ddpm_generate.py` (clip to
  the training range, round binary fields, shuffle each class with seed + label + 17),
  without synthcity's rejection loop.
- **Seeds.** Three generator seeds per unit (seed index 0, 1, 2).
  Generator seed = `stable_seed(20261124, task, stage, "ddpm_generator", seed_index, 30000)`,
  as in Experiment 3; for subsamples the size is appended (`..., 30000, "n<size>")`.
  The locked-stage COVID-19 pools of Experiment 3 are therefore reproduced, not
  refitted, and are used only in the secondary all-folds analysis.
- **Quotas.** Class quotas equal the real training class counts of the unit (matched
  size: the synthetic training set has as many records per class as the real one).
- **Arms** (all from the same pool within a unit, so arms are paired):
  1. `real`: train on the real training partition (or subsample);
  2. `ddpm_standard`: random quota from the TabDDPM pool;
  3. `ddpm_sepaware`: frozen SepAware (`sepaware`, epsilon-Pareto on R, S, A with
     diversity repair), geometry and selection seeds derived as in Experiment 3 with
     tag `ddpm30000` (plus `n<size>` for subsamples);
  4. `ddpm_confidence` (secondary): confidence alone (`baselines.confidence_only`),
     because the selector comparison found it matched SepAware.
- **Classifiers and threshold.** Logistic regression, random forest and CatBoost
  (`sepaware.evaluation`), threshold chosen by the grouped 3-fold out-of-fold rule of
  `fit_with_training_threshold` on each arm's own training records only, real or
  synthetic. 3 classifiers x 3 seeds = 9 models per arm and test fold. The real arm
  uses classifier seeds derived exactly as in the cut-off analysis.
- **Test data.** The full outer test fold, never subsampled and never used for any
  fitting, scoring or threshold choice.
- **Unscoreable units.** As in Experiment 3: a unit is excluded if an inner fold of
  the threshold rule has no record of one class. Exclusions are reported per unit.
- **Metrics.** Primary: minority-class F1 at the learned threshold. Key secondary:
  AUPRC (`average_precision_score`). Also macro-F1, sensitivity, precision and the
  benchmarks of the audit (prevalence, all-positive F1 = 2p/(1+p), random-classifier
  F1 = p), reported next to every F1.
- **Inference.** Paired differences between arms, with the 9 models kept together:
  group-level paired swap test (whole feature-profile groups swapped, 10,000
  permutations) as the test, and feature-profile-group bootstrap 95% CI (5,000
  replicates) for the mean difference, as in `code/scripts/audit_inference.py`.
  Record-level swap p-values are also reported, labelled descriptive. All intervals
  condition on the fitted generators and models.

## Experiment A: COVID-19 on the untouched outer folds

- **Data.** `covid_mortality`, stages `outer1` ... `outer4` (train on four folds, test
  on the fifth).
- **Units.** 4 outer folds x 3 generator seeds = 12 TabDDPM fits.
- **Primary contrast.** `ddpm_sepaware` minus `real`, minority-class F1, test records
  of outer folds 1-4 pooled (each patient tested once). One contrast, one metric; no
  multiplicity adjustment within Experiment A.
- **Decision rule.** "Training on curated TabDDPM data outperformed training on the
  real data" is stated only if (i) the group-level swap test of the primary contrast
  gives p < 0.05 with a positive difference, **and** (ii) the group-bootstrap 95% CI
  of the AUPRC difference (same arms, same pooled records) lies above zero.
  If (i) holds without (ii), the result is described as a threshold-dependent gain.
  Otherwise the conclusion is "not established", whatever the point estimates.
- **Secondary.** The same contrast with fold 0 added (all five folds, using the
  Experiment 3 pools); `ddpm_standard` vs `real`; `ddpm_confidence` vs `real`;
  `ddpm_sepaware` vs `ddpm_standard`; each arm against the all-positive benchmark;
  per-fold estimates. Holm across these secondary contrasts within each metric.

## Experiment B: training-size curve on two large tasks

- **Tasks.** `vigitel_obesity` and `vigitel_smoking`. Kidney mortality is excluded
  because TabDDPM produced near-zero minority F1 on it at every budget in
  Experiment 3, so it cannot inform the question; COVID-19 is covered by A.
- **Sizes.** n = 250, 500 and 1,000 training records, plus the full training
  partition (reference; about 4,000 records).
- **Subsampling.** Within each outer training partition, one stratified random
  subsample per size (prevalence preserved to the nearest record), nested so that
  the 250 records are inside the 500 and the 500 inside the 1,000: each class of the
  training partition is permuted once with seed
  `stable_seed(20261124, task, stage, "subsample")` + label, and each size takes the
  prefix of that permutation with round(n x class share) records of the class.
  Records are drawn individually, so a feature-profile group may be split by the
  subsample boundary.
  The same subsample is used for the real arm, as the generator's training data,
  and for SepAware's teachers, prototypes and anchors.
- **Folds.** All five outer folds (`locked`, `outer1` ... `outer4`). No TabDDPM model
  has been fitted on any subsample, so fold 0 is untouched for B.
- **Units.** 2 tasks x 3 subsample sizes x 5 folds x 3 seeds = 90 TabDDPM fits, plus
  the full-size reference: 2 tasks x 4 new outer folds x 3 seeds = 24 fits (the
  locked full-size pools of Experiment 3 are reused). 114 fits in total.
- **Primary contrasts.** `ddpm_sepaware` minus `real`, minority-class F1, all five
  folds pooled, for each task at n = 250, 500 and 1,000: six contrasts, Holm-adjusted
  together.
- **Decision rule.** "A scarcity advantage for curated synthetic training" is stated
  only if the n = 250 contrast is positive with Holm-adjusted p < 0.05 in **both**
  tasks, and the AUPRC difference CI lies above zero in both. The size at which the
  difference stops being positive is described, not tested. If the rule is not met,
  the result is reported as "no scarcity advantage at these sizes".
- **Secondary.** The full-size contrast; the other arms as in A; the trend of the
  difference across sizes (described, no trend test); Holm within each metric.

## Diagnostics (secondary, both experiments)

Small training sets and 30,000 steps can lead to memorization. For every selected
synthetic training set: the fraction of records that exactly match a real training
record, median distance to the closest real training record (z-scored features,
Euclidean), and the distance-based membership-inference AUC of Experiment 2
(`review_common.privacy`). Fit and sampling times and the device (CPU or GPU) are
recorded per unit. GPU runs may not be bit-reproducible; arms within a unit share
one pool, so the paired comparisons are unaffected.

## What this protocol does not do

- No other generator, budget, size, selector or task is added to A or B after any
  result is seen. Any further analysis is written as a new, separately committed
  addendum and labelled exploratory.
- No augmentation (real plus synthetic) arm. The earlier augmentation analysis had a
  leakage path (generator and selectors fitted on records later used to choose the
  threshold); a clean version needs generators fitted inside inner folds and is out
  of scope here.
- No claim about clinical use, individual risk or release safety.

## Outputs

- Scripts (later commits): `code/scripts/run_confirm_ddpm_generate.py` (pools,
  `.venv-ddpm`), `code/scripts/run_confirm_ddpm.py` (evaluation),
  `code/scripts/analyze_confirm_ddpm.py` (tests).
- Aggregate results: `results/rebuild/confirm_ddpm/` (summaries, contrasts,
  diagnostics, timing, exclusions, `REPORT.md`).
- Pools, per-record predictions and subsample indices stay in git-ignored folders
  (`results/rebuild/_pools/confirm_ddpm/`, `results/rebuild/_predictions/confirm_ddpm/`).
