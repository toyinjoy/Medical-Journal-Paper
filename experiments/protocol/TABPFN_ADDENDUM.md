# TabPFN as a fourth downstream classifier (sensitivity analysis)

Written 2026-11-26, before any TabPFN result on these tasks existed. It adds
nothing to, and changes nothing in, the frozen primary analysis (LR, RF,
CatBoost) or the nested-CV analysis.

## Why

Reviewers may ask whether the SepAware gain depends on the three fixed
classifiers. TabPFN is a pretrained tabular foundation model that often beats
tuned gradient boosting on small tables, so it is a strong, independent check.
It could make Standard CTGAN data look better (a strong learner might extract
signal from noisier rows) or worse.

## Fixed

- Training sets: exactly the Standard and frozen `sepaware` synthetic training
  sets of the five outer splits of the nested CV (stage `locked` and
  `outer1`..`outer4`), 3 generator seeds, 30 epochs. Pools, geometry and
  selection are regenerated with the same seeds and one thread. Reproduction
  is checked by refitting logistic regression and comparing its test
  probabilities with the saved nested-CV predictions; units that do not
  reproduce are reported, not dropped.
- Classifier: `tabpfn` 10.3.0, weights `tabpfn-v2.6-classifier-v2.6_default.ckpt`
  (SHA-256 0578fa56...206a), CPU, `n_estimators=8`, other settings default,
  `random_state` = the unit's classifier seed (+ inner index for OOF fits, as for
  the other classifiers). No tuning.
- Threshold: the same synthetic-only grouped 3-fold OOF rule as every other
  classifier (max minority-F1, predicted positive rate in [0.5, 2] x
  prevalence).
- Reference: TabPFN trained on the real training rows of the locked split,
  same threshold rule (TRTR), seed 0.

## Analysis

Per task, pooled outer-test predictions (every patient once), frozen SepAware
vs Standard:

1. TabPFN alone (3 seed pairs): mean minority-F1 difference, record-level
   joint prediction-swap test (10,000), feature-group bootstrap 95% CI (5,000),
   Holm across the four tasks; macro-F1 and AUPRC differences.
2. All four classifiers (12 seed-classifier pairs): the same, plus an exact
   Wilcoxon signed-rank test over the 12 pairs for minority-F1 and macro-F1,
   Holm across tasks.
3. Locked fold only, TabPFN alone, with the TRTR reference.

Reported as a sensitivity analysis whatever the result. Nothing is tuned after
these outputs exist.
