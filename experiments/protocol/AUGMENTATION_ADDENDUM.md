# Addendum: balanced augmentation with a tuned cut-off

Written on 2026-11-24, before any augmentation run in the rebuilt pipeline.
This is a secondary analysis requested after the TSTR locked results were
seen. The locked fold is therefore not fresh for this question; the design
below is fixed before augmentation results exist on any fold.

## Question

When real training data are balanced with synthetic minority rows and every
model uses the same tuned cut-off, does macro-F1 (and minority-F1) on held-out
real data improve over training on real data alone?

## Design

- Tasks, partitions, seeds, CTGAN budget (30 epochs), candidate pool and
  classifiers (LR, RF, CatBoost; unweighted) are those of the TSTR rebuild.
  The CTGAN pool for each seed is the same pool used by the TSTR unit.
- Augmentation quota: d = n0 - n1 synthetic minority rows, so the augmented
  training set has equal class counts. No synthetic majority rows are added.
- Conditions (training data -> same held-out real test fold):
  1. Real-only: the existing TRTR result (unweighted).
  2. Standard CTGAN augmentation: real + the first d rows of the shuffled
     minority pool (random rows).
  3. SepAware augmentation: real + d minority rows chosen by the frozen
     SepAware selector (Pareto R/S/A + 80% diversity repair) from the same pool.
  4. Reference, no generator: real + d minority rows resampled from the real
     training minority with replacement (random oversampling).
  5. Reference, no generator: real-only with balanced class weights.
- Cut-off (identical rule for every condition): grouped 3-fold out-of-fold
  predictions on the **real** training rows only (same folds as TRTR). In each
  inner fold the model is fitted on the other real folds plus the extra rows;
  the threshold maximizes OOF minority-F1 within a predicted-positive rate of
  [0.5, 2] x real training prevalence. Oversampled rows are drawn inside each
  inner fold. CTGAN rows are fixed (the generator was fitted on all training
  rows), which can make the cut-off slightly optimistic for conditions 2-3.
- Endpoints: macro-F1 and minority-F1, both reported.
- Inference: 9 matched pairs per task (3 generator seeds x 3 classifiers),
  Wilcoxon signed-rank (exact, two-sided), Holm across the four tasks within
  each comparison x metric. Comparisons: SepAware-aug vs Real-only,
  Standard-aug vs Real-only, SepAware-aug vs Standard-aug, SepAware-aug vs
  SepAware-TSTR.
- Stages: development (folds 2-4 -> fold 1) and locked (folds 1-4 -> fold 0),
  both reported. No choice is made from either.
