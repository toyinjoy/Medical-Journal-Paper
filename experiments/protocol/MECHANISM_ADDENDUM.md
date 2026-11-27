# Coverage, replacement and task-difficulty diagnostics (locked split)

Written 2026-11-26, before these diagnostics were computed with the rebuilt
pipeline. The October manuscript reported coverage and progressive-replacement
values from audit packages outside this repository; this addendum recomputes
them from the frozen pipeline so that every reported number is reproducible.
Nothing here changes the primary analysis.

## Units

Locked split (train folds 1-4, test fold 0), 30 CTGAN epochs, 3 generator
seeds, methods-sized pool (5 x class quota), Standard and frozen `sepaware`
selections regenerated with the run seeds. Reproduction is checked against the
saved logistic-regression probabilities of the nested-CV run.

## 1. Minority-class coverage (synthetic positives vs real training positives)

Features are z-scored with real-training means and SDs; Euclidean distance;
k = 5. For each selection (Standard, SepAware) and for the whole minority pool:

- k-NN precision and recall (Kynkaanniemi et al., 2019);
- density and coverage (Naeem et al., 2020);
- diversity ratio (mean pairwise distance relative to Standard);
- distance to closest real training record (DCR, median) and fraction of exact
  real-record matches (privacy-relevant descriptors, not a privacy test).

## 2. Progressive replacement

For f in {0, 0.25, 0.5, 0.75, 1}, each class's training set contains round(f q)
rows drawn at random (seeded) from the SepAware selection and the remaining
rows drawn from the Standard rows not already included. f = 0 is Standard and
f = 1 is SepAware. LR, RF and CatBoost are trained with the synthetic-only
threshold rule and evaluated once on the locked test fold (minority-F1,
macro-F1, AUPRC). Per task, the per-pair least-squares slope of minority-F1 on
f is tested against zero with an exact two-sided Wilcoxon signed-rank test
over the 9 seed-classifier pairs, Holm across tasks.

## 3. Task difficulty descriptors (real training data)

Prevalence, events per predictor, and class overlap as the fraction of real
positives whose 5 nearest real neighbours are mostly negative (a k-disagreeing
neighbours measure, Lorena et al., 2019), plus Standard CTGAN TSTR AUPRC
relative to prevalence. These describe the tasks; they are not tested.
