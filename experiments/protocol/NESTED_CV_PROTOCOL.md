# Nested cross-validation: refining and confirming SepAware

Written 2026-11-25, before any run described here. Supersedes nothing; it is
an additional, fully automatic analysis of the paper's question.

## Why

1. The locked fold is small (COVID-19: 67 patients, 13 deaths), so one fold
   cannot resolve COVID-19 or kidney.
2. The locked fold has already been looked at (October lock, November rebuild,
   ablations). Choosing an improved SepAware by hand after that would be
   selection on the test set.
3. Nested cross-validation solves both: every patient is tested exactly once,
   and the SepAware configuration for each test fold is chosen by a written
   rule using only the other folds.

## Fixed (identical to the paper)

Tasks, five feature-profile-grouped partitions (manifest hashes), CTGAN
(SDV 1.17.2) at 30 epochs, 3 generator seeds per training set, methods-sized
pool (5 x class quota), class quotas equal to real training counts, LR / RF /
CatBoost, synthetic-only grouped OOF threshold (max minority-F1, predicted
positive rate in [0.5, 2] x prevalence), primary endpoint minority-F1,
secondary macro-F1 and AUPRC.

## Candidate SepAware configurations (closed list)

| id | configuration | motivation |
|---|---|---|
| sepaware | frozen method: Pareto R/S/A + 80% diversity repair | the paper's method |
| sepaware_no_repair | Pareto R/S/A, no repair | repair replaced up to 55% of kidney rows |
| pareto_rs | Pareto R/S + repair | profile term defined only for COVID-19 |
| separability_only | top-ranked by S, no repair | S carried most of the locked ablation gain |
| sepaware_minority | frozen method on the minority class; majority rows as Standard | curation targets minority detection |
| separability_minority | top S on the minority class; majority as Standard | as above |

Standard CTGAN (random rows from the same pool) is the comparator throughout.

## Inner loop (selection), for each outer test fold k = 0..4

- Inner splits: for each other fold j != k, train on the remaining three folds
  and test on j (4 inner splits). CTGAN is refitted for each inner split and seed.
- For each candidate, pool the inner-test predictions over the four j for each
  (seed, classifier) and compute minority-F1 on the pooled records; average the
  nine (seed, classifier) values; subtract the same quantity for Standard.
- Score = mean of that difference over the four tasks.
- Rule: pick the highest score. If the frozen `sepaware` is within 0.005 of the
  best it is kept; otherwise among candidates within 0.005 of the best, the
  first in the order separability_only, separability_minority, pareto_rs,
  sepaware_no_repair, sepaware_minority.
- One configuration per k (shared by all four tasks).

## Outer loop (evaluation)

- Train on the four folds != k (CTGAN refitted, 3 seeds), evaluate Standard,
  the frozen SepAware and the k-selected configuration on fold k.
- Outer fold k = 0 is the paper's locked split and seeds (stage name `locked`),
  so its Standard and frozen-SepAware results equal the November rebuild.
- Pool outer predictions over k = 0..4: every patient appears once per
  (seed, classifier).

## Inference

Per task, on pooled outer predictions, 9 (seed, classifier) pairs:

- primary: record-level joint prediction-swap permutation test of the mean
  minority-F1 difference (10,000 permutations), Holm across the four tasks;
- group-level swap, feature-group bootstrap 95% CI, Wilcoxon over the 9
  pairs; macro-F1 and AUPRC differences as secondary.

Comparisons: selected SepAware vs Standard (primary), frozen SepAware vs
Standard, selected vs frozen SepAware. Locked-fold-only results are also
reported. Nothing is tuned after these outputs exist.
