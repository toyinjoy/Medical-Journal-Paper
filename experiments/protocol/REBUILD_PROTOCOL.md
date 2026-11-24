# Rebuild protocol v2.0 (written 2026-11-24, before any development or locked run)

This file is committed before `run_pipeline.py --stage dev` is executed. The
commit hash and timestamp of this file are the evidence that the decision rule
below was fixed first. `run_pipeline.py --stage locked` refuses to run until
`experiments/protocol/dev_decision.json` exists, and that file is written only
by `analyze_pipeline.py dev`, which applies the rule below mechanically.

## 1. What is being rebuilt

The Generate–Curate–Decide pipeline of `sections/03_methods.tex`, implemented in
`code/src/sepaware/` (`generate.py`, `selection.py`, `evaluation.py`,
`statistics.py`, `study.py`). The selector is a reimplementation of the code
that produced `results/ctgan_locked/` (parent workspace, frozen 2026-10-19).
With the original seeds and pool sizing it reproduces the original pools,
thresholds and test predictions exactly (`code/scripts/verify_legacy_equivalence.py`;
this check reads no locked outcome).

Data: four source files verified against the SHA-1 hashes in
`code/configs/experiment_manifest.yaml`. Partitions: five-way
StratifiedGroupKFold on exact feature-profile groups, seed 20261006 + task
index (identical to the original partitions; fold vectors are hash-checked).

| Stage | Train | Test |
|---|---|---|
| Development | folds 2, 3, 4 | fold 1 |
| Locked | folds 1, 2, 3, 4 | fold 0 |

## 2. Fixed method details

- **Generate.** CTGAN (SDV 1.17.2, ctgan 0.10.2), 3 generator seeds per task,
  seeds shared across budgets so budgets are paired. Class-conditional pool by
  SDV rejection sampling. **Pool = 5 × the class quota for each class** (Methods
  text). The original locked run used 5 × max(n1, n0 − n1) for the minority
  class; that sizing is kept only as a labelled sensitivity analysis
  (`legacy__sepaware`). The methods pool is the per-class prefix of the
  shuffled legacy pool.
- **Curate.** Mixed block distance (numerical and categorical blocks equally
  weighted). R = 1 − U(distance to nearest of ≤128 same-class real prototypes).
  S = ½U(d_miss − d_hit) + ½U(P_cf), with P_cf the mean of 3 class-balanced
  random forests (100 trees, min leaf 3), each fitted on the complement of one
  real-training group fold. A = profile compatibility over the anchor registry
  (COVID: idade, sexo, tabagismo, comorb_cirrose; other tasks: all predictors),
  scaled to [0, 1] by 1st–99th percentiles. U and the ordering are computed
  within class. Epsilon-Pareto ordering on a 100³ grid; ties by R, S, A,
  candidate index. Diversity repair: if diversity < 80% of Standard's, replace
  the lowest-ranked 25/50/75/100% with nonoverlapping Standard rows.
- **Decide.** LR, RF (300 trees), CatBoost (300 iterations, depth 4, lr 0.05),
  unweighted. Threshold from grouped 3-fold synthetic OOF predictions
  (1st–99th percentiles plus 0.5; predicted-positive rate within [½, 2] ×
  training prevalence; maximize minority-F1; ties: balanced accuracy, then
  closeness to 0.5). Refit on all synthetic rows; score the test fold once.
- **TRTR reference.** Same classifiers and threshold policy, trained on the real
  training partition (grouped OOF on real feature groups).

Variants evaluated on every unit (same pool, same classifiers, same seeds):

| Name | Ordering | Repair |
|---|---|---|
| `standard` | pool prefix (random) | – |
| `sepaware` | Pareto R+S+A | yes (frozen method) |
| `sepaware_no_repair` | Pareto R+S+A | no |
| `pareto_rs` | Pareto R+S | yes |
| `weighted_rsa` | top-k of R + 1·S + 0.5·A | no |
| `realism_only` | top-k R | no |
| `separability_only` | top-k S | no |
| `anchor_only` | top-k A | no |
| `legacy__sepaware` | Pareto R+S+A on legacy-sized pool | yes (sensitivity) |

## 3. Development decision rule (fixed before running)

Candidates: budget ∈ {30, 100, 300} epochs × primary variant ∈
{`sepaware`, `sepaware_no_repair`, `pareto_rs`, `weighted_rsa`} (methods-sized pool).
Single-objective variants are ablations only and cannot be chosen.

1. For each candidate, compute its mean development minority-F1 over the nine
   fitted models (3 generator seeds × 3 classifiers) for each task, then
   average the four task means with equal weight. This is the candidate score.
   The score is the variant's own performance, not its gain over Standard, so
   that a budget is not preferred merely because Standard CTGAN is weak there.
2. The candidate with the highest score wins. Candidates within 0.005 of the
   best score are treated as tied; among tied candidates choose the smallest
   budget, then the variant earliest in the list above.
3. Write the choice, the full candidate table and the rule text to
   `experiments/protocol/dev_decision.json`. No other development result may
   change the choice.

## 4. Locked evaluation (run once, after the decision file exists)

All budgets, all variants, TRTR and chance references are evaluated in a single
run on fold 0.

- **Primary confirmatory comparison:** the chosen variant vs `standard` at the
  chosen budget; minority-F1; per task 9 paired models. Two-sided paired
  prediction-swap permutation test (per-record swaps applied jointly to all
  nine pairs, 10,000 permutations). 95% CI from 5,000 feature-group bootstrap
  replicates of the locked test set. Holm across the four tasks.
- **Success rule (unchanged from Methods):** both Vigitel tasks have positive
  minority-F1 and Macro-F1 differences, ≥6/9 paired wins and Holm p < .05.
  COVID-19 and kidney are boundary-condition tests.
- **Secondary, descriptive:** every budget × variant vs Standard at the same
  budget (same tests, reported without confirmatory claims); TRTR; chance
  references (prevalence = chance AUPRC and chance-level minority-F1 at the
  policy's target rate; all-positive F1); utility-gap recovery
  (TSTR − chance) / (TRTR − chance) for minority-F1 and AUPRC; calibration
  intercept/slope; wall-clock per stage; group-level swap p-value as sensitivity.
- **Overlap:** per-class Jaccard between Standard and each selector, before and
  after repair, against its random-draw expectation q²/m.

## 5. Known deviations and limitations, stated in advance

- The locked fold was already used by the original 2026-10-19 study. This
  rebuild treats it as locked only with respect to the choices made here.
- Kidney feature-profile groups are very unequal (fold sizes 817, 906, 2010, 34,
  1233), so development training for kidney has 3,277 rows.
- One worker thread per process (threads do not change the method; they can
  change floating-point summation order, so results are reproducible for the
  same thread count).
