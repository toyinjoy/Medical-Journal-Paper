# Selector comparison (Marcos André review items 07, 08 and 09)

Written 2026-12-09, before any result of the new comparator arms existed. It
responds to the review of 8 December 2026 (items 07, 08 and the negatives-only
arm of item 09) and adds nothing to, and changes nothing in, the frozen primary
analysis. One development unit (`covid_mortality`, stage `locked`, seed 0) was
run only to confirm that Standard, SepAware and S-only reproduce the saved
nested-CV predictions (maximum absolute probability difference 0.0 for all
three classifiers). Its scores were not inspected and the output was deleted.

## What was already known when this protocol was written

Stated so that readers can judge which results could have shaped the design
(review item 05/11):

- Standard vs SepAware, all tasks and designs (manuscript Tables 4–6, BRFSS).
- S alone (`separability_only`) vs SepAware on the locked split (mechanism
  ablation, manuscript Table 13) and in nested CV (`results/rebuild/nested`).
- A separate, earlier comparison on branch `claude/review-experiments`
  (protocol `REVIEW_EXPERIMENTS_ADDENDUM.md`, committed before it was run):
  a CLLM-style confidence/uncertainty filter with a CatBoost teacher fitted on
  real data, random-forest label agreement in pool order, relabelling of the
  Standard rows, and alpha-precision filtering. Its headline: the CLLM-style
  filter and label agreement were close to SepAware on the survey tasks, the
  CLLM-style filter was better than SepAware on kidney mortality in nested CV,
  and label agreement fell short on both clinical tasks.
- None of the arms below except Standard, SepAware and S-only had been run.

## Arms

All arms select the same per-class quotas (`q_0`, `q_1` = class counts of the
real training partition) from the same methods-sized CTGAN-30 candidate pool
(`5 q_c` candidates per class, fixed random order), regenerated with the seeds
of `run_nested.py`. Each class is selected independently. Ties are broken by
pool position (a random order fixed by the generator seed). Code:
`code/src/sepaware/baselines.py`, tests `code/tests/test_baselines.py`.

| Arm | Definition |
|---|---|
| `standard` | First `q_c` candidates of each class (random selection). |
| `sepaware` | Frozen SepAware (epsilon-Pareto on R, S, A with 80% diversity repair). |
| `separability_only` | Top `q_c` by S = 0.5 U(margin) + 0.5 U(confidence). |
| `margin_only` | Top `q_c` by the raw geometric margin d(nearest other-class prototype) − d(nearest same-class prototype); 128 real prototypes per class, as in SepAware. |
| `confidence_only` | Top `q_c` by the raw teacher confidence: mean probability of the generated label from the three cross-fitted, class-balanced random forests used by SepAware. |
| `relabel_random` | Every candidate is relabelled by the same forests (y = 1 if P(y=1 given x) ≥ 0.5); each class's quota is then drawn at random (pool order) from the candidates with that relabelled class. A shortfall is filled with the unused candidates closest to the class (highest P(y=1 given x) for class 1, lowest for class 0). Quotas are therefore identical to Standard's; the share of changed labels is reported. |
| `hansen_no_hard` | Published filter: Hansen et al., NeurIPS 2023 Datasets and Benchmarks, Sec. 3.1.3 "no_hard" post-generation filtering with Cleanlab, the configuration of their main experiments. A default XGBoost classifier (n_estimators 100, max_depth 6, learning_rate 0.3, hist; xgboost 3.2.0) is cross-fitted on the synthetic candidate pool itself (5 stratified folds); each candidate's label quality is the out-of-fold probability of its generated label (Cleanlab `self_confidence`; equality with cleanlab 2.7.1 verified). Candidates with quality ≤ τ = 0.2 (their App. C.3) are "hard" and removed. Adaptation to a fixed budget: the quota is drawn at random (pool order) from the remaining candidates; a shortfall is filled with the hard candidates of highest quality. No real data are used by this filter, as in the source. |
| `sepaware_negatives` | SepAware on the majority (negative) class, Standard on the minority class (review item 09). |

Why Hansen et al.: it is peer reviewed, uses train-on-synthetic, test-on-real
evaluation like this study, is fully specified (score, threshold, model), and
has public code. RUBRIC is a preprint whose diversity term would need
additional choices. No hyperparameter of any arm is tuned.

## Fixed

- Tasks: the four development tasks; then, unchanged, the two BRFSS tasks.
- Design: the five outer splits of the nested CV (`locked`, `outer1`–`outer4`),
  3 generator seeds, CTGAN 30 epochs, so each test record is scored once per
  seed and classifier.
- Classifiers and threshold: LR, RF, CatBoost with the synthetic-only grouped
  3-fold OOF threshold rule (`fit_with_training_threshold`), unchanged.
- Reproduction: Standard, SepAware and S-only must reproduce the saved nested
  predictions (max absolute probability difference < 1e-5). Units that do not
  reproduce are reported, not dropped.
- Script: `code/scripts/run_selector_comparison.py`; analysis
  `code/scripts/analyze_selector_comparison.py`.

## Analysis

Per task, outer-test predictions pooled over the five splits; 9 model pairs
(3 seeds × 3 classifiers).

1. **Primary contrasts:** full SepAware minus each other arm, minority-class F1
   at the learned threshold (mean over the 9 pairs). 95% CI: feature-group
   bootstrap (5,000). p-value: two-sided prediction-swap test with the
   feature-profile group as the swap unit (10,000 permutations; review
   item 16); record-level swap reported as secondary. Holm adjustment across
   the four tasks within each contrast.
2. **Secondary:** AUPRC and macro-F1 differences (exact Wilcoxon over 9 pairs,
   descriptive); absolute scores of every arm; the locked split alone;
   diversity ratio, overlap with Standard and SepAware, shortfall and changed
   labels; k-NN density and coverage of the real training positives (k = 5,
   z-scored); computation time per stage.
3. **Strongest filter:** among `margin_only`, `confidence_only`,
   `relabel_random` and `hansen_no_hard`, the arm with the highest mean pooled
   minority F1 averaged over the four development tasks.
4. **Decision (roadmap "how to decide after stage 3"):**
   - *SepAware adds to the strongest filter* if SepAware − strongest filter has
     a CI above 0 and Holm p < 0.05 in at least 3 of the 4 tasks and is not
     significantly negative in any task. The paper then reports the
     incremental gain, the tasks where it occurs and its cost.
   - *A simple filter matches or beats SepAware* if this holds in at most one
     task. The submission is then centred on the comparative study.
   - Otherwise the result is reported task by task as mixed.
5. **BRFSS (frozen rule):** the same arms and code on `brfss_obesity` and
   `brfss_smoking`, five outer folds, 3 seeds; primary contrasts SepAware −
   strongest filter (as identified on the development tasks) and SepAware −
   Standard, Holm across the two tasks.

## Deviations

Any deviation is recorded here with its date and reason before the affected
results are read.
