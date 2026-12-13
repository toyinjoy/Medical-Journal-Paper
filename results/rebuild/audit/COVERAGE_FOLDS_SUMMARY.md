# Review items 15 and 17: coverage gains/losses, fold audit and class-overlap baselines

Scripts: `code/scripts/audit_coverage.py` (item 15) and `code/scripts/audit_folds.py` (item 17).
Outputs: `results/rebuild/audit/coverage_*.csv` and `results/rebuild/audit/folds_*.csv|json`.
The manuscript and existing files were not edited. Read-only prediction and unit files were only read.

---

## Item 15: which real positives gain or lose coverage

### Definition, scaling and tie handling (taken from `run_mechanism.py`, reused unchanged)
- **Space.** Every predictor is z-scored with the real training-partition mean and population SD (ddof=0; an SD of 0 becomes 1). Binary and categorical codes are treated as numbers. Missing values get the training median (`study.preprocess`). This is Euclidean distance on standardized predictors, computed with `sklearn.metrics.pairwise_distances`. It is **not** the mixed block distance that SepAware uses for selection.
- **Training-positive radius.** Distance to the k-th (k = 5) nearest *other* real training positive. Self is excluded through an infinite diagonal. Exact duplicate profiles count as neighbours, so the radius is about 0 when a profile occurs at least 6 times. That applies to 30/211 kidney training positives (14%) and to none in the other tasks. Those positives can be covered only by an exact synthetic copy.
- **Covered.** At least one selected synthetic positive lies at distance <= radius, with ties included.
- Re-running every flag with exact `scipy.cdist` distances changed **no** flag (`coverage_exact_distance` rows are identical), so the result is not sensitive to floating-point ties.
- **Held-out positives (fold-0 test positives).** These use the same training standardization, the same Standard/SepAware selections (quota = real training class count), and k = 5.
  - Primary radius: distance to the held-out positive's 5th nearest real **training** positive. The neighbourhood is therefore defined against the same reference set as the training radii.
  - Secondary radius (`coverage_heldout_internal`): Naeem coverage computed among the held-out positives only. It is near 1 everywhere because 13–162 points give large radii, so it is uninformative.

### Reproduction check
The 12 locked 30-epoch pools and selections were regenerated through `run_mechanism.regenerate`.
- Precision, recall, density and coverage match the saved per-seed `mechanism/units/*/coverage.csv` to within 2.2e-16.
- Seed means match `coverage_summary.csv` (obesity Standard 0.556 / SepAware 0.716, recall 0.891 / 0.812) to within 1.1e-16.
- See `coverage_verification.csv`.

### Counts per seed: real positives covered by both, Standard only, SepAware only, neither (`coverage_counts.csv`, definition = coverage)

| Task | Part | n pos | Seed 0 (B/Std/Sep/N) | Seed 1 | Seed 2 | Diff Sep−Std, seed mean [95% CI, positives; groups] |
|---|---|---|---|---|---|---|
| Obesity | train | 689 | 366/30/130/163 | 336/27/158/168 | 359/31/130/169 | +0.160 [0.137, 0.182; 0.138, 0.182] |
| Obesity | held-out | 162 | 88/11/22/41 | 86/5/31/40 | 88/6/28/40 | +0.121 [0.082, 0.160; 0.084, 0.163] |
| Smoking | train | 512 | 285/22/115/90 | 279/29/111/93 | 266/17/120/109 | +0.181 [0.154, 0.207; 0.154, 0.208] |
| Smoking | held-out | 104 | 55/6/21/22 | 63/7/21/13 | 60/3/27/14 | +0.170 [0.112, 0.228; 0.112, 0.228] |
| Kidney | train | 211 | 37/4/35/135 | 48/5/20/138 | 48/8/28/127 | +0.104 [0.071, 0.139; 0.069, 0.147] |
| Kidney | held-out | 56 | 20/4/9/23 | 19/4/7/26 | 19/4/7/26 | +0.065 [−0.006, 0.137; −0.006, 0.137] |
| COVID-19 | train | 70 | 65/1/3/1 | 56/2/11/1 | 60/2/7/1 | +0.076 [0.024, 0.129; 0.024, 0.130] |
| COVID-19 | held-out | 13 | 12/0/0/1 | 11/2/0/0 | 12/1/0/0 | −0.077 [−0.154, 0.000; same] |

Notes on the table:
- **Full-pool coverage** (the 5×-quota candidate pool, for reference):
  - training: obesity 0.82, smoking 0.87, kidney 0.41, COVID-19 1.00;
  - held-out: obesity 0.82, smoking 0.88, kidney 0.60, COVID-19 1.00.
- **Per-seed exact McNemar tests** (Std-only vs Sep-only discordant pairs): p < 0.005 in every obesity, smoking and kidney training seed. Held-out p is below 0.015 in 5/6 obesity and smoking seeds (obesity seed 0: p = 0.08). For kidney held-out p = 0.27–0.55; for COVID-19 held-out p >= 0.5.
- **What the CIs cover.** They resample real positives (or exact profile groups) and condition on the realized synthetic selections. Generator and selection variability is shown only by the seed spread.

### Answers
- **Gains far outnumber losses, but losses are real.**
  - Obesity training: per seed, 27–31 positives are covered only by random selection and 130–158 only by SepAware.
  - The same asymmetry holds on held-out positives (5–11 vs 22–31) and in smoking and kidney.
  - Positives lost in at least 2 of 3 seeds (`coverage_profiles.csv`):
    - obesity: 13 positives, younger (mean age 38 vs 46–60 elsewhere), less hypertension, more fatty-food intake;
    - smoking: 7, lower schooling, more fruit/vegetable intake;
    - kidney: 2, very high N18.8 / vascular-access counts.
  - Positives gained in at least 2 of 3 seeds:
    - obesity: 97, older, more hypertension, fewer smokers, less leisure activity;
    - kidney: 21, more hospitalizations and peritoneal-dialysis events.
  - Positives covered by **neither** in at least 2 seeds:
    - obesity: 160, oldest, more women, more diabetes;
    - kidney: 129, low-utilization profiles, including the zero-radius duplicates.
- **Why coverage rises while geometric recall falls.**
  - Recall membership (a real positive inside the k-NN radius of some *synthetic* positive) is the opposite picture. In obesity training, 94 positives per seed are recall-covered only by Standard and 39 only by SepAware: 0.891 → 0.812, difference −0.079 [−0.101, −0.059]. Every task shows the same sign on training and held-out positives.
  - The SepAware set is more concentrated (diversity ratio 0.82–0.93), so its synthetic radii shrink. Coverage uses the real-positive radii instead.
  - So the two metrics really do disagree on specific profiles, mostly peripheral ones.
- **Only two subsets were compared; how do they sit among other quota-sized subsets?** (`coverage_random_subsets.csv`, 1,000 random quota-sized subsets of the same pool)
  - Standard sits at the 10th–96th percentile of random subsets, as a random draw should.
  - On training coverage, SepAware exceeds **all** 1,000 random subsets in every obesity, smoking and kidney seed.
  - On held-out coverage it exceeds all random subsets in 3/3 obesity seeds and 2/3 smoking seeds (the third is at the 99.8th percentile). For kidney it is at the 97th–100th percentile.
  - For COVID-19 it is not distinguishable from random subsets: training 90th–99th percentile, held-out 20th–80th.
- **Precision of the held-out estimates.**
  - Obesity and smoking held-out gains are precise enough: the CIs exclude 0, have half-widths of 0.04–0.06, and agree with the training estimates.
  - Kidney held-out (56 positives) is consistent in direction (+0.065), but its CI includes 0.
  - **COVID-19 held-out (13 positives) is too imprecise.** Both selections already cover 11–13 of 13 positives, and the full pool covers all 13. The −0.077 [−0.154, 0] comes from 1–2 positives and is bounded by the ceiling.
  - For kidney and COVID-19, the conclusion should be limited to training-set coverage. For COVID-19 even the training gain is small (+0.076, 7 vs 1.7 positives per seed) and sits at the ceiling.

---

## Item 17: fold audit and the definition of class overlap

### (a) Fold structure and confusion counts (`folds_structure.csv`, `folds_confusion.csv`)
**Confusion-count convention.** Counts are **summed over the 9 models** (3 generator seeds × 3 classifiers). They come from the saved outer-fold predictions, with outer fold k as the test set; per-model means are in the CSV. We checked that the saved `test_row_ids` equal the partition's fold indices exactly.

Kidney (sizes reproduce 817 / 906 / 2,010 / 34 / 1,233):

| Fold | n | Events | Prev. | Profile groups | Largest group (share, events) | Standard TP/FP/FN/TN | SepAware TP/FP/FN/TN |
|---|---|---|---|---|---|---|---|
| 0 | 817 | 56 | 0.069 | 650 | 47 (5.8%, 0) | 44/747/460/6102 | 115/810/389/6039 |
| 1 | 906 | 55 | 0.061 | 673 | 73 (8.1%, 3) | 21/544/474/7115 | 148/1231/347/6428 |
| 2 | 2010 | 79 | 0.039 | 670 | **1100 (54.7%, 20)** | 81/1929/630/15450 | 224/5564/487/11815 |
| 3 | 34 | 6 | 0.176 | 34 | 1 (all singletons) | 2/35/52/217 | 14/54/40/198 |
| 4 | 1233 | 71 | 0.058 | 668 | 283 (23.0%, 10) | 30/573/609/9885 | 151/1045/488/9413 |

- The kidney imbalance comes from grouping on exact feature profiles. The largest profile (1 event, 1 diagnosis, 1 active day, all other counts 0; 1,100 records, 20 deaths) must stay in one fold, and StratifiedGroupKFold leaves fold 3 with 34 singleton records.
- Kidney `patient_id` and COVID-19 `idhosp_pcte` are unique per row, so no patient spans two folds.
- In the other tasks, folds hold 993–1,013 records (Vigitel) or 66–68 (COVID-19). Their largest groups hold 1–5 records (at most 0.5% of a fold) or 2 records.

### (b) Fold-specific effects vs pooled estimate (`folds_effects.csv`, `folds_sensitivity.csv`)
Effect = minority-F1 SepAware − Standard, as the mean over the 9 pairs. The pooled values reproduce `nested_comparisons.csv` exactly. Fold CIs use a group bootstrap over profile groups (2,000 replicates).

| Task | Pooled [CI] | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean of folds (SD) | Folds > 0 |
|---|---|---|---|---|---|---|---|---|
| Obesity | 0.132 [0.115, 0.149] | 0.125 | 0.128 | 0.126 | 0.162 | 0.135 | 0.135 (0.015) | 5/5 |
| Smoking | 0.143 [0.124, 0.161] | 0.122 | 0.154 | 0.121 | 0.163 | 0.168 | 0.146 (0.023) | 5/5 |
| Kidney | 0.071 [0.049, 0.118] | 0.087 | 0.128 | **0.035** | 0.182 [−0.03, 0.36] | 0.118 | 0.110 (0.054) | 5/5 |
| COVID-19 | 0.072 [0.009, 0.132] | 0.053 | −0.038 | 0.172 | 0.028 | 0.123 | 0.068 (0.082) | 4/5 |

- **Kidney pooled vs fold-specific.** The pooled estimate (0.071) is *below* every fold-specific effect except fold 2. Fold 2 holds 40% of patients and the 1,100-record group, and has the smallest effect (0.035, with 6/9 pairs positive). The record-weighted fold mean is 0.082 and the unweighted mean 0.110. The pooled number is therefore dominated by fold 2 and is conservative rather than inflated.
- **Kidney sensitivity to the largest groups.**
  - Removing test records in the largest profile group (1,100 records, 20 events) gives 0.098 [0.072, 0.124].
  - Removing the top 3 groups (1,495 records) gives 0.100 [0.073, 0.124]; removing the top 5 gives 0.100.
  - Leave-one-fold-out: 0.063–0.111, the highest when fold 2 is dropped. Dropping fold 3 (34 records) gives 0.070, unchanged.
  - The same exclusions in the other tasks remove at most 19 records and change nothing.
  - The nested-selected configuration behaves the same (`method = selected` rows).
- **COVID-19** fold effects range from −0.038 to 0.172. Leave-one-fold-out CIs include 0 when fold 2 or fold 4 is dropped. The pooled COVID-19 effect is fragile.

### (c) Class overlap: observed vs independence and permutation baselines (`folds_overlap.csv`)
**Statistic** (reproduced exactly from `run_mechanism.py`): the fraction of real training positives (locked split) whose 5 nearest real training neighbours (standardized Euclidean, `argsort`, arbitrary order among ties) are mostly negative.

**Baselines.**
- Binomial: P(at least 3 of 5 negatives) at the training prevalence.
- Record permutation: outcomes permuted over training records, with the neighbour graph fixed (1,000 permutations).
- Group permutation: whole outcome vectors permuted among exact-profile groups of identical size (1,000 permutations). Groups with a unique size stay fixed; that is 1,796 kidney records, including the 1,100 group.
- Tie-inclusive variant: all neighbours within the 5th-NN distance (200 permutations). It gives the same observed values.

| Task | Prev. | Observed | Binomial | Record-perm. null mean [2.5–97.5%] | Excess (z) | Group-perm. null mean | Excess (z) | Positive-neighbour enrichment (obs/null) |
|---|---|---|---|---|---|---|---|---|
| Obesity | 0.172 | 0.855 | 0.961 | 0.962 [0.939, 0.980] | −0.107 (−10.0) | 0.960 | −0.105 (−9.8) | 1.42 |
| Smoking | 0.128 | 0.938 | 0.983 | 0.983 [0.969, 0.994] | −0.045 (−6.7) | 0.983 | −0.045 (−6.5) | 1.29 |
| Kidney | 0.050 | 0.981 | 0.999 | 0.999 [0.991, 1.000] | −0.018 (−6.2) | 0.998 | −0.017 (−4.1) | 1.91 (record) / 1.38 (group) |
| COVID-19 | 0.262 | 0.786 | 0.883 | 0.890 [0.771, 0.986] | −0.104 (−1.9) | 0.878 | −0.092 (−1.5) | 1.14 |

- In every task, observed "overlap" is **at or below** what label independence predicts. Excess is negative: positives cluster slightly more than chance.
- The kidney 98% is lower than the 99.9% expected from prevalence alone, so it is mostly a prevalence artefact. It does not show unusually high kidney overlap. If anything, kidney positives show the largest neighbour enrichment (1.9×).
- COVID-19 is not distinguishable from its null: p = 0.06 (record) and 0.09 (group).
- Ranking tasks by raw negative-majority share mostly ranks them by prevalence. The excess over a permutation null, or the positive-neighbour enrichment, is the design-appropriate comparison.

### (d) Vigitel respondent overlap and fold alignment (`folds_vigitel_matching.csv`, `.json`)
- **No common identifier.**
  - The smoking file (`samples.pkl`, 21,764 rows) has only a row index (`idx`) and area-cluster labels. It has no year, city or respondent key.
  - The obesity file (744,116 rows, 2006–2023) has `chave`, which is half missing, plus `ano` and `cidade`.
- **Matching on 12 shared variables.**
  - Variables: age/q6, sex = 1 − q7, schooling/q8_anos, alcabu, hortareg, frutareg, flvreco, tv_d_3, hart, diab, saruim and fumante. Marital = civil − 1 is added where noted.
  - Age-shifted decoy keys and other cities give the chance-match rate.
- **The smoking source is drawn from the same respondents as the obesity file.**
  - All 60 smoking rows with imputed fractional schooling were checked: 31 match exactly one obesity respondent, all in obesity `cidade` 2, 2008–2013. Decoys match 0.
  - Against obesity city 2, 86.6% of smoking rows match versus about 44% for decoys and other cities. Unique matches come from 2008–2018.
  - Against city 2 for 2008–2018 (19,792 rows) with marital added, the rate is 82% versus 27% for decoys.
- **Analytic samples.**
  - 132 obesity analytic records come from city 2, 2008–2018. Of these, 66 smoking analytic records have a real-key match versus 24–41 for decoys: an excess of about 34.
  - That agrees with the 30 shared respondents expected by sampling (132 × 5,000 / 21,764).
  - So about 30 respondents (0.6% of each 5,000-record analytic sample) are probably in both tasks. They cannot be identified one-to-one with certainty.
- **Folds are not aligned.**
  - The tasks use different partition seeds (20261006 vs 20261008) and different grouping predictors.
  - Of 32 one-to-one candidate pairs, 7 (22%) share a fold index, against 20% expected under independence.
  - Obesity uses `fumante` (the smoking outcome) as a predictor. A shared respondent in a smoking outer-test fold can therefore enter obesity training and inner folds. When the nested rule averages inner scores across tasks, that is a cross-task leakage path. It is bounded by about 30 records out of 5,000.

### Not possible, and why
- **Respondent-level identity across Vigitel tasks** cannot be established: there is no shared key. Overlap is estimated from exact-match excess over decoys, and folds cannot be re-aligned on true identifiers.
- **Uncertainty from generator and selection variability** is not captured by the coverage CIs, which condition on the selections. Only 3 seeds are available.
- **The group permutation** cannot permute profile groups whose size is unique; for kidney that includes the 1,100 group. It is conditional on those groups' outcome compositions.
- **Fold CIs.** The fold and sensitivity CIs in `audit_folds.py` use a multinomial-count group bootstrap. Its resampling scheme matches `sepaware.statistics.group_bootstrap`, but it uses a different random stream, so the CIs are not bit-identical; the O(n²) original was too slow for 100+ calls. Pooled CIs are taken from `nested_comparisons.csv`.
