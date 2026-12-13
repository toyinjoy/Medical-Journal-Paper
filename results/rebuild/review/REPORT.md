# Reviewer-anticipation experiments: report

Branch `claude/review-experiments`. Protocol: `experiments/protocol/REVIEW_EXPERIMENTS_ADDENDUM.md`, committed (faf1d00) before anything was run. Scripts are in `code/scripts/` (`review_common.py`, `run_review_curation.py`, `run_review_ddpm_generate.py`, `run_review_ddpm.py`, `analyze_review.py`, `diagnose_review_ddpm_degenerate.py`). Summary CSVs are in this folder. Per-record predictions, pools and per-unit files stay in git-ignored folders.

The manuscript (`main.tex`, `sections/`, `tables/`) was not changed. All results are reported as they came out, including the ones that do not favour SepAware.

**Shared conventions.**
- Minority-class F1 is the primary metric. Each cell is the mean over 9 (seed × classifier) pairs: 3 seeds × LR / RF / CatBoost.
- Differences are paired: SepAware (or method A) minus the comparator.
- 95% CI: feature-group bootstrap (5,000 replicates). p: record-level prediction-swap test (10,000 permutations), Holm-adjusted across the 4 tasks within each contrast.
- AUPRC: mean paired difference with an exact Wilcoxon test over the 9 pairs, Holm-adjusted. With 9 pairs the smallest attainable Holm p is 0.016, so 0.016 means "all 9 pairs in the same direction".
- Locked split: train on folds 1–4, test on fold 0. Nested: the four outer folds pooled, so every record is tested once (n = 5,000 for the BRFSS-style tasks, 334 for COVID).

## Headline

1. **Exp 1, competing curation methods:**
   - SepAware clearly beats Standard and both α-precision variants on Obesity and Smoking.
   - A **CLLM-style confidence filter matches SepAware**: it is never significantly worse, and in the nested design it is better on Kidney (−0.035) and marginally better on Obesity (−0.010).
   - Simple RF label agreement also matches SepAware on Obesity and is slightly better on Smoking (nested −0.012). SepAware is better than label agreement on Kidney and COVID.
   - The gain over random selection is therefore real but **not specific to SepAware's ε-Pareto/profile machinery**. A classifier-confidence filter fit on the real data recovers most of it.
2. **Exp 2, privacy:**
   - No material privacy cost of SepAware under the prespecified rule: Disclosure Protection −0.015 (95% CI −0.061 to +0.031); MIA AUC +0.002.
   - Two caveats.
     - Against a strong CAP attacker who knows all predictors, Disclosure Protection drops by 0.050 (CI −0.093 to −0.006), right at the 0.05 materiality line.
     - On COVID the primary score drops by 0.119.
   - SepAware's selected rows sit closer to the training data (median DCR −0.63 SD; closer-to-train share +2.7 points), but the distance-based attack does not pick this up.
   - Every curation method, not just SepAware, lowers strong-attacker Disclosure Protection. Relabelling costs the most.
3. **Exp 3, TabDDPM:**
   - **SepAware's gain shrinks as the diffusion model trains longer, and on Obesity it reverses.**
     - At 500–2,000 steps SepAware helps on every task (up to +0.19).
     - At 30,000 steps the gain is about zero on Smoking (+0.009) and Kidney (+0.005), and **negative on Obesity (−0.075, CI −0.105 to −0.045, Holm p < 0.001)**.
     - COVID keeps a positive but non-significant gain (+0.087, Holm p = 0.35).
   - A well-trained TabDDPM with random selection comes within 0.02 of train-on-real on Obesity and Smoking, about as close as CTGAN-30 + SepAware.
   - The covid_mortality / 500 steps / seed 1 unit could not be scored and is excluded; see the Exp 3 section.

## Experiment 1: competing curation methods on the same CTGAN-30 pools

All methods choose the same per-class quotas from the same 5×-quota CTGAN-30 pool as Standard and SepAware:
- `label_agree`: RF out-of-fold label agreement, confidence ≥ 0.5.
- `relabel`: keep Standard's rows and replace their labels with the RF prediction.
- `alpha_precision`: rows inside the real-data α-support (k = 5, α = 0.95), in pool order.
- `alpha_top`: the lowest α-scores.
- `cllm`: CLLM-style curation. A balanced CatBoost model fit on real data supplies a checkpoint-averaged confidence and an aleatoric uncertainty; rows that are easy on both are kept.

Reproduction check: all 60 regenerated units matched the saved nested run (LR probabilities within 1e-5).

**Minority F1, locked split.**

| Task | standard | sepaware | cllm | label_agree | relabel | alpha_precision | alpha_top |
|---|---|---|---|---|---|---|---|
| Obesity | 0.204 | 0.329 | 0.327 | 0.323 | 0.257 | 0.204 | 0.256 |
| Smoking | 0.156 | 0.278 | 0.280 | 0.293 | 0.235 | 0.176 | 0.181 |
| Kidney | 0.058 | 0.145 | 0.155 | 0.068 | NA | 0.106 | 0.120 |
| COVID | 0.311 | 0.365 | 0.296 | 0.254 | 0.250 | 0.375 | 0.289 |

**SepAware minus each method, locked split** (primary comparison set: `cllm`, `label_agree`, `alpha_precision`):

| Contrast (SepAware minus …) | Task | SepAware | Other | Diff | 95% CI | Holm p | AUPRC diff | AUPRC Holm p |
|---|---|---|---|---|---|---|---|---|
| standard | Obesity | 0.329 | 0.204 | +0.125 | +0.088 to +0.163 | <0.001 | +0.075 | 0.016 |
| standard | Smoking | 0.278 | 0.156 | +0.122 | +0.079 to +0.163 | <0.001 | +0.113 | 0.016 |
| standard | Kidney | 0.145 | 0.058 | +0.087 | +0.035 to +0.138 | 0.009 | +0.034 | 0.016 |
| standard | COVID | 0.365 | 0.311 | +0.053 | -0.096 to +0.193 | 0.448 | +0.078 | 0.016 |
| cllm | Obesity | 0.329 | 0.327 | +0.002 | -0.014 to +0.018 | 1.000 | -0.004 | 1.000 |
| cllm | Smoking | 0.278 | 0.280 | -0.002 | -0.019 to +0.016 | 1.000 | -0.013 | 1.000 |
| cllm | Kidney | 0.145 | 0.155 | -0.010 | -0.041 to +0.020 | 1.000 | -0.002 | 1.000 |
| cllm | COVID | 0.365 | 0.296 | +0.069 | -0.086 to +0.242 | 1.000 | -0.035 | 1.000 |
| label_agree | Obesity | 0.329 | 0.323 | +0.006 | -0.016 to +0.029 | 0.599 | -0.001 | 1.000 |
| label_agree | Smoking | 0.278 | 0.293 | -0.015 | -0.035 to +0.006 | 0.400 | -0.011 | 0.078 |
| label_agree | Kidney | 0.145 | 0.068 | +0.077 | +0.039 to +0.114 | 0.029 | +0.002 | 1.000 |
| label_agree | COVID | 0.365 | 0.254 | +0.111 | -0.041 to +0.263 | 0.447 | -0.013 | 1.000 |
| relabel | Obesity | 0.329 | 0.257 | +0.072 | +0.028 to +0.115 | 0.007 | +0.002 | 1.000 |
| relabel | Smoking | 0.278 | 0.235 | +0.043 | -0.025 to +0.107 | 0.374 | -0.001 | 1.000 |
| relabel | Kidney | – | – | not estimable | | | | |
| relabel | COVID | 0.365 | 0.250 | +0.115 | -0.024 to +0.265 | 0.374 | -0.007 | 1.000 |
| alpha_precision | Obesity | 0.329 | 0.204 | +0.125 | +0.084 to +0.167 | <0.001 | +0.078 | 0.016 |
| alpha_precision | Smoking | 0.278 | 0.176 | +0.103 | +0.063 to +0.142 | <0.001 | +0.105 | 0.016 |
| alpha_precision | Kidney | 0.145 | 0.106 | +0.039 | -0.020 to +0.095 | 0.428 | +0.024 | 0.016 |
| alpha_precision | COVID | 0.365 | 0.375 | -0.010 | -0.145 to +0.119 | 0.891 | -0.000 | 1.000 |
| alpha_top | Obesity | 0.329 | 0.256 | +0.073 | +0.039 to +0.106 | <0.001 | +0.034 | 0.016 |
| alpha_top | Smoking | 0.278 | 0.181 | +0.098 | +0.061 to +0.131 | <0.001 | +0.092 | 0.016 |
| alpha_top | Kidney | 0.145 | 0.120 | +0.025 | -0.039 to +0.084 | 0.523 | +0.022 | 0.016 |
| alpha_top | COVID | 0.365 | 0.289 | +0.076 | -0.073 to +0.210 | 0.523 | +0.066 | 0.016 |

**SepAware minus each method, nested design (pooled outer folds).** `relabel` is not estimable on Kidney: see below.

| Contrast (SepAware minus …) | Task | SepAware | Other | Diff | 95% CI | Holm p | AUPRC diff | AUPRC Holm p |
|---|---|---|---|---|---|---|---|---|
| standard | Obesity | 0.356 | 0.223 | +0.132 | +0.114 to +0.150 | <0.001 | +0.096 | 0.016 |
| standard | Smoking | 0.327 | 0.185 | +0.143 | +0.124 to +0.161 | <0.001 | +0.135 | 0.016 |
| standard | Kidney | 0.126 | 0.055 | +0.071 | +0.049 to +0.117 | <0.001 | +0.026 | 0.016 |
| standard | COVID | 0.396 | 0.324 | +0.072 | +0.010 to +0.132 | 0.013 | +0.062 | 0.016 |
| cllm | Obesity | 0.356 | 0.365 | -0.010 | -0.018 to -0.001 | 0.065 | -0.010 | 0.148 |
| cllm | Smoking | 0.327 | 0.329 | -0.002 | -0.011 to +0.007 | 0.665 | -0.011 | 0.082 |
| cllm | Kidney | 0.126 | 0.162 | -0.035 | -0.054 to +0.007 | <0.001 | -0.021 | 0.016 |
| cllm | COVID | 0.396 | 0.360 | +0.035 | -0.008 to +0.080 | 0.238 | -0.013 | 0.426 |
| label_agree | Obesity | 0.356 | 0.363 | -0.007 | -0.017 to +0.004 | 0.197 | -0.013 | 0.059 |
| label_agree | Smoking | 0.327 | 0.340 | -0.012 | -0.021 to -0.003 | 0.013 | -0.008 | 0.016 |
| label_agree | Kidney | 0.126 | 0.085 | +0.042 | +0.022 to +0.086 | 0.001 | -0.004 | 0.496 |
| label_agree | COVID | 0.396 | 0.310 | +0.086 | +0.042 to +0.129 | 0.001 | +0.016 | 0.059 |
| relabel | Obesity | 0.356 | 0.296 | +0.059 | +0.040 to +0.079 | <0.001 | -0.007 | 0.078 |
| relabel | Smoking | 0.327 | 0.187 | +0.141 | +0.111 to +0.168 | <0.001 | +0.012 | 0.023 |
| relabel | COVID | 0.396 | 0.298 | +0.097 | +0.052 to +0.144 | <0.001 | +0.015 | 0.098 |
| alpha_precision | Obesity | 0.356 | 0.219 | +0.137 | +0.117 to +0.157 | <0.001 | +0.104 | 0.016 |
| alpha_precision | Smoking | 0.327 | 0.188 | +0.140 | +0.120 to +0.159 | <0.001 | +0.137 | 0.016 |
| alpha_precision | Kidney | 0.126 | 0.097 | +0.029 | +0.004 to +0.079 | 0.037 | +0.007 | 0.129 |
| alpha_precision | COVID | 0.396 | 0.347 | +0.049 | -0.012 to +0.112 | 0.104 | +0.051 | 0.016 |
| alpha_top | Obesity | 0.356 | 0.246 | +0.110 | +0.093 to +0.128 | <0.001 | +0.087 | 0.016 |
| alpha_top | Smoking | 0.327 | 0.206 | +0.122 | +0.104 to +0.140 | <0.001 | +0.132 | 0.016 |
| alpha_top | Kidney | 0.126 | 0.101 | +0.026 | +0.002 to +0.070 | 0.059 | +0.008 | 0.129 |
| alpha_top | COVID | 0.396 | 0.346 | +0.050 | -0.012 to +0.113 | 0.109 | +0.043 | 0.016 |

Selection diagnostics are in `exp1_selection.csv`: quota shortfalls, overlap with Standard and with SepAware, α-support membership and `relabel` class balance.

**In plain terms.**
- The paper's main contrast replicates in every task and design: SepAware vs Standard is +0.07 to +0.14 nested, all Holm p ≤ 0.013.
- SepAware is also clearly better than α-precision filtering on Obesity and Smoking (+0.10 to +0.14) and modestly better on Kidney.
- **The unfavourable part:** a CLLM-style confidence filter does as well as SepAware.
  - The locked split shows no difference on any task.
  - In the nested design CLLM is better on Kidney (0.162 vs 0.126, Holm p < 0.001) and marginally on Obesity (−0.010, Holm p = 0.065).
  - SepAware is ahead only on COVID (+0.035, not significant).
- Plain label agreement matches SepAware on Obesity and slightly beats it on Smoking (−0.012, Holm p = 0.013). It falls well short on Kidney and COVID (+0.04 and +0.09 for SepAware).
- The CLLM numbers are close to the paper's existing `separability_only` ablation (nested minority F1: 0.366 / 0.336 / 0.159 / 0.360). This is consistent with most of SepAware's gain coming from the real-data classifier-confidence part of S.
- A reviewer could fairly read this as: "the benefit is from confidence filtering, which is known (CLLM, data-centric curation)". The defensible claims are robustness across tasks (SepAware is never far behind the best method, while label agreement collapses on Kidney and COVID) and the profile/diversity guarantees, not raw accuracy.

**Caveats.**
- `relabel` on Kidney leaves 0–1 positive rows: RF predicts almost no deaths. Logistic regression cannot be fit on a single class, so that unit is recorded as not estimable (deviation 1).
- `relabel` is also very unbalanced on Smoking: 22–98 positives out of 4,000 rows.
- `label_agree` and `cllm` often cannot fill the minority quota with qualifying rows (e.g. Obesity `label_agree` fills 448 of 689 positives with non-agreeing rows). As prespecified, the shortfall is filled in confidence order, so these methods partly fall back to "most confident first".
- For Kidney CLLM in the nested design, the swap test (p < 0.001) and the group-bootstrap CI (−0.054 to +0.007) disagree. Kidney has very large feature groups, which widen the bootstrap. Read that contrast as "CLLM probably better".

## Experiment 2: privacy of curated vs random selections

Measures, all on the locked split, 4 tasks × 3 seeds = 12 pairs per method:
- **Disclosure Protection score** (primary). SDMetrics CAP, normalised against a random baseline as in the earlier paper. The known columns are fixed per task in the protocol, and the outcome is the sensitive column.
- **Strong-attacker variant**: generalized CAP, with all predictors known.
- **Distance-to-closest-record membership-inference attack (MIA)**: training records vs test records. It is run against all training records and, separately, against SepAware's profile prototypes.
- **DCR / exact-match diagnostics.**

Differences are method minus Standard, with t-based 95% CIs and exact Wilcoxon tests over the 12 pairs. Materiality, fixed in the protocol: Disclosure Protection lower by more than 0.05, or MIA AUC higher by more than 0.05.

**All tasks pooled (12 pairs).**

| Metric (method minus Standard) | sepaware | cllm | label_agree | relabel | alpha_precision | alpha_top |
|---|---|---|---|---|---|---|
| DP (CAP, primary) | -0.015 (-0.061 to +0.031), p=0.733 | +0.066 (-0.049 to +0.181), p=0.266 | -0.029 (-0.070 to +0.012), p=0.176 | -0.114 (-0.143 to -0.086), p=<0.001 | -0.013 (-0.034 to +0.007), p=0.176 | -0.000 (-0.025 to +0.024), p=0.791 |
| DP strong attacker | -0.050 (-0.093 to -0.006), p=0.034 | -0.090 (-0.153 to -0.028), p=0.002 | -0.108 (-0.142 to -0.074), p=<0.001 | -0.154 (-0.191 to -0.118), p=<0.001 | -0.052 (-0.082 to -0.022), p=0.001 | -0.043 (-0.074 to -0.012), p=0.012 |
| MIA AUC | +0.002 (-0.004 to +0.008), p=0.569 | +0.000 (-0.011 to +0.012), p=0.519 | +0.001 (-0.004 to +0.007), p=0.970 | +0.000 (+0.000 to +0.000), p=1.000 | +0.008 (-0.001 to +0.016), p=0.129 | +0.023 (+0.012 to +0.034), p=0.003 |
| MIA AUC (prototypes) | +0.008 (-0.004 to +0.020), p=0.470 | -0.009 (-0.022 to +0.004), p=0.204 | +0.004 (-0.000 to +0.009), p=0.052 | +0.000 (+0.000 to +0.000), p=1.000 | +0.003 (-0.006 to +0.012), p=0.733 | +0.017 (+0.008 to +0.026), p=0.005 |
| DCR median (SD units) | -0.628 (-0.713 to -0.544), p=<0.001 | +0.218 (+0.047 to +0.390), p=<0.001 | +0.040 (-0.068 to +0.147), p=0.204 | +0.000 (+0.000 to +0.000), p=1.000 | -0.705 (-0.880 to -0.531), p=<0.001 | -1.152 (-1.461 to -0.844), p=<0.001 |
| Closer-to-train share | +0.027 (+0.013 to +0.041), p=0.003 | -0.001 (-0.015 to +0.012), p=0.910 | -0.003 (-0.013 to +0.007), p=0.850 | +0.000 (+0.000 to +0.000), p=1.000 | +0.032 (+0.010 to +0.054), p=0.005 | +0.061 (+0.027 to +0.096), p=0.001 |
| Exact-match fraction | +0.000 (-0.000 to +0.001), p=0.109 | +0.000 (-0.000 to +0.001), p=0.285 | +0.000 (-0.000 to +0.001), p=0.317 | +0.000 (+0.000 to +0.000), p=1.000 | +0.000 (-0.000 to +0.001), p=0.109 | +0.000 (-0.000 to +0.001), p=0.068 |

**Disclosure Protection by task.** "Holdout reference" uses the real test fold as if it were the synthetic set, i.e. real new people from the same population.

| Task | Holdout reference | Standard | SepAware | SepAware − Standard (95% CI) | MIA AUC Std / SepAware |
|---|---|---|---|---|---|
| Obesity | 0.533 | 0.574 | 0.634 | +0.060 (-0.047 to +0.167) | 0.500 / 0.500 |
| Smoking | 0.362 | 0.439 | 0.440 | +0.001 (-0.061 to +0.063) | 0.495 / 0.500 |
| Kidney | 0.209 | 0.201 | 0.197 | -0.004 (-0.043 to +0.035) | 0.685 / 0.684 |
| COVID | 0.665 | 0.801 | 0.682 | -0.119 (-0.198 to -0.040) | 0.519 / 0.523 |

**In plain terms.**
- On the prespecified rule, SepAware has no material privacy cost.
  - The mean Disclosure Protection is 0.015 lower than Standard's, well inside noise.
  - The membership-inference AUC is unchanged: about 0.50 on the Vigitel tasks and COVID.
- SepAware's synthetic data is generally at least as protective as releasing real new people from the same population (the holdout reference) on three of four tasks. Kidney is about equal.
- Two results go the other way and should be reported.
  - **First,** against an attacker who knows every predictor, all curation methods lower Disclosure Protection. SepAware loses 0.050 (CI −0.093 to −0.006, p = 0.034), at the materiality line. CLLM (−0.090), label agreement (−0.108) and relabelling (−0.154) lose more. Choosing the rows that are most typical of their class makes the outcome easier to infer from the predictors, which is also why these rows are useful for training. Relabelling also costs 0.114 under the primary score.
  - **Second,** on COVID (267 training rows) SepAware's primary score is 0.119 lower than Standard's. It is still above the holdout reference (0.682 vs 0.665).
- SepAware's rows lie closer to the training data (median DCR −0.63 SD; 2.7 points more of them are nearer a training record than a test record). Exact copies stay essentially zero, and the distance attack does not exploit this.

**Caveats.**
- Kidney's MIA AUC is about 0.685 for *every* method, Standard included. This comes from the profile-grouped split, not from leakage: 54.5% of training rows share a profile with another training row, the largest profile has 1,100 rows, and by construction no test row shares a training profile. Only between-method contrasts are interpretable there.
- `relabel` keeps Standard's rows and changes only their labels, so its distance metrics equal Standard's exactly (differences of 0).

## Experiment 3: TabDDPM at several training budgets

Setup:
- TabDDPM: synthcity 0.2.12 `ddpm` plugin in a separate venv (`.venv-ddpm`; the main venv is unchanged).
- Class-conditional sampling of a 5×-quota pool, without synthcity's rejection loop, as prespecified.
- Budgets of 500 / 2,000 / 8,000 / 30,000 optimizer steps.
- Standard vs frozen SepAware, locked split, Holm across tasks within each budget.
- Reference: train-on-real (TRTR) with the same classifiers and threshold rule. Timing per unit is in `exp3_ddpm_timing.csv`: the 30,000-step fits took 10–29 minutes single-threaded.

**Minority F1, SepAware minus Standard, by budget.**

| Task | Steps | Seeds | Standard | SepAware | Diff | 95% CI | Holm p | AUPRC diff | Holm p | Real (TRTR) |
|---|---|---|---|---|---|---|---|---|---|---|
| Obesity | 500 | 3 | 0.174 | 0.254 | +0.080 | +0.050 to +0.109 | <0.001 | +0.037 | 0.148 | 0.332 |
| Obesity | 2,000 | 3 | 0.231 | 0.247 | +0.016 | -0.017 to +0.050 | 0.366 | +0.017 | 0.258 | 0.332 |
| Obesity | 8,000 | 3 | 0.306 | 0.288 | -0.018 | -0.046 to +0.010 | 0.293 | -0.003 | 0.301 | 0.332 |
| Obesity | 30,000 | 3 | 0.316 | 0.241 | -0.075 | -0.105 to -0.045 | <0.001 | -0.026 | 0.016 | 0.332 |
| Smoking | 500 | 3 | 0.152 | 0.207 | +0.055 | +0.022 to +0.087 | 0.007 | +0.036 | 0.059 | 0.298 |
| Smoking | 2,000 | 3 | 0.178 | 0.280 | +0.103 | +0.060 to +0.144 | <0.001 | +0.100 | 0.016 | 0.298 |
| Smoking | 8,000 | 3 | 0.276 | 0.294 | +0.017 | -0.002 to +0.037 | 0.184 | +0.016 | 0.148 | 0.298 |
| Smoking | 30,000 | 3 | 0.283 | 0.292 | +0.009 | -0.016 to +0.033 | 0.978 | +0.011 | 0.059 | 0.298 |
| Kidney | 500 | 3 | 0.003 | 0.007 | +0.004 | -0.007 to +0.020 | 1.000 | +0.019 | 0.016 | 0.191 |
| Kidney | 2,000 | 3 | 0.039 | 0.089 | +0.049 | +0.023 to +0.075 | 0.007 | +0.004 | 1.000 | 0.191 |
| Kidney | 8,000 | 3 | 0.029 | 0.078 | +0.049 | +0.020 to +0.078 | 0.058 | +0.020 | 0.059 | 0.191 |
| Kidney | 30,000 | 3 | 0.028 | 0.033 | +0.005 | -0.012 to +0.023 | 0.978 | +0.002 | 0.250 | 0.191 |
| COVID | 500 | 2 | 0.184 | 0.198 | +0.014 | -0.069 to +0.102 | 1.000 | +0.058 | 0.156 | 0.290 |
| COVID | 2,000 | 3 | 0.185 | 0.371 | +0.186 | +0.072 to +0.295 | 0.014 | +0.100 | 0.117 | 0.290 |
| COVID | 8,000 | 3 | 0.338 | 0.389 | +0.051 | -0.026 to +0.125 | 0.293 | +0.150 | 0.016 | 0.290 |
| COVID | 30,000 | 3 | 0.304 | 0.391 | +0.087 | -0.018 to +0.188 | 0.351 | +0.050 | 0.059 | 0.290 |

**Comparison with references** (best budget in parentheses):

| Task | Real (TRTR) | CTGAN-30 Standard | CTGAN-30 SepAware | TabDDPM best Standard | TabDDPM best SepAware |
|---|---|---|---|---|---|
| Obesity | 0.332 | 0.204 | 0.329 | 0.316 (30,000) | 0.288 (8,000) |
| Smoking | 0.298 | 0.156 | 0.278 | 0.283 (30,000) | 0.294 (8,000) |
| Kidney | 0.191 | 0.058 | 0.145 | 0.039 (2,000) | 0.089 (2,000) |
| COVID | 0.290 | 0.311 | 0.365 | 0.338 (8,000) | 0.391 (30,000) |

TabDDPM vs train-on-real (Holm p):
- **SepAware at 30,000 steps:**
  - Obesity −0.091 (p < 0.001)
  - Smoking −0.006 (0.71)
  - Kidney −0.158 (0.002)
  - COVID +0.101 (0.020)
- **Standard at 30,000 steps:**
  - Obesity −0.016 (0.45)
  - Smoking −0.015 (0.62)
  - Kidney −0.163 (0.004)
  - COVID +0.014 (0.68)

All contrasts are in `exp3_ddpm_tests.csv`.

**In plain terms.**
- The question was whether curation still helps when the generator is a well-trained diffusion model. The answer is **mostly no, and on one task it hurts**.
  - With an undertrained TabDDPM (500–2,000 steps), SepAware improves minority F1 on every task, by up to +0.19 (COVID, 2,000 steps). This matches the CTGAN results.
  - As training continues, random selection from TabDDPM gets much better (Obesity 0.174 → 0.316, Smoking 0.152 → 0.283), and SepAware's advantage disappears: +0.009 on Smoking and +0.005 on Kidney at 30,000 steps.
  - On Obesity it **reverses**: SepAware is 0.075 worse than random selection at 30,000 steps (all 9 pairs worse; AUPRC also worse, −0.026). It is also significantly below train-on-real, whereas random selection is not.
- A well-trained TabDDPM with random selection is within 0.02 of train-on-real on Obesity and Smoking, roughly what CTGAN-30 + SepAware achieves. Curation is best described as **compensating for a weak generator**, not as an addition to a strong one.
- Kidney is the exception in the other direction: TabDDPM never learns the minority class well (best 0.089 vs 0.191 on real data). SepAware's modest gains at 2,000–8,000 steps do not close that gap.
- COVID keeps a positive SepAware gain at every budget (+0.05 to +0.19) and even exceeds train-on-real at 8,000–30,000 steps. With a test fold of about 67 records (roughly 18 deaths) the CIs are wide, and only the 2,000-step contrast survives Holm. COVID also has the memorisation issues described below.
- No formal trend test was prespecified, so the trend is described, not tested.

**Excluded unit: covid_mortality, 500 steps, seed 1.**
- This unit could not be scored. The cause is **mode collapse, not an absence of minority cases**: sampling is conditional on the label, so TabDDPM generated the requested 350 death rows for every 500-step seed. The detail is in `exp3_ddpm_degenerate_units.csv`, produced by `diagnose_review_ddpm_degenerate.py`.
- Those rows collapse onto very few distinct predictor profiles: 9, 20 and 9 distinct positive profiles for seeds 0, 1 and 2, against 12–59 negative profiles.
- In the Standard selection for seed 1, the 70 chosen positives are 7 distinct profiles, one holding 51% of them. The synthetic-only threshold rule uses a 3-fold CV grouped by identical predictor profile. That split put every positive profile into the validation part of one fold, so its training part had 0 positives (positives per inner training fold: 70 / 70 / 0). Logistic regression cannot be fit on one class.
- SepAware's selection for the same seed has 16 distinct positive profiles and was scoreable (60 / 70 / 10). The other two seeds were scoreable for both methods, though with only 3–7 distinct positive profiles.
- As instructed, the pool was not regenerated and the seed was not changed. The whole (task, budget, seed) pair is dropped from the paired tests, so COVID at 500 steps uses 2 seeds × 3 classifiers = 6 pairs, with the train-on-real and CTGAN references restricted to the same seeds. It is also excluded from the Exp 3 privacy tables (11 instead of 12 pairs at 500 steps).
- This degenerate output at 500 steps is itself a result: an undertrained diffusion model on 267 rows produces near-duplicate minority records.
- The original evaluation loop retried this unit every 5 minutes (281 failed attempts) before it was stopped. That cost compute time only, with no effect on results.

**Privacy of TabDDPM pools** (SepAware minus Standard; `exp3_ddpm_privacy_*.csv`):
- Disclosure Protection is at or above Standard's at every budget: +0.020, +0.046, −0.006, +0.021 pooled over tasks. COVID at 500 steps is the exception (−0.253, on degenerate pools).
- SepAware's MIA AUC is never more than 0.04 above Standard's (largest: Kidney, 500 steps, +0.039), so nothing reaches the materiality thresholds. On COVID at 30,000 steps it is 0.071 *lower*.
- **TabDDPM itself raises privacy concerns on the small COVID data set, with either selection.**
  - The membership-inference AUC rises with training: Standard 0.55 → 0.79, SepAware 0.56 → 0.72.
  - At 2,000 steps about 24% of synthetic rows (both methods) are exact copies of a training record. They match none of the test records and none of a size-matched training subsample, which points to copying of specific training records.
- On Kidney, 19–25% of synthetic rows exactly match a training row at 8,000–30,000 steps. Kidney's predictors are coarse counts, and its largest profile holds 26% of training rows, so this is consistent with reproducing the dominant profiles. Under the profile-grouped split it cannot be told apart from memorisation.
- The Vigitel tasks show no exact matches and MIA AUC of 0.49–0.53 at every budget.

## Deviations from the protocol

1. **`relabel` on Kidney is not estimable.** Relabelling left 0–1 positive rows, so the classifiers cannot be fit. These units record `not_estimable` and are left out of the Holm families for that contrast.
2. **Exp 3 excluded unit.** covid_mortality / 500 steps / seed 1 could not be scored: single-class inner training fold in the Standard selection; see above. It was excluded from the paired tests and privacy tables without regeneration. Per-cell seed counts are given in the `n_seeds` and `excluded_seeds` columns of `exp3_ddpm_tests.csv` and `exp3_ddpm_summary.csv`.
3. **Exp 2 reference row.** The holdout reference has no MIA values (MIA is undefined when the test fold is the synthetic set); they are blank rather than computed.
4. **TabDDPM was run without synthcity's rejection loop.** This was prespecified, not a deviation, and is listed here for visibility. Library pins in the separate venv: opacus 1.4.1 and transformers < 4.45 (needed for synthcity to import with torch 2.2.2).

## What was not done

- No formal trend test over TabDDPM budgets (not prespecified).
- No additional seeds and no replacement for the degenerate COVID unit.
- TabDDPM was evaluated on the locked split only (as prespecified), not in the nested design.
- No manuscript text or tables were changed. Nothing was pushed or merged.

## Files

| File | Content |
|---|---|
| `exp1_locked_summary.csv` | Exp 1 mean metrics by task × method, locked split |
| `exp1_locked_tests.csv`, `exp1_nested_tests.csv` | All Exp 1 contrasts with CIs, swap/Wilcoxon p, Holm p |
| `exp1_selection.csv` | Selection diagnostics (shortfall, overlap, α-support, relabel balance) |
| `exp2_privacy_summary.csv` | Privacy metrics by task × method with 95% CIs |
| `exp2_privacy_differences.csv`, `exp2_privacy_overall.csv` | Method minus Standard, per task and pooled (Wilcoxon) |
| `exp3_ddpm_tests.csv`, `exp3_ddpm_summary.csv` | Exp 3 contrasts (vs Standard, vs real) and means incl. references |
| `exp3_ddpm_timing.csv` | Fit/sample time, epochs, final loss by task × budget |
| `exp3_ddpm_privacy_*.csv` | Exp 3 privacy, as for Exp 2 |
| `exp3_ddpm_degenerate_units.csv` | Diagnosis of the unscoreable COVID 500-step unit |
