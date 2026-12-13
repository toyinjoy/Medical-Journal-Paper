# Inference and benchmark audit: review items 12, 13 and 16

Scripts: `code/scripts/audit_benchmarks.py` (items 12, 13) and `code/scripts/audit_inference.py` (item 16).
Outputs: `results/rebuild/audit/benchmarks_*.csv` and `results/rebuild/audit/inference_*.csv`. Intermediate per-design
files and the refitted BRFSS TRTR predictions are in `results/rebuild/audit/_cache/`.
All numbers come from the saved per-record predictions, which were only read. No manuscript file was changed.

Conventions used throughout:

- Every score is the mean over the nine models (3 generator seeds × 3 classifiers). Each model uses its own threshold, learned from its training data.
- Designs:
  - **locked**: fold 0 at 30 epochs.
  - **nested**: outer folds 0–4 pooled, so every record is tested once. AUPRC is computed on the pooled predictions of the fold-specific models, as in `analyze_nested.py`.
  - **brfss**: five folds pooled.
- SepAware means the frozen configuration. The nested "selected" configuration appears only in the item-16 tables.
- TRTR means the same three classifiers and the same training-only threshold rule, fitted to the real training rows. Locked TRTR comes from `_predictions/locked/<task>/trtr_s*.npz` and nested TRTR from `_predictions/trtr_outer/`. BRFSS TRTR predictions had not been saved, so they were refitted (see "Not possible / caveats").
- CIs are percentile intervals from 5,000 bootstrap resamples of test feature-profile groups. In each resample, all 27 models (Standard, SepAware and TRTR) are re-scored on the same rows, and π and the baselines are recomputed. p-values come from 10,000-permutation paired swap tests with the +1 correction.

## Item 12: absolute scores and their benchmarks

### 12a. Master tables, one per design

**Locked fold 0 (30 epochs)**

| Task | n (pos) | π | All-pos F1 2π/(1+π) | Random F1 = π | Minority F1 Std / Sepa / TRTR | Macro-F1 Std / Sepa / TRTR [all-pos; random 0.5] | AUPRC Std / Sepa / TRTR [chance π] |
|---|---|---|---|---|---|---|---|
| Obesity | 998 (162) | 0.162 | 0.279 | 0.162 | 0.204 / 0.329 / 0.332 | 0.466 / 0.511 / 0.561 [0.140] | 0.163 / 0.238 / 0.247 |
| Smoking | 1000 (104) | 0.104 | 0.188 | 0.104 | 0.156 / 0.278 / 0.298 | 0.479 / 0.539 / 0.582 [0.094] | 0.118 / 0.231 / 0.257 |
| Kidney | 817 (56) | 0.069 | 0.128 | 0.069 | 0.058 / 0.145 / 0.191 | 0.483 / 0.527 / 0.546 [0.064] | 0.072 / 0.106 / 0.121 |
| COVID-19 | 67 (13) | 0.194 | 0.325 | 0.194 | 0.311 / 0.365 / 0.290 | 0.418 / 0.577 / 0.442 [0.163] | 0.218 / 0.296 / 0.276 |

**Nested CV, outer folds pooled**

| Task | n (pos) | π | All-pos F1 2π/(1+π) | Random F1 = π | Minority F1 Std / Sepa / TRTR | Macro-F1 Std / Sepa / TRTR [all-pos; random 0.5] | AUPRC Std / Sepa / TRTR [chance π] |
|---|---|---|---|---|---|---|---|
| Obesity | 5000 (851) | 0.170 | 0.291 | 0.170 | 0.223 / 0.356 / 0.375 | 0.482 / 0.556 / 0.587 [0.145] | 0.170 / 0.266 / 0.284 |
| Smoking | 5000 (616) | 0.123 | 0.219 | 0.123 | 0.185 / 0.327 / 0.344 | 0.488 / 0.570 / 0.605 [0.110] | 0.135 / 0.270 / 0.291 |
| Kidney | 5000 (267) | 0.053 | 0.101 | 0.053 | 0.055 / 0.126 / 0.178 | 0.491 / 0.494 / 0.555 [0.051] | 0.051 / 0.076 / 0.114 |
| COVID-19 | 334 (83) | 0.249 | 0.398 | 0.249 | 0.324 / 0.396 / 0.382 | 0.455 / 0.555 / 0.518 [0.199] | 0.251 / 0.313 / 0.325 |

**BRFSS, five folds pooled**

| Task | n (pos) | π | All-pos F1 2π/(1+π) | Random F1 = π | Minority F1 Std / Sepa / TRTR | Macro-F1 Std / Sepa / TRTR [all-pos; random 0.5] | AUPRC Std / Sepa / TRTR [chance π] |
|---|---|---|---|---|---|---|---|
| BRFSS obesity | 5000 (1654) | 0.331 | 0.497 | 0.331 | 0.447 / 0.514 / 0.533 | 0.436 / 0.587 / 0.558 [0.249] | 0.330 / 0.469 / 0.479 |
| BRFSS smoking | 5000 (550) | 0.110 | 0.198 | 0.110 | 0.162 / 0.314 / 0.360 | 0.509 / 0.572 / 0.623 [0.099] | 0.124 / 0.250 / 0.285 |

Baselines:

- All-positive minority F1 = 2π/(1+π). Its macro-F1 is half of that, because the negative-class F1 is 0.
- A random classifier that labels a fraction π positive has population minority F1 = π and macro-F1 ≈ 0.5.
- A random ranking has AUPRC = π.

Full columns, with bootstrap CIs for every absolute score, are in `benchmarks_locked.csv`, `benchmarks_nested.csv` and `benchmarks_brfss.csv`.

### 12b. SepAware − TRTR, with CIs and p-values (`benchmarks_sepaware_vs_trtr.csv`)

| Design | Task | Metric | SepAware | TRTR | Diff (95% CI) | p record (Holm) | p group (Holm) | wins/9 |
|---|---|---|---|---|---|---|---|---|
| locked | Obesity | minority_f1 | 0.329 | 0.332 | -0.003 (-0.029, +0.024) | 0.817 (0.817) | 0.826 (0.826) | 4 |
| locked | Obesity | macro_f1 | 0.511 | 0.561 | -0.049 (-0.068, -0.030) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |
| locked | Obesity | auprc | 0.238 | 0.247 | -0.010 (-0.037, +0.014) | 0.417 (0.835) | 0.419 (0.839) | 3 |
| locked | Smoking | minority_f1 | 0.278 | 0.298 | -0.020 (-0.045, +0.006) | 0.102 (0.305) | 0.099 (0.298) | 3 |
| locked | Smoking | macro_f1 | 0.539 | 0.582 | -0.043 (-0.058, -0.027) | <0.001 (<0.001) | <0.001 (<0.001) | 1 |
| locked | Smoking | auprc | 0.231 | 0.257 | -0.026 (-0.053, +0.003) | 0.067 (0.270) | 0.060 (0.240) | 1 |
| locked | Kidney | minority_f1 | 0.145 | 0.191 | -0.047 (-0.092, -0.002) | 0.070 (0.280) | 0.069 (0.276) | 2 |
| locked | Kidney | macro_f1 | 0.527 | 0.546 | -0.019 (-0.045, +0.006) | 0.183 (0.183) | 0.176 (0.176) | 2 |
| locked | Kidney | auprc | 0.106 | 0.121 | -0.016 (-0.050, +0.012) | 0.244 (0.732) | 0.260 (0.781) | 3 |
| locked | COVID-19 | minority_f1 | 0.365 | 0.290 | +0.075 (-0.049, +0.201) | 0.237 (0.474) | 0.249 (0.497) | 6 |
| locked | COVID-19 | macro_f1 | 0.577 | 0.442 | +0.135 (+0.050, +0.225) | 0.003 (0.006) | 0.004 (0.009) | 8 |
| locked | COVID-19 | auprc | 0.296 | 0.276 | +0.021 (-0.124, +0.157) | 0.745 (0.835) | 0.737 (0.839) | 6 |
| nested | Obesity | minority_f1 | 0.356 | 0.375 | -0.019 (-0.029, -0.008) | <0.001 (0.001) | <0.001 (0.002) | 0 |
| nested | Obesity | macro_f1 | 0.556 | 0.587 | -0.031 (-0.038, -0.024) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |
| nested | Obesity | auprc | 0.266 | 0.284 | -0.017 (-0.028, -0.007) | 0.002 (0.004) | 0.002 (0.004) | 0 |
| nested | Smoking | minority_f1 | 0.327 | 0.344 | -0.017 (-0.029, -0.004) | 0.007 (0.014) | 0.006 (0.019) | 0 |
| nested | Smoking | macro_f1 | 0.570 | 0.605 | -0.036 (-0.043, -0.028) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |
| nested | Smoking | auprc | 0.270 | 0.291 | -0.022 (-0.035, -0.009) | <0.001 (0.003) | <0.001 (0.002) | 0 |
| nested | Kidney | minority_f1 | 0.126 | 0.178 | -0.052 (-0.075, -0.006) | <0.001 (<0.001) | 0.029 (0.059) | 1 |
| nested | Kidney | macro_f1 | 0.494 | 0.555 | -0.061 (-0.112, -0.007) | <0.001 (<0.001) | 0.008 (0.016) | 0 |
| nested | Kidney | auprc | 0.076 | 0.114 | -0.038 (-0.054, -0.014) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |
| nested | COVID-19 | minority_f1 | 0.396 | 0.382 | +0.013 (-0.029, +0.058) | 0.545 (0.545) | 0.557 (0.557) | 6 |
| nested | COVID-19 | macro_f1 | 0.555 | 0.518 | +0.037 (+0.004, +0.070) | 0.027 (0.027) | 0.033 (0.033) | 9 |
| nested | COVID-19 | auprc | 0.313 | 0.325 | -0.012 (-0.063, +0.037) | 0.612 (0.612) | 0.607 (0.607) | 4 |
| brfss | BRFSS obesity | minority_f1 | 0.514 | 0.533 | -0.019 (-0.027, -0.011) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |
| brfss | BRFSS obesity | macro_f1 | 0.587 | 0.558 | +0.029 (+0.022, +0.037) | <0.001 (<0.001) | <0.001 (<0.001) | 9 |
| brfss | BRFSS obesity | auprc | 0.469 | 0.479 | -0.011 (-0.019, -0.003) | 0.008 (0.008) | 0.012 (0.012) | 2 |
| brfss | BRFSS smoking | minority_f1 | 0.314 | 0.360 | -0.046 (-0.059, -0.032) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |
| brfss | BRFSS smoking | macro_f1 | 0.572 | 0.623 | -0.051 (-0.059, -0.042) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |
| brfss | BRFSS smoking | auprc | 0.250 | 0.285 | -0.035 (-0.052, -0.020) | <0.001 (<0.001) | <0.001 (<0.001) | 0 |

Holm adjustment is across tasks within design × metric × test. Record-level and group-level swaps of the nine prediction pairs are done jointly. AUPRC swaps use within-model rank percentiles; see item 16.

**COVID-19 (nested).** These rows reproduce the review's numbers exactly, using the seeds of `analyze_cutoff.py` / `analyze_cutoff_tests.py`.

- Minority F1 is 0.396 with SepAware and 0.382 with TRTR. The difference is +0.013 (95% CI −0.029 to +0.058), p = 0.545; 6 of 9 pairs favor SepAware.
- All-positive F1 is 0.398. It is above both point estimates.
- Macro-F1 gain is +0.037 (0.004 to 0.070), p = 0.027 (record swap) and 0.033 (group swap).
- AUPRC is 0.313 against 0.325, a difference of −0.012 (−0.063 to +0.037).

These results show neither equivalence nor superiority on minority F1. No equivalence margin was prespecified. The CI allows a deficit of 0.03 and a gain of 0.06. Clinical substitution and a data-scarcity advantage remain unestablished. On the locked fold the corresponding values are 0.365 against 0.290, a difference of +0.075 (−0.049 to +0.201), with all-positive F1 = 0.325.

**Kidney.**

- Nested: minority F1 is 0.126 with SepAware and 0.178 with TRTR, a difference of −0.052 (−0.075 to −0.006). The record-level Holm p is < 0.001; the group-level Holm p is 0.059.
- Locked: 0.145 against 0.191.
- The nested macro-F1 gain of SepAware over Standard is only +0.003 (−0.038 to +0.048), with group-swap p = 1.0 after Holm. Macro-F1 stays near the random-classifier value of 0.5 for both Standard (0.491) and SepAware (0.494), against 0.555 for TRTR.
- Nested AUPRC is 0.076 against 0.114, a difference of −0.038 (−0.054 to −0.014). Standard's nested AUPRC of 0.051 is at chance (π = 0.053).

## Item 13: absolute F1, raw ratio, gap recovery, three baselines

The three quantities are distinct:

- **Absolute score**: the tables above.
- **Raw ratio**: x / TRTR. The denominator is the TRTR score.
- **Gap recovery**: (x − b) / (TRTR − b). The numerator is x − b, the denominator is TRTR − b, and b is the baseline.

Gap recovery is computed for minority F1 against b = π (random classifier), for minority F1 against b = 2π/(1+π) (all positive), and for AUPRC against b = π (random ranking).

**Stability criterion (all metrics).** A gap recovery is reported only if the lower 2.5% bootstrap bound of its denominator TRTR − b is above 0. Otherwise it is "not estimable". Point estimates are kept in the CSV.

Why this criterion: when the denominator can be at or below 0, the ratio is unbounded or changes sign. Its bootstrap CI then carries no information. The CSV column `share_replicates_denominator_le_0` gives the fraction of resamples with a non-positive denominator.

### 13a. Raw ratios SepAware / TRTR (95% CI)

**Locked fold 0 (30 epochs)**

| Task | Minority F1 | Macro-F1 | AUPRC |
|---|---|---|---|
| Obesity | 99% (92%, 108%) | 91% (88%, 94%) | 96% (87%, 106%) |
| Smoking | 93% (86%, 102%) | 93% (90%, 95%) | 90% (81%, 101%) |
| Kidney | 76% (58%, 99%) | 97% (92%, 101%) | 87% (68%, 111%) |
| COVID-19 | 126% (84%, 202%) | 131% (110%, 159%) | 108% (70%, 175%) |

**Nested CV, outer folds pooled**

| Task | Minority F1 | Macro-F1 | AUPRC |
|---|---|---|---|
| Obesity | 95% (92%, 98%) | 95% (94%, 96%) | 94% (90%, 98%) |
| Smoking | 95% (92%, 99%) | 94% (93%, 95%) | 92% (89%, 97%) |
| Kidney | 71% (60%, 96%) | 89% (80%, 99%) | 67% (56%, 88%) |
| COVID-19 | 103% (92%, 116%) | 107% (101%, 114%) | 96% (83%, 112%) |

**BRFSS, five folds pooled**

| Task | Minority F1 | Macro-F1 | AUPRC |
|---|---|---|---|
| BRFSS obesity | 96% (95%, 98%) | 105% (104%, 107%) | 98% (96%, 99%) |
| BRFSS smoking | 87% (84%, 91%) | 92% (91%, 93%) | 88% (83%, 93%) |

**Check of the review's obesity example (locked).** The raw AUPRC ratio is 0.238 / 0.247 = 96% (87% to 106%). After subtracting the chance baseline π = 0.162, gap recovery is 0.075 / 0.085 = 88.7% (65.2% to 117.9%). This matches the review's numbers and Table 10.

### 13b. Gap recovery with explicit numerator and denominator (`benchmarks_gap_recovery.csv`)

| Design | Task | Metric, baseline b | Numerator x−b: Std / Sepa | Denominator TRTR−b (95% CI); share ≤0 | Stable | Standard | SepAware |
|---|---|---|---|---|---|---|---|
| locked | Obesity | minority F1, baseline π = 0.162 | 0.041 / 0.167 | 0.170 (0.129, 0.209); 0.00 | yes | 24.4% (13.2%, 39.0%) | 98.1% (84.9%, 117.2%) |
| locked | Obesity | minority F1, baseline 2π/(1+π) = 0.279 | -0.076 / 0.050 | 0.053 (0.012, 0.092); 0.00 | yes | -142.6% (-545.2%, -71.8%) | 93.9% (55.7%, 230.3%) |
| locked | Obesity | AUPRC, baseline π = 0.162 | 0.000 / 0.075 | 0.085 (0.055, 0.132); 0.00 | yes | 0.5% (-6.4%, 18.7%) | 88.7% (65.2%, 117.9%) |
| locked | Smoking | minority F1, baseline π = 0.104 | 0.052 / 0.174 | 0.194 (0.140, 0.245); 0.00 | yes | 27.0% (17.6%, 40.2%) | 89.8% (79.7%, 103.7%) |
| locked | Smoking | minority F1, baseline 2π/(1+π) = 0.188 | -0.032 / 0.090 | 0.110 (0.059, 0.159); 0.00 | yes | -29.2% (-65.8%, -9.5%) | 81.9% (65.3%, 108.1%) |
| locked | Smoking | AUPRC, baseline π = 0.104 | 0.014 / 0.127 | 0.153 (0.098, 0.226); 0.00 | yes | 9.3% (3.9%, 23.0%) | 83.0% (69.5%, 102.1%) |
| locked | Kidney | minority F1, baseline π = 0.069 | -0.011 / 0.076 | 0.123 (0.066, 0.174); 0.00 | yes | -8.6% (-28.3%, 9.5%) | 62.0% (32.5%, 98.8%) |
| locked | Kidney | minority F1, baseline 2π/(1+π) = 0.128 | -0.070 / 0.016 | 0.063 (0.008, 0.113); 0.01 | yes | -111.8% (-545.0%, -42.4%) | 25.9% (-124.6%, 104.0%) |
| locked | Kidney | AUPRC, baseline π = 0.069 | 0.003 / 0.037 | 0.053 (0.029, 0.102); 0.00 | yes | 6.1% (-2.7%, 34.5%) | 70.7% (38.4%, 127.6%) |
| locked | COVID-19 | minority F1, baseline π = 0.194 | 0.117 / 0.171 | 0.096 (-0.015, 0.198); 0.04 | no | not estimable [point 122%] | not estimable [point 178%] |
| locked | COVID-19 | minority F1, baseline 2π/(1+π) = 0.325 | -0.014 / 0.040 | -0.035 (-0.148, 0.073); 0.74 | no | not estimable [point 39%] | not estimable [point -113%] |
| locked | COVID-19 | AUPRC, baseline π = 0.194 | 0.024 / 0.102 | 0.082 (-0.004, 0.301); 0.03 | no | not estimable [point 30%] | not estimable [point 126%] |
| nested | Obesity | minority F1, baseline π = 0.170 | 0.053 / 0.185 | 0.205 (0.187, 0.222); 0.00 | yes | 26.0% (21.8%, 30.6%) | 90.7% (86.1%, 95.6%) |
| nested | Obesity | minority F1, baseline 2π/(1+π) = 0.291 | -0.067 / 0.065 | 0.084 (0.066, 0.102); 0.00 | yes | -80.4% (-109.5%, -61.9%) | 77.3% (66.0%, 88.4%) |
| nested | Obesity | AUPRC, baseline π = 0.170 | -0.000 / 0.096 | 0.114 (0.097, 0.134); 0.00 | yes | -0.3% (-3.3%, 4.6%) | 84.6% (76.0%, 94.0%) |
| nested | Smoking | minority F1, baseline π = 0.123 | 0.062 / 0.204 | 0.221 (0.198, 0.243); 0.00 | yes | 27.9% (23.7%, 32.6%) | 92.5% (87.6%, 98.0%) |
| nested | Smoking | minority F1, baseline 2π/(1+π) = 0.219 | -0.035 / 0.108 | 0.124 (0.103, 0.147); 0.00 | yes | -27.8% (-40.4%, -18.3%) | 86.7% (78.8%, 96.2%) |
| nested | Smoking | AUPRC, baseline π = 0.123 | 0.012 / 0.146 | 0.168 (0.142, 0.200); 0.00 | yes | 6.8% (4.4%, 11.2%) | 87.0% (80.6%, 94.1%) |
| nested | Kidney | minority F1, baseline π = 0.053 | 0.002 / 0.073 | 0.125 (0.095, 0.151); 0.00 | yes | 1.6% (-11.1%, 12.2%) | 58.5% (46.5%, 94.0%) |
| nested | Kidney | minority F1, baseline 2π/(1+π) = 0.101 | -0.046 / 0.025 | 0.077 (0.042, 0.106); 0.00 | yes | -59.8% (-148.8%, -28.5%) | 32.6% (16.4%, 87.2%) |
| nested | Kidney | AUPRC, baseline π = 0.053 | -0.003 / 0.023 | 0.061 (0.044, 0.082); 0.00 | yes | -4.3% (-7.8%, 5.8%) | 37.7% (24.8%, 72.4%) |
| nested | COVID-19 | minority F1, baseline π = 0.249 | 0.075 / 0.147 | 0.134 (0.082, 0.182); 0.00 | yes | 56.2% (29.9%, 103.0%) | 109.8% (78.7%, 151.8%) |
| nested | COVID-19 | minority F1, baseline 2π/(1+π) = 0.398 | -0.074 / -0.003 | -0.016 (-0.070, 0.035); 0.73 | no | not estimable [point 474%] | not estimable [point 16%] |
| nested | COVID-19 | AUPRC, baseline π = 0.249 | 0.002 / 0.064 | 0.077 (0.032, 0.148); 0.00 | yes | 3.1% (-17.1%, 69.8%) | 84.0% (43.2%, 174.5%) |
| brfss | BRFSS obesity | minority F1, baseline π = 0.331 | 0.116 / 0.183 | 0.202 (0.192, 0.212); 0.00 | yes | 57.5% (53.6%, 61.6%) | 90.7% (86.7%, 94.6%) |
| brfss | BRFSS obesity | minority F1, baseline 2π/(1+π) = 0.497 | -0.050 / 0.017 | 0.036 (0.025, 0.046); 0.00 | yes | -141.5% (-207.2%, -104.6%) | 47.0% (12.6%, 70.3%) |
| brfss | BRFSS obesity | AUPRC, baseline π = 0.331 | -0.000 / 0.138 | 0.149 (0.132, 0.168); 0.00 | yes | -0.2% (-3.9%, 4.8%) | 92.7% (87.4%, 98.0%) |
| brfss | BRFSS smoking | minority F1, baseline π = 0.110 | 0.052 / 0.204 | 0.250 (0.226, 0.274); 0.00 | yes | 20.7% (16.5%, 25.1%) | 81.7% (77.3%, 86.6%) |
| brfss | BRFSS smoking | minority F1, baseline 2π/(1+π) = 0.198 | -0.036 / 0.116 | 0.162 (0.138, 0.185); 0.00 | yes | -22.5% (-32.2%, -14.4%) | 71.8% (65.4%, 78.8%) |
| brfss | BRFSS smoking | AUPRC, baseline π = 0.110 | 0.014 / 0.140 | 0.175 (0.149, 0.208); 0.00 | yes | 8.1% (5.7%, 12.4%) | 80.0% (72.4%, 88.2%) |

**COVID-19 AUPRC gap recovery.**

- Locked (13 deaths): the numerator is 0.102 and the denominator is 0.082. The point estimate is 125.6%, consistent with the review's ≈124% from rounded values. The 95% CI is −333% to 1080%. The denominator CI is (−0.004, 0.301), and 3.2% of resamples have a denominator ≤ 0. By the criterion it is **not estimable**.
- Nested (83 deaths): the numerator is 0.064 and the denominator is 0.077 (0.032 to 0.148). SepAware recovers 84.0% (43.2% to 174.5%) of the AUPRC gap. Standard recovers 3.1% (−17.1% to 69.8%). This value is estimable.

Table 10 omits COVID-19 AUPRC gap recovery because TRTR minority F1 is below the all-positive F1. That is an F1 argument. The AUPRC verdict should rest on the AUPRC denominator itself: not estimable on the locked fold, estimable but imprecise in the nested design.

**Other gap-recovery findings.**

- Against the all-positive baseline, Standard is negative everywhere: its minority F1 is below predicting everyone positive.
- SepAware's gap recovery is lower against the all-positive baseline than against π. Locked kidney: 26% (−125% to 104%) against all-positive, compared with 62% against π. BRFSS obesity: 47% against all-positive, compared with 91% against π.
- COVID-19 F1 against the all-positive baseline is not estimable in either design. TRTR − 2π/(1+π) is −0.035 (locked) and −0.016 (nested).
- Locked COVID-19 F1 against π is also not estimable: the denominator CI is −0.015 to 0.198.

## Item 16: unit of inference, dependence, group-level tests and Holm families

**Statement of the unit of inference.**

- The units resampled or swapped are test records (record-level tests) or test feature-profile groups (group-level tests and all bootstrap CIs).
- The nine (seed × classifier) models are kept together throughout. In a swap test, each record's or group's nine pairs are swapped jointly. In the bootstrap, all models are re-scored on the same resample.
- The three classifiers within a seed share the generator, the synthetic training set and the test records. The three seeds share the test records and the real training partition.
- So "9/9 wins" shows agreement in direction across nine correlated models. It is not nine independent replications. Exact Wilcoxon p-values over these pairs, including those for macro-F1, are descriptive. With 9 pairs the smallest attainable p is 0.0039, or 0.016 after Holm across 4 tasks.
- All p-values and CIs condition on the fitted models. They do not capture variability from refitting generators or classifiers. In nested CV they also do not capture the dependence created by outer training sets overlapping in 3 of 4 folds.
- Group counts:
  - Locked: 976/998, 1000/1000, 650/817 and 66/67 groups/records.
  - Nested: 4886/5000, 5000/5000, 2695/5000 and 331/334.
  - BRFSS: 4252/5000 and 4856/5000.
  - So group-level and record-level tests coincide except for kidney, where groups are larger.

**AUPRC swap test.**

- Before swapping, each model's probabilities are replaced by within-model rank percentiles. This leaves every model's AUPRC unchanged and puts both methods on one scale.
- Swapping raw probabilities mixes differently calibrated models: SepAware's risks are inflated relative to Standard and TRTR. That inflates the permutation variance and makes the test conservative. Examples, raw → rank, group p: locked COVID-19 SepAware vs Standard 0.242 → 0.098; BRFSS obesity SepAware − TRTR 0.288 → 0.012.
- Raw-scale p-values are kept as `p_*_swap_raw_scale` where they were computed.
- The fast swap implementation was checked against a direct re-sorting implementation; the p-values were identical.

### 16a. SepAware (or selected) − Standard with group-level tests, next to Wilcoxon (`inference_group_contrasts.csv`)

| Design | Comparison | Task | Metric | Diff (group-bootstrap 95% CI) | Holm p record swap | Holm p group swap | Holm p Wilcoxon (recomputed / published) | wins |
|---|---|---|---|---|---|---|---|---|
| locked | sepaware | Obesity | minority_f1 | +0.125 (+0.088, +0.161) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| locked | sepaware | Obesity | macro_f1 | +0.045 (+0.017, +0.074) | 0.014 | 0.013 | 0.023 / 0.023 | 8/9 |
| locked | sepaware | Obesity | auprc | +0.075 (+0.042, +0.115) | <0.001 | <0.001 | 0.016 | 9/9 |
| locked | sepaware | Smoking | minority_f1 | +0.122 (+0.080, +0.163) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| locked | sepaware | Smoking | macro_f1 | +0.060 (+0.033, +0.087) | <0.001 | <0.001 | 0.023 / 0.023 | 8/9 |
| locked | sepaware | Smoking | auprc | +0.113 (+0.063, +0.176) | <0.001 | <0.001 | 0.016 | 9/9 |
| locked | sepaware | Kidney | minority_f1 | +0.087 (+0.035, +0.137) | 0.011 | 0.007 | 0.023 / 0.023 | 8/9 |
| locked | sepaware | Kidney | macro_f1 | +0.044 (+0.015, +0.073) | 0.014 | 0.013 | 0.023 / 0.023 | 8/9 |
| locked | sepaware | Kidney | auprc | +0.034 (+0.010, +0.070) | 0.012 | 0.012 | 0.016 | 8/9 |
| locked | sepaware | COVID-19 | minority_f1 | +0.053 (-0.088, +0.194) | 0.447 | 0.454 | 0.203 / 0.203 | 7/9 |
| locked | sepaware | COVID-19 | macro_f1 | +0.159 (+0.056, +0.262) | 0.014 | 0.013 | 0.016 / 0.016 | 9/9 |
| locked | sepaware | COVID-19 | auprc | +0.078 (-0.006, +0.215) | 0.099 | 0.098 | 0.016 | 9/9 |
| nested | sepaware | Obesity | minority_f1 | +0.132 (+0.115, +0.149) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | sepaware | Obesity | macro_f1 | +0.074 (+0.061, +0.087) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| nested | sepaware | Obesity | auprc | +0.096 (+0.080, +0.116) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | sepaware | Smoking | minority_f1 | +0.143 (+0.124, +0.161) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | sepaware | Smoking | macro_f1 | +0.082 (+0.069, +0.093) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| nested | sepaware | Smoking | auprc | +0.135 (+0.111, +0.160) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | sepaware | Kidney | minority_f1 | +0.071 (+0.050, +0.117) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | sepaware | Kidney | macro_f1 | +0.003 (-0.038, +0.048) | 0.607 | 1.000 | 0.910 / 0.910 | 6/9 |
| nested | sepaware | Kidney | auprc | +0.026 (+0.014, +0.045) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | sepaware | COVID-19 | minority_f1 | +0.072 (+0.012, +0.132) | 0.016 | 0.017 | 0.016 | 9/9 |
| nested | sepaware | COVID-19 | macro_f1 | +0.101 (+0.054, +0.146) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| nested | sepaware | COVID-19 | auprc | +0.062 (+0.014, +0.118) | 0.013 | 0.010 | 0.016 | 9/9 |
| nested | selected | Obesity | minority_f1 | +0.136 (+0.118, +0.154) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | selected | Obesity | macro_f1 | +0.074 (+0.061, +0.086) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| nested | selected | Obesity | auprc | +0.098 (+0.081, +0.118) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | selected | Smoking | minority_f1 | +0.143 (+0.125, +0.161) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | selected | Smoking | macro_f1 | +0.080 (+0.068, +0.092) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| nested | selected | Smoking | auprc | +0.130 (+0.106, +0.158) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | selected | Kidney | minority_f1 | +0.076 (+0.055, +0.123) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | selected | Kidney | macro_f1 | +0.001 (-0.038, +0.045) | 0.884 | 1.000 | 0.910 / 0.910 | 6/9 |
| nested | selected | Kidney | auprc | +0.029 (+0.017, +0.049) | <0.001 | <0.001 | 0.016 | 9/9 |
| nested | selected | COVID-19 | minority_f1 | +0.064 (+0.001, +0.126) | 0.032 | 0.037 | 0.016 | 9/9 |
| nested | selected | COVID-19 | macro_f1 | +0.094 (+0.047, +0.142) | <0.001 | <0.001 | 0.016 / 0.016 | 9/9 |
| nested | selected | COVID-19 | auprc | +0.053 (+0.008, +0.109) | 0.026 | 0.024 | 0.016 | 9/9 |
| brfss | sepaware | BRFSS obesity | minority_f1 | +0.067 (+0.054, +0.081) | <0.001 | <0.001 | 0.008 | 9/9 |
| brfss | sepaware | BRFSS obesity | macro_f1 | +0.151 (+0.138, +0.163) | <0.001 | <0.001 | 0.008 / 0.008 | 9/9 |
| brfss | sepaware | BRFSS obesity | auprc | +0.138 (+0.120, +0.157) | <0.001 | <0.001 | 0.008 | 9/9 |
| brfss | sepaware | BRFSS smoking | minority_f1 | +0.153 (+0.133, +0.173) | <0.001 | <0.001 | 0.008 | 9/9 |
| brfss | sepaware | BRFSS smoking | macro_f1 | +0.063 (+0.051, +0.075) | <0.001 | <0.001 | 0.008 / 0.008 | 9/9 |
| brfss | sepaware | BRFSS smoking | auprc | +0.126 (+0.103, +0.152) | <0.001 | <0.001 | 0.008 | 9/9 |

How to read the table:

- Holm is applied across the 4 tasks (2 for BRFSS) within each design × comparison × metric × test.
- "Published" Wilcoxon values are taken from:
  - locked: `augmentation_tests.csv`, rows `tstr_sepaware` vs `tstr_standard`. These are identical to `macro_minority_wilcoxon_holm.csv`.
  - nested: `nested_comparisons.csv`.
  - BRFSS: `brfss_comparisons.csv`.
- All recomputed Wilcoxon values match the published ones.
- Published minority-F1 swap p-values and CIs are also stored next to the recomputed values. Differences are Monte Carlo only; for example, nested selected COVID-19 has Holm p 0.034 published and 0.032 recomputed.

What the group-level tests change:

- **Locked macro-F1:** all four tasks remain significant at the group level. Holm p is 0.013 (obesity), <0.001 (smoking), 0.013 (kidney) and 0.013 (COVID-19).
- **Locked AUPRC:**
  - Obesity, smoking and kidney are supported at the group level (Holm p ≤ 0.012).
  - COVID-19 is not: +0.078 (−0.006 to +0.215), group-swap Holm p = 0.098. The Wilcoxon gives 9/9 and Holm p = 0.016.
  - This is the clearest case where agreement in direction across correlated models overstates the evidence.
- **Nested macro-F1, kidney:** +0.003 (selected +0.001), group-swap Holm p = 1.0, in agreement with the Wilcoxon (0.910).
- **Nested:** all other macro-F1 and AUPRC contrasts have group-swap Holm p ≤ 0.024, and the COVID-19 AUPRC CI excludes 0.
- **BRFSS:** all contrasts have group-swap Holm p < 0.001.

### 16b. Every Holm family in the analysis scripts (`inference_holm_families.csv`)

| ID | Script → output (column) | Where used | Comparison | Metric | Test | Inference unit | Family members | Role |
|---|---|---|---|---|---|---|---|---|
| L1 | analyze_pipeline.py → results/rebuild/locked/locked_comparisons.csv (p_holm) | Table locked_primary; abstract; Sec. 4.1 | SepAware vs Standard, 30 epochs | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | confirmatory (primary; Vigitel success rule; kidney/COVID-19 boundary tasks share the family) |
| L1g | analyze_pipeline.py → locked_comparisons.csv (p_group_swap) | Sec. 4.1 text (unadjusted 0.0001, 0.0001, 0.003, 0.455) | SepAware vs Standard, 30 epochs | minority F1 | group-level paired swap (whole feature-profile groups, 9 pairs jointly) | feature-profile group (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | sensitivity, unadjusted (no Holm applied) |
| L2 | analyze_pipeline.py → locked_comparisons.csv (p_holm_within_cell) | not cited (app_budget reports unadjusted p) | each (budget, method) cell vs Standard: 3 budgets x 9 non-Standard methods = 27 families | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive (budget sensitivity, ablation, legacy pool) |
| L3 | analyze_augmentation.py → results/rebuild/locked/augmentation_tests.csv; macro_minority_wilcoxon_holm.csv is the tstr_* subset | Sec. 4 augmentation text and Table augmentation | 10 comparisons (aug_sepaware/aug_standard/oversample/class_weight/tstr vs trtr, etc.) x 2 metrics = 20 families | macro-F1; minority F1 | exact Wilcoxon signed-rank over model pairs | fitted model pair (9 correlated pairs; descriptive) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive. Note: no producing script for macro_minority_wilcoxon_holm.csv; it equals the tstr_sepaware rows of augmentation_tests.csv |
| N1 | analyze_nested.py → results/rebuild/nested/nested_comparisons.csv (p_holm, selected vs standard) | Table nested; Sec. 4.2 | Selected vs Standard (outer folds pooled) | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | prespecified primary nested comparison (robustness analysis) |
| N2 | analyze_nested.py → nested_comparisons.csv (p_holm, sepaware vs standard) | Table nested (COVID-19 0.018) | Frozen SepAware vs Standard | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| N3 | analyze_nested.py → nested_comparisons.csv (p_holm, selected vs sepaware) | Sec. 4.2 ('did not differ materially') | Selected vs frozen SepAware | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| N4 | analyze_nested.py → nested_comparisons.csv (p_holm_macro_wilcoxon), one family per comparison (3) | Table nested macro-F1 Holm p | Selected/Frozen vs Standard; Selected vs Frozen | macro-F1 | exact Wilcoxon signed-rank over model pairs | fitted model pair (9 correlated pairs; descriptive) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| N5 | analyze_nested.py → results/rebuild/nested/locked_fold_comparisons.csv (p_holm) | not cited | fold-0 selected (sepaware_no_repair) vs Standard | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| B1 | analyze_brfss.py → results/brfss/brfss_comparisons.csv (p_holm) | Table brfss; Sec. 4.3 | Frozen SepAware vs Standard (5 folds pooled) | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 2 tasks (BRFSS obesity, smoking) | confirmatory for the prespecified replication criterion |
| B2 | analyze_brfss.py → brfss_comparisons.csv (p_holm_wilcoxon_macro) | Sec. 4.3 text (p = 0.008) | Frozen SepAware vs Standard | macro-F1 | exact Wilcoxon signed-rank over model pairs | fitted model pair (9 correlated pairs; descriptive) | 2 tasks | descriptive |
| C1 | analyze_cutoff.py → results/rebuild/cutoff/sepaware_vs_real.csv (p_holm) | Table real_vs_sepa (minority p); Sec. 4.6 | Frozen SepAware vs real-data training (TRTR), learned threshold | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| C2 | analyze_cutoff_tests.py → results/rebuild/cutoff/cutoff_tests.csv (p_holm) | Table app_cutoff superscripts; Table real_vs_sepa macro p | 3 comparisons (SepAware-Std, SepAware-Real, Real-Std) x 2 thresholds x 2 metrics = 12 families | minority F1; macro-F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| C3 | analyze_cutoff_tests.py → cutoff_tests.csv (p_holm_wilcoxon) | not cited | same 12 families | minority F1; macro-F1 | exact Wilcoxon signed-rank over model pairs | fitted model pair (9 correlated pairs; descriptive) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| T1 | analyze_tabpfn.py → results/rebuild/tabpfn/tabpfn_comparisons.csv (p_holm), per analysis (TabPFN only; four learners) | Table app_tabpfn p_swap | Frozen SepAware vs Standard | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive (sensitivity) |
| T2 | analyze_tabpfn.py → tabpfn_comparisons.csv (p_holm_wilcoxon, p_holm_wilcoxon_macro), per analysis | Table app_tabpfn p_W (12 pairs) | Frozen SepAware vs Standard | minority F1; macro-F1 | exact Wilcoxon signed-rank over model pairs | fitted model pair (3 or 12 pairs) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| T3 | analyze_tabpfn.py → results/rebuild/tabpfn/tabpfn_locked.csv (p_holm) | Sec. results_tabpfn (locked) | TabPFN SepAware vs Standard, locked fold | minority F1 | record-level paired swap (3 pairs jointly) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| M1 | run_mechanism.py → results/rebuild/mechanism/replacement_tests.csv (p_holm) | Sec. results_drivers (p = 0.016, 0.055, 0.129) | progressive-replacement slope > 0 | minority F1 slope | exact Wilcoxon signed-rank over 9 per-model slopes | fitted model pair (9 correlated pairs; descriptive) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive |
| I1 | run_imputation.py → results/rebuild/imputation/imputation_comparison.csv (p_holm), per variant | Table app_imputation | SepAware vs Standard under median / median+indicator imputation | minority F1 | record-level paired swap (9 pairs swapped jointly) | test record (conditional on fitted models) | 3 tasks with missing values | descriptive (sensitivity) |
| E1 | earlier implementation (results/ctgan_locked/locked_inference.csv) → results/ctgan_locked/locked_inference.csv (p_holm) | Table app_earlier | earlier SepAware vs Standard run | minority F1 | as in earlier implementation (record-level swap) | test record (conditional on fitted models) | 4 tasks (obesity, smoking, kidney, COVID-19) | descriptive (provenance) |
| S1 | analyze_selector_comparison.py → results/rebuild/selector/selector_contrasts.csv (p_holm = group swap; p_holm_record) | not in current manuscript | SepAware vs each alternative selector | minority F1 | group-level swap (primary there) and record-level swap | group / record | tasks per run | not reported |
| R1 | analyze_review.py → results/rebuild/review/exp1_*_tests.csv, exp3_ddpm_tests.csv (per contrast) | not in current manuscript | SepAware/baselines vs Standard; DDPM contrasts | minority F1; macro-F1 (swap); AUPRC (Wilcoxon) | record-level swap; Wilcoxon for AUPRC | record / model pair | 4 tasks (obesity, smoking, kidney, COVID-19) | not reported |
| A1 | audit_inference.py (this audit) → results/rebuild/audit/inference_group_contrasts.csv (p_holm_group_swap) | proposed | SepAware vs Standard: locked; nested selected and frozen; BRFSS | minority F1; macro-F1; AUPRC | group-level paired swap (whole feature-profile groups, 9 pairs jointly) | feature-profile group (conditional on fitted models) | 4 tasks (BRFSS: 2) per design x comparison x metric | proposed secondary inference (replaces Wilcoxon for macro-F1/AUPRC). Note: AUPRC swaps use within-model rank percentiles; raw-probability swaps (conservative when calibration differs) kept as *_raw_scale where recomputed |
| A2 | audit_inference.py (this audit) → inference_group_contrasts.csv (p_holm_record_swap, p_holm_wilcoxon) | proposed | same contrasts | minority F1; macro-F1; AUPRC | record-level paired swap (9 pairs swapped jointly); exact Wilcoxon signed-rank over model pairs | record / model pair | as A1 | record-level shown for comparison; Wilcoxon descriptive |
| A3 | audit_benchmarks.py (this audit) → results/rebuild/audit/benchmarks_sepaware_vs_trtr.csv (p_holm_record_swap, p_holm_group_swap) | proposed | SepAware vs TRTR: locked, nested, BRFSS | minority F1; macro-F1; AUPRC | record-level paired swap (9 pairs swapped jointly); group-level paired swap (whole feature-profile groups, 9 pairs jointly) | record / group | 4 tasks (BRFSS: 2) per design x metric | descriptive |

Test types:

- **Record-level swap**: unit = test record.
- **Group-level swap**: unit = feature-profile group.
- **Wilcoxon over model pairs**: unit = fitted model pair. It is descriptive, because the pairs are correlated.

Only L1 (locked primary) and B1 (BRFSS replication) are confirmatory. N1 is the prespecified primary comparison of the robustness analysis. Everything else is descriptive or sensitivity analysis.

## Not possible / caveats

1. **BRFSS TRTR per-record predictions were never saved.** `analyze_brfss.py` fitted one classifier seed in memory. They were refitted here for seeds 0–2 with the same seed derivation (`stable_seed(base, task, stage, "classifier", seed)`) and cached in `_cache/brfss_trtr/`.
   - Seed 0 reproduces the published TRTR values exactly (`benchmarks_brfss_trtr_check.csv`: minority F1 0.5315 / 0.3608, AUPRC 0.4786 / 0.2842).
   - The 3-seed values used here are 0.533 / 0.360 and 0.479 / 0.285. As a result, BRFSS gap recoveries differ slightly from the manuscript: 90.7% vs 91.2% and 81.7% vs 81.5% for F1; 92.7% vs 93.2% and 80.0% vs 80.4% for AUPRC.
2. **Variability from refitting new generators or classifiers cannot be added** without new model fits. Nor can the dependence between nested folds caused by overlapping training sets. All intervals here condition on the fitted models, as the review asks the paper to state.
3. **Nested and BRFSS AUPRC is computed on pooled predictions** from five fold-specific models, following the existing convention. Pooled AUPRC mixes fold-specific score scales; a per-fold average would differ slightly. The nested TRTR models use three classifier seeds per fold, as in `analyze_cutoff.py`.
4. **No equivalence margin was prespecified**, so equivalence of SepAware and TRTR (item 12) cannot be tested. Only the CIs can be reported.
5. **`macro_minority_wilcoxon_holm.csv` has no producing script** in the repository. It is identical to the `tstr_sepaware` rows of `analyze_augmentation.py`'s `augmentation_tests.csv`, so its Holm families are the augmentation families (L3).
6. **Holm families S1 (selector comparison) and R1 (review experiments) are not used in the current manuscript.** They are listed for completeness.
7. **The record-level swap is a valid paired test only if a record's two outputs are exchangeable under H0.** For predictions from synthetic- and real-trained models, that holds only conditionally on the fitted models. For AUPRC, it holds only after rank transformation.
