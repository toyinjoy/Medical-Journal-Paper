# Audit of calibration (review item 14) and threshold rule (review item 21)

Computed only from saved outputs (per-record test predictions in `results/rebuild/_predictions/`,
per-unit `scores.csv`). Nothing was refitted or regenerated, and no manuscript file was edited.

Scripts: `code/scripts/audit_calibration.py`, `code/scripts/audit_thresholds.py`
Outputs: `results/rebuild/audit/calib_*.csv`, `results/rebuild/audit/threshold_*.csv`, `figures/audit_calibration.pdf`

Scopes. **Locked**: training folds 1–4, test fold 0, 30 epochs, 3 seeds × 3 classifiers = 9 models per arm.
**Nested pooled**: the predictions from all five outer test folds of the nested CV concatenated, so each record
appears once per model (`_predictions/nested/<task>/{locked,outer1..4}_s*.npz`; TRTR from `_predictions/trtr_outer`).
The nested `locked` stage reproduces the locked e30 predictions exactly (checked).
Uncertainty: percentile 95% CIs from 2,000 bootstrap resamples of test feature-profile groups. Each resample is
applied to all 9 models together, and the statistic is the 9-model mean.

---------------------------------------------------------------------------------------------------------

## Item 14: calibration

### 14.1 How Table 9 was estimated: jointly

`evaluation.py::calibration_parameters`:

```python
x = logit(np.clip(probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
fit = LogisticRegression(C=1e6, max_iter=2000).fit(x, y)
return fit.intercept_[0], fit.coef_[0, 0]
```

The code fits one (effectively unpenalised) logistic regression with logit(p) as its only covariate, so the intercept
and the slope are estimated **jointly**. Table 9 shows the mean of these values over the 9 models (`analyze_pipeline.py`
averages `scores.csv`). From the saved predictions I reproduced every stored intercept to within 2e-6 and every stored
slope to within 7e-7. A fully unpenalised fit (statsmodels) differs by at most 0.06 in the intercept and 0.04 in the slope.

A joint intercept is the log-odds at logit(p) = 0, i.e. at p = 0.5. It is **not** a mean-calibration measure. When the
slope is about 0, the fitted line is flat at the observed rate, so the intercept is about logit(prevalence). For kidney
Standard: mean slope −0.003, joint intercept −2.61, logit(0.0685) = −2.61. The reviewer's reading is correct: that
−2.61 says nothing about over- or under-prediction.

### 14.2 Mean calibration (locked fold; mean over 9 models, with [min, max] where useful)

CITL = calibration-in-the-large intercept with the slope fixed at 1 (logit P(y=1) = a + logit p). Negative CITL
means mean predicted risk exceeds the observed rate. "#over" = number of the 9 models with mean predicted > observed.

| Task | Arm | Observed rate | Mean predicted [min, max] | #over | CITL (slope=1) [95% CI] | Free slope (SD) | Joint intercept (Table 9) | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Obesity | Standard | 0.162 | 0.174 [0.163, 0.184] | 9/9 | −0.08 [−0.26, 0.08] | −0.14 (0.66) | −1.90 | 0.139 | 0.029 |
| Obesity | SepAware | 0.162 | 0.316 [0.262, 0.397] | 9/9 | −1.35 [−1.60, −1.09] | 0.30 (0.08) | −1.38 | 0.203 | 0.175 |
| Obesity | TRTR | 0.162 | 0.174 [0.173, 0.176] | 9/9 | −0.09 [−0.27, 0.07] | 0.70 (0.04) | −0.53 | 0.133 | 0.023 |
| Smoking | Standard | 0.104 | 0.133 [0.118, 0.155] | 9/9 | −0.28 [−0.50, −0.10] | 0.21 (0.59) | −1.75 | 0.095 | 0.036 |
| Smoking | SepAware | 0.104 | 0.216 [0.142, 0.274] | 9/9 | −1.21 [−1.50, −0.94] | 0.47 (0.13) | −1.49 | 0.129 | 0.123 |
| Smoking | TRTR | 0.104 | 0.129 [0.127, 0.135] | 9/9 | −0.28 [−0.50, −0.07] | 0.80 (0.09) | −0.60 | 0.089 | 0.028 |
| Kidney | Standard | 0.069 | 0.059 [0.041, 0.099] | 2/9 | 0.16 [−0.21, 0.47] | −0.00 (0.30) | −2.61 | 0.071 | 0.034 |
| Kidney | SepAware | 0.069 | 0.060 [0.038, 0.077] | 5/9 | 0.19 [−0.14, 0.48] | 0.33 (0.22) | −1.64 | 0.065 | 0.025 |
| Kidney | TRTR | 0.069 | 0.065 [0.059, 0.071] | 3/9 | 0.07 [−0.24, 0.33] | 0.49 (0.10) | −1.19 | 0.064 | 0.020 |
| COVID-19 | Standard | 0.194 | 0.279 [0.209, 0.342] | 9/9 | −0.51 [−1.31, 0.09] | 0.10 (0.65) | −1.39 | 0.186 | 0.147 |
| COVID-19 | SepAware | 0.194 | 0.242 [0.206, 0.276] | 9/9 | −0.43 [−1.44, 0.43] | 0.35 (0.23) | −0.94 | 0.191 | 0.160 |
| COVID-19 | TRTR | 0.194 | 0.266 [0.245, 0.283] | 9/9 | −0.47 [−1.32, 0.20] | 0.37 (0.27) | −1.01 | 0.178 | 0.128 |

Differences (mean predicted − observed) with 95% group-bootstrap CIs are in `calib_summary.csv`
(`mean_pred_minus_observed_*`).

### 14.3 Mean calibration, nested CV pooled over all records

| Task | Arm | Observed rate | Mean predicted [min, max] | #over | CITL (slope=1) [95% CI] | Free slope (SD) | Joint intercept | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|
| Obesity | Standard | 0.170 | 0.172 [0.164, 0.185] | 5/9 | −0.01 [−0.09, 0.06] | 0.00 (0.30) | −1.58 | 0.144 | 0.028 |
| Obesity | SepAware | 0.170 | 0.274 [0.250, 0.292] | 9/9 | −0.91 [−1.03, −0.81] | 0.34 (0.08) | −1.21 | 0.179 | 0.130 |
| Obesity | TRTR | 0.170 | 0.171 [0.169, 0.173] | 6/9 | −0.01 [−0.09, 0.07] | 0.86 (0.05) | −0.20 | 0.134 | 0.012 |
| Smoking | Standard | 0.123 | 0.131 [0.120, 0.149] | 7/9 | −0.07 [−0.15, 0.02] | 0.25 (0.32) | −1.49 | 0.109 | 0.023 |
| Smoking | SepAware | 0.123 | 0.215 [0.199, 0.240] | 9/9 | −0.95 [−1.06, −0.83] | 0.51 (0.16) | −1.25 | 0.129 | 0.103 |
| Smoking | TRTR | 0.123 | 0.124 [0.121, 0.128] | 6/9 | −0.01 [−0.10, 0.07] | 0.93 (0.05) | −0.13 | 0.099 | 0.009 |
| Kidney | Standard | 0.053 | 0.061 [0.050, 0.078] | 7/9 | −0.13 [−0.45, 0.21] | −0.09 (0.27) | −3.13 | 0.053 | 0.015 |
| Kidney | SepAware | 0.053 | 0.077 [0.058, 0.087] | 9/9 | −0.41 [−0.80, −0.00] | 0.23 (0.14) | −2.26 | 0.054 | 0.031 |
| Kidney | TRTR | 0.053 | 0.054 [0.053, 0.055] | 8/9 | −0.01 [−0.16, 0.14] | 0.77 (0.08) | −0.62 | 0.050 | 0.007 |
| COVID-19 | Standard | 0.249 | 0.249 [0.215, 0.271] | 4/9 | 0.00 [−0.31, 0.28] | −0.08 (0.17) | −1.20 | 0.208 | 0.111 |
| COVID-19 | SepAware | 0.249 | 0.307 [0.241, 0.352] | 8/9 | −0.56 [−1.07, −0.05] | 0.18 (0.10) | −0.89 | 0.252 | 0.202 |
| COVID-19 | TRTR | 0.249 | 0.247 [0.236, 0.255] | 5/9 | 0.01 [−0.32, 0.30] | 0.38 (0.20) | −0.63 | 0.197 | 0.115 |

### 14.4 Does "overestimated risk" hold?

Only in part. The current text says "calibration intercepts were negative for both methods in every task, indicating
overestimated risk". That inference rests on joint intercepts and **does not hold as stated**.

* **SepAware overestimates mean risk in obesity and smoking.** Locked: mean predicted 0.316 vs 0.162 observed
  (CITL −1.35) and 0.216 vs 0.104 (CITL −1.21), 9/9 models in both. Nested: 0.274 vs 0.170 and 0.215 vs 0.123,
  9/9 again. The same holds in nested COVID-19 (0.307 vs 0.249, CITL −0.56, 8/9) and, mildly, in nested kidney
  (0.077 vs 0.053, CITL −0.41, CI −0.80 to −0.00, 9/9).
* **Standard CTGAN is nearly calibrated in the large.** Its problem is its slope, not its mean. Locked obesity:
  0.174 vs 0.162 (CITL −0.08, 95% CI −0.26 to 0.08). Locked smoking −0.28 matches TRTR's −0.28 (fold effect, below). Nested: CITL between −0.13 and +0.00 in all four tasks. Its free slopes are near 0
  (−0.14 to 0.25 across tasks and scopes, SD across models 0.17–0.66). This matches the paper's point that its low ECE
  reflects near-constant predictions.
* **Kidney mortality, locked fold: no arm overestimates risk.** Standard 0.059, SepAware 0.060 and TRTR 0.065 vs
  0.069 observed. CITL is positive for all three (+0.16, +0.19, +0.07; every 95% CI includes 0), and only 2/9, 5/9 and 3/9 models predict
  above the observed rate. The Table 9 kidney intercepts (−2.61/−1.64/−1.19) are therefore not evidence of
  overestimation. Note that the locked kidney test fold has a higher event rate (0.069) than the training folds
  (211/4183 = 0.050).
* **Locked COVID-19 and locked smoking show the fold's prevalence, not curation.** On the locked fold even the
  real-data models (TRTR) over-predict: COVID-19 0.266 vs 0.194 (CITL −0.47, CI −1.32 to 0.20; all three COVID-19
  CIs include 0), smoking 0.129 vs 0.104 (CITL −0.28, CI −0.50 to −0.07).
  In the nested pooled data TRTR is calibrated in the large (CITL −0.01 to +0.01). The locked COVID-19 test fold
  (n = 67, 13 events) and smoking test fold have lower prevalence than the full data (0.249 and 0.123).
* **Slopes.** Every synthetic arm has free slope < 1 in every task and scope (SepAware 0.18–0.51, Standard −0.14 to 0.25).
  Predictions are too extreme or carry little information. SepAware is always closer to 1 than Standard, and TRTR is
  closer still (0.37–0.93).
* **Obesity ECE 0.029 → 0.175 together with the F1 gain.** The rise in ECE comes almost entirely from the shift in
  mean risk (SepAware mean predicted 0.316 vs 0.162). The SepAware curve (figure) runs well below the diagonal above
  about 0.2: predicted 0.4–0.9 maps to an observed rate of about 0.2–0.3. Standard's low ECE comes from predictions
  clustered at the prevalence (slope about 0, AUROC 0.49).

Suggested wording: "SepAware over-predicted mean risk for obesity and smoking (mean predicted 0.32 vs observed 0.16,
and 0.22 vs 0.10), whereas Standard CTGAN was close to the observed rate but had calibration slopes near zero. For
kidney mortality neither method over-predicted on the locked fold. Joint calibration intercepts are reported for
completeness but are not measures of mean calibration."

### 14.5 Calibration curves

`figures/audit_calibration.pdf`. Top row: locked fold. Bottom row: nested pooled. One panel per task, all three arms.
Each curve stacks the 9 models' predictions and splits them into 10 quantile bins (per arm). Points are
(mean predicted, observed rate), with 95% group-bootstrap CIs on the observed rate. The dotted line is identity and
the dashed line is the observed event rate. Bin data are in `calib_curve_bins.csv`.

Caveat: stacking models whose probability scales differ widens the Standard curve. Per-model statistics are in
`calib_by_model.csv`.

### 14.6 Recalibration

Not performed. Done properly, it needs real data separate from the final test set. Options are an inner real
calibration split, which conflicts with the "synthetic-only" Decide stage, or recalibration on the nested inner
folds. That is a design decision for the authors. The locked and nested test predictions were not touched.

---------------------------------------------------------------------------------------------------------

## Item 21: threshold rule and operating points

### 21.1 The rule, exactly as coded (`evaluation.py::select_threshold`)

Inputs: grouped 3-fold OOF probabilities on the training set (`StratifiedGroupKFold(3, shuffle=True)`, with groups =
hash of each row's exact feature profile, so duplicate rows never straddle folds). These are synthetic rows for
Standard and SepAware, and real rows for TRTR and the augmentation analysis.

1. **Candidate grid**: `unique(quantile(oof, 0.01, 0.02, …, 0.99) ∪ {0.5})`, i.e. up to 100 values.
   Prediction is positive if `p >= t`.
2. **Eligibility band**: the OOF predicted-positive rate must lie in `[0.5·π_train, min(1, 2·π_train)]`, where π_train is
   the training-set prevalence. Synthetic quotas copy the real class counts, so π_train equals the real training
   prevalence. Locked bands: obesity [0.086, 0.344], smoking [0.064, 0.256], kidney [0.025, 0.101],
   COVID-19 [0.112, 0.449].
3. **Choice**: `max` over eligible candidates of the tuple `(OOF minority F1, OOF balanced accuracy, −|t − 0.5|, t)`.
   The tie-breakers are therefore balanced accuracy, then closeness to 0.5, then (last resort, undocumented in the
   paper) the larger threshold.
4. **Fallback** when nothing is eligible: `t = 0.5`. The function then returns OOF F1 = 0, OOF BA = 0.5 and
   `training_predicted_positive_rate = π_train`. **That rate is a placeholder, not the realised OOF rate at 0.5.**
   A fallback can be recognised in `scores.csv` by the triple (t = 0.5, F1 = 0, BA = 0.5). A genuinely selected
   threshold cannot give that triple, because F1 = 0 with a positive rate above 0 implies BA < 0.5.
5. The model is then refitted on the whole training set and applied once to the test set.

How often each tie-breaker decided the choice cannot be recovered: the OOF probabilities were not saved (see "Not done").

### 21.2 Fallback frequency (`threshold_fallback_counts.csv`)

| Source | Models | Fallbacks | t exactly 0.5 (selected, not fallback) |
|---|---|---|---|
| Locked units, all variants, e30/e100/e300 | 864 | **0** | 20 (none in e30 Standard/SepAware) |
| Locked TRTR | 36 | **0** | 0 |
| Locked augmentation | 144 | **2** (kidney, aug_sepaware) | 6 |
| Nested units, all stages and variants | 6,300 | **0** | 40 |

In the primary comparison (locked e30 Standard vs SepAware) and in the nested runs, the fallback never fired.

### 21.3 Operating points, locked fold (mean over 9 models; per-model values in `threshold_by_model.csv`)

Positive fraction: train = OOF predicted-positive rate at the chosen threshold; test = fraction of test records
classified positive. "@upper" = number of models whose OOF rate is within 5% of the band's upper limit 2π.

| Task | Arm | Thresholds min–max | Train OOF positive fraction | @upper | Test positive fraction (min–max) | Test prev. | TP | FP | FN | TN | Precision | Sensitivity | F1 | AUPRC (AP) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Obesity | Standard | 0.180–0.196 | 0.320–0.340 | 8/9 | 0.346 (0.181–0.440) | 0.162 | 53.0 | 292.6 | 109.0 | 543.4 | 0.150 | 0.327 | 0.204 | 0.163 |
| Obesity | SepAware | 0.172–0.317 | 0.160–0.340 | 1/9 | 0.464 (0.426–0.515) | 0.162 | 103.0 | 360.6 | 59.0 | 475.4 | 0.222 | 0.636 | 0.329 | 0.238 |
| Obesity | TRTR | 0.177–0.230 | 0.270–0.340 | 2/9 | 0.318 (0.277–0.344) | 0.162 | 79.7 | 237.4 | 82.3 | 598.6 | 0.251 | 0.492 | 0.332 | 0.247 |
| Smoking | Standard | 0.146–0.164 | 0.240–0.250 | 7/9 | 0.272 (0.187–0.400) | 0.104 | 29.2 | 242.8 | 74.8 | 653.2 | 0.111 | 0.281 | 0.156 | 0.118 |
| Smoking | SepAware | 0.199–0.277 | 0.120–0.180 | 0/9 | 0.323 (0.190–0.479) | 0.104 | 58.8 | 264.0 | 45.2 | 632.0 | 0.189 | 0.565 | 0.278 | 0.231 |
| Smoking | TRTR | 0.178–0.201 | 0.190–0.230 | 0/9 | 0.216 (0.183–0.242) | 0.104 | 47.8 | 168.7 | 56.2 | 727.3 | 0.221 | 0.459 | 0.298 | 0.257 |
| Kidney | Standard | 0.073–0.101 | 0.070–0.100 | 4/9 | 0.108 (0.018–0.219) | 0.069 | 4.9 | 83.0 | 51.1 | 678.0 | 0.055 | 0.087 | 0.058 | 0.072 |
| Kidney | SepAware | 0.091–0.119 | 0.080–0.100 | 8/9 | 0.126 (0.020–0.201) | 0.069 | 12.8 | 90.0 | 43.2 | 671.0 | 0.112 | 0.228 | 0.145 | 0.106 |
| Kidney | TRTR | 0.095–0.147 | 0.060–0.100 | 5/9 | 0.152 (0.077–0.173) | 0.069 | 17.4 | 106.7 | 38.6 | 654.3 | 0.140 | 0.312 | 0.191 | 0.121 |
| COVID-19 | Standard | 0.159–0.257 | 0.449–0.521 | 5/9 | 0.624 (0.388–0.776) | 0.194 | 8.8 | 33.0 | 4.2 | 21.0 | 0.203 | 0.675 | 0.311 | 0.218 |
| COVID-19 | SepAware | 0.144–0.463 | 0.232–0.412 | 0/9 | 0.303 (0.224–0.388) | 0.194 | 6.1 | 14.2 | 6.9 | 39.8 | 0.300 | 0.470 | 0.365 | 0.296 |
| COVID-19 | TRTR | 0.146–0.291 | 0.412–0.521 | 7/9 | 0.526 (0.343–0.672) | 0.194 | 7.0 | 28.2 | 6.0 | 25.8 | 0.201 | 0.538 | 0.290 | 0.276 |

Augmentation conditions are also in `threshold_summary.csv` (scope = augmentation).

Observations:
* The rule usually sits at or near the **upper** edge of the band (2π), especially for Standard: obesity 8/9 and
  smoking 7/9 models. On real test data the positive fraction overshoots further. For example, Standard obesity
  classifies 35% positive and SepAware 46%, against a prevalence of 16%. In 7/9 and 9/9 obesity models the test
  positive fraction exceeds the band's upper limit. The F1 gain is therefore an operating point of high sensitivity
  and low precision. Obesity SepAware: sensitivity 0.64, precision 0.22.
* Kidney Standard models flag 2–22% of test records yet find on average 4.9 of the 56 events (precision 0.055,
  barely above the 0.069 prevalence). SepAware finds 12.8 (precision 0.112).
* COVID-19 Standard flags 62% of 67 test records (TP 8.8, FP 33). SepAware flags 30% (TP 6.1, FP 14.2). SepAware's
  F1 gain there comes from fewer false positives, with **lower** sensitivity (−0.21).

### 21.4 How AUPRC is calculated

`sklearn.metrics.average_precision_score(y, p)`: step-wise average precision, AP = Σₙ (Rₙ − Rₙ₋₁)·Pₙ, with no
interpolation and no trapezoidal integration. The trapezoidal area (`sklearn.metrics.auc(recall, precision)`) is
reported alongside and comes out about 0.003–0.03 lower. The audit's AP matches the stored AUPRC to 6e-6; the small
difference arises because the saved probabilities are float32. F1, test positive fraction and `prediction == (p >= t)`
match the stored values exactly.

### 21.5 Paired differences SepAware − Standard: F1 next to AUPRC (`threshold_paired_differences.csv`)

Mean over 9 model pairs. 95% group-bootstrap CI; "+" = number of pairs favouring SepAware.

| Scope | Task | ΔF1 [95% CI] (+/9) | ΔAUPRC (AP) [95% CI] (+/9) | ΔAUPRC trapz | ΔAUROC | ΔPrecision | ΔSensitivity | AUPRC Std → SepA |
|---|---|---|---|---|---|---|---|---|
| locked | Obesity | 0.125 [0.089, 0.160] (9) | 0.075 [0.044, 0.114] (9) | 0.074 | 0.150 | 0.072 | 0.309 | 0.163 → 0.238 |
| nested pooled | Obesity | 0.132 [0.115, 0.150] (9) | 0.096 [0.080, 0.116] (9) | 0.096 | 0.160 | 0.088 | 0.244 | 0.170 → 0.266 |
| locked | Smoking | 0.122 [0.080, 0.162] (9) | 0.113 [0.064, 0.178] (9) | 0.111 | 0.180 | 0.078 | 0.284 | 0.118 → 0.231 |
| nested pooled | Smoking | 0.143 [0.124, 0.160] (9) | 0.135 [0.111, 0.160] (9) | 0.135 | 0.192 | 0.095 | 0.274 | 0.135 → 0.270 |
| locked | Kidney | 0.087 [0.035, 0.140] (8) | 0.034 [0.009, 0.072] (8) | 0.032 | 0.077 | 0.057 | 0.141 | 0.072 → 0.106 |
| nested pooled | Kidney | 0.071 [0.048, 0.118] (9) | 0.026 [0.014, 0.045] (9) | 0.026 | 0.088 | 0.039 | 0.197 | 0.051 → 0.076 |
| locked | COVID-19 | 0.053 [−0.089, 0.188] (7) | 0.078 [−0.007, 0.205] (9) | 0.066 | 0.142 | 0.097 | −0.205 | 0.218 → 0.296 |
| nested pooled | COVID-19 | 0.072 [0.012, 0.135] (9) | 0.062 [0.015, 0.119] (9) | 0.061 | 0.126 | 0.081 | 0.020 | 0.251 → 0.313 |

The ranking metric improves in every task and scope, with a CI excluding 0 everywhere except locked COVID-19
(−0.007 to 0.205). So the curation effect is not just a threshold artefact. Relative to F1, the AUPRC gain is
similar for smoking (0.113 vs 0.122 locked), about 60% (locked) to 73% (nested) of the F1 gain for obesity, and much smaller for kidney
(0.034 vs 0.087 locked; 0.026 vs 0.071 nested). For kidney, the F1 gain is therefore proportionally much larger than the ranking gain, and a substantial part of it
reflects where the operating point lands (SepAware's thresholds yield more true positives at a similar positive fraction)
rather than better ranking alone. Standard's AUPRC equals the prevalence for
obesity (0.163 vs 0.162) and kidney (0.072 vs 0.069). (These locked ΔF1 CIs come from my own resampling and differ in
the third decimal from the manuscript's 5,000-replicate CIs; the point estimates are identical.)

### 21.6 Augmentation analysis: does threshold validation leak?

**Yes, for the two synthetic augmentation arms (aug_standard, aug_sepaware). No, for oversampling, class weights or
real-only.**

In `run_augmentation.py`, the generator, the selection geometry and the anchors are all fitted on the **full** real
training partition `train`:

```python
78  pool, info = generate_pool(train, features, target, gseed, EPOCHS, ...)          # CTGAN fit on all of train
79  geometry = compute_geometry(train, pool, features, split.categorical, target, geo_seed, split.train_groups)
80  a01 = normalize01(anchor_raw(train, pool, target, split.anchors))
87  chosen = select(variant, pool, labels, {1: deficit}, geometry, a01, scale, features, sel_seed)[1]
89  conditions[f"aug_{variant}"] = dict(extra=lambda part, inner, rows=rows: rows)  # same fixed rows for every inner fold
```

`compute_geometry` (`selection.py` l.104–124) draws prototypes from all of `train`. Its cross-fitted forests are fitted
on folds of all of `train`, with its labels, so every real record's label informs the confidence score of some
candidates.

`evaluation.py::fit_augmented_with_real_threshold` then builds the inner OOF folds on the same `train`. To each inner
training part it adds the **same fixed** synthetic rows:

```python
154  folds = list(splitter.split(x, y, groups))
157      added = extra(real_part, inner) ...                  # for aug_*: ignores real_part, returns the fixed rows
161  fitting = [fitting_set(train.iloc[tr], inner) for inner, (tr, _) in enumerate(folds)]
168      model.fit(fitting[inner][features], fitting[inner][target].to_numpy(int))
169      oof[va] = model.predict_proba(x.iloc[va])[:, 1]
170  threshold, oof_f1, oof_ba, oof_rate = select_threshold(y, oof)
```

The real records in each inner validation fold `va`, which are used to choose the threshold, therefore helped fit the
CTGAN that generated the added rows, the prototypes and cross-fitted forests that scored them, and (for SepAware) the
selection itself. The OOF predictions that set the threshold are not independent of the records they are evaluated on.
By contrast, `oversampler` (l.53–58) resamples only `real_part` (the inner training part) inside each fold, and class
weighting adds no rows, so those arms are clean. The held-out test fold is untouched in every arm, so the leak affects
the choice of threshold, not the test evaluation itself.

Empirical size (`threshold_augmentation_oof_gap.csv`, mean over 9 models): if the leak inflated the OOF scores,
OOF F1 − test F1 should be larger for the aug_* arms than for the clean arms. That is not clearly the case:

Cells: OOF F1 − test F1 (OOF positive fraction / test positive fraction).

| Task | aug_standard | aug_sepaware | aug_oversample | class_weight | real-only (TRTR) |
|---|---|---|---|---|---|
| Obesity | 0.033 (OOF+ 0.34 / test+ 0.25) | 0.048 (OOF+ 0.33 / test+ 0.25) | 0.050 (OOF+ 0.31 / test+ 0.34) | 0.049 (OOF+ 0.31 / test+ 0.33) | 0.046 (OOF+ 0.31 / test+ 0.32) |
| Smoking | 0.028 (OOF+ 0.23 / test+ 0.17) | 0.057 (OOF+ 0.24 / test+ 0.19) | 0.073 (OOF+ 0.22 / test+ 0.23) | 0.063 (OOF+ 0.22 / test+ 0.23) | 0.068 (OOF+ 0.21 / test+ 0.22) |
| Kidney | −0.003 (OOF+ 0.07 / test+ 0.08) | −0.028 (OOF+ 0.08 / test+ 0.08) | −0.024 (OOF+ 0.09 / test+ 0.17) | −0.028 (OOF+ 0.09 / test+ 0.17) | −0.020 (OOF+ 0.09 / test+ 0.15) |
| COVID-19 | 0.131 (OOF+ 0.47 / test+ 0.36) | 0.158 (OOF+ 0.50 / test+ 0.43) | 0.112 (OOF+ 0.49 / test+ 0.52) | 0.118 (OOF+ 0.47 / test+ 0.48) | 0.115 (OOF+ 0.50 / test+ 0.53) |

For COVID-19 the aug_sepaware gap is the largest (0.158 vs 0.11–0.13), consistent with some optimism. Elsewhere the
gaps are similar or smaller. The aug_* arms do, however, show a systematically lower test positive fraction than OOF
positive fraction in obesity, smoking and COVID-19 (e.g., obesity aug_sepaware OOF 0.33 vs test 0.25), which the
clean arms do not. That pattern is consistent with OOF predictions on the leaked records being more confident than
predictions on new records. It is not proof, because the aug_* arms also differ from the clean arms in what they
add (synthetic rather than real rows). The leak should be stated or removed: refit the generator and selection inside each inner fold
(3 extra CTGAN fits per unit) or take the threshold from a real split not seen by the generator.

---------------------------------------------------------------------------------------------------------

## Not done, and why

* **Recalibration** was not run (see 14.6). It needs a design choice about which real data may be used.
* **How often each tie-breaker decided the threshold, and the realised OOF rate in the 2 fallback cases**: the OOF
  training probabilities were never saved. Recovering them would mean refitting all classifiers (and, for the
  augmentation arms, regenerating the CTGAN pools), which was out of scope ("regenerating is NOT needed").
* **Exact-copy overlap between the augmentation synthetic rows and the inner validation records** (a direct measure
  of the leak) needs the synthetic pools, which were not saved.
* **Nested-scope thresholds** are summarised only as fallback counts (6,300 models, 0 fallbacks). Per-model
  operating points for the nested pooled predictions can be produced from the same files if wanted. The paired
  F1/AUPRC differences above already include the nested pooled scope.
