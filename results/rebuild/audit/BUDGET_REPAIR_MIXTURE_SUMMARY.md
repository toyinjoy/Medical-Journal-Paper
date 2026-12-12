# Review items 10, 18 and 09 (remaining part): budget, scoring and repair, mixture overlap

Scope: re-analyses of saved locked-split results (train folds 1-4, test fold 0), plus regenerated
CTGAN-30 pools. The manuscript was not edited. All outputs are in `results/rebuild/audit/`
(prefixes `budget_`, `repair_`, `mixture_`). Scripts:

- `code/scripts/audit_budget.py`: item 10. Analysis by default; `--time` re-measures the stages.
- `code/scripts/audit_repair.py`: item 18. `--saved` uses saved files only; `--pseudocode-check` runs the reference code against the package.
- `code/scripts/audit_mixtures.py`: item 09.
- `docs/SEPAWARE_PSEUDOCODE.md`: item 18 pseudocode, with line references and a runnable reference implementation.

Run with `PYTHONPATH=code/src SEPAWARE_DATA_ROOT=...` and the project venv. Logs are in `results/rebuild/audit/logs/`.

**Reproduction.** All 12 regenerated locked 30-epoch units reproduce the saved selections exactly
(Standard, SepAware and SepAware-without-repair, compared by candidate index). The 12 re-timed units
reproduce the saved classifier probabilities exactly (maximum absolute difference 0).
Bit-identical regeneration requires one thread (`limit_threads(1)`). A multi-threaded regeneration
of COVID-19 seed 1 changed one candidate in the tail of the no-repair Pareto order (266 of 267
shared). That candidate was outside the SepAware final set, so Standard and SepAware still matched.

---

## Item 10. Generator budget

### 10a. Absolute performance of both arms at 30, 100 and 300 epochs (`budget_absolute.csv`)

Each value is the mean of 9 models (3 generator seeds x 3 classifiers). Δ = SepAware − Standard,
paired by model. The 95% CIs are percentile intervals from 5,000 resamples of test feature groups.
"p swap" is the two-sided record-level prediction-swap test (10,000 permutations), unadjusted.

- **Reused, not recomputed:** absolute values (`locked_summary_all.csv`), and the minority-F1 and
  macro-F1 differences, CIs, minority-F1 swap p and wins (`locked_comparisons.csv`, rows
  `methods__sepaware`). The minority F1 recomputed from the saved predictions matches exactly
  (`check_*` columns). These are the numbers in `tables/app_budget.tex`.
- **New:** macro-F1 swap p, the AUPRC group-bootstrap CI (weighted average precision; checked
  against scikit-learn), and an exact Wilcoxon test over the 9 AUPRC differences.

| Task | Ep | Min-F1 Std / Sep | ΔMin-F1 (95% CI) | p swap | W | Macro-F1 Std / Sep | ΔMacro (95% CI) | p swap  | AUPRC Std / Sep | ΔAUPRC (95% CI) | p Wilc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Obesity | 30 | 0.204 / 0.329 | +0.125 (0.087, 0.163) | <0.001 | 9 | 0.466 / 0.511 | +0.045 (0.017, 0.074) | 0.006 | 0.163 / 0.238 | +0.075 (0.042, 0.115) | 0.004 |
| Obesity | 100 | 0.241 / 0.313 | +0.072 (0.041, 0.104) | <0.001 | 9 | 0.505 / 0.543 | +0.039 (0.017, 0.060) | <0.001 | 0.189 / 0.247 | +0.059 (0.030, 0.091) | 0.004 |
| Obesity | 300 | 0.301 / 0.294 | -0.007 (-0.026, 0.012) | 0.458 | 4 | 0.539 / 0.549 | +0.010 (-0.002, 0.022) | 0.116 | 0.236 / 0.238 | +0.001 (-0.015, 0.020) | 0.652 |
| Smoking | 30 | 0.156 / 0.278 | +0.122 (0.078, 0.164) | <0.001 | 9 | 0.479 / 0.539 | +0.060 (0.032, 0.088) | <0.001 | 0.118 / 0.231 | +0.113 (0.062, 0.178) | 0.004 |
| Smoking | 100 | 0.171 / 0.294 | +0.122 (0.077, 0.167) | <0.001 | 9 | 0.480 / 0.567 | +0.086 (0.060, 0.114) | <0.001 | 0.129 / 0.231 | +0.102 (0.055, 0.160) | 0.004 |
| Smoking | 300 | 0.241 / 0.293 | +0.053 (0.022, 0.084) | <0.001 | 9 | 0.556 / 0.589 | +0.033 (0.015, 0.050) | <0.001 | 0.182 / 0.230 | +0.048 (0.019, 0.083) | 0.004 |
| Kidney | 30 | 0.058 / 0.145 | +0.087 (0.036, 0.139) | 0.005 | 8 | 0.483 / 0.527 | +0.044 (0.015, 0.072) | 0.009 | 0.072 / 0.106 | +0.034 (0.010, 0.069) | 0.008 |
| Kidney | 100 | 0.092 / 0.120 | +0.028 (-0.007, 0.062) | 0.121 | 7 | 0.464 / 0.501 | +0.037 (0.017, 0.057) | <0.001 | 0.070 / 0.088 | +0.018 (0.004, 0.039) | 0.004 |
| Kidney | 300 | 0.133 / 0.139 | +0.006 (-0.011, 0.022) | 0.540 | 6 | 0.503 / 0.509 | +0.006 (-0.003, 0.016) | 0.211 | 0.077 / 0.083 | +0.005 (0.000, 0.014) | 0.027 |
| COVID-19 | 30 | 0.311 / 0.365 | +0.053 (-0.093, 0.191) | 0.449 | 7 | 0.418 / 0.577 | +0.159 (0.055, 0.258) | 0.005 | 0.218 / 0.296 | +0.078 (-0.006, 0.208) | 0.004 |
| COVID-19 | 100 | 0.271 / 0.409 | +0.138 (0.024, 0.246) | 0.018 | 9 | 0.442 / 0.532 | +0.090 (-0.015, 0.197) | 0.097 | 0.240 / 0.355 | +0.115 (-0.014, 0.267) | 0.004 |
| COVID-19 | 300 | 0.300 / 0.356 | +0.057 (-0.044, 0.156) | 0.272 | 7 | 0.444 / 0.508 | +0.064 (-0.022, 0.152) | 0.157 | 0.250 / 0.303 | +0.053 (-0.047, 0.181) | 0.250 |

The figures quoted in the review are confirmed. At 300 epochs, the minority-F1 gains are −0.007
(obesity), +0.053 (smoking), +0.006 (kidney) and +0.057 (COVID-19). Only the smoking CI excludes
zero. The largest COVID-19 point estimate is at 100 epochs (+0.138, CI 0.024 to 0.246). Standard
improves with budget in obesity, smoking and kidney. SepAware stays roughly flat.

### 10b. Paired contrasts across budgets (`budget_contrasts.csv`)

Model (seed s, classifier c) at one budget is paired with (s, c) at another. The generator and
classifier seeds do not depend on the budget (run_pipeline.py lines 69-70); each budget has its own
CTGAN fit. Inference conditions on the fitted models, as in the primary analysis, and uses the same
group bootstrap and record-level swap test. For the interaction rows, "W/9" counts models whose
gain at the higher budget exceeds their gain at 30 epochs. Interactions have a CI only, no swap
test. All p values are unadjusted, and `budget_contrasts.csv` also has Holm values within each
contrast family. Treat all of this as descriptive (the budget was not a randomized factor and has
only 3 seeds).

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | SepAware@30 - Standard@300 | +0.028 (0.005, 0.052) | 9 | 0.037 | -0.028 (-0.044, -0.011) | +0.002 (-0.015, 0.019) |
| Smoking | SepAware@30 - Standard@300 | +0.038 (-0.001, 0.076) | 7 | 0.081 | -0.017 (-0.041, 0.008) | +0.050 (0.006, 0.098) |
| Kidney | SepAware@30 - Standard@300 | +0.011 (-0.023, 0.048) | 7 | 0.553 | +0.024 (0.003, 0.045) | +0.029 (0.011, 0.055) |
| COVID-19 | SepAware@30 - Standard@300 | +0.065 (-0.058, 0.192) | 6 | 0.284 | +0.133 (0.039, 0.226) | +0.047 (-0.048, 0.183) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | SepAware@100 - Standard@300 | +0.012 (-0.007, 0.030) | 8 | 0.230 | +0.004 (-0.009, 0.017) | +0.011 (-0.008, 0.033) |
| Smoking | SepAware@100 - Standard@300 | +0.053 (0.013, 0.096) | 9 | 0.022 | +0.011 (-0.015, 0.037) | +0.049 (0.008, 0.096) |
| Kidney | SepAware@100 - Standard@300 | -0.014 (-0.044, 0.018) | 4 | 0.436 | -0.002 (-0.020, 0.017) | +0.010 (-0.002, 0.029) |
| COVID-19 | SepAware@100 - Standard@300 | +0.109 (0.017, 0.201) | 9 | 0.023 | +0.088 (0.003, 0.175) | +0.105 (-0.011, 0.257) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | SepAware@30 - Standard@100 | +0.088 (0.058, 0.118) | 9 | <0.001 | +0.007 (-0.017, 0.029) | +0.049 (0.024, 0.079) |
| Smoking | SepAware@30 - Standard@100 | +0.107 (0.069, 0.144) | 9 | <0.001 | +0.059 (0.034, 0.083) | +0.102 (0.054, 0.163) |
| Kidney | SepAware@30 - Standard@100 | +0.053 (0.006, 0.097) | 8 | 0.014 | +0.063 (0.037, 0.089) | +0.036 (0.014, 0.069) |
| COVID-19 | SepAware@30 - Standard@100 | +0.094 (-0.044, 0.219) | 6 | 0.125 | +0.135 (0.037, 0.238) | +0.057 (-0.037, 0.187) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | Standard@100 - Standard@30 | +0.037 (0.004, 0.069) | 7 | 0.023 | +0.039 (0.017, 0.060) | +0.026 (0.006, 0.051) |
| Smoking | Standard@100 - Standard@30 | +0.015 (-0.007, 0.037) | 4 | 0.181 | +0.001 (-0.013, 0.016) | +0.011 (-0.006, 0.031) |
| Kidney | Standard@100 - Standard@30 | +0.034 (0.007, 0.063) | 7 | 0.043 | -0.019 (-0.036, -0.000) | -0.002 (-0.011, 0.006) |
| COVID-19 | Standard@100 - Standard@30 | -0.041 (-0.120, 0.034) | 3 | 0.372 | +0.024 (-0.059, 0.105) | +0.021 (-0.053, 0.104) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | Standard@300 - Standard@30 | +0.097 (0.053, 0.140) | 9 | <0.001 | +0.073 (0.044, 0.103) | +0.073 (0.038, 0.115) |
| Smoking | Standard@300 - Standard@30 | +0.084 (0.037, 0.132) | 9 | <0.001 | +0.077 (0.049, 0.105) | +0.063 (0.026, 0.112) |
| Kidney | Standard@300 - Standard@30 | +0.075 (0.025, 0.127) | 9 | 0.024 | +0.020 (-0.010, 0.049) | +0.005 (-0.015, 0.030) |
| COVID-19 | Standard@300 - Standard@30 | -0.012 (-0.087, 0.066) | 4 | 0.778 | +0.026 (-0.051, 0.103) | +0.031 (-0.058, 0.132) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | SepAware@100 - SepAware@30 | -0.016 (-0.039, 0.005) | 4 | 0.167 | +0.032 (0.017, 0.046) | +0.010 (-0.002, 0.025) |
| Smoking | SepAware@100 - SepAware@30 | +0.016 (-0.000, 0.031) | 7 | 0.042 | +0.028 (0.018, 0.037) | -0.000 (-0.022, 0.020) |
| Kidney | SepAware@100 - SepAware@30 | -0.025 (-0.050, 0.001) | 1 | 0.041 | -0.025 (-0.040, -0.011) | -0.018 (-0.038, -0.003) |
| COVID-19 | SepAware@100 - SepAware@30 | +0.044 (-0.047, 0.152) | 6 | 0.480 | -0.045 (-0.116, 0.032) | +0.058 (-0.016, 0.134) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | SepAware@300 - SepAware@30 | -0.035 (-0.063, -0.007) | 0 | 0.026 | +0.038 (0.019, 0.056) | -0.000 (-0.013, 0.015) |
| Smoking | SepAware@300 - SepAware@30 | +0.015 (-0.019, 0.048) | 8 | 0.363 | +0.049 (0.029, 0.069) | -0.001 (-0.030, 0.025) |
| Kidney | SepAware@300 - SepAware@30 | -0.006 (-0.040, 0.027) | 3 | 0.739 | -0.017 (-0.036, 0.002) | -0.023 (-0.047, -0.006) |
| COVID-19 | SepAware@300 - SepAware@30 | -0.008 (-0.100, 0.110) | 3 | 0.901 | -0.069 (-0.137, 0.009) | +0.006 (-0.099, 0.107) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | SepAware@300 - SepAware@100 | -0.019 (-0.038, -0.001) | 0 | 0.057 | +0.006 (-0.007, 0.018) | -0.010 (-0.026, 0.005) |
| Smoking | SepAware@300 - SepAware@100 | -0.000 (-0.035, 0.031) | 6 | 0.982 | +0.022 (0.002, 0.041) | -0.001 (-0.029, 0.024) |
| Kidney | SepAware@300 - SepAware@100 | +0.019 (-0.012, 0.050) | 5 | 0.252 | +0.008 (-0.010, 0.026) | -0.005 (-0.022, 0.010) |
| COVID-19 | SepAware@300 - SepAware@100 | -0.052 (-0.112, 0.001) | 0 | 0.103 | -0.024 (-0.068, 0.019) | -0.052 (-0.140, 0.023) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | gain@100 - gain@30 | -0.053 (-0.082, -0.024) | 1 | – | -0.007 (-0.028, 0.014) | -0.016 (-0.036, 0.001) |
| Smoking | gain@100 - gain@30 | +0.001 (-0.026, 0.027) | 5 | – | +0.027 (0.009, 0.044) | -0.011 (-0.041, 0.014) |
| Kidney | gain@100 - gain@30 | -0.059 (-0.095, -0.020) | 1 | – | -0.006 (-0.027, 0.015) | -0.016 (-0.038, 0.001) |
| COVID-19 | gain@100 - gain@30 | +0.085 (-0.053, 0.253) | 8 | – | -0.069 (-0.186, 0.061) | +0.037 (-0.074, 0.143) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | gain@300 - gain@30 | -0.132 (-0.173, -0.093) | 0 | – | -0.035 (-0.066, -0.006) | -0.074 (-0.112, -0.040) |
| Smoking | gain@300 - gain@30 | -0.069 (-0.108, -0.031) | 0 | – | -0.027 (-0.053, -0.003) | -0.065 (-0.109, -0.031) |
| Kidney | gain@300 - gain@30 | -0.081 (-0.129, -0.031) | 2 | – | -0.037 (-0.064, -0.010) | -0.029 (-0.059, -0.007) |
| COVID-19 | gain@300 - gain@30 | +0.003 (-0.116, 0.151) | 5 | – | -0.095 (-0.189, 0.010) | -0.025 (-0.143, 0.068) |

| Task | Contrast | ΔMin-F1 (95% CI) | W/9 | p swap | ΔMacro (95% CI) | ΔAUPRC (95% CI) |
|---|---|---|---|---|---|---|
| Obesity | gain@300 - gain@100 | -0.079 (-0.110, -0.048) | 0 | – | -0.029 (-0.052, -0.008) | -0.057 (-0.090, -0.028) |
| Smoking | gain@300 - gain@100 | -0.070 (-0.104, -0.034) | 0 | – | -0.054 (-0.077, -0.031) | -0.054 (-0.093, -0.022) |
| Kidney | gain@300 - gain@100 | -0.022 (-0.056, 0.011) | 2 | – | -0.031 (-0.052, -0.011) | -0.013 (-0.029, -0.002) |
| COVID-19 | gain@300 - gain@100 | -0.081 (-0.143, -0.020) | 2 | – | -0.026 (-0.089, 0.035) | -0.062 (-0.159, 0.022) |

Main points:

- **The gain shrinks with training budget, and this is now estimated, not only described.** The
  interaction gain@300 − gain@30 in minority F1 is −0.132 (−0.173 to −0.093) for obesity, −0.069
  (−0.108 to −0.031) for smoking and −0.081 (−0.129 to −0.031) for kidney. For COVID-19 it is
  +0.003 (−0.116 to 0.151). Macro-F1 and AUPRC interactions are also negative for obesity, smoking
  and kidney.
- **"Curation at 30 epochs matched or exceeded Standard at 300 epochs in every task" holds only for
  point estimates.** For SepAware@30 − Standard@300 in minority F1, the CI excludes zero only for
  obesity (+0.028, 0.005 to 0.052; 9/9 pairs). For smoking it is +0.038 (−0.001 to 0.076), for
  kidney +0.011 (−0.023 to 0.048) and for COVID-19 +0.065 (−0.058 to 0.192). Macro-F1 points the
  other way for obesity: SepAware@30 is *worse* than Standard@300 (−0.028, −0.044 to −0.011). For
  smoking the macro-F1 difference is −0.017 (−0.041 to 0.008). AUPRC favours SepAware@30 for
  smoking and kidney.
- Standard@300 − Standard@30 in minority F1 is +0.097 (obesity), +0.084 (smoking), +0.075 (kidney)
  and −0.012 (COVID-19, CI −0.087 to 0.066). SepAware@300 − SepAware@30 is near zero or negative in
  all tasks; obesity is −0.035 (−0.063 to −0.007).
- **Repair at 300 epochs (descriptive, from item 18).** In obesity at 300 epochs the class-0 repair
  fired in 2 of 3 seeds and cost −0.021 minority F1 (−0.035 to −0.007). Without repair the
  obesity@300 SepAware mean is 0.315, against Standard's 0.301.

### 10c. Time per stage (`budget_timing_saved.csv`, `budget_timing_measured.csv`, `budget_timing_compare.csv`, `budget_timing_hardware.json`)

**What the manuscript's partial timings are.** "47 vs 238", "49 vs 301" and "36 vs 236" seconds
(obesity, smoking, kidney) are means over 3 seeds of *saved* wall-clock times. On the 30-epoch side
they are CTGAN fit + pool sampling (with rejection) + geometry (prototype distances, teacher forests
and anchor scores). On the 300-epoch side they are CTGAN fit only. Not included: Standard@300's own
sampling (17-22 s saved), the selection step, classifier training with the OOF threshold, and data
loading. The saved runs ran 7 worker processes concurrently with 1 thread each
(`run_pipeline.py --workers 7`), so the saved wall times include contention.

**Re-measured now.** Seed 0 of each task at 30/100/300 epochs, run one unit at a time, one
process and one thread (torch, BLAS, CatBoost and RF set to 1). Machine: Apple M2 (4 performance +
4 efficiency cores), 16 GB, macOS 26.7.3, Python 3.12.4, SDV 1.17.2, torch 2.5.1, scikit-learn
1.6.1, CatBoost 1.2.10. Every re-timed unit reproduced the saved test probabilities exactly. Other
sessions' jobs kept the 1-minute load average at 12-85 during the measurement. The table therefore
reports **process CPU seconds**, which approximate uncontended single-thread wall time (wall-clock
values are also in the CSV). Values in parentheses are the saved wall-clock means over 3 seeds from
the concurrent locked run. Stages:

1. **Fit** = CTGAN `fit`.
2. **Sample 5q pool** = class-conditional rejection sampling of the legacy-sized pool, plus coercion,
   clipping and shuffling.
3. **Sample q only** = extra measurement: sampling only the q_c rows per class that a Standard arm
   needs if it does not share the 5× pool.
4. **Geometry** = prototype distances, teacher forests and anchor (A) scores.
5. **Select** = Standard prefix, or U transform + Pareto ordering + diversity repair.
6. **Classifiers** = LR, RF and CatBoost, each with 3-fold OOF threshold and refit (sum of 3).
7. **End-to-end** = fit + 5q sampling + select + classifiers, plus geometry for SepAware. Data
   loading (1-5 s CPU) is excluded from both arms.

| Task | Ep | Fit | Sample 5q pool | Sample q only | Prototype dist. | Teacher forests | Anchor A | Geometry total | Select Std | U+Pareto+repair | Classifiers Std / Sep | End-to-end Std / Sep | Repro | Load 1-min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| COVID-19 | 30 | 2.6 (2.8) | 0.8 (1.1) | 0.6 | 0.04 | 0.34 | 0.00 | 0.4 (0.5) | 0.001 | 0.00+0.03+0.00 (0.06) | 2.4 / 2.4 (3.2 / 3.2) | 6 / 6 (7 / 8) | yes | 81 |
| COVID-19 | 100 | 5.8 (9.7) | 0.7 (1.0) | 0.5 | 0.03 | 0.37 | 0.00 | 0.4 (0.6) | 0.001 | 0.00+0.04+0.01 (0.06) | 2.1 / 2.2 (2.9 / 3.0) | 9 / 9 (14 / 14) | yes | 81 |
| COVID-19 | 300 | 17.0 (31.7) | 0.7 (1.0) | 0.4 | 0.05 | 0.32 | 0.00 | 0.4 (0.5) | 0.001 | 0.00+0.03+0.00 (0.06) | 2.3 / 2.2 (3.3 / 3.0) | 20 / 20 (36 / 36) | yes | 74 |
| Kidney | 30 | 14.6 (26.3) | 4.1 (6.5) | 0.6 | 0.59 | 1.47 | 0.03 | 2.1 (3.2) | 0.002 | 0.00+0.04+0.02 (0.09) | 6.7 / 6.8 (9.5 / 9.0) | 25 / 28 (42 / 45) | yes | 63 |
| Kidney | 100 | 37.5 (73.9) | 3.6 (7.3) | 0.5 | 0.60 | 1.44 | 0.02 | 2.1 (3.4) | 0.004 | 0.00+0.04+0.01 (0.11) | 6.6 / 6.3 (9.4 / 9.0) | 48 / 50 (91 / 94) | yes | 60 |
| Kidney | 300 | 113.5 (235.7) | 4.2 (7.5) | 0.6 | 0.68 | 1.49 | 0.02 | 2.2 (3.6) | 0.003 | 0.00+0.04+0.01 (0.13) | 5.4 / 5.3 (8.3 / 7.6) | 123 / 125 (252 / 255) | yes | 85 |
| Obesity | 30 | 11.4 (30.7) | 10.2 (13.1) | 0.9 | 0.41 | 1.91 | 0.02 | 2.3 (3.1) | 0.003 | 0.00+0.05+0.02 (0.12) | 7.4 / 7.0 (10.6 / 10.0) | 29 / 31 (54 / 57) | yes | 46 |
| Obesity | 100 | 35.7 (78.1) | 14.0 (21.5) | 0.9 | 0.37 | 1.91 | 0.02 | 2.3 (3.8) | 0.004 | 0.00+0.04+0.01 (0.11) | 7.3 / 7.1 (10.8 / 10.5) | 57 / 59 (110 / 114) | yes | 57 |
| Obesity | 300 | 101.0 (238.2) | 11.9 (21.7) | 0.8 | 0.34 | 1.62 | 0.01 | 2.0 (3.4) | 0.002 | 0.00+0.04+0.01 (0.11) | 5.9 / 5.5 (10.8 / 10.2) | 119 / 120 (271 / 274) | yes | 50 |
| Smoking | 30 | 12.1 (27.3) | 9.7 (17.8) | 0.8 | 0.51 | 1.72 | 0.02 | 2.2 (4.1) | 0.004 | 0.00+0.03+0.02 (0.11) | 6.8 / 6.3 (11.5 / 11.3) | 29 / 30 (57 / 61) | yes | 69 |
| Smoking | 100 | 30.5 (93.2) | 14.0 (20.7) | 0.8 | 0.54 | 1.80 | 0.03 | 2.4 (4.9) | 0.006 | 0.00+0.04+0.01 (0.14) | 6.8 / 6.7 (15.0 / 11.7) | 51 / 54 (129 / 131) | yes | 59 |
| Smoking | 300 | 88.0 (300.7) | 7.1 (17.4) | 0.5 | 0.31 | 1.16 | 0.01 | 1.5 (3.9) | 0.003 | 0.00+0.03+0.01 (0.12) | 4.7 / 3.8 (10.5 / 10.4) | 100 / 100 (329 / 333) | yes | 36 |

Reading:

- **Curation costs little next to generator fitting.** Over Standard at the same budget, SepAware
  adds about 2 s CPU of geometry (teacher forests about 1.5 s, prototype distances 0.3-0.7 s) and
  under 0.1 s for selection (U + Pareto + repair). That is under 10% of the 30-epoch end-to-end time.
  Classifier training is 4-7 s per arm and does not differ between arms.
- **SepAware@30 against Standard@300, end to end (CPU).**
  - Obesity: 31 vs 119 s.
  - Smoking: 30 vs 100 s.
  - Kidney: 28 vs 123 s.
  - COVID-19: 6 vs 20 s.
  - That is about one quarter, not one fifth, once sampling and classifiers are counted on both sides.
  - If Standard sampled only q rows instead of the 5× pool: Standard@300 takes 108, 93, 120 and 20 s.
- **The saved wall times are about 2-3× the single-thread CPU times** for the fit (for example
  smoking@300: 301 s saved against 88 s CPU now; 97 s wall at the end of the run, when the machine
  was less loaded). Absolute seconds therefore depend heavily on concurrency. The ratios between
  budgets are stable (CTGAN fit scales roughly linearly with epochs: about 1 : 3 : 8-9).
- CPU times are themselves somewhat noisy under load: the OS may schedule the process on an
  efficiency core. For example the smoking 5q sampling took 9.7 s CPU at 30 epochs and 7.1 s at 300,
  where the work should be similar. Treat differences below about 30% as noise.

---

## Item 18. How the scores and repair are computed; repair statistics; training-only fitting

### 18a. Pseudocode: `docs/SEPAWARE_PSEUDOCODE.md`

The document is derived line by line from `selection.py`, `generate.py`, `study.py`,
`run_pipeline.py` and `evaluation.py`. Section 9 is a runnable reference implementation. It equals
`selection.select` on 20/20 random data sets (7 with repair triggered) and on the regenerated locked
COVID-19 unit for seed 1, which has a 25% repair (`repair_pseudocode_check.txt`). Direct answers:

- **What enters U, and within which groups.**
  - R = 1 − U(hit distance).
  - S = ½·U(margin) + ½·U(teacher confidence of the candidate's own label).
  - Each U is computed **within one class**, over the class's candidates in the methods-sized pool
    (5 q_c), separately for each unit (task × split × budget × seed).
  - A is **not** U-transformed. It is a 1st-99th percentile min-max scaling over the **whole** methods
    pool, both classes together.
  - The margin is miss distance minus hit distance, where the miss distance is to the nearest
    prototype of the other class.
- **Zero MAD, SD and range.**
  - U uses the scaled MAD, then IQR/1.349 if the MAD is zero, then a constant 0.5 if both are zero.
    There is no SD or range fallback. In the 12 locked 30-epoch units the MAD was never zero.
  - A zero training range in the distance becomes 1.
  - A zero class SD in an anchor term gives 0.5 for that term.
  - A zero training SD in the diversity scale becomes 1.
  - If the A percentiles coincide, every A becomes 0.5.
- **Nominal predictors with more than two levels.**
  - Distance: one mismatch indicator per categorical column, with no one-hot encoding and no order.
  - Anchor term: such fields have more than two training values, so they are treated as **numbers**
    (distance to the class mean in SD units).
  - Diversity: codes are treated as numbers in the Euclidean distance.
  - **Discrepancy:** the docstring says high-cardinality fields are listed as numerical. For smoking,
    `SANEAMENTO` and `SOCIO_ECON` (continuous indices) and `q6` (age) are listed as categorical, so
    their mismatch term is almost always 1. Smoking `civil` contains the code 888, which affects the
    anchor and diversity terms.
- **Prototypes.** Up to 128 uniform random training records per class (`rng.choice` without
  replacement, geometry seed). There is no clustering. COVID-19 positives use all 70.
- **Distances.** The numerical block is the mean of min(|Δ|/training range, 1). The categorical
  block is the mismatch rate. The two blocks get equal weight. The distance to a class is the minimum
  over that class's prototypes.
- **Percentiles.** `np.nanpercentile(.., [1, 99])` with linear interpolation, then clipping.
- **Rounding at grid boundaries.** cell = min(int(100·o), 99), which truncates; 1.0 goes to cell 99.
  Floating-point products can fall just below an integer and land one cell lower. This happened
  0 times in the 12 units. 1.5-9% of candidates have an objective exactly on a boundary, almost all
  clipped U values (0 or 1) or A at 0 or 1.
- **Dominance count.** D = the number of occupied 1/100-grid cells (occupied by the same class's
  candidates, each cell counted once) that weakly dominate the candidate's cell in every objective,
  excluding the cell itself. It is ranked **ascending**: D = 0 first. This is a Fonseca–Fleming-style
  count, not front peeling. A brute-force check confirms the cumulative-sum code (all units).
  - Note: there are 1.0-1.2 candidates per occupied cell, so the "ε" grid merges very few candidates.
- **Ties.** Inside a D level: R descending, then S, then A, then pool position (np.lexsort is
  stable). Pool position is the Standard order, so fully tied candidates that are also in Standard
  come first. No full-key tie occurred at the quota boundary.
- **Repair.**
  - Order: the r lowest-ranked rows are dropped and replaced by Standard rows not already kept, in
    Standard order. The steps are r = round(q·{0, .25, .5, .75, 1}), with Python half-to-even
    rounding (q = 70 gives 18 at 25% and 52 at 75%).
  - Distinct IDs: every attempt has exactly q distinct IDs, so the RuntimeError guard can never fire.
  - At 100%: the attempt *is* the Standard set (ratio exactly 1), so overlap never prevents a full
    replacement.
  - At intermediate steps, some replacement rows may be the very rows just dropped from the pure tail,
    so fewer than r rows change (for example kidney seed 0 class 0 at 50%: 1,751 changed of 1,986
    nominal).
  - Diversity is measured on a seeded sample of at most 512 rows (a subsample for every majority
    class except COVID-19's, and for the obesity minority).

### 18b. Repair per task × class × seed, locked 30-epoch run (regenerated: `repair_locked_e30_units.csv`, `repair_locked_e30_steps.csv`)

"Changed vs pure" counts final rows not in the no-repair Pareto set. "Shared w/ Std" counts
candidate IDs shared with the Standard set, before and after repair, against the expectation for a
random draw (q²/5q). Diversity ratio = diversity / Standard diversity; the floor is 0.8.

| Task | Seed | Class | q | Triggered | Step | Changed vs pure | Distinct IDs | Shared w/ Std pure→final | Div. ratio pure→final | Dup rows |
|---|---|---|---|---|---|---|---|---|---|---|
| Obesity | 0 | 0 | 3313 | no | 0.00 | 0 (0.000) | 3313 | 657→657 (rand 663) | 0.815→0.815 | 0 |
| Obesity | 0 | 1 | 689 | no | 0.00 | 0 (0.000) | 689 | 136→136 (rand 138) | 0.890→0.890 | 0 |
| Obesity | 1 | 0 | 3313 | no | 0.00 | 0 (0.000) | 3313 | 675→675 (rand 663) | 0.806→0.806 | 8 |
| Obesity | 1 | 1 | 689 | no | 0.00 | 0 (0.000) | 689 | 135→135 (rand 138) | 0.877→0.877 | 0 |
| Obesity | 2 | 0 | 3313 | yes | 0.25 | 783 (0.236) | 3313 | 646→1323 (rand 663) | 0.785→0.838 | 0 |
| Obesity | 2 | 1 | 689 | no | 0.00 | 0 (0.000) | 689 | 132→132 (rand 138) | 0.885→0.885 | 0 |
| Smoking | 0 | 0 | 3488 | no | 0.00 | 0 (0.000) | 3488 | 668→668 (rand 698) | 0.879→0.879 | 0 |
| Smoking | 0 | 1 | 512 | no | 0.00 | 0 (0.000) | 512 | 100→100 (rand 102) | 0.921→0.921 | 0 |
| Smoking | 1 | 0 | 3488 | no | 0.00 | 0 (0.000) | 3488 | 688→688 (rand 698) | 0.888→0.888 | 0 |
| Smoking | 1 | 1 | 512 | no | 0.00 | 0 (0.000) | 512 | 95→95 (rand 102) | 0.908→0.908 | 0 |
| Smoking | 2 | 0 | 3488 | no | 0.00 | 0 (0.000) | 3488 | 669→669 (rand 698) | 0.876→0.876 | 0 |
| Smoking | 2 | 1 | 512 | no | 0.00 | 0 (0.000) | 512 | 101→101 (rand 102) | 0.925→0.925 | 0 |
| Kidney | 0 | 0 | 3972 | yes | 0.50 | 1751 (0.441) | 3972 | 839→2394 (rand 794) | 0.638→0.838 | 1 |
| Kidney | 0 | 1 | 211 | yes | 0.25 | 53 (0.251) | 211 | 44→88 (rand 42) | 0.743→0.846 | 0 |
| Kidney | 1 | 0 | 3972 | yes | 0.50 | 1780 (0.448) | 3972 | 785→2387 (rand 794) | 0.696→0.842 | 0 |
| Kidney | 1 | 1 | 211 | no | 0.00 | 0 (0.000) | 211 | 34→34 (rand 42) | 0.816→0.816 | 0 |
| Kidney | 2 | 0 | 3972 | yes | 0.50 | 1764 (0.444) | 3972 | 780→2362 (rand 794) | 0.637→0.846 | 7 |
| Kidney | 2 | 1 | 211 | yes | 0.25 | 48 (0.227) | 211 | 42→85 (rand 42) | 0.776→0.805 | 0 |
| COVID-19 | 0 | 0 | 197 | no | 0.00 | 0 (0.000) | 197 | 42→42 (rand 39) | 0.902→0.902 | 0 |
| COVID-19 | 0 | 1 | 70 | no | 0.00 | 0 (0.000) | 70 | 14→14 (rand 14) | 0.993→0.993 | 0 |
| COVID-19 | 1 | 0 | 197 | yes | 0.25 | 49 (0.249) | 197 | 37→77 (rand 39) | 0.787→0.850 | 2 |
| COVID-19 | 1 | 1 | 70 | no | 0.00 | 0 (0.000) | 70 | 16→16 (rand 14) | 0.930→0.930 | 0 |
| COVID-19 | 2 | 0 | 197 | no | 0.00 | 0 (0.000) | 197 | 46→46 (rand 39) | 0.889→0.889 | 0 |
| COVID-19 | 2 | 1 | 70 | no | 0.00 | 0 (0.000) | 70 | 16→16 (rand 14) | 0.869→0.869 | 1 |

The pure Pareto set shares about as many IDs with Standard as a random draw would (about 20%).
Repair raises the overlap to 39-60%. Repair was triggered in 8 of 24 class × seed cells: kidney in
5 of 6 (class 0 at 50% in every seed), obesity class 0 seed 2, and COVID-19 class 0 seed 1. Smoking
never triggered it. Every final ratio is at least 0.805.

**Other budgets (saved `selection.csv`, `repair_locked_saved_all_budgets.csv`).** Repair steps by
class, for seeds 0/1/2:

| Task | Ep | Class 0 steps (s0/s1/s2) | Class 1 steps (s0/s1/s2) | min final ratio |
|---|---|---|---|---|
| COVID-19 | 30 | 0.00/0.25/0.00 | 0.00/0.00/0.00 | 0.850 |
| COVID-19 | 100 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 0.856 |
| COVID-19 | 300 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 0.838 |
| Kidney | 30 | 0.50/0.50/0.50 | 0.25/0.00/0.25 | 0.805 |
| Kidney | 100 | 0.50/0.75/0.50 | 0.00/0.50/0.25 | 0.803 |
| Kidney | 300 | 0.75/0.50/0.75 | 0.50/0.50/0.50 | 0.828 |
| Obesity | 30 | 0.00/0.00/0.25 | 0.00/0.00/0.00 | 0.806 |
| Obesity | 100 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 0.811 |
| Obesity | 300 | 0.25/0.25/0.00 | 0.00/0.00/0.00 | 0.805 |
| Smoking | 30 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 0.876 |
| Smoking | 100 | 0.00/0.00/0.00 | 0.00/0.00/0.00 | 0.870 |
| Smoking | 300 | 0.00/0.00/0.00 | 0.25/0.00/0.00 | 0.842 |

**Nested CV (saved, 25 stages × 3 seeds per task, SepAware; `repair_nested_summary.csv`).** The
outer column counts the 5 outer splits × 3 seeds.

| Task | Class | Triggered / 75 units | by seed (0/1/2, of 25) | outer folds (of 15) | mean step | max step | min final ratio | mean overlap w/ Std |
|---|---|---|---|---|---|---|---|---|
| COVID-19 | 0 | 8/75 | 1/5/2 | 1 | 0.03 | 0.25 | 0.807 | 0.224 |
| COVID-19 | 1 | 2/75 | 1/1/0 | 1 | 0.01 | 0.25 | 0.805 | 0.208 |
| Kidney | 0 | 75/75 | 25/25/25 | 15 | 0.44 | 0.75 | 0.802 | 0.553 |
| Kidney | 1 | 43/75 | 15/12/16 | 8 | 0.20 | 0.50 | 0.801 | 0.361 |
| Obesity | 0 | 10/75 | 2/2/6 | 2 | 0.03 | 0.25 | 0.802 | 0.226 |
| Obesity | 1 | 0/75 | 0/0/0 | 0 | 0.00 | 0.00 | 0.835 | 0.202 |
| Smoking | 0 | 0/75 | 0/0/0 | 0 | 0.00 | 0.00 | 0.848 | 0.198 |
| Smoking | 1 | 0/75 | 0/0/0 | 0 | 0.00 | 0.00 | 0.883 | 0.198 |

### 18c. Effect of repair on test performance (`repair_f1_effect.csv`, `repair_f1_effect_by_model.csv`)

SepAware against SepAware-without-repair, paired over the 9 models, from the saved locked
predictions. CI and p are computed as in 10a.

| Task | Ep | Seeds w/ repair | Models changed | Min-F1 no-repair / repair | Δ (95% CI) | W/L | p swap | ΔMacro | ΔAUPRC |
|---|---|---|---|---|---|---|---|---|---|
| Obesity | 30 | 1 | 3 | 0.329 / 0.329 | -0.000 (-0.005, 0.004) | 1/2 | 0.876 | -0.002 | -0.004 |
| Obesity | 100 | 0 | 0 | 0.313 / 0.313 | +0.000 (0.000, 0.000) | 0/0 | 1.000 | +0.000 | +0.000 |
| Obesity | 300 | 2 | 6 | 0.315 / 0.294 | -0.021 (-0.035, -0.007) | 0/6 | 0.007 | +0.004 | -0.010 |
| Smoking | 30 | 0 | 0 | 0.278 / 0.278 | +0.000 (0.000, 0.000) | 0/0 | 1.000 | +0.000 | +0.000 |
| Smoking | 100 | 0 | 0 | 0.294 / 0.294 | +0.000 (0.000, 0.000) | 0/0 | 1.000 | +0.000 | +0.000 |
| Smoking | 300 | 1 | 3 | 0.298 / 0.293 | -0.004 (-0.012, 0.003) | 0/3 | 0.254 | -0.005 | -0.002 |
| Kidney | 30 | 3 | 9 | 0.168 / 0.145 | -0.024 (-0.065, 0.018) | 4/5 | 0.327 | +0.023 | -0.007 |
| Kidney | 100 | 3 | 9 | 0.166 / 0.120 | -0.047 (-0.071, -0.019) | 1/8 | 0.009 | -0.008 | -0.017 |
| Kidney | 300 | 3 | 9 | 0.152 / 0.139 | -0.013 (-0.036, 0.007) | 2/7 | 0.233 | -0.010 | -0.009 |
| COVID-19 | 30 | 1 | 3 | 0.327 / 0.365 | +0.037 (0.004, 0.071) | 3/0 | 0.055 | +0.020 | +0.011 |
| COVID-19 | 100 | 0 | 0 | 0.409 / 0.409 | +0.000 (0.000, 0.000) | 0/0 | 1.000 | +0.000 | +0.000 |
| COVID-19 | 300 | 0 | 0 | 0.356 / 0.356 | +0.000 (0.000, 0.000) | 0/0 | 1.000 | +0.000 | +0.000 |

Where repair fires, it never helps minority F1 except in COVID-19 at 30 epochs (+0.037, 3/3
changed models). It cost −0.024 in kidney@30 (CI includes 0), −0.047 in kidney@100 and −0.021 in
obesity@300. At the primary 30-epoch budget, SepAware's kidney gain over Standard (+0.087) would be
+0.110 without repair. This is descriptive: the no-repair variant was an ablation, not the frozen
method.

### 18d. Every fitted quantity uses only that split's training data (code reading)

Full table with line numbers: pseudocode §8. In short:

- Training rows only: imputation medians (study.py 71-74); CTGAN metadata and weights (generate.py
  54-62); post-sampling fill, rounding and clipping (generate.py 72-76); distance ranges
  (selection.py 102-103); prototypes (105-106); teacher forests and their folds (118-122); anchor
  probabilities, means and SDs (136-151); diversity scale (run_pipeline.py 81).
- Synthetic candidates generated from that training set: U medians, MADs and IQRs (selection.py
  33-42 via 235-236); A percentiles (45-51 via run_pipeline 90).
- Selected synthetic rows only: the downstream threshold and classifier (evaluation.py 114-131).
- The test frame reaches only `fit_with_training_threshold`, where it is scored after fitting.
- Nested CV uses the same functions with `study.stage_folds`.
- Computed on the full data but not fitted: the profile-group hash, the partition, the Vigitel
  analytic sample, and per-patient kidney features.
- One caveat to state: the teacher forests are fitted on real training outcomes, so the curated set
  carries real-data decision information. The Discussion already acknowledges this.

---

## Item 09 (remaining part). Candidate-ID overlap and the fraction actually replaced in the 25-75% mixtures

Mixtures were rebuilt exactly as `run_mechanism.py` lines 121-135 do (same replacement seed, same
draw order). The f = 0 and f = 1 sets equal the saved Standard and SepAware selections in all 12
units. `mixture_overlap_units.csv` has every task × class × seed × f. The summary below is the mean
over seeds [min-max]. "Actual" is the fraction of training rows (candidate IDs) not in the Standard
set.

| Task | Class | q | Std∩Sep overlap | actual @ f=0.25 | actual @ f=0.5 | actual @ f=0.75 | actual @ f=1.0 | min distinct IDs = q | max dup rows (f=.25/.5/.75/1) |
|---|---|---|---|---|---|---|---|---|---|
| Obesity | 0 | 3313 | 0.267 | 0.183 [0.151–0.201] | 0.364 [0.297–0.398] | 0.551 [0.453–0.600] | 0.733 [0.601–0.802] | yes | 2/3/5/8 |
| Obesity | 1 | 689 | 0.195 | 0.202 [0.190–0.212] | 0.406 [0.393–0.421] | 0.605 [0.602–0.607] | 0.805 [0.803–0.808] | yes | 0/0/0/0 |
| Obesity | all | 4002 | 0.255 | 0.186 [0.161–0.199] | 0.371 [0.316–0.402] | 0.560 [0.480–0.601] | 0.745 [0.636–0.802] | yes | –/–/–/– |
| Smoking | 0 | 3488 | 0.194 | 0.201 [0.199–0.202] | 0.400 [0.395–0.405] | 0.605 [0.604–0.606] | 0.806 [0.803–0.808] | yes | 0/0/0/0 |
| Smoking | 1 | 512 | 0.193 | 0.206 [0.195–0.213] | 0.402 [0.395–0.406] | 0.604 [0.596–0.613] | 0.807 [0.803–0.814] | yes | 0/0/0/0 |
| Smoking | all | 4000 | 0.193 | 0.201 [0.201–0.202] | 0.400 [0.396–0.404] | 0.605 [0.603–0.607] | 0.807 [0.804–0.808] | yes | –/–/–/– |
| Kidney | 0 | 3972 | 0.599 | 0.101 [0.096–0.106] | 0.203 [0.201–0.206] | 0.301 [0.295–0.306] | 0.401 [0.397–0.405] | yes | 0/1/3/7 |
| Kidney | 1 | 211 | 0.327 | 0.175 [0.161–0.199] | 0.360 [0.322–0.436] | 0.498 [0.427–0.640] | 0.673 [0.583–0.839] | yes | 0/0/0/0 |
| Kidney | all | 4183 | 0.586 | 0.105 [0.101–0.109] | 0.211 [0.208–0.213] | 0.311 [0.302–0.319] | 0.414 [0.407–0.421] | yes | –/–/–/– |
| COVID-19 | 0 | 197 | 0.279 | 0.168 [0.142–0.188] | 0.355 [0.299–0.386] | 0.548 [0.462–0.614] | 0.721 [0.609–0.787] | yes | 0/1/2/2 |
| COVID-19 | 1 | 70 | 0.219 | 0.190 [0.157–0.214] | 0.376 [0.343–0.414] | 0.571 [0.543–0.600] | 0.781 [0.771–0.800] | yes | 0/0/0/1 |
| COVID-19 | all | 267 | 0.263 | 0.174 [0.146–0.195] | 0.361 [0.311–0.393] | 0.554 [0.491–0.610] | 0.737 [0.652–0.790] | yes | –/–/–/– |

**Duplicates.** Every mixture has exactly q distinct candidate IDs. The rows for f < 1 are the
k = round(f·q) rows drawn from SepAware plus the first q − k Standard rows not among them. Exact
duplicate feature profiles within a mixture are few, at most 8 rows in 3,313. They come from the
SepAware rows (Standard has none) and rise with f.

**Effect on the dose axis.**

- The k rows are drawn at random from the whole SepAware set, which shares about 19-27% of its IDs
  with Standard (kidney: 60% in class 0 because of 50% repair). A share of the drawn rows is
  therefore already in Standard, so the actual fraction is about f × (1 − overlap), not f.
- At nominal f = 0.25 / 0.5 / 0.75 / 1, the actual fraction is about 0.19 / 0.37 / 0.56 / 0.75 for
  obesity, 0.20 / 0.40 / 0.61 / 0.81 for smoking, 0.17 / 0.36 / 0.55 / 0.74 for COVID-19, and only
  0.11 / 0.21 / 0.31 / 0.41 for kidney.
- The axis is therefore compressed linearly, and by different amounts for different tasks. For
  kidney, the "full replacement" end changes only 41% of rows, and 60% of the majority-class SepAware
  set is Standard rows inserted by repair.
- The mixtures for different f are independent draws, not nested, so f = 0.5 is not a superset of
  f = 0.25. This adds some noise between doses.
- On the actual axis the slopes are steeper but keep the same signs and Wilcoxon p values
  (`mixture_dose_slopes.csv`, `mixture_dose_points.csv`; the F1 values are the saved mechanism results).

| Task | Slope per unit nominal f | Slope per unit actual fraction (both classes) | Slope per unit actual fraction (minority) | Actual at f=1 |
|---|---|---|---|---|
| COVID-19 | +0.049 (7/9, p=0.129) | +0.066 (7/9, p=0.129) | +0.066 (7/9, p=0.129) | 0.737 [0.652, 0.790] |
| Kidney | +0.079 (7/9, p=0.027) | +0.194 (7/9, p=0.027) | +0.136 (7/9, p=0.020) | 0.414 [0.407, 0.421] |
| Obesity | +0.117 (9/9, p=0.004) | +0.163 (9/9, p=0.004) | +0.146 (9/9, p=0.004) | 0.745 [0.636, 0.802] |
| Smoking | +0.107 (9/9, p=0.004) | +0.132 (9/9, p=0.004) | +0.133 (9/9, p=0.004) | 0.807 [0.804, 0.808] |

**Conclusion for 09.**

- The dose-response conclusions are unchanged.
- "f" should be reported as the share of the training set drawn from the SepAware selection, not
  the share of records that differ from Standard. Alternatively, report the actual fraction.
- For kidney, the mixture experiment spans only 0-41% of records changed.

---

## Not done, or limited, and why

- **Hardware of the saved timings.** Provenance does not record the machine; the project paths
  match this Mac, so it was probably the same M2 machine. The saved runs ran 7 workers concurrently
  with 1 thread each, so their wall times include contention.
- **The re-measurement could not be done on an idle machine.** Other sessions' jobs held the 1-minute
  load average at 12-100 on 8 cores (around 60 for most of the run). Wall-clock times are therefore
  inflated up to about 3×.
  Process CPU time (single thread) is the comparable quantity. Both are saved; the table reports CPU.
- **Rejection-sampling tries are not counted.** SDV's `sample_from_conditions` does not expose how
  many unconditional rows it drew. Sampling is timed as one stage (including rejection, coercion,
  clipping and shuffling).
- **No AUPRC swap test.** AUPRC differences have group-bootstrap CIs and exact Wilcoxon p values only.
  Budget × method interactions have CIs only.
- **Nested-CV repair F1 effect not estimated.** The nested runs saved the repair statistics (reported
  above). An F1 effect of repair in nested CV was not estimated, because the request was "nested if
  cheap" and the locked estimate answers the question.
