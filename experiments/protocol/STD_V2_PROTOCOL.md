# Protocol: SimpleTableDiffusion v2 vs CTGAN vs real data (Vigitel smoking)

Status: written and committed **before** any STD model was fitted to the real data. Implementation:
`code/src/sepaware/std.py`, `code/scripts/run_std.py`, `code/scripts/analyze_std.py` (same commit).
Request (Joy, 2026-12-16): rebuild and improve the BRACIS 2025 STD so that it beats CTGAN and, ideally,
real data, under the same fair, prespecified protocol as the confirmatory TabDDPM experiment
(`CONFIRMATORY_DIFFUSION_PROTOCOL.md`); if it cannot beat real data, the paper reports the comparison.

## 1. Data

- Task `vigitel_smoking` (outcome `fumante`), the manifest's 27 predictors with the **corrected types**
  (`SMOKING_TYPES_ADDENDUM.md`): selection, geometry, profile compatibility and diversity use the manifest.
- Not included: `cluster_hier_str_setor_num` and `color`. The manifest lists both under
  `leakage_exclusions` ("identifiers, cluster fields and color label"), and the real-data and CTGAN arms do not
  see them. Adding them for STD alone would make the comparison unfair and could leak the outcome.
- Generator-internal encoding (STD only): numerical = SANEAMENTO, SOCIO_ECON, q6, adultos, freq, q8_anos
  (quantile transform); every other predictor is one-hot over its training levels. This is the generator's own
  type choice, as CTGAN infers its own; it does not change any other arm.
- Partitions, imputation and test folds: the study's fivefold partition and the nested stages of
  `NESTED_CV_PROTOCOL.md`. Each outer fold is tested once; the five outer test folds are pooled (n = 5,000).

## 2. Generators

- **STD v1 (BRACIS build).** Non-private TableDiffusion (Truda 2023, reference code): quantile transform,
  one-hot, dense-skip MLP (128, 128; GroupNorm; no time input), T = 5, beta_t = (1 - cos(pi t/T))/2 + 0.1,
  x0 prediction with a softmax per block, loss MSE + KL, sampler applying the network T times. Corrections: the
  categorical block index, and the label, which is generated as a column of the same record (the BRACIS
  notebook attached real labels to synthetic rows by position). Classes are filled by rejection. Adam
  (lr 0.005, betas 0.5/0.999), batch 1,024, 1,500 steps (the loss plateaus well before that).
- **STD v2 (improved).** Markov Gaussian diffusion with the cosine schedule, T = 50; sinusoidal time
  embedding; class conditioning with classifier-free guidance (label dropout 0.1, guidance weight w); x0
  parameterisation with MSE on numerical and cross-entropy (KL to one-hot) on categorical columns, columns
  weighted equally; ancestral sampling with posterior noise; categories drawn from the predicted distribution;
  normal-output quantile transform; residual MLP (width 256, depth 3, LayerNorm, SiLU); AdamW (lr 1e-3, cosine
  decay), batch 256, gradient clipping 1.0, EMA 0.999. Each class is sampled directly at 5 x its quota.
- **CTGAN** as in the paper (30 epochs, frozen configuration), from the corrected-type paired run
  (`run_smoking_types.py`): same pools, seeds and classifier seeds.

## 3. Tuning (inner folds only)

Grid: training steps {2,000, 6,000} x guidance w {1, 2, 3} = 6 configurations. For each outer fold k,
every configuration is fitted on the four inner splits of k (training on three folds, testing on a fourth; the
outer test fold is never used), seed 0, and scored by the pooled inner-test minority-class F1 of the Standard
selection (mean over LR, RF, CatBoost with the training-only threshold rule). The chosen configuration is the
best one, or among those within 0.005 of it, the one with fewer training steps, then the smaller w. Nothing
else is tuned: SepAware runs with its frozen configuration, and v1 is not tuned.

## 4. Outer evaluation

For each outer fold and generator seed (3): fit v2 with that fold's chosen configuration and v1; pool =
5 x the class quotas. Arms: `std_standard` (random quota of the v2 pool), `std_sepaware` (SepAware on the
v2 pool), `std_v1_standard`; with `real`, `ctgan_standard`, `ctgan_sepaware` from the existing predictions.
Classifiers, threshold rule and classifier seeds as in the nested run, so all arms are paired record by record.
If v1 cannot fill a class quota within 2,000,000 draws, that unit's v1 arm is recorded as failed and dropped
(reported, not imputed). Memorization diagnostics (exact matches, distance to closest record, distance-based
membership AUC) for each STD arm.

## 5. Contrasts and decisions

Pooled over the five outer folds, 3 seeds x 3 classifiers; tests and intervals as in the TabDDPM protocol
(group-level swap test, group bootstrap of the F1 difference, group bootstrap of the AUPRC difference).

**Primary family (Holm within metric, 4 contrasts):**
P1 `std_sepaware` - `real`; P2 `std_standard` - `real`; P3 `std_standard` - `ctgan_standard`;
P4 `std_sepaware` - `ctgan_sepaware`.

A contrast is **established** if (i) the minority-F1 difference is positive with Holm-adjusted group swap
p < 0.05 and (ii) the AUPRC difference's 95% CI lies above zero. (i) without (ii) is a threshold-dependent
gain. Otherwise: not established.

- "STD beats real data" if P1 or P2 is established.
- "STD beats CTGAN" if P3 or P4 is established.

**Secondary (Holm within metric):** `std_sepaware` - `std_standard`; `std_standard` - `std_v1_standard` (does
the rebuild matter); `std_v1_standard` - `ctgan_standard`; `ctgan_sepaware` - `real`; `ctgan_standard` - `real`;
`ctgan_sepaware` - `ctgan_standard`. Also per-fold estimates, the all-positive benchmark and the diagnostics.

## 6. Stopping rule and reporting

One run. No configuration, step count or architecture is changed after outer results are seen. A later idea
needs a new protocol and is reported as exploratory next to this one, never instead of it. If "beats real
data" is not established, the paper reports the comparison (STD v1, STD v2, CTGAN, each with and without
SepAware, vs real) and the privacy diagnostics, as decided in advance.

## 7. Compute (estimate)

120 tuning fits (about 1-3 minutes each on CPU) and 30 outer fits, plus classifier fitting. About 2-4 hours
with 6 workers on the Mac. The CTGAN arms need the corrected-type smoking run (`SMOKING_TYPES_RUNBOOK.md`)
to have finished; the STD runs themselves do not.
