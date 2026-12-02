# Rebuild report: locked SepAware pipeline (2026-11-24)

Branch `claude/sepaware-reproducible-pipeline`. Not merged. Nothing in the
manuscript (`sections/`, `tables/`) has been changed.

Commit trail (timestamps are the evidence of order):

| Commit | What |
|---|---|
| `85be922` | Pipeline code + `experiments/protocol/REBUILD_PROTOCOL.md` (decision rule), before any run |
| `f6ab517` | Development results + `experiments/protocol/dev_decision.json`, before the locked run |
| next commit | Locked results (this report) |

All numbers below come from CSVs in `results/rebuild/locked/` and
`results/rebuild/dev/`. "Difference" is SepAware − Standard CTGAN, averaged over
9 paired models (3 generator seeds × 3 classifiers) on the same pool.

## 1. The rebuilt code is the original pipeline

`code/scripts/verify_legacy_equivalence.py` reran the 2026-10-19 configuration
(original seeds, original pool sizing) for all 4 tasks × 3 seeds. Pools were
identical value for value (max |Δ| = 0). All 72 thresholds matched. Binary
predictions agreed on 100% of locked-test records, and probabilities agreed
to 3e-8 (float32 storage). No locked outcome was read. Reviewer C3 is resolved:
the repository now contains the code that produced `results/ctgan_locked/`
(`legacy_equivalence.csv`).

## 2. Development choice (folds 2–4 → fold 1)

Rule (§3 of the protocol): highest four-task mean SepAware minority-F1 among
{30, 100, 300} epochs × {sepaware, sepaware_no_repair, pareto_rs, weighted_rsa};
ties within 0.005 → smaller budget, then list order.

| Budget | sepaware | no repair | Pareto R+S | weighted | Standard (ref.) |
|---|---|---|---|---|---|
| 30 | **0.334** | 0.336 | 0.328 | 0.321 | 0.210 |
| 100 | 0.311 | 0.314 | 0.298 | 0.300 | 0.207 |
| 300 | 0.308 | 0.314 | 0.319 | 0.320 | 0.275 |

**Chosen: 30 epochs, `sepaware`** (Pareto R+S+A with diversity repair). It is tied
with no-repair (0.336), and the tie rule picks the frozen method. This happens to
equal the original locked configuration.

## 3. Locked result (fold 0, primary: 30 epochs, `sepaware` vs Standard)

| Task | Test n (pos.) | Standard F1 | SepAware F1 | Difference [95% CI] | Wins | p (record swap) | p Holm | ΔMacro-F1 | ΔAUPRC |
|---|---|---|---|---|---|---|---|---|---|
| Vigitel obesity | 998 (162) | 0.204 | 0.329 | **+0.125** [0.087, 0.163] | 9/9 | 0.0001 | **0.0004** | +0.045 | +0.075 |
| Vigitel smoking | 1000 (104) | 0.156 | 0.278 | **+0.122** [0.079, 0.164] | 9/9 | 0.0001 | **0.0004** | +0.060 | +0.113 |
| Kidney mortality | 817 (56) | 0.058 | 0.145 | **+0.087** [0.036, 0.139] | 8/9 | 0.0049 | **0.0098** | +0.044 | +0.034 |
| COVID-19 mortality | 67 (13) | 0.311 | 0.365 | +0.053 [−0.093, 0.191] | 7/9 | 0.449 | 0.449 | +0.159 | +0.078 |

Success rule met on both Vigitel tasks: **operating regime confirmed**
(`locked_decision.json`). Kidney is now significant after Holm (originally
p_Holm = .057). COVID-19 stays inconclusive. Group-level swap p-values are almost
identical (`p_group_swap` in `locked_comparisons.csv`).

## 4. Train-on-real and chance references (reviewer C1)

| Task | Prevalence (= chance AUPRC) | All-positive F1 | TRTR F1 | TRTR AUPRC | Standard F1 / AUPRC | SepAware F1 / AUPRC | Gap recovered, F1: Std → Sep | Gap recovered, AUPRC: Std → Sep |
|---|---|---|---|---|---|---|---|---|
| Obesity | 0.162 | 0.279 | 0.332 | 0.247 | 0.204 / 0.163 | 0.329 / 0.238 | 24% → **98%** | 1% → **89%** |
| Smoking | 0.104 | 0.188 | 0.298 | 0.257 | 0.156 / 0.118 | 0.278 / 0.231 | 27% → **90%** | 9% → **83%** |
| Kidney | 0.069 | 0.128 | 0.191 | 0.121 | 0.058 / 0.072 | 0.145 / 0.106 | −9% → **62%** | 6% → **71%** |
| COVID-19 | 0.194 | 0.325 | 0.290 | 0.276 | 0.311 / 0.218 | 0.365 / 0.296 | not interpretable (TRTR < TSTR) | — |

Gap recovered = (TSTR − prevalence) / (TRTR − prevalence).

- The reviewer's concern is confirmed. At 30 epochs, Standard CTGAN's AUPRC
  is at chance on obesity (0.163 vs 0.162) and kidney (0.072 vs 0.069), and its
  balanced accuracy is below 0.5 on obesity (0.489) and kidney (0.489). Standard
  minority-F1 is below the all-positive classifier on every task.
- SepAware recovers 90–98% of the real-data minority-F1 on both Vigitel tasks.
  It beats the all-positive classifier on obesity (0.329 vs 0.279), smoking
  (0.278 vs 0.188) and kidney (0.145 vs 0.128), but not on COVID-19 (0.365 vs 0.325
  is within noise).
- COVID-19 TRTR is unusually weak (267 training rows, 13 test positives), so gap
  recovery there is meaningless.

## 5. Generator budget (all budgets on the lock, reviewer M1)

Minority-F1, `sepaware` vs Standard at the same budget (methods-sized pool):

| Task | 30 ep. Std → Sep (Δ) | 100 ep. Std → Sep (Δ) | 300 ep. Std → Sep (Δ) | TRTR |
|---|---|---|---|---|
| Obesity | 0.204 → 0.329 (+0.125*) | 0.241 → 0.313 (+0.072*) | 0.301 → 0.294 (−0.007, 4/9) | 0.332 |
| Smoking | 0.156 → 0.278 (+0.122*) | 0.171 → 0.294 (+0.122*) | 0.241 → 0.293 (+0.053*, 9/9) | 0.298 |
| Kidney | 0.058 → 0.145 (+0.087*) | 0.092 → 0.120 (+0.028) | 0.133 → 0.139 (+0.006) | 0.191 |
| COVID-19 | 0.311 → 0.365 (+0.053) | 0.271 → 0.409 (+0.138*) | 0.300 → 0.356 (+0.057) | 0.290 |

\* unadjusted record-swap p < .05 (descriptive; only the 30-epoch row is confirmatory).

How to read this:
- The gain shrinks as Standard CTGAN gets more training. On obesity it is gone at
  300 epochs, and on kidney it is negligible. Smoking keeps a smaller but
  consistent advantage at 300 epochs (9/9 wins).
- SepAware's own performance barely changes with budget (obesity 0.329 / 0.313 / 0.294).
  Most of the effect is **curation compensating for an under-trained generator**.
  This should be stated as budget efficiency.
- Budget efficiency: SepAware at 30 epochs matches or beats Standard at 300 epochs
  on every task (obesity 0.329 vs 0.301, smoking 0.278 vs 0.241, kidney 0.145 vs
  0.133). It uses about 1/5 of the generator wall-clock (`timing.csv`): obesity
  30-ep. fit 31 s + pool 13 s + scoring 3 s, against a 300-ep. fit of 238 s;
  smoking 27 + 18 + 4 s against 301 s; kidney 26 + 7 + 3 s against 236 s.

## 6. Ablations (reviewer M2), 30 epochs, minority-F1

| Variant | Obesity | Smoking | Kidney | COVID-19 |
|---|---|---|---|---|
| Standard | 0.204 | 0.156 | 0.058 | 0.311 |
| Realism only | 0.307 | 0.246 | 0.151 | 0.293 |
| Separability only | **0.333** | **0.280** | 0.151 | 0.293 |
| Anchor only | 0.301 | 0.242 | 0.153 | 0.371 |
| Pareto R+S (+repair) | 0.330 | 0.278 | 0.126 | 0.258 |
| Weighted R+S+0.5A (v0.1) | 0.332 | 0.277 | **0.173** | 0.321 |
| Pareto R+S+A, no repair | 0.329 | 0.278 | 0.168 | 0.327 |
| **SepAware (frozen)** | 0.329 | 0.278 | 0.145 | 0.365 |
| SepAware, legacy pool size | 0.321 | 0.280 | 0.133 | 0.316 |

How to read this:
- **Any curation beats random selection by a wide margin. Separability alone
  matches the full method on both Vigitel tasks.** The Pareto ordering and the
  profile term are not what drives the Vigitel gain. Among the multi-objective
  selectors, differences are within about 0.01 on Vigitel.
- On kidney, repair costs about 0.02 (no repair 0.168, frozen 0.145). The
  weighted sum is best there. COVID-19 differences are within noise (13 positives).
- So the paper should not claim that the Pareto/anchor machinery is necessary. The
  supportable claim is that separability-aware curation of a fixed pool recovers
  most of the real-data signal. Pareto + repair is a safeguard: it keeps
  diversity ≥ 80% and gives similar utility.
- The relabeling baseline and published filters (M2) were not run; they are not
  in the requested scope.

## 7. Calibration (reviewer M5)

At 30 epochs, SepAware vs Standard: calibration slope 0.30 vs −0.15 (obesity),
0.47 vs 0.21 (smoking), 0.33 vs −0.00 (kidney), 0.35 vs 0.10 (COVID-19). Intercepts are
negative for both. Standard's low ECE (0.029 on obesity) comes from near-constant
predictions with no slope. Neither is calibrated, and SepAware's ECE is higher
(0.175 vs 0.029 on obesity), as the reviewer predicted. Report slope and intercept.

## 8. Comparison with `results/ctgan_locked/` (30 epochs)

| Task | Old Δ [CI], wins, p_Holm | New Δ [CI], wins, p_Holm | New, legacy pool size |
|---|---|---|---|
| Obesity | +0.112 [0.074, 0.150], 9/9, .0004 | +0.125 [0.087, 0.163], 9/9, .0004 | +0.117 |
| Smoking | +0.143 [0.096, 0.190], 9/9, .0004 | +0.122 [0.079, 0.164], 9/9, .0004 | +0.124 |
| Kidney | +0.056 [0.013, 0.107], 8/9, .057 | +0.087 [0.036, 0.139], 8/9, .0098 | +0.075 |
| COVID-19 | +0.006 [−0.121, 0.131], 5/9, .925 | +0.053 [−0.093, 0.191], 7/9, .449 | +0.005 |

The new run uses new seeds, so Standard and SepAware come from different CTGAN
fits than the old run. Effects agree within seed-to-seed variation (about ±0.02).
With the new seeds, the methods-sized pool (5× quota) and the legacy-sized pool
give almost the same Vigitel effects. Pool sizing did not create the result.
Old vs new Standard AUPRC: 0.166 → 0.163, 0.105 → 0.118, 0.062 → 0.072,
0.317 → 0.218 (`comparison_with_ctgan_locked.csv`).

## 9. Selection-overlap (Jaccard) anomaly (reviewer M4): explained, not a bug

The original Methods say the pool is 5× each class quota. The original code
(`generate_pool` in the parent workspace) sized the minority pool as
5 × max(n1, n0 − n1), because the pool was shared with the augmentation
pipeline. In the locked run the minority pool was therefore 9× (COVID-19), 19×
(obesity), 29× (smoking) and 89× (kidney) the TSTR quota. The random-overlap
expectation q/m is correspondingly tiny.

Minority class, 30 epochs, locked (`selection_overlap.csv`):

| Task | Pool | Pool size / quota | Shared (pure Pareto) | Random expectation | Shared after repair | Jaccard after repair (expected) |
|---|---|---|---|---|---|---|
| Smoking | legacy | 14,880 / 512 | 17.3 | 17.6 | 17.3 | 0.017 (0.018) |
| Kidney | legacy | 18,805 / 211 | 2.7 | 2.4 | 124.3 | 0.427 (0.006) |
| Obesity | legacy | 13,120 / 689 | 32.3 | 36.2 | 32.3 | 0.024 (0.027) |
| Smoking | methods | 2,560 / 512 | 98.7 | 102.4 | 98.7 | 0.107 (0.111) |
| Kidney | methods | 1,055 / 211 | 40.0 | 42.2 | 69.0 | 0.201 (0.111) |

- Smoking's 0.019 and kidney's "1.03% of minority rows" are exactly the random
  expectation for the real pool sizes. SepAware does not avoid Standard's rows.
- Kidney's 0.402 comes from diversity repair. Repair inserts Standard rows into
  the SepAware set by design (kidney minority: 25–50% of the quota in the original
  locked run, `legacy_equivalence.csv`; 58% on average in this rebuild's legacy pool).
- Manuscript fix: state the actual minority pool sizing used for the reported run,
  and give the random expectation (q/m) next to every Jaccard.

## 10. Where the code and the Methods text differ (manuscript edits needed, not made)

1. **Pool size.** The reported locked run used 5 × max(n1, n0 − n1) minority
   candidates, not 5× quota. The rebuild uses 5× quota for the primary analysis
   and reports the legacy sizing as sensitivity. Results agree (§8).
2. **Confidence forests.** These are not "trained on disjoint group folds". Each
   of the 3 forests (100 trees, min leaf 3, balanced) is fitted on the complement
   of one group fold (cross-fitting).
3. **Scaling.** U and the Pareto ordering are computed within class. A is scaled
   by 1st–99th percentiles over the pool, not by U.
4. **Conditional sampling.** SDV CTGAN uses rejection sampling (reviewer M6).
5. **Profiles.** The anchor registry is COVID-19 {idade, sexo, tabagismo,
   comorb_cirrose}. Obesity, smoking and kidney use all predictors, so "clinical
   anchors" applies only to COVID-19 (reviewer M6).
6. **Swap unit.** The original analysis swapped feature-profile groups. Per the
   request, record-level is now primary and group-level is reported alongside;
   the p-values agree.
7. **Partition groups.** Partitions use feature-profile hashes. The manifest's
   `group_column` (patient id) is not used for splitting (reviewer M6).
8. **Kidney folds are very unequal** (817 / 906 / 2010 / 34 / 1233) because
   identical count profiles are grouped.

## 11. What was not done

- No manuscript text, table or abstract was edited.
- Not run: relabeling baseline, published-filter baselines, DCR/membership
  inference, learning curve, BRFSS replication (reviewer M2, M7, M8, item 9).
- The 1,024-epoch budget from the original epoch study was not rerun; only the
  requested 30/100/300 were.
- The locked fold had been used by the original study, so this is not a fresh
  external test.

## 12. Balanced augmentation with a tuned cut-off (2026-11-24, secondary)

Protocol: `experiments/protocol/AUGMENTATION_ADDENDUM.md`. Real training rows
plus d = n0 − n1 synthetic minority rows; every condition uses the real-row OOF
cut-off. Locked macro-F1, real-only / SepAware-aug / Standard-aug: COVID-19
.442 / .486 / .484, kidney .546 / .538 / .534, obesity .561 / .557 / .541,
smoking .582 / .574 / .561. SepAware augmentation is statistically tied with
real-only on every task; random oversampling and class weighting are also tied.
SepAware beats Standard augmentation on obesity (+.017 macro-F1, 9/9, Holm .016).
Files: `results/rebuild/{dev,locked}/augmentation_{summary,tests}.csv`.

## 13. Nested five-fold cross-validation (2026-11-25)

Protocol: `experiments/protocol/NESTED_CV_PROTOCOL.md` (written before the run).
Every patient is tested once; for each outer fold the SepAware configuration is
chosen from six candidates by a written rule on inner folds only. 300 units,
none failed. Outer fold 0 reproduces §3 exactly.

**Selection.** The rule kept the frozen method in folds 1, 2 and 4, chose
"no repair" in fold 0 and "separability only" in fold 3. Selected and frozen
SepAware do not differ materially (largest gap .008). The frozen method stands.

**Pooled outer results, frozen SepAware vs Standard** (9 seed × classifier pairs;
record-level swap test, Holm across tasks; 95% CI from feature-group bootstrap):

| Task | n (positives) | Minority-F1 Std → SepAware | Difference [95% CI] | Wins | Holm p | Macro-F1 Std → SepAware | Holm p (Wilcoxon) |
|---|---|---|---|---|---|---|---|
| Obesity | 5000 (851) | .224 → .356 | +.132 [.115, .149] | 9/9 | .0004 | .482 → .556 | .016 |
| Smoking | 5000 (616) | .185 → .327 | +.143 [.124, .161] | 9/9 | .0004 | .488 → .570 | .016 |
| Kidney | 5000 (267) | .055 → .127 | +.071 [.049, .118] | 9/9 | .0004 | .491 → .494 | .91 |
| COVID-19 | 334 (83) | .324 → .396 | +.072 [.009, .132] | 9/9 | .018 | .455 → .555 | .016 |

**Per outer fold** (minority-F1 difference): obesity .125/.128/.126/.162/.135,
smoking .122/.154/.121/.163/.168, kidney .087/.128/.035/.182/.118 (fold 3 has 34
patients), COVID-19 .053/−.038/.172/.028/.123. The untouched locked fold (first
value) is in line with the other folds.

**Caveats.** Folds 1–4 were used during the October development of the method,
so only fold 0 is untouched; the agreement of fold 0 with the pooled estimate
is the evidence that this did not inflate the result. Kidney macro-F1 is
unchanged. Files: `results/rebuild/nested/` (selection_rule, nested_summary,
nested_comparisons, locked_fold_comparisons, nested_decision.json).
