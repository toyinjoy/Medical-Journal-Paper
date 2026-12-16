# Addendum: Vigitel smoking variable types (Marcos review item 18)

Status: written and committed **before** any rerun with the corrected types. No result produced with the
corrected types had been seen when this file was committed. Decision taken by Joy (2026-12-16): correct
the manifest and rerun, rather than keep the frozen configuration and only report the discrepancy.

## 1. The error

`code/configs/experiment_manifest.yaml` listed, for `vigitel_smoking`:

- SANEAMENTO and SOCIO_ECON (continuous indices) and q6 (age in years) as **categorical**. The
  prototype distance (`selection.block_distance`) therefore compared them by exact match: two ages one
  year apart counted as a full mismatch. This enters realism R (distance to the nearest same-class
  prototype) and separability S (margin d_miss - d_hit).
- Multi-level nominal codes (for example `civil`, marital status, which includes code 888) as values on a
  number line in two places that ignore the manifest types: profile compatibility A
  (`selection.anchor_raw`: fields with more than two training values used exp(-|x - class mean| / class SD))
  and the diversity repair (`selection.diversity`: Euclidean distance on values divided by the training SD).

The other three tasks are unaffected: their categorical predictors are binary.

What the error does **not** touch: the data, partitions and imputation (types do not enter them; checked
by the partition hash and an equality check in every rerun unit); CTGAN, which infers its own types from the
training data (at most ten integer values = categorical); Standard CTGAN, which is a random quota from the
pool; and the classifiers, which receive every predictor as a number for every method alike.

## 2. The correction (now the manifest default)

- SANEAMENTO, SOCIO_ECON and q6 move to `numerical` (range-scaled absolute difference in the distance;
  class mean/SD term in A, as before; scaled difference in diversity, as before).
- `nominal_rule: multilevel_categorical`: every remaining categorical field with more than two distinct
  values in the training partition is nominal. Nominal fields use P(y = 1 | level) in A (the rule binary
  fields already use) and a 0/1 mismatch in diversity:
  d(x, x') = sqrt(sum_numeric ((x - x')/sd)^2 + sum_nominal 1[x != x']).
  The rule is mechanical and label-free. It is applied per training partition, and the run records which
  fields it marked. No field is reclassified by hand after seeing data.
- The frozen types stay in the manifest (`types_frozen`) and are reproducible with
  `load_split(..., types="frozen")` or `SEPAWARE_TYPES=frozen`.
- Code paths with no nominal fields are bit-identical to the previous selector (checked on random data
  against the committed `selection.py` for geometry, A, every variant's selection, diversity and repair).
- Not changed (out of scope for item 18, reported only): survey "don't know/not applicable" codes (>= 777)
  that may remain inside numerical fields (`q8_anos`, `adultos`); the report lists any it finds.

## 3. What stays frozen

30 CTGAN epochs, three generator seeds, the fivefold partition, the methods-sized pool, the SepAware
configuration (R, S, A, epsilon-Pareto, diversity repair at 80%), the classifiers, the synthetic-only
threshold rule and every seed (identical to `run_nested.py`). The development decision (budget and variant)
is **not** re-made. The nested-CV selection rule (NESTED_CV_PROTOCOL.md) is re-applied mechanically with
smoking's corrected inner predictions; the other tasks' inner predictions are unchanged.

## 4. Primary rerun (paired)

`code/scripts/run_smoking_types.py`: smoking x all 25 nested stages (locked, dev, outer1-4 and their inner
splits) x 3 seeds = 75 units. Each unit fits CTGAN once with the `run_nested.py` seed and runs the selector
twice on the same pool, with the frozen types and the corrected types, for Standard and the six nested
candidates. Frozen differs from corrected only in the types, so the comparison is exactly paired.

`code/scripts/analyze_smoking_types.py` reports:

1. **Reproduction.** The frozen-type and Standard predictions should equal the original nested run
   cell by cell. Any mismatch is reported, not hidden.
2. **Selection change.** Jaccard overlap between frozen and corrected selected sets, and repair fractions.
3. **Contrasts** on the locked fold and pooled over the five outer folds, with the analyze_nested.py tests:
   SepAware and the nested-selected configuration vs Standard under each type set, and corrected vs frozen.
   Status vs Standard is "better" / "worse" if the group swap p < 0.05 and the 95% group-bootstrap CI excludes
   zero in that direction, else "not different". Holm within (scope, family).

## 5. Materiality rule and secondary reruns

The change is **material** if any of the following holds:

- |pooled outer minority F1 of SepAware corrected - frozen| >= 0.01;
- a status vs Standard changes (locked or pooled outer; SepAware or nested-selected);
- the nested rule picks a different configuration in any outer fold.

If material, these smoking analyses are rerun with the corrected types before the paper is updated:
selector comparison, mechanism (ablation, progressive replacement, coverage), TabPFN, augmentation, the
cut-off analysis, review Experiments 1-3, the imputation sensitivity and confirmatory Experiment B (smoking).
The scripts already read the manifest and pass the nominal fields; a runbook for them follows. If not material,
those analyses keep their frozen-type results and the paper states the discrepancy and the bound from section 4.

## 6. Reporting

Whatever the direction of the result, the paper's smoking rows in the locked and nested-CV results use the
**corrected** types (the decision in the header was made before the rerun). The frozen-type numbers, the
reproduction check and the paired difference go in an appendix table. The response to Marcos cites this
file and its commit.
