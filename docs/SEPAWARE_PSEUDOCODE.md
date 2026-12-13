# SepAware: candidate scores, ε-Pareto ordering and diversity repair, as implemented

This file answers review item 18. It describes what the code does, not what the Methods text says.
Line numbers refer to the files as they are in this checkout:

- `code/src/sepaware/selection.py` (266 lines): scores, ordering, repair
- `code/src/sepaware/generate.py` (90 lines): CTGAN pool
- `code/src/sepaware/study.py` (111 lines): split and preprocessing
- `code/scripts/run_pipeline.py` (212 lines): how one unit calls the pieces
- `code/src/sepaware/evaluation.py` (190 lines): downstream classifiers and threshold

Where the code does something unexpected, it says so plainly (marked **Note**).
Section 9 is a self-contained Python reference implementation. It was checked against
`selection.select` (`results/rebuild/audit/repair_pseudocode_check.txt`).

---

## 0. One unit

A unit is (task, split, CTGAN budget E, generator seed index s). See `run_pipeline.run_unit`, lines 60-146.

```
split  = load_split(task, stage)                          # study.py 94-111; training folds only, see section 8
seeds  = stable_seed(seed_base, task, stage, name, s[, E])   # run_pipeline 69-72
         generator and classifier seeds do not depend on E; the geometry and selection seeds do
q0, q1 = real training class counts                       # run_pipeline 73-74 (quota = real class size)
pool   = generate_pool(train, E, gseed, sizing="legacy")  # generate.py 35-84; shuffled within class
G      = compute_geometry(train, pool, ...)               # selection.py 93-124 (whole legacy pool)
Araw   = anchor_raw(train, pool, ...)                     # selection.py 127-152
scale  = SD(train[features], ddof=0), with 0 replaced by 1   # run_pipeline 81
index  = methods_prefix(pool)       # generate.py 87-90: for each class, the first 5*q_c pool rows of that class
sub    = pool[index]; G' = G[index]; A = normalize01(Araw[index])   # run_pipeline 88-90
for variant in (standard, sepaware, ...):
    chosen = select(variant, sub, labels, {0:q0, 1:q1}, G', A, scale, features, sel_seed)  # run_pipeline 95
```

The geometry (hit distance, margin, confidence) of one candidate does not depend on the other
candidates, so computing it on the legacy pool and then taking a subset gives the same values as
computing it on the methods pool. The pool-dependent transforms (U and the percentile scaling of A)
are computed **after** subsetting, on the methods-sized pool (run_pipeline 90; selection 233-237).

## 1. Candidate pool and the Standard set

```
generate_pool (generate.py 35-84):
  metadata detected from train; target and every feature with <=10 distinct integer values -> categorical  (54-59)
  CTGAN(epochs=E) fitted on train                                                                          (61-62)
  for label in (0, 1):
      rows = 5*q0 for label 0; 5*max(q1, q0-q1) for label 1 ("legacy" sizing)                              (18-32)
      raw  = sample_from_conditions(label = label, rows)     # rejection sampling inside SDV               (68-69)
      for each feature: coerce to numeric; NaN -> training median;
                        if the training values are within {0,1}: round and clip to {0,1}
                        otherwise: clip to [training min, training max]                                    (71-76)
      raw  = raw[permutation(seed = gseed + label + 17)]                                                  (77)
Standard (selection.py 245-248): ids_c = class-c positions in the methods pool, in pool order
                                 Standard_c = ids_c[:q_c]  (the first q_c rows of a random permutation, so a
                                 uniform random q_c-subset of the 5 q_c candidates)
```

## 2. Geometry: prototypes, distances, teacher forests (selection.py 93-124)

```
real = train[features]; x = pool[features]; y = train labels; cy = pool labels   (96-99)
cat  = columns listed as categorical in the manifest; num = all other columns       (100-101)
range_j = max - min of real[:, j] over training rows, for j in num; a range of 0 becomes 1   (102-103)

PROTOTYPES (105-106)
  rng = default_rng(geometry_seed)
  for label in (0, 1), in that order:
      P_label = rng.choice(training rows with y == label, size = min(128, n_label), replace = False)
  # uniform random training records. No clustering, no medoids. COVID-19 positives (70 < 128): all 70.

BLOCK DISTANCE d(a, b) (61-79)
  numerical block   = mean over j in num of min(|a_j - b_j| / range_j, 1)
  categorical block = mean over j in cat of 1[a_j != b_j]   # exact equality, whatever the number of levels
  d = mean of the blocks that exist (2 blocks -> equal weight; kidney has no categorical block)

HIT / MISS (107-114)   for every candidate i, in batches of 512:
  d0_i = min over p in P_0 of d(x_i, real_p);  d1_i likewise
  hit_i = d_{cy_i},  miss_i = d_{1-cy_i},  margin_i = miss_i - hit_i

TEACHER CONFIDENCE (117-123)
  folds = StratifiedGroupKFold(3, shuffle = True, random_state = geometry_seed) over the real training rows,
          grouped by exact feature profile (train_groups)
  for fold f = 0, 1, 2:
      forest_f = RandomForest(100 trees, min_samples_leaf = 3, class_weight = "balanced", seed = geometry_seed + f + 1)
                 fitted on the 2/3 of training rows outside fold f
  p_i = mean over the 3 forests of P(y = 1 | x_i)
  confidence_i = p_i if cy_i == 1 else 1 - p_i
```

**Note (nominal predictors with more than two levels).** The distance uses one mismatch indicator per
categorical column, however many levels it has. There is no one-hot encoding. Integer codes are never
treated as ordered in this block. The docstring at lines 65-66 says high-cardinality numeric-looking
fields "are listed as numerical in the manifest". That is **not true for smoking**. `SANEAMENTO` and
`SOCIO_ECON` are continuous indices with 1,169 and 2,191 distinct training values, and `q6` (age,
79 values) is also listed as categorical. For these columns the categorical term is almost always 1.
It adds a near-constant offset and carries almost no information. Obesity has six 3-level nominal
fields, and smoking has `civil` (6 levels, including the code 888), `q35` (4), `freq` (5), `af`,
`cruadia` and `cozidadi_cozidadia` (3) and `sofrutad_sofrutadia` (4). Kidney has no categorical fields.

**Note (cross-fitting).** The three forests come from a 3-fold split of the *real* training rows. The
held-out third of each fold is never used. Candidates are not part of any forest's training data,
so all three forests predict every candidate.

## 3. Profile compatibility A (selection.py 127-152, 45-51)

```
for each anchor field a (manifest "anchors"):
    if train[a] has <= 2 distinct non-missing values:                       (136)
        P(v) = mean of y over training rows with a == v                     (137)
        p_i  = P(pool_i[a]); a value not seen in training -> 0.5            (138)
        term_i = p_i if cy_i == 1 else 1 - p_i                              (139)
    else:                                                                   (140-151)
        for label in (0, 1): mean_label, sd_label = mean and SD (pandas, ddof = 1) of train[a] among class-label rows
        term_i = exp(-|pool_i[a] - mean_{cy_i}| / sd_{cy_i})
                 = 0.5 if the class is absent, or sd is 0, NaN or infinite
Araw_i = mean over anchors of term_i (equal weights)   (no anchors -> 0.5 for everyone)
A = normalize01(Araw over the methods pool, BOTH classes together):          (run_pipeline 90)
    lo, hi = nanpercentile(Araw, [1, 99])      # numpy default linear interpolation
    A_i = clip((Araw_i - lo) / (hi - lo), 0, 1);  if hi <= lo or not finite: A_i = 0.5 for all
```

**Note.** A nominal anchor with more than two levels goes to the `else` branch. Its integer codes are
then treated as numbers (distance to the class mean in SD units). Examples are obesity `exfuma`,
`inativo`, `ativo_livre`, `doces5`, `lanche_7` and `gordura`, and smoking `civil`, `q35`, `freq`, `af`
and others. For smoking `civil`, the code 888 is treated as a large number. A is **not** U-transformed.
Its percentile scaling uses the whole methods pool (both classes), whereas R and S are computed within
each class.

## 4. U transformation and the three objectives (selection.py 33-42, 233-237)

```
U(v_1..v_m):                       # v = values of ONE quantity for the m candidates of ONE class in the methods pool
    c = median(v)
    s = 1.4826 * median(|v - c|)                                    # scaled MAD
    if s < 1e-12: s = (quantile(v, .75) - quantile(v, .25)) / 1.349 # IQR fallback (numpy linear quantiles)
    if s < 1e-12: return 0.5 for every candidate                    # constant: the quantity has no effect
    return (clip((v - c) / s, -3, 3) + 3) / 6                       # in [0, 1]
```

The values that enter U are computed within the class-c candidates of the methods-sized pool, for one unit:

| objective | definition (class_objectives, 233-237) |
|---|---|
| R (realism) | 1 − U(hit distance) |
| S (separability) | 0.5·U(margin) + 0.5·U(confidence) |
| A (profile compatibility) | normalize01(Araw), computed over the whole methods pool, not U |

There is no fallback to the standard deviation or the range in U, only MAD, then IQR, then the
constant 0.5. In the 12 locked 30-epoch units neither the MAD nor the IQR was ever zero for hit
distance, margin or confidence (`repair_locked_e30_units.csv`, columns `*_mad_zero`). Clipping at ±3
robust SDs affects a few percent of candidates; the same file gives the fractions.

## 5. ε-Pareto ordering (selection.py 157-173)

```
k = number of objectives (sepaware: (R, S, A) in that order)
cell_i,j = min(int(o_i,j * 100), 99)      # truncation; o = 1.0 goes into cell 99 (top cell = [0.99, 1.00])
occupied[c] = 1 if at least one class-c candidate lies in cell c (a cell counts once however many candidates it holds)
D(cell) = #{occupied cells c' != cell : c'_j >= cell_j for every j}     # computed by reverse cumulative sums - 1
order  = lexsort, ascending in D, then descending R, then descending S, then descending A,
         then candidate position (np.lexsort is stable)
```

- **Count and its direction.** D counts the *occupied grid cells* (not candidates) that weakly dominate
  the candidate's cell, excluding the cell itself. For c' ≠ c, "c'_j ≥ c_j for all j" means c' is
  better in at least one objective, so each such cell Pareto-dominates c at grid resolution. The
  ranking is **ascending**: D = 0 (non-dominated cells) first. This is a dominance count, as in
  Fonseca and Fleming's ranking. It is not non-dominated sorting into successive fronts.
  `audit_repair.check_dominator_implementation` and the per-unit column
  `order_matches_bruteforce_dominators` confirm that the cumulative-sum code equals a brute-force count.
- **Rounding at grid boundaries.** `int()` truncates. A value exactly on a boundary k/100 belongs to
  cell k, but floating-point products can fall just below the integer (for example 0.29 × 100 =
  28.999…, which goes to cell 28). In the locked 30-epoch units, objective values within 1e-9 of a
  boundary come almost entirely from clipped U values (exactly 0 or 1) and from A = 0 or 1. The count
  of values that truncation actually moved down a cell is in `n_values_truncated_below_boundary`.
- **Ties.** Inside a D level, candidates are ordered by R, then S, then A (all descending). Exact ties
  on all four keys keep their pool order. Pool order is the Standard order, so a fully tied candidate
  that is also in Standard comes first. Full-key ties at the quota boundary did not occur in the
  locked 30-epoch units (`full_key_tie_at_quota_boundary`).
- The 1/100 grid is the ε of the "ε-Pareto" name. No ε-dominance archive is kept.
- Other orderings: `weighted_rsa` uses a stable argsort of −(R + S + 0.5A) (262). `*_only` uses a
  stable argsort of −objective (264).

## 6. Diversity and diversity repair (selection.py 176-213)

```
diversity(ids, seed):                                     # 176-182
    if |ids| < 2: return 0
    sample = default_rng(seed).choice(ids, min(512, |ids|), replace = False)
    return mean pairwise Euclidean distance of pool[sample, features] / scale   (scale = training SD, ddof 0, 0 -> 1)

repair(order_ids, standard, q, seed = selection_seed + label, enabled):      # 195-213, run separately per class
    pure      = order_ids[:q]                             # top q of the Pareto order
    reference = diversity(standard, seed)
    chosen, fraction = pure, 0
    if enabled:
        for mix in (0, 0.25, 0.5, 0.75, 1):
            r       = int(round(q * mix))                 # Python round: halves go to the even integer
            kept    = pure[: q - r]                       # keep the best-ranked q - r; the r lowest-ranked are dropped
            fill    = [Standard rows not in kept, in Standard order][: r]
            attempt = kept + fill
            if reference == 0 or diversity(attempt, seed) / reference >= 0.8:
                chosen, fraction = attempt, mix; break
    return chosen
```

- **Replacement order.** Pareto-selected rows are removed from the bottom of the ranking. Replacement
  rows are taken in Standard order (pool order), skipping rows already kept. The step sizes are 0, 25,
  50, 75 and 100% of q, with half-to-even rounding: q = 70 gives r = 18 at 25% and r = 52 at 75%.
- **Distinct IDs.** `kept` is a prefix of a permutation, so it has no repeats. `fill` excludes `kept`
  and is a subset of Standard, so it has no repeats either. Every attempt therefore has exactly q
  distinct candidate IDs. Standard has q rows, so at least r of them are always outside `kept`, and
  the `RuntimeError` at line 208 can never fire. Distinct IDs do not exclude identical feature
  profiles. CTGAN can emit duplicate rows, and the audit reports them (`exact_dup_rows_*`).
- **When overlap limits 100% replacement.** It never does. At mix = 1, `kept` is empty, so
  `attempt = standard[:q]`, the Standard set in its own order. Its diversity is computed on the same
  seeded sample as the reference, so the ratio is exactly 1 and the step always passes. If no earlier
  step passes, repair therefore returns exactly the Standard set. At intermediate steps, overlap has a
  different effect: some `fill` rows can be the same rows just dropped from the tail of `pure` (both
  sets overlap Standard). The number of rows that actually change can then be smaller than r. The
  audit reports `changed_vs_pure` against `replaced_nominal` (`repair_locked_e30_steps.csv`).
- **Diversity is estimated.** When q > 512, diversity uses one seeded subsample of 512 rows. This
  applies to every majority class except COVID-19's, and to the obesity minority class (689). Smoking
  minority has q = 512 exactly, so the whole set is used. The same seed is used for the reference and
  for every attempt, so the ratio compares samples drawn at the same positions.
- **Units of diversity.** Nominal codes enter the Euclidean distance as numbers divided by their
  training SD (for example smoking `civil`, with codes up to 888).
- `sepaware_no_repair` returns `pure`. `pareto_rs` uses (R, S) with repair. The other ablations have no
  repair (VARIANTS, 218-227).

## 7. Downstream training and threshold (evaluation.py 73-137)

On the selected synthetic rows only: grouped 3-fold OOF predictions (StratifiedGroupKFold on exact
synthetic feature profiles). The threshold maximizes OOF minority F1 over the 1st-99th percentiles of
the OOF probabilities plus 0.5. A threshold is eligible only if the predicted-positive rate is within
[0.5, 2] × the training prevalence. Ties are broken by balanced accuracy, then by distance to 0.5. If
no threshold is eligible, 0.5 is used. The model is refitted on all selected rows and the real test
fold is scored once.

## 8. Every fitted quantity and where its data come from

All of the following use only the training partition of the split being analysed (locked: folds 1-4;
nested: the stage's training folds via `study.stage_folds`), or the synthetic pool generated from it.
Nothing in `selection.py`, `generate.py` or the threshold code receives the test frame. `run_pipeline`
passes `test` only to `fit_with_training_threshold`, where it is scored after the threshold has been
fixed.

| quantity | code | data |
|---|---|---|
| missing-value medians | study.py 71-74 | `train` (applied to test) |
| CTGAN metadata, categorical detection | generate.py 54-59 | `train` |
| CTGAN weights | generate.py 61-62 | `train` |
| post-sampling fill, rounding, clipping | generate.py 72-76 | `train` median, value set, min, max |
| distance ranges | selection.py 102-103 | `train` |
| prototypes | selection.py 105-106 | `train` rows |
| teacher forests and their folds | selection.py 118-122 | `train` rows and `train_groups` |
| anchor probabilities, class means and SDs | selection.py 136-151 | `train` |
| U medians, MADs, IQRs | selection.py 33-42 via 235-236 | synthetic candidates of one class in the methods pool |
| A percentiles (1st, 99th) | selection.py 45-51 via run_pipeline 90 | synthetic methods pool, both classes |
| diversity scale | run_pipeline.py 81 | `train` SD |
| Standard permutation, pool prefix | generate.py 77, 87-90 | seeds only |
| classifier, OOF threshold | evaluation.py 114-131 | selected synthetic rows |

Not fitted, but computed on the full data set before splitting: the exact-profile group hash
(`study.py 106`, a deterministic per-row hash), the stratified group partition itself
(`study.py 57-64`), the stratified analytic sample for Vigitel (`data.py 61-66`), and the kidney
landmark features. Kidney features are built from each patient's own events (`data.py 14-41`), with
no cross-patient statistics. None of these uses outcome information from test records to fit
anything that is applied to them.

## 9. Runnable reference implementation

This is a self-contained re-statement (numpy, pandas, scipy, scikit-learn). Running
`python docs/SEPAWARE_PSEUDOCODE.md` does not work. Extract the block instead, or see the check in
`results/rebuild/audit/repair_pseudocode_check.txt`, which runs it against `selection.select` on 20
random data sets and on one regenerated locked unit.

```python
import numpy as np, pandas as pd
from scipy.spatial.distance import pdist
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

def U(v):
    v = np.asarray(v, float); c = np.median(v); s = 1.4826 * np.median(np.abs(v - c))
    if s < 1e-12: s = (np.quantile(v, .75) - np.quantile(v, .25)) / 1.349
    if s < 1e-12: return np.full(len(v), .5)
    return (np.clip((v - c) / s, -3, 3) + 3) / 6

def pct01(v):
    lo, hi = np.nanpercentile(v, [1, 99])
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo: return np.full(len(v), .5)
    return np.clip((v - lo) / (hi - lo), 0, 1)

def dist(X, P, num, cat, rng_):
    parts = []
    if num: parts.append(sum(np.minimum(np.abs(X[:, j, None] - P[None, :, j]) / r, 1) for j, r in zip(num, rng_)) / len(num))
    if cat: parts.append(sum((X[:, j, None] != P[None, :, j]).astype(float) for j in cat) / len(cat))
    return sum(parts) / len(parts)

def geometry(train, pool, F, C, t, seed, groups):
    R, X = train[F].to_numpy(float), pool[F].to_numpy(float); y, cy = train[t].to_numpy(int), pool[t].to_numpy(int)
    cat = [F.index(c) for c in C]; num = [i for i in range(len(F)) if i not in cat]
    ranges = np.ptp(R[:, num], 0) if num else np.empty(0); ranges = np.where(ranges > 0, ranges, 1)
    g = np.random.default_rng(seed)
    P = {l: g.choice(np.flatnonzero(y == l), min(128, int((y == l).sum())), replace=False) for l in (0, 1)}
    d = {l: dist(X, R[P[l]], num, cat, ranges).min(1) for l in (0, 1)}
    hit = np.where(cy == 0, d[0], d[1]); miss = np.where(cy == 0, d[1], d[0])
    p = np.zeros(len(X))
    for f, (tr, _) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(R, y, groups)):
        p += RandomForestClassifier(100, min_samples_leaf=3, class_weight="balanced", random_state=seed + f + 1,
                                    n_jobs=1).fit(R[tr], y[tr]).predict_proba(X)[:, 1] / 3
    return hit, miss - hit, np.where(cy == 1, p, 1 - p)

def anchor(train, pool, t, anchors):
    y = pool[t].to_numpy(int); terms = []
    for a in anchors:
        if train[a].dropna().nunique() <= 2:
            p = pool[a].map(train.groupby(a)[t].mean().to_dict()).fillna(.5).to_numpy(float)
            terms.append(np.where(y == 1, p, 1 - p))
        else:
            st = train.groupby(t)[a].agg(["mean", "std"]); v = pool[a].to_numpy(float); s = np.full(len(pool), .5)
            for l in (0, 1):
                if l in st.index and np.isfinite(st.loc[l, "mean"]) and np.isfinite(st.loc[l, "std"]) and st.loc[l, "std"] > 0:
                    s[y == l] = np.exp(-np.abs(v[y == l] - st.loc[l, "mean"]) / st.loc[l, "std"])
            terms.append(s)
    return np.mean(terms, 0) if terms else np.full(len(pool), .5)

def pareto(*obj):
    k = len(obj); cells = np.stack([np.minimum((np.asarray(o) * 100).astype(int), 99) for o in obj], 1)
    occ = np.unique(cells, axis=0)
    D = np.array([np.sum(np.all(occ >= c, 1)) - 1 for c in cells])          # brute-force dominator count
    return np.lexsort(tuple(-np.asarray(o) for o in reversed(obj)) + (D,))

def div(pool, ids, F, scale, seed):
    if len(ids) < 2: return 0.0
    s = np.random.default_rng(seed).choice(ids, min(512, len(ids)), replace=False)
    return float(np.mean(pdist(pool.iloc[s][F].to_numpy() / scale)))

def sepaware(train, pool, F, C, anchors, t, quotas, geo_seed, sel_seed, groups, repair=True):
    """pool = the methods-sized pool, already shuffled within class. Returns {label: selected pool positions}."""
    hit, margin, conf = geometry(train, pool, F, C, t, geo_seed, groups)
    A = pct01(anchor(train, pool, t, anchors)); scale = train[F].std(ddof=0).replace(0, 1).to_numpy()
    labels = pool[t].to_numpy(int); out = {}
    for c, q in quotas.items():
        ids = np.flatnonzero(labels == c); std = ids[:q]
        Rr, Ss, Aa = 1 - U(hit[ids]), .5 * U(margin[ids]) + .5 * U(conf[ids]), A[ids]
        pure = ids[pareto(Rr, Ss, Aa)][:q]; ref = div(pool, std, F, scale, sel_seed + c); out[c] = pure
        for mix in ((0, .25, .5, .75, 1) if repair else ()):
            r = int(round(q * mix)); kept = pure[:q - r]
            att = np.concatenate([kept, std[~np.isin(std, kept)][:r]])
            if ref == 0 or div(pool, att, F, scale, sel_seed + c) / ref >= .8:
                out[c] = att; break
    return out
```
