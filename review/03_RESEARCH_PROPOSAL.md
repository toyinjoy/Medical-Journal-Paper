# Way forward: synthetic-data curation as an optimization problem

A proposed research programme for one more journal paper and several conference papers, plus software other people can use. Prepared 2026-11-24.

---

## 1. Where you are, and what is actually novel

Under the current paper's specific numbers there is one idea nobody owns yet:

> **Curation is its own layer of the synthetic-data pipeline.** For a fixed generator and pool, *which rows you keep* can turn a training set with no signal into a useful one.

Your paper shows this happens. It also shows, honestly, the three ways the current selector fails:

1. **Coverage loss.** Every task loses kNN recall and rare modes. Kidney drops high-EPO trajectories that the pool contained (0.816 → 0.558).
2. **Calibration loss.** ECE gets worse everywhere.
3. **No guarantees.** The Pareto heuristic gives no assurance about what it keeps or drops. It is also unclear what it leaks, since it rewards being close to real records.

Each failure can become a paper. You stop doing "SepAware v2 with more datasets", which is the direction you're tired of, and **define the curation problem formally**, solve it with algorithms that come with guarantees, and release a tool.

### About NP-complete problems

You're right to want an algorithms angle, but I'd advise **against** a move to general NP-complete or combinatorial-algorithms research. You would compete with pure theory groups, far from your expertise and from medical journals. The better move is to **bring combinatorial optimization into your own domain, where nobody has done it yet.** Synthetic-data curation is a subset-selection problem, and subset selection is classic NP-hard territory: maximum coverage, k-center, facility location. That gives you:
- a **hardness result** (short and rigorous, which reviewers like);
- **algorithms with provable approximation ratios**, and an **exact polynomial-time special case**;
- a health application you already know well.

As far as I know, no one has framed synthetic-data curation this way. The closest work is CLLM, DRS, and α-precision filtering, and all of those are heuristic filters. **Do your own literature check before you claim novelty.** Search "synthetic data subset selection submodular", "coreset synthetic data", and "facility location data selection generative".

---

## 2. The programme: one library, four papers

```
                        ┌──────────────────────────────────────────┐
                        │  Open-source library  (Paper E: JOSS)    │
                        │  generator-agnostic curation + audit     │
                        └──────────────────────────────────────────┘
   GENERATE                     CURATE                      DECIDE          SAFETY
 Paper C (journal)          Paper A (conference)       Paper D (short)   Paper B (conf/journal)
 "Will curation help?"      Coverage-guaranteed        Calibration       "Curation leaks" +
 curability index +         curation: NP-hardness,     without real      differentially private
 large benchmark            greedy (1-1/e), exact       labels            curation
                            matching special case
```

This also gives your thesis a structure: Generate–Curate–Decide becomes the chapter outline, and the current journal paper is Chapter 1.

---

## 3. Paper A (conference, first priority): coverage-guaranteed curation

**Working title:** *Selecting synthetic health records with guarantees: curation as constrained submodular maximization*

### Problem

For class c, let R_c be the real training records, C_c the candidate pool, and k_c the quota. Choose S_c ⊆ C_c with |S_c| = k_c to maximize

```
F(S_c) =  Σ_{r ∈ R_c} max_{s ∈ S_c} sim(r, s)      ← coverage (facility location: every real record "served")
        + λ · Σ_{s ∈ S_c} sep(s)                    ← separability (your existing score; modular)
subject to  dist(s, R) ≥ δ  for all s ∈ S_c          ← privacy floor (no near-copies)
```

### Results to prove (all standard techniques, so low risk)

1. **Hardness.** With λ = 0 and a threshold similarity sim = 1[d(r,s) ≤ ρ], F is Maximum k-Coverage. So coverage-aware curation is NP-hard, and no polynomial algorithm beats (1 − 1/e) unless P = NP (Feige 1998). The reduction is a few lines.
2. **Approximation.** Facility location is monotone submodular, a non-negative modular term keeps it so, and the privacy floor just removes candidates. The constraint splits by class into cardinality constraints, so per-class (lazy) greedy achieves **(1 − 1/e)·OPT** overall (Nemhauser–Wolsey–Fisher 1978). Lazy or stochastic greedy runs in seconds at your pool sizes.
3. **Exact polynomial special case.** When k_c = t·|R_c| (each real record gets t synthetic proxies), selecting S to minimize Σ cost(r, s) − λ·sep(s) is a **min-cost b-matching / min-cost flow** problem, solved exactly in polynomial time on a sparse kNN graph. It guarantees **100% coverage of real records by construction**, and it is a discrete optimal-transport curator. The privacy floor deletes edges.
4. Your **Pareto SepAware is the λ-only, no-coverage corner** of this family. That links the papers cleanly.

### Hypotheses

- H-A1: on Vigitel, coverage-guaranteed curation keeps ≥ 80% of SepAware's minority-F1/AUPRC gain while bringing kNN recall back to at least Standard levels.
- H-A2: on kidney, matching keeps the high-count trajectories the pool contained and moves minority-F1 above the trivial classifier, which SepAware did not do.
- H-A3: less support narrowing means a smaller calibration penalty (ECE, calibration slope).

### Experiments

- **Datasets:** your 4 tasks, plus public ones so others can reproduce. **BRFSS** (US analogue of Vigitel: obesity, smoking, diabetes), **NHANES**, **UCI Diabetes 130-US hospitals** (readmission), and **MIMIC-IV or eICU** mortality if you can get credentialed access.
- **Generators:** CTGAN, TVAE, TabDDPM, plus one fast non-neural option (Adversarial Random Forests or a Gaussian copula). Showing the result holds across generators is now a selling point, not a distraction.
- **Curators:** random (Standard), SepAware-Pareto, DRS, α-precision filter, CLLM-style training-dynamics filter, **ours-greedy**, **ours-matching**.
- **Metrics:** TSTR versus TRTR (gap recovery), coverage, calibration slope, DCR/MIA, runtime, and the *achieved approximation certificate* (greedy gives an online upper bound on OPT, so you can report "within X% of optimal").

**Venues** (check the current CFPs; deadlines move): CHIL, ML4H (NeurIPS workshop with proceedings), AMIA Annual Symposium, KDD Applied Data Science, ECML-PKDD Applied Data Science, IEEE ICHI/BIBM. For the stronger theory version, AISTATS.

**Effort:** about 8–10 weeks. Most of the infrastructure (splits, generators, TSTR, threshold policy) already exists in this repo.

---

## 4. Paper B (conference or journal): "Curation leaks", plus private curation

**Working title:** *Post-processing is not free: privacy risk and differentially private curation of synthetic health data*

### Core idea, which is new and easy to state

Differential privacy's **post-processing immunity** guarantees that anything computed from DP synthetic data stays DP, *unless the computation reads the real data again*. Every curator, yours included (realism = distance to real prototypes; separability = a classifier trained on real records), reads the real data. So:
1. **Curating a DP synthetic pool silently breaks its DP guarantee.** As far as I know, this hasn't been stated plainly for synthetic-data selection. Verify that with a literature search.
2. For non-DP generators, curation probably **raises** membership-inference risk relative to random sampling, because it favours records near real ones.

### Method: privatize the scorer, not the selection

Compute the scoring ingredients once, with DP: DP prototypes (DP k-means centroids per class) and a DP classifier (DP-SGD logistic regression or a DP random forest), spending ε_score. Selection then uses only those DP outputs, so it is **post-processing again**, and the total cost is ε_gen + ε_score. It's simple, it's correct, and anyone can use it.

### Experiments

- Attacks: DOMIAS (van Breugel 2023), distance-to-closest-record, and attribute inference. Compare Standard, SepAware, and Paper A curators, with and without a DP scorer.
- Plot the utility–privacy trade-off across ε, using DP generators (DP-CTGAN, AIM/PrivBayes-style marginal methods).

**Venues:** PETS, IEEE SaTML, the AMIA privacy track. Expanded with the benchmark, this could also be your **second journal paper** (JAMIA or JBI), since privacy plus utility is exactly what those journals' readers care about.

---

## 5. Paper C (journal 2): "Will curation help?" A curability index and benchmark

Your paper found boundary conditions by hand: COVID has too little information, kidney has sparse counts, and Vigitel has an adequate pool. Paper C turns that into a **predictive, reusable decision tool.**

- **Benchmark:** about 20 public health tabular tasks × 4–5 generators × 3 budgets × pool multipliers {2, 5, 10, 20} × curators.
- **Pre-curation diagnostics (computable before training downstream models):** pool coverage, class-overlap and complexity measures (Lorena et al. 2019, ACM CSUR), events per variable, generator budget, and the duplication rate.
- **Model:** predict curation gain from the diagnostics, validated leave-one-dataset-out.
- **Output:** a **curability index** in the library that tells a data custodian whether to *curate, regenerate (train longer or switch generator), or not use synthetic data for this task*, before spending compute.
- Your **pool-size** and **training-budget** curves answer the compute-matched question the current Discussion leaves open.

**Venues:** Journal of Biomedical Informatics, JAMIA, Artificial Intelligence in Medicine, or the NeurIPS Datasets & Benchmarks track / DMLR if you lean more towards ML.

---

## 6. Paper D (short, lower priority): fixing the Decide stage

Calibration failed, and thresholds shifted from 0.5 to between 0.09 and 0.31. The question: can a custodian release **only summary statistics** (prevalence, a few DP marginals) that let an analyst recalibrate a synthetic-trained model, without real labels? Candidates are label-shift EM (Saerens et al. 2002), prevalence-matched thresholds, and calibration on generator-labelled pool samples. This is riskier and might be negative, which is fine for MIE, MEDINFO, AIME, or as a section in Paper C.

---

## 7. Paper E (software journal): the library

Release the curators as a pip package that works on **any** generator's output (SDV, synthcity, or a plain DataFrame) and submit it to the **Journal of Open Source Software (JOSS)**. JOSS is peer-reviewed, indexed, quick, and is the "something other people can use" you asked for.

Sketch of the API:
```python
from curate import Curator, objectives as O, solvers as S

cur = Curator(
    objectives=[O.Coverage(k=5), O.Separability(cv=3)],
    constraints=[O.PrivacyFloor(dcr_quantile=0.05)],
    solver=S.LazyGreedy(),            # or S.MinCostMatching(), S.Pareto() (= SepAware)
)
cur.fit(real_train, target="y")       # runs inside the trusted environment
synthetic = cur.select(pool, quotas="match_real")
cur.report()                          # coverage, overlap, DCR, approximation certificate, curability index
```
Build it as you go through Paper A, not afterwards.

---

## 8. Suggested timeline (adjust to real deadlines)

| When | Work | Output |
|---|---|---|
| Dec 2026 – Jan 2027 | Close the current paper's blocking gaps (TRTR, protocol, code, Jaccard check, ablations) | **Journal 1 submitted** |
| Jan – Mar 2027 | Paper A theory + library core + experiments on 4 tasks + BRFSS/NHANES | Conference submission (CHIL / KDD-ADS / AMIA) |
| Mar – Jun 2027 | Paper B attacks + DP scorer | Conference submission (PETS / SaTML / AMIA) |
| Jun – Jul 2027 | Library hardening, docs, tests | **JOSS submission** |
| Jun – Dec 2027 | Paper C benchmark + curability index (reuses A/B infrastructure) | **Journal 2 submission** |
| Any time | Paper D if results are positive | Short paper |

That comes to two journal papers (plus JOSS) and two or three conference papers, all built on one code base. Each paper's experiments feed the next.

---

## 9. Experiments you could start this week

These help both the current paper and Paper A:
1. **TRTR on the locked split.** You need it for the paper, and it becomes the reference for every later paper.
2. **Pool-multiplier sweep (2×, 5×, 10×, 20×)** on development folds for the Vigitel tasks. If gains grow with pool size, curation really is a selection problem, which is Paper A's premise.
3. **A facility-location greedy prototype**, about 50 lines with `apricot-select` or plain numpy, compared with SepAware on one Vigitel task's coverage and minority-F1. If H-A1 holds on that one task, Paper A is viable.
4. **BRFSS download and harmonization** of obesity and smoking. This serves as external replication for the current paper and as a public dataset for every future one.

## 10. Alternative, if you really want "NP-complete in medicine"

There are classic NP-hard healthcare problems: **kidney paired-donation exchange** (cycle packing; NP-hard for cycle cap ≥ 3, Abraham, Blum & Sandholm 2007), operating-room scheduling, and nurse rostering. They are well established in operations research and market design and don't build on anything you have, so I'd treat them as a separate career direction, not the next step. The curation programme above gives you the algorithmic depth while keeping your data, code, and expertise.
