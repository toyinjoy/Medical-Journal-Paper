# Reviewer report: "Separability-Aware Curation of Synthetic Health Data"

Prepared 2026-11-24 for internal use before journal submission. Nothing here has been merged into the manuscript.

I read the paper as a reviewer at a methods-focused medical informatics journal would (JBI, AIIM, CMPB, CIBM, JMIR Med Inform), using `main.tex`, `sections/*.tex`, `tables/*.tex`, `results/ctgan_locked/*.csv`, `code/`, `experiments/PROTOCOL.md`, and the audit documents.

**Overall recommendation as written: major revision.** The design is careful: matched pools, a training-only threshold, Holm correction, and an honest limitations section. Most other submissions in this area won't match that. But three issues (C1–C3 below) would probably lead a statistically careful reviewer to reject the paper as it stands. All three can be fixed. C1 changes how the main result should be described, but it does not make the result go away.

Each item is labeled **[W]** (fix by rewriting) or **[E]** (needs an experiment or analysis). Effort: S = hours, M = days, L = weeks.

---

## Critical (likely to cause rejection if a reviewer spots them)

### C1 [W+E, S] The Standard CTGAN comparator performs at or below chance. Readers aren't told this.

I recovered the locked-test positive counts from the recall values in `results/ctgan_locked/locked_summary.csv`, since every mean recall is a multiple of 1/(9·n_pos). That gives 13/67 for COVID-19, 56/817 for kidney, 162/998 for obesity, and 104/1000 for smoking. Please check these against the real split. With those counts:

| Task | Test prevalence (= chance AUPRC) | Standard AUPRC | SepAware AUPRC | Standard bal. acc. | F1 if every case is predicted positive | Standard F1 | SepAware F1 |
|---|---|---|---|---|---|---|---|
| COVID-19 | .194 | .317 | .337 | .559 | .325 | .341 | .347 |
| Kidney | .069 | **.062** | .085 | **.471** | .128 | **.062** | **.118** |
| Obesity | .162 | **.166** | .248 | **.486** | .279 | **.199** | .311 |
| Smoking | .104 | **.105** | .235 | **.485** | .188 | **.134** | .276 |

What this shows:
- On obesity, smoking, and kidney, Standard CTGAN has AUPRC at chance and balanced accuracy below 0.5. Those classifiers carry no discriminative information.
- Standard minority-F1 falls below the "predict everyone positive" classifier on three tasks. SepAware beats that trivial classifier only on the two Vigitel tasks. It is below it on kidney and level with it on COVID-19.
- So the headline "+0.112 / +0.143 minority-F1" compares a working classifier with one that has no signal. A reviewer who computes the prevalence line (easy to do) will conclude the baseline is a strawman.

**Why the result still holds:** described honestly, the finding becomes more interesting. *30-epoch CTGAN pools carried no transferable signal when sampled at random, and curation recovered most of the real-data signal from that same pool.* The historical real-data benchmark (`tables/common_benchmark_primary.tex`) gives real-data AUPRC of about .28 for obesity and about .30 for smoking. If the locked run confirms similar values, SepAware recovers roughly 70% of the gap between chance and real-data performance on both Vigitel tasks, and Standard recovers about 0%. That is a clear, quotable result.

**Fix:**
1. [W] Add chance and trivial-classifier references to Table 2 (see `02_SUGGESTED_EDITS.md`, edit T2).
2. [E, S] Run **train-on-real, test-on-real (TRTR)** on the locked split with the same three classifiers and the same OOF-threshold policy. This takes a few hours and is the single most important addition. Then report *utility-gap recovery* = (TSTR − chance) / (TRTR − chance).
3. [W] Report the locked positive counts in Table 1. With 13 positives, one more true positive moves COVID-19 F1 by about 0.05. This explains its wide confidence interval better than any discussion paragraph can.

### C2 [W+E, S–M] The endpoint and method in the repository protocol don't match the manuscript's "frozen before lock" claim

- `experiments/PROTOCOL.md` (the only protocol in the repo) states: *confirmatory endpoint = held-out AUPRC under real-plus-synthetic augmentation; λ_sep = 1.0, λ_anchor = 0.5* (a weighted sum).
- The manuscript states: *primary endpoint = minority-F1 under TSTR; epsilon-Pareto ordering; diversity repair; frozen before locked access.*
- The git history has no locked protocol committed before the 2026-11-09 reframing commit.
- In the augmentation benchmark that the earlier protocol designated as confirmatory, SepAware CTGAN does **not** beat class weighting or random oversampling on AUPRC for any task.

A reviewer who opens the repository (the paper points readers to it) will see what looks like outcome switching: endpoint, regime, and method all changed, and the old confirmatory endpoint was negative. The lock may well have been clean. The problem is that nothing in the repository shows it.

**Fix:**
1. [E/admin] Commit the actual locked-stage protocol from the parent workspace with its original timestamp or hash. Put it at a stable path, for example `experiments/LOCKED_PROTOCOL_v1.md`, and cite the commit hash or an OSF registration in Methods. If no timestamped version exists, weaken "frozen before" to "specified before the locked partition was evaluated" and say the specification is not externally registered.
2. [W] Add a short "Protocol evolution" paragraph (edit M1). It should say that development under protocol v0.1 (augmentation, AUPRC, weighted sum) found no advantage over conventional baselines, and that this result led to the TSTR question, the Pareto selector, and minority-F1. It should also say that the locked partition was never used during any of those stages. Being open about this turns a red flag into a reasoned research path.
3. [W] Keep the negative augmentation result in the supplement (one table). Hiding it is riskier than stating it.

### C3 [E, M] The code in the repository does not implement the method in the paper

`code/src/sepaware/selection.py` implements:
- a **weighted sum** `realism + λ·separability + λ_anchor·anchor`, with no Pareto ordering;
- realism as the distance to the **nearest real record**, not to 128 sampled class prototypes;
- separability confidence from **one random forest fit in-sample** on all of the real training data, not three cross-fitted forests;
- no diversity repair, no OOF threshold policy, and no prediction-swap test (`grep -ri pareto` finds nothing in any `.py` or notebook).

`docs/PAPER_EVIDENCE_SCOPE.md` says the locked pipeline and the epoch/diagnostic analyses live in a "parent research workspace". But the Code Availability statement says the repository contains "executable pipelines … fold-level results". That statement is currently false for every number in the abstract.

**Fix:** move the locked pipeline (Pareto selector, diversity repair, threshold policy, prediction-swap/bootstrap inference, mechanism and epoch scripts) and the per-model locked predictions or metrics into this repository before submitting. Add a test that reproduces `locked_summary.csv` from the saved predictions. Until that's done, change the Code Availability wording (edit D1).

---

## Major

### M1 [W+E, S] The 30-epoch generator budget is unexplained, and the epoch study undercuts the main claim

CTGAN's default is 300 epochs. The paper's own epoch study shows that at 1,024 epochs Standard CTGAN matches SepAware on smoking TSTR (Macro-F1 difference −0.001), and that the obesity advantage narrows by 300 epochs. Combined with C1, a reviewer will read this as: *SepAware compensates for an under-trained generator.*
- [W] Give the reason for choosing 30 epochs (compute budget? development-stage evidence?) where the generator is introduced.
- [E, S] `supplement` §Mechanism says **48 retrospective locked-sensitivity cells** (4 tasks × 4 budgets × 3 seeds) already exist. Report them as a main-text table or figure showing Standard and SepAware minority-F1 and AUPRC against epochs, with TRTR as a horizontal line. If the gain shrinks with budget, present it plainly as **budget efficiency**: "curation at 30 epochs ≈ Standard at X epochs".
- [E, S] Record wall-clock time for each stage (30-epoch fit + 5× pool + scoring, versus 300 and 1,024 epochs). That is enough for a modest compute-matched statement, which the Discussion currently says is missing.

### M2 [E, M] There are no ablations, and the comparison set lacks the obvious curation baselines

Right now we can't tell whether the gain comes from Pareto ordering, from separability alone, or from the profile term. Minimum set, run on development folds and then once on the lock:
- realism-only top-k, separability-only top-k, profile-only top-k, the weighted sum (the v0.1 selector), and Pareto without diversity repair;
- **relabeling baseline:** take the Standard rows and replace their labels with predictions from the real-trained random forest. Separability's confidence term P_cf is exactly the agreement with a real-trained random forest. A sharp reviewer will say SepAware is *label-consistency filtering*, i.e. distilling the real-trained teacher into synthetic rows. If relabeling does as well, the contribution is different from what the paper claims. If it doesn't, the paper is much stronger;
- one published post-hoc filter: discriminator rejection sampling (Azadi 2019), α-precision / authenticity filtering (Alaa 2022), or learning-dynamics curation as in CLLM (Seedat 2024).

### M3 [W, S] The related work omits the closest prior art

The related-work section is 18 lines and cites 21 papers. It does not mention:
- **sample-level synthetic-data auditing and filtering:** Alaa et al. 2022 (α-precision/β-recall/authenticity, which explicitly proposes discarding low-quality samples), Kynkäänniemi 2019 and Naeem 2020 (the kNN precision/recall/coverage metrics the Results use, which need citations anyway), Azadi 2019 (DRS);
- **data-centric curation of synthetic tabular data:** Seedat 2024 (CLLM), Hansen 2023 (data-centric benchmark), Seedat 2022 (Data-IQ), van Breugel 2023 (synthetic data, real errors);
- **instance selection and boundary-aware oversampling:** the margin term d_miss − d_hit is the Relief hit/miss idea (Kira & Rendell 1992); edited nearest neighbours (Wilson 1972), Tomek links, prototype selection (García 2012), Borderline-SMOTE (Han 2005), and ADASYN (He 2008) all act on the class boundary;
- **class overlap:** Vuttipittayamongkol 2021;
- **calibration harm from imbalance correction:** van den Goorbergh 2022, JAMIA. This predicts your ECE finding and *must* be cited;
- **reporting:** TRIPOD+AI (Collins 2024).

A reviewer from the van der Schaar group or the instance-selection community will say "this has been done" unless the paper sets out the difference. The difference is real: matched-pool causal contrast, a training-only decision transfer, and failure analysis. Suggested text and a `.bib` file are in `02_SUGGESTED_EDITS.md` (R1) and `suggested_references.bib`.

### M4 [W+E, S] An anomaly in the overlap numbers needs checking

The Standard selection is a random shuffle of a 5× pool, so for any fixed SepAware selection the expected per-class overlap is 20% of rows, giving a Jaccard of about 0.11. The paper says overlap was "close to random expectation", but:
- smoking Jaccard = **0.019**;
- kidney pure-Pareto "shared **1.03%** of minority rows".

For kidney (about 214 minority quota rows), a hypergeometric draw with mean overlap of about 43 rows almost never produces about 2. These values mean SepAware *systematically avoids* the rows Standard picks. That can only happen if Standard isn't a random draw from the same scored pool. Possible causes: Standard is drawn from a different block, the overlap is computed on different identifiers, or there is a bug. **Check this before submitting**, because a bug here could also affect the main comparison. Once explained, state the random-expectation value explicitly in the text.

### M5 [W, S] ECE is misleading here. Report calibration slope and intercept.

Standard's low ECE (0.029 on obesity) comes from near-constant, uninformative predictions, not from good calibration. Following Van Calster 2019, report the calibration intercept and slope (the v0.1 protocol already exports them) and treat ECE as secondary. Also say that the worse calibration is expected after rebalancing (van den Goorbergh 2022). This is a known effect, not a defect peculiar to SepAware.

### M6 [W, S] The method can't be reproduced from the text

- The **profile compatibility A_j** "prespecified predictor profiles" are never listed. Add a supplement table giving, for each task, the fields, the direction, and the source of each profile.
- Classifier hyperparameters (LR penalty and C, RF trees and leaf size, CatBoost depth/iterations/learning rate) are missing.
- How CTGAN's conditional sampling produced the class-conditional pool (rejection sampling or conditioning) isn't stated.
- "Rare-mode coverage", "pool coverage … reached", and the k in kNN precision/recall are not defined in Methods.
- COVID-19 grouping: the manifest groups by `idhosp_pcte` (patient), but the paper says groups are feature profiles. Make the two consistent.

### M7 [W, S] Data subsampling needs a justification, and the kidney features need clinical comment

- Vigitel smoking has 21,764 records and the kidney cohort has 67,267 patients, yet each is subsampled to n = 5,000 "for computational comparability". A reviewer will ask why. The best answer is the data-scarcity setting this method targets. Better still, run [E, M] a learning curve (n = 1k, 2.5k, 5k, full) to show *where* curation helps. That is a useful finding in itself.
- The kidney mortality model has **no age or sex**. Reviewers with clinical background will flag this. Either add them if available or justify their absence and note it as a limitation.
- COVID-19 has 83 events for 33 predictors (about 2.5 events per variable). Cite Riley et al. 2020 on minimum sample size. That turns "boundary condition" into a principled explanation.

### M8 [E, S–M] Privacy: the realism score rewards closeness to real records

The paper rightly disclaims privacy. But a privacy reviewer will point out that a selector maximizing proximity to real prototypes probably *raises* disclosure risk compared with random sampling. Even if privacy stays out of scope, report distance-to-closest-record distributions and one off-the-shelf membership inference attack (for example DOMIAS, van Breugel 2023) for Standard versus SepAware. Whichever way it comes out, it is a finding, and it sets up Paper B in the proposal.

---

## Minor

1. Abstract: the kidney CI (0.013–0.107) is unadjusted and excludes zero while Holm p = .057. Say "unadjusted 95% CI" to avoid looking inconsistent.
2. Results §Selection mechanism: "Kidney showed partial selection benefit under a strong generator". "Strong generator" isn't defined, and it contradicts the 30-epoch framing.
3. The confirmation fold (fold 1) is defined, but its result is never reported. Report it, even in the supplement. It is the evidence that the candidate was frozen.
4. Report results per classifier and per seed (supplement). Nine pairs is few, so let readers see them.
5. Locked test prevalence differs from cohort prevalence (kidney 6.9% vs 5.3%; smoking 10.4% vs 12.3%). F1 depends on prevalence, so mention this.
6. Declarations: "The author remains responsible" should be plural (four authors). `supplement.tex` lists only one author.
7. The main text has no data figure. Add a paired-difference forest plot with per-pair dots and chance/TRTR lines, plus a precision–recall coverage trade-off plot. The per-pair metrics needed for the first are in the parent workspace, not this repo.
8. Vigitel survey weights are ignored. That's fine for prediction, but say so.
9. The many unused figures in `figures/` and the unused `.bib` entries (pearl2009, zheng2018, etc.) are harmless but signal leftovers. Clean them up before archiving.
10. Add a TRIPOD+AI checklist to the supplement. JBI, JAMIA, and JMIR increasingly expect one.

---

## Priority list before submission

| # | Action | Type | Effort | Blocks submission? |
|---|---|---|---|---|
| 1 | TRTR + chance references on the lock; reframe as utility-gap recovery (C1) | E+W | S | **Yes** |
| 2 | Commit the timestamped locked protocol; add a protocol-evolution paragraph (C2) | admin+W | S | **Yes** |
| 3 | Put the locked pipeline and per-model outputs in the repo, or fix the Code Availability text (C3) | E | M | **Yes** |
| 4 | Explain the Jaccard anomaly (M4) | E | S | **Yes** (possible bug) |
| 5 | Report the 48 locked epoch-sensitivity cells and wall-clock times (M1) | W | S | Strongly advised |
| 6 | Ablations + relabeling baseline + one published filter (M2) | E | M | Strongly advised |
| 7 | Related work and references (M3), calibration slope (M5), reproducibility details (M6) | W | S | Strongly advised |
| 8 | DCR + one MIA (M8); learning curve (M7) | E | M | Nice to have |
| 9 | External replication on public BRFSS (US analogue of Vigitel: obesity and smoking outcomes) | E | M | Nice to have, high value |

Item 9 deals with the paper's own main limitation, that both positive tasks share one source. BRFSS is public, has the same outcomes, and comes from a different country and survey instrument. Even one BRFSS year would be a much stronger replication than anything currently in the paper.

## Target journal

As framed, the paper fits **Journal of Biomedical Informatics** (methodology, rigorous evaluation) or **Artificial Intelligence in Medicine** best. **Computers in Biology and Medicine** and **Computer Methods and Programs in Biomedicine** are faster, broader alternatives. JMIR Medical Informatics also fits if you keep the JMIR formatting already partly prepared. JBI and AIIM reviewers will raise C1, M2, and M3, so fix those first.
