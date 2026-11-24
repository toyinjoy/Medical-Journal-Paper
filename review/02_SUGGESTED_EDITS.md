# Suggested manuscript edits (not merged)

Each edit gives the file, the **current** text (copied exactly, so it can be found and replaced), and the **proposed** text. Edits marked ⚠ include placeholders like `[TRTR=…]` that need numbers from a new run. Don't merge those until the run is done. Edits not marked ⚠ can be merged now.

New references are in `review/suggested_references.bib`. **Check every entry against the publisher page before adding it to `references.bib`.** I wrote them from memory of well-known papers, but volume and page numbers can be wrong.

---

## A. Abstract

### A1 ⚠ Results paragraph: add chance and real-data references (C1)

File: `main.tex`

Current:
```latex
\textbf{Results:} Locked minority-F1 differences were 0.006 for COVID-19 (95\% CI $-0.121$ to 0.131; Holm $p=.925$), 0.056 for kidney mortality (0.013 to 0.107; $p=.057$), 0.112 for Vigitel obesity (0.074 to 0.150; $p<.001$), and 0.143 for Vigitel smoking (0.096 to 0.190; $p<.001$).
```
Proposed:
```latex
\textbf{Results:} Randomly sampled 30-epoch CTGAN training sets transferred little or no discriminative signal: Standard AUPRC was within 0.01 of test prevalence for Vigitel obesity, smoking, and kidney mortality. Locked minority-F1 differences (\sepa{} minus Standard) were 0.006 for COVID-19 (95\% CI $-0.121$ to 0.131; Holm $p=.925$), 0.056 for kidney mortality (unadjusted 95\% CI 0.013 to 0.107; Holm $p=.057$), 0.112 for Vigitel obesity (0.074 to 0.150; $p<.001$), and 0.143 for Vigitel smoking (0.096 to 0.190; $p<.001$). On the Vigitel tasks, curation recovered [X]\% and [Y]\% of the AUPRC gap between chance and train-on-real performance, versus [x]\% and [y]\% for Standard sampling.
```
If you don't run TRTR, drop the last sentence and keep the first. That sentence is supported by the existing CSV.

### A2 Conclusions: name the budget dependence (M1)

Current:
```latex
\textbf{Conclusions:} Post-generation curation can recover decision-useful minority prototypes when the candidate pool contains adequate class-conditional structure, but it is not a universal improvement and does not produce calibrated risk estimates.
```
Proposed:
```latex
\textbf{Conclusions:} Post-generation curation can recover decision-useful minority prototypes from a low-budget candidate pool that contains adequate class-conditional structure, but it is not a universal improvement, its advantage narrows as the generator is trained longer, and it does not produce calibrated risk estimates.
```

---

## M. Methods

### M1 Protocol evolution paragraph (C2), placed right after the first paragraph of §Study design

File: `sections/03_methods.tex`, after the sentence ending `…only row curation differed. Figure~\ref{fig:gcd} shows the conceptual and experimental separation.`

Insert:
```latex
The locked design followed two development stages that are reported for transparency but do not contribute confirmatory evidence. An initial protocol (v0.1) evaluated a weighted-sum selector under real-plus-synthetic augmentation with AUPRC as the endpoint; on development folds it did not outperform class weighting or random oversampling (Supplementary Table~S1). This negative result redirected the question from augmentation to synthetic-only training, where the curation contrast is not masked by the real records, and motivated replacing the tuned weighted sum with weight-free Pareto ordering. Minority-F1 at a training-derived threshold was then chosen as the primary endpoint because the intended use is minority-case detection. The locked partition was not used in either stage. The locked protocol is archived at [commit hash / OSF DOI].
```
⚠ Replace the bracket with the real commit hash or DOI. If none exists, use "is provided as Supplementary File X" and weaken "frozen" elsewhere to "specified before evaluation of the locked partition".

### M2 ⚠ Justify 30 epochs (M1)

Current:
```latex
For each task, three independently seeded CTGAN models were trained for 30 epochs on the real training partition.
```
Proposed:
```latex
For each task, three independently seeded CTGAN models were trained for 30 epochs on the real training partition. This deliberately low budget, below the library default of 300, was fixed during development because [reason: e.g., it represents a compute-constrained custodian / development runs showed …]; generator-budget sensitivity is examined separately (Section~\ref{sec:budget}).
```
(Also add `\label{sec:budget}` to the Results subsection "Generator-budget sensitivity".)

### M3 TRTR reference (C1), at the end of §Decide

Insert after `…The learned threshold is not a clinically validated decision threshold.`:
```latex
Two reference points contextualize synthetic-only performance. The chance reference is AUPRC equal to locked-test prevalence and the minority-F1 of predicting every record positive, $2\pi/(1+\pi)$ for prevalence $\pi$. The train-on-real (TRTR) reference applies the same classifiers and the same out-of-fold threshold policy to the real training partition. Utility-gap recovery is defined as $(\mathrm{TSTR}-\mathrm{chance})/(\mathrm{TRTR}-\mathrm{chance})$.
```
(Mark TRTR ⚠ until it has been run. The chance reference can be merged now.)

### M4 Define the coverage metrics (M6), at the end of §Mechanism and robustness analyses

Insert:
```latex
Local precision and recall followed the $k$-nearest-neighbor manifold estimators of Kynkäänniemi et al. \citep{kynkaanniemi2019} with $k=[k]$ computed within the positive class: precision is the fraction of selected synthetic positives falling inside the $k$-NN ball of at least one real positive, and recall the fraction of real positives inside the ball of at least one selected synthetic positive. Pool coverage applies the same recall definition to the full candidate pool. Rare-mode coverage is recall restricted to real positives in [definition, e.g., the lowest-density decile of the positive class].
```

### M5 Reproducibility details (M6)

Add one sentence each, or a supplement table:
- classifier hyperparameters;
- the CTGAN conditional-sampling mechanism (`sample_from_conditions` / rejection sampling);
- the exact profile-compatibility fields for each task (new Supplementary Table S2);
- COVID-19 grouping: patient identifier (`idhosp_pcte`) or feature profile? Make the Methods match `code/configs/experiment_manifest.yaml`.

### M6 Subsampling justification (M7)

Current:
```latex
The outcomes span different positive-class frequencies and feature structures; only kidney mortality is below 10\% prevalence, so we use \emph{minority outcome} rather than treating every task as rare.
```
Proposed (append):
```latex
The outcomes span different positive-class frequencies and feature structures; only kidney mortality is below 10\% prevalence, so we use \emph{minority outcome} rather than treating every task as rare. Vigitel smoking (21,764 available records) and kidney mortality (67,267 patients) were reproducibly subsampled to 5,000 records to match the Vigitel obesity analytic sample and to represent the moderate-size extracts typical of restricted-access settings. The kidney predictors are pre-landmark event counts; age and sex were [not available in the event log / excluded because …].
```

---

## T. Tables

### T1 Table 1: add locked-test positives (C1)

Replace the header and rows of `tab:datasets`:
```latex
\begin{tabularx}{\textwidth}{lrrrrrX}
\toprule
Task & $n$ & Positive & Rate & Features & Locked pos./$n$ & Structural characteristic\\
\midrule
COVID-19 mortality & 334 & 83 & 24.9\% & 33 & 13/67 & Small sample relative to dimensionality\\
Kidney 365-day mortality & 5,000 & 267 & 5.3\% & 15 & 56/817 & Sparse event counts; repeated feature profiles\\
Vigitel obesity & 5,000 & 851 & 17.0\% & 15 & 162/998 & Survey risk-factor profile\\
Vigitel smoking & 5,000 & 616 & 12.3\% & 27 & 104/1,000 & Survey task with several high-cardinality fields\\
\bottomrule
\end{tabularx}
```
⚠ I inferred the locked positive counts from the saved recall values (each mean recall is an exact multiple of 1/(9·n_pos)). Confirm them from the split file.

### T2 Table 2: add chance references (C1). Mergeable now apart from the TRTR column.

File: `tables/locked_primary_results.tex`. Proposed replacement:
```latex
\begin{table}[htbp]
\centering
\caption{Internal locked TSTR results. Differences are \sepa{} minus matched Standard CTGAN. Confidence intervals are unadjusted feature-group bootstrap intervals; $p$ values are Holm-adjusted across the four primary minority-F1 comparisons. Chance F1 is the minority-F1 of predicting all records positive; chance AUPRC equals locked-test prevalence.}
\label{tab:locked-primary}
\small
\begin{tabularx}{\textwidth}{Xrrrrrrrr}
\toprule
 & \multicolumn{3}{c}{Minority-F1} & & & & \multicolumn{2}{c}{AUPRC}\\
\cmidrule(lr){2-4}\cmidrule(lr){8-9}
Task & Chance & Std & \sepa{} & Difference (95\% CI) & Holm $p$ & Wins/9 & Std / \sepa{} & Chance\\
\midrule
COVID-19 mortality & .325 & .341 & .347 & .006 ($-.121$, .131) & .925 & 5 & .317 / .337 & .194\\
Kidney mortality & .128 & .062 & .118 & .056 (.013, .107) & .057 & 8 & .062 / .085 & .069\\
Vigitel obesity & .279 & .199 & .311 & .112 (.074, .150) & $<.001$ & 9 & .166 / .248 & .162\\
Vigitel smoking & .188 & .134 & .276 & .143 (.096, .190) & $<.001$ & 9 & .105 / .235 & .104\\
\bottomrule
\end{tabularx}
\end{table}
```
The ΔECE column moves to a calibration table (see Res3). Once TRTR is run, add a `TRTR` column for each metric.

---

## Res. Results

### Res1 New opening paragraph for §Locked minority-class utility (C1)

Insert before `For Vigitel obesity, minority-F1 increased from 0.199 to 0.311`:
```latex
Standard CTGAN training sets transferred little discriminative signal to real data. For Vigitel obesity, smoking, and kidney mortality, Standard AUPRC was within 0.01 of locked-test prevalence, balanced accuracy was below 0.5, and minority-F1 was below that of the trivial all-positive classifier (Table~\ref{tab:locked-primary}). Curation from the same pools moved both Vigitel tasks clearly above chance on every metric. It did not move kidney mortality above the trivial-classifier F1, and COVID-19 remained near it under both methods. The Vigitel gains therefore reflect recovery of signal that random sampling from the pool failed to deliver, not refinement of an already informative synthetic training set.
```

### Res2 Fix the overlap sentence (M4). Don't merge until the anomaly is explained.

Current:
```latex
Before diversity repair, minority-selection overlap was close to random expectation in all four tasks.
```
Proposed (after checking):
```latex
Because Standard rows are a random 20\% of each class pool, an unrelated selection of equal size would have an expected Jaccard index of about 0.11. Before diversity repair, observed minority-selection Jaccard indices were [values], indicating [near-independence / systematic avoidance, explained by …].
```

### Res3 Calibration (M5)

Replace:
```latex
Classification gains did not imply calibrated risk estimates. Brier score worsened by 0.031 for obesity and 0.036 for smoking; ECE worsened by 0.099 and 0.085. ECE also increased for COVID-19 and kidney mortality.
```
with:
```latex
Classification gains did not imply calibrated risk estimates. Brier score worsened by 0.031 for obesity and 0.036 for smoking; ECE worsened by 0.099 and 0.085, and also increased for COVID-19 and kidney mortality. Standard CTGAN's lower ECE should not be read as better calibration: its predictions were nearly uninformative and concentrated near the base rate, which yields small ECE regardless of discrimination. Calibration intercepts and slopes (Supplementary Table~S3) [describe]. Miscalibration after effective class rebalancing is expected \citep{vandengoorbergh2022} and would require recalibration on real data before any risk interpretation.
```

### Res4 ⚠ Budget sensitivity: report the locked cells (M1)

Append to §Generator-budget sensitivity:
```latex
The 48 retrospective locked-sensitivity cells agree with this pattern (Table~\ref{tab:budget}): at 300 epochs the locked minority-F1 difference was [..] for obesity and [..] for smoking, compared with [..] and [..] at 30 epochs. In wall-clock terms, 30-epoch generation plus $5\times$ pool scoring took [t1] per task, compared with [t2] for 300 epochs and [t3] for 1,024 epochs.
```

---

## R. Related work

### R1 New subsection (M3), inserted before `\subsection{Study positioning}` in `sections/02_related_work.tex`

```latex
\subsection{Sample-level auditing, filtering, and instance selection}

Post-hoc selection of generated samples has precedents in three literatures. In generative modeling, discriminator rejection sampling discards samples a trained discriminator judges unrealistic \citep{azadi2019}, and sample-level fidelity metrics such as $k$-nearest-neighbor precision and recall \citep{kynkaanniemi2019}, density and coverage \citep{naeem2020}, and $\alpha$-precision, $\beta$-recall, and authenticity \citep{alaa2022} were proposed partly to audit and filter individual synthetic records. In data-centric tabular learning, curation by training dynamics removes ambiguous or hard-to-learn synthetic samples \citep{seedat2022dataiq,seedat2024cllm,hansen2023}, and ensembles of generators have been used to propagate generative uncertainty into downstream models \citep{vanbreugel2023real}. In imbalanced learning, edited nearest neighbors \citep{wilson1972}, Tomek links \citep{tomek1976}, and prototype selection \citep{garcia2012} remove overlapping or redundant real instances, while Borderline-SMOTE and ADASYN concentrate synthesis near the class boundary \citep{han2005,he2008adasyn}. Class overlap, distinct from imbalance, is a principal driver of minority-class error \citep{vuttipittayamongkol2021}.

\sepa{} borrows the nearest-hit/nearest-miss margin of Relief \citep{kira1992} and the boundary concern of these methods, but differs in three respects. It selects from a fixed synthetic pool rather than editing real data or steering generation; it is evaluated as a matched causal contrast in which only row membership varies; and it pairs selection with a decision stage whose threshold never sees real labels. Prior filters were typically evaluated by fidelity metrics or by augmentation accuracy, without separating the effect of selection from that of generator fitting, sample count, or threshold choice.
```

### R2 Calibration and reporting citations

- In §Minority-class prediction, after `Threshold selection must therefore be contained within training data and evaluated jointly with calibration.` add: `Rebalancing corrections can substantially miscalibrate risk models even when discrimination is unchanged \citep{vandengoorbergh2022,vancalster2019}.`
- In §Ethics and reproducibility add: `Reporting follows TRIPOD+AI where applicable \citep{collins2024tripodai}; the checklist is provided in the supplement.`
- Cite Esteban et al. \citep{esteban2017} where TSTR is first introduced (it is the origin of the TSTR protocol).
- In Discussion §Boundary conditions, after `COVID-19 combined 83 positive outcomes with 33 predictors.` add: `This is roughly 2.5 events per candidate predictor, well below common minimum sample-size criteria for prediction-model development \citep{riley2020}.`

---

## Disc. Discussion

### Disc1 New paragraph in §Why curation helps: the distillation reading (M2)

Append:
```latex
A complementary interpretation is that the separability confidence term transfers part of the decision boundary of a classifier trained on real data into the selected synthetic records: candidates are retained partly because a cross-fitted real-data forest labels them confidently. Under this reading, curation acts as a form of data-mediated distillation. This would explain why gains appear on synthetic-only training even when the pool itself is uninformative under random sampling, and it implies that a curated set carries information about the real-data model, which is relevant to disclosure risk. [If the relabeling baseline is run: A relabeling baseline that assigns real-model labels to Standard rows achieved [..], indicating that …]
```

---

## L. Limitations

### L1 Append to the generator-budget paragraph

```latex
Because Standard CTGAN at the locked 30-epoch budget performed near chance on three tasks, the locked effect sizes should be interpreted as the value of curation for a low-budget pool, not as the expected gain over a well-trained generator.
```

### L2 Append to the privacy paragraph (M8)

```latex
Because realism rewards proximity to real training prototypes, curation may increase nearest-record disclosure risk relative to random sampling; this hypothesis was not tested and should be evaluated with membership-inference attacks before any release.
```

---

## D. Declarations

### D1 Code availability (C3). Mergeable now and should be.

Current:
```latex
The repository contains the experiment manifest, executable pipelines, tests, fold-level results, statistical scripts, and table and figure builders.
```
Proposed (until the locked pipeline is committed):
```latex
The repository contains the experiment manifest, locked summary and inference outputs, development pipelines, tests, statistical scripts, and table builders. The locked-stage selection, threshold, and inference code [will be deposited in the same archive before publication / is in directory X].
```

### D2 Grammar

Current: `The author remains responsible for verifying the analyses, citations, interpretation, and final text and should adapt this disclosure to the target journal's policy.`
Proposed: `The authors remain responsible for verifying the analyses, citations, interpretation, and final text.` (The instruction "should adapt this disclosure…" is a note to yourselves and shouldn't appear in the paper.)

Also: in `supplement.tex`, change `\author{Oluwatoyin Joy Omole}` to the full author list.
