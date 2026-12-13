# Provenance timeline (review item 05)

What was known, and when, at each decision point of the SepAware study.

Sources:
- Commit timestamps from `git log`, local time UTC−03:00.
- Run timestamps from each analysis's `run_log.jsonl`, written by the runners with local time.
- "Written" dates as stated in each protocol's header. Those headers use the UTC date, which is why some read one day later than the local commit time.

A commit timestamp proves only that a file existed by that time. Where a protocol was committed **after** the run it describes, the commit history cannot show that the protocol came first. Those rows are marked ✘.

| # | Date (local) | Event | Evidence | Order shown by commit history? |
|---|---|---|---|---|
| 1 | Sep 2026 (before 2026-09-17) | Internal pilot ("v0.1", "qualification experiments" extension). A preliminary separability selector applied to CTGAN and TVAE pools under real-plus-synthetic augmentation (protocol v0.1, confirmatory endpoint AUPRC). CTGAN chosen as the generator afterwards. | `archive/v0.1_pipeline/experiments/PROTOCOL.md`; commits cec7ebc, b8b4276, 89898a7 (2026-09-17); `archive/.../sepaware_improvement_study` (added aa0b975) | — (exploratory) |
| 2 | 2026-10-19 | First locked evaluation of fold 0, earlier implementation (different generator seeds; minority pool 5 × max(q1, q0−q1)). Kidney gain 0.056 (Holm p = 0.057), COVID 0.006. | `results/ctgan_locked/` (frozen in the parent workspace); Appendix table `app_earlier` | Not in this repository's history (parent workspace) |
| 3 | 2026-11-09 | Manuscript reframed around CTGAN-only matched-pool curation. Fold-0 results from row 2 known to the authors. | 3260521 | — |
| 4 | 2026-11-23 22:44 | Reimplementation committed with the rebuild protocol and the written development rule (budget × variant), **before** the development run. | 85be922 (`REBUILD_PROTOCOL.md`) | ✔ |
| 5 | 2026-11-23 22:48–22:56 | Development run (folds 2–4 → fold 1). | `results/rebuild/dev/run_log.jsonl` | ✔ (after 4) |
| 6 | 2026-11-23 23:00 | Configuration selection recorded mechanically: 30 epochs, full SepAware. | f6ab517 (`dev_decision.json`) | ✔ |
| 7 | 2026-11-23 23:06–23:17 | Locked run of the reimplementation on fold 0 (second evaluation of fold 0). | `results/rebuild/locked/run_log.jsonl`; results committed 30e4b31 (23:24) | ✔ (after 6) |
| 8 | 2026-11-24 09:46 | Augmentation analysis run. | `results/rebuild/locked/augmentation/run_log.jsonl` | ✘ addendum (header "written 2026-11-24, before any augmentation run") first committed 2026-11-26 20:27 (519ba2e) |
| 9 | 2026-11-25 21:49 → 11-26 08:13 | Nested cross-validation run (300 generator fits). | `results/rebuild/nested/run_log.jsonl` | ✘ protocol (header "written 2026-11-25, before any run") first committed 2026-11-26 20:27 (519ba2e) |
| 10 | 2026-11-26 22:14–22:15 | BRFSS protocol, extraction script and analysis script committed. | 5e1c8a9, c0702f7 | ✔ |
| 11 | 2026-11-26 22:16–22:38 | BRFSS replication run. | `results/brfss/nested/run_log.jsonl` | ✔ (after 10) |
| 12 | 2026-11-26 20:52 → 11-27 06:23 | TabPFN run. | `results/rebuild/tabpfn/run_log.jsonl` | ✘ addendum first committed 2026-11-27 10:34 (79f5e0d) |
| 13 | 2026-11-26 21:20–21:32 | Mechanism diagnostics run (ablation, progressive replacement, coverage). | `results/rebuild/mechanism/run_log.jsonl` | ✘ addendum first committed 2026-11-27 10:34 (79f5e0d) |
| 14 | 2026-12-01 20:16 | Missing-data sensitivity addendum committed; run afterwards (unit files dated 20:49). | 639f807 | ✔ (weaker: file times, no run log) |
| 15 | 2026-12-07 20:55 | Reviewer-anticipation addendum committed (CLLM-style, label agreement, α-precision, privacy, TabDDPM); runs afterwards. | faf1d00; run logs 2026-12-07/08 | ✔ |
| 16 | 2026-12-08 | Marcos André's review received (24 items). | `advisor_update/marcos_review/` | — |
| 17 | 2026-12-08 23:13 | Selector-comparison protocol and code frozen; development-task runs 23:15–23:31; BRFSS runs 23:48–23:55. | a3c460f; `results/rebuild/selector/run_log.jsonl`, `results/brfss/selector/run_log.jsonl` | ✔ |

## What this means for the manuscript

1. **The confirmatory chain is documented.** The rebuild protocol was committed before the development run, the development decision before the locked run, and the BRFSS protocol before the BRFSS run (rows 4–7, 10–11).
2. **Fold 0 is not untouched.** It was evaluated once before, in October (row 2), and the authors knew those results when the reimplementation and its development rule were written. The development rule uses folds 1–4 only, but the decision to rebuild, and the choice of which variants and budgets entered the rule, were made with the October fold-0 results known. Fold 0 should therefore be described as *held out during reimplementation*, not as a pristine test set. The kidney estimate moved from 0.056 (p = 0.057) to 0.087 (p = 0.010) between the two implementations, with different seeds and pool sizing.
3. **Four secondary analyses were run before their addenda were committed**: augmentation, nested CV, TabPFN and mechanism (rows 8, 9, 12, 13). Their headers say they were written before the runs, but the commit history cannot show this. The Methods sentence "each addendum … was committed before the corresponding analysis was run, and the commit history records this order" is therefore incorrect for these four analyses and has been corrected.
4. **Nested CV is an internal robustness check.** Folds 1–4 were used in development, and the same records enter several training and test sets, so agreement between the locked and nested estimates cannot rule out optimism from reuse.
5. **BRFSS is the only fully prospective replication of the primary contrast.** Of the later analyses, the selector comparison (row 17) and the reviewer-anticipation experiments (row 15) were also run after their protocols were committed.

## Still to be supplied by Joy

- Who had seen which results at each step, and what decisions followed: e.g., whether the October fold-0 results influenced which variants entered the development rule, and who saw the nested results before the nested protocol was committed.
- Whether a private remote, emails or other records can document that the four late-committed addenda existed before their runs (file timestamps in this checkout come from checkouts and are not evidence).
- The exact date of the CTGAN/TVAE pilot and its relationship to the BRACIS 2025 paper (review item 03).
