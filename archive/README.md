# Archive

Files moved here on 2026-11-24 because nothing in the current manuscript,
pipeline or tests depends on them. They are kept, not deleted, so the audit
trail stays in the repository (see `review/01_REVIEWER_REPORT.md` C2: the
negative v0.1 augmentation result must remain visible).

| Folder | Contents | Why archived |
|---|---|---|
| `v0.1_pipeline/` | The v0.1 code: weighted-sum selector (`sepaware_v0.1/`), augmentation/TSTR runners, statistics, table and figure builders, notebooks, the v0.1 protocol (`PROTOCOL.md`, AUPRC under augmentation, λ_sep = 1, λ_anchor = 0.5) and its audit, and the v0.1 manifest. | Superseded by `code/src/sepaware` + `code/scripts/run_pipeline.py`, which implement the method in `sections/03_methods.tex`. |
| `v0.1_results/` | Fold-level v0.1 outputs (`raw/`, `statistical_tests/`, `tables/`), the factorial and DACPF studies, the unused manuscript tables and all figures. | Not cited by the current manuscript. The augmentation benchmark here is the negative v0.1 confirmatory result. |
| `notes/` | Advisor/co-author comment responses, literature and dataset audits, earlier completion and audit reports. | Historical working notes. |
| `old_pdfs/` | Earlier compiled manuscript PDFs. | Superseded by `main.pdf`. |

Running anything in `v0.1_pipeline/` requires the v0.1 package, which is in
`v0.1_pipeline/sepaware_v0.1/` and in git history before commit that created
this folder.
