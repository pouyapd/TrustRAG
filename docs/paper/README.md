# docs/paper — supporting documents for the manuscript

The manuscript of the September 2026 study (tag `v1.1.0`) is unpublished. The work was then expanded; the
manuscript of the expanded study, *Whose evidence counts? Reference construction as a measurement problem
in evidence-level retrieval evaluation*, is submitted to *Information Processing & Management* (IP&M) and has not been
accepted or published. Its public code and results are in
[`studies/reference_sensitivity_2026-11/`](../../studies/reference_sensitivity_2026-11/README.md). The manuscript itself is not in this repository.
The documents in this folder record, with their source files, the measurements of the September 2026 study. They
were written at different stages of the project and are kept as written, except the last section of
[limitations.md](limitations.md), which is kept current. The stage of each is stated here so that nothing is
read as more current than it is.

| Document | Stage | What it holds |
|---|---|---|
| [human_validation_final.md](human_validation_final.md) | 3 | The 200-unit human annotation study: provenance of every label, the guided review of 43 flagged units, both retrieval gates against the final human labels, the truncation threat, what the study does and does not establish |
| [literature_review.md](literature_review.md) | 3 | Novelty audit and comparison table against prior work on evidence-aware RAG evaluation |
| [reproducibility.md](reproducibility.md) | 3 | Analysis → command → output map, environment, known limits |
| [results.md](results.md) | 2 | Failure taxonomy scored against the *automated* reference set; context-integrity audit; effect of restoring full context; retrieval decomposition; generation replay |
| [TABLES.md](TABLES.md), [FIGURES.md](FIGURES.md) | 2 | Stage-2 tables and figures with the source file and command for each |
| [experimental_setup.md](experimental_setup.md) | 2 | Corpus, retrieval and generation configuration of the annotated run; annotation package; reference set |
| [limitations.md](limitations.md) | 2, last section current | Limitations as they stood before the human study, then the current [remaining limitations and future work](limitations.md#remaining-limitations-and-future-work) |

**Stages.** Stage 1 (August 2026): the A/B/C retrieval decomposition on four corpora
([docs/EXPERIMENTS.md](../EXPERIMENTS.md), `results/*.json`). Stage 2 (early September
2026): the failure taxonomy scored against an automated (language-model) reference set.
Stage 3 (September 2026): the human annotation study and guided review, the gold-span
completeness adjudication, the within-document localisation study on QASPER and Natural
Questions ([results/localisation/README.md](../../results/localisation/README.md)) and
the oracle-evidence replication; summarised in
[docs/EARLIER_STUDY_2026-09.md](../EARLIER_STUDY_2026-09.md). Stage 4 (November 2026): the study of evidence
references, which the root [README](../../README.md) summarises.

**Reading the stage-2 documents.** What they call the "reference set" is the
language-model annotation pass, not human annotation. The human-reviewed labels in
`human_validation_final.md` supersede it: agreement with the automated pass (accuracy
0.805, κ 0.630) is reported only as context, and the human number (accuracy 0.700
against 0.600 for the document gate) is the one the September 2026 manuscript reports.

**Current limitations.** The work completed since 2 September 2026, the limitations that remain, optional future
experiments and the claims the current manuscript does not make are listed in
[Remaining limitations and future work](limitations.md#remaining-limitations-and-future-work).
