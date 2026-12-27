# Changelog

## Unreleased — manuscript status and author line (27 December 2026)

Documentation only; no result, script or figure changes.

- **Manuscript status.** `CITATION.cff`, `docs/EARLIER_STUDY_2026-09.md` and `docs/paper/README.md` still
  said that the follow-up manuscript was in preparation. It was submitted to a journal in November 2026
  and has not been published.
- **Author line.** No city in the README, `docs/EARLIER_STUDY_2026-09.md` and `.zenodo.json` (repository
  files only; the Zenodo records are unchanged).

## Unreleased — scope of the headline figures (26 December 2026)

Documentation only; no result, script or figure changes.

- **README.** The findings table now states which models and which release its ranges cover: six models
  on all 2,197 QASPER questions and five on all 1,278 Natural Questions questions, as released on
  28 November 2026. The 290/300-question subsets with more models are not included in those ranges.

## Unreleased — engineering and documentation (6 December 2026)

No result file changes, and no analysis gives a different number.

- **CI.** The tests now run on Python 3.11 and 3.12. A new job reruns steps 3, 8, 9 and 10 of the
  study pipeline and the study's unit tests on the committed orderings, then fails if any committed
  result file changes. A new job checks relative links and heading anchors in every Markdown file.
  The workflow has read-only permissions, and a newer push cancels the run in progress.
- **Fresh-clone fix.** `make_tables.py` (step 9) stopped with `FileNotFoundError` in a fresh clone,
  because one figure was written before the untracked `figures/` folder was created. The folder is
  now created first. The tables and macros it writes are unchanged.
- **Dependencies.** `krippendorff`, which the study needs, is now in `requirements-research.txt`.
  The README and the study README install from the two requirement files.
- **Python version.** The README said Python 3.11 or newer, but `make_tables.py` uses f-string syntax
  added in Python 3.12. The study now states Python 3.12 or newer; the framework and the Docker
  image stay on 3.11.
- **README.** A new Engineering section, with a code-flow diagram, the parts of `src/` and the
  checks CI runs. The Reproduce section lists the full verification chain.
- **Links.** Two broken heading anchors fixed (`docs/QUICKSTART.md`, `docs/EARLIER_STUDY_2026-09.md`);
  new `scripts/check_links.py`.

## Unreleased — final analysis of the reference-construction study, new README (28 November 2026)

No result file of tag `v1.1.0` changes.

- **README.** The top-level README now presents the current study: research question, contribution,
  protocol, verified findings, reproduction, datasets and licences, with a banner, a workflow diagram
  and a results figure (`docs/figures/`; the figure is drawn from the result files by
  `docs/figures/source/make_results_figure.py`). The former README, which documents the September
  2026 study, moved unchanged to `docs/EARLIER_STUDY_2026-09.md`.
- **Final analysis** in `studies/reference_sensitivity_2026-11/`: the final versions of `analyse_v2.py`
  and `stat_audit.py`; new scripts for cluster-level inference (QASPER paper, NQ Wikipedia page),
  the seven-model comparison, overlap-rule and chunk-size sensitivity, the position-matched
  random-gold control (`position_control.py`), the tables (`make_tables.py`), the independent
  re-implementation (`verify_numbers.py`); the
  corresponding results; text-free chunk-size orderings, reproduction runs and ColBERT NQ orderings;
  the second-adjudication protocol. The per-corpus analyses replace the earlier version; the
  orderings and gold chunks in `results/raw/` are unchanged.
- **Rounding.** `make_tables.py` takes the point estimate of the hit@1 reference effect from the
  unrounded value in `cluster_inference.json` instead of re-rounding the four-decimal value stored in
  `analysis.json` (QASPER, ms-marco CE: +5.4, not +5.5 points). The results figure uses the same values.
- **Corpus paths in four scored files.** `results/raw/{qasper_full,nq_full,qasper_sub290,nq_sub300}.json.gz`
  recorded two corpus files under an internal working-folder path. Only those two path strings in
  `config.raw_files` now read `data/raw/<file>`; orderings, gold chunks, chunk ranges and the recorded
  SHA-256 are unchanged, and every analysis re-run from the files gives identical results.
  `docs/DATASETS.md` now lists how to obtain the QASPER test split and NQ validation shard 1, with checksums.
- The tables, number macros and figures that `make_tables.py` writes are not tracked (`.gitignore`).

## Unreleased — follow-up study on reference construction (25 November 2026)

New files only; no existing result file changes and tag `v1.1.0` is untouched.

- **Manuscript status.** The September 2026 manuscript was desk-rejected by *Language Resources
  and Evaluation* on 20 November 2026, without peer review. Updated in the README,
  `CITATION.cff`, `.zenodo.json` (repository file only; the Zenodo records are unchanged),
  `docs/paper/README.md`, `docs/paper/reproducibility.md` and `docs/paper/literature_review.md`.
  A revised manuscript is in preparation and not submitted.
- **Follow-up study** in `studies/reference_sensitivity_2026-11/`: scoring, analysis and audit
  scripts; text-free per-question orderings for QASPER (2,197 questions) and Natural Questions
  (1,278); per-corpus analyses; statistical, tie and adjudication audits; CPU feasibility
  benchmark; 13 tests. The question text was removed from the released orderings. The
  analyses were re-run from the released files and matched the stored outputs exactly.
  `scripts/gpu_score.py` is included but has not been run.

## Unreleased — documentation and reproducibility corrections, exploratory analyses

No existing result file and no number the manuscript reports changes; tag `v1.1.0` is untouched and
remains the state the manuscript reports. One documentation file in a result folder,
`results/localisation/README.md`, corrects two rounded table cells to the values the manuscript
already gives. New exploratory outputs, made after submission and not part of the manuscript,
are added under `results/exploratory/`. The entries for v1.1.0 and v1.0.0 below are kept as
written at the time, except for the v1.1.0 date.

- **Manuscript status.** Submitted to *Language Resources and Evaluation* on 23 September 2026;
  passed technical checks on 28 September 2026; awaiting editorial assignment (as of 9 October
  2026). Updated in the README, `CITATION.cff`, `.zenodo.json`, `docs/paper/README.md`,
  `docs/paper/reproducibility.md` and `docs/paper/literature_review.md`.
- **Identifiers and citation.** The README and `CITATION.cff` now separate the Git tag `v1.1.0`
  (no Zenodo deposit, so no DOI), the v1.0.0 code archive (10.5281/zenodo.22879358), the
  annotation package (10.5281/zenodo.22879569) and the concept DOI (10.5281/zenodo.22879357),
  which resolves to the annotation package and which DataCite registers as a CC BY 4.0 dataset.
  The software citation therefore no longer carries the concept DOI; it points at the tag, and
  the DOIs are named in the abstract rather than listed as identifiers, because citation tools
  attach the first listed DOI to the citation. `preferred-citation` is removed: GitHub's "Cite
  this repository" showed only the unpublished article, without venue or status, in place of
  the software. It should return, with journal and DOI, if the article is published.
- **Dates.** v1.1.0 is dated 23 September 2026, the date of the tag and its commit; the README,
  this file and `CITATION.cff` said 22 September.
- **Stale statements corrected.** Script count 38, not 36. `docs/EXPERIMENTS.md`,
  `docs/TAXONOMY.md` and `docs/EVALUATION.md` still said no human labels had been collected; they
  now summarise the 200-label study and its one-annotator limitation. `docs/SAMPLE_EVALUATION.md`
  said three corpora and 740 questions (four and 890). `docs/QUICKSTART.md` described
  sentence-transformer embeddings and a two-minute offline run (hash embedder, seconds). The
  README's provenance paragraph said every report embeds the commit, raw-file checksum and
  package versions; it now states which result files carry which fields, and that the eleven with
  a provenance block were written from a working tree with uncommitted changes.
- **Reproducibility.** `docs/DATASETS.md` gains download commands for HotpotQA and
  2WikiMultihopQA and the SHA-256 of the HotpotQA file and of the extracted QASPER JSON, each
  matching the checksum the results record. New `requirements-lock.txt`: the exact environment the
  results were produced with. The README's reproduction section is split into what runs from a
  clone alone (verified on 9 October 2026), what needs the annotation package and what needs the
  corpora and models. `docs/ARCHITECTURE.md` gains the study's end-to-end data flow.
- **`scripts/make_paper_figures.py`.** The gold-span figure reads the tracked copy of its input,
  byte-identical to the one in the annotation package; a figure whose inputs are missing is
  skipped with a message naming the annotation package instead of stopping with a traceback;
  new `--out-dir`. All four figures still render byte-identically to the committed PNGs.
- **`src/evaluation/provenance.py`.** Future run reports also record the torch, transformers and
  scipy versions.
- **Docker: a new container starts offline, without downloading a model.** Without an OpenAI key
  the service loads the local `all-MiniLM-L6-v2` model before it answers `/health`, and the image
  did not contain it. Every new container downloaded it: a first start took 203 s against a 20 s
  healthcheck start period, long enough for Docker to mark a starting container unhealthy.
  Without network access the old image answered after 87 s, stayed unhealthy, and silently fell
  back to hash embeddings. The Dockerfile now downloads the model at build time (before the
  source copy, owned by the non-root user) and runs the service with `HF_HUB_OFFLINE=1`. With
  networking disabled the new image used the model and was healthy after 25–55 s on an idle
  laptop CPU and after 122 s with the CPU busy, so the start period is now 180 s, in the
  Dockerfile and in `docker-compose.yml`. `tests/test_docker_config.py` keeps the image's model
  and the two start periods in step with the code.
- **Images.** `docs/screenshots/api-docs.png` and `docs/screenshots/ci-pipeline.png` are removed:
  no file has referenced them since the README was rewritten on 6 September 2026, and they showed
  API version 0.1.0 and a CI run of an old commit. Every other image is referenced by the
  documentation or written by a script and is kept.
- **Badges and metadata.** The README's DOI badge pointed at the concept DOI, which resolves to
  the annotation package; it is replaced by one badge for the v1.0.0 code archive and one for
  the annotation package. In `.zenodo.json` the QASPER and Natural Questions DOIs are typed as
  the conference paper and journal article they are, not as datasets.
  `docs/paper/FIGURES.md` notes two statements that no longer describe the repository.
- **Rounding in `results/localisation/README.md`.** Two cells of the "QASPER against NQ" table
  had been rounded from already-rounded values: the lowest NQ lift over chance is BM25's 3.054
  (3.1, not 3.0) and the lowest QASPER share of gold chunks at ranks 2–5 is BGE-small's
  129/290 = 0.4448 (0.44, not 0.45). Both were recounted from the per-question ranks; the
  manuscript already gives 3.1 and 0.44. A dated note in that README records the change.
- **README layout.** The README now opens with a one-line description, key links, the
  rank-distribution figure (moved up from "Main findings"), an overview with a summary table
  (question, contributions, datasets, intended users, requirements, status) and a workflow
  diagram of the study's three paths, drawn from the module and script names in
  `docs/ARCHITECTURE.md`. "Installation" becomes "Quickstart", with a command that recomputes a
  reported table from the committed ranks; a "Contributing" section is new. The findings,
  numbers and limitations are unchanged. The README said CI runs on every push; it runs on pushes
  to `main` and `research/**` branches and on pull requests to `main`.
- **ORCID.** The author's ORCID, 0009-0000-6875-6275 (checksum valid; the public record names
  Pouya Bathaei Pourmand), is added to `CITATION.cff`, `.zenodo.json` and the README, replacing a
  commented-out placeholder.
- **Figure labels.** The README's three study figures gain visible captions; the gold-span figure's
  says that it shows the proxies' partition before adjudication, not the result. In
  `docs/paper/FIGURES.md`, `docs/figures/pipeline_evaluation.png` is labelled historical: its
  accuracy of 0.74 scores the rules against the automated reference labels of 2 September 2026,
  not the final human-reviewed labels the manuscript reports.
- **QUICKSTART.** The Docker section says which endpoints need an API key, and that the
  `sk-your-key-here` placeholder from `.env.example` counts as one for embeddings; it uses
  `docker compose` and no longer calls the setup production-like. `.env.example` and
  `docs/ARCHITECTURE.md` no longer suggest the service can run Ollama or another local model:
  the config accepts `ollama`, but only OpenAI and Anthropic are implemented in the service;
  local generators are used by the research runner.
- **README wording on the evidence references.** The one-paragraph summary of findings and the
  datasets table say which reference each corpus is scored against (QASPER: all annotators'
  evidence paragraphs pooled; NQ: the first annotator's long answer) and point to the
  exploratory analyses for the statements that depend on it. "Rarely first" becomes "often not
  first" (hit@1 reaches 0.51), and Contributing points new analyses to `results/exploratory/`.
- **Ignore files.** `.gitignore` also covers other `.env.*` files, `coverage.xml`, patch and
  backup leftovers, and `figures_check/`, the output folder the README suggests for re-rendered
  figures. `.dockerignore` keeps the raw corpora, built indices and private manuscript material
  out of the Docker build context (about 1.4 GB on the author's machine); the image's contents
  do not change.
- **Exploratory, not in the manuscript: NQ reference sensitivity.** The NQ loader scores
  against the first annotator's long answer; QASPER against the union of its annotators.
  `results/exploratory/nq_reference_sensitivity/` re-scores the seven NQ localisers against
  every annotator (union, NQ's official rule, plurality, single-annotator resampling) after
  reproducing the manuscript's NQ ranks and tests exactly under the first annotator. The
  loader gains an opt-in `keep_annotator_spans` (records unchanged when off), with
  `src/evaluation/references.py`, `scripts/nq_reference_sensitivity.py` and
  `tests/test_nq_references.py` (27 tests). The README's limitations name the finding.
- **Exploratory, not in the manuscript: QASPER reference sensitivity and the claims under
  matching references.** `results/exploratory/qasper_reference_sensitivity/` re-scores the
  seven QASPER localisers against narrower references (first annotator, plurality, paragraphs
  marked twice, single-annotator resampling) after reproducing the manuscript's QASPER ranks
  and tests exactly under the union. The QASPER loader gains the same opt-in
  `keep_annotator_spans` (records for the whole dev split byte-identical when off), with
  evidence-set schemes in `src/evaluation/references.py`,
  `scripts/qasper_reference_sensitivity.py` and `tests/test_qasper_references.py` (26 tests).
  `scripts/reference_sensitivity_claims.py` re-evaluates the claims of
  `results/localisation/README.md` with both corpora scored against the union, against the
  first annotator, and by each dataset's own evaluator
  (`results/exploratory/reference_sensitivity_claims.md`; `tests/test_reference_claims.py`).
  The README gains a section, "Exploratory analyses after submission", with what holds, what
  depends on the reference, the limitations and links to every output.
- **Tests: 514** (10 new) without the exploratory analyses, 573 with them. Two gold-span tests
  failed in a fresh clone once the annotation package was unpacked and the second-round sheet
  regenerated as documented: one compared the tracked
  copies byte for byte, line endings included, and the other expected the regenerated sheet to
  hold the author's labels. They now compare content and run the label checks only once the
  second round has been scored. A class-scoped fixture written as a method, deprecated in
  pytest 9 and an error in pytest 10, is now module-level. Three Docker configuration tests
  are new (above).

## v1.1.0 — 23 September 2026 — completed gold-span adjudication

Tag `v1.1.0` is the code and result state the manuscript reports. It is a GitHub tag, not a
new Zenodo deposit: everything it adds is tracked in the repository, so no archive is needed.
The Zenodo record is unchanged — concept DOI 10.5281/zenodo.22879357, code archive
10.5281/zenodo.22879358 (v1.0.0), annotation package 10.5281/zenodo.22879569 — and the earlier
versions remain published.

- **Gold-span completeness audit completed.** The first pass had adjudicated a stratified sample
  of 60 of the 87 proxy-unresolved zero-coverage units and counted the 10 units both proxies
  called "answer present" as under-coverage without anyone reading them. The author has now
  adjudicated the remaining 37 units — the 27 unresolved units the sample had not drawn and
  those 10 — under the same protocol, the same answers and the same blind sheet: **3 YES, 34 NO,
  0 CANNOT_TELL**. The 87 unresolved units are therefore a census, the finite population
  correction is zero and the sampling error disappears; the proxy-resolved stratum is now
  observed rather than assumed (3 of 10 confirmed).
  - Under-coverage over the 133 zero-coverage units: **0.053** (7 units, counted) in place of
    0.119 with a 95% CI of [0.096, 0.142]; the range once the 36 unadjudicated "answer absent"
    units are allowed for is about **5–7%**, in place of the earlier 4–12%.
  - The same person judged both rounds. This adds coverage, not agreement: there is still one
    annotator and no inter-annotator agreement, and 36 of the 133 units remain unread.
  - New: `scripts/build_goldspan_remainder.py` (builds the second package),
    `scripts/render_goldspan_review.py` (renders a package for reading, locating each gold span
    in its paper), `tests/test_goldspan_remainder.py` (13 tests).
    `scripts/score_goldspan_adjudication.py` gained `--remainder`; without it the original
    estimate is reproduced unchanged.
  - The first-pass package (`reports/annotation/goldspan_adjudication/`) is untouched.
  - New: [`results/goldspan_adjudication/`](results/goldspan_adjudication/) tracks the proxy
    partition of the 133 units, both rounds of labels and both estimates. These files carry no
    QASPER text, so Table 9 now recomputes from a clone with one command. The adjudication
    sheets, which do quote QASPER, stay out of the repository as before.
  - Reference identifiers in the manuscript build are now clickable: apacite hyperlinks a
    reference's `doi` field but printed the `url` field as plain text, which left 12 of 16
    entries unlinked.
- **Tests**: 504 pass (`pytest tests/ -q`); `ruff check src/ tests/ scripts/` is clean.

## v1.0.0 — 21 September 2026 — research and reproducibility release

This is the software and artefact release corresponding to the manuscript *Right Document, Wrong
Passage: Evidence Localisation in Retrieval-Augmented Generation Evaluation on QASPER and Natural
Questions* (Pouya Bathaei Pourmand, 2026), prepared for submission to *Language Resources and
Evaluation*. The manuscript has not been submitted, accepted or published at the time of this
release, and the release makes no claim to the contrary. The tag `v1.0.0` fixes the code, result
files and documentation the manuscript reports. The release is archived on Zenodo through the
GitHub integration: concept DOI 10.5281/zenodo.22879357, version DOI 10.5281/zenodo.22879358
(code archive, 201 files).

### What the release contains

- **Corpus loaders and chunking.** QASPER (dev), Natural Questions (validation), HotpotQA and
  2WikiMultihopQA loaders (`src/data/loaders/`); corpora are fetched from their original sources
  and are not redistributed (`docs/DATASETS.md` gives commands, checksums and licences). The
  256-token chunker carries character offsets, and the offset identity
  `document[start:end] == chunk.text` is property-tested.
- **Within-document evidence-localisation protocol** with its analytic, length-aware chance level
  (`scripts/localisation_probe.py`), the seven-localiser comparison — BM25, all-MiniLM-L6-v2,
  bge-small-en-v1.5, e5-small-v2, all-mpnet-base-v2, ms-marco-MiniLM-L-6-v2, bge-reranker-base —
  with Holm-corrected exact McNemar tests, sign tests, Wilson intervals, Spearman and union
  analyses (`localisation_report.py`, `localisation_analysis.py`), the document-level cluster
  bootstrap, chunk audit, model metadata, hit@k recomputed from stored ranks and
  reach × localisation Fisher tests (`localisation_robustness.py`), admission-budget and chunk-size
  sweeps (`localisation_admission.py`) and the corpus contrasts (`localisation_contrast.py`).
- **All per-question localisation rows and summaries** under `results/localisation/` (29 files;
  the file table and reproduction commands are in its README), including the new
  `hit_at_k_qasper.json`, `hit_at_k_nq.json` and `reach_association_qasper.json`, so that every
  deeper cut-off and every reach test quoted in the manuscript traces to a committed file.
- **A/B/C retrieval decomposition** on four corpora, embedder/depth/chunk-size sweeps, the BM25
  baseline scored under the same definitions, and the withdrawn-inversion record
  (`scripts/reproduce_study.py`, `run_bm25_baseline.py`, `results/*.json`, `docs/EXPERIMENTS.md`).
- **Annotation tooling** for the human-reviewed attribution study: blinded stratified package
  build, offline annotation server, validation, guideline audit, review subset, final dataset with
  a per-unit provenance chain, scoring, truncation audit and held-out threshold ablation
  (`build_annotation_package.py`, `annotate.py`, `audit_human_annotations.py`,
  `build_review_subset.py`, `build_final_human_dataset.py`, `score_annotations.py`,
  `audit_annotation_truncation.py`, `threshold_ablation.py`).
- **Gold-span completeness audit**: lexical and semantic proxies, the blind stratified
  adjudication sheet and the stratified estimator (`audit_gold_span_coverage.py`,
  `audit_gold_span_semantic.py`, `build_goldspan_adjudication.py`,
  `score_goldspan_adjudication.py`).
- **Oracle-evidence experiment** (`run_oracle_evidence.py`) and the failure taxonomy with its two
  retrieval gates (`src/evaluation/taxonomy.py`, `docs/TAXONOMY.md`).
- **Documentation**: the root README (project, paper, findings, reproducibility, limitations),
  `results/localisation/README.md`, `docs/paper/` with a stage index (`docs/paper/README.md`),
  `docs/paper/human_validation_final.md`, `docs/paper/reproducibility.md`.
- **Metadata**: `LICENSE` (MIT), `CITATION.cff`, `.zenodo.json`, `pyproject.toml` version 1.0.0.
- **Tests**: 488 tests pass (`pytest tests/ -q`); `ruff check src/ tests/ scripts/` is clean.

### Not in the git tree

The raw corpora, model weights (pulled from Hugging Face on first use; the revisions actually run
are listed in `results/localisation/model_metadata.json`), and `reports/` (run records and the
annotation package). The human annotation package — 200 QASPER units with full retrieved context,
original/review/final labels with provenance, guideline and truncation audits, the gold-span
adjudication sheet and answers, threshold-ablation and oracle-evidence rows; 68 files, SHA-256
`d6d84ecb155853939be2b6d482caedb808915e29aa54498fb78c7d09502ea44d`) is deposited as the second version of the
Zenodo record of this release (version DOI 10.5281/zenodo.22879569), under QASPER's CC BY 4.0
terms for the excerpted text.

### Changes since the previous commit on `main` (9a7ab20)

- Added `LICENSE`, `CITATION.cff`, `.zenodo.json`, `CHANGELOG.md`; version 1.0.0 in
  `pyproject.toml` and `src/__init__.py`; `scipy` listed explicitly in `requirements.txt`.
- `scripts/localisation_robustness.py`: `--hit-at-k` and `--reach-association` modes;
  `scripts/localisation_contrast.py`: the corpus-contrast computation as a script (reproduces
  `results/localisation/corpus_contrast.json` exactly; the file now also records that one NQ
  question is excluded because its gold document has no non-gold chunk).
- Documentation corrections found by the pre-submission audit, none of which changes a stored
  result: four table cells that had been re-rounded from four-decimal summaries (MPNet hit@1 0.334,
  BM25-with-document-local-IDF hit@5 0.734, bge-reranker-base MRR 0.514, one Wilson interval
  [0.404, 0.517]); κ 0.630 for agreement with the automated reference pass; and the provenance of
  the 22 pilot-era labels in the human study (none of the 22 was among the 43 reviewed units, so
  all 22 keep their pilot label: 135 original + 43 review decisions + 22 pilot-era).
- `docs/paper/`: stage index added; stale internal planning notes removed (`venue_fit.md`,
  `paper_outline.md`, `reviewer_simulation.md`, `RESEARCH_SUMMARY.md`); stage banners on the
  stage-2 documents; `reproducibility.md` updated.
- Root README rewritten around the manuscript; author affiliation is "independent researcher,
  Genoa, Italy".

### Licence

MIT for the code and result files. QASPER excerpts in the annotation archive: CC BY 4.0.
