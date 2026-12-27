# Limitations

> **Stage-2 document (2 September 2026).** Written before the human annotation study, the
> gold-span adjudication and the within-document localisation study. The "reference set"
> here is the automated (language-model) annotation pass, not the human labels; the human
> study in [human_validation_final.md](human_validation_final.md) supersedes it as the
> reported number. Stage and status of every document: [README.md](README.md) in this folder.
>
> Sections 1 to 10 are kept as written on that date. What has been done since, and which limitations
> remain, is in [Remaining limitations and future work](#remaining-limitations-and-future-work).

Written to be read before any number in `results.md` is quoted. Every item is a
property of the repository as it stands, not a hedge.

---

## 1. The reference set is model-generated, not human annotation

`reports/annotation/qasper_dev_300_full_context/annotator_a/completed.jsonl` —
the 200 labels every headline number is scored against — was produced by a
language model (Claude Opus 5) reading the full retrieved context against
`docs/ANNOTATION_GUIDELINES.md`. It is not a human annotation pass, and its
`PROVENANCE.md` says so.

**What this costs.** The evaluation is a *consistency check between two automated
readings of the same units* — one rule-based (the taxonomy), one instruction-
following (the reference). It does not establish that either matches human
judgement. Any paper claim of the form "the taxonomy agrees with human
annotators" is **not** supported.

**What partially mitigates it.** 22 units in the earlier package carry genuine
human labels, and the reference set agrees with them on 20/22 (kappa 0.7412).
With n=22 — below the repository's own `MIN_N_FOR_INFERENCE = 30` — this is
directional evidence, not validation.

**What would fix it.** One human pass over the same 200 full-context units, from
an annotator who has not seen the reference labels, scored with
`scripts/score_annotations.py`.

## 2. No inter-annotator agreement exists for the full-context package

The kappa of 0.8365 comes from two passes over the **truncated** package. Only
one pass exists over the corrected package, so the reference set has no agreement
statistic of its own. Reporting 0.8365 as the reliability of the reference set
would be wrong.

## 3. The annotated run uses an extractive control, not a language model

The generator for `qasper_dev_300` is `MockExtractiveLLM`, which copies the
highest-overlap sentence from retrieved context. Consequences:

- `hallucination` has **zero support** in the reference set by construction —
  the control cannot invent content absent from the context. The category is
  therefore untested, and its 8 false positives say more about the rule than
  about generator behaviour.
- `refusal_when_answerable` and `ok_abstained` have zero support as well: the
  control never declines.
- Generation-side categories are exercised on extractive spans, which are
  shorter and more literal than LLM output. Their behaviour on free-form text is
  unmeasured.

## 4. One corpus, one configuration for the annotation study

QASPER dev only, chunk size 256, overlap 32, top-k 5, MiniLM embedder. The
retrieval decomposition is replicated across four corpora, four embedders, five
depths and four chunk sizes; **the taxonomy-validation result is not**. Whether
the evidence-gating improvement holds on Natural Questions or a multi-hop corpus
is untested.

## 5. Thresholds were never re-tuned against the reference set

The v2 thresholds (`answer_f1_ok = 0.6`, `key_fact_recall_ok = 1.0`, etc.) were
set by inspection on a 20-question development fixture and are unchanged. The
reference set was used only to *score*, never to fit. That protects the
comparison from circularity, but it also means the reported accuracy is a floor:
some of the `ok` and `partial_answer` errors in `results.md` §5.2 and §5.4 are
plainly threshold artefacts and would likely shrink under tuning. No tuned
numbers are claimed.

## 6. Rare categories are measured on tiny support

Support in the 200-unit reference set: `partial_answer` 3, `answered_when_unanswerable`
9, `ok` 16, `hallucination` 0, and `no_retrieval` / `ok_abstained` /
`refusal_when_answerable` 0. Per-category F1 on a support of 3 is not a stable
estimate, and the macro F1 that averages over those categories inherits the
instability. The stratified sampler deliberately over-samples rare modes relative
to the population, so these supports reflect the *taxonomy's* proposed
distribution, not the corpus.

## 7. Stage attribution is a declared mapping, not a causal claim

`STAGE_ATTRIBUTION` maps each category to `retrieval`, `generation` or `none`.
The repository's own summary states that this is a declared mapping and that a
controlled oracle-context ablation would be required for a causal claim. No such
ablation exists here.

## 8. The generation replay uses very small models

Qwen2.5-0.5B-Instruct and SmolLM2-360M-Instruct, chosen because no API key was
available. Absolute accuracy is low even with complete evidence (18.2% / 13.6%),
n=150 split across strata, and the two runs are not powered to compare the
models. No hallucination rate, faithfulness benchmark or model ranking is
claimed.

## 9. Retrieval-side caveats carried over from the earlier study

- Magnitude of the granularity gap depends strongly on retrieval depth (NQ:
  57.3 pp at k=1 → 7.7 pp at k=20).
- Four embedders, all small and all English.
- Contamination is mitigated, not eliminated — NQ and both multi-hop corpora
  derive from Wikipedia.
- Approximate nearest-neighbour search means fine-grained aggregates reproduce to
  ≤0.001, not bit-exactly.
- `C ≤ B ≤ A` holds by construction; the finding is the *magnitude* and its
  consequence for attribution, not the inequality.

## 10. Not a deployed system

Containerized, instrumented and CI-tested, but never run at production scale or
under production load. Latency figures (15.4 ms mean) come from an offline
deterministic configuration.

---

## Remaining limitations and future work

*Updated 27 December 2026. This section replaces a task list of 2 September 2026.*

The current manuscript, *Whose evidence counts? Reference construction as a measurement problem in
evidence-level retrieval evaluation*, is submitted to *Information Processing & Management* (IP&M).
It has not been accepted or published. Every figure below comes from the public files linked beside it.

### Work completed since 2 September 2026

| Work | Result and scope | Source |
|---|---|---|
| Human annotation of the 200 full-context units | Done by one annotator, the author. 43 units were reviewed again after an audit against the guidelines. The evidence gate agrees with the final labels on 0.700 of the units, the document gate on 0.600 | [human_validation_final.md](human_validation_final.md) |
| Threshold ablation on a held-out half | 144 configurations. The evidence gate moves only from 0.730 to 0.750, so the rules are a larger problem than the thresholds | [Human-reviewed attribution study](../EARLIER_STUDY_2026-09.md#human-reviewed-attribution-study) |
| Oracle-evidence control | 150 questions, one small generator; a replication of published work | [Oracle-evidence control](../EARLIER_STUDY_2026-09.md#oracle-evidence-control-a-replication) |
| Gold-span completeness adjudication | 97 of 133 units read by the author; the answer was derivable from the retrieved text in 7 | [Gold-span completeness audit](../EARLIER_STUDY_2026-09.md#gold-span-completeness-audit) |
| Related work | Targeted review, not a systematic one | [literature_review.md](literature_review.md) |
| Release of the annotation package | Archived with a checksum on Zenodo | [10.5281/zenodo.22879569](https://doi.org/10.5281/zenodo.22879569) |
| Study of evidence references | 2,197 QASPER and 1,278 Natural Questions questions, several evidence references, cluster-level tests and random-gold controls | [Study of November 2026](../../studies/reference_sensitivity_2026-11/README.md) |

### Remaining methodological limitations

**Failure-attribution study (September 2026)**

- **One annotator.** The author made all 200 labels. There is no inter-annotator agreement, and the
  audit told the annotator which units to review again and why. This is agreement with a guided
  expert reading, not independent validation.
- **Pilot labels.** 22 of the 200 labels come from a pilot on a truncated display and were never
  judged again on the full context.
- **Generation-side categories are not validated.** The annotated run uses an extractive control, not
  a language model. `hallucination`, `refusal_when_answerable` and `ok_abstained` have no support in
  the final human labels, and macro F1 over the taxonomy is only 0.48.
- **One corpus and one configuration.** QASPER dev, 256-token chunks, top-5, MiniLM.
- **Stage attribution is still a declared mapping.** The oracle-evidence control has 150 questions,
  one small model and no sham control, and two of its three strata have very few discordant pairs.

**Study of evidence references (public release of 28 November 2026)**

- **One adjudicator for derivability.** The 7 of 133 units rest on the author's judgement, with no
  reliability estimate. 36 units were never read by a person; allowing for them gives about 5–7%.
  The check covers QASPER only.
- **Evidence that no annotator marked stays invisible.** Comparing annotators can only show evidence
  that at least one of them marked.
- **The controls have limits.** Part of the gain from the other annotators' evidence is mechanical and
  part reflects proximity. The controls do not show that models recognise valid evidence as such.
- **Two corpora and mainly one chunk size.** The main results use 256-token chunks. Sizes of 128 and
  512 tokens were tested only on subsets of 290 and 300 questions, with three models.
- **Small models.** The models in this release that cover the full samples have 22M–38M parameters. It
  contains no language-model reranker.
- **Multiple comparisons.** Holm correction is applied within each corpus and reference, not across
  all analyses.
- **No measurement of answer quality.** The study measures retrieval only.

### Optional future experiments

None of these has been carried out, and the results above are stated without them.

- An independent second annotation of the 200 attribution units, to measure inter-annotator agreement.
- An independent second adjudication of all 133 derivability units, and a blinded repeat by the author.
  Both protocols are ready in
  [`annotation_protocol/`](../../studies/reference_sensitivity_2026-11/annotation_protocol/).
- The attribution study on a second corpus.
- An annotated run with a real language model as generator, so that the generation-side categories can
  be tested.
- A larger oracle-evidence experiment with a sham control.
- More corpora with several annotators per question, and other chunk sizes on the full samples.

### Claims the current manuscript does not make

- It does not propose a retrieval method or rank retrievers for practical use.
- It does not claim that the author's labels were independently validated.
- It does not claim that the failure taxonomy, or any generation-side category, is validated.
- It does not claim that a different evidence reference changes the quality of generated answers.
- It does not claim that the size of the effects holds for other corpora, or that model differences
  narrow in the same way at other chunk sizes.
- It does not claim that TrustRAG is a production system.
