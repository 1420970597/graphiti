# Graph Evaluation Gold Sets

`business_core.graph_evaluation.GraphGoldSet` defines the versioned JSON annotation
contract for graph extraction and retrieval evaluation. A revision pins the graph scope,
graph snapshot, source-file SHA-256 values, annotation protocol, review metadata, and
examples. `save_graph_gold_set` creates a new file atomically and refuses to overwrite
an existing revision. Store revisions under distinct paths, such as
`<dataset-id>-v<revision>.json`. `load_graph_gold_set` bounds reads to files no larger
than the 32 MiB `MAX_GRAPH_GOLD_SET_BYTES` limit and rejects oversized files before
parsing. `save_graph_gold_set` enforces the same limit on the serialized UTF-8 bytes
before creating any target or temporary file.

Each example records its split, input modality, evaluation scope, source documents,
entity annotations, relation annotations, and retrieval queries. Modality and scope
values are caller-defined labels, with common strata such as `pdf_text` or `ocr` and
`single_chunk`, `cross_chunk`, or `cross_document`. Each entity and relation carries one
or more source locators. Locators identify the source file by SHA-256 and use physical
PDF page indexes, source block ranges, character ranges, or structured table-row
identities from `SourceLocator`. Schema validation rejects duplicate source-document
IDs, examples referencing unknown documents, duplicate annotation or query IDs,
relations or queries referencing unknown entities or relations, and aliases that are
ambiguous or conflict with a canonical entity name.

Set `annotation_completeness` to `exhaustive` only after every in-scope entity and
relation has been reviewed. Targeted annotations remain useful for focused recall and
retrieval checks, but the evaluator marks entity and relation precision/recall as
diagnostic when any selected example is not exhaustive. A retrieval query's
`relevance_complete` flag separately states whether its full relevant result set has
been labeled. Without that flag, Recall@k reports coverage of known relevant items only.

Evaluation requires `status='reviewed'`, review timestamps and reviewer identifiers.
A reviewed revision must also contain at least one entity, relation, or retrieval-query
annotation; draft revisions may remain unannotated. These fields preserve the claimed
review record. They do not independently verify the
reviewer's identity or the semantic correctness of labels. Classification metrics are
valid only when every selected example is exhaustive and at least one entity or relation
classification item is present in the gold labels or predictions. An exhaustive negative
selection with no gold classification annotations but false-positive predictions has
valid precision `0.0` (recall and F1 remain `null` because the gold count is zero); an
incomplete negative selection remains diagnostic. When both gold and predicted
classification counts are zero, classification rates remain `null`,
`classification_metrics_are_valid` is `False`, and the serialized report marks
`classification_metric_status` as `not_evaluated_no_annotations` rather than treating an
empty annotation set as valid accuracy; retrieval-only gold sets still evaluate
retrieval. Entity types and explicit aliases are preserved in the annotation set and are
scored independently of name-level entity P/R/F1.

`evaluate_graph_gold_set` accepts predictions keyed by each selected `example_id`,
including an empty prediction for examples that produced no facts. Each prediction
contains entities, relation triples, and optional entity evidence locators. An entity
may be a legacy name string or `EntityPrediction(name, entity_type, entity_id,
evidence)`. Strings and `entity_type=None` are untyped predictions: they retain
ordinary name-level scoring but receive no type credit. Blank type strings are
invalid. Entity names use the same Unicode compatibility, whitespace, case-fold,
and explicit-alias normalization as the name metric. Type labels use Unicode
compatibility, whitespace, and case-fold normalization only; no fuzzy matching or
implicit type aliases are applied.

Duplicate same-name gold entities keep distinct `entity_id` annotations and keep
their full multiplicity in all denominators, including entity evidence. When a
prediction supplies an `entity_id`, identity-sensitive metrics (entity matching,
entity types, entity evidence, relation matching, relation endpoint coverage, and
self-loop detection) require it to match the same-name gold annotation's `entity_id`. When gold contains duplicate same-name entities, a prediction without an
`entity_id` is ambiguous and cannot match an arbitrary duplicate for those
identity-sensitive metrics. Legacy predictions without an `entity_id` remain matchable
by name only for unambiguous gold names, and allocation is always one-to-one. Entity
evidence can be supplied per prediction via `EntityPrediction.evidence` or through
`entity_evidence` keyed by an entity ID or normalized entity name; each supplied
evidence entry is allocated to at most one prediction.

For each annotated retrieval query, `ranked_retrieval_ids` must contain the ordered
gold relation annotation IDs matched to the returned graph edges. It must be a
sequence of non-empty string IDs; a bare string or bytes ranking is rejected.
Metrics are computed per example and aggregated by counts, so the same normalized
entity name, entity name/type pair, or relation triple repeated within or across
examples keeps its multiplicity rather than collapsing into one global set member.
Entity and relation evidence-locator hits are matched one-to-one between gold and
predicted items, so one prediction cannot cover multiple duplicate gold relations or
entities. A relation or entity locator hit requires an identical source-file hash,
a predicted range containing every page/block/char range annotated on the gold
locator, matching table-row fields when specified, and an identical `section_path`
when the gold locator specifies one.

Locator rates in `evidence_locators` and `entity_evidence_locators` measure
**containment coverage**, not exact localization. A wider predicted
page/block/character range that encloses the gold range counts as a coverage hit,
and one prediction can match a gold annotation by covering only one of several
annotated source files. Those original `hits`, `evaluated_items`, `hit_rate`, and
compatibility-property semantics remain unchanged.

The separate `evidence_locator_sources` (relations) and
`entity_evidence_locator_sources` (entities) metrics close those two blind spots.
They use the same entity/relation identity rules and one-to-one maximum matching per
example as the other metrics, so one prediction cannot be scored more than once
against duplicate gold annotations, and two different predictions cannot be
stitched together to satisfy one gold annotation. Each metric reports:

- `full_source_hits` and `full_source_hit_rate`: a single matched prediction has
  at least one locator satisfying the original containment rule for a gold locator
  in **every** distinct source-file SHA-256 annotated on the gold item.
- `exact_hits` and `exact_hit_rate`: a single matched prediction has at least one
  locator in every distinct annotated source file with the same file hash and kind,
  strictly equal range on each gold-specified page/block/character dimension, and
  equal gold-specified structural fields such as `section_path`, `table_index`,
  `row_index`, and other declared locator fields. Dimensions the gold locator does
  not specify are not penalized.
- `multi_file_evaluated_items`, `multi_file_full_source_hits`,
  `multi_file_full_source_hit_rate`, `multi_file_exact_hits`, and
  `multi_file_exact_hit_rate`: the explicit subset of gold annotations whose
  evidence spans at least two distinct file SHA-256 values. Multiple pages or
  locators within one file hash are not multi-file, and distinct annotations remain
  distinct even when they share an identity key or source UUID. Counts are
  aggregated per example and undefined rates are reported as `None` (`null` in
  serialized JSON) when their denominator is zero.

These source-completeness and exact-localization metrics only test locator
localization and annotated source coverage under caller-supplied labels. They do not
establish semantic correctness, fact correctness, evidence entailment, or the
existence of a real manually reviewed gold corpus.

Entity evidence coverage requires the entity to have been predicted; evidence for
an unpredicted entity is not a hit and remains in the denominator. All undefined
rates and averages are reported as `None` (`null` in serialized JSON) rather than
zero: Recall@k/MRR when no query is answerable, no-answer empty-return rate when
there are no complete no-answer queries, locator coverage or source metrics when no
evidence item is evaluated, and endpoint coverage when there are no predicted
endpoints.

The separate `metrics.entity_types` result contains:

- `correct`: exact normalized name/type multiset matches.
- `incorrect`: name-matched predictions whose supplied type differs or whose type is
  missing.
- `untyped`: every prediction without a type, including predictions that also
  contribute to `incorrect` or `extra`; this overlaps other counts and is not additive.
- `missing`: gold entities without a name-matched prediction.
- `extra`: predictions without a name-matched gold entity.
- `predicted`, `gold`, `precision`, `recall`, and `f1`: normalized name/type-pair
  classification over all predictions and gold entities. Wrong or untyped types and
  missing or extra entities therefore reduce the corresponding scores rather than being
  hidden by a correct name match.

A query may have an empty `relevant_relation_ids` set only when `relevance_complete` is
`True`, marking a complete no-answer query. `query_count` counts every evaluated query.
`scored_query_count` counts answerable queries (those with at least one relevant
relation); Recall@k and MRR average only over those queries.
`no_answer_query_count`, `no_answer_empty_return_count`, and
`no_answer_empty_return_rate` track complete no-answer queries, where an empty ranked
list is a correct empty return and any ranked result is a false-positive return.
Undefined rates are reported as `None` (`null` in serialized JSON) rather than measured
zero: Recall@k and MRR are `None` when `scored_query_count` is zero, and
`no_answer_empty_return_rate` is `None` when `no_answer_query_count` is zero.

The report includes the gold-set content hash, selected split/modality/scope, name-
and type-level entity metrics, relation metrics, entity and relation evidence-locator
containment coverage, the separate source-completeness and exact-localization
locator metrics, retrieval metrics, duplicate-edge counts, self-loop counts, and
relation-endpoint coverage. The serialized report retains the existing keys and
adds `metrics.evidence_locator_sources` and
`metrics.entity_evidence_locator_sources`. Duplicate relation detection keeps
distinct supplied endpoint identities separate, and self-loop/endpoint checks
compare supplied endpoint
IDs when available so two same-name entities with distinct IDs are not treated as the
same endpoint. A self-loop absent from the labels is reported as unmatched to gold,
not automatically as a false positive when annotations are targeted. When no retrieval
queries are annotated, retrieval is marked `not_evaluated_no_queries` rather than
reporting zero-quality metrics. These evaluator tests use synthetic fixtures and three
real search traces for pipeline validation; their wider chunk page ranges exercise
containment coverage and are not exact-localization results. They are not a manually
reviewed real corpus gold set and do not establish corpus-level name or type accuracy,
entity-resolution accuracy, or evidence-entailment rates.

## Stratification, annotation protocol, and review calibration metadata

`GraphGoldSet` accepts optional `stratification`, `annotation_protocol`, and
`review_calibration_records` fields; existing revisions that omit them remain valid.
`stratification` (`GoldStratification`) declares:

- `split_roles`: `GoldSplitRole(split, role)` entries with `role` equal to `tuning` or
  `held_out`. When present, this mapping must declare every split used by an example
  and must not reference unused splits, so tuning and held-out splits remain
  explicitly separated. Every split has exactly one role.
- `required_modalities` and `required_scopes`: unique stratum labels using the same
  lowercase identifier pattern as example `modality` and `scope` fields. Callers can
  declare labels such as `pdf_text`/`ocr` and `single_chunk`/`cross_chunk`/
  `cross_document` (or caller-defined single-book/cross-book labels). Declared
  requirements are metadata; missing labels are reported rather than treated as
  present coverage.

`evaluate_graph_gold_set` accepts an optional `split_role='tuning'|'held_out'`
selection filter, which requires declared `split_roles`. The report and serialized
`selection` retain the selected role. `report.stratification` (and serialized
`stratification`) reports `declared`, `split_roles`, required labels,
`missing_required_modalities`, `missing_required_scopes`, per-cell
`(split, split_role, modality, scope)` example/entity/relation/query counts sorted
deterministically, tuning/held-out/unassigned example counts, and
`required_strata_complete` (`null` when no requirements are declared). These are
coverage counts only, not accuracy or completeness claims for the corpus.

`annotation_protocol` (`GoldAnnotationProtocol`) is a structured, versioned protocol
whose required nonblank text fields define `entity_type_rules`,
`relation_triple_rules`, `evidence_span_rules` (including supporting ranges/pages),
`normalization_rules`, `entailment_rules`, and `adjudication_rules`. Its `version`
must equal the existing `annotation_protocol_version`. A gold set without the
structured object remains readable, but its serialized report marks the protocol
status as `version_only_not_a_review_verification`; even a structured protocol does
not independently verify reviewer identity, reviewer conduct, or label correctness.

`review_calibration_records` (`GoldReviewCalibrationRecord`) records caller-supplied
human review calibration metadata: unique `calibration_id`, `reviewer`,
`protocol_version` matching `annotation_protocol_version`, timezone-aware
`reviewed_at` not preceding `created_at`, nonempty unique `example_ids` present in the
gold set, `reviewed_annotation_count >= 1`, `corrected_annotation_count >= 0`
with `corrected_annotation_count <= reviewed_annotation_count`, and nonblank
`notes`. The report exposes a deterministic `review_calibration` summary with record
count, reviewed/uncalibrated example counts for the whole gold set and selected
evaluation subset, summed reviewed/corrected annotation counts, and record details.
The record is a declarative audit trail only; the evaluator does not verify reviewers
or treat calibration counts as accuracy, agreement, or approval.

## Caller-labeled normalization and entailment reporting

`EntityPrediction.entity_id` remains the optional canonical gold-identity claim used
for identity-sensitive matching. The separate `metrics.entity_normalization` result
scores those claims deterministically for GraphGoldSet predictions whose normalized
name (including explicit entity aliases) matches at least one gold entity:

- `correct`: supplied `entity_id` belongs to a same-name gold entity.
- `incorrect`: supplied `entity_id` does not belong to any same-name gold entity.
- `unprovided`: name-matched prediction without an `entity_id` and with unique gold
  identity for that name.
- `ambiguous`: name-matched prediction without an `entity_id` when duplicate gold
  entities share the normalized name.
- `unmatched`: prediction whose normalized name matches no gold entity.
- `evaluated_items`: `correct + incorrect`; `accuracy` is `correct / evaluated_items`
  and is `null` when no prediction supplied an identity claim.

`RelationTriple.evidence_entailment` accepts only `entailed`, `not_entailed`,
`ambiguous`, or `None` and is caller-supplied adjudication. The separate
`metrics.evidence_entailment` result evaluates only gold-matched predicted relations
(one-to-one by normalized relation identity, preferring labeled duplicates within
gold multiplicity): `entailed`, `not_entailed`, and `ambiguous` counts;
`evaluated_items` is their sum; `entailed_rate` is `entailed / evaluated_items` and
is `null` without labels; `unlabeled` counts matched predictions without a label;
`unmatched_labeled` counts labeled predictions that do not match a gold relation;
`labeled_without_evidence` counts matched labeled predictions that supplied no
evidence locators. The serialized status is
`caller_supplied_entailment_labels_only` when labels exist and
`not_evaluated_no_caller_labels` otherwise, while entity normalization is similarly
marked `caller_supplied_identity_labels_only` or
`not_evaluated_no_canonical_ids`. Neither metric runs automatic NLI, checks source
text, proves semantic correctness, or turns synthetic tests into corpus-level
accuracy claims.
