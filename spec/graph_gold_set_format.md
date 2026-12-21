# Graph Evaluation Gold Sets

`business_core.graph_evaluation.GraphGoldSet` defines the versioned JSON annotation
contract for graph extraction and retrieval evaluation. A revision pins the graph scope,
graph snapshot, source-file SHA-256 values, annotation protocol, review metadata, and
examples. `save_graph_gold_set` creates a new file atomically and refuses to overwrite
an existing revision. Store revisions under distinct paths, such as
`<dataset-id>-v<revision>.json`.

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
These fields preserve the claimed review record. They do not independently verify the
reviewer's identity or the semantic correctness of labels. Entity types and explicit
aliases are preserved in the annotation set and are scored independently of name-level
entity P/R/F1.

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

Locator rates measure **containment coverage**, not exact localization. A wider
predicted page/block/character range that encloses the gold range counts as a
coverage hit; exact localization (equal spans) is not what these metrics claim.
Entity evidence coverage requires the entity to have been predicted; evidence for
an unpredicted entity is not a hit and remains in the denominator. All undefined
rates and averages are reported as `None` (`null` in serialized JSON) rather than
zero: Recall@k/MRR when no query is answerable, no-answer empty-return rate when
there are no complete no-answer queries, locator coverage when no evidence item is
evaluated, and endpoint coverage when there are no predicted endpoints.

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
containment coverage, retrieval metrics, duplicate-edge counts, self-loop counts, and
relation-endpoint coverage. Duplicate relation detection keeps distinct supplied
endpoint identities separate, and self-loop/endpoint checks compare supplied endpoint
IDs when available so two same-name entities with distinct IDs are not treated as the
same endpoint. A self-loop absent from the labels is reported as unmatched to gold,
not automatically as a false positive when annotations are targeted. When no retrieval
queries are annotated, retrieval is marked `not_evaluated_no_queries` rather than
reporting zero-quality metrics. These evaluator tests use synthetic fixtures and three
real search traces for pipeline validation; their wider chunk page ranges exercise
containment coverage and are not exact-localization results. They are not a manually
reviewed real corpus gold set and do not establish corpus-level name or type accuracy,
entity-resolution accuracy, or evidence-entailment rates.
