"""Deterministic graph extraction and retrieval evaluation helpers.

The evaluator computes metrics from caller-supplied labels. It does not judge whether
labels are correct or replace domain review of an evaluation corpus.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from business_core.documents import SourceLocator

MetricLabel = TypeVar('MetricLabel', bound=Hashable)
MAX_GRAPH_GOLD_SET_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    true_positive: int
    predicted: int
    gold: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True, slots=True)
class EntityTypeMetrics:
    """Entity type correctness with name-matching diagnostics.

    ``incorrect`` includes name-matched predictions with a wrong or missing type.
    ``untyped`` counts all predictions without a type, including untyped predictions
    that also contribute to ``incorrect`` or ``extra``; it is not an additive category.
    ``missing`` counts gold entities without a name-matched prediction, and ``extra``
    counts predictions without a name-matched gold entity. Precision, recall, and F1
    score normalized (name, type) pairs over all predictions and gold entities, so
    wrong, missing, untyped, and extra predictions do not receive type credit.
    """

    correct: int
    incorrect: int
    untyped: int
    missing: int
    extra: int
    predicted: int
    gold: int
    precision: float | None
    recall: float | None
    f1: float | None


@dataclass(frozen=True, slots=True)
class EvidenceLocator:
    file_sha256: str
    locator: SourceLocator

    def __post_init__(self) -> None:
        if not re.fullmatch(r'[0-9a-f]{64}', self.file_sha256):
            raise ValueError('file_sha256 must be a lowercase SHA-256 digest')
        if not any(
            value is not None
            for value in (
                self.locator.page_start,
                self.locator.block_start,
                self.locator.char_start,
            )
        ):
            raise ValueError('evidence locator must include a page, block, or character range')


@dataclass(frozen=True, slots=True)
class RelationTriple:
    subject: str
    predicate: str
    object: str
    evidence: tuple[EvidenceLocator, ...] = ()
    subject_entity_id: str | None = None
    object_entity_id: str | None = None


@dataclass(frozen=True, slots=True)
class EntityPrediction:
    """A predicted entity with optional type, gold-annotation identity, and evidence."""

    name: str
    entity_type: str | None = None
    entity_id: str | None = None
    evidence: tuple[EvidenceLocator, ...] = ()


@dataclass(frozen=True, slots=True)
class GraphExamplePrediction:
    entities: tuple[str | EntityPrediction, ...] = ()
    relations: tuple[RelationTriple, ...] = ()
    entity_evidence: Mapping[str, tuple[EvidenceLocator, ...]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    """Ranked retrieval outcome for one query.

    An empty relevant_source_ids set is allowed only when relevance_complete is True,
    marking a complete no-answer query. Such queries are excluded from Recall@k/MRR
    averages and tracked separately by the no-answer metrics in RetrievalMetrics.
    """

    query_id: str
    relevant_source_ids: frozenset[str]
    ranked_source_ids: tuple[str, ...]
    relevance_complete: bool = False

    def __post_init__(self) -> None:
        if not self.query_id:
            raise ValueError('query_id must not be empty')
        if any(not value for value in self.relevant_source_ids):
            raise ValueError('relevant source ids must not be empty strings')
        if not self.relevant_source_ids and not self.relevance_complete:
            raise ValueError(
                'each retrieval case must have at least one relevant source id '
                'unless relevance_complete is True'
            )
        _validate_ranked_retrieval_ids(self.ranked_source_ids)


@dataclass(frozen=True, slots=True)
class LocatorHitMetrics:
    """Containment-coverage counts for source locators.

    A covered item requires the predicted locator to contain every span the gold
    locator specifies (same file, kind, and matching structural fields when present).
    This measures containment coverage, not exact localization: a wider predicted
    range that encloses the gold range counts as covered. ``evaluated_items`` keeps
    duplicate gold annotations in the denominator.
    """

    hits: int
    evaluated_items: int
    hit_rate: float | None

    @property
    def covered_items(self) -> int:
        """Number of gold items covered by a distinct predicted locator match."""
        return self.hits

    @property
    def coverage_rate(self) -> float | None:
        """Containment coverage rate, or ``None`` when nothing was evaluated."""
        return self.hit_rate

    @property
    def evaluated_relations(self) -> int:
        return self.evaluated_items

    @property
    def evaluated_entities(self) -> int:
        return self.evaluated_items


@dataclass(frozen=True, slots=True)
class SourceLocatorMetrics:
    """One-to-one source completeness and exact localization across annotated files.

    ``full_source_*`` require one matched prediction to contain at least one gold
    locator in every distinct source file annotated on the gold item. ``exact_*``
    require one matched prediction to have an exact locator in every annotated source
    file, matching file, kind, every gold-specified page/block/character interval, and
    gold-specified structural fields. Gold-unspecified dimensions are not penalized.
    ``multi_file_*`` restrict the denominator to annotations spanning at least two
    distinct file SHA-256 values. Undefined rates are ``None`` (serialized as null).
    These metrics measure locator localization and source completeness only; they do
    not establish semantic correctness or real manually reviewed gold labels.
    """

    full_source_hits: int
    evaluated_items: int
    full_source_hit_rate: float | None
    exact_hits: int
    exact_hit_rate: float | None
    multi_file_evaluated_items: int
    multi_file_full_source_hits: int
    multi_file_full_source_hit_rate: float | None
    multi_file_exact_hits: int
    multi_file_exact_hit_rate: float | None

    @property
    def evaluated_relations(self) -> int:
        return self.evaluated_items

    @property
    def evaluated_entities(self) -> int:
        return self.evaluated_items

    @property
    def full_hit_rate(self) -> float | None:
        return self.full_source_hit_rate

    @property
    def multi_file_full_hit_rate(self) -> float | None:
        return self.multi_file_full_source_hit_rate


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Ranked retrieval metrics.

    query_count counts every evaluated query, including complete no-answer queries.
    scored_query_count counts queries with at least one relevant source id; Recall@k
    and mean reciprocal rank average over those queries only. Complete no-answer
    queries are summarized by no_answer_query_count and
    no_answer_empty_return_count (and rate), where an empty ranked list is a correct
    empty return. This avoids treating an empty relevance denominator as recall 1.0.
    Undefined averages and rates are reported as None: Recall@k and mean reciprocal
    rank when scored_query_count is zero, and no_answer_empty_return_rate when
    no_answer_query_count is zero.
    """

    query_count: int
    scored_query_count: int
    no_answer_query_count: int
    no_answer_empty_return_count: int
    no_answer_empty_return_rate: float | None
    recall_at_k: Mapping[int, float | None]
    mean_reciprocal_rank: float | None


@dataclass(frozen=True, slots=True)
class GraphEvaluationReport:
    entities: ClassificationMetrics
    relations: ClassificationMetrics
    evidence_locators: LocatorHitMetrics
    entity_evidence_locators: LocatorHitMetrics
    retrieval: RetrievalMetrics
    entity_types: EntityTypeMetrics | None = None
    evidence_locator_sources: SourceLocatorMetrics | None = None
    entity_evidence_locator_sources: SourceLocatorMetrics | None = None

    @property
    def evidence_locator_coverage(self) -> LocatorHitMetrics:
        """Relation locator containment coverage, not exact localization."""
        return self.evidence_locators

    @property
    def entity_evidence_locator_coverage(self) -> LocatorHitMetrics:
        """Entity locator containment coverage, not exact localization."""
        return self.entity_evidence_locators


@dataclass(frozen=True, slots=True)
class GraphStructureMetrics:
    predicted_relation_count: int
    duplicate_relation_count: int
    self_loop_count: int
    self_loops_unmatched_to_gold: int
    relation_endpoint_count: int
    endpoints_missing_from_entity_set: int
    endpoint_entity_coverage: float | None


@dataclass(frozen=True, slots=True)
class _EntityRecord:
    key: str
    entity_id: str | None = None
    entity_type: str | None = None
    evidence: tuple[EvidenceLocator, ...] = ()


_RelationEndpointKey = tuple[str, str, str | None]
_RelationKey = tuple[_RelationEndpointKey, str, _RelationEndpointKey]


@dataclass(frozen=True, slots=True)
class _ExampleMetrics:
    entities: ClassificationMetrics
    relations: ClassificationMetrics
    evidence_locators: LocatorHitMetrics
    entity_evidence_locators: LocatorHitMetrics
    evidence_locator_sources: SourceLocatorMetrics
    entity_evidence_locator_sources: SourceLocatorMetrics
    entity_types: EntityTypeMetrics | None
    gold_relation_keys: tuple[_RelationKey, ...]
    predicted_relation_keys: tuple[_RelationKey, ...]


class GoldSourceDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    document_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    file_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source_format: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')


class GoldEntityAnnotation(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    entity_id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=500)
    entity_type: str = Field(min_length=1, max_length=200)
    aliases: tuple[str, ...] = ()
    evidence: tuple[EvidenceLocator, ...] = Field(min_length=1)


class GoldRelationAnnotation(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    relation_id: str = Field(min_length=1, max_length=200)
    subject_entity_id: str = Field(min_length=1, max_length=200)
    predicate: str = Field(min_length=1, max_length=300)
    object_entity_id: str = Field(min_length=1, max_length=200)
    evidence: tuple[EvidenceLocator, ...] = Field(min_length=1)


class GoldRetrievalQuery(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    query_id: str = Field(min_length=1, max_length=200)
    query: str = Field(min_length=1, max_length=4_000)
    relevant_relation_ids: tuple[str, ...] = ()
    relevance_complete: bool = False

    @model_validator(mode='after')
    def validate_relevance(self) -> GoldRetrievalQuery:
        if not self.relevant_relation_ids and not self.relevance_complete:
            raise ValueError(
                'incomplete retrieval queries require at least one relevant relation id'
            )
        return self


class GraphGoldExample(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    example_id: str = Field(min_length=1, max_length=200)
    split: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')
    modality: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')
    scope: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')
    annotation_completeness: Literal['targeted', 'exhaustive'] = 'targeted'
    document_ids: tuple[str, ...] = Field(min_length=1)
    entities: tuple[GoldEntityAnnotation, ...] = ()
    relations: tuple[GoldRelationAnnotation, ...] = ()
    retrieval_queries: tuple[GoldRetrievalQuery, ...] = ()


class GraphGoldSet(BaseModel):
    """Reviewed labels and evaluation metadata for a pinned graph corpus snapshot."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    format: str = Field(default='graphiti-graph-gold-set', pattern=r'^graphiti-graph-gold-set$')
    schema_version: Literal[1] = 1
    dataset_id: str = Field(min_length=1, max_length=200)
    revision: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=500)
    annotation_protocol_version: str = Field(min_length=1, max_length=100)
    status: Literal['draft', 'reviewed']
    created_at: datetime
    reviewed_at: datetime | None = None
    reviewed_by: tuple[str, ...] = ()
    graph_scope: str = Field(min_length=1, max_length=200)
    graph_snapshot_id: str | None = Field(default=None, max_length=300)
    source_documents: tuple[GoldSourceDocument, ...] = Field(min_length=1)
    predicate_aliases: tuple[tuple[str, str], ...] = ()
    examples: tuple[GraphGoldExample, ...] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_annotations(self) -> GraphGoldSet:
        if self.created_at.tzinfo is None or (
            self.reviewed_at is not None and self.reviewed_at.tzinfo is None
        ):
            raise ValueError('gold set timestamps must include a timezone')
        if self.status == 'reviewed' and (self.reviewed_at is None or not self.reviewed_by):
            raise ValueError('reviewed gold sets require reviewed_at and reviewed_by')
        if self.status == 'draft' and (self.reviewed_at is not None or self.reviewed_by):
            raise ValueError('draft gold sets cannot have review metadata')
        if self.reviewed_at is not None and self.reviewed_at < self.created_at:
            raise ValueError('reviewed_at cannot precede created_at')
        if self.status == 'reviewed' and not any(
            example.entities or example.relations or example.retrieval_queries
            for example in self.examples
        ):
            raise ValueError(
                'reviewed gold sets require at least one entity, relation, '
                'or retrieval query annotation'
            )
        has_retrieval_queries = any(example.retrieval_queries for example in self.examples)
        if has_retrieval_queries and not self.graph_snapshot_id:
            raise ValueError('retrieval labels must pin graph_snapshot_id')

        documents = {document.document_id: document for document in self.source_documents}
        if len(documents) != len(self.source_documents):
            raise ValueError('source document ids must be unique')
        examples = {example.example_id: example for example in self.examples}
        if len(examples) != len(self.examples):
            raise ValueError('example ids must be unique')

        entity_ids: set[str] = set()
        relation_ids: set[str] = set()
        query_ids: set[str] = set()
        query_relation_ids: list[str] = []
        for example in self.examples:
            if len(set(example.document_ids)) != len(example.document_ids):
                raise ValueError(f'document ids must be unique in example {example.example_id}')
            if any(document_id not in documents for document_id in example.document_ids):
                raise ValueError(f'example {example.example_id} references an unknown document')
            example_entity_ids = {entity.entity_id for entity in example.entities}
            if len(example_entity_ids) != len(example.entities):
                raise ValueError(f'entity ids must be unique in example {example.example_id}')
            for entity in example.entities:
                if entity.entity_id in entity_ids:
                    raise ValueError(f'entity ids must be unique: {entity.entity_id}')
                entity_ids.add(entity.entity_id)
                self._validate_evidence(entity.evidence, documents, example.document_ids)
            for relation in example.relations:
                if relation.relation_id in relation_ids:
                    raise ValueError(f'relation ids must be unique: {relation.relation_id}')
                relation_ids.add(relation.relation_id)
                if (
                    relation.subject_entity_id not in example_entity_ids
                    or relation.object_entity_id not in example_entity_ids
                ):
                    raise ValueError(
                        f'relation {relation.relation_id} references an unknown entity'
                    )
                self._validate_evidence(relation.evidence, documents, example.document_ids)
            example_relation_ids = {relation.relation_id for relation in example.relations}
            for query in example.retrieval_queries:
                if query.query_id in query_ids:
                    raise ValueError(f'retrieval query ids must be unique: {query.query_id}')
                query_ids.add(query.query_id)
                if not set(query.relevant_relation_ids) <= example_relation_ids:
                    raise ValueError(
                        f'retrieval query {query.query_id} references a relation outside its example'
                    )
                query_relation_ids.extend(query.relevant_relation_ids)

        unknown_relation_ids = set(query_relation_ids) - relation_ids
        if unknown_relation_ids:
            raise ValueError(
                f'retrieval query references unknown relations: {sorted(unknown_relation_ids)}'
            )
        entities_with_canonical = [
            (entity, normalize_label(entity.name))
            for example in self.examples
            for entity in example.entities
        ]
        canonical_names = {canonical for _, canonical in entities_with_canonical}
        aliases: dict[str, str] = {}
        for entity, canonical in entities_with_canonical:
            for alias in entity.aliases:
                key = normalize_label(alias)
                if key in canonical_names and key != canonical:
                    raise ValueError(f'entity alias conflicts with a canonical name: {alias}')
                prior = aliases.get(key)
                if prior is not None and prior != canonical:
                    raise ValueError(f'entity alias is ambiguous: {alias}')
                aliases[key] = canonical
        predicate_alias_keys = [normalize_label(alias) for alias, _ in self.predicate_aliases]
        if len(set(predicate_alias_keys)) != len(predicate_alias_keys):
            raise ValueError('predicate aliases must be unique')
        return self

    @staticmethod
    def _validate_evidence(
        evidence: Sequence[EvidenceLocator],
        documents: Mapping[str, GoldSourceDocument],
        example_document_ids: Sequence[str],
    ) -> None:
        allowed_hashes = {
            documents[document_id].file_sha256 for document_id in example_document_ids
        }
        if any(locator.file_sha256 not in allowed_hashes for locator in evidence):
            raise ValueError('evidence must reference a document listed by its example')


@dataclass(frozen=True, slots=True)
class VersionedGraphEvaluationReport:
    dataset_id: str
    revision: int
    gold_set_sha256: str
    split: str | None
    modality: str | None
    scope: str | None
    example_count: int
    query_count: int
    classification_metrics_are_valid: bool
    retrieval_relevance_is_complete: bool
    structure: GraphStructureMetrics
    metrics: GraphEvaluationReport


def graph_gold_set_sha256(gold_set: GraphGoldSet) -> str:
    canonical = json.dumps(
        gold_set.model_dump(mode='json'),
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def save_graph_gold_set(path: str | Path, gold_set: GraphGoldSet) -> str:
    """Persist a new immutable revision, refusing to overwrite an existing path."""
    target = Path(path)
    payload = (
        json.dumps(
            gold_set.model_dump(mode='json'),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + '\n'
    ).encode('utf-8')
    if len(payload) > MAX_GRAPH_GOLD_SET_BYTES:
        raise ValueError(_gold_set_size_limit_message())
    temporary_path: str | None = None
    try:
        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=f'.{target.name}.', suffix='.tmp', dir=target.parent
        )
        with os.fdopen(file_descriptor, 'wb') as temporary_file:
            temporary_file.write(payload)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.link(temporary_path, target)
        return graph_gold_set_sha256(gold_set)
    except FileExistsError as error:
        raise FileExistsError(
            f'gold set already exists at {target}; save a new revision to a new path'
        ) from error
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)


def load_graph_gold_set(path: str | Path, *, require_reviewed: bool = False) -> GraphGoldSet:
    source = Path(path)
    size_limit_message = _gold_set_size_limit_message()
    if source.stat().st_size > MAX_GRAPH_GOLD_SET_BYTES:
        raise ValueError(size_limit_message)
    with source.open('rb') as file:
        content = file.read(MAX_GRAPH_GOLD_SET_BYTES + 1)
    if len(content) > MAX_GRAPH_GOLD_SET_BYTES:
        raise ValueError(size_limit_message)
    gold_set = GraphGoldSet.model_validate_json(content.decode('utf-8'))
    if require_reviewed and gold_set.status != 'reviewed':
        raise ValueError('evaluation requires a manually reviewed gold set')
    return gold_set


def _gold_set_size_limit_message() -> str:
    return f'gold set file exceeds the {MAX_GRAPH_GOLD_SET_BYTES // (1024 * 1024)} MiB size limit'


def _has_classification_items(metrics: GraphEvaluationReport) -> bool:
    return bool(
        metrics.entities.gold
        or metrics.entities.predicted
        or metrics.relations.gold
        or metrics.relations.predicted
    )


def _validate_ranked_retrieval_ids(values: object) -> tuple[str, ...]:
    if (
        isinstance(values, (str, bytes, bytearray))
        or not isinstance(values, Sequence)
        or any(not isinstance(value, str) or not value for value in values)
    ):
        raise ValueError('ranked retrieval values must be sequences of non-empty string IDs')
    return tuple(values)


def evaluate_graph_gold_set(
    gold_set: GraphGoldSet,
    *,
    predictions_by_example: Mapping[str, GraphExamplePrediction],
    ranked_retrieval_ids: Mapping[str, Sequence[str]] | None = None,
    recall_at: Sequence[int] = (1, 3, 5),
    split: str | None = None,
    modality: str | None = None,
    scope: str | None = None,
) -> VersionedGraphEvaluationReport:
    """Evaluate predictions against reviewed labels pinned to a graph snapshot.

    Classification metrics are valid when every selected example is exhaustively
    annotated and at least one entity or relation classification item exists in the
    gold labels or predictions. An exhaustive negative selection with no gold
    classification items but false-positive predictions therefore reports valid
    precision zero while recall and F1 remain None; incomplete labels keep diagnostic
    semantics. When both gold and predicted classification counts are zero,
    ``classification_metrics_are_valid`` is False and the serialized status is
    ``not_evaluated_no_annotations``; retrieval-only selections remain evaluable.
    Entity and relation metrics are scored per
    example and aggregated by counts, so repeated labels keep their multiplicity
    instead of collapsing into one global set member. Duplicate same-name gold
    entities keep distinct annotation identities: when a prediction supplies an
    ``entity_id``, it must match the same-name gold annotation's ``entity_id`` for
    identity-sensitive metrics (entity matching, entity type, entity evidence,
    relation matching, relation endpoint coverage, and structural endpoint/self-loop
    checks). On duplicate same-name gold entities, a prediction
    without an ``entity_id`` is ambiguous and cannot match an arbitrary duplicate;
    legacy predictions without an identity remain matchable by name only for
    unambiguous gold names, and allocations remain one-to-one. The original
    ``evidence_locators`` and ``entity_evidence_locators`` metrics measure
    containment coverage, not exact localization. The separate
    ``evidence_locator_sources`` and ``entity_evidence_locator_sources`` metrics
    require one matched prediction to cover every distinct annotated source file
    under containment, report strict exact-localization rates across all annotated
    files, and expose explicit multi-file-annotation subset evaluated counts and
    full/exact rates. Those metrics measure locator localization and source
    completeness only; they do not establish semantic correctness or real reviewed
    gold labels. Entity evidence-locator coverage only counts an entity that was
    predicted; unpredicted entities remain in the denominator as misses, and one
    predicted entity can match at most one gold entity. Retrieval recall is complete
    only when every query marks its relevant relation set complete. Ranked IDs must
    use the relation annotation IDs recorded in the gold set and must be sequences,
    never strings. Predictions are required for every selected example, including
    examples with no predicted graph facts. Predicted entities may be legacy strings
    or EntityPrediction objects. Strings and objects without entity_type are untyped:
    they retain normal name-level scoring but receive no type credit. Entity names
    use explicit aliases, while both names and type labels use Unicode, whitespace,
    and case-fold normalization. EntityTypeMetrics reports correct, incorrect,
    untyped, missing, and extra counts separately from name P/R/F1. Undefined rates
    and averages are ``None`` rather than zero.

    A query may have an empty relevant relation set only when relevance_complete is
    True. Recall@k and MRR average only over queries with at least one relevant
    relation; complete no-answer queries are reported separately with an explicit
    correct-empty-return count/rate rather than dividing by an empty denominator.
    """
    if gold_set.status != 'reviewed':
        raise ValueError('evaluation requires a manually reviewed gold set')
    cutoffs = _validate_recall_at(recall_at)

    selected_examples = tuple(
        example
        for example in gold_set.examples
        if (split is None or example.split == split)
        and (modality is None or example.modality == modality)
        and (scope is None or example.scope == scope)
    )
    if not selected_examples:
        raise ValueError('evaluation selection does not match any gold set examples')
    selected_example_ids = {example.example_id for example in selected_examples}
    if set(predictions_by_example) != selected_example_ids:
        raise ValueError('predictions must be provided for exactly the selected examples')

    entity_aliases = {
        alias: entity.name
        for example in selected_examples
        for entity in example.entities
        for alias in entity.aliases
    }
    predicate_aliases = dict(gold_set.predicate_aliases)
    entity_normalizer = _normalizer(entity_aliases)
    predicate_normalizer = _normalizer(predicate_aliases)

    entity_metrics: list[ClassificationMetrics] = []
    entity_type_metrics: list[EntityTypeMetrics] = []
    relation_metrics: list[ClassificationMetrics] = []
    relation_locator_metrics: list[LocatorHitMetrics] = []
    entity_locator_metrics: list[LocatorHitMetrics] = []
    relation_source_locator_metrics: list[SourceLocatorMetrics] = []
    entity_source_locator_metrics: list[SourceLocatorMetrics] = []
    predicted_relation_count = 0
    duplicate_relation_count = 0
    self_loop_count = 0
    self_loops_unmatched_to_gold = 0
    relation_endpoint_count = 0
    endpoints_missing_from_entity_set = 0

    for example in selected_examples:
        prediction = predictions_by_example[example.example_id]
        example_entities = {entity.entity_id: entity for entity in example.entities}
        gold_entity_records = [
            _EntityRecord(
                key=entity_normalizer(entity.name),
                entity_id=entity.entity_id,
                entity_type=normalize_label(entity.entity_type),
                evidence=tuple(entity.evidence),
            )
            for entity in example.entities
        ]
        gold_entity_name_counts, gold_entity_ids_by_name = _gold_identity_index(gold_entity_records)
        predicted_entity_records = _predicted_entity_records(
            prediction.entities,
            prediction.entity_evidence,
            entity_normalizer,
        )
        gold_relations = [
            RelationTriple(
                subject=example_entities[relation.subject_entity_id].name,
                predicate=relation.predicate,
                object=example_entities[relation.object_entity_id].name,
                evidence=relation.evidence,
                subject_entity_id=relation.subject_entity_id,
                object_entity_id=relation.object_entity_id,
            )
            for relation in example.relations
        ]
        example_metrics = _evaluate_example_metrics(
            gold_entities=gold_entity_records,
            predicted_entities=predicted_entity_records,
            gold_evidence_entities=gold_entity_records,
            gold_relations=gold_relations,
            predicted_relations=prediction.relations,
            normalize_entity=entity_normalizer,
            normalize_predicate=predicate_normalizer,
            include_entity_types=True,
        )
        entity_metrics.append(example_metrics.entities)
        if example_metrics.entity_types is None:
            raise ValueError('entity type metrics require gold entity annotations')
        entity_type_metrics.append(example_metrics.entity_types)
        relation_metrics.append(example_metrics.relations)
        relation_locator_metrics.append(example_metrics.evidence_locators)
        entity_locator_metrics.append(example_metrics.entity_evidence_locators)
        relation_source_locator_metrics.append(example_metrics.evidence_locator_sources)
        entity_source_locator_metrics.append(example_metrics.entity_evidence_locator_sources)

        structural_relation_keys = [
            _structural_relation_key(relation, entity_normalizer, predicate_normalizer)
            for relation in prediction.relations
        ]
        remaining_gold_relation_keys = Counter(example_metrics.gold_relation_keys)
        predicted_relation_count += len(prediction.relations)
        duplicate_relation_count += len(structural_relation_keys) - len(
            set(structural_relation_keys)
        )
        for index, relation in enumerate(prediction.relations):
            relation_key = example_metrics.predicted_relation_keys[index]
            matched_gold_relation = remaining_gold_relation_keys[relation_key] > 0
            if matched_gold_relation:
                remaining_gold_relation_keys[relation_key] -= 1
            if _relation_is_self_loop(
                relation,
                entity_normalizer,
                gold_entity_name_counts,
            ):
                self_loop_count += 1
                if not matched_gold_relation:
                    self_loops_unmatched_to_gold += 1
            relation_endpoint_count += 2
            for endpoint_name, endpoint_id in (
                (relation.subject, relation.subject_entity_id),
                (relation.object, relation.object_entity_id),
            ):
                if not _predicted_endpoint_present(
                    predicted_entity_records,
                    entity_normalizer(endpoint_name),
                    endpoint_id,
                    gold_entity_name_counts,
                    gold_entity_ids_by_name,
                ):
                    endpoints_missing_from_entity_set += 1

    queries = [query for example in selected_examples for query in example.retrieval_queries]
    query_ids = {query.query_id for query in queries}
    rankings = ranked_retrieval_ids or {}
    if set(rankings) != query_ids:
        raise ValueError('retrieval rankings must be provided for exactly the annotated queries')
    retrieval_cases = [
        RetrievalCase(
            query_id=query.query_id,
            relevant_source_ids=frozenset(query.relevant_relation_ids),
            ranked_source_ids=_validate_ranked_retrieval_ids(rankings[query.query_id]),
            relevance_complete=query.relevance_complete,
        )
        for query in queries
    ]

    structure = GraphStructureMetrics(
        predicted_relation_count=predicted_relation_count,
        duplicate_relation_count=duplicate_relation_count,
        self_loop_count=self_loop_count,
        self_loops_unmatched_to_gold=self_loops_unmatched_to_gold,
        relation_endpoint_count=relation_endpoint_count,
        endpoints_missing_from_entity_set=endpoints_missing_from_entity_set,
        endpoint_entity_coverage=(
            (relation_endpoint_count - endpoints_missing_from_entity_set) / relation_endpoint_count
            if relation_endpoint_count
            else None
        ),
    )
    report = GraphEvaluationReport(
        entities=_aggregate_classification_metrics(entity_metrics),
        relations=_aggregate_classification_metrics(relation_metrics),
        evidence_locators=_aggregate_locator_metrics(relation_locator_metrics),
        entity_evidence_locators=_aggregate_locator_metrics(entity_locator_metrics),
        retrieval=_retrieval_metrics(retrieval_cases, cutoffs),
        entity_types=_aggregate_entity_type_metrics(entity_type_metrics),
        evidence_locator_sources=_aggregate_source_locator_metrics(relation_source_locator_metrics),
        entity_evidence_locator_sources=_aggregate_source_locator_metrics(
            entity_source_locator_metrics
        ),
    )
    classification_metrics_are_valid = _has_classification_items(report) and all(
        example.annotation_completeness == 'exhaustive' for example in selected_examples
    )
    retrieval_relevance_is_complete = bool(queries) and all(
        query.relevance_complete for query in queries
    )
    return VersionedGraphEvaluationReport(
        dataset_id=gold_set.dataset_id,
        revision=gold_set.revision,
        gold_set_sha256=graph_gold_set_sha256(gold_set),
        split=split,
        modality=modality,
        scope=scope,
        example_count=len(selected_examples),
        query_count=len(queries),
        classification_metrics_are_valid=classification_metrics_are_valid,
        retrieval_relevance_is_complete=retrieval_relevance_is_complete,
        structure=structure,
        metrics=report,
    )


def graph_evaluation_report_to_dict(
    report: VersionedGraphEvaluationReport,
) -> dict[str, object]:
    metrics = report.metrics
    return {
        'dataset_id': report.dataset_id,
        'revision': report.revision,
        'gold_set_sha256': report.gold_set_sha256,
        'selection': {
            'split': report.split,
            'modality': report.modality,
            'scope': report.scope,
        },
        'example_count': report.example_count,
        'query_count': report.query_count,
        'classification_metrics_are_valid': report.classification_metrics_are_valid,
        'retrieval_relevance_is_complete': report.retrieval_relevance_is_complete,
        'classification_metric_status': (
            'not_evaluated_no_annotations'
            if not _has_classification_items(metrics)
            else 'valid'
            if report.classification_metrics_are_valid
            else 'diagnostic_only_incomplete_labels'
        ),
        'retrieval_metric_status': (
            'not_evaluated_no_queries'
            if report.query_count == 0
            else (
                'complete'
                if report.retrieval_relevance_is_complete
                else 'known_relevant_items_only'
            )
        ),
        'structure': asdict(report.structure),
        'metrics': {
            'entities': asdict(metrics.entities),
            'entity_types': (
                asdict(metrics.entity_types) if metrics.entity_types is not None else None
            ),
            'relations': asdict(metrics.relations),
            'evidence_locators': asdict(metrics.evidence_locators),
            'entity_evidence_locators': asdict(metrics.entity_evidence_locators),
            'evidence_locator_sources': (
                asdict(metrics.evidence_locator_sources)
                if metrics.evidence_locator_sources is not None
                else None
            ),
            'entity_evidence_locator_sources': (
                asdict(metrics.entity_evidence_locator_sources)
                if metrics.entity_evidence_locator_sources is not None
                else None
            ),
            'retrieval': {
                'query_count': metrics.retrieval.query_count,
                'scored_query_count': metrics.retrieval.scored_query_count,
                'no_answer_query_count': metrics.retrieval.no_answer_query_count,
                'no_answer_empty_return_count': (metrics.retrieval.no_answer_empty_return_count),
                'no_answer_empty_return_rate': (metrics.retrieval.no_answer_empty_return_rate),
                'recall_at_k': {
                    str(k): value for k, value in metrics.retrieval.recall_at_k.items()
                },
                'mean_reciprocal_rank': metrics.retrieval.mean_reciprocal_rank,
            },
        },
    }


def normalize_label(value: str) -> str:
    """Normalize Unicode compatibility forms and whitespace without deleting punctuation."""
    normalized = ' '.join(unicodedata.normalize('NFKC', value).casefold().split())
    if not normalized:
        raise ValueError('entity and relation labels must not be empty')
    return normalized


def evaluate_graph(
    *,
    gold_entities: Iterable[str],
    predicted_entities: Iterable[str],
    gold_relations: Iterable[RelationTriple],
    predicted_relations: Iterable[RelationTriple],
    retrieval_cases: Sequence[RetrievalCase] = (),
    recall_at: Sequence[int] = (1, 3, 5),
    entity_aliases: Mapping[str, str] | None = None,
    predicate_aliases: Mapping[str, str] | None = None,
    gold_entity_evidence: Mapping[str, Sequence[EvidenceLocator]] | None = None,
    predicted_entity_evidence: Mapping[str, Sequence[EvidenceLocator]] | None = None,
) -> GraphEvaluationReport:
    """Measure normalized labels, locator containment coverage, and ranked retrieval.

    Entity and relation aliases are explicit annotation mappings. No fuzzy matching is
    applied. Classification counts preserve repeated normalized labels within the call.
    Locator coverage requires an identical source-file hash and a predicted locator that
    contains every page, block, and character span annotated on the gold locator, plus
    an identical section_path when the gold locator specifies one; wider containing
    ranges count as coverage and are not exact localization. The separate source-locator
    metrics require one matched prediction to cover every distinct annotated source file
    under containment and report exact-localization hits across all annotated files plus
    explicit multi-file subset counts and rates; they measure localization and source
    completeness only, not semantic correctness or real reviewed gold labels. Entity
    evidence hits require the entity to be predicted and use 1:1 matching so one
    predicted entity cannot cover multiple duplicate gold annotations.
    """
    cutoffs = _validate_recall_at(recall_at)
    if len({case.query_id for case in retrieval_cases}) != len(retrieval_cases):
        raise ValueError('retrieval query ids must be unique')

    normalize_entity = _normalizer(entity_aliases)
    normalize_predicate = _normalizer(predicate_aliases)
    gold_entity_records = [_EntityRecord(key=normalize_entity(value)) for value in gold_entities]
    predicted_entity_records = _predicted_entity_records(
        predicted_entities,
        predicted_entity_evidence,
        normalize_entity,
    )
    gold_evidence_records = _legacy_gold_evidence_records(
        gold_entity_records,
        gold_entity_evidence,
        normalize_entity,
    )
    metrics = _evaluate_example_metrics(
        gold_entities=gold_entity_records,
        predicted_entities=predicted_entity_records,
        gold_evidence_entities=gold_evidence_records,
        gold_relations=list(gold_relations),
        predicted_relations=list(predicted_relations),
        normalize_entity=normalize_entity,
        normalize_predicate=normalize_predicate,
        include_entity_types=False,
    )
    return GraphEvaluationReport(
        entities=metrics.entities,
        relations=metrics.relations,
        evidence_locators=metrics.evidence_locators,
        entity_evidence_locators=metrics.entity_evidence_locators,
        retrieval=_retrieval_metrics(retrieval_cases, cutoffs),
        entity_types=None,
        evidence_locator_sources=metrics.evidence_locator_sources,
        entity_evidence_locator_sources=metrics.entity_evidence_locator_sources,
    )


def _normalizer(aliases: Mapping[str, str] | None):
    normalized_aliases = {
        normalize_label(alias): normalize_label(canonical)
        for alias, canonical in (aliases or {}).items()
    }

    def normalize(value: str) -> str:
        normalized = normalize_label(value)
        return normalized_aliases.get(normalized, normalized)

    return normalize


def _validate_recall_at(recall_at: Sequence[int]) -> tuple[int, ...]:
    cutoffs = tuple(recall_at)
    if not cutoffs or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in cutoffs
    ):
        raise ValueError('recall_at values must be unique positive integers')
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError('recall_at values must be unique positive integers')
    return cutoffs


def _classification_metrics(
    *, true_positive: int, predicted: int, gold: int
) -> ClassificationMetrics:
    precision = true_positive / predicted if predicted else None
    recall = true_positive / gold if gold else None
    precision_recall_sum = (
        precision + recall if precision is not None and recall is not None else None
    )
    f1 = (
        2 * precision * recall / precision_recall_sum
        if precision is not None
        and recall is not None
        and precision_recall_sum is not None
        and precision_recall_sum > 0
        else None
    )
    return ClassificationMetrics(
        true_positive=true_positive,
        predicted=predicted,
        gold=gold,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _multiset_metrics(
    gold: Iterable[MetricLabel], predicted: Iterable[MetricLabel]
) -> ClassificationMetrics:
    gold_counts = Counter(gold)
    predicted_counts = Counter(predicted)
    return _classification_metrics(
        true_positive=sum(
            min(count, predicted_counts.get(label, 0)) for label, count in gold_counts.items()
        ),
        predicted=sum(predicted_counts.values()),
        gold=sum(gold_counts.values()),
    )


def _aggregate_classification_metrics(
    metrics: Sequence[ClassificationMetrics],
) -> ClassificationMetrics:
    return _classification_metrics(
        true_positive=sum(item.true_positive for item in metrics),
        predicted=sum(item.predicted for item in metrics),
        gold=sum(item.gold for item in metrics),
    )


def _new_entity_type_metrics(
    *,
    correct: int,
    incorrect: int,
    untyped: int,
    missing: int,
    extra: int,
    predicted: int,
    gold: int,
) -> EntityTypeMetrics:
    classification = _classification_metrics(
        true_positive=correct,
        predicted=predicted,
        gold=gold,
    )
    return EntityTypeMetrics(
        correct=correct,
        incorrect=incorrect,
        untyped=untyped,
        missing=missing,
        extra=extra,
        predicted=predicted,
        gold=gold,
        precision=classification.precision,
        recall=classification.recall,
        f1=classification.f1,
    )


def _predicted_entity_records(
    entities: Iterable[str | EntityPrediction],
    entity_evidence: Mapping[str, Sequence[EvidenceLocator]] | None,
    normalize_entity: Callable[[str], str],
) -> list[_EntityRecord]:
    evidence_items = list((entity_evidence or {}).items())
    pending_keys = [key for key, _ in evidence_items]
    pending_evidence = [tuple(evidence) for _, evidence in evidence_items]
    used_evidence = [False] * len(pending_keys)
    records: list[_EntityRecord] = []
    for raw_entity in entities:
        if isinstance(raw_entity, EntityPrediction):
            key = normalize_entity(raw_entity.name)
            entity_id = raw_entity.entity_id
            entity_type = (
                normalize_label(raw_entity.entity_type)
                if raw_entity.entity_type is not None
                else None
            )
            evidence = tuple(raw_entity.evidence)
        else:
            key = normalize_entity(raw_entity)
            entity_id = None
            entity_type = None
            evidence = ()
        if not evidence and pending_keys:
            matched_index: int | None = None
            if entity_id is not None:
                for index, pending_key in enumerate(pending_keys):
                    if not used_evidence[index] and pending_key == entity_id:
                        matched_index = index
                        break
            if matched_index is None:
                for index, pending_key in enumerate(pending_keys):
                    if used_evidence[index]:
                        continue
                    if normalize_entity(pending_key) == key:
                        matched_index = index
                        break
            if matched_index is not None:
                used_evidence[matched_index] = True
                evidence = pending_evidence[matched_index]
        records.append(
            _EntityRecord(
                key=key,
                entity_id=entity_id,
                entity_type=entity_type,
                evidence=evidence,
            )
        )
    return records


def _legacy_gold_evidence_records(
    gold_entities: Sequence[_EntityRecord],
    gold_entity_evidence: Mapping[str, Sequence[EvidenceLocator]] | None,
    normalize_entity: Callable[[str], str],
) -> list[_EntityRecord]:
    if not gold_entity_evidence:
        return []
    normalized_evidence = {
        normalize_entity(name): tuple(evidence) for name, evidence in gold_entity_evidence.items()
    }
    records = [
        _EntityRecord(key=record.key, evidence=normalized_evidence[record.key])
        for record in gold_entities
        if record.key in normalized_evidence
    ]
    represented_keys = {record.key for record in gold_entities}
    records.extend(
        _EntityRecord(key=key, evidence=evidence)
        for key, evidence in normalized_evidence.items()
        if key not in represented_keys
    )
    return records


def _gold_identity_index(
    gold_entities: Sequence[_EntityRecord],
) -> tuple[Counter[str], dict[str, tuple[str, ...]]]:
    counts: Counter[str] = Counter(record.key for record in gold_entities)
    ids_by_name: dict[str, list[str]] = {}
    for record in gold_entities:
        if record.entity_id is not None:
            ids_by_name.setdefault(record.key, []).append(record.entity_id)
    return counts, {key: tuple(ids) for key, ids in ids_by_name.items()}


def _entity_identity_compatible(
    gold: _EntityRecord,
    predicted: _EntityRecord,
    *,
    gold_has_ids: bool,
    gold_entity_name_counts: Mapping[str, int],
) -> bool:
    if gold.key != predicted.key:
        return False
    if not gold_has_ids:
        return True
    if predicted.entity_id is not None:
        return gold.entity_id == predicted.entity_id
    return gold_entity_name_counts.get(gold.key, 0) == 1


def _entity_classification_metrics(
    gold_entities: Sequence[_EntityRecord],
    predicted_entities: Sequence[_EntityRecord],
) -> ClassificationMetrics:
    gold_has_ids = any(record.entity_id is not None for record in gold_entities)
    gold_entity_name_counts, _ = _gold_identity_index(gold_entities)
    adjacency = [
        [
            gold_index
            for gold_index, gold in enumerate(gold_entities)
            if _entity_identity_compatible(
                gold,
                predicted,
                gold_has_ids=gold_has_ids,
                gold_entity_name_counts=gold_entity_name_counts,
            )
        ]
        for predicted in predicted_entities
    ]
    true_positive = _maximum_bipartite_matching(
        len(predicted_entities),
        len(gold_entities),
        adjacency,
    )
    return _classification_metrics(
        true_positive=true_positive,
        predicted=len(predicted_entities),
        gold=len(gold_entities),
    )


def _maximum_bipartite_matching(
    left_count: int,
    right_count: int,
    adjacency: Sequence[Sequence[int]],
) -> int:
    match_right = [-1] * right_count

    def augment(left: int, seen: list[bool]) -> bool:
        for right in adjacency[left]:
            if seen[right]:
                continue
            seen[right] = True
            matched_left = match_right[right]
            if matched_left == -1 or augment(matched_left, seen):
                match_right[right] = left
                return True
        return False

    matched = 0
    for left in range(left_count):
        if augment(left, [False] * right_count):
            matched += 1
    return matched


def _relation_endpoint_key(
    normalized_name: str,
    supplied_entity_id: str | None,
    *,
    gold_entity_name_counts: Mapping[str, int],
    gold_entity_ids_by_name: Mapping[str, tuple[str, ...]],
) -> _RelationEndpointKey:
    gold_name_count = gold_entity_name_counts.get(normalized_name, 0)
    gold_ids = gold_entity_ids_by_name.get(normalized_name, ())
    if gold_name_count > 1:
        return ('entity_id', normalized_name, supplied_entity_id)
    if gold_name_count == 1 and len(gold_ids) == 1:
        return (
            'entity_id',
            normalized_name,
            supplied_entity_id if supplied_entity_id is not None else gold_ids[0],
        )
    return ('name', normalized_name, None)


def _relation_key(
    relation: RelationTriple,
    normalize_entity: Callable[[str], str],
    normalize_predicate: Callable[[str], str],
    gold_entity_name_counts: Mapping[str, int],
    gold_entity_ids_by_name: Mapping[str, tuple[str, ...]],
) -> _RelationKey:
    subject = normalize_entity(relation.subject)
    object_ = normalize_entity(relation.object)
    return (
        _relation_endpoint_key(
            subject,
            relation.subject_entity_id,
            gold_entity_name_counts=gold_entity_name_counts,
            gold_entity_ids_by_name=gold_entity_ids_by_name,
        ),
        normalize_predicate(relation.predicate),
        _relation_endpoint_key(
            object_,
            relation.object_entity_id,
            gold_entity_name_counts=gold_entity_name_counts,
            gold_entity_ids_by_name=gold_entity_ids_by_name,
        ),
    )


def _evaluate_example_metrics(
    *,
    gold_entities: Sequence[_EntityRecord],
    predicted_entities: Sequence[_EntityRecord],
    gold_evidence_entities: Sequence[_EntityRecord],
    gold_relations: Sequence[RelationTriple],
    predicted_relations: Sequence[RelationTriple],
    normalize_entity: Callable[[str], str],
    normalize_predicate: Callable[[str], str],
    include_entity_types: bool,
) -> _ExampleMetrics:
    gold_entity_name_counts, gold_entity_ids_by_name = _gold_identity_index(gold_entities)
    gold_relation_keys = tuple(
        _relation_key(
            relation,
            normalize_entity,
            normalize_predicate,
            gold_entity_name_counts,
            gold_entity_ids_by_name,
        )
        for relation in gold_relations
    )
    predicted_relation_keys = tuple(
        _relation_key(
            relation,
            normalize_entity,
            normalize_predicate,
            gold_entity_name_counts,
            gold_entity_ids_by_name,
        )
        for relation in predicted_relations
    )
    entity_types = (
        _entity_type_metrics_records(gold_entities, predicted_entities)
        if include_entity_types
        else None
    )
    return _ExampleMetrics(
        entities=_entity_classification_metrics(
            gold_entities,
            predicted_entities,
        ),
        relations=_multiset_metrics(gold_relation_keys, predicted_relation_keys),
        evidence_locators=_relation_locator_metrics(
            gold_relations,
            predicted_relations,
            gold_relation_keys,
            predicted_relation_keys,
        ),
        entity_evidence_locators=_entity_locator_metrics(
            gold_evidence_entities,
            predicted_entities,
            gold_entities,
        ),
        evidence_locator_sources=_relation_source_locator_metrics(
            gold_relations,
            predicted_relations,
            gold_relation_keys,
            predicted_relation_keys,
        ),
        entity_evidence_locator_sources=_entity_source_locator_metrics(
            gold_evidence_entities,
            predicted_entities,
            gold_entities,
        ),
        entity_types=entity_types,
        gold_relation_keys=gold_relation_keys,
        predicted_relation_keys=predicted_relation_keys,
    )


def _aggregate_entity_type_metrics(metrics: Sequence[EntityTypeMetrics]) -> EntityTypeMetrics:
    return _new_entity_type_metrics(
        correct=sum(item.correct for item in metrics),
        incorrect=sum(item.incorrect for item in metrics),
        untyped=sum(item.untyped for item in metrics),
        missing=sum(item.missing for item in metrics),
        extra=sum(item.extra for item in metrics),
        predicted=sum(item.predicted for item in metrics),
        gold=sum(item.gold for item in metrics),
    )


def _aggregate_locator_metrics(metrics: Sequence[LocatorHitMetrics]) -> LocatorHitMetrics:
    hits = sum(item.hits for item in metrics)
    evaluated_items = sum(item.evaluated_items for item in metrics)
    return LocatorHitMetrics(
        hits=hits,
        evaluated_items=evaluated_items,
        hit_rate=hits / evaluated_items if evaluated_items else None,
    )


def _aggregate_source_locator_metrics(
    metrics: Sequence[SourceLocatorMetrics],
) -> SourceLocatorMetrics:
    full_source_hits = sum(item.full_source_hits for item in metrics)
    evaluated_items = sum(item.evaluated_items for item in metrics)
    exact_hits = sum(item.exact_hits for item in metrics)
    multi_file_evaluated_items = sum(item.multi_file_evaluated_items for item in metrics)
    multi_file_full_source_hits = sum(item.multi_file_full_source_hits for item in metrics)
    multi_file_exact_hits = sum(item.multi_file_exact_hits for item in metrics)
    return SourceLocatorMetrics(
        full_source_hits=full_source_hits,
        evaluated_items=evaluated_items,
        full_source_hit_rate=full_source_hits / evaluated_items if evaluated_items else None,
        exact_hits=exact_hits,
        exact_hit_rate=exact_hits / evaluated_items if evaluated_items else None,
        multi_file_evaluated_items=multi_file_evaluated_items,
        multi_file_full_source_hits=multi_file_full_source_hits,
        multi_file_full_source_hit_rate=(
            multi_file_full_source_hits / multi_file_evaluated_items
            if multi_file_evaluated_items
            else None
        ),
        multi_file_exact_hits=multi_file_exact_hits,
        multi_file_exact_hit_rate=(
            multi_file_exact_hits / multi_file_evaluated_items
            if multi_file_evaluated_items
            else None
        ),
    )


def _relation_identity_candidates(
    gold_relation_keys: Sequence[_RelationKey],
    predicted_relation_keys: Sequence[_RelationKey],
) -> list[tuple[int, ...]]:
    gold_indices_by_key: dict[_RelationKey, list[int]] = {}
    for index, key in enumerate(gold_relation_keys):
        gold_indices_by_key.setdefault(key, []).append(index)
    return [tuple(gold_indices_by_key.get(key, ())) for key in predicted_relation_keys]


def _entity_identity_candidates(
    gold_evidence_entities: Sequence[_EntityRecord],
    predicted_entities: Sequence[_EntityRecord],
    gold_reference_entities: Sequence[_EntityRecord],
) -> list[tuple[int, ...]]:
    gold_has_ids = any(record.entity_id is not None for record in gold_reference_entities)
    gold_entity_name_counts, _ = _gold_identity_index(gold_reference_entities)
    return [
        tuple(
            gold_index
            for gold_index, gold in enumerate(gold_evidence_entities)
            if _entity_identity_compatible(
                gold,
                predicted,
                gold_has_ids=gold_has_ids,
                gold_entity_name_counts=gold_entity_name_counts,
            )
        )
        for predicted in predicted_entities
    ]


def _locator_hits(
    *,
    gold_evidence: Sequence[Sequence[EvidenceLocator]],
    predicted_evidence: Sequence[Sequence[EvidenceLocator]],
    candidate_gold_indices_by_predicted: Sequence[Sequence[int]],
    matches: Callable[
        [Sequence[EvidenceLocator], Sequence[EvidenceLocator]],
        bool,
    ],
    gold_indices: Sequence[int] | None = None,
) -> tuple[int, int]:
    if gold_indices is None:
        evaluated_indices = tuple(index for index, evidence in enumerate(gold_evidence) if evidence)
    else:
        evaluated_indices = tuple(index for index in gold_indices if gold_evidence[index])
    evaluated = set(evaluated_indices)
    adjacency: list[list[int]] = []
    for predicted_index, evidence in enumerate(predicted_evidence):
        candidates: list[int] = []
        if evidence:
            for gold_index in candidate_gold_indices_by_predicted[predicted_index]:
                if gold_index in evaluated and matches(evidence, gold_evidence[gold_index]):
                    candidates.append(gold_index)
        adjacency.append(candidates)
    hits = _maximum_bipartite_matching(
        len(predicted_evidence),
        len(gold_evidence),
        adjacency,
    )
    return hits, len(evaluated_indices)


def _source_locator_metrics(
    *,
    gold_evidence: Sequence[Sequence[EvidenceLocator]],
    predicted_evidence: Sequence[Sequence[EvidenceLocator]],
    candidate_gold_indices_by_predicted: Sequence[Sequence[int]],
) -> SourceLocatorMetrics:
    multi_file_indices = tuple(
        index
        for index, evidence in enumerate(gold_evidence)
        if len({locator.file_sha256 for locator in evidence}) > 1
    )
    full_source_hits, evaluated_items = _locator_hits(
        gold_evidence=gold_evidence,
        predicted_evidence=predicted_evidence,
        candidate_gold_indices_by_predicted=candidate_gold_indices_by_predicted,
        matches=_covers_all_gold_files,
    )
    exact_hits, _ = _locator_hits(
        gold_evidence=gold_evidence,
        predicted_evidence=predicted_evidence,
        candidate_gold_indices_by_predicted=candidate_gold_indices_by_predicted,
        matches=_exactly_matches_all_gold_files,
    )
    multi_file_full_source_hits, multi_file_evaluated_items = _locator_hits(
        gold_evidence=gold_evidence,
        predicted_evidence=predicted_evidence,
        candidate_gold_indices_by_predicted=candidate_gold_indices_by_predicted,
        matches=_covers_all_gold_files,
        gold_indices=multi_file_indices,
    )
    multi_file_exact_hits, _ = _locator_hits(
        gold_evidence=gold_evidence,
        predicted_evidence=predicted_evidence,
        candidate_gold_indices_by_predicted=candidate_gold_indices_by_predicted,
        matches=_exactly_matches_all_gold_files,
        gold_indices=multi_file_indices,
    )
    return SourceLocatorMetrics(
        full_source_hits=full_source_hits,
        evaluated_items=evaluated_items,
        full_source_hit_rate=full_source_hits / evaluated_items if evaluated_items else None,
        exact_hits=exact_hits,
        exact_hit_rate=exact_hits / evaluated_items if evaluated_items else None,
        multi_file_evaluated_items=multi_file_evaluated_items,
        multi_file_full_source_hits=multi_file_full_source_hits,
        multi_file_full_source_hit_rate=(
            multi_file_full_source_hits / multi_file_evaluated_items
            if multi_file_evaluated_items
            else None
        ),
        multi_file_exact_hits=multi_file_exact_hits,
        multi_file_exact_hit_rate=(
            multi_file_exact_hits / multi_file_evaluated_items
            if multi_file_evaluated_items
            else None
        ),
    )


def _relation_locator_metrics(
    gold_relations: Sequence[RelationTriple],
    predicted_relations: Sequence[RelationTriple],
    gold_relation_keys: Sequence[_RelationKey],
    predicted_relation_keys: Sequence[_RelationKey],
) -> LocatorHitMetrics:
    hits, evaluated = _locator_hits(
        gold_evidence=[relation.evidence for relation in gold_relations],
        predicted_evidence=[relation.evidence for relation in predicted_relations],
        candidate_gold_indices_by_predicted=_relation_identity_candidates(
            gold_relation_keys,
            predicted_relation_keys,
        ),
        matches=_has_containment_match,
    )
    return LocatorHitMetrics(
        hits=hits,
        evaluated_items=evaluated,
        hit_rate=hits / evaluated if evaluated else None,
    )


def _relation_source_locator_metrics(
    gold_relations: Sequence[RelationTriple],
    predicted_relations: Sequence[RelationTriple],
    gold_relation_keys: Sequence[_RelationKey],
    predicted_relation_keys: Sequence[_RelationKey],
) -> SourceLocatorMetrics:
    return _source_locator_metrics(
        gold_evidence=[relation.evidence for relation in gold_relations],
        predicted_evidence=[relation.evidence for relation in predicted_relations],
        candidate_gold_indices_by_predicted=_relation_identity_candidates(
            gold_relation_keys,
            predicted_relation_keys,
        ),
    )


def _entity_locator_metrics(
    gold_evidence_entities: Sequence[_EntityRecord],
    predicted_entities: Sequence[_EntityRecord],
    gold_reference_entities: Sequence[_EntityRecord],
) -> LocatorHitMetrics:
    hits, evaluated = _locator_hits(
        gold_evidence=[record.evidence for record in gold_evidence_entities],
        predicted_evidence=[record.evidence for record in predicted_entities],
        candidate_gold_indices_by_predicted=_entity_identity_candidates(
            gold_evidence_entities,
            predicted_entities,
            gold_reference_entities,
        ),
        matches=_has_containment_match,
    )
    return LocatorHitMetrics(
        hits=hits,
        evaluated_items=evaluated,
        hit_rate=hits / evaluated if evaluated else None,
    )


def _entity_source_locator_metrics(
    gold_evidence_entities: Sequence[_EntityRecord],
    predicted_entities: Sequence[_EntityRecord],
    gold_reference_entities: Sequence[_EntityRecord],
) -> SourceLocatorMetrics:
    return _source_locator_metrics(
        gold_evidence=[record.evidence for record in gold_evidence_entities],
        predicted_evidence=[record.evidence for record in predicted_entities],
        candidate_gold_indices_by_predicted=_entity_identity_candidates(
            gold_evidence_entities,
            predicted_entities,
            gold_reference_entities,
        ),
    )


def _entity_type_metrics_records(
    gold_entities: Sequence[_EntityRecord],
    predicted_entities: Sequence[_EntityRecord],
) -> EntityTypeMetrics:
    gold_has_ids = any(record.entity_id is not None for record in gold_entities)
    gold_entity_name_counts, _ = _gold_identity_index(gold_entities)
    name_adjacency: list[list[int]] = []
    correct_adjacency: list[list[int]] = []
    for predicted in predicted_entities:
        name_candidates: list[int] = []
        correct_candidates: list[int] = []
        for gold_index, gold in enumerate(gold_entities):
            if not _entity_identity_compatible(
                gold,
                predicted,
                gold_has_ids=gold_has_ids,
                gold_entity_name_counts=gold_entity_name_counts,
            ):
                continue
            name_candidates.append(gold_index)
            if predicted.entity_type is not None and predicted.entity_type == gold.entity_type:
                correct_candidates.append(gold_index)
        name_adjacency.append(name_candidates)
        correct_adjacency.append(correct_candidates)
    name_matches = _maximum_bipartite_matching(
        len(predicted_entities),
        len(gold_entities),
        name_adjacency,
    )
    correct = _maximum_bipartite_matching(
        len(predicted_entities),
        len(gold_entities),
        correct_adjacency,
    )
    return _new_entity_type_metrics(
        correct=correct,
        incorrect=name_matches - correct,
        untyped=sum(predicted.entity_type is None for predicted in predicted_entities),
        missing=len(gold_entities) - name_matches,
        extra=len(predicted_entities) - name_matches,
        predicted=len(predicted_entities),
        gold=len(gold_entities),
    )


def _locator_covers(predicted: EvidenceLocator, gold: EvidenceLocator) -> bool:
    """Return whether the predicted locator contains the gold locator's spans.

    This is containment coverage, not exact localization: extra range in the prediction
    is allowed as long as every gold-specified page/block/character span and every
    gold-specified structural constraint is satisfied.
    """
    if predicted.file_sha256 != gold.file_sha256:
        return False
    if predicted.locator.kind != gold.locator.kind:
        return False
    compared = False
    for start_name, end_name in (
        ('page_start', 'page_end'),
        ('block_start', 'block_end'),
        ('char_start', 'char_end'),
    ):
        gold_start = getattr(gold.locator, start_name)
        gold_end = getattr(gold.locator, end_name)
        if gold_start is None and gold_end is None:
            continue
        predicted_start = getattr(predicted.locator, start_name)
        predicted_end = getattr(predicted.locator, end_name)
        if (
            gold_start is None
            or gold_end is None
            or predicted_start is None
            or predicted_end is None
            or predicted_start > gold_start
            or predicted_end < gold_end
        ):
            return False
        compared = True
    if gold.locator.section_path:
        if predicted.locator.section_path != gold.locator.section_path:
            return False
        compared = True
    for name in ('table_index', 'row_index'):
        gold_value = getattr(gold.locator, name)
        if gold_value is not None:
            if getattr(predicted.locator, name) != gold_value:
                return False
            compared = True
    return compared


def _locator_matches_exact(predicted: EvidenceLocator, gold: EvidenceLocator) -> bool:
    """Return whether predicted locator equals every dimension declared by gold.

    File hash and kind must match. Gold-specified page/block/character intervals must
    be strictly equal, and gold-specified structural fields such as
    section_path/table/row and enrichment model IDs must match. Dimensions omitted by
    the gold locator do not penalize extra predicted fields.
    """
    if predicted.file_sha256 != gold.file_sha256:
        return False
    if predicted.locator.kind != gold.locator.kind:
        return False
    compared = False
    for start_name, end_name in (
        ('page_start', 'page_end'),
        ('block_start', 'block_end'),
        ('char_start', 'char_end'),
    ):
        gold_start = getattr(gold.locator, start_name)
        gold_end = getattr(gold.locator, end_name)
        if gold_start is None and gold_end is None:
            continue
        if (
            getattr(predicted.locator, start_name) != gold_start
            or getattr(predicted.locator, end_name) != gold_end
        ):
            return False
        compared = True
    if gold.locator.section_path:
        if predicted.locator.section_path != gold.locator.section_path:
            return False
        compared = True
    for name in ('table_index', 'row_index'):
        gold_value = getattr(gold.locator, name)
        if gold_value is not None:
            if getattr(predicted.locator, name) != gold_value:
                return False
            compared = True
    if gold.locator.enrichment_model_ids:
        if predicted.locator.enrichment_model_ids != gold.locator.enrichment_model_ids:
            return False
        compared = True
    return compared


def _locators_by_file(
    locators: Sequence[EvidenceLocator],
) -> dict[str, tuple[EvidenceLocator, ...]]:
    grouped: dict[str, list[EvidenceLocator]] = {}
    for locator in locators:
        grouped.setdefault(locator.file_sha256, []).append(locator)
    return {file_sha256: tuple(group) for file_sha256, group in grouped.items()}


def _has_containment_match(
    predicted: Sequence[EvidenceLocator],
    gold: Sequence[EvidenceLocator],
) -> bool:
    return any(
        _locator_covers(predicted_locator, gold_locator)
        for predicted_locator in predicted
        for gold_locator in gold
    )


def _covers_all_gold_files(
    predicted: Sequence[EvidenceLocator],
    gold: Sequence[EvidenceLocator],
) -> bool:
    if not predicted or not gold:
        return False
    predicted_by_file = _locators_by_file(predicted)
    return all(
        any(
            _locator_covers(predicted_locator, gold_locator)
            for predicted_locator in predicted_by_file.get(file_sha256, ())
            for gold_locator in gold_locators
        )
        for file_sha256, gold_locators in _locators_by_file(gold).items()
    )


def _exactly_matches_all_gold_files(
    predicted: Sequence[EvidenceLocator],
    gold: Sequence[EvidenceLocator],
) -> bool:
    if not predicted or not gold:
        return False
    predicted_by_file = _locators_by_file(predicted)
    return all(
        any(
            _locator_matches_exact(predicted_locator, gold_locator)
            for predicted_locator in predicted_by_file.get(file_sha256, ())
            for gold_locator in gold_locators
        )
        for file_sha256, gold_locators in _locators_by_file(gold).items()
    )


def _structural_relation_key(
    relation: RelationTriple,
    normalize_entity: Callable[[str], str],
    normalize_predicate: Callable[[str], str],
) -> tuple[str, str | None, str, str, str | None]:
    return (
        normalize_entity(relation.subject),
        relation.subject_entity_id,
        normalize_predicate(relation.predicate),
        normalize_entity(relation.object),
        relation.object_entity_id,
    )


def _relation_is_self_loop(
    relation: RelationTriple,
    normalize_entity: Callable[[str], str],
    gold_entity_name_counts: Mapping[str, int],
) -> bool:
    if relation.subject_entity_id is not None and relation.object_entity_id is not None:
        return relation.subject_entity_id == relation.object_entity_id
    subject = normalize_entity(relation.subject)
    object_ = normalize_entity(relation.object)
    if subject != object_:
        return False
    return gold_entity_name_counts.get(subject, 0) <= 1


def _predicted_endpoint_present(
    predicted_entities: Sequence[_EntityRecord],
    endpoint_key: str,
    endpoint_entity_id: str | None,
    gold_entity_name_counts: Mapping[str, int],
    gold_entity_ids_by_name: Mapping[str, tuple[str, ...]],
) -> bool:
    same_name_entities = [entity for entity in predicted_entities if entity.key == endpoint_key]
    if not same_name_entities:
        return False
    if endpoint_entity_id is not None:
        return any(entity.entity_id == endpoint_entity_id for entity in same_name_entities)
    if gold_entity_name_counts.get(endpoint_key, 0) > 1:
        return False
    gold_ids = gold_entity_ids_by_name.get(endpoint_key, ())
    if len(gold_ids) == 1:
        gold_id = gold_ids[0]
        return any(
            entity.entity_id is None or entity.entity_id == gold_id for entity in same_name_entities
        )
    return True


def _retrieval_metrics(cases: Sequence[RetrievalCase], cutoffs: Sequence[int]) -> RetrievalMetrics:
    """Average Recall@k and MRR over queries with at least one relevant source id.

    Complete no-answer queries (empty relevant_source_ids with relevance_complete=True)
    are excluded from the Recall@k/MRR averages rather than treated as recall 1.0. They
    are reported through no_answer_query_count and no_answer_empty_return_count/rate,
    where an empty ranked list is a correct empty return. query_count counts every case.
    When scored_query_count is zero, Recall@k and MRR are None; when
    no_answer_query_count is zero, no_answer_empty_return_rate is None.
    """
    recalls = {k: [] for k in cutoffs}
    reciprocal_ranks: list[float] = []
    no_answer_query_count = 0
    no_answer_empty_return_count = 0
    for case in cases:
        if not case.relevant_source_ids:
            no_answer_query_count += 1
            if not case.ranked_source_ids:
                no_answer_empty_return_count += 1
            continue
        first_rank: dict[str, int] = {}
        for rank, source_id in enumerate(case.ranked_source_ids, start=1):
            first_rank.setdefault(source_id, rank)
        relevant_ranks = [
            first_rank[value] for value in case.relevant_source_ids if value in first_rank
        ]
        for cutoff in cutoffs:
            recalls[cutoff].append(
                sum(rank <= cutoff for rank in relevant_ranks) / len(case.relevant_source_ids)
            )
        reciprocal_ranks.append(1 / min(relevant_ranks) if relevant_ranks else 0.0)

    scored_query_count = len(reciprocal_ranks)
    return RetrievalMetrics(
        query_count=len(cases),
        scored_query_count=scored_query_count,
        no_answer_query_count=no_answer_query_count,
        no_answer_empty_return_count=no_answer_empty_return_count,
        no_answer_empty_return_rate=(
            no_answer_empty_return_count / no_answer_query_count if no_answer_query_count else None
        ),
        recall_at_k={
            k: sum(values) / scored_query_count if scored_query_count else None
            for k, values in recalls.items()
        },
        mean_reciprocal_rank=(
            sum(reciprocal_ranks) / scored_query_count if scored_query_count else None
        ),
    )


# ---------------------------------------------------------------------------
# Decision-chain gold sets
# ---------------------------------------------------------------------------


class GoldChainStepRelation(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    source_step_id: str = Field(min_length=1, max_length=200)
    target_step_id: str = Field(min_length=1, max_length=200)
    relation_type: str = Field(default='prerequisite', min_length=1, max_length=100)
    required: bool = True


class GoldChainStepAnnotation(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    step_id: str = Field(min_length=1, max_length=200)
    order_index: int = Field(ge=0)
    title: str = Field(default='', max_length=500)
    description: str = Field(default='', max_length=4000)
    prerequisite_step_ids: tuple[str, ...] = ()
    evidence: tuple[EvidenceLocator, ...] = Field(min_length=1)
    support_status: Literal['supported', 'partially_supported', 'unsupported', 'unreviewed'] = (
        'unreviewed'
    )
    entailment_status: Literal['supported', 'partially_supported', 'unsupported', 'unreviewed'] = (
        'unreviewed'
    )

    @field_validator('prerequisite_step_ids')
    @classmethod
    def validate_unique_prerequisites(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError('prerequisite step ids must be unique')
        return value


class GoldChainAnnotation(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    chain_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    description: str = Field(default='', max_length=4000)
    steps: tuple[GoldChainStepAnnotation, ...] = Field(min_length=1)
    step_relations: tuple[GoldChainStepRelation, ...] = ()
    evidence: tuple[EvidenceLocator, ...] = ()
    support_status: Literal['supported', 'partially_supported', 'unsupported', 'unreviewed'] = (
        'unreviewed'
    )
    entailment_status: Literal['supported', 'partially_supported', 'unsupported', 'unreviewed'] = (
        'unreviewed'
    )


class ChainGoldExample(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')

    example_id: str = Field(min_length=1, max_length=200)
    split: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')
    modality: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')
    scope: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')
    annotation_completeness: Literal['targeted', 'exhaustive'] = 'targeted'
    document_ids: tuple[str, ...] = Field(min_length=1)
    chains: tuple[GoldChainAnnotation, ...] = ()


class ChainGoldSet(BaseModel):
    """Reviewed labels for ordered decision chains pinned to a graph corpus snapshot."""

    model_config = ConfigDict(frozen=True, extra='forbid')

    format: str = Field(default='graphiti-chain-gold-set', pattern=r'^graphiti-chain-gold-set$')
    schema_version: Literal[1] = 1
    dataset_id: str = Field(min_length=1, max_length=200)
    revision: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=500)
    annotation_protocol_version: str = Field(min_length=1, max_length=100)
    status: Literal['draft', 'reviewed']
    created_at: datetime
    reviewed_at: datetime | None = None
    reviewed_by: tuple[str, ...] = ()
    graph_scope: str = Field(min_length=1, max_length=200)
    graph_snapshot_id: str | None = Field(default=None, max_length=300)
    source_documents: tuple[GoldSourceDocument, ...] = Field(min_length=1)
    examples: tuple[ChainGoldExample, ...] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_annotations(self) -> ChainGoldSet:
        if self.created_at.tzinfo is None or (
            self.reviewed_at is not None and self.reviewed_at.tzinfo is None
        ):
            raise ValueError('gold set timestamps must include a timezone')
        if self.status == 'reviewed' and (self.reviewed_at is None or not self.reviewed_by):
            raise ValueError('reviewed gold sets require reviewed_at and reviewed_by')
        if self.status == 'draft' and (self.reviewed_at is not None or self.reviewed_by):
            raise ValueError('draft gold sets cannot have review metadata')
        if self.reviewed_at is not None and self.reviewed_at < self.created_at:
            raise ValueError('reviewed_at cannot precede created_at')
        if self.status == 'reviewed' and not any(example.chains for example in self.examples):
            raise ValueError('reviewed gold sets require at least one chain annotation')
        if not self.graph_scope.strip():
            raise ValueError('graph_scope must not be blank')
        if self.graph_snapshot_id is not None and not self.graph_snapshot_id.strip():
            raise ValueError('graph_snapshot_id must not be blank')
        if self.status == 'reviewed' and self.graph_snapshot_id is None:
            raise ValueError('reviewed gold sets require graph_snapshot_id')
        if any(not reviewer.strip() for reviewer in self.reviewed_by):
            raise ValueError('reviewed_by entries must not be blank')
        documents = {document.document_id: document for document in self.source_documents}
        if len(documents) != len(self.source_documents):
            raise ValueError('source document ids must be unique')
        examples = {example.example_id: example for example in self.examples}
        if len(examples) != len(self.examples):
            raise ValueError('example ids must be unique')

        for example in self.examples:
            if len(set(example.document_ids)) != len(example.document_ids):
                raise ValueError(f'document ids must be unique in example {example.example_id}')
            if any(document_id not in documents for document_id in example.document_ids):
                raise ValueError(f'example {example.example_id} references an unknown document')
            allowed_hashes = {
                documents[document_id].file_sha256 for document_id in example.document_ids
            }
            chain_ids: set[str] = set()
            for chain in example.chains:
                if chain.chain_id in chain_ids:
                    raise ValueError(f'chain ids must be unique in example {example.example_id}')
                chain_ids.add(chain.chain_id)
                step_ids = {step.step_id for step in chain.steps}
                step_order = {step.step_id: step.order_index for step in chain.steps}
                if len(step_ids) != len(chain.steps):
                    raise ValueError(f'step ids must be unique in chain {chain.chain_id}')
                order_indices = [step.order_index for step in chain.steps]
                if len(set(order_indices)) != len(order_indices):
                    raise ValueError(
                        f'step order_index values must be unique in chain {chain.chain_id}'
                    )
                for step in chain.steps:
                    if any(locator.file_sha256 not in allowed_hashes for locator in step.evidence):
                        raise ValueError(
                            f'step {step.step_id} evidence must reference a document listed by its example'
                        )
                    unknown = [item for item in step.prerequisite_step_ids if item not in step_ids]
                    if unknown:
                        raise ValueError(
                            f'step {step.step_id} references unknown prerequisite step ids: '
                            + ', '.join(sorted(set(unknown)))
                        )
                    if any(
                        step.order_index
                        <= next(s.order_index for s in chain.steps if s.step_id == item)
                        for item in step.prerequisite_step_ids
                    ):
                        raise ValueError('chain prerequisites must precede dependent steps')
                prerequisite_endpoint_pairs = {
                    (prerequisite, step.step_id)
                    for step in chain.steps
                    for prerequisite in step.prerequisite_step_ids
                }
                relation_endpoint_pairs: set[tuple[str, str]] = set()
                for relation in chain.step_relations:
                    if (
                        relation.source_step_id not in step_ids
                        or relation.target_step_id not in step_ids
                    ):
                        raise ValueError(
                            f'chain {chain.chain_id} step relation references an unknown step'
                        )
                    if (
                        relation.relation_type == 'prerequisite'
                        and step_order[relation.source_step_id]
                        >= step_order[relation.target_step_id]
                    ):
                        raise ValueError(
                            'chain prerequisite relations must point from earlier to later steps'
                        )
                    endpoint_pair = (relation.source_step_id, relation.target_step_id)
                    if (
                        endpoint_pair in relation_endpoint_pairs
                        or endpoint_pair in prerequisite_endpoint_pairs
                    ):
                        raise ValueError(
                            f'chain {chain.chain_id} has duplicate or conflicting '
                            f'step relation endpoints: {endpoint_pair[0]}->{endpoint_pair[1]}'
                        )
                    relation_endpoint_pairs.add(endpoint_pair)
                for locator in chain.evidence:
                    if locator.file_sha256 not in allowed_hashes:
                        raise ValueError(
                            f'chain {chain.chain_id} evidence must reference a document listed by its example'
                        )
        return self


@dataclass(frozen=True, slots=True)
class ChainStepPrediction:
    step_id: str
    order_index: int = 0
    title: str = ''
    prerequisite_step_ids: tuple[str, ...] = ()
    evidence: tuple[EvidenceLocator, ...] = ()


@dataclass(frozen=True, slots=True)
class ChainStepRelationPrediction:
    source_step_id: str
    target_step_id: str
    relation_type: str = 'prerequisite'
    required: bool = True


@dataclass(frozen=True, slots=True)
class ChainPrediction:
    chain_id: str
    title: str = ''
    steps: tuple[ChainStepPrediction, ...] = ()
    step_relations: tuple[ChainStepRelationPrediction, ...] = ()
    evidence: tuple[EvidenceLocator, ...] = ()


@dataclass(frozen=True, slots=True)
class ChainExamplePrediction:
    chains: tuple[ChainPrediction, ...] = ()


@dataclass(frozen=True, slots=True)
class ChainOrderMetrics:
    evaluated_chains: int
    correct_order_chains: int
    order_accuracy: float | None


@dataclass(frozen=True, slots=True)
class ChainEvaluationReport:
    chains: ClassificationMetrics
    steps: ClassificationMetrics
    order: ChainOrderMetrics
    prerequisites: ClassificationMetrics
    chain_evidence_locators: LocatorHitMetrics
    chain_evidence_locator_sources: SourceLocatorMetrics
    step_evidence_locators: LocatorHitMetrics
    step_evidence_locator_sources: SourceLocatorMetrics

    @property
    def evidence_locators(self) -> LocatorHitMetrics:
        return self.step_evidence_locators

    @property
    def evidence_locator_sources(self) -> SourceLocatorMetrics:
        return self.step_evidence_locator_sources


@dataclass(frozen=True, slots=True)
class VersionedChainEvaluationReport:
    dataset_id: str
    revision: int
    gold_set_sha256: str
    split: str | None
    modality: str | None
    scope: str | None
    example_count: int
    chain_count: int
    step_count: int
    metrics: ChainEvaluationReport


def chain_gold_set_sha256(gold_set: ChainGoldSet) -> str:
    canonical = json.dumps(
        gold_set.model_dump(mode='json'),
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def save_chain_gold_set(path: str | Path, gold_set: ChainGoldSet) -> str:
    target = Path(path)
    payload = (
        json.dumps(
            gold_set.model_dump(mode='json'),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
        + '\n'
    ).encode('utf-8')
    if len(payload) > MAX_GRAPH_GOLD_SET_BYTES:
        raise ValueError(_gold_set_size_limit_message())
    temporary_path: str | None = None
    try:
        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=f'.{target.name}.', suffix='.tmp', dir=target.parent
        )
        with os.fdopen(file_descriptor, 'wb') as temporary_file:
            temporary_file.write(payload)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.link(temporary_path, target)
        return chain_gold_set_sha256(gold_set)
    except FileExistsError as error:
        raise FileExistsError(
            f'gold set already exists at {target}; save a new revision to a new path'
        ) from error
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)


def load_chain_gold_set(path: str | Path, *, require_reviewed: bool = False) -> ChainGoldSet:
    source = Path(path)
    size_limit_message = _gold_set_size_limit_message()
    if source.stat().st_size > MAX_GRAPH_GOLD_SET_BYTES:
        raise ValueError(size_limit_message)
    with source.open('rb') as file:
        content = file.read(MAX_GRAPH_GOLD_SET_BYTES + 1)
    if len(content) > MAX_GRAPH_GOLD_SET_BYTES:
        raise ValueError(size_limit_message)
    gold_set = ChainGoldSet.model_validate_json(content.decode('utf-8'))
    if require_reviewed and gold_set.status != 'reviewed':
        raise ValueError('evaluation requires a manually reviewed gold set')
    return gold_set


def _chain_step_key(chain_key: str, step_id: str) -> tuple[str, str]:
    return (chain_key, step_id)


def _iter_predicted_step_relations(
    prediction: ChainPrediction,
) -> list[tuple[str, str, str, bool]]:
    result: list[tuple[str, str, str, bool]] = []
    for item in prediction.step_relations:
        if isinstance(item, (tuple, list)):
            if len(item) >= 2:
                relation_type = str(item[2]) if len(item) >= 3 else 'prerequisite'
                required = bool(item[3]) if len(item) >= 4 else True
                result.append((str(item[0]), str(item[1]), relation_type, required))
        else:
            source = getattr(item, 'source_step_id', None)
            target = getattr(item, 'target_step_id', None)
            if source is None or target is None:
                continue
            relation_type = str(getattr(item, 'relation_type', 'prerequisite'))
            required = bool(getattr(item, 'required', True))
            result.append((str(source), str(target), relation_type, required))
    return result


def _normalize_predicted_step_relations(
    prediction: ChainPrediction,
) -> list[tuple[str, str, bool]]:
    """Return prerequisite relations from a prediction.

    Relation types are normalized to the gold convention: only relations with
    ``relation_type == 'prerequisite'`` are prerequisites. ``required`` is preserved
    so optional and required relations are not conflated.
    """
    return [
        (source, target, required)
        for source, target, relation_type, required in _iter_predicted_step_relations(prediction)
        if relation_type == 'prerequisite'
    ]


def _validate_chain_example_prediction(
    example_id: str,
    prediction: ChainExamplePrediction,
) -> None:
    chain_ids: set[str] = set()
    for chain in prediction.chains:
        if chain.chain_id in chain_ids:
            raise ValueError(
                f'duplicate predicted chain id {chain.chain_id} in example {example_id}'
            )
        chain_ids.add(chain.chain_id)
        step_ids: set[str] = set()
        order_indices: set[int] = set()
        for step in chain.steps:
            if step.step_id in step_ids:
                raise ValueError(
                    f'duplicate predicted step id {step.step_id} in chain {chain.chain_id}'
                )
            step_ids.add(step.step_id)
            if step.order_index in order_indices:
                raise ValueError(
                    f'predicted step order_index values must be unique in chain {chain.chain_id}'
                )
            order_indices.add(step.order_index)
            if len(set(step.prerequisite_step_ids)) != len(step.prerequisite_step_ids):
                raise ValueError(
                    f'duplicate predicted prerequisite step ids in step {step.step_id}'
                )
        prerequisite_endpoint_pairs = {
            (prerequisite, step.step_id)
            for step in chain.steps
            for prerequisite in step.prerequisite_step_ids
        }
        relation_endpoint_pairs: set[tuple[str, str]] = set()
        for source, target, _relation_type, _required in _iter_predicted_step_relations(chain):
            endpoint_pair = (source, target)
            if (
                endpoint_pair in relation_endpoint_pairs
                or endpoint_pair in prerequisite_endpoint_pairs
            ):
                raise ValueError(
                    f'chain {chain.chain_id} has duplicate or conflicting predicted '
                    f'step relation endpoints: {source}->{target}'
                )
            relation_endpoint_pairs.add(endpoint_pair)


def evaluate_chain_gold_set(
    gold_set: ChainGoldSet,
    *,
    predictions_by_example: Mapping[str, ChainExamplePrediction],
    split: str | None = None,
    modality: str | None = None,
    scope: str | None = None,
) -> VersionedChainEvaluationReport:
    if gold_set.status != 'reviewed':
        raise ValueError('evaluation requires a manually reviewed gold set')
    if gold_set.graph_snapshot_id is None or not gold_set.graph_snapshot_id.strip():
        raise ValueError('evaluation requires a pinned graph_snapshot_id')
    selected_examples = [
        example
        for example in gold_set.examples
        if (split is None or example.split == split)
        and (modality is None or example.modality == modality)
        and (scope is None or example.scope == scope)
    ]
    if not selected_examples:
        raise ValueError('evaluation selection does not match any gold set examples')
    selected_example_ids = {example.example_id for example in selected_examples}
    if set(predictions_by_example) != selected_example_ids:
        raise ValueError('predictions must be provided for exactly the selected examples')
    for example in selected_examples:
        _validate_chain_example_prediction(
            example.example_id,
            predictions_by_example[example.example_id],
        )

    gold_chain_keys: list[tuple[str, str]] = []
    gold_step_keys: list[tuple[str, str, str]] = []
    gold_prereq_pairs: list[tuple[str, str, str, str, bool]] = []

    predicted_chain_keys: list[tuple[str, str]] = []
    predicted_step_keys: list[tuple[str, str, str]] = []
    predicted_prereq_pairs: list[tuple[str, str, str, str, bool]] = []

    gold_chain_evidence_keys: list[tuple[str, str]] = []
    gold_chain_evidence: list[list[EvidenceLocator]] = []
    predicted_chain_evidence_keys: list[tuple[str, str]] = []
    predicted_chain_evidence: list[list[EvidenceLocator]] = []

    gold_step_evidence_keys: list[tuple[str, str, str]] = []
    gold_step_evidence: list[list[EvidenceLocator]] = []
    predicted_step_evidence_keys: list[tuple[str, str, str]] = []
    predicted_step_evidence: list[list[EvidenceLocator]] = []

    correct_order_chains = 0
    evaluated_chains_for_order = 0

    for example in selected_examples:
        prediction = predictions_by_example[example.example_id]
        # gold
        for chain in example.chains:
            chain_key = (example.example_id, chain.chain_id)
            gold_chain_keys.append(chain_key)
            gold_chain_evidence_keys.append(chain_key)
            gold_chain_evidence.append(list(chain.evidence))
            for step in chain.steps:
                step_key = (example.example_id, chain.chain_id, step.step_id)
                gold_step_keys.append(step_key)
                gold_step_evidence_keys.append(step_key)
                gold_step_evidence.append(list(step.evidence))
            # prerequisite relations, deduplicated by endpoint pair within the chain
            seen_prereqs: set[tuple[str, str]] = set()
            for step in chain.steps:
                for prereq in step.prerequisite_step_ids:
                    endpoint_pair = (prereq, step.step_id)
                    if endpoint_pair in seen_prereqs:
                        continue
                    seen_prereqs.add(endpoint_pair)
                    gold_prereq_pairs.append(
                        (example.example_id, chain.chain_id, prereq, step.step_id, True)
                    )
            for relation in chain.step_relations:
                if relation.relation_type != 'prerequisite':
                    continue
                endpoint_pair = (relation.source_step_id, relation.target_step_id)
                if endpoint_pair in seen_prereqs:
                    continue
                seen_prereqs.add(endpoint_pair)
                gold_prereq_pairs.append(
                    (
                        example.example_id,
                        chain.chain_id,
                        relation.source_step_id,
                        relation.target_step_id,
                        relation.required,
                    )
                )
        # predicted
        for chain in prediction.chains:
            chain_key = (example.example_id, chain.chain_id)
            predicted_chain_keys.append(chain_key)
            predicted_chain_evidence_keys.append(chain_key)
            predicted_chain_evidence.append(list(chain.evidence))
            for step in chain.steps:
                step_key = (example.example_id, chain.chain_id, step.step_id)
                predicted_step_keys.append(step_key)
                predicted_step_evidence_keys.append(step_key)
                predicted_step_evidence.append(list(step.evidence))
            seen_predicted_prereqs: set[tuple[str, str]] = set()
            for step in chain.steps:
                for prereq in step.prerequisite_step_ids:
                    endpoint_pair = (prereq, step.step_id)
                    if endpoint_pair in seen_predicted_prereqs:
                        continue
                    seen_predicted_prereqs.add(endpoint_pair)
                    predicted_prereq_pairs.append(
                        (example.example_id, chain.chain_id, prereq, step.step_id, True)
                    )
            for source, target, required in _normalize_predicted_step_relations(chain):
                endpoint_pair = (source, target)
                if endpoint_pair in seen_predicted_prereqs:
                    continue
                seen_predicted_prereqs.add(endpoint_pair)
                predicted_prereq_pairs.append(
                    (example.example_id, chain.chain_id, source, target, required)
                )
        # order correctness for matched chains
        gold_chains_by_id = {chain.chain_id: chain for chain in example.chains}
        pred_chains_by_id = {chain.chain_id: chain for chain in prediction.chains}
        for chain_id, gold_chain in gold_chains_by_id.items():
            if chain_id not in pred_chains_by_id:
                continue
            pred_chain = pred_chains_by_id[chain_id]
            evaluated_chains_for_order += 1
            gold_order = [
                step.step_id for step in sorted(gold_chain.steps, key=lambda s: s.order_index)
            ]
            pred_order = [
                step.step_id for step in sorted(pred_chain.steps, key=lambda s: s.order_index)
            ]
            if (gold_order == pred_order and len(gold_order) > 0) or (
                len(gold_order) == 0 and len(pred_order) == 0
            ):
                correct_order_chains += 1

    # chain/step metrics
    chains_metric = _multiset_metrics(gold_chain_keys, predicted_chain_keys)
    steps_metric = _multiset_metrics(gold_step_keys, predicted_step_keys)
    prereq_metric = _multiset_metrics(gold_prereq_pairs, predicted_prereq_pairs)

    # evidence locators: reuse existing containment/source helpers with identity candidates
    chain_candidate_gold_indices = _chain_step_identity_candidates(
        gold_chain_evidence_keys, predicted_chain_evidence_keys
    )
    step_candidate_gold_indices = _chain_step_identity_candidates(
        gold_step_evidence_keys, predicted_step_evidence_keys
    )

    chain_hits, chain_evaluated = _locator_hits(
        gold_evidence=gold_chain_evidence,
        predicted_evidence=predicted_chain_evidence,
        candidate_gold_indices_by_predicted=chain_candidate_gold_indices,
        matches=_has_containment_match,
    )
    step_hits, step_evaluated = _locator_hits(
        gold_evidence=gold_step_evidence,
        predicted_evidence=predicted_step_evidence,
        candidate_gold_indices_by_predicted=step_candidate_gold_indices,
        matches=_has_containment_match,
    )

    chain_source = _source_locator_metrics(
        gold_evidence=gold_chain_evidence,
        predicted_evidence=predicted_chain_evidence,
        candidate_gold_indices_by_predicted=chain_candidate_gold_indices,
    )
    step_source = _source_locator_metrics(
        gold_evidence=gold_step_evidence,
        predicted_evidence=predicted_step_evidence,
        candidate_gold_indices_by_predicted=step_candidate_gold_indices,
    )

    chain_locator = LocatorHitMetrics(
        hits=chain_hits,
        evaluated_items=chain_evaluated,
        hit_rate=chain_hits / chain_evaluated if chain_evaluated else None,
    )
    step_locator = LocatorHitMetrics(
        hits=step_hits,
        evaluated_items=step_evaluated,
        hit_rate=step_hits / step_evaluated if step_evaluated else None,
    )

    order_metric = ChainOrderMetrics(
        evaluated_chains=evaluated_chains_for_order,
        correct_order_chains=correct_order_chains,
        order_accuracy=(
            correct_order_chains / evaluated_chains_for_order
            if evaluated_chains_for_order
            else None
        ),
    )

    report = ChainEvaluationReport(
        chains=chains_metric,
        steps=steps_metric,
        order=order_metric,
        prerequisites=prereq_metric,
        chain_evidence_locators=chain_locator,
        chain_evidence_locator_sources=chain_source,
        step_evidence_locators=step_locator,
        step_evidence_locator_sources=step_source,
    )

    return VersionedChainEvaluationReport(
        dataset_id=gold_set.dataset_id,
        revision=gold_set.revision,
        gold_set_sha256=chain_gold_set_sha256(gold_set),
        split=split,
        modality=modality,
        scope=scope,
        example_count=len(selected_examples),
        chain_count=len(gold_chain_keys),
        step_count=len(gold_step_keys),
        metrics=report,
    )


def _chain_step_identity_candidates(
    gold_keys: Sequence[object],
    predicted_keys: Sequence[object],
) -> list[tuple[int, ...]]:
    gold_indices_by_key: dict[object, list[int]] = {}
    for index, key in enumerate(gold_keys):
        gold_indices_by_key.setdefault(key, []).append(index)
    return [tuple(gold_indices_by_key.get(key, ())) for key in predicted_keys]


# Aliases for naming variants
DecisionChainGoldSet = ChainGoldSet
DecisionChainGoldExample = ChainGoldExample
GoldChain = GoldChainAnnotation
GoldChainStep = GoldChainStepAnnotation
GoldChainStepAnnotation = GoldChainStepAnnotation
GoldChainStepRelation = GoldChainStepRelation
ChainGoldChain = GoldChainAnnotation
ChainGoldStep = GoldChainStepAnnotation
ChainGoldStepRelation = GoldChainStepRelation

DecisionChainStepPrediction = ChainStepPrediction
save_decision_chain_gold_set = save_chain_gold_set
load_decision_chain_gold_set = load_chain_gold_set
decision_chain_gold_set_sha256 = chain_gold_set_sha256
evaluate_decision_chain_gold_set = evaluate_chain_gold_set
