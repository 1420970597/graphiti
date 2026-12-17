"""Deterministic graph extraction and retrieval evaluation helpers.

The evaluator computes metrics from caller-supplied labels. It does not judge whether
labels are correct or replace domain review of an evaluation corpus.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from business_core.documents import SourceLocator

MetricLabel = TypeVar('MetricLabel')


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    true_positive: int
    predicted: int
    gold: int
    precision: float
    recall: float
    f1: float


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


@dataclass(frozen=True, slots=True)
class RetrievalCase:
    query_id: str
    relevant_source_ids: frozenset[str]
    ranked_source_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.query_id:
            raise ValueError('query_id must not be empty')
        if not self.relevant_source_ids or any(not value for value in self.relevant_source_ids):
            raise ValueError('each retrieval case must have at least one relevant source id')
        if any(not value for value in self.ranked_source_ids):
            raise ValueError('ranked source ids must not be empty strings')


@dataclass(frozen=True, slots=True)
class LocatorHitMetrics:
    hits: int
    evaluated_relations: int
    hit_rate: float


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    query_count: int
    recall_at_k: Mapping[int, float]
    mean_reciprocal_rank: float


@dataclass(frozen=True, slots=True)
class GraphEvaluationReport:
    entities: ClassificationMetrics
    relations: ClassificationMetrics
    evidence_locators: LocatorHitMetrics
    retrieval: RetrievalMetrics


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
) -> GraphEvaluationReport:
    """Measure exact normalized labels, source locator coverage, and ranked retrieval.

    Entity and relation aliases are explicit annotation mappings. No fuzzy matching is
    applied. Locator hit requires an identical source-file hash and the prediction to
    cover every page, block, and character span annotated on the gold locator.
    """
    cutoffs = tuple(recall_at)
    if not cutoffs or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1 for value in cutoffs
    ):
        raise ValueError('recall_at values must be unique positive integers')
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError('recall_at values must be unique positive integers')
    if len({case.query_id for case in retrieval_cases}) != len(retrieval_cases):
        raise ValueError('retrieval query ids must be unique')

    normalize_entity = _normalizer(entity_aliases)
    normalize_predicate = _normalizer(predicate_aliases)
    gold_entity_keys = {normalize_entity(value) for value in gold_entities}
    predicted_entity_keys = {normalize_entity(value) for value in predicted_entities}

    gold_relation_evidence = _relations_by_key(
        gold_relations, normalize_entity, normalize_predicate
    )
    predicted_relation_evidence = _relations_by_key(
        predicted_relations, normalize_entity, normalize_predicate
    )
    locator_hits = sum(
        any(
            _locator_covers(predicted, gold)
            for predicted in predicted_relation_evidence[key]
            for gold in gold_evidence
        )
        for key, gold_evidence in gold_relation_evidence.items()
        if gold_evidence and key in predicted_relation_evidence
    )
    locator_evaluated = sum(bool(evidence) for evidence in gold_relation_evidence.values())

    return GraphEvaluationReport(
        entities=_set_metrics(gold_entity_keys, predicted_entity_keys),
        relations=_set_metrics(set(gold_relation_evidence), set(predicted_relation_evidence)),
        evidence_locators=LocatorHitMetrics(
            hits=locator_hits,
            evaluated_relations=locator_evaluated,
            hit_rate=locator_hits / locator_evaluated if locator_evaluated else 0.0,
        ),
        retrieval=_retrieval_metrics(retrieval_cases, cutoffs),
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


def _set_metrics(gold: set[MetricLabel], predicted: set[MetricLabel]) -> ClassificationMetrics:
    true_positive = len(gold & predicted)
    precision = true_positive / len(predicted) if predicted else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return ClassificationMetrics(
        true_positive=true_positive,
        predicted=len(predicted),
        gold=len(gold),
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _relations_by_key(
    relations: Iterable[RelationTriple], normalize_entity, normalize_predicate
) -> dict[tuple[str, str, str], tuple[EvidenceLocator, ...]]:
    result: dict[tuple[str, str, str], list[EvidenceLocator]] = {}
    for relation in relations:
        key = (
            normalize_entity(relation.subject),
            normalize_predicate(relation.predicate),
            normalize_entity(relation.object),
        )
        result.setdefault(key, []).extend(relation.evidence)
    return {key: tuple(evidence) for key, evidence in result.items()}


def _locator_covers(predicted: EvidenceLocator, gold: EvidenceLocator) -> bool:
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
    for name in ('table_index', 'row_index'):
        gold_value = getattr(gold.locator, name)
        if gold_value is not None:
            if getattr(predicted.locator, name) != gold_value:
                return False
            compared = True
    return compared


def _retrieval_metrics(cases: Sequence[RetrievalCase], cutoffs: Sequence[int]) -> RetrievalMetrics:
    if not cases:
        return RetrievalMetrics(
            query_count=0, recall_at_k={k: 0.0 for k in cutoffs}, mean_reciprocal_rank=0.0
        )

    recalls = {k: [] for k in cutoffs}
    reciprocal_ranks: list[float] = []
    for case in cases:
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

    return RetrievalMetrics(
        query_count=len(cases),
        recall_at_k={k: sum(values) / len(values) for k, values in recalls.items()},
        mean_reciprocal_rank=sum(reciprocal_ranks) / len(reciprocal_ranks),
    )
