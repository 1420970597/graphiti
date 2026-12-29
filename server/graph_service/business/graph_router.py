from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from typing import Annotated, Any, Literal
from uuid import UUID
from weakref import WeakKeyDictionary

from business_core.documents import EvidenceRef, SourceLocator
from fastapi import APIRouter, Depends, HTTPException, Path, Query
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.search.search_config import SearchResults, SearchScope
from pydantic import BaseModel, Field, field_validator, model_validator

from graph_service.business.auth import (
    BusinessPrincipalDep,
    BusinessRole,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import GraphExtractionProfileState
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.graph_corrections import (
    CorrectionConflict,
    EndpointCorrection,
    correction_document_ids,
    effective_endpoints,
    get_correction_history,
    get_corrections,
    save_correction,
)
from graph_service.business.graph_extraction_profiles import GraphExtractionProfile
from graph_service.business.graph_resolution import (
    EpisodeResolutionResponse,
    build_episode_resolution_response,
)
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.graph_search_filters import (
    MAX_GRAPH_SEARCH_FILTER_LENGTH,
    MAX_GRAPH_SEARCH_SUBGRAPH_DEPTH,
    GraphSearchFilters,
    graph_search_scenario_terms,
    graph_search_subgraph_distances,
)
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.retrieval import (
    authorization_search_candidate_limits,
    business_query_vector,
)
from graph_service.business.router import BusinessRepositoryDep
from graph_service.zep_graphiti import ZepGraphiti, ZepGraphitiDep

router = APIRouter(prefix='/api/v1', tags=['graph'], dependencies=[Depends(get_business_principal)])

_EPISODE_LOOKUP_BATCH_SIZE = 64
_EPISODE_LOOKUP_MAX_WINDOW_EDGES = 64
_ENTITY_LOOKUP_BATCH_SIZE = 25

# Authenticated business graph search is a read path, but each request can create
# a graph client with a live database driver and repeatedly expand candidate
# rounds. Keep that work bounded per process so low-privilege traffic cannot
# amplify into saturated graph queries.
MAX_CONCURRENT_GRAPH_SEARCHES = 4
GRAPH_SEARCH_CONCURRENCY_LIMIT = MAX_CONCURRENT_GRAPH_SEARCHES
GRAPH_SEARCH_TIMEOUT_SECONDS = 15.0
GRAPH_SEARCH_ADMISSION_RETRY_AFTER_SECONDS = 5
GRAPH_SEARCH_CAPACITY_DETAIL = 'graph search capacity is at capacity; retry later'
GRAPH_SEARCH_TIMEOUT_DETAIL = 'graph search timed out; retry later'

_GRAPH_SEARCH_ADMISSION_LOCKS: WeakKeyDictionary[Any, asyncio.Lock] = WeakKeyDictionary()
_GRAPH_SEARCH_ADMISSION_ACTIVE: dict[int, int] = {}


def _graph_search_concurrency_limit() -> int:
    for name in (
        'MAX_CONCURRENT_GRAPH_SEARCHES',
        'GRAPH_SEARCH_CONCURRENCY_LIMIT',
        'BUSINESS_GRAPH_SEARCH_CONCURRENCY',
    ):
        value = globals().get(name)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
            return value
    return MAX_CONCURRENT_GRAPH_SEARCHES


def _graph_search_timeout_seconds() -> float:
    for name in (
        'GRAPH_SEARCH_TIMEOUT_SECONDS',
        'BUSINESS_GRAPH_SEARCH_TIMEOUT_SECONDS',
    ):
        value = globals().get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return float(value)
    return GRAPH_SEARCH_TIMEOUT_SECONDS


async def admit_graph_search(principal: BusinessPrincipalDep) -> AsyncIterator[None]:
    """Bound concurrent authenticated graph searches for one API process."""

    loop = asyncio.get_running_loop()
    lock = _GRAPH_SEARCH_ADMISSION_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _GRAPH_SEARCH_ADMISSION_LOCKS[loop] = lock

    limit = _graph_search_concurrency_limit()
    async with lock:
        active = _GRAPH_SEARCH_ADMISSION_ACTIVE.get(id(loop), 0)
        if active >= limit:
            raise HTTPException(
                status_code=503,
                detail=GRAPH_SEARCH_CAPACITY_DETAIL,
                headers={'Retry-After': str(GRAPH_SEARCH_ADMISSION_RETRY_AFTER_SECONDS)},
            )
        _GRAPH_SEARCH_ADMISSION_ACTIVE[id(loop)] = active + 1

    try:
        yield
    finally:
        async with lock:
            active = _GRAPH_SEARCH_ADMISSION_ACTIVE.get(id(loop), 0)
            if active > 0:
                _GRAPH_SEARCH_ADMISSION_ACTIVE[id(loop)] = active - 1
            if _GRAPH_SEARCH_ADMISSION_ACTIVE.get(id(loop), 0) == 0:
                _GRAPH_SEARCH_ADMISSION_ACTIVE.pop(id(loop), None)


GraphSearchAdmissionDep = Annotated[None, Depends(admit_graph_search)]


class GraphEntity(BaseModel):
    uuid: str
    name: str
    summary: str
    labels: list[str]


class GraphEvidence(BaseModel):
    episode_id: str
    document_id: str | None = None
    chunk_id: str | None = None
    file_sha256: str
    chunk_sha256: str
    source_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    source_locators: list[SourceLocator] = Field(default_factory=list)
    parser_version: str | None = None
    chunking_strategy_version: str
    enrichment_model_ids: list[str] = Field(default_factory=list)
    ingest_job_id: str | None = None
    author: str = ''
    source_url: str = ''
    authorization_note: str = ''
    usage_note: str = ''
    excerpt: str


class GraphEvidenceReviewHistory(BaseModel):
    status: Literal['supported', 'partially_supported', 'unsupported']
    reviewer: str
    note: str
    evidence_sha256: str
    updated_at: str
    stale: bool = False


class GraphEvidenceReview(BaseModel):
    status: Literal['supported', 'partially_supported', 'unsupported']
    reviewer: str
    note: str
    evidence_sha256: str
    updated_at: str
    stale: bool = False
    history: list[GraphEvidenceReviewHistory] = Field(default_factory=list)


class GraphEvidenceReviewRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    status: Literal['supported', 'partially_supported', 'unsupported']
    note: str = Field(default='', max_length=2_000)
    expected_evidence_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')

    @model_validator(mode='after')
    def require_explanation_for_negative_assessments(self) -> GraphEvidenceReviewRequest:
        if self.status != 'supported' and not self.note.strip():
            raise ValueError(
                'a review note is required unless the evidence fully supports the fact'
            )
        return self


class GraphRelation(BaseModel):
    uuid: str
    name: str
    fact: str
    source_node_uuid: str
    source_name: str | None = None
    target_node_uuid: str
    target_name: str | None = None
    evidence_sha256: str
    raw_evidence_sha256: str | None = None
    fact_truncated: bool = False
    evidence: list[GraphEvidence]
    evidence_review: GraphEvidenceReview | None = None
    correction_revision: int = 0
    correction_stale: bool = False
    retrieval_rank: int | None = None
    rrf_score: float | None = None
    matched_filters: list[str] = Field(default_factory=list)
    subgraph_distance: int | None = None


class GraphRelationCorrectionRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    expected_revision: int = Field(ge=0, strict=True)
    expected_raw_evidence_sha256: str = Field(pattern=r'^[0-9a-f]{64}$', strict=True)
    action: Literal['split', 'merge', 'restore']
    endpoint: Literal['source', 'target']
    reason: str = Field(min_length=1, max_length=2_000, strict=True)
    target_uuid: str | None = Field(default=None, min_length=1, max_length=500, strict=True)
    target_edge_uuid: str | None = Field(default=None, min_length=1, max_length=500, strict=True)

    @field_validator('reason')
    @classmethod
    def require_reason_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('correction reason must not be blank')
        return value.strip()

    @field_validator('target_uuid', 'target_edge_uuid')
    @classmethod
    def require_target_identifier(cls, value: str | None) -> str | None:
        if value is not None and (
            not value.strip() or value != value.strip() or any(ch.isspace() for ch in value)
        ):
            raise ValueError('correction target must be a non-blank identifier')
        return value

    @model_validator(mode='after')
    def validate_target_fields(self) -> GraphRelationCorrectionRequest:
        has_target = self.target_uuid is not None or self.target_edge_uuid is not None
        if self.action == 'merge':
            if self.target_uuid is None or self.target_edge_uuid is None:
                raise ValueError('merge corrections require both target_uuid and target_edge_uuid')
        elif has_target:
            raise ValueError(
                'target_uuid and target_edge_uuid are only allowed for merge corrections'
            )
        return self


class GraphRelationCorrectionResponse(BaseModel):
    edge_uuid: str
    revision: int
    raw_evidence_sha256: str
    history: list[EndpointCorrection]


class GraphSearchDiagnostics(BaseModel):
    active_filters: list[str] = Field(default_factory=list)
    authorized_candidates_considered: int = 0
    matched_candidates: int = 0
    filtered_out_candidates: int = 0
    returned_relations: int = 0
    filter_truncated: bool = False


class GraphSearchResult(BaseModel):
    graph_scope: str
    query: str
    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)
    evidence_count: int
    unverified_source_count: int
    candidate_limit_reached: bool = False
    candidate_limit: int
    diagnostics: GraphSearchDiagnostics = Field(default_factory=GraphSearchDiagnostics)
    note: str


@dataclass(frozen=True, slots=True)
class _AuthorizedGraphCandidate:
    edge: Any
    evidence: list[GraphEvidence]
    raw_evidence_sha256: str
    effective_source_uuid: str
    effective_target_uuid: str
    effective_evidence_sha256: str
    correction: EndpointCorrection | None
    correction_stale: bool
    basic_match: bool


@dataclass(frozen=True, slots=True)
class _VerifiedGraphSearchOutcome:
    result: SearchResults
    entities: list[GraphEntity]
    relations: list[GraphRelation]
    relation_fingerprints: dict[str, str]
    unverified_source_count: int
    candidate_limit_reached: bool
    search_candidate_limit: int
    diagnostics: GraphSearchDiagnostics

    def _legacy_tuple(self) -> tuple[Any, ...]:
        return (
            self.result,
            self.entities,
            self.relations,
            self.relation_fingerprints,
            self.unverified_source_count,
            self.candidate_limit_reached,
            self.search_candidate_limit,
        )

    def __iter__(self) -> Iterator[Any]:
        return iter(self._legacy_tuple())

    def __len__(self) -> int:
        return 7

    def __getitem__(self, index: int | slice) -> Any:
        return self._legacy_tuple()[index]


class GraphExtractionProfileRequest(BaseModel):
    model_config = {'extra': 'forbid'}

    graph_scope: str = Field(min_length=1, max_length=200)
    profile: GraphExtractionProfile


def _review_source_references(evidence: list[GraphEvidence]) -> list[EvidenceRef]:
    return [
        EvidenceRef(
            kind='episode',
            source_id=source.episode_id,
            document_id=source.document_id,
            file_sha256=source.file_sha256,
            chunk_id=source.chunk_id,
            chunk_sha256=source.chunk_sha256,
            page_start=source.page_start,
            page_end=source.page_end,
            source_locators=tuple(source.source_locators),
            parser_version=source.parser_version,
            chunking_strategy_version=source.chunking_strategy_version,
            enrichment_model_ids=tuple(source.enrichment_model_ids),
        )
        for source in evidence
    ]


def _in_graph_scope(item: Any, graph_scope: str) -> bool:
    return getattr(item, 'group_id', None) == graph_scope


def _reference_text(reference: Any, field: str) -> str:
    value = getattr(reference, field, '')
    return value if isinstance(value, str) else ''


def _graph_evidence(episode: Any, reference: Any) -> GraphEvidence:
    ingest_job_id = (episode.episode_metadata or {}).get('ingest_job_id')
    return GraphEvidence(
        episode_id=episode.uuid,
        document_id=reference.document_id,
        chunk_id=reference.chunk_id,
        file_sha256=reference.file_sha256,
        chunk_sha256=reference.chunk_sha256,
        source_title=reference.source_title,
        page_start=reference.page_start,
        page_end=reference.page_end,
        source_locators=list(reference.source_locators),
        parser_version=reference.parser_version,
        chunking_strategy_version=reference.chunking_strategy_version,
        enrichment_model_ids=list(reference.enrichment_model_ids),
        ingest_job_id=ingest_job_id if isinstance(ingest_job_id, str) else None,
        author=_reference_text(reference, 'author'),
        source_url=_reference_text(reference, 'source_url'),
        authorization_note=_reference_text(reference, 'authorization_note'),
        usage_note=_reference_text(reference, 'usage_note'),
        excerpt=reference.excerpt[:1_000],
    )


def _verified_graph_evidence(
    episode: Any,
    *,
    document_store: DocumentStoreDep,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None,
) -> GraphEvidence | None:
    reference = verified_episode_reference(
        episode,
        document_store=document_store,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    if reference is None or reference.file_sha256 is None or reference.chunk_sha256 is None:
        return None
    return _graph_evidence(episode, reference)


async def _load_verified_relation(
    *,
    graphiti: ZepGraphiti,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graph_scope: str,
    edge_uuid: str,
) -> tuple[Any, list[GraphEvidence], str]:
    try:
        edge = await graphiti.edges.entity.get_by_uuid(edge_uuid, graph_scope)
    except EdgeNotFoundError as error:
        raise HTTPException(status_code=404, detail='graph relation not found') from error
    if getattr(edge, 'uuid', None) != edge_uuid or getattr(edge, 'group_id', None) != graph_scope:
        raise HTTPException(status_code=404, detail='graph relation not found')
    raw_episode_ids = getattr(edge, 'episodes', None)
    episode_ids = list(raw_episode_ids or []) if raw_episode_ids is not None else []
    if not episode_ids:
        raise HTTPException(status_code=409, detail='relation has no complete verified evidence')
    allowed_corpus_ids = None if principal.can_access_all_scopes else principal.corpus_ids or set()
    evidence: list[GraphEvidence] = []
    for episode_id in episode_ids:
        try:
            episode = await graphiti.nodes.episode.get_by_uuid(episode_id, graph_scope)
        except NodeNotFoundError as error:
            raise HTTPException(
                status_code=409, detail='relation evidence changed and must be re-ingested'
            ) from error
        if (
            getattr(episode, 'uuid', None) != episode_id
            or getattr(episode, 'group_id', None) != graph_scope
        ):
            raise HTTPException(
                status_code=409, detail='relation evidence changed and must be re-ingested'
            )
        reference = verified_episode_reference(
            episode,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
        )
        if reference is None or reference.file_sha256 is None or reference.chunk_sha256 is None:
            raise HTTPException(
                status_code=409, detail='relation evidence is unavailable or outside your scope'
            )
        evidence.append(_graph_evidence(episode, reference))
    if len(evidence) != len(episode_ids):
        raise HTTPException(status_code=409, detail='relation has no complete verified evidence')
    raw_evidence_sha256 = relation_evidence_hash(
        edge.fact,
        _review_source_references(evidence),
        graph_scope=graph_scope,
        edge_uuid=edge.uuid,
        edge_name=edge.name,
        source_node_uuid=edge.source_node_uuid,
        target_node_uuid=edge.target_node_uuid,
    )
    return edge, evidence, raw_evidence_sha256


def _correction_dependencies_visible(
    correction: EndpointCorrection | None,
    *,
    document_store: Any,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None,
    document_cache: dict[str, Any | None],
) -> bool:
    if correction is None:
        return True
    for document_id in correction_document_ids(correction):
        if document_id in document_cache:
            document = document_cache[document_id]
        else:
            document = document_store.get(document_id)
            document_cache[document_id] = document
        if (
            document is None
            or getattr(document, 'group_id', None) != graph_scope
            or getattr(document, 'ingest_status', None) != 'completed'
            or not getattr(document, 'corpus_id', None)
            or (allowed_corpus_ids is not None and document.corpus_id not in allowed_corpus_ids)
        ):
            return False
    return True


def _effective_endpoint_name(
    entity_names: dict[str, str],
    *,
    correction: EndpointCorrection | None,
    correction_stale: bool,
    effective_uuid: str,
    alias_uuid: str | None,
) -> str | None:
    name = entity_names.get(effective_uuid)
    if name is not None:
        return name
    if correction is not None and not correction_stale and alias_uuid is not None:
        return entity_names.get(alias_uuid)
    return None


async def _load_episode_batch(
    graphiti: ZepGraphiti,
    episode_ids: list[str],
    *,
    graph_scope: str,
    episode_cache: dict[str, GraphEvidence | None],
    document_store: DocumentStoreDep,
    allowed_corpus_ids: set[str] | None,
) -> set[str]:
    """Load one bounded episode batch and return ids newly resolved as unverified."""
    if not episode_ids:
        return set()
    try:
        episodes = await graphiti.nodes.episode.get_by_uuids(episode_ids, group_id=graph_scope)
    except NodeNotFoundError:
        episodes = []
    requested_ids = set(episode_ids)
    episodes_by_id = {
        episode.uuid: episode
        for episode in (episodes or [])
        if getattr(episode, 'uuid', None) in requested_ids and _in_graph_scope(episode, graph_scope)
    }
    newly_unverified: set[str] = set()
    for episode_id in episode_ids:
        if episode_id in episode_cache:
            continue
        episode = episodes_by_id.get(episode_id)
        source = (
            _verified_graph_evidence(
                episode,
                document_store=document_store,
                graph_scope=graph_scope,
                allowed_corpus_ids=allowed_corpus_ids,
            )
            if episode is not None
            else None
        )
        episode_cache[episode_id] = source
        if source is None:
            newly_unverified.add(episode_id)
    return newly_unverified


async def _load_entity_names(
    graphiti: ZepGraphiti,
    entity_ids: list[str],
    *,
    graph_scope: str,
    known_names: dict[str, str],
) -> None:
    missing_ids = list(
        dict.fromkeys(entity_id for entity_id in entity_ids if entity_id not in known_names)
    )
    for batch_start in range(0, len(missing_ids), _ENTITY_LOOKUP_BATCH_SIZE):
        batch_ids = missing_ids[batch_start : batch_start + _ENTITY_LOOKUP_BATCH_SIZE]
        try:
            entities = await graphiti.nodes.entity.get_by_uuids(batch_ids, graph_scope)
        except NodeNotFoundError:
            continue
        requested_ids = set(batch_ids)
        for entity in entities or []:
            entity_id = getattr(entity, 'uuid', None)
            if entity_id not in requested_ids or not _in_graph_scope(entity, graph_scope):
                continue
            name = getattr(entity, 'name', None)
            if isinstance(name, str):
                known_names[entity_id] = name


def _valid_rrf_score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        score = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(score) or score < 0:
        return None
    return score


def _raw_edge_rrf_scores(result: Any) -> dict[str, float | None]:
    raw_edges = getattr(result, 'edges', None)
    raw_scores = getattr(result, 'edge_reranker_scores', None)
    if not isinstance(raw_edges, list | tuple) or not isinstance(raw_scores, list | tuple):
        return {}
    if len(raw_edges) != len(raw_scores):
        return {}
    scores: dict[str, float | None] = {}
    ambiguous: set[str] = set()
    for edge, raw_score in zip(raw_edges, raw_scores, strict=True):
        edge_uuid = getattr(edge, 'uuid', None)
        if not isinstance(edge_uuid, str) or not edge_uuid:
            continue
        if edge_uuid in scores:
            ambiguous.add(edge_uuid)
            continue
        scores[edge_uuid] = _valid_rrf_score(raw_score)
    for edge_uuid in ambiguous:
        scores[edge_uuid] = None
    return scores


def _evidence_match_texts(evidence: list[GraphEvidence]) -> tuple[str, ...]:
    texts: list[str] = []
    for source in evidence:
        if source.excerpt:
            texts.append(source.excerpt)
        if source.source_title:
            texts.append(source.source_title)
    return tuple(texts)


async def _search_verified_relations(
    *,
    graphiti: ZepGraphiti,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    graph_scope: str,
    query: str,
    limit: int,
    entity_uuid: str | None = None,
    relation_type: str | None = None,
    topic: str | None = None,
    subgraph_root_uuid: str | None = None,
    subgraph_depth: int | None = None,
    scenario_active: bool = False,
    scenario_terms: tuple[str, ...] = (),
) -> _VerifiedGraphSearchOutcome:
    filters = GraphSearchFilters(
        entity_uuid=entity_uuid,
        relation_type=relation_type,
        topic=topic,
        subgraph_root_uuid=subgraph_root_uuid,
        subgraph_depth=subgraph_depth,
        scenario_active=scenario_active,
        scenario_terms=scenario_terms,
    )
    active_filter_names = list(filters.active_names)
    episode_cache: dict[str, GraphEvidence | None] = {}
    document_cache: dict[str, Any | None] = {}
    allowed_corpus_ids = None if principal.can_access_all_scopes else principal.corpus_ids or set()
    include_raw_digest = principal.can_access_all_scopes
    include_rrf_scores = principal.can_access_all_scopes
    result: SearchResults | None = None
    relations: list[GraphRelation] = []
    relation_fingerprints: dict[str, str] = {}
    correction_states: list[tuple[GraphRelation, str, str, EndpointCorrection | None]] = []
    corrections_cache: dict[str, EndpointCorrection] = {}
    entity_names: dict[str, str] = {}
    unverified_source_count = 0
    baseline_unverified_source_count: int | None = None
    candidate_limit_reached = False
    search_candidate_limit = 0
    final_diagnostics = GraphSearchDiagnostics(active_filters=active_filter_names)
    candidate_limits = authorization_search_candidate_limits(limit)
    query_vector = await business_query_vector(
        graphiti,
        graph_scope,
        query,
        allowed_corpus_ids=allowed_corpus_ids,
    )

    for candidate_limit in candidate_limits:
        search_candidate_limit = candidate_limit
        search_kwargs: dict[str, Any] = {
            'query': query,
            'group_ids': [graph_scope],
            'scope': [SearchScope.edges, SearchScope.nodes],
            'limit': candidate_limit,
        }
        if query_vector is not None:
            search_kwargs['query_vector'] = query_vector
        result = await graphiti.search(**search_kwargs)
        round_rrf_scores = _raw_edge_rrf_scores(result)
        scoped_edges = [edge for edge in result.edges if edge.group_id == graph_scope]
        scoped_nodes = [node for node in result.nodes if _in_graph_scope(node, graph_scope)]
        entity_names = {node.uuid: node.name for node in scoped_nodes}
        relations = []
        relation_fingerprints = {}
        correction_states = []
        subgraph_candidates: list[_AuthorizedGraphCandidate] = []
        encountered_unverified_ids: set[str] = set()
        authorized_seen = 0
        round_authorized_considered = 0
        round_matched_candidates = 0
        round_filtered_out = 0
        edge_offset = 0
        window_edges = min(max(limit, 1), _EPISODE_LOOKUP_MAX_WINDOW_EDGES)
        while edge_offset < len(scoped_edges) and (
            filters.subgraph_active or len(relations) < limit
        ):
            # Until the unfiltered search would have stopped, mirror its window
            # progression and source disclosure exactly. Afterwards, backfill
            # for filtered matches without observing further hidden sources.
            baseline_active = baseline_unverified_source_count is None and authorized_seen < limit
            authorized_before_window = authorized_seen
            window_size = min(
                window_edges,
                _EPISODE_LOOKUP_MAX_WINDOW_EDGES,
                len(scoped_edges) - edge_offset,
            )
            window = scoped_edges[edge_offset : edge_offset + window_size]
            pending_ids: list[str] = []
            pending_seen: set[str] = set()
            for edge in window:
                for episode_id in edge.episodes or []:
                    if episode_id in episode_cache or episode_id in pending_seen:
                        continue
                    pending_seen.add(episode_id)
                    pending_ids.append(episode_id)
            for batch_start in range(0, len(pending_ids), _EPISODE_LOOKUP_BATCH_SIZE):
                await _load_episode_batch(
                    graphiti,
                    pending_ids[batch_start : batch_start + _EPISODE_LOOKUP_BATCH_SIZE],
                    graph_scope=graph_scope,
                    episode_cache=episode_cache,
                    document_store=document_store,
                    allowed_corpus_ids=allowed_corpus_ids,
                )
            relations_before_window = len(relations)
            candidates: list[tuple[Any, list[GraphEvidence], list[EvidenceRef], str]] = []
            for edge in window:
                episode_ids = edge.episodes or []
                evidence: list[GraphEvidence] = []
                for episode_id in episode_ids:
                    source = episode_cache.get(episode_id)
                    if source is None:
                        # A filtered search may scan past the point where an
                        # unfiltered search would have stopped. Count only what
                        # that unfiltered window would have read so a filter
                        # cannot observe more hidden sources.
                        if baseline_active:
                            encountered_unverified_ids.add(episode_id)
                    else:
                        evidence.append(source)
                if not episode_ids or len(evidence) != len(episode_ids):
                    continue
                source_references = _review_source_references(evidence)
                raw_evidence_sha256 = relation_evidence_hash(
                    edge.fact,
                    source_references,
                    graph_scope=graph_scope,
                    edge_uuid=edge.uuid,
                    edge_name=edge.name,
                    source_node_uuid=edge.source_node_uuid,
                    target_node_uuid=edge.target_node_uuid,
                )
                candidates.append((edge, evidence, source_references, raw_evidence_sha256))
            missing_correction_ids = list(
                dict.fromkeys(
                    edge.uuid for edge, _, _, _ in candidates if edge.uuid not in corrections_cache
                )
            )
            if missing_correction_ids:
                corrections_cache.update(
                    get_corrections(repository, graph_scope, missing_correction_ids)
                )
            for edge, evidence, source_references, raw_evidence_sha256 in candidates:
                if not filters.subgraph_active and len(relations) >= limit:
                    break
                correction = corrections_cache.get(edge.uuid)
                if not _correction_dependencies_visible(
                    correction,
                    document_store=document_store,
                    graph_scope=graph_scope,
                    allowed_corpus_ids=allowed_corpus_ids,
                    document_cache=document_cache,
                ):
                    continue
                raw_source_uuid = edge.source_node_uuid
                raw_target_uuid = edge.target_node_uuid
                effective_source_uuid = raw_source_uuid
                effective_target_uuid = raw_target_uuid
                effective_evidence_sha256 = raw_evidence_sha256
                correction_stale = False
                if correction is not None:
                    try:
                        effective_source_uuid, effective_target_uuid = effective_endpoints(
                            correction,
                            raw_evidence_sha256=raw_evidence_sha256,
                            source_node_uuid=raw_source_uuid,
                            target_node_uuid=raw_target_uuid,
                        )
                    except CorrectionConflict:
                        correction_stale = True
                    else:
                        effective_evidence_sha256 = relation_evidence_hash(
                            edge.fact,
                            source_references,
                            graph_scope=graph_scope,
                            edge_uuid=edge.uuid,
                            edge_name=edge.name,
                            source_node_uuid=effective_source_uuid,
                            target_node_uuid=effective_target_uuid,
                        )
                authorized_seen += 1
                round_authorized_considered += 1
                evidence_texts = _evidence_match_texts(evidence)
                if filters.subgraph_active:
                    subgraph_candidates.append(
                        _AuthorizedGraphCandidate(
                            edge=edge,
                            evidence=evidence,
                            raw_evidence_sha256=raw_evidence_sha256,
                            effective_source_uuid=effective_source_uuid,
                            effective_target_uuid=effective_target_uuid,
                            effective_evidence_sha256=effective_evidence_sha256,
                            correction=correction,
                            correction_stale=correction_stale,
                            basic_match=filters.matches_basic(
                                source_uuid=effective_source_uuid,
                                target_uuid=effective_target_uuid,
                                relation_name=edge.name,
                                fact=edge.fact[:20_000],
                                evidence_texts=evidence_texts,
                            ),
                        )
                    )
                    continue
                if not filters.matches(
                    source_uuid=effective_source_uuid,
                    target_uuid=effective_target_uuid,
                    relation_name=edge.name,
                    fact=edge.fact[:20_000],
                    evidence_texts=evidence_texts,
                    subgraph_distance=None,
                ):
                    if filters.active:
                        round_filtered_out += 1
                    continue
                round_matched_candidates += 1
                relation = GraphRelation(
                    uuid=edge.uuid,
                    name=edge.name,
                    fact=edge.fact[:20_000],
                    source_node_uuid=effective_source_uuid,
                    target_node_uuid=effective_target_uuid,
                    evidence_sha256=effective_evidence_sha256,
                    raw_evidence_sha256=raw_evidence_sha256 if include_raw_digest else None,
                    evidence=evidence,
                    fact_truncated=len(edge.fact) > 20_000,
                    correction_revision=correction.revision if correction is not None else 0,
                    correction_stale=correction_stale,
                    retrieval_rank=len(relations) + 1,
                    rrf_score=(round_rrf_scores.get(edge.uuid) if include_rrf_scores else None),
                    matched_filters=active_filter_names,
                )
                relations.append(relation)
                relation_fingerprints[edge.uuid] = effective_evidence_sha256
                correction_states.append((relation, raw_source_uuid, raw_target_uuid, correction))
            edge_offset += len(window)
            if filters.subgraph_active:
                # Candidate-order-independent subgraph matching requires the
                # bounded candidate set before distances can be resolved.
                baseline_stopped = baseline_active and authorized_seen >= limit
                if baseline_active and not baseline_stopped:
                    if authorized_seen == authorized_before_window:
                        window_edges = min(window_edges * 2, _EPISODE_LOOKUP_MAX_WINDOW_EDGES)
                    else:
                        window_edges = max(limit - authorized_seen, 1)
                else:
                    window_edges = _EPISODE_LOOKUP_MAX_WINDOW_EDGES
                continue
            if len(relations) >= limit:
                break
            baseline_stopped = baseline_active and authorized_seen >= limit
            if baseline_active and not baseline_stopped:
                # The unfiltered search sized its windows from the growing
                # authorized result count, not from filtered matches.
                if authorized_seen == authorized_before_window:
                    window_edges = min(window_edges * 2, _EPISODE_LOOKUP_MAX_WINDOW_EDGES)
                else:
                    window_edges = max(limit - authorized_seen, 1)
            elif len(relations) == relations_before_window:
                window_edges = min(window_edges * 2, _EPISODE_LOOKUP_MAX_WINDOW_EDGES)
            else:
                window_edges = max(limit - len(relations), 1)
        if filters.subgraph_active:
            assert filters.subgraph_root_uuid is not None
            distances = graph_search_subgraph_distances(
                filters.subgraph_root_uuid,
                (
                    (record.effective_source_uuid, record.effective_target_uuid)
                    for record in subgraph_candidates
                ),
                max_depth=filters.effective_subgraph_depth - 1,
            )
            for record in subgraph_candidates:
                source_distance = distances.get(record.effective_source_uuid)
                target_distance = distances.get(record.effective_target_uuid)
                endpoint_distances = [
                    distance
                    for distance in (source_distance, target_distance)
                    if distance is not None
                ]
                subgraph_distance = min(endpoint_distances) if endpoint_distances else None
                if not (
                    record.basic_match
                    and filters.matches_subgraph(subgraph_distance=subgraph_distance)
                ):
                    round_filtered_out += 1
                    continue
                round_matched_candidates += 1
                if len(relations) >= limit:
                    continue
                relation = GraphRelation(
                    uuid=record.edge.uuid,
                    name=record.edge.name,
                    fact=record.edge.fact[:20_000],
                    source_node_uuid=record.effective_source_uuid,
                    target_node_uuid=record.effective_target_uuid,
                    evidence_sha256=record.effective_evidence_sha256,
                    raw_evidence_sha256=(
                        record.raw_evidence_sha256 if include_raw_digest else None
                    ),
                    evidence=record.evidence,
                    fact_truncated=len(record.edge.fact) > 20_000,
                    correction_revision=(
                        record.correction.revision if record.correction is not None else 0
                    ),
                    correction_stale=record.correction_stale,
                    retrieval_rank=len(relations) + 1,
                    rrf_score=(
                        round_rrf_scores.get(record.edge.uuid) if include_rrf_scores else None
                    ),
                    matched_filters=active_filter_names,
                    subgraph_distance=subgraph_distance,
                )
                relations.append(relation)
                relation_fingerprints[record.edge.uuid] = record.effective_evidence_sha256
                correction_states.append(
                    (
                        relation,
                        record.edge.source_node_uuid,
                        record.edge.target_node_uuid,
                        record.correction,
                    )
                )
        if baseline_unverified_source_count is None and authorized_seen >= limit:
            baseline_unverified_source_count = len(encountered_unverified_ids)
        unverified_source_count = (
            baseline_unverified_source_count
            if baseline_unverified_source_count is not None
            else len(encountered_unverified_ids)
        )
        candidate_limit_reached = (
            len(relations) < limit
            and len(scoped_edges) >= candidate_limit
            and candidate_limit == candidate_limits[-1]
        )
        final_diagnostics = GraphSearchDiagnostics(
            active_filters=active_filter_names,
            authorized_candidates_considered=round_authorized_considered,
            matched_candidates=round_matched_candidates,
            filtered_out_candidates=(round_filtered_out if filters.active else 0),
            returned_relations=len(relations),
            filter_truncated=filters.active and len(relations) < limit,
        )
        if (
            len(relations) >= limit
            or len(scoped_edges) < candidate_limit
            or candidate_limit == candidate_limits[-1]
        ):
            break

    if result is None:
        raise RuntimeError('graph search returned no result')

    extra_endpoint_uuids: list[str] = []
    for relation, raw_source_uuid, raw_target_uuid, correction in correction_states:
        if correction is None or relation.correction_stale:
            continue
        if relation.source_node_uuid != raw_source_uuid:
            extra_endpoint_uuids.append(raw_source_uuid)
        if relation.target_node_uuid != raw_target_uuid:
            extra_endpoint_uuids.append(raw_target_uuid)
        if correction.source_alias_uuid is not None:
            extra_endpoint_uuids.append(correction.source_alias_uuid)
        if correction.target_alias_uuid is not None:
            extra_endpoint_uuids.append(correction.target_alias_uuid)
    await _load_entity_names(
        graphiti,
        [
            *[
                endpoint_id
                for relation in relations
                for endpoint_id in (
                    relation.source_node_uuid,
                    relation.target_node_uuid,
                )
            ],
            *extra_endpoint_uuids,
        ],
        graph_scope=graph_scope,
        known_names=entity_names,
    )
    for relation, _raw_source_uuid, _raw_target_uuid, correction in correction_states:
        relation.source_name = _effective_endpoint_name(
            entity_names,
            correction=correction,
            correction_stale=relation.correction_stale,
            effective_uuid=relation.source_node_uuid,
            alias_uuid=(correction.source_alias_uuid if correction is not None else None),
        )
        relation.target_name = _effective_endpoint_name(
            entity_names,
            correction=correction,
            correction_stale=relation.correction_stale,
            effective_uuid=relation.target_node_uuid,
            alias_uuid=(correction.target_alias_uuid if correction is not None else None),
        )
    visible_entity_ids = {
        endpoint_id
        for relation in relations
        for endpoint_id in (relation.source_node_uuid, relation.target_node_uuid)
    }
    entities = [
        GraphEntity(
            uuid=node.uuid,
            name=node.name,
            summary='',
            labels=node.labels,
        )
        for node in result.nodes
        if node.uuid in visible_entity_ids and _in_graph_scope(node, graph_scope)
    ]
    return _VerifiedGraphSearchOutcome(
        result=result,
        entities=entities,
        relations=relations,
        relation_fingerprints=relation_fingerprints,
        unverified_source_count=unverified_source_count,
        candidate_limit_reached=candidate_limit_reached,
        search_candidate_limit=search_candidate_limit,
        diagnostics=final_diagnostics,
    )

def authorize_graph_scope(
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
    principal: BusinessPrincipalDep,
) -> str:
    require_graph_scope(principal, graph_scope)
    return graph_scope


@router.get('/graph/extraction-profile')
async def get_graph_extraction_profile(
    graph_scope: Annotated[str, Depends(authorize_graph_scope)],
    document_store: DocumentStoreDep,
) -> dict[str, object]:
    return _extraction_profile_response(document_store.get_graph_extraction_profile(graph_scope))


@router.post(
    '/graph/extraction-profile',
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def create_graph_extraction_profile(
    request: GraphExtractionProfileRequest,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> dict[str, object]:
    require_graph_scope(principal, request.graph_scope)
    try:
        result = document_store.create_graph_extraction_profile(
            request.graph_scope, request.profile
        )
        return _extraction_profile_response(result)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


@router.get(
    '/graph/episodes/{episode_uuid}/resolution',
    response_model=EpisodeResolutionResponse,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def get_graph_episode_resolution(
    episode_uuid: Annotated[str, Path(min_length=1, max_length=300)],
    graph_scope: Annotated[str, Depends(authorize_graph_scope)],
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> EpisodeResolutionResponse:
    require_graph_scope(principal, graph_scope)
    try:
        episode = await graphiti.nodes.episode.get_by_uuid(episode_uuid, graph_scope)
    except NodeNotFoundError as error:
        raise HTTPException(status_code=404, detail='graph episode not found') from error
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='graph episode resolution is unavailable'
        ) from error
    if (
        getattr(episode, 'uuid', None) != episode_uuid
        or getattr(episode, 'group_id', None) != graph_scope
    ):
        raise HTTPException(status_code=404, detail='graph episode not found')

    allowed_corpus_ids = None if principal.can_access_all_scopes else principal.corpus_ids or set()
    try:
        reference = verified_episode_reference(
            episode,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
        )
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='graph episode source is unavailable'
        ) from error
    if (
        reference is None
        or not isinstance(reference.document_id, str)
        or not reference.document_id
        or not isinstance(reference.chunk_id, str)
        or not reference.chunk_id
    ):
        raise HTTPException(status_code=409, detail='graph episode source is unavailable')

    try:
        return build_episode_resolution_response(
            episode_id=episode.uuid,
            document_id=reference.document_id,
            chunk_id=reference.chunk_id,
            metadata=getattr(episode, 'episode_metadata', None),
        )
    except Exception as error:
        raise HTTPException(
            status_code=409, detail='graph episode resolution record is invalid'
        ) from error


def _extraction_profile_response(value: GraphExtractionProfileState) -> dict[str, object]:
    history = value.get('history', [])
    history_items = history if isinstance(history, list) else []
    return {
        'profile': value.get('profile'),
        'version': value.get('profile_version'),
        'sha256': value.get('profile_hash'),
        'pinned': value.get('pinned', False),
        'locked': value.get('locked', False),
        'history': [
            {
                'version': item.get('version'),
                'sha256': item.get('profile_hash'),
                'created_at': item.get('created_at'),
            }
            for item in history_items
            if isinstance(item, dict)
        ],
    }


@router.get('/graph/search', response_model=GraphSearchResult)
async def search_graph(
    graph_scope: Annotated[str, Depends(authorize_graph_scope)],
    graph_search_admission: GraphSearchAdmissionDep,
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    query: Annotated[str, Query(min_length=2, max_length=2_000)],
    limit: Annotated[int, Query(ge=1, le=25)] = 10,
    entity_uuid: Annotated[
        str | None, Query(min_length=1, max_length=MAX_GRAPH_SEARCH_FILTER_LENGTH)
    ] = None,
    relation_type: Annotated[
        str | None, Query(min_length=1, max_length=MAX_GRAPH_SEARCH_FILTER_LENGTH)
    ] = None,
    topic: Annotated[
        str | None, Query(min_length=1, max_length=MAX_GRAPH_SEARCH_FILTER_LENGTH)
    ] = None,
    subgraph_root_uuid: Annotated[
        str | None, Query(min_length=1, max_length=MAX_GRAPH_SEARCH_FILTER_LENGTH)
    ] = None,
    subgraph_depth: Annotated[
        int | None, Query(ge=1, le=MAX_GRAPH_SEARCH_SUBGRAPH_DEPTH)
    ] = None,
    scenario_id: UUID | None = None,
    scenario_snapshot_version: Annotated[int | None, Query(ge=1)] = None,
) -> GraphSearchResult:
    if topic is not None and not topic.strip():
        raise HTTPException(status_code=422, detail='topic must not be blank')
    if subgraph_root_uuid is not None and not subgraph_root_uuid.strip():
        raise HTTPException(status_code=422, detail='subgraph_root_uuid must not be blank')
    if subgraph_depth is not None and subgraph_root_uuid is None:
        raise HTTPException(status_code=422, detail='subgraph_depth requires subgraph_root_uuid')
    if (scenario_id is None) != (scenario_snapshot_version is None):
        raise HTTPException(
            status_code=422,
            detail='scenario_id and scenario_snapshot_version must be provided together',
        )
    scenario_active = scenario_id is not None and scenario_snapshot_version is not None
    if scenario_active and not principal.roles.intersection(
        {BusinessRole.DATA_ADMIN, BusinessRole.DATA_PREPARER, BusinessRole.SYSTEM_ADMIN}
    ):
        raise HTTPException(status_code=403, detail='insufficient business role')
    effective_subgraph_depth = (
        (1 if subgraph_depth is None else subgraph_depth)
        if subgraph_root_uuid is not None
        else None
    )
    try:
        async with asyncio.timeout(_graph_search_timeout_seconds()):
            scenario_terms: tuple[str, ...] = ()
            if scenario_active:
                assert scenario_id is not None
                assert scenario_snapshot_version is not None
                snapshot = repository.get_snapshot(scenario_id, scenario_snapshot_version)
                if snapshot is not None and snapshot.graph_scope == graph_scope:
                    scenario_terms = graph_search_scenario_terms(snapshot.data)
            outcome = await _search_verified_relations(
                graphiti=graphiti,
                document_store=document_store,
                repository=repository,
                principal=principal,
                graph_scope=graph_scope,
                query=query,
                limit=limit,
                entity_uuid=entity_uuid,
                relation_type=relation_type,
                topic=topic,
                subgraph_root_uuid=subgraph_root_uuid,
                subgraph_depth=effective_subgraph_depth,
                scenario_active=scenario_active,
                scenario_terms=scenario_terms,
            )
            entities = outcome.entities
            relations = outcome.relations
            relation_fingerprints = outcome.relation_fingerprints
            unverified_source_count = outcome.unverified_source_count
            candidate_limit_reached = outcome.candidate_limit_reached
            search_candidate_limit = outcome.search_candidate_limit
            diagnostics = outcome.diagnostics
        allowed_corpus_ids = (
            None if principal.can_access_all_scopes else principal.corpus_ids or set()
        )
        saved_reviews = repository.get_graph_relation_reviews(
            graph_scope, [relation.uuid for relation in relations]
        )
        review_history = repository.get_graph_relation_review_history(
            graph_scope,
            [relation.uuid for relation in relations],
            document_store=document_store,
            allowed_corpus_ids=allowed_corpus_ids,
        )
        for relation in relations:
            review = saved_reviews.get(relation.uuid)
            if review is None:
                continue
            relation_history = review_history.get(relation.uuid, [])
            if not relation_history or any(
                review.get(field) != relation_history[0].get(field)
                for field in ('status', 'reviewer', 'note', 'evidence_sha256')
            ):
                continue
            current_fingerprint = relation_fingerprints[relation.uuid]
            relation.evidence_review = GraphEvidenceReview.model_validate(
                {
                    **review,
                    'stale': (
                        review['evidence_sha256'] != current_fingerprint
                        or relation.correction_stale
                    ),
                    'history': [
                        {
                            **item,
                            'stale': (
                                item['evidence_sha256'] != current_fingerprint
                                or relation.correction_stale
                            ),
                        }
                        for item in relation_history
                    ],
                }
            )
    except TimeoutError as error:
        raise HTTPException(status_code=504, detail=GRAPH_SEARCH_TIMEOUT_DETAIL) from error
    except Exception as error:
        raise HTTPException(status_code=502, detail='graph search failed') from error

    return GraphSearchResult(
        graph_scope=graph_scope,
        query=query,
        entities=entities,
        relations=relations,
        evidence_count=sum(len(relation.evidence) for relation in relations),
        unverified_source_count=unverified_source_count,
        candidate_limit_reached=candidate_limit_reached,
        candidate_limit=search_candidate_limit,
        diagnostics=diagnostics,
        note=(
            'Source identity, scope, and chunk provenance are checked. Relation meaning is not '
            'independently verified. Results show retrieved objects only, not full graph coverage.'
        ),
    )


def _correction_response(
    edge_uuid: str,
    raw_evidence_sha256: str,
    history: list[EndpointCorrection],
) -> GraphRelationCorrectionResponse:
    return GraphRelationCorrectionResponse(
        edge_uuid=edge_uuid,
        revision=history[0].revision if history else 0,
        raw_evidence_sha256=raw_evidence_sha256,
        history=history,
    )


@router.get(
    '/graph/relations/{edge_uuid}/corrections',
    response_model=GraphRelationCorrectionResponse,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def get_graph_relation_corrections(
    edge_uuid: Annotated[str, Path(min_length=1, max_length=300)],
    graph_scope: Annotated[str, Depends(authorize_graph_scope)],
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> GraphRelationCorrectionResponse:
    require_graph_scope(principal, graph_scope)
    edge, _, raw_evidence_sha256 = await _load_verified_relation(
        graphiti=graphiti,
        document_store=document_store,
        principal=principal,
        graph_scope=graph_scope,
        edge_uuid=edge_uuid,
    )
    try:
        history = get_correction_history(repository, graph_scope, edge.uuid)
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='relation corrections are unavailable'
        ) from error
    return _correction_response(edge.uuid, raw_evidence_sha256, history)


@router.put(
    '/graph/relations/{edge_uuid}/corrections',
    response_model=GraphRelationCorrectionResponse,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def correct_graph_relation_endpoints(
    edge_uuid: Annotated[str, Path(min_length=1, max_length=300)],
    request: GraphRelationCorrectionRequest,
    graph_scope: Annotated[str, Depends(authorize_graph_scope)],
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> GraphRelationCorrectionResponse:
    require_graph_scope(principal, graph_scope)
    edge, _, raw_evidence_sha256 = await _load_verified_relation(
        graphiti=graphiti,
        document_store=document_store,
        principal=principal,
        graph_scope=graph_scope,
        edge_uuid=edge_uuid,
    )
    if raw_evidence_sha256 != request.expected_raw_evidence_sha256:
        raise HTTPException(
            status_code=409,
            detail='relation evidence changed since it was displayed; reload corrections',
        )
    target_uuid: str | None = None
    target_edge_uuid: str | None = None
    expected_target_revision: int | None = None
    merge_document_ids: tuple[str, ...] = ()
    merge_alias_uuid: str | None = None
    if request.action == 'merge':
        assert request.target_uuid is not None
        assert request.target_edge_uuid is not None
        if request.target_edge_uuid == edge.uuid:
            raise HTTPException(
                status_code=409,
                detail='merge requires another verified graph relation in the same scope',
            )
        try:
            (
                target_edge,
                target_evidence,
                target_raw_evidence_sha256,
            ) = await _load_verified_relation(
                graphiti=graphiti,
                document_store=document_store,
                principal=principal,
                graph_scope=graph_scope,
                edge_uuid=request.target_edge_uuid,
            )
        except HTTPException as error:
            if error.status_code == 404:
                raise HTTPException(
                    status_code=409,
                    detail='target relation is unavailable or outside this graph scope',
                ) from error
            raise
        try:
            target_corrections = get_corrections(
                repository, graph_scope, [request.target_edge_uuid]
            )
        except Exception as error:
            raise HTTPException(
                status_code=503, detail='relation corrections are unavailable'
            ) from error
        target_correction = target_corrections.get(request.target_edge_uuid)
        try:
            target_source_uuid, target_target_uuid = effective_endpoints(
                target_correction,
                raw_evidence_sha256=target_raw_evidence_sha256,
                source_node_uuid=target_edge.source_node_uuid,
                target_node_uuid=target_edge.target_node_uuid,
            )
        except CorrectionConflict as error:
            raise HTTPException(
                status_code=409,
                detail='target relation endpoint correction is stale and must be restored',
            ) from error
        if request.target_uuid not in {target_source_uuid, target_target_uuid}:
            raise HTTPException(
                status_code=409,
                detail='target_uuid must be a current effective endpoint of target_edge_uuid',
            )
        if request.target_uuid == target_source_uuid:
            inherited_document_ids = (
                target_correction.source_document_ids if target_correction is not None else ()
            )
            merge_alias_uuid = (
                target_correction.source_alias_uuid if target_correction is not None else None
            )
        else:
            inherited_document_ids = (
                target_correction.target_document_ids if target_correction is not None else ()
            )
            merge_alias_uuid = (
                target_correction.target_alias_uuid if target_correction is not None else None
            )
        target_document_ids = tuple(
            dict.fromkeys(
                source.document_id for source in target_evidence if source.document_id is not None
            )
        )
        merge_document_ids = tuple(dict.fromkeys((*target_document_ids, *inherited_document_ids)))
        for document_id in merge_document_ids:
            try:
                document = document_store.get(document_id)
            except Exception as error:
                raise HTTPException(
                    status_code=503, detail='inherited correction evidence is unavailable'
                ) from error
            if (
                document is None
                or getattr(document, 'group_id', None) != graph_scope
                or getattr(document, 'ingest_status', None) != 'completed'
                or not getattr(document, 'corpus_id', None)
            ):
                raise HTTPException(
                    status_code=409,
                    detail=(
                        'inherited relation correction evidence is unavailable or outside '
                        'this graph scope'
                    ),
                )
        target_uuid = request.target_uuid
        target_edge_uuid = request.target_edge_uuid
        expected_target_revision = (
            target_correction.revision if target_correction is not None else 0
        )
    correction_kwargs: dict[str, Any] = {
        'graph_scope': graph_scope,
        'edge_uuid': edge.uuid,
        'expected_revision': request.expected_revision,
        'raw_evidence_sha256': raw_evidence_sha256,
        'source_node_uuid': edge.source_node_uuid,
        'target_node_uuid': edge.target_node_uuid,
        'action': request.action,
        'endpoint': request.endpoint,
        'target_uuid': target_uuid,
        'target_edge_uuid': target_edge_uuid,
        'expected_target_revision': expected_target_revision,
        'actor': principal.subject,
        'reason': request.reason,
    }
    if request.action == 'merge':
        correction_kwargs['merge_document_ids'] = merge_document_ids
        correction_kwargs['merge_alias_uuid'] = merge_alias_uuid
    try:
        saved = save_correction(repository, **correction_kwargs)
    except CorrectionConflict as error:
        raise HTTPException(
            status_code=409,
            detail='relation correction changed; reload before saving',
        ) from error
    except ValueError as error:
        raise HTTPException(
            status_code=409,
            detail=f'relation correction is not allowed: {error}',
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='relation correction could not be persisted'
        ) from error
    try:
        history = get_correction_history(repository, graph_scope, edge.uuid)
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='relation corrections are unavailable'
        ) from error
    return GraphRelationCorrectionResponse(
        edge_uuid=edge.uuid,
        revision=saved.revision,
        raw_evidence_sha256=raw_evidence_sha256,
        history=history,
    )


@router.put(
    '/graph/relations/{edge_uuid}/review',
    response_model=GraphEvidenceReview,
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
async def review_graph_relation(
    edge_uuid: Annotated[str, Path(min_length=1, max_length=300)],
    request: GraphEvidenceReviewRequest,
    graph_scope: Annotated[str, Depends(authorize_graph_scope)],
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> GraphEvidenceReview:
    require_graph_scope(principal, graph_scope)
    edge, evidence, raw_evidence_sha256 = await _load_verified_relation(
        graphiti=graphiti,
        document_store=document_store,
        principal=principal,
        graph_scope=graph_scope,
        edge_uuid=edge_uuid,
    )
    try:
        corrections = get_corrections(repository, graph_scope, [edge.uuid])
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='relation corrections are unavailable'
        ) from error
    correction = corrections.get(edge.uuid)
    correction_revision = correction.revision if correction is not None else 0
    allowed_corpus_ids = None if principal.can_access_all_scopes else principal.corpus_ids or set()
    if correction is not None:
        try:
            dependencies_visible = _correction_dependencies_visible(
                correction,
                document_store=document_store,
                graph_scope=graph_scope,
                allowed_corpus_ids=allowed_corpus_ids,
                document_cache={},
            )
        except Exception as error:
            raise HTTPException(
                status_code=503, detail='relation correction evidence is unavailable'
            ) from error
        if not dependencies_visible:
            raise HTTPException(
                status_code=409,
                detail='relation correction evidence is unavailable or outside your scope',
            )
    try:
        effective_source_uuid, effective_target_uuid = effective_endpoints(
            correction,
            raw_evidence_sha256=raw_evidence_sha256,
            source_node_uuid=edge.source_node_uuid,
            target_node_uuid=edge.target_node_uuid,
        )
    except CorrectionConflict as error:
        raise HTTPException(
            status_code=409,
            detail='relation correction is stale; restore it before reviewing',
        ) from error
    evidence_sha256 = relation_evidence_hash(
        edge.fact,
        _review_source_references(evidence),
        graph_scope=graph_scope,
        edge_uuid=edge.uuid,
        edge_name=edge.name,
        source_node_uuid=effective_source_uuid,
        target_node_uuid=effective_target_uuid,
    )
    if evidence_sha256 != request.expected_evidence_sha256:
        raise HTTPException(
            status_code=409,
            detail='relation evidence changed since it was displayed; search again before reviewing',
        )
    try:
        saved = repository.save_graph_relation_review(
            graph_scope=graph_scope,
            edge_uuid=edge.uuid,
            status=request.status,
            reviewer=principal.subject,
            note=request.note.strip(),
            evidence_sha256=evidence_sha256,
            expected_correction_revision=correction_revision,
            correction_document_ids=correction_document_ids(correction),
        )
    except (CorrectionConflict, ValueError) as error:
        raise HTTPException(
            status_code=409,
            detail='relation changed since it was displayed; search again before reviewing',
        ) from error
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='relation review could not be persisted'
        ) from error
    history = repository.get_graph_relation_review_history(
        graph_scope,
        [edge.uuid],
        document_store=document_store,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    return GraphEvidenceReview.model_validate(
        {
            **saved,
            'history': [
                {
                    **item,
                    'stale': item.get('evidence_sha256') != evidence_sha256,
                }
                for item in history.get(edge.uuid, [])
            ],
        }
    )
