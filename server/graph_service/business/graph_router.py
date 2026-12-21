from __future__ import annotations

from typing import Annotated, Any, Literal

from business_core.documents import EvidenceRef, SourceLocator
from fastapi import APIRouter, Depends, HTTPException, Path, Query
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.search.search_config import SearchResults, SearchScope
from pydantic import BaseModel, Field, model_validator

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import GraphExtractionProfileState
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.graph_extraction_profiles import GraphExtractionProfile
from graph_service.business.graph_resolution import (
    EpisodeResolutionResponse,
    build_episode_resolution_response,
)
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.retrieval import authorization_search_candidate_limits
from graph_service.business.router import BusinessRepositoryDep
from graph_service.zep_graphiti import ZepGraphiti, ZepGraphitiDep

router = APIRouter(prefix='/api/v1', tags=['graph'], dependencies=[Depends(get_business_principal)])

_EPISODE_LOOKUP_BATCH_SIZE = 64
_EPISODE_LOOKUP_MAX_WINDOW_EDGES = 64
_ENTITY_LOOKUP_BATCH_SIZE = 25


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
    fact_truncated: bool = False
    evidence: list[GraphEvidence]
    evidence_review: GraphEvidenceReview | None = None


class GraphSearchResult(BaseModel):
    graph_scope: str
    query: str
    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)
    evidence_count: int
    unverified_source_count: int
    candidate_limit_reached: bool = False
    candidate_limit: int
    note: str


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


async def _search_verified_relations(
    *,
    graphiti: ZepGraphiti,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graph_scope: str,
    query: str,
    limit: int,
) -> tuple[
    SearchResults,
    list[GraphEntity],
    list[GraphRelation],
    dict[str, str],
    int,
    bool,
    int,
]:
    episode_cache: dict[str, GraphEvidence | None] = {}
    allowed_corpus_ids = None if principal.can_access_all_scopes else principal.corpus_ids or set()
    result: SearchResults | None = None
    relations: list[GraphRelation] = []
    relation_fingerprints: dict[str, str] = {}
    entity_names: dict[str, str] = {}
    unverified_source_count = 0
    visible_entity_ids: set[str] = set()
    candidate_limit_reached = False
    search_candidate_limit = 0
    candidate_limits = authorization_search_candidate_limits(limit)

    for candidate_limit in candidate_limits:
        search_candidate_limit = candidate_limit
        result = await graphiti.search(
            query=query,
            group_ids=[graph_scope],
            scope=[SearchScope.edges, SearchScope.nodes],
            limit=candidate_limit,
        )
        scoped_edges = [edge for edge in result.edges if edge.group_id == graph_scope]
        scoped_nodes = [node for node in result.nodes if _in_graph_scope(node, graph_scope)]
        entity_names = {node.uuid: node.name for node in scoped_nodes}
        relations = []
        relation_fingerprints = {}
        visible_entity_ids = set()
        encountered_unverified_ids: set[str] = set()
        edge_offset = 0
        window_edges = min(max(limit - len(relations), 1), _EPISODE_LOOKUP_MAX_WINDOW_EDGES)
        while edge_offset < len(scoped_edges) and len(relations) < limit:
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
            for edge in window:
                if len(relations) >= limit:
                    break
                episode_ids = edge.episodes or []
                evidence: list[GraphEvidence] = []
                for episode_id in episode_ids:
                    source = episode_cache.get(episode_id)
                    if source is None:
                        encountered_unverified_ids.add(episode_id)
                    else:
                        evidence.append(source)
                if not episode_ids or len(evidence) != len(episode_ids):
                    continue
                visible_entity_ids.update((edge.source_node_uuid, edge.target_node_uuid))
                evidence_sha256 = relation_evidence_hash(
                    edge.fact,
                    _review_source_references(evidence),
                    graph_scope=graph_scope,
                    edge_uuid=edge.uuid,
                    edge_name=edge.name,
                    source_node_uuid=edge.source_node_uuid,
                    target_node_uuid=edge.target_node_uuid,
                )
                relations.append(
                    GraphRelation(
                        uuid=edge.uuid,
                        name=edge.name,
                        fact=edge.fact[:20_000],
                        source_node_uuid=edge.source_node_uuid,
                        target_node_uuid=edge.target_node_uuid,
                        evidence_sha256=evidence_sha256,
                        evidence=evidence,
                        fact_truncated=len(edge.fact) > 20_000,
                    )
                )
                relation_fingerprints[edge.uuid] = evidence_sha256
            edge_offset += len(window)
            if len(relations) >= limit:
                break
            if len(relations) == relations_before_window:
                window_edges = min(window_edges * 2, _EPISODE_LOOKUP_MAX_WINDOW_EDGES)
            else:
                window_edges = max(limit - len(relations), 1)
        unverified_source_count = len(encountered_unverified_ids)
        candidate_limit_reached = (
            len(relations) < limit
            and len(scoped_edges) >= candidate_limit
            and candidate_limit == candidate_limits[-1]
        )
        if (
            len(relations) >= limit
            or len(scoped_edges) < candidate_limit
            or candidate_limit == candidate_limits[-1]
        ):
            break

    if result is None:
        raise RuntimeError('graph search returned no result')
    await _load_entity_names(
        graphiti,
        [
            endpoint_id
            for relation in relations
            for endpoint_id in (relation.source_node_uuid, relation.target_node_uuid)
        ],
        graph_scope=graph_scope,
        known_names=entity_names,
    )
    for relation in relations:
        relation.source_name = entity_names.get(relation.source_node_uuid)
        relation.target_name = entity_names.get(relation.target_node_uuid)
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
    return (
        result,
        entities,
        relations,
        relation_fingerprints,
        unverified_source_count,
        candidate_limit_reached,
        search_candidate_limit,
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
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    query: Annotated[str, Query(min_length=2, max_length=2_000)],
    limit: Annotated[int, Query(ge=1, le=25)] = 10,
) -> GraphSearchResult:
    try:
        (
            _,
            entities,
            relations,
            relation_fingerprints,
            unverified_source_count,
            candidate_limit_reached,
            search_candidate_limit,
        ) = await _search_verified_relations(
            graphiti=graphiti,
            document_store=document_store,
            principal=principal,
            graph_scope=graph_scope,
            query=query,
            limit=limit,
        )
        saved_reviews = repository.get_graph_relation_reviews(
            graph_scope, [relation.uuid for relation in relations]
        )
        review_history = repository.get_graph_relation_review_history(
            graph_scope, [relation.uuid for relation in relations]
        )
        for relation in relations:
            review = saved_reviews.get(relation.uuid)
            if review is None:
                continue
            current_fingerprint = relation_fingerprints[relation.uuid]
            relation.evidence_review = GraphEvidenceReview.model_validate(
                {
                    **review,
                    'stale': review['evidence_sha256'] != current_fingerprint,
                    'history': [
                        {
                            **item,
                            'stale': item['evidence_sha256'] != current_fingerprint,
                        }
                        for item in review_history.get(relation.uuid, [])
                    ],
                }
            )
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
        note=(
            'Source identity, scope, and chunk provenance are checked. Relation meaning is not '
            'independently verified. Results show retrieved objects only, not full graph coverage.'
        ),
    )


@router.put(
    '/graph/relations/{edge_uuid}/review',
    response_model=GraphEvidenceReview,
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
async def review_graph_relation(
    edge_uuid: str,
    request: GraphEvidenceReviewRequest,
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> GraphEvidenceReview:
    require_graph_scope(principal, graph_scope)
    try:
        edge = await graphiti.edges.entity.get_by_uuid(edge_uuid, graph_scope)
    except EdgeNotFoundError as error:
        raise HTTPException(status_code=404, detail='graph relation not found') from error
    if edge.group_id != graph_scope:
        raise HTTPException(status_code=404, detail='graph relation not found')

    episode_ids = edge.episodes or []
    evidence: list[GraphEvidence] = []
    for episode_id in episode_ids:
        try:
            episode = await graphiti.nodes.episode.get_by_uuid(episode_id, graph_scope)
        except NodeNotFoundError as error:
            raise HTTPException(
                status_code=409, detail='relation evidence changed and must be re-ingested'
            ) from error
        reference = verified_episode_reference(
            episode,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=(
                None if principal.can_access_all_scopes else principal.corpus_ids or set()
            ),
        )
        if reference is None or reference.file_sha256 is None or reference.chunk_sha256 is None:
            raise HTTPException(
                status_code=409, detail='relation evidence is unavailable or outside your scope'
            )
        evidence.append(_graph_evidence(episode, reference))
    if not evidence or len(evidence) != len(episode_ids):
        raise HTTPException(status_code=409, detail='relation has no complete verified evidence')

    evidence_sha256 = relation_evidence_hash(
        edge.fact,
        _review_source_references(evidence),
        graph_scope=graph_scope,
        edge_uuid=edge.uuid,
        edge_name=edge.name,
        source_node_uuid=edge.source_node_uuid,
        target_node_uuid=edge.target_node_uuid,
    )
    if evidence_sha256 != request.expected_evidence_sha256:
        raise HTTPException(
            status_code=409,
            detail='relation evidence changed since it was displayed; search again before reviewing',
        )
    try:
        saved = repository.save_graph_relation_review(
            graph_scope=graph_scope,
            edge_uuid=edge_uuid,
            status=request.status,
            reviewer=principal.subject,
            note=request.note.strip(),
            evidence_sha256=evidence_sha256,
        )
    except Exception as error:
        raise HTTPException(
            status_code=503, detail='relation review could not be persisted'
        ) from error
    history = repository.get_graph_relation_review_history(graph_scope, [edge_uuid])
    return GraphEvidenceReview.model_validate(
        {
            **saved,
            'history': history.get(edge_uuid, []),
        }
    )
