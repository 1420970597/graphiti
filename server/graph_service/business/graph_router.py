from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.search.search_config import SearchScope
from pydantic import BaseModel, Field

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
)
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.zep_graphiti import ZepGraphiti, ZepGraphitiDep

router = APIRouter(prefix='/api/v1', tags=['graph'], dependencies=[Depends(get_business_principal)])


class GraphEntity(BaseModel):
    uuid: str
    name: str
    summary: str
    labels: list[str]


class GraphEvidence(BaseModel):
    episode_id: str
    document_id: str | None = None
    source_title: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    excerpt: str


class GraphRelation(BaseModel):
    uuid: str
    name: str
    fact: str
    source_node_uuid: str
    source_name: str | None = None
    target_node_uuid: str
    target_name: str | None = None
    evidence: list[GraphEvidence]


class GraphSearchResult(BaseModel):
    graph_scope: str
    query: str
    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)
    evidence_count: int
    unverified_source_count: int
    note: str


def authorize_graph_scope(
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
    principal: BusinessPrincipalDep,
) -> str:
    require_graph_scope(principal, graph_scope)
    return graph_scope


@router.get('/graph/search', response_model=GraphSearchResult)
async def search_graph(
    graph_scope: Annotated[str, Depends(authorize_graph_scope)],
    graphiti: ZepGraphitiDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    query: Annotated[str, Query(min_length=2, max_length=2_000)],
    limit: Annotated[int, Query(ge=1, le=25)] = 10,
) -> GraphSearchResult:
    try:
        result = await graphiti.search(
            query=query,
            group_ids=[graph_scope],
            scope=[SearchScope.edges, SearchScope.nodes],
            limit=limit,
        )
        entity_names = {node.uuid: node.name for node in result.nodes}
        visible_entity_ids: set[str] = set()
        relations: list[GraphRelation] = []
        episode_cache: dict[str, GraphEvidence | None] = {}
        unverified_source_count = 0
        for edge in result.edges[:limit]:
            episode_ids = edge.episodes or []
            evidence: list[GraphEvidence] = []
            for episode_id in episode_ids:
                if episode_id not in episode_cache:
                    try:
                        episode = await graphiti.nodes.episode.get_by_uuid(episode_id, graph_scope)
                    except NodeNotFoundError:
                        episode_cache[episode_id] = None
                    else:
                        metadata = episode.episode_metadata or {}
                        document_id = _optional_text(metadata.get('document_id'))
                        document = document_store.get(document_id) if document_id else None
                        page_start = _optional_int(metadata.get('page_start'))
                        page_end = _optional_int(metadata.get('page_end'))
                        scoped_document = (
                            document
                            if document is not None and document.group_id == graph_scope
                            else None
                        )
                        authorized = scoped_document is not None
                        if scoped_document is not None:
                            try:
                                require_corpus_scope(principal, scoped_document.corpus_id)
                            except HTTPException:
                                authorized = False
                        if (
                            not authorized
                            or scoped_document is None
                            or page_start is None
                            or page_end is None
                            or page_start < 1
                            or page_end < page_start
                        ):
                            episode_cache[episode_id] = None
                        else:
                            episode_cache[episode_id] = GraphEvidence(
                                episode_id=episode.uuid,
                                document_id=document_id,
                                source_title=scoped_document.title or scoped_document.file_name,
                                page_start=page_start,
                                page_end=page_end,
                                excerpt=episode.content[:1_000],
                            )
                    if episode_cache[episode_id] is None:
                        unverified_source_count += 1
                source = episode_cache[episode_id]
                if source is not None:
                    evidence.append(source)
            if not episode_ids or len(evidence) != len(episode_ids):
                continue
            visible_entity_ids.update((edge.source_node_uuid, edge.target_node_uuid))
            source_name = await _entity_name(
                graphiti, edge.source_node_uuid, graph_scope, entity_names
            )
            target_name = await _entity_name(
                graphiti, edge.target_node_uuid, graph_scope, entity_names
            )
            relations.append(
                GraphRelation(
                    uuid=edge.uuid,
                    name=edge.name,
                    fact=edge.fact[:2_000],
                    source_node_uuid=edge.source_node_uuid,
                    source_name=source_name,
                    target_node_uuid=edge.target_node_uuid,
                    target_name=target_name,
                    evidence=evidence,
                )
            )
        entities = [
            GraphEntity(
                uuid=node.uuid,
                name=node.name,
                summary='',
                labels=node.labels,
            )
            for node in result.nodes
            if node.uuid in visible_entity_ids
        ]
    except Exception as error:
        raise HTTPException(status_code=502, detail='graph search failed') from error

    return GraphSearchResult(
        graph_scope=graph_scope,
        query=query,
        entities=entities,
        relations=relations,
        evidence_count=sum(len(relation.evidence) for relation in relations),
        unverified_source_count=unverified_source_count,
        note=(
            'Results show only retrieved graph objects and their available source episodes. '
            'They do not measure total or exhaustive graph coverage.'
        ),
    )


async def _entity_name(
    graphiti: ZepGraphiti,
    entity_uuid: str,
    graph_scope: str,
    known_names: dict[str, str],
) -> str | None:
    if entity_uuid in known_names:
        return known_names[entity_uuid]
    try:
        entity = await graphiti.nodes.entity.get_by_uuid(entity_uuid, graph_scope)
    except NodeNotFoundError:
        return None
    known_names[entity_uuid] = entity.name
    return entity.name


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _optional_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
