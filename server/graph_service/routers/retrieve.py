from datetime import UTC, datetime
from typing import TypedDict

from fastapi import APIRouter, HTTPException, status
from graphiti_core.errors import NodeNotFoundError

from graph_service.dto import (
    GetMemoryRequest,
    GetMemoryResponse,
    Message,
    SearchQuery,
    SearchResults,
)
from graph_service.zep_graphiti import ZepGraphitiDep, get_fact_result_from_edge

router = APIRouter()


@router.post('/search', status_code=status.HTTP_200_OK)
async def search(query: SearchQuery, graphiti: ZepGraphitiDep):
    relevant_edges = await graphiti.search(
        group_ids=query.group_ids,
        query=query.query,
        limit=query.max_facts,
    )
    facts = [get_fact_result_from_edge(edge) for edge in relevant_edges.edges]
    return SearchResults(
        facts=facts,
    )


@router.get('/entity-edge/{uuid}', status_code=status.HTTP_200_OK)
async def get_entity_edge(uuid: str, group_id: str, graphiti: ZepGraphitiDep):
    entity_edge = await graphiti.get_entity_edge(uuid, group_id)
    return get_fact_result_from_edge(entity_edge)


@router.get('/episodes/{group_id}', status_code=status.HTTP_200_OK)
async def get_episodes(group_id: str, last_n: int, graphiti: ZepGraphitiDep):
    episodes = await graphiti.retrieve_episodes(
        group_ids=[group_id], last_n=last_n, reference_time=datetime.now(UTC)
    )
    return episodes


class _CenterSearchOptions(TypedDict, total=False):
    center_node_uuid: str
    reranker: str


@router.post('/get-memory', status_code=status.HTTP_200_OK)
async def get_memory(
    request: GetMemoryRequest,
    graphiti: ZepGraphitiDep,
):
    combined_query = compose_query_from_messages(request.messages)
    search_options: _CenterSearchOptions = {}
    center_node_uuid = request.center_node_uuid
    if center_node_uuid is not None:
        if not center_node_uuid.strip():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail='center node not found'
            )
        try:
            await graphiti.nodes.entity.get_by_uuid(center_node_uuid, request.group_id)
        except NodeNotFoundError as error:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail='center node not found'
            ) from error
        search_options = {'center_node_uuid': center_node_uuid, 'reranker': 'node_distance'}
    result = await graphiti.search(
        group_ids=[request.group_id],
        query=combined_query,
        limit=request.max_facts,
        **search_options,
    )
    facts = [get_fact_result_from_edge(edge) for edge in result.edges]
    return GetMemoryResponse(facts=facts)


def compose_query_from_messages(messages: list[Message]):
    combined_query = ''
    for message in messages:
        combined_query += f'{message.role_type or ""}({message.role or ""}): {message.content}\n'
    return combined_query
