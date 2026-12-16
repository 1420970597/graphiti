from __future__ import annotations

from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from business_core.documents import DocumentChunk
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodeType, EpisodicNode

from graph_service.business.document_store import StoredDocument
from graph_service.business.graph_extraction_profiles import (
    GraphExtractionProfile,
    profile_to_graphiti_arguments,
)
from graph_service.zep_graphiti import ZepGraphiti

_VECTOR_DIMENSION_QUERIES = (
    'MATCH (node:Entity) WHERE node.group_id = $group_id '
    'AND node.name_embedding IS NOT NULL '
    'RETURN DISTINCT size(node.name_embedding) AS dimension',
    'MATCH (node:Community) WHERE node.group_id = $group_id '
    'AND node.name_embedding IS NOT NULL '
    'RETURN DISTINCT size(node.name_embedding) AS dimension',
    'MATCH ()-[edge:RELATES_TO]-() WHERE edge.group_id = $group_id '
    'AND edge.fact_embedding IS NOT NULL '
    'RETURN DISTINCT size(edge.fact_embedding) AS dimension',
)


async def validate_graph_embedding_dimension(
    graphiti: ZepGraphiti, group_id: str, expected_dimension: int
) -> None:
    dimensions: set[int] = set()
    for query in _VECTOR_DIMENSION_QUERIES:
        records, _, _ = await graphiti.driver.execute_query(query, group_id=group_id)
        dimensions.update(
            record['dimension'] for record in records if isinstance(record.get('dimension'), int)
        )

    incompatible = sorted(dimension for dimension in dimensions if dimension != expected_dimension)
    if incompatible:
        found = ', '.join(str(dimension) for dimension in incompatible)
        raise ValueError(
            f'graph scope contains existing vectors with dimensions {found}, but the configured '
            f'embedding dimension is {expected_dimension}; use a new graph scope or rebuild it'
        )


async def ingest_document_chunk(
    graphiti: ZepGraphiti,
    document: StoredDocument,
    chunk: DocumentChunk,
    *,
    ingestion_job_id: str | None = None,
    extraction_profile: GraphExtractionProfile | None = None,
    extraction_profile_version: int | None = None,
    extraction_profile_hash: str | None = None,
) -> tuple[str, int, int] | None:
    """Ingest one source chunk into a stable, provenance-bearing Graphiti episode."""
    episode_uuid = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}'))
    reference_time = datetime.now(UTC)
    location = (
        f'pages={chunk.page_start}-{chunk.page_end}'
        if chunk.page_start is not None and chunk.page_end is not None
        else f'blocks={chunk.source_locators[0].block_start}-{chunk.source_locators[-1].block_end}'
    )
    source_description = (
        f'document_id={document.document_id}; file={document.file_name}; '
        f'sha256={document.file_sha256}; {location}; '
        f'chunk_id={chunk.chunk_id}; parser={chunk.parser_version}; '
        f'chunker={chunk.chunking_strategy_version}'
    )
    metadata = {
        'document_id': document.document_id,
        'file_sha256': document.file_sha256,
        'chunk_id': chunk.chunk_id,
        'page_start': chunk.page_start,
        'page_end': chunk.page_end,
        'source_locators': [locator.model_dump(mode='json') for locator in chunk.source_locators],
        'parser_version': chunk.parser_version,
        'chunking_strategy_version': chunk.chunking_strategy_version,
        'enrichment_model_ids': list(chunk.enrichment_model_ids),
        'business_ingestion_status': 'processing',
    }
    if extraction_profile_hash is not None:
        metadata['graph_extraction_profile_version'] = extraction_profile_version
        metadata['graph_extraction_profile_hash'] = extraction_profile_hash
    if ingestion_job_id is not None:
        metadata['ingest_job_id'] = ingestion_job_id

    try:
        episode = await graphiti.nodes.episode.get_by_uuid(episode_uuid, chunk.group_id)
    except NodeNotFoundError:
        previous_episodes = await graphiti.retrieve_episodes(
            reference_time,
            group_ids=[chunk.group_id],
            source=EpisodeType.text,
        )
        episode = EpisodicNode(
            uuid=episode_uuid,
            name=(
                f'{document.title or document.file_name} pages {chunk.page_start}-{chunk.page_end}'
                if chunk.page_start is not None and chunk.page_end is not None
                else f'{document.title or document.file_name} section {chunk.sequence + 1}'
            ),
            group_id=chunk.group_id,
            source=EpisodeType.text,
            source_description=source_description,
            content=chunk.text,
            valid_at=reference_time,
            episode_metadata=metadata,
        )
        await graphiti.nodes.episode.save(episode)
    else:
        if (episode.episode_metadata or {}).get('business_ingestion_status') == 'completed':
            return None
        metadata = {**(episode.episode_metadata or {}), **metadata}
        episode.episode_metadata = metadata
        await graphiti.nodes.episode.save(episode)
        previous_episodes = await graphiti.retrieve_episodes(
            reference_time,
            group_ids=[chunk.group_id],
            source=EpisodeType.text,
        )

    result = await graphiti.add_episode(
        name=episode.name,
        episode_body=chunk.text,
        source_description=source_description,
        reference_time=reference_time,
        source=EpisodeType.text,
        uuid=episode_uuid,
        previous_episode_uuids=[
            previous.uuid for previous in previous_episodes if previous.uuid != episode_uuid
        ],
        **profile_to_graphiti_arguments(extraction_profile),
        group_id=chunk.group_id,
    )
    result.episode.episode_metadata = {
        **(result.episode.episode_metadata or {}),
        **metadata,
        'business_ingestion_status': 'completed',
    }
    await graphiti.nodes.episode.save(result.episode)
    return episode_uuid, len(result.nodes), len(result.edges)
