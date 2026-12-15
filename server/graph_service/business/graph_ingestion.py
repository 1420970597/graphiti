from __future__ import annotations

from datetime import UTC, datetime
from uuid import NAMESPACE_URL, uuid5

from business_core.documents import DocumentChunk
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodeType, EpisodicNode

from graph_service.business.document_store import StoredDocument
from graph_service.zep_graphiti import ZepGraphiti


async def ingest_document_chunk(
    graphiti: ZepGraphiti,
    document: StoredDocument,
    chunk: DocumentChunk,
) -> tuple[str, int, int] | None:
    """Ingest one source chunk into a stable, provenance-bearing Graphiti episode."""
    episode_uuid = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}'))
    reference_time = datetime.now(UTC)
    source_description = (
        f'document_id={document.document_id}; file={document.file_name}; '
        f'sha256={document.file_sha256}; pages={chunk.page_start}-{chunk.page_end}; '
        f'chunk_id={chunk.chunk_id}; parser={chunk.parser_version}'
    )
    metadata = {
        'document_id': document.document_id,
        'file_sha256': document.file_sha256,
        'chunk_id': chunk.chunk_id,
        'page_start': chunk.page_start,
        'page_end': chunk.page_end,
        'parser_version': chunk.parser_version,
        'enrichment_model_ids': list(chunk.enrichment_model_ids),
        'business_ingestion_status': 'processing',
    }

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
            name=f'{document.title or document.file_name} pages {chunk.page_start}-{chunk.page_end}',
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
        group_id=chunk.group_id,
    )
    result.episode.episode_metadata = {
        **(result.episode.episode_metadata or {}),
        **metadata,
        'business_ingestion_status': 'completed',
    }
    await graphiti.nodes.episode.save(result.episode)
    return episode_uuid, len(result.nodes), len(result.edges)
