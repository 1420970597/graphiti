from __future__ import annotations

from datetime import UTC, datetime
from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

from business_core.documents import DocumentChunk, DocumentManifest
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
_PERSISTED_MENTION_QUERY = (
    'MATCH (episode:Episodic {uuid: $episode_uuid, group_id: $group_id}) '
    'MATCH (episode)-[mention:MENTIONS]->(entity:Entity) '
    'RETURN entity.uuid AS entity_uuid, '
    'mention.group_id AS mention_group_id, '
    'entity.group_id AS entity_group_id '
    'LIMIT 1'
)
_PERSISTED_EDGE_QUERY = (
    'MATCH ()-[edge:RELATES_TO]->() '
    'WHERE edge.group_id = $group_id AND edge.uuid IN $edge_uuids '
    'AND $episode_uuid IN edge.episodes '
    'RETURN edge.uuid AS edge_uuid'
)
_DOCUMENT_REGISTRATION_METADATA_FIELDS = (
    'author',
    'source_url',
    'authorization_note',
    'usage_note',
)


class GraphIngestionStateAmbiguousError(RuntimeError):
    """Raised when a prior graph write cannot be proven absent or fully committed."""


def _ambiguous_graph_state_error(
    episode: EpisodicNode, detail: str, error: Exception | None = None
) -> GraphIngestionStateAmbiguousError:
    message = (
        f'graph state for episode {episode.uuid} in scope {episode.group_id} is ambiguous; '
        f'refusing to claim completion or rerun extraction: {detail}'
    )
    if error is not None:
        message = f'{message}: {error}'
    return GraphIngestionStateAmbiguousError(message)


def _record_value(record: object, key: str) -> object | None:
    if isinstance(record, dict):
        return record.get(key)
    getter = getattr(record, 'get', None)
    if callable(getter):
        return getter(key)
    try:
        return record[key]  # type: ignore[index]
    except (KeyError, TypeError):
        return None


def _document_has_registration_metadata(document: StoredDocument) -> bool:
    return isinstance(document, DocumentManifest) or any(
        hasattr(document, field) for field in _DOCUMENT_REGISTRATION_METADATA_FIELDS
    )


def _document_registration_metadata(document: StoredDocument) -> dict[str, str]:
    """Return optional registered-document provenance, preserving legacy empty defaults."""
    registration_metadata: dict[str, str] = {}
    for field in _DOCUMENT_REGISTRATION_METADATA_FIELDS:
        value = getattr(document, field, '')
        registration_metadata[field] = value if isinstance(value, str) else ''
    return registration_metadata


def _episode_name(document: StoredDocument, chunk: DocumentChunk) -> str:
    title = document.title or document.file_name
    if chunk.page_start is not None and chunk.page_end is not None:
        return f'{title} pages {chunk.page_start}-{chunk.page_end}'
    return f'{title} section {chunk.sequence + 1}'


async def _has_durable_graph_facts(graphiti: ZepGraphiti, episode: EpisodicNode) -> bool:
    """Return whether Graphiti facts prove a previous graph write must not be extracted again.

    Raises GraphIngestionStateAmbiguousError when the graph cannot prove whether an earlier
    extraction committed. Neo4j writes the episode, entity facts, and MENTIONS in one managed
    write transaction; a referenced edge that is missing therefore signals a partial or
    otherwise ambiguous write instead of a safe retry or a successful recovery.
    """
    driver = getattr(graphiti, 'driver', None)
    if episode.entity_edges:
        if driver is None:
            raise _ambiguous_graph_state_error(
                episode, 'cannot verify referenced graph edges without a graph driver'
            )
        edge_uuids = list(dict.fromkeys(episode.entity_edges))
        try:
            records, _, _ = await driver.execute_query(
                _PERSISTED_EDGE_QUERY,
                group_id=episode.group_id,
                episode_uuid=episode.uuid,
                edge_uuids=edge_uuids,
            )
        except Exception as error:
            raise _ambiguous_graph_state_error(
                episode, 'could not verify referenced graph edges', error
            ) from error
        persisted = {
            value
            for record in records
            if isinstance((value := _record_value(record, 'edge_uuid')), str)
        }
        missing = [edge_uuid for edge_uuid in edge_uuids if edge_uuid not in persisted]
        if missing:
            raise _ambiguous_graph_state_error(
                episode,
                f'{len(missing)} referenced graph edge(s) are missing from the graph',
            )
        return True

    if driver is None:
        return False
    try:
        records, _, _ = await driver.execute_query(
            _PERSISTED_MENTION_QUERY,
            episode_uuid=episode.uuid,
            group_id=episode.group_id,
        )
    except Exception as error:
        raise _ambiguous_graph_state_error(
            episode, 'durable graph fact probe failed', error
        ) from error
    if not records:
        return False
    for record in records:
        entity_uuid = _record_value(record, 'entity_uuid')
        mention_group_id = _record_value(record, 'mention_group_id')
        entity_group_id = _record_value(record, 'entity_group_id')
        if (
            isinstance(entity_uuid, str)
            and entity_uuid
            and mention_group_id == episode.group_id
            and entity_group_id == episode.group_id
        ):
            return True
    raise _ambiguous_graph_state_error(
        episode, 'persisted graph mention is not bound to this episode and graph scope'
    )


def _episode_input_changed(
    episode: EpisodicNode,
    chunk: DocumentChunk,
    expected_metadata: dict[str, object],
    expected_source_description: str,
    *,
    extraction_profile_version: int | None,
    extraction_profile_hash: str | None,
) -> bool:
    """Detect input that cannot safely reuse the completed episode and its existing facts."""
    if episode.group_id != chunk.group_id:
        return True
    if episode.source_description != expected_source_description:
        return True
    if episode.content != chunk.text:
        return True
    chunk_text_sha256 = getattr(chunk, 'text_sha256', None)
    if chunk_text_sha256 is not None and sha256(chunk.text.encode()).hexdigest() != (
        chunk_text_sha256
    ):
        return True

    metadata = episode.episode_metadata or {}
    for key, value in expected_metadata.items():
        stored = metadata.get(key)
        if key in _DOCUMENT_REGISTRATION_METADATA_FIELDS and stored is None:
            stored = ''
        if stored != value:
            return True

    stored_has_profile = any(
        key in metadata
        for key in ('graph_extraction_profile_version', 'graph_extraction_profile_hash')
    )
    return (extraction_profile_hash is not None or stored_has_profile) and (
        metadata.get('graph_extraction_profile_version') != extraction_profile_version
        or metadata.get('graph_extraction_profile_hash') != extraction_profile_hash
    )


def _changed_episode_error(episode_uuid: str, chunk_id: str) -> ValueError:
    return ValueError(
        f'episode {episode_uuid} for chunk {chunk_id} has different content or provenance; '
        'reingestion requires explicit supersession or retirement of the old graph facts'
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
    provenance_metadata: dict[str, object] = {
        'document_id': document.document_id,
        'file_sha256': document.file_sha256,
        'chunk_id': chunk.chunk_id,
        'page_start': chunk.page_start,
        'page_end': chunk.page_end,
        'source_locators': [locator.model_dump(mode='json') for locator in chunk.source_locators],
        'parser_version': chunk.parser_version,
        'chunking_strategy_version': chunk.chunking_strategy_version,
        'enrichment_model_ids': list(chunk.enrichment_model_ids),
        **_document_registration_metadata(document),
    }
    metadata = {
        **provenance_metadata,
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
            name=_episode_name(document, chunk),
            group_id=chunk.group_id,
            source=EpisodeType.text,
            source_description=source_description,
            content=chunk.text,
            valid_at=reference_time,
            episode_metadata=metadata,
        )
        await graphiti.nodes.episode.save(episode)
    else:
        if episode.group_id != chunk.group_id:
            raise ValueError(
                f'episode {episode_uuid} for chunk {chunk.chunk_id} belongs to graph scope '
                f'{episode.group_id}, not {chunk.group_id}'
            )
        input_changed = _episode_input_changed(
            episode,
            chunk,
            provenance_metadata,
            source_description,
            extraction_profile_version=extraction_profile_version,
            extraction_profile_hash=extraction_profile_hash,
        )
        if (episode.episode_metadata or {}).get('business_ingestion_status') == 'completed':
            if input_changed:
                raise _changed_episode_error(episode_uuid, chunk.chunk_id)
            return None
        if await _has_durable_graph_facts(graphiti, episode):
            if input_changed:
                raise _changed_episode_error(episode_uuid, chunk.chunk_id)
            episode.episode_metadata = {
                **(episode.episode_metadata or {}),
                **metadata,
                'business_ingestion_status': 'completed',
            }
            await graphiti.nodes.episode.save(episode)
            return None
        if not _document_has_registration_metadata(document):
            for field in _DOCUMENT_REGISTRATION_METADATA_FIELDS:
                metadata.pop(field, None)
        merged_metadata = {**(episode.episode_metadata or {}), **metadata}
        if extraction_profile_hash is None:
            merged_metadata.pop('graph_extraction_profile_version', None)
            merged_metadata.pop('graph_extraction_profile_hash', None)
        if not _document_has_registration_metadata(document):
            for field in _DOCUMENT_REGISTRATION_METADATA_FIELDS:
                merged_metadata.pop(field, None)
        metadata = merged_metadata
        episode.episode_metadata = metadata
        episode.name = _episode_name(document, chunk)
        if input_changed:
            episode.content = chunk.text
            episode.source_description = source_description
            episode.valid_at = reference_time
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
