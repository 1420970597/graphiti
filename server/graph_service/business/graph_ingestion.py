from __future__ import annotations

from collections.abc import Container
from contextlib import suppress
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from business_core.documents import DocumentChunk, DocumentManifest
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.nodes import EpisodeType, EpisodicNode

from graph_service.business.document_store import StoredDocument
from graph_service.business.graph_extraction_profiles import (
    GraphExtractionProfile,
    profile_to_graphiti_arguments,
)
from graph_service.business.graph_resolution import (
    BUSINESS_GRAPH_ENDED_EDGES_KEY,
    BUSINESS_GRAPH_RESOLUTION_KEY,
    GraphEndedEdge,
    GraphEndedEdgesRecord,
    read_business_graph_ended_edges,
    read_business_graph_resolution,
)
from graph_service.business.graph_fact_retirements import (
    GraphFactRetirementConflict,
    GraphFactRetirementRecord,
    get_latest_fact_retirement,
    is_fact_retired,
    save_fact_retirement,
)
from graph_service.business.ingestion_diagnostics import (
    PHASE_GRAPH_INGESTION,
    PHASE_GRAPH_LOOKUP,
    PHASE_GRAPH_VERIFICATION,
    PHASE_GRAPH_WRITE,
    GraphIngestionConflictError,
    GraphIngestionStateAmbiguousError,
)
from graph_service.business.repository import BusinessRepository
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
_PERSISTED_ENDED_EDGE_QUERY = (
    'MATCH ()-[edge:RELATES_TO]->() '
    'WHERE edge.group_id = $group_id AND edge.uuid IN $edge_uuids '
    'RETURN edge.uuid AS edge_uuid, edge.group_id AS edge_group_id, '
    'edge.invalid_at AS invalid_at, edge.expired_at AS expired_at'
)
_DOCUMENT_REGISTRATION_METADATA_FIELDS = (
    'author',
    'source_url',
    'authorization_note',
    'usage_note',
)


def _tag_ingestion_phase(error: Exception, phase: str) -> Exception:
    if getattr(error, 'ingestion_phase', None) is None:
        with suppress(Exception):
            error.ingestion_phase = phase  # type: ignore[attr-defined]
    return error


async def _with_ingestion_phase(awaitable: Any, phase: str) -> Any:
    try:
        return await awaitable
    except Exception as error:
        _tag_ingestion_phase(error, phase)
        raise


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


def _record_contains_key(record: object, key: str) -> bool:
    if isinstance(record, dict):
        return key in record
    keys = getattr(record, 'keys', None)
    if callable(keys):
        keys_result = keys()
        return isinstance(keys_result, Container) and key in keys_result
    return False


def _graph_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    to_native = getattr(value, 'to_native', None)
    if callable(to_native):
        value = to_native()
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
        except (TypeError, ValueError) as error:
            raise ValueError('invalid graph timestamp') from error
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise ValueError('invalid graph timestamp')
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('graph timestamp has no timezone')
    return parsed.astimezone(UTC)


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


def _ended_edge_entries(
    episode: EpisodicNode,
) -> tuple[GraphEndedEdgesRecord | None, dict[str, GraphEndedEdge]]:
    try:
        record = read_business_graph_ended_edges(episode.episode_metadata)
    except ValueError as error:
        raise _ambiguous_graph_state_error(episode, 'graph end-action marker is invalid') from error
    if record is None:
        return None, {}
    return record, {entry.edge_uuid: entry for entry in record.ended_edges}


def _created_or_reused_edge_uuids(episode: EpisodicNode) -> set[str]:
    try:
        resolution = read_business_graph_resolution(episode.episode_metadata)
    except ValueError as error:
        raise _ambiguous_graph_state_error(episode, 'graph resolution record is invalid') from error
    if resolution is None:
        return set()
    return {
        relation.edge_uuid
        for relation in resolution.relations
        if relation.action in ('created', 'reused')
    }


async def _has_durable_graph_facts(graphiti: ZepGraphiti, episode: EpisodicNode) -> bool:
    """Return whether Graphiti facts prove a previous graph write must not be extracted again.

    Raises GraphIngestionStateAmbiguousError when the graph cannot prove whether an earlier
    extraction committed. A created or reused edge must carry the episode in its full
    `episodes` provenance list. An end operation is verified from its minimal marker by
    checking the current stored edge in the same graph scope, its invalidation state, and
    the expected end-time bounds. A missing marker keeps the strict legacy contract.
    """
    driver = getattr(graphiti, 'driver', None)
    ended_record, ended_entries = _ended_edge_entries(episode)
    edge_uuids = list(dict.fromkeys(episode.entity_edges))

    if ended_record is not None:
        unknown = [edge_uuid for edge_uuid in ended_entries if edge_uuid not in edge_uuids]
        if unknown:
            raise _ambiguous_graph_state_error(
                episode,
                'graph end-action marker does not match referenced graph edges',
            )
        owned_edge_uuids = _created_or_reused_edge_uuids(episode)
    else:
        owned_edge_uuids = set()

    strict_edge_uuids = [
        edge_uuid
        for edge_uuid in edge_uuids
        if edge_uuid not in ended_entries or edge_uuid in owned_edge_uuids
    ]
    if strict_edge_uuids:
        if driver is None:
            raise _ambiguous_graph_state_error(
                episode, 'cannot verify referenced graph edges without a graph driver'
            )
        try:
            records, _, _ = await driver.execute_query(
                _PERSISTED_EDGE_QUERY,
                group_id=episode.group_id,
                episode_uuid=episode.uuid,
                edge_uuids=strict_edge_uuids,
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
        missing = [edge_uuid for edge_uuid in strict_edge_uuids if edge_uuid not in persisted]
        if missing:
            raise _ambiguous_graph_state_error(
                episode,
                f'{len(missing)} referenced graph edge(s) are missing from the graph',
            )

    if ended_record is not None:
        if driver is None:
            raise _ambiguous_graph_state_error(
                episode, 'cannot verify referenced graph edges without a graph driver'
            )
        ended_uuids = list(ended_entries)
        try:
            records, _, _ = await driver.execute_query(
                _PERSISTED_ENDED_EDGE_QUERY,
                group_id=episode.group_id,
                edge_uuids=ended_uuids,
            )
        except Exception as error:
            raise _ambiguous_graph_state_error(
                episode, 'could not verify ended graph edges', error
            ) from error
        records_by_uuid: dict[str, object] = {}
        for record in records:
            edge_uuid = _record_value(record, 'edge_uuid')
            if not isinstance(edge_uuid, str) or edge_uuid not in ended_entries:
                continue
            if edge_uuid in records_by_uuid:
                raise _ambiguous_graph_state_error(
                    episode, 'ended graph edge verification returned duplicate records'
                )
            records_by_uuid[edge_uuid] = record
        missing = [edge_uuid for edge_uuid in ended_uuids if edge_uuid not in records_by_uuid]
        if missing:
            raise _ambiguous_graph_state_error(
                episode,
                f'{len(missing)} ended graph edge(s) are missing from the graph',
            )
        for edge_uuid in ended_uuids:
            record = records_by_uuid[edge_uuid]
            for group_key in ('edge_group_id', 'group_id'):
                if _record_contains_key(record, group_key):
                    if _record_value(record, group_key) != episode.group_id:
                        raise _ambiguous_graph_state_error(
                            episode,
                            'ended graph edge is not bound to this episode graph scope',
                        )
                    break
            try:
                invalid_at = _graph_datetime(_record_value(record, 'invalid_at'))
                expired_at = _graph_datetime(_record_value(record, 'expired_at'))
            except ValueError as error:
                raise _ambiguous_graph_state_error(
                    episode, 'could not verify ended graph edge timestamps', error
                ) from error
            if expired_at is None:
                raise _ambiguous_graph_state_error(
                    episode, 'ended graph edge is still active in the graph'
                )
            expected = ended_entries[edge_uuid]
            if expired_at > expected.expired_at:
                raise _ambiguous_graph_state_error(
                    episode,
                    'ended graph edge exceeds the expected invalidation boundary',
                )
            if expected.invalid_at is not None:
                if invalid_at is None:
                    raise _ambiguous_graph_state_error(
                        episode, 'ended graph edge is missing its expected invalidation time'
                    )
                if invalid_at > expected.invalid_at:
                    raise _ambiguous_graph_state_error(
                        episode,
                        'ended graph edge exceeds the expected invalidation boundary',
                    )
        return True

    if strict_edge_uuids:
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


def _changed_episode_error(episode_uuid: str, chunk_id: str) -> GraphIngestionConflictError:
    return GraphIngestionConflictError(
        f'episode {episode_uuid} for chunk {chunk_id} has different content or provenance; '
        'reingestion requires explicit supersession or retirement of the old graph facts'
    )


_REPLAY_RETIREMENT_ACTOR = 'system:ingest-replay'
_REPLAY_RETIREMENT_REASON = 'superseded by explicitly retired chunk episode'
_REPLACEMENT_PENDING_KEY = 'business_ingestion_replacement_pending'


def _retirement_record(
    business_repository: BusinessRepository | None,
    graph_scope: str,
    episode_uuid: str,
) -> GraphFactRetirementRecord | None:
    if business_repository is None:
        return None
    try:
        return get_latest_fact_retirement(
            business_repository,
            graph_scope,
            'episode',
            episode_uuid,
        )
    except ValueError as error:
        raise GraphIngestionConflictError(
            f'episode {episode_uuid} retirement record is invalid; explicit supersession '
            'or retirement of the old graph facts cannot be verified'
        ) from error


def _owned_relation_uuids(episode: EpisodicNode) -> set[str]:
    metadata = episode.episode_metadata or {}
    try:
        resolution = read_business_graph_resolution(metadata)
    except ValueError as error:
        raise GraphIngestionConflictError(
            f'episode {episode.uuid} graph resolution record is invalid; reingestion '
            'requires explicit supersession or retirement of the old graph facts'
        ) from error
    if resolution is not None and resolution.relations:
        return {
            relation.edge_uuid
            for relation in resolution.relations
            if relation.action == 'created'
        }
    return {edge_uuid for edge_uuid in episode.entity_edges or [] if isinstance(edge_uuid, str)}


def _retire_replaced_relations(
    business_repository: BusinessRepository,
    episode: EpisodicNode,
) -> None:
    for relation_uuid in sorted(_owned_relation_uuids(episode)):
        try:
            latest = get_latest_fact_retirement(
                business_repository,
                episode.group_id,
                'relation',
                relation_uuid,
            )
            if is_fact_retired(latest):
                continue
            save_fact_retirement(
                business_repository,
                graph_scope=episode.group_id,
                fact_kind='relation',
                fact_uuid=relation_uuid,
                expected_revision=latest.revision if latest is not None else 0,
                action='retire',
                actor=_REPLAY_RETIREMENT_ACTOR,
                reason=_REPLAY_RETIREMENT_REASON,
            )
        except GraphFactRetirementConflict as error:
            raise GraphIngestionConflictError(
                f'relation {relation_uuid} retirement changed during replay; reload before '
                're-ingesting this chunk'
            ) from error
        except ValueError as error:
            raise GraphIngestionConflictError(
                f'relation {relation_uuid} retirement record is invalid; explicit supersession '
                'or retirement of the old graph facts cannot be verified'
            ) from error


def _restore_replaced_episode(
    business_repository: BusinessRepository,
    retirement: GraphFactRetirementRecord,
) -> None:
    if not is_fact_retired(retirement):
        return
    try:
        save_fact_retirement(
            business_repository,
            graph_scope=retirement.graph_scope,
            fact_kind='episode',
            fact_uuid=retirement.fact_uuid,
            expected_revision=retirement.revision,
            action='restore',
            actor=_REPLAY_RETIREMENT_ACTOR,
            reason=(
                're-ingested chunk episode replaced explicitly retired or superseded graph facts'
            ),
        )
    except GraphFactRetirementConflict as error:
        raise GraphIngestionConflictError(
            f'episode {retirement.fact_uuid} retirement changed during replay; reload before '
            're-ingesting this chunk'
        ) from error
    except ValueError as error:
        raise GraphIngestionConflictError(
            f'episode {retirement.fact_uuid} retirement record is invalid; explicit '
            'supersession or retirement of the old graph facts cannot be verified'
        ) from error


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
    business_repository: BusinessRepository | None = None,
) -> tuple[str, int, int] | None:
    """Ingest one source chunk into a stable, provenance-bearing Graphiti episode.

    A completed episode with changed input is rejected unless an explicit,
    versioned retirement/substitution record exists for that episode in the
    business repository.  With such a record the old owned relations are
    retired, the chunk episode is re-extracted under the stable chunk UUID, and
    the retirement record is restored for the new fact version.  Without a
    record the historical conflict contract is unchanged.
    """
    episode_uuid = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}'))
    reference_time = datetime.now(UTC)
    block_spans = [
        (locator.block_start, locator.block_end)
        for locator in chunk.source_locators
        if locator.block_start is not None and locator.block_end is not None
    ]
    if chunk.page_start is not None and chunk.page_end is not None:
        location = f'pages={chunk.page_start}-{chunk.page_end}'
    elif block_spans:
        location = (
            f'blocks={min(start for start, _ in block_spans)}-'
            f'{max(end for _, end in block_spans)}'
        )
    else:
        location = (
            f'blocks={chunk.source_locators[0].block_start}-'
            f'{chunk.source_locators[-1].block_end}'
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

    retirement: GraphFactRetirementRecord | None = None
    try:
        episode = await _with_ingestion_phase(
            graphiti.nodes.episode.get_by_uuid(episode_uuid, chunk.group_id),
            PHASE_GRAPH_LOOKUP,
        )
    except NodeNotFoundError:
        previous_episodes = await _with_ingestion_phase(
            graphiti.retrieve_episodes(
                reference_time,
                group_ids=[chunk.group_id],
                source=EpisodeType.text,
            ),
            PHASE_GRAPH_LOOKUP,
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
        await _with_ingestion_phase(
            graphiti.nodes.episode.save(episode),
            PHASE_GRAPH_WRITE,
        )
    else:
        if episode.group_id != chunk.group_id:
            raise GraphIngestionConflictError(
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
        retirement = _retirement_record(business_repository, chunk.group_id, episode_uuid)
        retired = is_fact_retired(retirement)
        if retired:
            assert business_repository is not None
            _retire_replaced_relations(business_repository, episode)
        current_metadata = episode.episode_metadata or {}
        status = current_metadata.get('business_ingestion_status')
        if status == 'completed':
            if not retired:
                if input_changed:
                    raise _changed_episode_error(episode_uuid, chunk.chunk_id)
                return None
        replacement_pending = bool(current_metadata.get(_REPLACEMENT_PENDING_KEY))
        fresh_replacement = status == 'completed' and retired
        replacement_has_new_markers = bool(episode.entity_edges) or any(
            key in current_metadata
            for key in (BUSINESS_GRAPH_RESOLUTION_KEY, BUSINESS_GRAPH_ENDED_EDGES_KEY)
        )
        if fresh_replacement or (replacement_pending and not replacement_has_new_markers):
            durable_facts = False
        else:
            durable_facts = await _with_ingestion_phase(
                _has_durable_graph_facts(graphiti, episode),
                PHASE_GRAPH_VERIFICATION,
            )
        if durable_facts:
            if input_changed and not retired:
                raise _changed_episode_error(episode_uuid, chunk.chunk_id)
            merged_metadata = {**(episode.episode_metadata or {}), **metadata}
            if retired:
                merged_metadata.pop(BUSINESS_GRAPH_RESOLUTION_KEY, None)
                merged_metadata.pop(BUSINESS_GRAPH_ENDED_EDGES_KEY, None)
                if extraction_profile_hash is None:
                    merged_metadata.pop('graph_extraction_profile_version', None)
                    merged_metadata.pop('graph_extraction_profile_hash', None)
            merged_metadata.pop(_REPLACEMENT_PENDING_KEY, None)
            if retirement is not None and retired:
                assert business_repository is not None
                _restore_replaced_episode(business_repository, retirement)
            episode.episode_metadata = {
                **merged_metadata,
                'business_ingestion_status': 'completed',
            }
            await _with_ingestion_phase(
                graphiti.nodes.episode.save(episode),
                PHASE_GRAPH_WRITE,
            )
            return None
        if not _document_has_registration_metadata(document):
            for field in _DOCUMENT_REGISTRATION_METADATA_FIELDS:
                metadata.pop(field, None)
        if retired:
            metadata[_REPLACEMENT_PENDING_KEY] = True
        merged_metadata = {**(episode.episode_metadata or {}), **metadata}
        if retired:
            merged_metadata.pop(BUSINESS_GRAPH_RESOLUTION_KEY, None)
            merged_metadata.pop(BUSINESS_GRAPH_ENDED_EDGES_KEY, None)
        if extraction_profile_hash is None:
            merged_metadata.pop('graph_extraction_profile_version', None)
            merged_metadata.pop('graph_extraction_profile_hash', None)
        if not _document_has_registration_metadata(document):
            for field in _DOCUMENT_REGISTRATION_METADATA_FIELDS:
                merged_metadata.pop(field, None)
        metadata = merged_metadata
        episode.episode_metadata = metadata
        episode.name = _episode_name(document, chunk)
        if input_changed or retired:
            episode.content = chunk.text
            episode.source_description = source_description
            episode.valid_at = reference_time
        if retired:
            episode.entity_edges = []
        await _with_ingestion_phase(
            graphiti.nodes.episode.save(episode),
            PHASE_GRAPH_WRITE,
        )
        previous_episodes = await _with_ingestion_phase(
            graphiti.retrieve_episodes(
                reference_time,
                group_ids=[chunk.group_id],
                source=EpisodeType.text,
            ),
            PHASE_GRAPH_LOOKUP,
        )

    result = await _with_ingestion_phase(
        graphiti.add_episode(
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
        ),
        PHASE_GRAPH_INGESTION,
    )
    await _with_ingestion_phase(
        _has_durable_graph_facts(graphiti, result.episode),
        PHASE_GRAPH_VERIFICATION,
    )
    if retirement is not None and is_fact_retired(retirement):
        assert business_repository is not None
        _restore_replaced_episode(business_repository, retirement)
    completed_metadata = {
        **(result.episode.episode_metadata or {}),
        **metadata,
        'business_ingestion_status': 'completed',
    }
    completed_metadata.pop(_REPLACEMENT_PENDING_KEY, None)
    result.episode.episode_metadata = completed_metadata
    await _with_ingestion_phase(
        graphiti.nodes.episode.save(result.episode),
        PHASE_GRAPH_WRITE,
    )
    return episode_uuid, len(result.nodes), len(result.edges)
