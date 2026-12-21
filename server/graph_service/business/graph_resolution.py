from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from graphiti_core.ingestion.change_set import AddEpisodesToEdge, ChangeSet
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

BUSINESS_GRAPH_RESOLUTION_KEY = 'business_graph_resolution'
GRAPH_RESOLUTION_RECORD_VERSION = 1
_MAX_IDENTIFIER_LENGTH = 500


class GraphResolutionEntity(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    extracted_uuid: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    resolved_uuid: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    candidate_uuids: list[str] = Field(max_length=10_000)

    @field_validator('extracted_uuid', 'resolved_uuid')
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('identifiers must not be blank')
        return value

    @field_validator('candidate_uuids')
    @classmethod
    def validate_candidates(cls, value: list[str]) -> list[str]:
        if any(
            not candidate.strip() or len(candidate) > _MAX_IDENTIFIER_LENGTH for candidate in value
        ):
            raise ValueError('candidate UUIDs must be non-empty strings')
        if len(set(value)) != len(value):
            raise ValueError('candidate UUIDs must be unique')
        return value


class GraphResolutionRelation(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    edge_uuid: str = Field(min_length=1, max_length=_MAX_IDENTIFIER_LENGTH)
    action: Literal['created', 'reused']

    @field_validator('edge_uuid')
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('identifiers must not be blank')
        return value


class GraphResolutionRecord(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    version: Literal[1]
    entities: list[GraphResolutionEntity] = Field(max_length=10_000)
    relations: list[GraphResolutionRelation] = Field(max_length=10_000)

    @field_validator('version', mode='before')
    @classmethod
    def validate_version(cls, value: Any) -> int:
        if type(value) is not int or value != GRAPH_RESOLUTION_RECORD_VERSION:
            raise ValueError('graph resolution record version must be the integer 1')
        return value

    @model_validator(mode='after')
    def validate_unique_decisions(self) -> GraphResolutionRecord:
        extracted_uuids = [entity.extracted_uuid for entity in self.entities]
        if len(set(extracted_uuids)) != len(extracted_uuids):
            raise ValueError('resolution entities must have unique extracted UUIDs')
        edge_uuids = [relation.edge_uuid for relation in self.relations]
        if len(set(edge_uuids)) != len(edge_uuids):
            raise ValueError('resolution relations must have unique edge UUIDs')
        return self


class EpisodeResolutionEntity(BaseModel):
    model_config = ConfigDict(extra='forbid')

    extracted_uuid: str
    resolved_uuid: str
    candidate_uuids: list[str] = Field(default_factory=list)


class EpisodeResolutionRelation(BaseModel):
    model_config = ConfigDict(extra='forbid')

    edge_uuid: str
    action: Literal['created', 'reused']


class EpisodeResolutionResponse(BaseModel):
    model_config = ConfigDict(extra='forbid')

    episode_id: str
    document_id: str
    chunk_id: str
    available: bool
    entities: list[EpisodeResolutionEntity] = Field(default_factory=list)
    relations: list[EpisodeResolutionRelation] = Field(default_factory=list)


def _non_empty_identifier(value: Any) -> str | None:
    if isinstance(value, str) and value.strip() and len(value) <= _MAX_IDENTIFIER_LENGTH:
        return value
    return None


def _single_business_episode(change_set: ChangeSet) -> Any | None:
    if len(change_set.episodes) != 1:
        return None
    episode = change_set.episodes[0]
    if getattr(episode, 'group_id', None) != change_set.group_id:
        return None
    metadata = getattr(episode, 'episode_metadata', None)
    if not isinstance(metadata, Mapping):
        return None
    if _non_empty_identifier(metadata.get('document_id')) is None:
        return None
    if _non_empty_identifier(metadata.get('chunk_id')) is None:
        return None
    if metadata.get('business_ingestion_status') != 'processing':
        return None
    return episode


def _valid_final_entity_uuids(change_set: ChangeSet) -> set[str]:
    valid: set[str] = set()
    for node_uuid in getattr(change_set, 'node_uuids', []) or []:
        if (identifier := _non_empty_identifier(node_uuid)) is not None:
            valid.add(identifier)
    for node in getattr(change_set, 'create_nodes', []) or []:
        node_group = getattr(node, 'group_id', None)
        if node_group is not None and node_group != change_set.group_id:
            continue
        node_uuid = _non_empty_identifier(getattr(node, 'uuid', None))
        if node_uuid is not None:
            valid.add(node_uuid)
    return valid


def _build_resolution_record(change_set: ChangeSet, episode: Any) -> GraphResolutionRecord:
    valid_entities = _valid_final_entity_uuids(change_set)
    entities: list[GraphResolutionEntity] = []
    resolutions = change_set.node_resolutions
    if isinstance(resolutions, Mapping):
        for extracted_uuid, resolved_uuid in resolutions.items():
            extracted = _non_empty_identifier(extracted_uuid)
            resolved = _non_empty_identifier(resolved_uuid)
            if extracted is None or resolved is None or resolved not in valid_entities:
                continue
            candidates: list[str] = []
            seen_candidates: set[str] = set()
            raw_candidates = change_set.seen_node_candidates.get(extracted, [])
            for candidate_uuid in raw_candidates:
                candidate = _non_empty_identifier(candidate_uuid)
                if candidate is None or candidate in seen_candidates:
                    continue
                seen_candidates.add(candidate)
                candidates.append(candidate)
            entities.append(
                GraphResolutionEntity(
                    extracted_uuid=extracted,
                    resolved_uuid=resolved,
                    candidate_uuids=candidates,
                )
            )

    relations: list[GraphResolutionRelation] = []
    seen_edges: set[str] = set()
    for edge in getattr(change_set, 'create_edges', []) or []:
        edge_uuid = _non_empty_identifier(getattr(edge, 'uuid', None))
        if (
            edge_uuid is None
            or edge_uuid in seen_edges
            or getattr(edge, 'group_id', None) != change_set.group_id
        ):
            continue
        edge_episodes = getattr(edge, 'episodes', None)
        if not isinstance(edge_episodes, list | tuple) or episode.uuid not in edge_episodes:
            continue
        seen_edges.add(edge_uuid)
        relations.append(GraphResolutionRelation(edge_uuid=edge_uuid, action='created'))

    for operation in getattr(change_set, 'operations', []) or []:
        if not isinstance(operation, AddEpisodesToEdge):
            continue
        edge_uuid = _non_empty_identifier(operation.edge_uuid)
        if edge_uuid is None or edge_uuid in seen_edges:
            continue
        if episode.uuid not in operation.episode_uuids:
            continue
        seen_edges.add(edge_uuid)
        relations.append(GraphResolutionRelation(edge_uuid=edge_uuid, action='reused'))

    return GraphResolutionRecord(
        version=GRAPH_RESOLUTION_RECORD_VERSION,
        entities=entities,
        relations=relations,
    )


async def record_business_graph_resolution(change_set: ChangeSet) -> ChangeSet:
    """Record resolution decisions on one business episode before the final graph write."""
    episode = _single_business_episode(change_set)
    if episode is None:
        return change_set
    record = _build_resolution_record(change_set, episode)
    metadata = dict(episode.episode_metadata or {})
    metadata[BUSINESS_GRAPH_RESOLUTION_KEY] = record.model_dump(mode='json')
    updated_episode = episode.model_copy(update={'episode_metadata': metadata})
    return change_set.model_copy(update={'episodes': [updated_episode]})


def read_business_graph_resolution(metadata: Any) -> GraphResolutionRecord | None:
    """Return the stored decision record, or None only when the legacy key is absent."""
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise ValueError('episode metadata is invalid')
    if BUSINESS_GRAPH_RESOLUTION_KEY not in metadata:
        return None
    payload = metadata[BUSINESS_GRAPH_RESOLUTION_KEY]
    if not isinstance(payload, Mapping):
        raise ValueError('graph resolution record is invalid')
    try:
        return GraphResolutionRecord.model_validate(dict(payload))
    except ValidationError as error:
        raise ValueError('graph resolution record is invalid') from error


def build_episode_resolution_response(
    *,
    episode_id: str,
    document_id: str,
    chunk_id: str,
    metadata: Any,
) -> EpisodeResolutionResponse:
    record = read_business_graph_resolution(metadata)
    if record is None:
        return EpisodeResolutionResponse(
            episode_id=episode_id,
            document_id=document_id,
            chunk_id=chunk_id,
            available=False,
            entities=[],
            relations=[],
        )
    return EpisodeResolutionResponse(
        episode_id=episode_id,
        document_id=document_id,
        chunk_id=chunk_id,
        available=True,
        entities=[
            EpisodeResolutionEntity(
                extracted_uuid=entity.extracted_uuid,
                resolved_uuid=entity.resolved_uuid,
                candidate_uuids=list(entity.candidate_uuids),
            )
            for entity in record.entities
        ],
        relations=[
            EpisodeResolutionRelation(edge_uuid=relation.edge_uuid, action=relation.action)
            for relation in record.relations
        ],
    )
