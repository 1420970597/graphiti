from __future__ import annotations

import json
from hashlib import sha256
from typing import Any, Literal

from graphiti_core.edges import ENTITY_EDGE_RESERVED_KEYS
from graphiti_core.helpers import SAFE_CYPHER_IDENTIFIER_PATTERN
from graphiti_core.nodes import EntityNode
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH = sha256(
    b'graphiti-default-extraction-profile-v1'
).hexdigest()
PYDANTIC_RESERVED_PROPERTIES = set(dir(BaseModel)) | set(EntityNode.model_fields)


class ExtractionProfileModel(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ExtractionProperty(ExtractionProfileModel):
    name: str = Field(min_length=1, max_length=64)
    type: Literal['string', 'integer', 'number', 'boolean']
    description: str = Field(default='', max_length=1_000)


class ExtractionEntityType(ExtractionProfileModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default='', max_length=2_000)
    properties: list[ExtractionProperty] = Field(default_factory=list, max_length=64)
    identity_properties: list[str] = Field(default_factory=list, max_length=16)


class ExtractionEdgeType(ExtractionProfileModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = Field(default='', max_length=2_000)
    properties: list[ExtractionProperty] = Field(default_factory=list, max_length=64)


class ExtractionEdgeTypeMap(ExtractionProfileModel):
    source_type: str = Field(min_length=1, max_length=64)
    target_type: str = Field(min_length=1, max_length=64)
    edge_types: list[str] = Field(min_length=1, max_length=64)


class GraphExtractionProfile(ExtractionProfileModel):
    schema_version: Literal[1] = 1
    entities: list[ExtractionEntityType] = Field(default_factory=list, max_length=64)
    edges: list[ExtractionEdgeType] = Field(default_factory=list, max_length=64)
    edge_type_map: list[ExtractionEdgeTypeMap] = Field(default_factory=list, max_length=256)
    custom_extraction_instructions: str = Field(default='', max_length=8_000)

    @model_validator(mode='after')
    def validate_profile(self) -> GraphExtractionProfile:
        entity_names = {entity.name for entity in self.entities}
        edge_names = {edge.name for edge in self.edges}
        if len(entity_names) != len(self.entities):
            raise ValueError('entity type names must be unique')
        if len(edge_names) != len(self.edges):
            raise ValueError('edge type names must be unique')

        for entity in self.entities:
            _validate_identifier(entity.name, 'entity type name')
            if entity.name == 'Entity':
                raise ValueError('Entity is reserved for Graphiti’s default entity type')
            _validate_properties(
                entity.properties,
                reserved=PYDANTIC_RESERVED_PROPERTIES,
                context=f'entity type {entity.name}',
            )
            property_types = {prop.name: prop.type for prop in entity.properties}
            if len(set(entity.identity_properties)) != len(entity.identity_properties):
                raise ValueError(f'{entity.name} identity properties must be unique')
            for property_name in entity.identity_properties:
                if property_types.get(property_name) != 'string':
                    raise ValueError(
                        f'{entity.name}.{property_name} must be a declared string property '
                        'to serve as an identity property'
                    )

        for edge in self.edges:
            _validate_identifier(edge.name, 'edge type name')
            _validate_properties(
                edge.properties,
                reserved=PYDANTIC_RESERVED_PROPERTIES | set(ENTITY_EDGE_RESERVED_KEYS),
                context=f'edge type {edge.name}',
            )

        mapped_pairs: set[tuple[str, str]] = set()
        known_entities = entity_names | {'Entity'}
        for entry in self.edge_type_map:
            _validate_identifier(entry.source_type, 'edge source type')
            _validate_identifier(entry.target_type, 'edge target type')
            pair = (entry.source_type, entry.target_type)
            if pair in mapped_pairs:
                raise ValueError('edge type map endpoint pairs must be unique')
            mapped_pairs.add(pair)
            if entry.source_type not in known_entities or entry.target_type not in known_entities:
                raise ValueError('edge type map endpoints must reference declared entity types')
            if len(set(entry.edge_types)) != len(entry.edge_types):
                raise ValueError('edge types in each endpoint mapping must be unique')
            for edge_name in entry.edge_types:
                _validate_identifier(edge_name, 'mapped edge type')
                if edge_name not in edge_names:
                    raise ValueError(f'edge type map references undeclared edge type {edge_name}')
        if self.edge_type_map and not self.edges:
            raise ValueError('edge type mappings require at least one edge type')
        if not self.entities and not self.edges and not self.custom_extraction_instructions.strip():
            raise ValueError('configure at least one entity type, edge type, or instruction')
        return self


def _validate_identifier(value: str, label: str) -> None:
    if not SAFE_CYPHER_IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(f'{label} must use letters, numbers, and underscores')


def _validate_properties(
    properties: list[ExtractionProperty], *, reserved: set[str], context: str
) -> None:
    names = [property_.name for property_ in properties]
    if len(set(names)) != len(names):
        raise ValueError(f'{context} property names must be unique')
    for property_name in names:
        _validate_identifier(property_name, f'{context} property name')
        if property_name in reserved:
            raise ValueError(f'{context} property {property_name} is reserved')


def profile_sha256(profile: GraphExtractionProfile) -> str:
    payload = json.dumps(
        profile.model_dump(mode='json'),
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    ).encode('utf-8')
    return sha256(payload).hexdigest()


def profile_to_graphiti_arguments(
    profile: GraphExtractionProfile | None,
) -> dict[str, Any]:
    if profile is None:
        return {}

    python_types = {
        'string': str,
        'integer': int,
        'number': float,
        'boolean': bool,
    }

    def build_model(type_name: str, description: str, properties: list[ExtractionProperty]):
        fields: dict[str, Any] = {}
        for property_ in properties:
            fields[property_.name] = (
                python_types[property_.type] | None,
                Field(default=None, description=property_.description),
            )
        return create_model(type_name, __doc__=description or None, **fields)

    entity_types = {
        entity.name: build_model(entity.name, entity.description, entity.properties)
        for entity in profile.entities
    }
    edge_types = {
        edge.name: build_model(edge.name, edge.description, edge.properties)
        for edge in profile.edges
    }
    edge_type_map = {
        (entry.source_type, entry.target_type): entry.edge_types for entry in profile.edge_type_map
    }
    identity_properties = {
        entity.name: entity.identity_properties
        for entity in profile.entities
        if entity.identity_properties
    }
    arguments: dict[str, Any] = {
        'entity_types': entity_types or None,
        'edge_types': edge_types or None,
        'edge_type_map': edge_type_map or None,
        'strict_edge_types': bool(edge_types),
        'custom_extraction_instructions': profile.custom_extraction_instructions or None,
        'identity_properties': identity_properties or None,
    }
    return arguments
