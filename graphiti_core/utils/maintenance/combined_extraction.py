"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import logging
import re
from itertools import zip_longest
from time import time
from typing import Any

from pydantic import BaseModel, ValidationError

from graphiti_core.edges import EntityEdge
from graphiti_core.graphiti_types import GraphitiClients, generate_prompt_response
from graphiti_core.helpers import semaphore_gather
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.nodes import EntityNode, EpisodicNode
from graphiti_core.prompts.extract_edges import BatchEdgeTimestamps
from graphiti_core.prompts.extract_nodes_and_edges import (
    CombinedEntity,
    CombinedExtraction,
    CombinedFact,
)
from graphiti_core.utils.datetime_utils import utc_now
from graphiti_core.utils.maintenance.dangling_endpoints import (
    build_endpoint_name_index,
    resolve_endpoint,
)
from graphiti_core.utils.maintenance.dedup_helpers import normalize_string_exact
from graphiti_core.utils.maintenance.edge_type_hierarchy import top_level_edge_types
from graphiti_core.utils.maintenance.extraction_attribution import (
    raw_episode_indices_are_valid,
    resolve_edge_episode_attribution,
)
from graphiti_core.utils.maintenance.extraction_utils import build_edge_types_context
from graphiti_core.utils.maintenance.node_operations import (
    _build_entity_types_context,
    _collapse_exact_duplicate_extracted_nodes,
    _filter_entity_types_context,
)
from graphiti_core.utils.maintenance.temporal_edge_utils import apply_extracted_timestamps
from graphiti_core.utils.text_utils import concatenate_episodes

logger = logging.getLogger(__name__)

TIMESTAMP_BATCH_SIZE = 20
TIMESTAMP_BATCH_ATTEMPTS = 2


class _RawCombinedExtraction(BaseModel):
    """Top-level response container that validates entities but keeps edges raw."""

    extracted_entities: list[CombinedEntity]
    edges: list[Any]


def _parse_combined_fact(raw_edge: Any) -> CombinedFact | None:
    """Validate one edge without letting a malformed edge drop valid siblings."""
    if isinstance(raw_edge, CombinedFact):
        return raw_edge
    if not isinstance(raw_edge, dict):
        return None
    if not raw_episode_indices_are_valid(raw_edge):
        return None
    try:
        return CombinedFact.model_validate(raw_edge)
    except ValidationError:
        return None


def _name_occurrences(text: str, name: str) -> list[tuple[int, int]]:
    """Find name occurrences in normalized text, using word boundaries for ASCII names."""
    if not name:
        return []
    if name.isascii():
        return [match.span() for match in re.finditer(rf'(?<!\w){re.escape(name)}(?!\w)', text)]
    spans: list[tuple[int, int]] = []
    start = text.find(name)
    while start != -1:
        spans.append((start, start + len(name)))
        start = text.find(name, start + 1)
    return spans


_COMPARISON_CUE_RE = re.compile(
    r'(?:(?<!\w)(?:than|unlike|like|versus|vs\.?|as|compared (?:to|with)|relative to|'
    r'similar to|different from)|(?:比|相比|比起|相对于|不如|不像|像))\s*$'
)
_LIST_SEPARATOR_RE = re.compile(
    r'\s*(?:(?:,|、|，)\s*(?:and|or)?|(?:and|or)|以及|或者|还是|和|及|与)\s*'
)
_COMPARISON_SUFFIX_RE = re.compile(r'^\s*(?:相比|比起来?|而言|来说)')


def _is_comparison_context(text: str, start: int, end: int) -> bool:
    """Return True when a name mention is introduced or followed by a comparison cue."""
    prefix = text[max(0, start - 32) : start]
    if _COMPARISON_CUE_RE.search(prefix):
        return True
    return bool(_COMPARISON_SUFFIX_RE.match(text[end : end + 16]))


def _comparison_mention_statuses(
    text: str, spans: list[tuple[int, int]]
) -> dict[tuple[int, int], bool]:
    """Mark mentions that follow a comparison cue or coordinate with one."""
    statuses: dict[tuple[int, int], bool] = {}
    for start, end in sorted(set(spans)):
        if _is_comparison_context(text, start, end):
            statuses[(start, end)] = True
            continue
        preceding = [span for span in statuses if span[1] <= start]
        previous = max(preceding, key=lambda span: span[1]) if preceding else None
        statuses[(start, end)] = bool(
            previous is not None
            and statuses[previous]
            and _LIST_SEPARATOR_RE.fullmatch(text[previous[1] : start])
        )
    return statuses


def _fact_relates_self_to_other_entity(
    fact: str,
    self_name_key: str,
    extracted_name_keys: set[str],
) -> bool:
    """Return True when a self-edge fact names another extracted entity as a participant.

    A mention that only appears in comparison context (for example "Alice feels more
    confident than Bob and Carol") does not make the fact a relationship between the
    entities.
    """
    normalized_fact = normalize_string_exact(fact)
    self_spans = _name_occurrences(normalized_fact, self_name_key)
    other_spans: list[tuple[int, int]] = []
    for other_key in extracted_name_keys:
        if not other_key or other_key == self_name_key:
            continue
        for start, end in _name_occurrences(normalized_fact, other_key):
            if any(s <= start and end <= e for s, e in self_spans):
                continue
            other_spans.append((start, end))
    statuses = _comparison_mention_statuses(normalized_fact, other_spans)
    return any(not is_comparison for is_comparison in statuses.values())


def _episode_uuids_for_fact(
    edge_data: CombinedFact,
    episodes: list[EpisodicNode],
) -> list[str]:
    """Return de-duplicated episode UUIDs for a fact's episode references.

    Returns an empty list when the fact has no episode references or when any
    referenced index is invalid, rather than attributing the fact to all episodes.
    """
    attribution = resolve_edge_episode_attribution(edge_data, episodes)
    if attribution is None:
        return []
    return attribution[0]


async def extract_nodes_and_edges(
    clients: GraphitiClients,
    episode: EpisodicNode | list[EpisodicNode],
    previous_episodes: list[EpisodicNode],
    entity_types: dict[str, type[BaseModel]] | None = None,
    excluded_entity_types: list[str] | None = None,
    edge_type_map: dict[tuple[str, str], list[str]] | None = None,
    edge_types: dict[str, type[BaseModel]] | None = None,
    strict_edge_types: bool = False,
    custom_extraction_instructions: str | None = None,
) -> tuple[list[EntityNode], list[EntityEdge], dict[str, list[int]]]:
    """Extract entity nodes and relationship facts in a single LLM call.

    This combined extraction produces better results than separate node+edge
    extraction because the model can see both tasks simultaneously, ensuring
    every entity has at least one connecting fact and reducing orphaned nodes.

    Parameters
    ----------
    clients : GraphitiClients
        LLM and embedder clients.
    episode : EpisodicNode | list[EpisodicNode]
        A single episode or a list of episodes to extract from.
    previous_episodes : list[EpisodicNode]
        Prior episodes for context (not extracted from).
    entity_types : dict | None
        Custom entity type definitions.
    excluded_entity_types : list[str] | None
        Entity types to exclude from extraction.
    edge_type_map : dict | None
        Mapping of (source_type, target_type) tuples to lists of edge type names.
    edge_types : dict | None
        Custom edge type definitions (Pydantic models keyed by type name).
    strict_edge_types : bool
        Whether to discard edges that do not use one of the provided edge_types.
    custom_extraction_instructions : str | None
        Additional extraction instructions.

    Returns
    -------
    tuple[list[EntityNode], list[EntityEdge], dict[str, list[int]]]
        A tuple of (nodes, edges, node_episode_index_map) where
        node_episode_index_map maps node UUID to 0-indexed episode positions.
    """
    episodes = episode if isinstance(episode, list) else [episode]
    primary_episode = episodes[0]

    start = time()
    # Build entity types context
    entity_types_context = _filter_entity_types_context(
        _build_entity_types_context(entity_types), excluded_entity_types
    )
    if not entity_types_context:
        logger.debug('No entity types available for combined extraction after exclusions')
        return [], [], {}

    prompt_edge_types = top_level_edge_types(edge_types)
    edge_types_context = build_edge_types_context(
        prompt_edge_types,
        edge_type_map,
        require_edge_type_map=True,
    )

    if strict_edge_types and not edge_types_context:
        logger.debug('No edge types available for strict combined extraction')
        return [], [], {}

    allowed_edge_type_names = set(prompt_edge_types or {}) if strict_edge_types else None

    # Build context for the combined prompt
    context = {
        'episode_content': concatenate_episodes(episodes),
        'previous_episodes': [
            {
                'content': ep.content,
                'timestamp': ep.valid_at.isoformat() if ep.valid_at else None,
            }
            for ep in previous_episodes
        ],
        'custom_extraction_instructions': custom_extraction_instructions or '',
        'entity_types': entity_types_context,
        'edge_types': edge_types_context,
        'strict_edge_types': strict_edge_types,
    }

    # Single LLM call for combined extraction
    llm_response = await generate_prompt_response(
        clients,
        'extract_nodes_and_edges.extract_message',
        context,
        response_model=CombinedExtraction,
    )
    raw_response = _RawCombinedExtraction.model_validate(llm_response)
    parsed_edges: list[CombinedFact] = []
    malformed_edge_count = 0
    for raw_edge in raw_response.edges:
        edge = _parse_combined_fact(raw_edge)
        if edge is None:
            malformed_edge_count += 1
            continue
        parsed_edges.append(edge)
    if malformed_edge_count:
        logger.warning(
            'Skipping %d malformed edge(s) from combined extraction response',
            malformed_edge_count,
        )

    end = time()
    logger.debug(
        f'Combined extraction: {len(raw_response.extracted_entities)} entities, '
        f'{len(parsed_edges)} edges in {(end - start) * 1000:.0f} ms'
    )

    # --- Process nodes ---

    # Filter empty names
    filtered_entities = [e for e in raw_response.extracted_entities if e.name.strip()]

    # Convert CombinedEntity objects to EntityNode objects (no episode attribution yet —
    # that is derived from edges below).
    extracted_nodes: list[EntityNode] = []
    excluded_entity_names: set[str] = set()
    for entity in filtered_entities:
        type_id = entity.entity_type_id
        if 0 <= type_id < len(entity_types_context):
            entity_type_name = entity_types_context[type_id].get('entity_type_name')
        else:
            entity_type_name = 'Entity'

        if excluded_entity_types and entity_type_name in excluded_entity_types:
            excluded_entity_names.add(normalize_string_exact(entity.name))
            logger.debug(f'Excluding entity of type "{entity_type_name}"')
            continue

        labels: list[str] = list({'Entity', str(entity_type_name)})
        new_node = EntityNode(
            name=entity.name,
            group_id=primary_episode.group_id,
            labels=labels,
            summary='',
            created_at=utc_now(),
        )
        extracted_nodes.append(new_node)

    # Collapse exact-duplicate nodes (same normalized name) in default mode.
    # Strict entity-context mode keeps independent records and relies on the
    # ambiguous endpoint name check below instead of folding by name.
    # Temporarily use an empty map — real attribution comes from edges below.
    node_episode_index_map: dict[str, list[int]] = {}
    if getattr(clients, 'require_entity_context', False) is not True:
        extracted_nodes = _collapse_exact_duplicate_extracted_nodes(
            extracted_nodes, node_episode_index_map, entity_types=entity_types
        )

    # --- Process edges ---

    # Build normalized name-to-node map so case/whitespace differences don't drop edges.
    # Ambiguous names map to multiple UUIDs and must not be resolved by traversal order.
    name_to_node, ambiguous_endpoint_names = build_endpoint_name_index(extracted_nodes)
    extracted_name_keys = {normalize_string_exact(node.name) for node in extracted_nodes}

    extracted_edges: list[EntityEdge] = []
    materialized_endpoint_uuids: set[str] = set()
    for edge_data in parsed_edges:
        if not edge_data.fact.strip():
            logger.debug('Skipping edge with empty fact')
            continue

        # Map episode_indices (0-indexed) to episode UUIDs. Facts with missing,
        # empty, or invalid episode references are dropped rather than attributed
        # to every episode.
        attribution = resolve_edge_episode_attribution(edge_data, episodes)
        if attribution is None:
            logger.debug('Skipping edge with missing or invalid episode references')
            continue
        edge_episode_uuids, edge_reference_time = attribution

        source_name = edge_data.source_entity_name.strip()
        target_name = edge_data.target_entity_name.strip()
        if not source_name or not target_name:
            logger.debug('Skipping edge with empty source or target entity name')
            continue

        if (
            allowed_edge_type_names is not None
            and edge_data.relation_type not in allowed_edge_type_names
        ):
            logger.debug(
                'Skipping edge with relation type "%s" not in strict edge ontology',
                edge_data.relation_type,
            )
            continue

        source_key = normalize_string_exact(source_name)
        target_key = normalize_string_exact(target_name)
        if source_key in excluded_entity_names or target_key in excluded_entity_names:
            logger.debug('Skipping edge with excluded entity endpoint')
            continue

        if source_key in ambiguous_endpoint_names or target_key in ambiguous_endpoint_names:
            logger.debug(
                'Skipping edge with ambiguous endpoint name(s): %r -> %r',
                source_name,
                target_name,
            )
            continue

        if source_key == target_key and _fact_relates_self_to_other_entity(
            edge_data.fact, source_key, extracted_name_keys
        ):
            logger.debug(
                'Skipping malformed self-edge from %r: fact relates self to another '
                'extracted entity',
                source_name,
            )
            continue

        source_node, source_created = resolve_endpoint(
            source_name,
            group_id=primary_episode.group_id,
            name_to_node=name_to_node,
            nodes=extracted_nodes,
        )
        if source_created:
            materialized_endpoint_uuids.add(source_node.uuid)

        target_node, target_created = resolve_endpoint(
            target_name,
            group_id=primary_episode.group_id,
            name_to_node=name_to_node,
            nodes=extracted_nodes,
        )
        if target_created:
            materialized_endpoint_uuids.add(target_node.uuid)

        extracted_edges.append(
            EntityEdge(
                source_node_uuid=source_node.uuid,
                target_node_uuid=target_node.uuid,
                name=edge_data.relation_type,
                group_id=primary_episode.group_id,
                fact=edge_data.fact,
                episodes=edge_episode_uuids,
                created_at=utc_now(),
                reference_time=edge_reference_time,
            )
        )

    if extracted_edges:

        async def extract_group_timestamps(group: list[EntityEdge]) -> BatchEdgeTimestamps | None:
            facts_with_ref = [
                {
                    'fact': edge.fact,
                    'reference_time': (
                        edge.reference_time.isoformat() if edge.reference_time else 'unknown'
                    ),
                }
                for edge in group
            ]
            for attempt in range(1, TIMESTAMP_BATCH_ATTEMPTS + 1):
                try:
                    # Build the prompt again for each attempt because the LLM client edits messages.
                    ts_response = await generate_prompt_response(
                        clients,
                        'extract_edges.extract_timestamps_batch',
                        {'facts': facts_with_ref},
                        response_model=BatchEdgeTimestamps,
                        model_size=ModelSize.small,
                    )
                    return BatchEdgeTimestamps(**ts_response)
                except Exception:
                    logger.warning(
                        'Failed to extract batch timestamps for %d facts (attempt %d of %d)',
                        len(group),
                        attempt,
                        TIMESTAMP_BATCH_ATTEMPTS,
                        exc_info=True,
                    )
            return None

        fact_groups = [
            extracted_edges[i : i + TIMESTAMP_BATCH_SIZE]
            for i in range(0, len(extracted_edges), TIMESTAMP_BATCH_SIZE)
        ]
        group_results = await semaphore_gather(
            *(extract_group_timestamps(group) for group in fact_groups),
            max_coroutines=clients.max_coroutines,
        )
        for group, batch_result in zip(fact_groups, group_results, strict=True):
            if batch_result is None:
                continue
            if len(batch_result.timestamps) != len(group):
                logger.warning(
                    'Batch timestamp count mismatch: got %d timestamps for %d facts',
                    len(batch_result.timestamps),
                    len(group),
                )
            batch_rows = batch_result.timestamps[: len(group)]
            for edge, timestamps in zip_longest(group, batch_rows):
                if timestamps is not None:
                    apply_extracted_timestamps(
                        edge,
                        timestamps.valid_at,
                        timestamps.invalid_at,
                        edge.reference_time,
                    )

    # --- Derive node episode attribution from edges and drop orphans ---
    # Each node inherits the episode indices of every edge it participates in.
    # Nodes with no connecting edges are dropped — they have no retrievable facts.
    episode_uuid_to_idx = {ep.uuid: i for i, ep in enumerate(episodes)}
    connected_node_uuids: set[str] = set()
    for edge in extracted_edges:
        connected_node_uuids.add(edge.source_node_uuid)
        connected_node_uuids.add(edge.target_node_uuid)

    orphan_count = sum(1 for n in extracted_nodes if n.uuid not in connected_node_uuids)
    if orphan_count:
        logger.debug(
            'Dropping %d orphan node(s) with no connecting edges',
            orphan_count,
        )
    extracted_nodes = [n for n in extracted_nodes if n.uuid in connected_node_uuids]
    surviving_materialized = len(materialized_endpoint_uuids & connected_node_uuids)
    if surviving_materialized:
        logger.warning(
            'Materialized %d dangling edge endpoint node(s) for group_id=%s',
            surviving_materialized,
            primary_episode.group_id,
        )

    for edge in extracted_edges:
        for node_uuid in (edge.source_node_uuid, edge.target_node_uuid):
            edge_episode_positions = [
                episode_uuid_to_idx[ep_uuid]
                for ep_uuid in edge.episodes
                if ep_uuid in episode_uuid_to_idx
            ]
            existing = node_episode_index_map.get(node_uuid, [])
            merged = sorted(set(existing + edge_episode_positions))
            node_episode_index_map[node_uuid] = merged

    logger.debug(
        f'Combined extraction final: {len(extracted_nodes)} nodes, '
        f'{len(extracted_edges)} edges (from {len(raw_response.edges)} raw)'
    )

    return extracted_nodes, extracted_edges, node_episode_index_map
