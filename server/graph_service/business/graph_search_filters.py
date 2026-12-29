from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

MAX_GRAPH_SEARCH_FILTER_LENGTH = 500
MAX_GRAPH_SEARCH_SUBGRAPH_DEPTH = 3
MAX_GRAPH_SEARCH_SCENARIO_TERMS = 64
MAX_GRAPH_SEARCH_SCENARIO_SCAN_VALUES = 512
MAX_GRAPH_SEARCH_SCENARIO_SCAN_DEPTH = 6
MAX_GRAPH_SEARCH_SCENARIO_TEXT_CHARS = 16_000
MAX_GRAPH_SEARCH_MATCH_TEXT_CHARS = 24_000

_MIN_SCENARIO_TERM_LENGTH = 2
_MAX_SCENARIO_TERM_LENGTH = 64
_TOKEN_PATTERN = re.compile(r'[^\W_]+', re.UNICODE)
_STOPWORDS = frozenset(
    {
        'about',
        'after',
        'again',
        'against',
        'also',
        'and',
        'any',
        'are',
        'because',
        'been',
        'before',
        'being',
        'between',
        'both',
        'but',
        'can',
        'did',
        'does',
        'each',
        'for',
        'from',
        'had',
        'has',
        'have',
        'her',
        'here',
        'him',
        'his',
        'how',
        'into',
        'its',
        'may',
        'more',
        'most',
        'not',
        'now',
        'off',
        'once',
        'only',
        'other',
        'our',
        'out',
        'over',
        'own',
        'same',
        'she',
        'should',
        'some',
        'such',
        'than',
        'that',
        'the',
        'their',
        'them',
        'then',
        'there',
        'these',
        'they',
        'this',
        'those',
        'through',
        'too',
        'under',
        'until',
        'very',
        'was',
        'were',
        'what',
        'when',
        'where',
        'which',
        'while',
        'who',
        'why',
        'will',
        'with',
        'would',
        'you',
        'your',
    }
)
_SKIPPED_SCENARIO_KEYS = frozenset({'schema_version'})
_PRIORITY_SCENARIO_FIELDS = (
    'name',
    'description',
    'objectives',
    'constraints',
    'initial_situation',
    'forces',
    'stages',
    'units',
    'parameters',
    'unit_system',
    'source_reference',
    'source',
)


def normalize_graph_search_text(value: str) -> str:
    """Normalize caller-supplied and evidence text for deterministic lexical matching."""
    normalized = unicodedata.normalize('NFKC', value).casefold()
    return ' '.join(normalized.split())


def graph_search_text_tokens(value: str) -> tuple[str, ...]:
    """Return bounded, casefolded word tokens from already-authorized text."""
    return tuple(
        token
        for token in _TOKEN_PATTERN.findall(normalize_graph_search_text(value))
        if _MIN_SCENARIO_TERM_LENGTH <= len(token) <= _MAX_SCENARIO_TERM_LENGTH
    )


def _ordered_mapping_values(value: Mapping[str, Any], *, priority: bool) -> list[Any]:
    keys = [key for key in value if str(key) not in _SKIPPED_SCENARIO_KEYS]
    if priority:
        priorities = {key: index for index, key in enumerate(_PRIORITY_SCENARIO_FIELDS)}
        keys.sort(key=lambda key: (priorities.get(str(key), len(priorities)), str(key)))
    else:
        keys.sort(key=str)
    return [value[key] for key in keys]


def graph_search_scenario_terms(data: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract a bounded deterministic lexical term set from a scenario snapshot.

    The traversal only reads authorized snapshot data, caps visited values, depth, and total
    characters, and never includes mapping keys or field names as match terms.
    """
    terms: list[str] = []
    seen: set[str] = set()
    remaining_chars = MAX_GRAPH_SEARCH_SCENARIO_TEXT_CHARS
    scanned_values = 0
    pending: list[tuple[Any, int]] = [(data, 0)]
    while (
        pending
        and scanned_values < MAX_GRAPH_SEARCH_SCENARIO_SCAN_VALUES
        and remaining_chars > 0
        and len(terms) < MAX_GRAPH_SEARCH_SCENARIO_TERMS
    ):
        value, depth = pending.pop()
        scanned_values += 1
        if isinstance(value, str):
            bounded = value[:remaining_chars]
            remaining_chars -= len(bounded)
            for token in graph_search_text_tokens(bounded):
                if token in _STOPWORDS or not any(char.isalpha() for char in token):
                    continue
                if token in seen:
                    continue
                seen.add(token)
                terms.append(token)
                if len(terms) >= MAX_GRAPH_SEARCH_SCENARIO_TERMS:
                    break
            continue
        if depth >= MAX_GRAPH_SEARCH_SCENARIO_SCAN_DEPTH:
            continue
        if isinstance(value, Mapping):
            children = _ordered_mapping_values(value, priority=depth == 0)
        elif isinstance(value, list | tuple):
            children = list(value)
        else:
            continue
        for child in reversed(children):
            pending.append((child, depth + 1))
    return tuple(terms)


def graph_search_subgraph_distances(
    root_uuid: str,
    edges: Iterable[tuple[str, str]],
    *,
    max_depth: int,
) -> dict[str, int]:
    """Return bounded BFS distances from an entity over already-authorized candidate edges."""
    if not root_uuid or max_depth < 0:
        return {}
    adjacency: dict[str, set[str]] = {}
    for source_uuid, target_uuid in edges:
        if not source_uuid or not target_uuid:
            continue
        adjacency.setdefault(source_uuid, set()).add(target_uuid)
        adjacency.setdefault(target_uuid, set()).add(source_uuid)
    distances = {root_uuid: 0}
    queue: deque[str] = deque([root_uuid])
    while queue:
        node = queue.popleft()
        distance = distances[node]
        if distance >= max_depth:
            continue
        for neighbor in sorted(adjacency.get(node, ())):
            if neighbor in distances:
                continue
            distances[neighbor] = distance + 1
            queue.append(neighbor)
    return distances


def _normalized_relation_text(
    *,
    fact: str,
    relation_name: str | None,
    evidence_texts: Iterable[str],
) -> str:
    parts: list[str] = []
    remaining = MAX_GRAPH_SEARCH_MATCH_TEXT_CHARS
    for value in (fact, relation_name or ''):
        if not isinstance(value, str) or not value or remaining <= 0:
            continue
        bounded = value[:remaining]
        parts.append(bounded)
        remaining -= len(bounded)
    for value in evidence_texts:
        if not isinstance(value, str) or not value or remaining <= 0:
            break
        bounded = value[:remaining]
        parts.append(bounded)
        remaining -= len(bounded)
    return normalize_graph_search_text('\n'.join(parts))


@dataclass(frozen=True, slots=True)
class GraphSearchFilters:
    """Exact, optional selectors applied only to evidence-authorized relations."""

    entity_uuid: str | None = None
    relation_type: str | None = None
    topic: str | None = None
    subgraph_root_uuid: str | None = None
    subgraph_depth: int | None = None
    scenario_active: bool = False
    scenario_terms: tuple[str, ...] = ()

    @property
    def subgraph_active(self) -> bool:
        return self.subgraph_root_uuid is not None

    @property
    def effective_subgraph_depth(self) -> int:
        if self.subgraph_depth is None:
            return 1
        return self.subgraph_depth

    @property
    def active_names(self) -> tuple[str, ...]:
        names: list[str] = []
        if self.entity_uuid is not None:
            names.append('entity_uuid')
        if self.relation_type is not None:
            names.append('relation_type')
        if self.topic is not None:
            names.append('topic')
        if self.subgraph_active:
            names.append('subgraph')
        if self.scenario_active:
            names.append('scenario')
        return tuple(names)

    @property
    def active(self) -> bool:
        return bool(self.active_names)

    def matches_basic(
        self,
        *,
        source_uuid: str,
        target_uuid: str,
        relation_name: str | None,
        fact: str = '',
        evidence_texts: Iterable[str] = (),
    ) -> bool:
        """Evaluate every selector except subgraph reachability."""
        if self.entity_uuid is not None and self.entity_uuid not in (source_uuid, target_uuid):
            return False
        if self.relation_type is not None and relation_name != self.relation_type:
            return False

        normalized_topic = (
            normalize_graph_search_text(self.topic) if self.topic is not None else None
        )
        if self.topic is not None and not normalized_topic:
            return False
        normalized_terms = (
            tuple(dict.fromkeys(self.scenario_terms)) if self.scenario_active else ()
        )
        if self.scenario_active and not normalized_terms:
            return False

        if normalized_topic is not None or self.scenario_active:
            normalized_text = _normalized_relation_text(
                fact=fact,
                relation_name=relation_name,
                evidence_texts=evidence_texts,
            )
            if normalized_topic is not None and normalized_topic not in normalized_text:
                return False
            if self.scenario_active:
                term_set = set(normalized_terms)
                if not any(
                    token in term_set for token in graph_search_text_tokens(normalized_text)
                ):
                    return False
        return True

    def matches_subgraph(self, *, subgraph_distance: int | None) -> bool:
        if not self.subgraph_active:
            return True
        if subgraph_distance is None or subgraph_distance < 0:
            return False
        return subgraph_distance < self.effective_subgraph_depth

    def matches(
        self,
        *,
        source_uuid: str,
        target_uuid: str,
        relation_name: str | None,
        fact: str = '',
        evidence_texts: Iterable[str] = (),
        subgraph_distance: int | None = None,
    ) -> bool:
        return self.matches_basic(
            source_uuid=source_uuid,
            target_uuid=target_uuid,
            relation_name=relation_name,
            fact=fact,
            evidence_texts=evidence_texts,
        ) and self.matches_subgraph(subgraph_distance=subgraph_distance)
