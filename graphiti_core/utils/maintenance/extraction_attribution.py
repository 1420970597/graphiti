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

from datetime import datetime
from typing import Any, Protocol

from graphiti_core.nodes import EpisodicNode


class _EdgeWithEpisodes(Protocol):
    episode_indices: list[int]

    @property
    def model_fields_set(self) -> set[str]: ...


def raw_episode_indices_are_valid(raw_edge: Any) -> bool:
    """Return False when a raw episode_indices value has untrusted JSON types.

    Pydantic may coerce booleans, floats, or numeric strings into integers, so
    the raw response is checked first. Only a list of real integers is accepted.
    A missing field stays valid here; model validation tracks whether the default
    was supplied.
    """
    if not isinstance(raw_edge, dict) or 'episode_indices' not in raw_edge:
        return True
    raw_indices = raw_edge['episode_indices']
    if not isinstance(raw_indices, list):
        return False
    return all(isinstance(index, int) and not isinstance(index, bool) for index in raw_indices)


def resolve_edge_episode_attribution(
    edge: _EdgeWithEpisodes,
    episodes: list[EpisodicNode],
) -> tuple[list[str], datetime | None] | None:
    """Return ordered, de-duplicated episode UUIDs and the first reference time.

    Only an omitted ``episode_indices`` field for a single-episode extraction
    defaults to ``[0]``. Omitted indices for multiple episodes, explicit empty
    lists, non-integer entries, out-of-range indices, and lists mixing valid and
    invalid indices all return ``None`` so callers drop the edge. The reference
    time is the ``valid_at`` of the first referenced episode.
    """
    if not episodes:
        return None

    if 'episode_indices' not in edge.model_fields_set:
        if len(episodes) != 1:
            return None
        indices: list[int] = [0]
    else:
        indices = edge.episode_indices

    if not isinstance(indices, list) or not indices:
        return None

    episode_uuids: list[str] = []
    seen_uuids: set[str] = set()
    reference_time: datetime | None = None
    for position, index in enumerate(indices):
        if isinstance(index, bool) or not isinstance(index, int):
            return None
        if not 0 <= index < len(episodes):
            return None
        episode = episodes[index]
        if position == 0:
            reference_time = episode.valid_at
        if episode.uuid not in seen_uuids:
            seen_uuids.add(episode.uuid)
            episode_uuids.append(episode.uuid)
    return episode_uuids, reference_time
