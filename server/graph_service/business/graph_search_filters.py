from __future__ import annotations

from dataclasses import dataclass

MAX_GRAPH_SEARCH_FILTER_LENGTH = 500


@dataclass(frozen=True, slots=True)
class GraphSearchFilters:
    """Exact, optional selectors applied only to evidence-authorized relations."""

    entity_uuid: str | None = None
    relation_type: str | None = None

    @property
    def active(self) -> bool:
        return self.entity_uuid is not None or self.relation_type is not None

    def matches(
        self,
        *,
        source_uuid: str,
        target_uuid: str,
        relation_name: str | None,
    ) -> bool:
        if self.entity_uuid is not None and self.entity_uuid not in (source_uuid, target_uuid):
            return False
        if self.relation_type is not None and relation_name != self.relation_type:
            return False
        return True
