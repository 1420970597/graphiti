from __future__ import annotations

AUTHORIZATION_SEARCH_OVERFETCH_FACTOR = 4
MAX_AUTHORIZATION_SEARCH_CANDIDATES = 100


def authorization_search_candidate_limit(result_limit: int) -> int:
    """Expand ranked candidates before business-level provenance authorization."""
    return max(
        result_limit,
        min(
            result_limit * AUTHORIZATION_SEARCH_OVERFETCH_FACTOR,
            MAX_AUTHORIZATION_SEARCH_CANDIDATES,
        ),
    )
