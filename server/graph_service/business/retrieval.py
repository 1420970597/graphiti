from __future__ import annotations

AUTHORIZATION_SEARCH_OVERFETCH_FACTOR = 4
MAX_AUTHORIZATION_SEARCH_CANDIDATES = 1_000


def authorization_search_candidate_limit(result_limit: int) -> int:
    """Expand ranked candidates before business-level provenance authorization."""
    return max(
        result_limit,
        min(
            result_limit * AUTHORIZATION_SEARCH_OVERFETCH_FACTOR,
            MAX_AUTHORIZATION_SEARCH_CANDIDATES,
        ),
    )


def authorization_search_candidate_limits(result_limit: int) -> tuple[int, ...]:
    """Return bounded retry limits for searches saturated by unauthorized candidates."""
    first_limit = authorization_search_candidate_limit(result_limit)
    limits = [first_limit]
    while limits[-1] < MAX_AUTHORIZATION_SEARCH_CANDIDATES:
        limits.append(min(limits[-1] * 2, MAX_AUTHORIZATION_SEARCH_CANDIDATES))
    return tuple(limits)
