from __future__ import annotations

import hashlib
import json
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from graph_service.business import embedding as embedding_module

AUTHORIZATION_SEARCH_OVERFETCH_FACTOR = 4
MAX_AUTHORIZATION_SEARCH_CANDIDATES = 1_000

_QUERY_VECTOR_CACHE_MAX_ENTRIES = 64
_QUERY_VECTOR_CACHE_TTL_SECONDS = 120.0

_QueryVectorCacheKey = tuple[int, str, int, str, bytes | None, bytes]


@dataclass(frozen=True, slots=True)
class _QueryVectorCacheEntry:
    vector: tuple[float, ...]
    stored_at: float
    client_ref: Callable[[], Any | None]


_QUERY_VECTOR_CACHE: OrderedDict[_QueryVectorCacheKey, _QueryVectorCacheEntry] = OrderedDict()
_QUERY_VECTOR_CACHE_LOCK = threading.Lock()


def _monotonic() -> float:
    return time.monotonic()


def _clear_business_query_vector_cache() -> None:
    with _QUERY_VECTOR_CACHE_LOCK:
        _QUERY_VECTOR_CACHE.clear()


def _corpus_digest(allowed_corpus_ids: set[str] | None) -> bytes | None:
    if allowed_corpus_ids is None:
        return None
    canonical = json.dumps(
        sorted(set(allowed_corpus_ids)),
        ensure_ascii=False,
        separators=(',', ':'),
    ).encode('utf-8')
    return hashlib.sha256(canonical).digest()


def _client_reference(client: Any) -> Callable[[], Any | None]:
    try:
        return weakref.ref(client)
    except TypeError:
        return lambda: client


def _query_vector_cache_key(
    *,
    client: Any,
    model_name: str,
    dimension: int,
    graph_scope: str,
    allowed_corpus_ids: set[str] | None,
    normalized_query: str,
) -> _QueryVectorCacheKey:
    return (
        id(client),
        model_name,
        dimension,
        graph_scope,
        _corpus_digest(allowed_corpus_ids),
        hashlib.sha256(normalized_query.encode('utf-8')).digest(),
    )


def _purge_stale_query_vectors_locked(now: float) -> None:
    stale_keys = [
        key
        for key, entry in _QUERY_VECTOR_CACHE.items()
        if entry.client_ref() is None or now - entry.stored_at >= _QUERY_VECTOR_CACHE_TTL_SECONDS
    ]
    for key in stale_keys:
        _QUERY_VECTOR_CACHE.pop(key, None)


def _get_cached_query_vector(
    key: _QueryVectorCacheKey,
    *,
    client: Any,
) -> tuple[float, ...] | None:
    now = _monotonic()
    with _QUERY_VECTOR_CACHE_LOCK:
        entry = _QUERY_VECTOR_CACHE.get(key)
        if entry is None:
            return None
        if (
            entry.client_ref() is not client
            or now - entry.stored_at >= _QUERY_VECTOR_CACHE_TTL_SECONDS
        ):
            _QUERY_VECTOR_CACHE.pop(key, None)
            return None
        _QUERY_VECTOR_CACHE.move_to_end(key)
        return entry.vector


def _store_cached_query_vector(
    key: _QueryVectorCacheKey,
    *,
    client: Any,
    vector: list[float],
) -> tuple[float, ...]:
    now = _monotonic()
    with _QUERY_VECTOR_CACHE_LOCK:
        _purge_stale_query_vectors_locked(now)
        existing = _QUERY_VECTOR_CACHE.get(key)
        if existing is not None:
            if existing.client_ref() is client:
                _QUERY_VECTOR_CACHE.move_to_end(key)
                return existing.vector
            _QUERY_VECTOR_CACHE.pop(key, None)
        stored_vector = tuple(vector)
        _QUERY_VECTOR_CACHE[key] = _QueryVectorCacheEntry(
            vector=stored_vector,
            stored_at=now,
            client_ref=_client_reference(client),
        )
        _QUERY_VECTOR_CACHE.move_to_end(key)
        while len(_QUERY_VECTOR_CACHE) > _QUERY_VECTOR_CACHE_MAX_ENTRIES:
            _QUERY_VECTOR_CACHE.popitem(last=False)
        return stored_vector


async def business_query_vector(
    graphiti: Any,
    graph_scope: str,
    query: str,
    *,
    allowed_corpus_ids: set[str] | None,
) -> list[float] | None:
    """Return a cached, validated query vector for configured OpenAI-compatible embeddings."""
    embedder = getattr(graphiti, 'embedder', None)
    if type(embedder) is not embedding_module.OpenAICompatibleEmbedder:
        return None
    if not isinstance(query, str) or not isinstance(graph_scope, str):
        return None
    normalized_query = query.replace('\n', ' ')
    if not normalized_query.strip():
        return None
    client = getattr(embedder, 'client', None)
    model_name = getattr(embedder, 'model_name', None)
    if client is None or not isinstance(model_name, str):
        return None

    dimension = embedding_module.EMBEDDING_DIM
    key = _query_vector_cache_key(
        client=client,
        model_name=model_name,
        dimension=dimension,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed_corpus_ids,
        normalized_query=normalized_query,
    )
    cached = _get_cached_query_vector(key, client=client)
    if cached is not None:
        return list(cached)

    raw_vector = await embedder.create(input_data=[normalized_query])
    validated_vectors = embedding_module.OpenAICompatibleEmbedder._validate_vectors([raw_vector], 1)
    validated_vector = validated_vectors[0]

    current_dimension = embedding_module.EMBEDDING_DIM
    if current_dimension != dimension:
        key = _query_vector_cache_key(
            client=client,
            model_name=model_name,
            dimension=current_dimension,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
            normalized_query=normalized_query,
        )
    stored = _store_cached_query_vector(key, client=client, vector=validated_vector)
    return list(stored)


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
