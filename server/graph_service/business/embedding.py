from __future__ import annotations

import asyncio
import math
from collections.abc import Iterable, Mapping
from functools import lru_cache
from numbers import Integral
from typing import Any, cast

from graphiti_core.embedder.client import EMBEDDING_DIM, EmbedderClient
from openai import AsyncOpenAI

_MISSING_INDEX = object()
_OPENAI_EMBEDDING_BATCH_SIZE = 8


@lru_cache(maxsize=2)
def _load_model(model_name: str, cache_dir: str) -> Any:
    from fastembed import TextEmbedding

    supported = {model['model']: model for model in TextEmbedding.list_supported_models()}
    model = supported.get(model_name)
    if model is None:
        raise ValueError(f'unsupported FastEmbed model: {model_name}')
    if model['dim'] > EMBEDDING_DIM:
        raise ValueError(
            f'{model_name} produces {model["dim"]}-dimensional vectors, '
            f'which exceeds EMBEDDING_DIM={EMBEDDING_DIM}'
        )
    return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


def _embed(model: Any, texts: list[str]) -> list[list[float]]:
    vectors = [vector.tolist() for vector in model.embed(texts, batch_size=64)]
    return [vector + [0.0] * (EMBEDDING_DIM - len(vector)) for vector in vectors]


class FastEmbedder(EmbedderClient):
    """Local CPU text embeddings for Graphiti entity and relation matching."""

    def __init__(self, model_name: str, cache_dir: str) -> None:
        self.model = _load_model(model_name, cache_dir)

    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
        if isinstance(input_data, str):
            texts = [input_data]
        elif isinstance(input_data, list) and all(isinstance(item, str) for item in input_data):
            if len(input_data) != 1:
                raise ValueError('FastEmbedder requires exactly one text input')
            texts = cast(list[str], input_data)
        else:
            raise TypeError('FastEmbedder accepts text input only')
        vectors = await self.create_batch(texts)
        return vectors[0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        if not input_data_list:
            return []
        return await asyncio.to_thread(_embed, self.model, input_data_list)


@lru_cache(maxsize=2)
def _create_openai_client(api_key: str, base_url: str) -> AsyncOpenAI:
    return AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=60, max_retries=2)


class OpenAICompatibleEmbedder(EmbedderClient):
    """Use a configured OpenAI-compatible embedding endpoint with dimension checks."""

    def __init__(self, *, model_name: str, api_key: str, base_url: str) -> None:
        self.model_name = model_name
        self.client = _create_openai_client(api_key, base_url)

    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
        if isinstance(input_data, str):
            vectors = await self.create_batch([input_data])
            return vectors[0]
        if isinstance(input_data, list) and all(isinstance(item, str) for item in input_data):
            if not input_data:
                raise ValueError('embedding input must not be empty')
            vectors = await self.create_batch(cast(list[str], input_data))
            return vectors[0]

        normalized = list(input_data)
        if not normalized:
            raise ValueError('embedding input must not be empty')
        if all(isinstance(item, int) for item in normalized):
            embedding_input = cast(list[int], normalized)
            vectors = await self._request_vectors(embedding_input, 1)
            return vectors[0]

        token_groups = [list(cast(Iterable[int], item)) for item in normalized]
        vectors: list[list[float]] = []
        for start in range(0, len(token_groups), _OPENAI_EMBEDDING_BATCH_SIZE):
            batch = token_groups[start : start + _OPENAI_EMBEDDING_BATCH_SIZE]
            vectors.extend(await self._request_vectors(batch, len(batch)))
        return vectors[0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        if not input_data_list:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(input_data_list), _OPENAI_EMBEDDING_BATCH_SIZE):
            batch = input_data_list[start : start + _OPENAI_EMBEDDING_BATCH_SIZE]
            vectors.extend(await self._request_vectors(batch, len(batch)))
        return vectors

    async def _request_vectors(
        self, embedding_input: Any, expected_count: int
    ) -> list[list[float]]:
        response = await self.client.embeddings.create(
            model=self.model_name,
            input=embedding_input,
        )
        return self._response_vectors(response.data, expected_count)

    @classmethod
    def _response_vectors(
        cls, response_data: Iterable[Any], expected_count: int
    ) -> list[list[float]]:
        items = list(response_data)
        if len(items) != expected_count:
            raise ValueError(
                f'embedding endpoint returned {len(items)} vectors for {expected_count} inputs'
            )
        vectors = [getattr(item, 'embedding', None) for item in items]
        if any(vector is None for vector in vectors):
            raise ValueError('embedding endpoint returned an item without an embedding vector')

        indices = [getattr(item, 'index', _MISSING_INDEX) for item in items]
        if all(index is _MISSING_INDEX for index in indices):
            ordered_vectors = vectors
        elif any(index is _MISSING_INDEX for index in indices):
            raise ValueError('embedding endpoint returned a partially indexed response')
        else:
            ordered_vectors = [None] * expected_count
            seen: set[int] = set()
            for position, (index, vector) in enumerate(zip(indices, vectors, strict=True)):
                if isinstance(index, bool) or not isinstance(index, Integral):
                    raise ValueError(
                        f'embedding endpoint returned invalid index {index!r} '
                        f'at response position {position}'
                    )
                aligned_index = int(index)
                if aligned_index < 0 or aligned_index >= expected_count:
                    raise ValueError(
                        f'embedding endpoint returned out-of-range index {aligned_index} '
                        f'for {expected_count} inputs'
                    )
                if aligned_index in seen:
                    raise ValueError(f'embedding endpoint returned duplicate index {aligned_index}')
                seen.add(aligned_index)
                ordered_vectors[aligned_index] = vector
            missing = [index for index in range(expected_count) if index not in seen]
            if missing:
                raise ValueError(f'embedding endpoint returned partial indices, missing {missing}')

        return cls._validate_vectors(ordered_vectors, expected_count)

    @staticmethod
    def _validate_vectors(vectors: list[Any], expected_count: int) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise ValueError(
                f'embedding endpoint returned {len(vectors)} vectors for {expected_count} inputs'
            )
        normalized: list[list[Any]] = []
        for position, vector in enumerate(vectors):
            if isinstance(vector, str | bytes | bytearray | Mapping) or not isinstance(
                vector, Iterable
            ):
                raise ValueError(
                    f'embedding endpoint returned an invalid vector at position {position}'
                )
            normalized.append(list(vector))

        dimensions = {len(vector) for vector in normalized}
        if dimensions != {EMBEDDING_DIM}:
            raise ValueError(
                f'embedding endpoint returned dimensions {sorted(dimensions)}, '
                f'expected EMBEDDING_DIM={EMBEDDING_DIM}'
            )

        validated: list[list[float]] = []
        for position, vector in enumerate(normalized):
            components: list[float] = []
            for component in vector:
                if isinstance(component, bool | str | bytes | bytearray):
                    raise ValueError(
                        f'embedding endpoint returned an invalid component at position {position}'
                    )
                try:
                    value = float(component)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f'embedding endpoint returned a non-numeric component at position {position}'
                    ) from exc
                if not math.isfinite(value):
                    raise ValueError(
                        f'embedding endpoint returned a non-finite component at position {position}'
                    )
                components.append(value)
            validated.append(components)
        return validated
