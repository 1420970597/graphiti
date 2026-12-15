from __future__ import annotations

import asyncio
from collections.abc import Iterable
from functools import lru_cache
from typing import Any, cast

from openai import AsyncOpenAI

from graphiti_core.embedder.client import EMBEDDING_DIM, EmbedderClient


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
        if not isinstance(input_data, str):
            raise TypeError('FastEmbedder accepts text input only')
        vectors = await self.create_batch([input_data])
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
            expected_count = 1
        else:
            embedding_input = [list(cast(Iterable[int], item)) for item in normalized]
            expected_count = len(embedding_input)
        response = await self.client.embeddings.create(model=self.model_name, input=embedding_input)
        vectors = [item.embedding for item in response.data]
        self._validate_vectors(vectors, expected_count)
        return vectors[0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        if not input_data_list:
            return []
        response = await self.client.embeddings.create(
            model=self.model_name,
            input=input_data_list,
        )
        vectors = [item.embedding for item in response.data]
        self._validate_vectors(vectors, len(input_data_list))
        return vectors

    @staticmethod
    def _validate_vectors(vectors: list[list[float]], expected_count: int) -> None:
        if len(vectors) != expected_count:
            raise ValueError(
                f'embedding endpoint returned {len(vectors)} vectors for {expected_count} inputs'
            )
        dimensions = {len(vector) for vector in vectors}
        if dimensions != {EMBEDDING_DIM}:
            raise ValueError(
                f'embedding endpoint returned dimensions {sorted(dimensions)}, '
                f'expected EMBEDDING_DIM={EMBEDDING_DIM}'
            )
