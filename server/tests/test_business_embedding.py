from types import SimpleNamespace

import pytest
from graphiti_core.embedder.client import EMBEDDING_DIM

from graph_service.business.embedding import OpenAICompatibleEmbedder


class FakeEmbeddings:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


@pytest.fixture
def embedder(monkeypatch):
    embeddings = FakeEmbeddings(
        SimpleNamespace(
            data=[
                SimpleNamespace(embedding=[0.25] * EMBEDDING_DIM),
                SimpleNamespace(embedding=[0.5] * EMBEDDING_DIM),
            ]
        )
    )
    client = SimpleNamespace(embeddings=embeddings)
    monkeypatch.setattr('graph_service.business.embedding._create_openai_client', lambda *_: client)
    return OpenAICompatibleEmbedder(
        model_name='configured-embedding-model',
        api_key='test-embedding-key',
        base_url='https://embedding.example/v1',
    ), embeddings


@pytest.mark.asyncio
async def test_openai_compatible_embedder_uses_configured_model_and_checks_vector_size(embedder):
    value, client = embedder

    vectors = await value.create_batch(['first source excerpt', 'second source excerpt'])

    assert client.calls == [
        {
            'model': 'configured-embedding-model',
            'input': ['first source excerpt', 'second source excerpt'],
        }
    ]
    assert vectors == [[0.25] * EMBEDDING_DIM, [0.5] * EMBEDDING_DIM]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_wrong_vector_dimension(monkeypatch):
    response = SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2])])
    client = SimpleNamespace(embeddings=FakeEmbeddings(response))
    monkeypatch.setattr('graph_service.business.embedding._create_openai_client', lambda *_: client)

    embedder = OpenAICompatibleEmbedder(
        model_name='configured-embedding-model', api_key='test-key', base_url='https://example/v1'
    )

    with pytest.raises(ValueError, match=f'expected EMBEDDING_DIM={EMBEDDING_DIM}'):
        await embedder.create('source excerpt')


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_response_count_mismatch(monkeypatch):
    response = SimpleNamespace(data=[])
    client = SimpleNamespace(embeddings=FakeEmbeddings(response))
    monkeypatch.setattr('graph_service.business.embedding._create_openai_client', lambda *_: client)

    embedder = OpenAICompatibleEmbedder(
        model_name='configured-embedding-model', api_key='test-key', base_url='https://example/v1'
    )

    with pytest.raises(ValueError, match='returned 0 vectors for 1 inputs'):
        await embedder.create('source excerpt')
