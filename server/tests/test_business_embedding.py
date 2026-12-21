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


def make_embedder(monkeypatch, data):
    embeddings = FakeEmbeddings(SimpleNamespace(data=data))
    client = SimpleNamespace(embeddings=embeddings)
    monkeypatch.setattr('graph_service.business.embedding._create_openai_client', lambda *_: client)
    embedder = OpenAICompatibleEmbedder(
        model_name='configured-embedding-model',
        api_key='test-embedding-key',
        base_url='https://embedding.example/v1',
    )
    return embedder, embeddings


class ScriptedEmbeddings:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError('unexpected embedding request')
        return self.responses.pop(0)


def make_scripted_embedder(monkeypatch, responses):
    embeddings = ScriptedEmbeddings(responses)
    client = SimpleNamespace(embeddings=embeddings)
    monkeypatch.setattr('graph_service.business.embedding._create_openai_client', lambda *_: client)
    embedder = OpenAICompatibleEmbedder(
        model_name='configured-embedding-model',
        api_key='test-embedding-key',
        base_url='https://embedding.example/v1',
    )
    return embedder, embeddings


def embedding_vector(position):
    return [float(position)] * EMBEDDING_DIM


def indexed_response(entries):
    return SimpleNamespace(
        data=[SimpleNamespace(index=index, embedding=embedding) for index, embedding in entries]
    )


@pytest.mark.asyncio
async def test_openai_compatible_embedder_aligns_out_of_order_indexed_batch(monkeypatch):
    first = [0.25] * EMBEDDING_DIM
    second = [0.5] * EMBEDDING_DIM
    embedder, _ = make_embedder(
        monkeypatch,
        [
            SimpleNamespace(index=1, embedding=second),
            SimpleNamespace(index=0, embedding=first),
        ],
    )

    vectors = await embedder.create_batch(['first source excerpt', 'second source excerpt'])

    assert vectors == [first, second]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_aligns_out_of_order_token_arrays(monkeypatch):
    first = [0.125] * EMBEDDING_DIM
    second = [0.75] * EMBEDDING_DIM
    embedder, client = make_embedder(
        monkeypatch,
        [
            SimpleNamespace(index=1, embedding=second),
            SimpleNamespace(index=0, embedding=first),
        ],
    )

    vector = await embedder.create([[101, 102], [201, 202]])

    assert client.calls == [
        {
            'model': 'configured-embedding-model',
            'input': [[101, 102], [201, 202]],
        }
    ]
    assert vector == first


@pytest.mark.asyncio
async def test_openai_compatible_embedder_accepts_single_token_array(monkeypatch):
    expected = [0.375] * EMBEDDING_DIM
    embedder, client = make_embedder(
        monkeypatch,
        [SimpleNamespace(index=0, embedding=expected)],
    )

    vector = await embedder.create([11, 22, 33])

    assert client.calls == [
        {
            'model': 'configured-embedding-model',
            'input': [11, 22, 33],
        }
    ]
    assert vector == expected


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_duplicate_indices(monkeypatch):
    embedder, _ = make_embedder(
        monkeypatch,
        [
            SimpleNamespace(index=0, embedding=[0.25] * EMBEDDING_DIM),
            SimpleNamespace(index=0, embedding=[0.5] * EMBEDDING_DIM),
        ],
    )

    with pytest.raises(ValueError, match='duplicate index'):
        await embedder.create_batch(['first source excerpt', 'second source excerpt'])


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_partially_indexed_response(monkeypatch):
    embedder, _ = make_embedder(
        monkeypatch,
        [
            SimpleNamespace(index=0, embedding=[0.25] * EMBEDDING_DIM),
            SimpleNamespace(embedding=[0.5] * EMBEDDING_DIM),
        ],
    )

    with pytest.raises(ValueError, match='partially indexed'):
        await embedder.create_batch(['first source excerpt', 'second source excerpt'])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('index', 'message'),
    [
        (True, 'invalid index'),
        (False, 'invalid index'),
        ('0', 'invalid index'),
        (0.0, 'invalid index'),
        (None, 'invalid index'),
        (-1, 'out-of-range index'),
        (1, 'out-of-range index'),
    ],
)
async def test_openai_compatible_embedder_rejects_invalid_index(monkeypatch, index, message):
    embedder, _ = make_embedder(
        monkeypatch,
        [SimpleNamespace(index=index, embedding=[0.25] * EMBEDDING_DIM)],
    )

    with pytest.raises(ValueError, match=message):
        await embedder.create('source excerpt')


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_out_of_range_batch_index(monkeypatch):
    embedder, _ = make_embedder(
        monkeypatch,
        [
            SimpleNamespace(index=0, embedding=[0.25] * EMBEDDING_DIM),
            SimpleNamespace(index=2, embedding=[0.5] * EMBEDDING_DIM),
        ],
    )

    with pytest.raises(ValueError, match='out-of-range index 2 for 2 inputs'):
        await embedder.create_batch(['first source excerpt', 'second source excerpt'])


@pytest.mark.asyncio
@pytest.mark.parametrize('component', [float('nan'), float('inf'), float('-inf')])
async def test_openai_compatible_embedder_rejects_nonfinite_components(monkeypatch, component):
    embedding = [0.25] * EMBEDDING_DIM
    embedding[0] = component
    embedder, _ = make_embedder(
        monkeypatch,
        [SimpleNamespace(index=0, embedding=embedding)],
    )

    with pytest.raises(ValueError, match='non-finite component'):
        await embedder.create_batch(['source excerpt'])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('component', 'message'),
    [
        (None, 'non-numeric component'),
        ('not-a-number', 'invalid component'),
        ('0.25', 'invalid component'),
        (b'0.25', 'invalid component'),
        (True, 'invalid component'),
        (object(), 'non-numeric component'),
    ],
)
async def test_openai_compatible_embedder_rejects_non_numeric_components(
    monkeypatch, component, message
):
    embedding = [0.25] * EMBEDDING_DIM
    embedding[0] = component
    embedder, _ = make_embedder(
        monkeypatch,
        [SimpleNamespace(index=0, embedding=embedding)],
    )

    with pytest.raises(ValueError, match=message):
        await embedder.create_batch(['source excerpt'])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'embedding',
    [
        'x' * EMBEDDING_DIM,
        {'value': 0.25},
        0.25,
    ],
)
async def test_openai_compatible_embedder_rejects_invalid_vector_containers(monkeypatch, embedding):
    embedder, _ = make_embedder(
        monkeypatch,
        [SimpleNamespace(index=0, embedding=embedding)],
    )

    with pytest.raises(ValueError, match='invalid vector at position 0'):
        await embedder.create_batch(['source excerpt'])


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_nonfinite_token_array_embedding(monkeypatch):
    embedding = [0.25] * EMBEDDING_DIM
    embedding[-1] = float('inf')
    embedder, _ = make_embedder(
        monkeypatch,
        [SimpleNamespace(index=0, embedding=embedding)],
    )

    with pytest.raises(ValueError, match='non-finite component'):
        await embedder.create([11, 22, 33])


@pytest.mark.asyncio
async def test_openai_compatible_embedder_sends_eight_text_batch_once(monkeypatch):
    texts = [f'source excerpt {index}' for index in range(8)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [indexed_response([(index, embedding_vector(index)) for index in range(8)])],
    )

    vectors = await embedder.create_batch(texts)

    assert client.calls == [{'model': 'configured-embedding-model', 'input': texts}]
    assert vectors == [embedding_vector(index) for index in range(8)]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_splits_nine_texts_into_ordered_batches(monkeypatch):
    texts = [f'source excerpt {index}' for index in range(9)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in range(8)]),
            indexed_response([(0, embedding_vector(8))]),
        ],
    )

    vectors = await embedder.create_batch(texts)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': texts[:8]},
        {'model': 'configured-embedding-model', 'input': texts[8:]},
    ]
    assert vectors == [embedding_vector(index) for index in range(9)]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_splits_seventeen_texts_and_merges_in_order(monkeypatch):
    texts = [f'source excerpt {index}' for index in range(17)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in range(8)]),
            indexed_response(
                [(index, embedding_vector(8 + index)) for index in reversed(range(8))]
            ),
            indexed_response([(0, embedding_vector(16))]),
        ],
    )

    vectors = await embedder.create_batch(texts)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': texts[:8]},
        {'model': 'configured-embedding-model', 'input': texts[8:16]},
        {'model': 'configured-embedding-model', 'input': texts[16:]},
    ]
    assert vectors == [embedding_vector(index) for index in range(17)]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_aligns_out_of_order_final_text_batch(monkeypatch):
    texts = [f'source excerpt {index}' for index in range(10)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in range(8)]),
            indexed_response(
                [
                    (1, embedding_vector(9)),
                    (0, embedding_vector(8)),
                ]
            ),
        ],
    )

    vectors = await embedder.create_batch(texts)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': texts[:8]},
        {'model': 'configured-embedding-model', 'input': texts[8:]},
    ]
    assert vectors == [embedding_vector(index) for index in range(10)]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_duplicate_index_in_later_text_batch(monkeypatch):
    texts = [f'source excerpt {index}' for index in range(10)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in range(8)]),
            indexed_response([(0, embedding_vector(8)), (0, embedding_vector(9))]),
        ],
    )

    with pytest.raises(ValueError, match='duplicate index 0'):
        await embedder.create_batch(texts)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': texts[:8]},
        {'model': 'configured-embedding-model', 'input': texts[8:]},
    ]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_wrong_dimension_in_later_text_batch(monkeypatch):
    texts = [f'source excerpt {index}' for index in range(10)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in range(8)]),
            indexed_response([(0, embedding_vector(8)), (1, [0.1, 0.2])]),
        ],
    )

    with pytest.raises(ValueError, match=f'expected EMBEDDING_DIM={EMBEDDING_DIM}'):
        await embedder.create_batch(texts)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': texts[:8]},
        {'model': 'configured-embedding-model', 'input': texts[8:]},
    ]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_sends_eight_token_groups_once(monkeypatch):
    groups = [[index, index + 100] for index in range(8)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [indexed_response([(index, embedding_vector(index)) for index in range(8)])],
    )

    vector = await embedder.create(groups)

    assert client.calls == [{'model': 'configured-embedding-model', 'input': groups}]
    assert vector == embedding_vector(0)


@pytest.mark.asyncio
async def test_openai_compatible_embedder_splits_nine_token_groups_into_ordered_batches(
    monkeypatch,
):
    groups = [[index, index + 100] for index in range(9)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in reversed(range(8))]),
            indexed_response([(0, embedding_vector(8))]),
        ],
    )

    vector = await embedder.create(groups)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': groups[:8]},
        {'model': 'configured-embedding-model', 'input': groups[8:]},
    ]
    assert vector == embedding_vector(0)


@pytest.mark.asyncio
async def test_openai_compatible_embedder_splits_seventeen_token_groups_and_merges_in_order(
    monkeypatch,
):
    groups = [[index, index + 100] for index in range(17)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in reversed(range(8))]),
            indexed_response([(index, embedding_vector(8 + index)) for index in range(8)]),
            indexed_response([(0, embedding_vector(16))]),
        ],
    )

    vector = await embedder.create(groups)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': groups[:8]},
        {'model': 'configured-embedding-model', 'input': groups[8:16]},
        {'model': 'configured-embedding-model', 'input': groups[16:]},
    ]
    assert vector == embedding_vector(0)


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_duplicate_index_in_later_token_batch(monkeypatch):
    groups = [[index, index + 100] for index in range(10)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in range(8)]),
            indexed_response([(0, embedding_vector(8)), (0, embedding_vector(9))]),
        ],
    )

    with pytest.raises(ValueError, match='duplicate index 0'):
        await embedder.create(groups)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': groups[:8]},
        {'model': 'configured-embedding-model', 'input': groups[8:]},
    ]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_rejects_wrong_dimension_in_later_token_batch(
    monkeypatch,
):
    groups = [[index, index + 100] for index in range(10)]
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [
            indexed_response([(index, embedding_vector(index)) for index in range(8)]),
            indexed_response([(0, embedding_vector(8)), (1, [0.1, 0.2])]),
        ],
    )

    with pytest.raises(ValueError, match=f'expected EMBEDDING_DIM={EMBEDDING_DIM}'):
        await embedder.create(groups)

    assert client.calls == [
        {'model': 'configured-embedding-model', 'input': groups[:8]},
        {'model': 'configured-embedding-model', 'input': groups[8:]},
    ]


@pytest.mark.asyncio
async def test_openai_compatible_embedder_does_not_split_single_token_sequence(monkeypatch):
    tokens = list(range(1, 18))
    embedder, client = make_scripted_embedder(
        monkeypatch,
        [indexed_response([(0, embedding_vector(0))])],
    )

    vector = await embedder.create(tokens)

    assert client.calls == [{'model': 'configured-embedding-model', 'input': tokens}]
    assert vector == embedding_vector(0)
