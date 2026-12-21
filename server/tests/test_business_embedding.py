from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder.client import EMBEDDING_DIM
from graphiti_core.nodes import EntityNode

from graph_service.business.embedding import FastEmbedder, OpenAICompatibleEmbedder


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


class FakeFastVector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class FakeFastEmbedModel:
    def __init__(self, vectors=None):
        self.vectors = vectors or {}
        self.calls = []

    def embed(self, texts, batch_size=64):
        self.calls.append((list(texts), batch_size))
        return [FakeFastVector(list(self.vectors.get(text, [0.25, 0.5]))) for text in texts]


def make_fast_embedder(monkeypatch, model=None):
    model = model or FakeFastEmbedModel()
    monkeypatch.setattr('graph_service.business.embedding._load_model', lambda *_: model)
    embedder = FastEmbedder(
        model_name='synthetic-fastembed-model',
        cache_dir='/tmp/unused-fastembed-cache',
    )
    return embedder, model


def fastembed_vector(values):
    return values + [0.0] * (EMBEDDING_DIM - len(values))


@pytest.mark.asyncio
async def test_fast_embedder_create_accepts_single_text_list(monkeypatch):
    embedder, model = make_fast_embedder(
        monkeypatch,
        FakeFastEmbedModel({'source excerpt': [0.5, 0.25]}),
    )

    vector = await embedder.create(['source excerpt'])

    assert vector == fastembed_vector([0.5, 0.25])
    assert model.calls == [(['source excerpt'], 64)]


@pytest.mark.asyncio
async def test_fast_embedder_create_routes_single_text_inputs_through_create_batch(monkeypatch):
    embedder, _ = make_fast_embedder(monkeypatch)
    calls = []

    async def fake_create_batch(texts):
        calls.append(texts)
        return [[0.125] * EMBEDDING_DIM]

    monkeypatch.setattr(embedder, 'create_batch', fake_create_batch)

    assert await embedder.create('source excerpt') == [0.125] * EMBEDDING_DIM
    assert await embedder.create(['source excerpt']) == [0.125] * EMBEDDING_DIM
    assert calls == [['source excerpt'], ['source excerpt']]


@pytest.mark.asyncio
async def test_fast_embedder_create_supports_graphiti_entity_node_embedding(monkeypatch):
    embedder, model = make_fast_embedder(
        monkeypatch,
        FakeFastEmbedModel({'Synthetic Entity Name': [0.5, 0.75]}),
    )
    node = EntityNode(name='Synthetic\nEntity Name', group_id='synthetic-scope')

    embedding = await node.generate_name_embedding(embedder)

    assert embedding == fastembed_vector([0.5, 0.75])
    assert node.name_embedding == fastembed_vector([0.5, 0.75])
    assert model.calls == [(['Synthetic Entity Name'], 64)]


@pytest.mark.asyncio
async def test_fast_embedder_create_supports_graphiti_entity_edge_embedding(monkeypatch):
    embedder, model = make_fast_embedder(
        monkeypatch,
        FakeFastEmbedModel({'Synthetic relation fact': [0.75, 0.5]}),
    )
    edge = EntityEdge(
        name='RELATES_TO',
        fact='Synthetic\nrelation fact',
        group_id='synthetic-scope',
        source_node_uuid='synthetic-source-node',
        target_node_uuid='synthetic-target-node',
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    embedding = await edge.generate_embedding(embedder)

    assert embedding == fastembed_vector([0.75, 0.5])
    assert edge.fact_embedding == fastembed_vector([0.75, 0.5])
    assert model.calls == [(['Synthetic relation fact'], 64)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('input_data', 'error'),
    [
        ([], ValueError),
        (['first source excerpt', 'second source excerpt'], ValueError),
        ([101, 102], TypeError),
        ([[101, 102], [201, 202]], TypeError),
        ([101], TypeError),
        (['source excerpt', 101], TypeError),
        ((101, 102), TypeError),
    ],
)
async def test_fast_embedder_create_rejects_empty_multiple_and_token_inputs(
    monkeypatch, input_data, error
):
    embedder, model = make_fast_embedder(monkeypatch)

    with pytest.raises(error):
        await embedder.create(input_data)

    assert model.calls == []
