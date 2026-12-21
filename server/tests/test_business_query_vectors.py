from __future__ import annotations

import asyncio
import inspect
import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest
from graphiti_core.embedder.client import EmbedderClient

from graph_service.business import embedding as embedding_module
from graph_service.business import retrieval
from graph_service.business.embedding import FastEmbedder, OpenAICompatibleEmbedder
from graph_service.business.retrieval import business_query_vector


def vector(position: float) -> list[float]:
    return [float(position)] * embedding_module.EMBEDDING_DIM


def embedding_response(embedding: Any) -> SimpleNamespace:
    return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=embedding)])


class FakeOpenAIClients:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        respond: Any,
    ) -> None:
        self.respond = respond
        self.calls: list[dict[str, Any]] = []
        self._clients: dict[tuple[str, str], Any] = {}
        monkeypatch.setattr(embedding_module, '_create_openai_client', self._create)

    def _create(self, api_key: str, base_url: str) -> Any:
        config_key = (api_key, base_url)
        client = self._clients.get(config_key)
        if client is not None:
            return client

        async def create(**kwargs: Any) -> Any:
            call_number = len(self.calls)
            self.calls.append(kwargs)
            result = self.respond(call_number, kwargs)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, BaseException):
                raise result
            return result

        client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        self._clients[config_key] = client
        return client


def make_embedder(
    *,
    model_name: str = 'synthetic-model',
    api_key: str = 'synthetic-key',
    base_url: str = 'https://synthetic.invalid/v1',
) -> OpenAICompatibleEmbedder:
    return OpenAICompatibleEmbedder(
        model_name=model_name,
        api_key=api_key,
        base_url=base_url,
    )


def graphiti_with(embedder: Any) -> SimpleNamespace:
    return SimpleNamespace(embedder=embedder)


def cached_entry_count() -> int:
    with retrieval._QUERY_VECTOR_CACHE_LOCK:
        return len(retrieval._QUERY_VECTOR_CACHE)


@pytest.fixture(autouse=True)
def clear_query_vector_cache() -> Any:
    retrieval._clear_business_query_vector_cache()
    yield
    retrieval._clear_business_query_vector_cache()


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    clock = [1_000.0]
    monkeypatch.setattr(retrieval, '_monotonic', lambda: clock[0])
    return clock


@pytest.mark.asyncio
async def test_business_query_vector_normalizes_query_and_returns_independent_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients = FakeOpenAIClients(monkeypatch, lambda *_: embedding_response(vector(1.25)))
    embedder = make_embedder()
    graphiti = graphiti_with(embedder)

    first = await business_query_vector(
        graphiti,
        'synthetic-scope',
        'first line\nsecond line',
        allowed_corpus_ids=None,
    )

    assert first == vector(1.25)
    assert clients.calls == [{'model': 'synthetic-model', 'input': ['first line second line']}]
    assert first is not None
    first[0] = 99.0

    second = await business_query_vector(
        graphiti,
        'synthetic-scope',
        'first line\nsecond line',
        allowed_corpus_ids=None,
    )
    normalized_equivalent = await business_query_vector(
        graphiti,
        'synthetic-scope',
        'first line second line',
        allowed_corpus_ids=None,
    )

    assert second == vector(1.25)
    assert normalized_equivalent == vector(1.25)
    assert len(clients.calls) == 1
    assert second is not None
    assert normalized_equivalent is not None
    second[0] = 42.0
    normalized_equivalent[0] = 43.0
    now = await business_query_vector(
        graphiti,
        'synthetic-scope',
        'first line\nsecond line',
        allowed_corpus_ids=None,
    )
    assert now == vector(1.25)
    assert len(clients.calls) == 1


@pytest.mark.asyncio
async def test_business_query_vector_caches_first_vector_until_fixed_expiration(
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: list[float],
) -> None:
    responses = [embedding_response(vector(1.0)), embedding_response(vector(2.0))]

    def respond(_call_number: int, _kwargs: dict[str, Any]) -> SimpleNamespace:
        if not responses:
            raise AssertionError('unexpected embedding request')
        return responses.pop(0)

    clients = FakeOpenAIClients(monkeypatch, respond)
    graphiti = graphiti_with(make_embedder())

    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 1

    fake_clock[0] += 100.0
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 1

    fake_clock[0] += 20.001
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert len(clients.calls) == 2
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert len(clients.calls) == 2


@pytest.mark.asyncio
async def test_business_query_vector_lru_bounds_and_evicts_least_recently_used(
    monkeypatch: pytest.MonkeyPatch,
    fake_clock: list[float],
) -> None:
    monkeypatch.setattr(retrieval, '_QUERY_VECTOR_CACHE_MAX_ENTRIES', 3)
    clients = FakeOpenAIClients(
        monkeypatch,
        lambda call_number, _kwargs: embedding_response(vector(float(call_number + 1))),
    )
    graphiti = graphiti_with(make_embedder())

    for query in ('query-one', 'query-two', 'query-three'):
        await business_query_vector(graphiti, 'scope-a', query, allowed_corpus_ids=None)
    assert len(clients.calls) == 3
    assert cached_entry_count() == 3

    assert await business_query_vector(
        graphiti, 'scope-a', 'query-one', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 3

    assert await business_query_vector(
        graphiti, 'scope-a', 'query-four', allowed_corpus_ids=None
    ) == vector(4.0)
    assert len(clients.calls) == 4
    assert cached_entry_count() == 3

    assert await business_query_vector(
        graphiti, 'scope-a', 'query-two', allowed_corpus_ids=None
    ) == vector(5.0)
    assert len(clients.calls) == 5
    assert cached_entry_count() == 3

    assert await business_query_vector(
        graphiti, 'scope-a', 'query-one', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 5


@pytest.mark.asyncio
async def test_business_query_vector_isolates_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(_call_number: int, kwargs: dict[str, Any]) -> SimpleNamespace:
        if kwargs['model'] == 'synthetic-model-a':
            return embedding_response(vector(1.0))
        if kwargs['model'] == 'synthetic-model-b':
            return embedding_response(vector(2.0))
        raise AssertionError('unexpected model')

    clients = FakeOpenAIClients(monkeypatch, respond)
    model_a = graphiti_with(make_embedder(model_name='synthetic-model-a'))
    model_b = graphiti_with(make_embedder(model_name='synthetic-model-b'))

    assert await business_query_vector(
        model_a, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert await business_query_vector(
        model_b, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert await business_query_vector(
        model_a, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert await business_query_vector(
        model_b, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert clients.calls == [
        {'model': 'synthetic-model-a', 'input': ['same query']},
        {'model': 'synthetic-model-b', 'input': ['same query']},
    ]


@pytest.mark.asyncio
async def test_business_query_vector_isolates_provider_clients_and_shares_cached_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients = FakeOpenAIClients(
        monkeypatch,
        lambda call_number, _kwargs: embedding_response(vector(float(call_number + 1))),
    )
    account_a = graphiti_with(
        make_embedder(
            api_key='synthetic-key-a',
            base_url='https://synthetic-a.invalid/v1',
        )
    )
    same_key_other_endpoint = graphiti_with(
        make_embedder(
            api_key='synthetic-key-a',
            base_url='https://synthetic-b.invalid/v1',
        )
    )
    other_key_same_endpoint = graphiti_with(
        make_embedder(
            api_key='synthetic-key-b',
            base_url='https://synthetic-a.invalid/v1',
        )
    )

    assert await business_query_vector(
        account_a, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert await business_query_vector(
        same_key_other_endpoint, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert await business_query_vector(
        other_key_same_endpoint, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(3.0)
    assert len(clients.calls) == 3

    same_config_again = graphiti_with(
        make_embedder(
            api_key='synthetic-key-a',
            base_url='https://synthetic-a.invalid/v1',
        )
    )
    assert await business_query_vector(
        same_config_again, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 3


@pytest.mark.asyncio
async def test_business_query_vector_isolates_graph_scope_and_authorized_corpora(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clients = FakeOpenAIClients(
        monkeypatch,
        lambda call_number, _kwargs: embedding_response(vector(float(call_number + 1))),
    )
    graphiti = graphiti_with(make_embedder())

    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=set()
    ) == vector(2.0)
    assert await business_query_vector(
        graphiti, 'scope-b', 'same query', allowed_corpus_ids=None
    ) == vector(3.0)
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids={'corpus-a'}
    ) == vector(4.0)
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids={'corpus-b'}
    ) == vector(5.0)
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids={'corpus-a', 'corpus-b'}
    ) == vector(6.0)
    assert len(clients.calls) == 6

    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids={'corpus-b', 'corpus-a'}
    ) == vector(6.0)
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids={'corpus-a'}
    ) == vector(4.0)
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 6


@pytest.mark.asyncio
async def test_business_query_vector_isolates_embedding_dimension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(call_number: int, _kwargs: dict[str, Any]) -> SimpleNamespace:
        return embedding_response([float(call_number + 1)] * embedding_module.EMBEDDING_DIM)

    clients = FakeOpenAIClients(monkeypatch, respond)
    graphiti = graphiti_with(make_embedder())

    monkeypatch.setattr(embedding_module, 'EMBEDDING_DIM', 4)
    assert (
        await business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
        == [1.0] * 4
    )
    monkeypatch.setattr(embedding_module, 'EMBEDDING_DIM', 8)
    assert (
        await business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
        == [2.0] * 8
    )
    assert (
        await business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
        == [2.0] * 8
    )
    monkeypatch.setattr(embedding_module, 'EMBEDDING_DIM', 4)
    assert (
        await business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
        == [1.0] * 4
    )
    assert len(clients.calls) == 2


@pytest.mark.asyncio
async def test_business_query_vector_keeps_first_concurrent_valid_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def respond(call_number: int, _kwargs: dict[str, Any]) -> SimpleNamespace:
        started[call_number].set()
        await release[call_number].wait()
        return embedding_response(vector(1.0 if call_number == 0 else 2.0))

    clients = FakeOpenAIClients(monkeypatch, respond)
    graphiti = graphiti_with(make_embedder())
    tasks: list[asyncio.Task[list[float] | None]] = []
    try:
        tasks.append(
            asyncio.create_task(
                business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
            )
        )
        await asyncio.wait_for(started[0].wait(), timeout=1)
        tasks.append(
            asyncio.create_task(
                business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
            )
        )
        await asyncio.wait_for(started[1].wait(), timeout=1)
        assert len(clients.calls) == 2

        release[0].set()
        assert await asyncio.wait_for(tasks[0], timeout=1) == vector(1.0)
        release[1].set()
        assert await asyncio.wait_for(tasks[1], timeout=1) == vector(1.0)
    finally:
        for event in release:
            event.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 2


@pytest.mark.asyncio
async def test_business_query_vector_cancelled_request_is_not_cached_and_retry_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def respond(call_number: int, _kwargs: dict[str, Any]) -> SimpleNamespace:
        if call_number == 0:
            started.set()
            await release.wait()
            return embedding_response(vector(1.0))
        return embedding_response(vector(2.0))

    clients = FakeOpenAIClients(monkeypatch, respond)
    graphiti = graphiti_with(make_embedder())
    cancelled_task = asyncio.create_task(
        business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=1)
        cancelled_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_task
    finally:
        release.set()
        if not cancelled_task.done():
            cancelled_task.cancel()
        await asyncio.gather(cancelled_task, return_exceptions=True)

    assert cached_entry_count() == 0
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert len(clients.calls) == 2
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert len(clients.calls) == 2


@pytest.mark.asyncio
async def test_business_query_vector_failed_request_retries_without_caching_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcomes: list[Any] = [
        RuntimeError('synthetic provider failure'),
        embedding_response(vector(1.0)),
    ]

    def respond(_call_number: int, _kwargs: dict[str, Any]) -> Any:
        if not outcomes:
            raise AssertionError('unexpected embedding request')
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    clients = FakeOpenAIClients(monkeypatch, respond)
    graphiti = graphiti_with(make_embedder())

    with pytest.raises(RuntimeError, match='synthetic provider failure'):
        await business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
    assert cached_entry_count() == 0

    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 2
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 2


@pytest.mark.asyncio
async def test_business_query_vector_failed_completion_does_not_override_concurrent_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = [asyncio.Event(), asyncio.Event()]
    release = [asyncio.Event(), asyncio.Event()]

    async def respond(call_number: int, _kwargs: dict[str, Any]) -> Any:
        started[call_number].set()
        await release[call_number].wait()
        if call_number == 0:
            raise RuntimeError('synthetic concurrent failure')
        return embedding_response(vector(2.0))

    clients = FakeOpenAIClients(monkeypatch, respond)
    graphiti = graphiti_with(make_embedder())
    tasks: list[asyncio.Task[list[float] | None]] = []
    try:
        tasks.append(
            asyncio.create_task(
                business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
            )
        )
        await asyncio.wait_for(started[0].wait(), timeout=1)
        tasks.append(
            asyncio.create_task(
                business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
            )
        )
        await asyncio.wait_for(started[1].wait(), timeout=1)

        release[0].set()
        with pytest.raises(RuntimeError, match='synthetic concurrent failure'):
            await asyncio.wait_for(tasks[0], timeout=1)
        release[1].set()
        assert await asyncio.wait_for(tasks[1], timeout=1) == vector(2.0)
    finally:
        for event in release:
            event.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(2.0)
    assert len(clients.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('invalid_kind', 'message'),
    [
        ('dimension', 'expected EMBEDDING_DIM='),
        ('nonfinite', 'non-finite component'),
        ('container', 'invalid vector at position 0'),
    ],
)
async def test_business_query_vector_does_not_cache_invalid_provider_data(
    monkeypatch: pytest.MonkeyPatch,
    invalid_kind: str,
    message: str,
) -> None:
    if invalid_kind == 'dimension':
        invalid_embedding: Any = [0.1, 0.2]
    elif invalid_kind == 'nonfinite':
        bad = vector(0.25)
        bad[0] = float('nan')
        invalid_embedding = bad
    else:
        invalid_embedding = 'not-a-vector'

    responses: list[Any] = [
        embedding_response(invalid_embedding),
        embedding_response(vector(1.0)),
    ]

    def respond(_call_number: int, _kwargs: dict[str, Any]) -> SimpleNamespace:
        if not responses:
            raise AssertionError('unexpected embedding request')
        return responses.pop(0)

    clients = FakeOpenAIClients(monkeypatch, respond)
    graphiti = graphiti_with(make_embedder())

    with pytest.raises(ValueError, match=message):
        await business_query_vector(graphiti, 'scope-a', 'same query', allowed_corpus_ids=None)
    assert cached_entry_count() == 0

    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 2
    assert await business_query_vector(
        graphiti, 'scope-a', 'same query', allowed_corpus_ids=None
    ) == vector(1.0)
    assert len(clients.calls) == 2


@pytest.mark.asyncio
async def test_business_query_vector_skips_non_applicable_paths_and_blank_queries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OtherEmbedder(EmbedderClient):
        async def create(self, input_data: Any) -> list[float]:
            raise AssertionError('non-applicable embedder must not be called')

        async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
            raise AssertionError('non-applicable embedder must not be called')

    other_embedder = OtherEmbedder()
    fast_embedder = cast(Any, object.__new__(FastEmbedder))
    fast_embedder.create = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError('FastEmbedder must not be called')
    )

    for graphiti in (
        SimpleNamespace(embedder=None),
        SimpleNamespace(),
        graphiti_with(other_embedder),
        graphiti_with(fast_embedder),
    ):
        assert (
            await business_query_vector(graphiti, 'scope-a', 'valid query', allowed_corpus_ids=None)
            is None
        )

    clients = FakeOpenAIClients(
        monkeypatch,
        lambda *_: (_ for _ in ()).throw(AssertionError('blank query must not call provider')),
    )
    graphiti = graphiti_with(make_embedder())
    for blank_query in ('', '   ', '\n\t', ' \n '):
        assert (
            await business_query_vector(graphiti, 'scope-a', blank_query, allowed_corpus_ids=None)
            is None
        )
    assert clients.calls == []
    assert cached_entry_count() == 0


@pytest.mark.asyncio
async def test_business_query_vector_cache_excludes_raw_query_permissions_and_credentials(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw_query = 'synthetic-private-question-token-7f3a'
    corpus_id = 'synthetic-restricted-corpus-4d2e'
    api_key = 'synthetic-secret-key-91bc'
    base_url = 'https://synthetic-secret-endpoint.invalid/v1'
    clients = FakeOpenAIClients(monkeypatch, lambda *_: embedding_response(vector(1.0)))
    embedder = make_embedder(api_key=api_key, base_url=base_url)
    graphiti = graphiti_with(embedder)

    with caplog.at_level(logging.DEBUG):
        result = await business_query_vector(
            graphiti,
            'synthetic-scope',
            f'{raw_query}\ncontinued',
            allowed_corpus_ids={corpus_id},
        )

    assert result == vector(1.0)
    assert len(clients.calls) == 1
    with retrieval._QUERY_VECTOR_CACHE_LOCK:
        serialized_cache = repr(retrieval._QUERY_VECTOR_CACHE)
    for secret in (raw_query, 'continued', corpus_id, api_key, base_url):
        assert secret not in serialized_cache
        assert secret not in caplog.text
