from __future__ import annotations

import asyncio
import hashlib
import inspect
from types import SimpleNamespace
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

import pytest
from business_core.documents import CHUNKING_STRATEGY_VERSION

from graph_service.business import embedding as embedding_module
from graph_service.business import graph_router as graph_router_module
from graph_service.business import retrieval
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.embedding import OpenAICompatibleEmbedder
from graph_service.business.generation import GenerationService
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.jobs import JobCancelledError
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.repository import BusinessRepository
from graph_service.zep_graphiti import ZepGraphiti

GRAPH_SCOPE = 'test-graph'
QUERY = 'synthetic lookup query'


def vector(value: float) -> list[float]:
    return [float(value)] * embedding_module.EMBEDDING_DIM


def embedding_response(value: list[float]) -> SimpleNamespace:
    return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=list(value))])


def install_fake_provider(
    monkeypatch: pytest.MonkeyPatch,
    respond: Any = None,
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    clients: dict[tuple[str, str], Any] = {}

    async def create(**kwargs: Any) -> SimpleNamespace:
        call_number = len(calls)
        calls.append(kwargs)
        outcome = (
            embedding_response(vector(0.5)) if respond is None else respond(call_number, kwargs)
        )
        if inspect.isawaitable(outcome):
            outcome = await outcome
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def create_client(api_key: str, base_url: str) -> Any:
        cache_key = (api_key, base_url)
        client = clients.get(cache_key)
        if client is None:
            client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
            clients[cache_key] = client
        return client

    monkeypatch.setattr(embedding_module, '_create_openai_client', create_client)
    return calls


def make_embedder() -> OpenAICompatibleEmbedder:
    return OpenAICompatibleEmbedder(
        model_name='synthetic-model',
        api_key='synthetic-key',
        base_url='https://synthetic.invalid/v1',
    )


def make_document_and_episode(
    document_id: str,
    *,
    corpus_id: str = 'public-books',
    text: str = 'Verified synthetic source text',
) -> tuple[SimpleNamespace, SimpleNamespace]:
    chunk_id = f'{GRAPH_SCOPE}:{document_id}:0'
    file_sha256 = hashlib.sha256(f'file:{document_id}'.encode()).hexdigest()
    chunk_sha256 = hashlib.sha256(text.encode()).hexdigest()
    chunk = SimpleNamespace(
        chunk_id=chunk_id,
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=GRAPH_SCOPE,
        text=text,
        text_sha256=chunk_sha256,
        page_start=1,
        page_end=1,
        source_locators=(),
        parser_version='synthetic-parser-v1',
        enrichment_model_ids=(),
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )
    document = SimpleNamespace(
        document_id=document_id,
        group_id=GRAPH_SCOPE,
        corpus_id=corpus_id,
        title=f'Synthetic {document_id}',
        file_name=f'{document_id}.pdf',
        file_sha256=file_sha256,
        source_format='pdf',
        page_count=2,
        ingest_status='completed',
        author='',
        source_url='',
        authorization_note='',
        usage_note='',
        chunks=[chunk],
    )
    episode = SimpleNamespace(
        uuid=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk_id}')),
        group_id=GRAPH_SCOPE,
        content=text,
        episode_metadata={
            'document_id': document_id,
            'file_sha256': file_sha256,
            'chunk_id': chunk_id,
            'page_start': 1,
            'page_end': 1,
            'parser_version': 'synthetic-parser-v1',
            'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
            'enrichment_model_ids': [],
            'business_ingestion_status': 'completed',
        },
    )
    return document, episode


class FakeDocumentStore:
    def __init__(self, documents: dict[str, SimpleNamespace]) -> None:
        self.documents = documents
        self.get_calls: list[str] = []

    def get(self, document_id: str) -> SimpleNamespace | None:
        self.get_calls.append(document_id)
        return self.documents.get(document_id)


def save_supported_review(
    repository: BusinessRepository,
    *,
    edge: SimpleNamespace,
    episode: SimpleNamespace,
    document_store: FakeDocumentStore,
    status: str = 'supported',
) -> None:
    reference = verified_episode_reference(
        episode,
        document_store=document_store,
        graph_scope=GRAPH_SCOPE,
        allowed_corpus_ids={'public-books'},
    )
    assert reference is not None
    repository.save_graph_relation_review(
        graph_scope=GRAPH_SCOPE,
        edge_uuid=edge.uuid,
        status=status,
        reviewer='synthetic-reviewer',
        note='Reviewed synthetic relation evidence.',
        evidence_sha256=relation_evidence_hash(
            edge.fact,
            [reference],
            graph_scope=GRAPH_SCOPE,
            edge_uuid=edge.uuid,
            edge_name=edge.name,
            source_node_uuid=edge.source_node_uuid,
            target_node_uuid=edge.target_node_uuid,
        ),
    )


def make_principal(*, corpus_ids: set[str], graph_scopes: set[str]) -> BusinessPrincipal:
    return BusinessPrincipal(
        subject='synthetic-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids=corpus_ids,
        graph_scopes=graph_scopes,
    )


def make_edge(
    edge_uuid: str,
    episode: SimpleNamespace,
    *,
    fact: str = 'Synthetic relation fact',
) -> SimpleNamespace:
    return SimpleNamespace(
        uuid=edge_uuid,
        group_id=GRAPH_SCOPE,
        name='relates_to',
        fact=fact,
        source_node_uuid='node-source',
        target_node_uuid='node-target',
        episodes=[episode.uuid],
    )


class FakeGraphSearchGraphiti:
    def __init__(self, *, embedder: Any = None, responses: Any = None) -> None:
        self.embedder = embedder
        self.responses = responses
        self.search_calls: list[dict[str, Any]] = []
        self.episode_batches: list[list[str]] = []
        self.episodes: dict[str, SimpleNamespace] = {}
        self.nodes = SimpleNamespace(
            episode=SimpleNamespace(get_by_uuids=self.get_episodes),
            entity=SimpleNamespace(get_by_uuids=self.get_entities),
        )

    async def get_episodes(
        self,
        episode_ids: list[str],
        group_id: str | None = None,
        **kwargs: Any,
    ) -> list[SimpleNamespace]:
        self.episode_batches.append(list(episode_ids))
        return [
            self.episodes[episode_id]
            for episode_id in episode_ids
            if episode_id in self.episodes and self.episodes[episode_id].group_id == group_id
        ]

    async def get_entities(
        self,
        entity_ids: list[str],
        graph_scope: str | None = None,
    ) -> list[SimpleNamespace]:
        return []

    async def search(self, **kwargs: Any) -> SimpleNamespace:
        self.search_calls.append(kwargs)
        if self.responses is None:
            return SimpleNamespace(edges=[], nodes=[])
        edges, nodes = self.responses(kwargs, len(self.search_calls))
        return SimpleNamespace(edges=edges, nodes=nodes)


class StrictGraphSearchGraphiti:
    def __init__(self, embedder: Any = None) -> None:
        self.embedder = embedder
        self.search_calls = 0

    async def search(
        self,
        *,
        query: str,
        group_ids: list[str],
        scope: Any,
        limit: int,
    ) -> SimpleNamespace:
        self.search_calls += 1
        return SimpleNamespace(edges=[], nodes=[])


class FakeGenerationGraphiti:
    def __init__(self, *, embedder: Any = None, responses: Any = None) -> None:
        self.embedder = embedder
        self.responses = responses
        self.search_calls: list[dict[str, Any]] = []

    async def search(self, **kwargs: Any) -> SimpleNamespace:
        self.search_calls.append(kwargs)
        if self.responses is None:
            return SimpleNamespace(edges=[], episodes=[])
        return self.responses(kwargs, len(self.search_calls))


class StrictGenerationGraphiti:
    def __init__(self, embedder: Any = None) -> None:
        self.embedder = embedder
        self.search_calls = 0

    async def search(
        self,
        *,
        group_ids: list[str],
        query: str,
        scope: Any,
        limit: int,
    ) -> SimpleNamespace:
        self.search_calls += 1
        return SimpleNamespace(edges=[], episodes=[])


async def _unexpected_llm_call(prompt: str) -> str:
    raise AssertionError('LLM must not be called')


def make_generation_service(
    *,
    graphiti: Any,
    document_store: Any,
    repository: BusinessRepository,
    allowed_corpus_ids: set[str] | None = None,
    check_cancelled: Any = None,
) -> GenerationService:
    return GenerationService(
        business_repository=repository,
        sample_repository=SimpleNamespace(),  # type: ignore[arg-type]
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids=({'public-books'} if allowed_corpus_ids is None else allowed_corpus_ids),
        llm_call=_unexpected_llm_call,
        model_id='synthetic-model',
        check_cancelled=check_cancelled,
    )


@pytest.fixture(autouse=True)
def clear_query_vector_cache() -> Any:
    retrieval._clear_business_query_vector_cache()
    yield
    retrieval._clear_business_query_vector_cache()


@pytest.mark.asyncio
async def test_graph_search_reuses_query_vector_and_revalidates_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_provider(
        monkeypatch,
        lambda *_: embedding_response(vector(0.25)),
    )
    authorized_document, authorized_episode = make_document_and_episode('doc-authorized')
    restricted_document, restricted_episode = make_document_and_episode(
        'doc-restricted', corpus_id='restricted-books'
    )
    document_store = FakeDocumentStore(
        {
            'doc-authorized': authorized_document,
            'doc-restricted': restricted_document,
        }
    )
    restricted_edges = [
        make_edge(f'restricted-edge-{index}', restricted_episode) for index in range(4)
    ]
    authorized_edge = make_edge('authorized-edge', authorized_episode)

    def respond(kwargs: dict[str, Any], _call_number: int) -> tuple[list[Any], list[Any]]:
        if kwargs['limit'] == 4:
            return list(restricted_edges), []
        return [*restricted_edges, authorized_edge], []

    graphiti = FakeGraphSearchGraphiti(embedder=make_embedder(), responses=respond)
    graphiti.episodes = {
        restricted_episode.uuid: restricted_episode,
        authorized_episode.uuid: authorized_episode,
    }
    principal = make_principal(corpus_ids={'public-books'}, graph_scopes={GRAPH_SCOPE})
    repository = BusinessRepository(':memory:')
    try:
        first = await graph_router_module._search_verified_relations(
            graphiti=cast(Any, graphiti),
            document_store=cast(Any, document_store),
            repository=repository,
            principal=principal,
            graph_scope=GRAPH_SCOPE,
            query=QUERY,
            limit=1,
        )
        assert [relation.uuid for relation in first[2]] == ['authorized-edge']
        assert len(graphiti.search_calls) == 2
        assert graphiti.search_calls[0]['query_vector'] == vector(0.25)
        assert graphiti.search_calls[1]['query_vector'] is graphiti.search_calls[0]['query_vector']
        assert calls == [{'model': 'synthetic-model', 'input': [QUERY]}]

        document_store.get_calls.clear()
        authorized_document.ingest_status = 'revoked'
        second = await graph_router_module._search_verified_relations(
            graphiti=cast(Any, graphiti),
            document_store=cast(Any, document_store),
            repository=repository,
            principal=principal,
            graph_scope=GRAPH_SCOPE,
            query=QUERY,
            limit=1,
        )
        assert second[2] == []
        assert len(graphiti.search_calls) == 4
        assert all(call['query_vector'] == vector(0.25) for call in graphiti.search_calls[2:])
        assert len(calls) == 1
        assert 'doc-authorized' in document_store.get_calls
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_graph_search_query_vector_cache_uses_scope_and_allowed_corpora(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_provider(
        monkeypatch,
        lambda call_number, _kwargs: embedding_response(vector(float(call_number + 1))),
    )
    graphiti = FakeGraphSearchGraphiti(embedder=make_embedder())
    document_store = FakeDocumentStore({})
    books_principal = make_principal(
        corpus_ids={'public-books'},
        graph_scopes={GRAPH_SCOPE, 'other-graph'},
    )
    other_principal = make_principal(
        corpus_ids={'restricted-books'},
        graph_scopes={GRAPH_SCOPE, 'other-graph'},
    )
    repository = BusinessRepository(':memory:')
    try:
        for scope, principal in (
            (GRAPH_SCOPE, books_principal),
            ('other-graph', books_principal),
            (GRAPH_SCOPE, other_principal),
            (GRAPH_SCOPE, books_principal),
        ):
            await graph_router_module._search_verified_relations(
                graphiti=cast(Any, graphiti),
                document_store=cast(Any, document_store),
                repository=repository,
                principal=principal,
                graph_scope=scope,
                query=QUERY,
                limit=1,
            )
        assert len(calls) == 3
        assert [call['query_vector'] for call in graphiti.search_calls] == [
            vector(1.0),
            vector(2.0),
            vector(3.0),
            vector(1.0),
        ]
    finally:
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('embedder', [None, object()])
async def test_graph_search_omits_query_vector_when_unavailable(
    embedder: Any,
) -> None:
    graphiti = StrictGraphSearchGraphiti(embedder=embedder)
    document_store = FakeDocumentStore({})
    principal = make_principal(corpus_ids={'public-books'}, graph_scopes={GRAPH_SCOPE})
    repository = BusinessRepository(':memory:')
    try:
        result = await graph_router_module._search_verified_relations(
            graphiti=cast(Any, graphiti),
            document_store=cast(Any, document_store),
            repository=repository,
            principal=principal,
            graph_scope=GRAPH_SCOPE,
            query=QUERY,
            limit=1,
        )
        assert result[2] == []
        assert graphiti.search_calls == 1
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_retrieve_reuses_query_vector_and_revalidates_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_provider(
        monkeypatch,
        lambda *_: embedding_response(vector(0.75)),
    )
    authorized_document, authorized_episode = make_document_and_episode('book-authorized')
    restricted_document, restricted_episode = make_document_and_episode(
        'book-restricted', corpus_id='restricted-books'
    )
    document_store = FakeDocumentStore(
        {
            'book-authorized': authorized_document,
            'book-restricted': restricted_document,
        }
    )
    restricted_edges = [
        make_edge(f'restricted-edge-{index}', restricted_episode) for index in range(4)
    ]
    authorized_edge = make_edge('authorized-edge', authorized_episode)

    def respond(kwargs: dict[str, Any], _call_number: int) -> SimpleNamespace:
        if kwargs['limit'] == 4:
            return SimpleNamespace(
                edges=list(restricted_edges),
                episodes=[restricted_episode],
            )
        return SimpleNamespace(
            edges=[*restricted_edges, authorized_edge],
            episodes=[restricted_episode, authorized_episode],
        )

    graphiti = FakeGenerationGraphiti(embedder=make_embedder(), responses=respond)
    repository = BusinessRepository(':memory:')
    try:
        save_supported_review(
            repository,
            edge=authorized_edge,
            episode=authorized_episode,
            document_store=document_store,
        )
        service = make_generation_service(
            graphiti=graphiti,
            document_store=document_store,
            repository=repository,
        )
        first = await service._retrieve(GRAPH_SCOPE, QUERY, limit=1)
        assert {reference.source_id for reference in first} >= {
            'authorized-edge',
            authorized_episode.uuid,
        }
        assert len(graphiti.search_calls) == 2
        assert graphiti.search_calls[0]['query_vector'] == vector(0.75)
        assert graphiti.search_calls[1]['query_vector'] is graphiti.search_calls[0]['query_vector']
        assert calls == [{'model': 'synthetic-model', 'input': [QUERY]}]

        document_store.get_calls.clear()
        save_supported_review(
            repository,
            edge=authorized_edge,
            episode=authorized_episode,
            document_store=document_store,
            status='unsupported',
        )
        assert await service._retrieve(GRAPH_SCOPE, QUERY, limit=1) == []
        assert len(graphiti.search_calls) == 4

        save_supported_review(
            repository,
            edge=authorized_edge,
            episode=authorized_episode,
            document_store=document_store,
        )
        authorized_document.ingest_status = 'revoked'
        assert await service._retrieve(GRAPH_SCOPE, QUERY, limit=1) == []
        assert len(graphiti.search_calls) == 6
        assert all(call['query_vector'] == vector(0.75) for call in graphiti.search_calls[2:])
        assert len(calls) == 1
        assert 'book-authorized' in document_store.get_calls
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_retrieve_query_vector_cache_uses_scope_and_allowed_corpora(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_provider(
        monkeypatch,
        lambda call_number, _kwargs: embedding_response(vector(float(call_number + 1))),
    )
    graphiti = FakeGenerationGraphiti(embedder=make_embedder())
    document_store = FakeDocumentStore({})
    repository = BusinessRepository(':memory:')
    try:
        service = make_generation_service(
            graphiti=graphiti,
            document_store=document_store,
            repository=repository,
        )
        for scope in (GRAPH_SCOPE, GRAPH_SCOPE, 'other-graph'):
            await service._retrieve(scope, QUERY, limit=1)
        service.allowed_corpus_ids = {'restricted-books'}
        await service._retrieve(GRAPH_SCOPE, QUERY, limit=1)
        assert len(calls) == 3
        assert [call['query_vector'] for call in graphiti.search_calls] == [
            vector(1.0),
            vector(1.0),
            vector(2.0),
            vector(3.0),
        ]
    finally:
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('embedder', [None, object()])
async def test_generation_retrieve_and_candidates_omit_missing_query_vector(
    embedder: Any,
) -> None:
    graphiti = StrictGenerationGraphiti(embedder=embedder)
    document_store = FakeDocumentStore({})
    repository = BusinessRepository(':memory:')
    try:
        service = make_generation_service(
            graphiti=graphiti,
            document_store=document_store,
            repository=repository,
        )
        assert await service._retrieve(GRAPH_SCOPE, QUERY, limit=1) == []
        evidence, saturated = await service._retrieve_candidates(
            GRAPH_SCOPE, QUERY, limit=1, candidate_limit=4
        )
        assert evidence == []
        assert saturated is False
        assert graphiti.search_calls == 2
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_retrieve_candidates_accepts_optional_query_vector() -> None:
    graphiti = FakeGenerationGraphiti(embedder=object())
    document_store = FakeDocumentStore({})
    repository = BusinessRepository(':memory:')
    try:
        service = make_generation_service(
            graphiti=graphiti,
            document_store=document_store,
            repository=repository,
        )
        sentinel = vector(0.125)
        evidence, saturated = await service._retrieve_candidates(
            GRAPH_SCOPE,
            QUERY,
            limit=1,
            candidate_limit=4,
            query_vector=sentinel,
        )
        assert evidence == []
        assert saturated is False
        assert graphiti.search_calls[0]['query_vector'] == sentinel
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_retrieve_checks_cancellation_before_waiting_for_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def respond(_call_number: int, _kwargs: dict[str, Any]) -> SimpleNamespace:
        raise AssertionError('embedding must not be called when already cancelled')

    calls = install_fake_provider(monkeypatch, respond)
    graphiti = FakeGenerationGraphiti(embedder=make_embedder())
    document_store = FakeDocumentStore({})
    repository = BusinessRepository(':memory:')
    try:

        def check_cancelled() -> None:
            raise JobCancelledError('job cancellation requested')

        service = make_generation_service(
            graphiti=graphiti,
            document_store=document_store,
            repository=repository,
            check_cancelled=check_cancelled,
        )
        with pytest.raises(JobCancelledError, match='job cancellation requested'):
            await asyncio.wait_for(
                service._retrieve(GRAPH_SCOPE, QUERY, limit=1),
                timeout=1,
            )
        assert calls == []
        assert graphiti.search_calls == []
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_generation_retrieve_checks_cancellation_after_waiting_for_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def respond(_call_number: int, _kwargs: dict[str, Any]) -> SimpleNamespace:
        started.set()
        await release.wait()
        return embedding_response(vector(0.5))

    calls = install_fake_provider(monkeypatch, respond)
    graphiti = FakeGenerationGraphiti(embedder=make_embedder())
    document_store = FakeDocumentStore({})
    repository = BusinessRepository(':memory:')
    checks = 0

    def check_cancelled() -> None:
        nonlocal checks
        checks += 1
        if checks == 2:
            raise JobCancelledError('job cancellation requested')

    try:
        service = make_generation_service(
            graphiti=graphiti,
            document_store=document_store,
            repository=repository,
            check_cancelled=check_cancelled,
        )
        task = asyncio.create_task(service._retrieve(GRAPH_SCOPE, QUERY, limit=1))
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            assert checks == 1
            assert len(calls) == 1
            assert graphiti.search_calls == []
            release.set()
            with pytest.raises(JobCancelledError, match='job cancellation requested'):
                await asyncio.wait_for(task, timeout=1)
        finally:
            release.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert checks == 2
        assert graphiti.search_calls == []
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_new_zep_graphiti_instances_sharing_provider_client_hit_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = install_fake_provider(
        monkeypatch,
        lambda *_: embedding_response(vector(0.875)),
    )
    embedder_a = make_embedder()
    embedder_b = make_embedder()
    assert embedder_a.client is embedder_b.client
    graphiti_a: Any = object.__new__(ZepGraphiti)
    graphiti_a.embedder = embedder_a
    graphiti_b: Any = object.__new__(ZepGraphiti)
    graphiti_b.embedder = embedder_b

    first = await retrieval.business_query_vector(
        graphiti_a,
        GRAPH_SCOPE,
        QUERY,
        allowed_corpus_ids={'public-books'},
    )
    second = await retrieval.business_query_vector(
        graphiti_b,
        GRAPH_SCOPE,
        QUERY,
        allowed_corpus_ids={'public-books'},
    )

    assert first == vector(0.875)
    assert second == vector(0.875)
    assert len(calls) == 1
