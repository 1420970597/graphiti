from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import openai
import pytest
from business_core.documents import DocumentChunk, PageContent, SourceLocator
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.llm_client import openai_generic_client as openai_generic_client_module
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.errors import (
    EmptyResponseError,
    RateLimitError,
    RefusalError,
)
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.prompts.extract_nodes_and_edges import CombinedExtraction
from graphiti_core.prompts.models import Message
from tenacity import wait_none

from graph_service import zep_graphiti
from graph_service.business import jobs as jobs_module
from graph_service.business import worker as worker_module
from graph_service.business.document_store import (
    DocumentStore,
    StoredDocument,
)
from graph_service.business.documents_router import ingestion_http_exception
from graph_service.business.graph_ingestion import _with_ingestion_phase
from graph_service.business.ingestion_diagnostics import (
    _DIAGNOSTIC_CATALOG,
    INGEST_GRAPH_STATE_AMBIGUOUS,
    INGEST_MODEL_RATE_LIMITED,
    INGEST_MODEL_RESPONSE_INVALID,
    INGEST_MODEL_RESPONSE_NOT_JSON,
    INGEST_MODEL_UNAVAILABLE,
    INGEST_PROVENANCE_CONFLICT,
    PHASE_GRAPH_INGESTION,
    GraphIngestionConflictError,
    GraphIngestionStateAmbiguousError,
    classify_ingestion_failure,
    make_ingestion_diagnostic,
    retry_after_headers,
)
from graph_service.business.ingestion_work import IngestionWorkError
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

START = datetime(2100, 1, 1, tzinfo=UTC)
PROVIDER_SECRET = 'synthetic-provider-secret'
RAW_MODEL_MARKER = 'RAW_MODEL_RESPONSE_MARKER'
USER_TEXT_MARKER = 'SYNTHETIC_USER_DOCUMENT_TEXT'
URL_MARKER = 'https://secret.example.invalid/private'
SECTION_MARKER = 'SYNTHETIC_SECTION_HEADING'


class _SyntheticCompletions:
    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0

    async def create(self, **_kwargs: Any) -> Any:
        self.calls += 1
        message = SimpleNamespace(content=self.content, refusal=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason='stop')],
        )


class _SyntheticChatClient:
    def __init__(self, content: str) -> None:
        self.completions = _SyntheticCompletions(content)
        self.chat = SimpleNamespace(completions=self.completions)


class _SyntheticExtractionModel:
    """A local model double returning a scripted chat-completions response."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def extract(self, source_text: str) -> CombinedExtraction:
        response_text = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        client = OpenAIGenericClient(
            config=LLMConfig(api_key=PROVIDER_SECRET, model='synthetic-model'),
            client=_SyntheticChatClient(response_text),
            structured_output_mode='json_object',
        )
        messages = [
            Message(role='system', content='Extract synthetic entities and facts.'),
            Message(role='user', content=source_text),
        ]
        response = await client.generate_response(
            messages,
            response_model=CombinedExtraction,
            model='synthetic-model',
        )
        return CombinedExtraction.model_validate(response)


class _SyntheticEpisodeStore:
    def __init__(self) -> None:
        self.episodes: dict[str, Any] = {}

    async def get_by_uuid(self, episode_uuid: str, _group_id: str) -> Any:
        episode = self.episodes.get(episode_uuid)
        if episode is None:
            raise NodeNotFoundError(episode_uuid)
        return episode.model_copy(deep=True)

    async def save(self, episode: Any) -> None:
        self.episodes[episode.uuid] = episode.model_copy(deep=True)


class _SyntheticGraph:
    def __init__(
        self,
        *,
        responses: list[str] | None = None,
        failures: list[Exception] | None = None,
    ) -> None:
        self.episode_store = _SyntheticEpisodeStore()
        self.nodes = SimpleNamespace(episode=self.episode_store)
        self.clients = None
        self.driver = SimpleNamespace(execute_query=self._execute_query)
        self.model = _SyntheticExtractionModel(
            responses or ['{"extracted_entities": [], "edges": []}']
        )
        self.failures = list(failures or [])
        self.close_calls = 0

    async def _execute_query(self, *_args: Any, **_kwargs: Any) -> tuple[list[Any], None, None]:
        return [], None, None

    async def retrieve_episodes(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    async def add_episode(self, *, uuid: str, **_kwargs: Any) -> Any:
        if self.failures:
            raise self.failures.pop(0)
        episode = await self.episode_store.get_by_uuid(uuid, '')
        await self.model.extract(episode.content)
        return SimpleNamespace(episode=episode, nodes=[], edges=[])

    async def close(self) -> None:
        self.close_calls += 1


def _settings(tmp_path: Path | None = None) -> SimpleNamespace:
    root = tmp_path if tmp_path is not None else Path('/unused')
    return SimpleNamespace(
        openai_api_key=PROVIDER_SECRET,
        openai_base_url='https://synthetic.invalid/v1',
        model_name='synthetic-model',
        embedding_model_id='synthetic-embedding',
        embedding_api_key=PROVIDER_SECRET,
        embedding_base_url='https://embedding.invalid/v1',
        graphiti_embedding_model='synthetic-local-embedding',
        graphiti_embedding_cache_path=str(root / 'models'),
        db_backend='neo4j',
        business_database_path=str(root / 'business.db'),
        business_graph_ingestion_state_path=None,
        business_graph_ingestion_window=1,
        neo4j_uri='bolt://neo4j.invalid:7687',
        neo4j_user='neo4j',
        neo4j_password=PROVIDER_SECRET,
        falkordb_host=None,
        falkordb_port=None,
        falkordb_database=None,
        business_worker_concurrency=1,
    )


def _chat_completion_payload(content: str) -> dict[str, Any]:
    return {
        'id': 'chatcmpl-synthetic',
        'object': 'chat.completion',
        'created': 0,
        'model': 'synthetic-model',
        'choices': [
            {
                'index': 0,
                'message': {'role': 'assistant', 'content': content},
                'finish_reason': 'stop',
            }
        ],
        'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2},
    }


def _install_synthetic_sdk(monkeypatch: pytest.MonkeyPatch, handler: Any) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    def create_sdk_client(**_kwargs: Any) -> openai.AsyncOpenAI:
        return openai.AsyncOpenAI(
            api_key='synthetic-key',
            base_url='https://synthetic.invalid/v1',
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
            max_retries=0,
        )

    monkeypatch.setattr(openai_generic_client_module, 'AsyncOpenAI', create_sdk_client)
    return requests


def _disable_retry_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    retrying = OpenAIGenericClient._generate_response_with_retry.retry  # type: ignore[attr-defined]

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(retrying, 'wait', wait_none())
    monkeypatch.setattr(retrying, 'sleep', no_sleep)


async def _close_runtime(runtime: Any) -> None:
    close = getattr(getattr(runtime.client, 'client', None), 'close', None)
    if callable(close):
        await cast(Awaitable[Any], close())


def _create_production_runtime() -> Any:
    return zep_graphiti._create_llm_runtime(cast(Any, _settings()))


class _RuntimeBackedGraph(_SyntheticGraph):
    def __init__(self, *, llm_runtime: Any, **_kwargs: Any) -> None:
        super().__init__()
        self.runtime = llm_runtime

    async def add_episode(self, *, uuid: str, **_kwargs: Any) -> Any:
        episode = await self.episode_store.get_by_uuid(uuid, '')
        await self.runtime.client.generate_response(
            [
                Message(role='system', content='Extract synthetic entities and facts.'),
                Message(role='user', content=episode.content),
            ],
            response_model=CombinedExtraction,
            model='synthetic-model',
        )
        return SimpleNamespace(episode=episode, nodes=[], edges=[])


def _install_production_graphiti_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> list[_RuntimeBackedGraph]:
    created: list[_RuntimeBackedGraph] = []

    def create_graph(**kwargs: Any) -> _RuntimeBackedGraph:
        graph = _RuntimeBackedGraph(**kwargs)
        created.append(graph)
        return graph

    monkeypatch.setattr(zep_graphiti, 'OpenAICompatibleEmbedder', lambda **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, 'OpenAIRerankerClient', lambda **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, 'Neo4jDriver', lambda **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, 'ZepGraphiti', create_graph)
    return created


def _document(document_id: str = 'document-1') -> StoredDocument:
    texts = [f'{USER_TEXT_MARKER} page one.', f'{USER_TEXT_MARKER} page two.']
    chunks = [
        DocumentChunk(
            chunk_id=f'synthetic:{document_id}:{index}',
            document_id=document_id,
            corpus_id='synthetic-corpus',
            group_id='synthetic-graph',
            text=text,
            page_start=index + 1,
            page_end=index + 1,
            section_path=(SECTION_MARKER,),
            source_locators=(
                SourceLocator(
                    kind='pdf_page',
                    page_start=index + 1,
                    page_end=index + 1,
                ),
            ),
            sequence=index,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            parser_version='synthetic-parser-v1',
        )
        for index, text in enumerate(texts)
    ]
    return StoredDocument(
        document_id=document_id,
        corpus_id='synthetic-corpus',
        group_id='synthetic-graph',
        storage_key=f'documents/{document_id}.pdf',
        file_name=f'{document_id}.pdf',
        title='Synthetic document',
        source_url=URL_MARKER,
        file_sha256=hashlib.sha256(document_id.encode()).hexdigest(),
        parser_version='synthetic-parser-v1',
        status='parsed',
        page_count=2,
        pages=[
            PageContent(document_id=document_id, page_number=index + 1, text=text)
            for index, text in enumerate(texts)
        ],
        chunks=chunks,
    )


def _ingest_payload(document_id: str = 'document-1') -> dict[str, object]:
    return {
        'document_id': document_id,
        'corpus_id': 'synthetic-corpus',
        'graph_scope': 'synthetic-graph',
        'allow_unresolved_pages': False,
    }


@pytest.mark.asyncio
async def test_deterministic_invalid_model_structure_fails_once_with_sanitized_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = str(tmp_path / 'business.db')
    store = DocumentStore(database, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    document = _document()
    store.save(document)
    graph = _SyntheticGraph(
        responses=[
            '{"extracted_entities": [], "edges": []}',
            json.dumps(
                {
                    'extracted_entities': [
                        {
                            'name': RAW_MODEL_MARKER,
                            'entity_type_id': RAW_MODEL_MARKER,
                        }
                    ],
                    'edges': [],
                }
            ),
        ]
    )
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    current_time = [START]

    def advance_now() -> datetime:
        return current_time[0]

    monkeypatch.setattr(jobs_module, '_utc_now', advance_now)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(),
        worker_id='diagnostic-worker',
    )
    job = queue.enqueue('document_ingest', _ingest_payload(), max_attempts=3, now=START)
    try:
        assert await worker.run_once() is True

        failed = queue.get(job.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.max_attempts == 3
        assert failed.error is not None
        assert '[INGEST_MODEL_RESPONSE_INVALID]' in failed.error
        assert 'stage=validation' in failed.error
        assert 'retryable=no' in failed.error
        assert 'document=document-1' in failed.error
        assert 'chunk=synthetic:document-1:1' in failed.error
        assert 'pages=2-2' in failed.error
        assert 'Guidance:' in failed.error
        for forbidden in (
            RAW_MODEL_MARKER,
            USER_TEXT_MARKER,
            URL_MARKER,
            SECTION_MARKER,
            PROVIDER_SECRET,
        ):
            assert forbidden not in failed.error

        events = queue.list_events(job.job_id)
        event_types = [event.event_type for event in events]
        assert 'retry_scheduled' not in event_types
        assert event_types[-1] == 'failed'
        failed_event = events[-1]
        assert failed_event.detail is not None
        assert failed_event.detail['error_code'] == INGEST_MODEL_RESPONSE_INVALID
        assert failed_event.detail['failure_stage'] == 'validation'
        assert failed_event.detail['retryable'] is False
        assert failed_event.detail['document_id'] == 'document-1'
        assert failed_event.detail['chunk_id'] == 'synthetic:document-1:1'
        assert failed_event.detail['page_start'] == 2
        assert failed_event.detail['page_end'] == 2
        assert failed_event.detail['guidance']
        failure_progress = next(
            event
            for event in events
            if event.event_type == 'progress'
            and event.detail
            and event.detail.get('chunk_status') == 'failed'
        )
        assert failure_progress.stage == 'ingestion_chunk_failed'
        assert failure_progress.detail is not None
        assert failure_progress.detail['failure_type'] == 'ValidationError'
        assert failure_progress.detail['error_code'] == INGEST_MODEL_RESPONSE_INVALID
        assert failure_progress.detail['failure_stage'] == 'validation'
        assert failure_progress.detail['retryable'] is False
        assert 'section_path' not in failure_progress.detail
        serialized_detail = json.dumps(failure_progress.detail)
        for forbidden in (
            RAW_MODEL_MARKER,
            USER_TEXT_MARKER,
            URL_MARKER,
            SECTION_MARKER,
            PROVIDER_SECRET,
        ):
            assert forbidden not in serialized_detail

        stored = store.get(document.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_diagnostic is not None
        assert stored.ingest_diagnostic.code == INGEST_MODEL_RESPONSE_INVALID
        assert stored.ingest_diagnostic.stage == 'validation'
        assert stored.ingest_diagnostic.retryable is False
        assert stored.ingest_diagnostic.document_id == 'document-1'
        assert stored.ingest_diagnostic.chunk_id == 'synthetic:document-1:1'
        assert stored.ingest_diagnostic.page_start == 2
        assert stored.ingest_diagnostic.page_end == 2
        assert stored.ingest_error == stored.ingest_diagnostic.public_message()
        assert stored.ingest_error is not None
        for forbidden in (
            RAW_MODEL_MARKER,
            USER_TEXT_MARKER,
            URL_MARKER,
            SECTION_MARKER,
            PROVIDER_SECRET,
        ):
            assert forbidden not in stored.ingest_error
            assert forbidden not in stored.ingest_diagnostic.summary
            assert forbidden not in stored.ingest_diagnostic.guidance
        summary = store.list_summaries()[0]
        assert summary['ingest_diagnostic']['code'] == INGEST_MODEL_RESPONSE_INVALID
        assert failed.domain_reconciled is True
    finally:
        store.close()
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_transient_provider_failure_keeps_bounded_retry_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = str(tmp_path / 'business.db')
    store = DocumentStore(database, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    document = _document('document-transient')
    store.save(document)
    request = httpx.Request('POST', URL_MARKER)
    transient = httpx.HTTPStatusError(
        f'provider response contained {RAW_MODEL_MARKER} at {URL_MARKER}',
        request=request,
        response=httpx.Response(503, request=request),
    )
    graph = _SyntheticGraph(failures=[transient])
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(jobs_module, '_utc_now', lambda: START)
    original_fail = queue.fail

    def retry_immediately(job_id, lease_token, error, **kwargs):
        kwargs['retry_delay_seconds'] = 0
        return original_fail(job_id, lease_token, error, **kwargs)

    monkeypatch.setattr(queue, 'fail', retry_immediately)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(),
        worker_id='transient-worker',
    )
    job = queue.enqueue(
        'document_ingest',
        _ingest_payload('document-transient'),
        max_attempts=3,
        now=START,
    )
    try:
        assert await worker.run_once() is True
        retrying = queue.get(job.job_id)
        assert retrying.status is JobStatus.RETRY_WAIT
        assert retrying.attempt == 1
        assert retrying.error is not None
        assert f'[{INGEST_MODEL_UNAVAILABLE}]' in retrying.error
        assert 'stage=extraction' in retrying.error
        assert 'retryable=yes' in retrying.error
        for forbidden in (RAW_MODEL_MARKER, URL_MARKER, PROVIDER_SECRET):
            assert forbidden not in retrying.error
        retry_event = next(
            event
            for event in queue.list_events(job.job_id)
            if event.event_type == 'retry_scheduled'
        )
        assert retry_event.detail is not None
        assert retry_event.detail['error_code'] == INGEST_MODEL_UNAVAILABLE
        assert retry_event.detail['retryable'] is True

        assert await worker.run_once() is True
        completed = queue.get(job.job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.attempt == 2
        assert completed.error is None
        stored = store.get(document.document_id)
        assert stored is not None
        assert stored.ingest_status == 'completed'
        assert stored.ingest_error is None
        assert stored.ingest_diagnostic is None
    finally:
        store.close()
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_transient_rate_limit_preserves_bounded_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = str(tmp_path / 'business.db')
    store = DocumentStore(database, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    document = _document('document-rate-limit')
    store.save(document)
    request = httpx.Request('POST', URL_MARKER)
    rate_limited = httpx.HTTPStatusError(
        f'rate limited {RAW_MODEL_MARKER}',
        request=request,
        response=httpx.Response(429, headers={'Retry-After': '12'}, request=request),
    )
    graph = _SyntheticGraph(failures=[rate_limited])
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(jobs_module, '_utc_now', lambda: START)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(),
        worker_id='rate-limit-worker',
    )
    job = queue.enqueue(
        'document_ingest',
        _ingest_payload('document-rate-limit'),
        max_attempts=3,
        now=START,
    )
    try:
        assert await worker.run_once() is True
        retrying = queue.get(job.job_id)
        assert retrying.status is JobStatus.RETRY_WAIT
        assert retrying.error is not None
        assert f'[{INGEST_MODEL_RATE_LIMITED}]' in retrying.error
        assert 'retryable=yes' in retrying.error
        assert RAW_MODEL_MARKER not in retrying.error
        assert retrying.available_at.timestamp() - START.timestamp() == 12
    finally:
        store.close()
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_provenance_conflict_is_deterministic_and_not_echoed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database = str(tmp_path / 'business.db')
    store = DocumentStore(database, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    document = _document('document-conflict')
    store.save(document)
    conflict = GraphIngestionConflictError(
        f'{USER_TEXT_MARKER} episode content or provenance changed {URL_MARKER} {PROVIDER_SECRET}'
    )
    graph = _SyntheticGraph(failures=[conflict])
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(jobs_module, '_utc_now', lambda: START)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(),
        worker_id='conflict-worker',
    )
    job = queue.enqueue(
        'document_ingest',
        _ingest_payload('document-conflict'),
        max_attempts=3,
        now=START,
    )
    try:
        assert await worker.run_once() is True
        failed = queue.get(job.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error is not None
        assert f'[{INGEST_PROVENANCE_CONFLICT}]' in failed.error
        assert 'stage=provenance' in failed.error
        assert 'retryable=no' in failed.error
        assert 'document-conflict' in failed.error
        for forbidden in (USER_TEXT_MARKER, URL_MARKER, PROVIDER_SECRET, SECTION_MARKER):
            assert forbidden not in failed.error
        assert not any(
            event.event_type == 'retry_scheduled' for event in queue.list_events(job.job_id)
        )
    finally:
        store.close()
        repository.close()
        queue.close()


@pytest.mark.parametrize(
    ('error', 'expected_code', 'expected_stage', 'expected_retryable'),
    [
        (
            RefusalError(f'private refusal {RAW_MODEL_MARKER}'),
            'INGEST_MODEL_REFUSED',
            'extraction',
            False,
        ),
        (
            EmptyResponseError(f'private empty {RAW_MODEL_MARKER}'),
            'INGEST_MODEL_EMPTY_RESPONSE',
            'extraction',
            True,
        ),
        (
            RateLimitError(f'private limit {RAW_MODEL_MARKER}'),
            INGEST_MODEL_RATE_LIMITED,
            'extraction',
            True,
        ),
        (
            GraphIngestionStateAmbiguousError(f'ambiguous {RAW_MODEL_MARKER}'),
            INGEST_GRAPH_STATE_AMBIGUOUS,
            'graph_verification',
            False,
        ),
        (
            json.JSONDecodeError(f'invalid {RAW_MODEL_MARKER}', '{', 1),
            'INGEST_MODEL_RESPONSE_NOT_JSON',
            'validation',
            False,
        ),
        (
            KeyError(RAW_MODEL_MARKER),
            INGEST_MODEL_RESPONSE_INVALID,
            'validation',
            False,
        ),
    ],
)
def test_source_failure_classification_is_sanitized_and_stable(
    error: Exception,
    expected_code: str,
    expected_stage: str,
    expected_retryable: bool,
) -> None:
    chunk = SimpleNamespace(
        chunk_id='synthetic:doc:0',
        page_start=1,
        page_end=1,
    )
    diagnostic = classify_ingestion_failure(
        error,
        document_id='doc',
        chunk=chunk,
        phase='graph_ingestion',
    )

    assert diagnostic.code == expected_code
    assert diagnostic.stage == expected_stage
    assert diagnostic.retryable is expected_retryable
    assert diagnostic.document_id == 'doc'
    assert diagnostic.chunk_id == 'synthetic:doc:0'
    assert diagnostic.page_start == diagnostic.page_end == 1
    message = diagnostic.public_message()
    assert RAW_MODEL_MARKER not in message
    assert RAW_MODEL_MARKER not in diagnostic.summary
    assert RAW_MODEL_MARKER not in diagnostic.guidance


def test_preflight_diagnostic_catalog_is_available_without_raw_details() -> None:
    diagnostic = make_ingestion_diagnostic(
        'INGEST_SOURCE_SNAPSHOT_MISMATCH',
        document_id='doc-1',
        chunk_id='synthetic:doc-1:0',
        page_start=2,
        page_end=1,
    )

    assert diagnostic.code == 'INGEST_SOURCE_SNAPSHOT_MISMATCH'
    assert diagnostic.stage == 'source_validation'
    assert diagnostic.retryable is False
    assert 'snapshot' in diagnostic.summary
    assert diagnostic.chunk_id == 'synthetic:doc-1:0'
    assert diagnostic.page_start is None
    assert diagnostic.page_end is None
    assert 'snapshot' in diagnostic.public_message()


@pytest.mark.asyncio
async def test_default_service_graphiti_client_keeps_malformed_json_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_retry_waits(monkeypatch)
    malformed = f'not-json {RAW_MODEL_MARKER} {URL_MARKER} {PROVIDER_SECRET}'
    requests = _install_synthetic_sdk(
        monkeypatch,
        lambda _request: httpx.Response(
            200,
            headers={'Content-Type': 'application/json'},
            json=_chat_completion_payload(malformed),
        ),
    )
    created_graphs = _install_production_graphiti_dependencies(monkeypatch)
    graph = cast(
        _RuntimeBackedGraph,
        zep_graphiti._create_graphiti_client(cast(Any, _settings(tmp_path))),
    )
    try:
        assert isinstance(graph, _RuntimeBackedGraph)
        assert created_graphs == [graph]
        assert graph.runtime.client.retry_malformed_json is True
        with pytest.raises(json.JSONDecodeError):
            await graph.runtime.client.generate_response(
                [
                    Message(role='system', content='Extract synthetic entities and facts.'),
                    Message(role='user', content='Synthetic document text.'),
                ],
                response_model=CombinedExtraction,
                model='synthetic-model',
            )
        assert len(requests) == 4
    finally:
        await graph.close()
        await _close_runtime(graph.runtime)


def test_retry_after_headers_requires_wrapped_429_and_validates_bounds() -> None:
    request = httpx.Request('POST', URL_MARKER)
    wrapped = RateLimitError()
    wrapped.__cause__ = openai.RateLimitError(
        message=f'rate limited {RAW_MODEL_MARKER}',
        response=httpx.Response(
            429,
            headers={'Retry-After': '12', 'X-Provider-Detail': RAW_MODEL_MARKER},
            request=request,
        ),
        body=None,
    )
    huge = RateLimitError()
    huge.__cause__ = openai.RateLimitError(
        message='rate limited',
        response=httpx.Response(429, headers={'Retry-After': '999'}, request=request),
        body=None,
    )
    invalid = RateLimitError()
    invalid.__cause__ = openai.RateLimitError(
        message='rate limited',
        response=httpx.Response(429, headers={'Retry-After': 'not-a-delay'}, request=request),
        body=None,
    )
    non_429 = RateLimitError()
    non_429.__cause__ = httpx.HTTPStatusError(
        'unavailable',
        request=request,
        response=httpx.Response(503, headers={'Retry-After': '12'}, request=request),
    )

    assert retry_after_headers(wrapped) == {'Retry-After': '12'}
    assert retry_after_headers(huge) == {'Retry-After': '60'}
    assert retry_after_headers(invalid) is None
    assert retry_after_headers(non_429) is None


def test_http_adapter_maps_ingestion_diagnostics_to_the_fixed_public_errors() -> None:
    for code, (
        _stage,
        _retryable,
        expected_status,
        _summary,
        _guidance,
    ) in _DIAGNOSTIC_CATALOG.items():
        diagnostic = make_ingestion_diagnostic(
            code,
            document_id='doc-1',
            chunk_id='chunk-1',
        )
        carrier = IngestionWorkError(diagnostic, retry_after_headers={'Retry-After': '12'})

        # The worker-facing carrier carries no HTTP status; only the adapter maps it.
        assert not hasattr(carrier, 'status_code')

        adapted = ingestion_http_exception(carrier)

        assert adapted.status_code == expected_status
        assert adapted.detail == diagnostic.public_message()
        assert adapted.headers == {'Retry-After': '12'}


@pytest.mark.asyncio
async def test_production_openai_wrapper_429_preserves_cause_and_bounded_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _disable_retry_waits(monkeypatch)
    requests = _install_synthetic_sdk(
        monkeypatch,
        lambda _request: httpx.Response(
            429,
            headers={'Retry-After': '999', 'Content-Type': 'application/json'},
            json={
                'error': {
                    'message': f'rate limited {RAW_MODEL_MARKER} {URL_MARKER} {PROVIDER_SECRET}',
                    'type': 'rate_limit_error',
                }
            },
        ),
    )
    runtime = _create_production_runtime()
    try:
        with pytest.raises(RateLimitError) as caught:
            await _with_ingestion_phase(
                runtime.client.generate_response(
                    [
                        Message(role='system', content='Extract synthetic entities and facts.'),
                        Message(role='user', content='Synthetic document text.'),
                    ],
                    response_model=CombinedExtraction,
                    model='synthetic-model',
                ),
                PHASE_GRAPH_INGESTION,
            )
        error = caught.value
        assert len(requests) == 4
        assert getattr(error, 'ingestion_phase', None) == PHASE_GRAPH_INGESTION
        assert isinstance(error.__cause__, openai.RateLimitError)
        assert retry_after_headers(error) == {'Retry-After': '60'}
        diagnostic = classify_ingestion_failure(
            error,
            document_id='document-1',
            phase=PHASE_GRAPH_INGESTION,
        )
        assert diagnostic.code == INGEST_MODEL_RATE_LIMITED
        assert diagnostic.retryable is True
        for forbidden in (RAW_MODEL_MARKER, URL_MARKER, PROVIDER_SECRET):
            assert forbidden not in diagnostic.public_message()
    finally:
        await _close_runtime(runtime)


@pytest.mark.asyncio
async def test_production_wrapper_429_propagates_bounded_delay_without_persisting_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_retry_waits(monkeypatch)
    requests = _install_synthetic_sdk(
        monkeypatch,
        lambda _request: httpx.Response(
            429,
            headers={'Retry-After': '999', 'Content-Type': 'application/json'},
            json={
                'error': {
                    'message': f'rate limited {RAW_MODEL_MARKER} {URL_MARKER} {PROVIDER_SECRET}',
                    'type': 'rate_limit_error',
                }
            },
        ),
    )
    created_graphs = _install_production_graphiti_dependencies(monkeypatch)
    database = str(tmp_path / 'business.db')
    store = DocumentStore(database, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    document = _document('document-rate-limit-production')
    store.save(document)
    monkeypatch.setattr(jobs_module, '_utc_now', lambda: START)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(tmp_path),
        worker_id='production-rate-limit-worker',
    )
    job = queue.enqueue(
        'document_ingest',
        _ingest_payload('document-rate-limit-production'),
        max_attempts=3,
        now=START,
    )
    try:
        assert await worker.run_once() is True
        retrying = queue.get(job.job_id)
        assert retrying.status is JobStatus.RETRY_WAIT
        assert retrying.attempt == 1
        assert len(requests) == 4
        assert len(created_graphs) == 1
        assert created_graphs[0].runtime.client.retry_malformed_json is False
        assert created_graphs[0].close_calls == 1
        assert retrying.available_at.timestamp() - START.timestamp() == 60
        assert retrying.error is not None
        assert f'[{INGEST_MODEL_RATE_LIMITED}]' in retrying.error
        assert 'retryable=yes' in retrying.error
        stored = store.get(document.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_diagnostic is not None
        assert stored.ingest_diagnostic.code == INGEST_MODEL_RATE_LIMITED
        assert stored.ingest_error == stored.ingest_diagnostic.public_message()
        events = queue.list_events(job.job_id)
        assert any(event.event_type == 'retry_scheduled' for event in events)
        persisted = json.dumps(
            {
                'job_error': retrying.error,
                'document_error': stored.ingest_error,
                'diagnostic': stored.ingest_diagnostic.model_dump(mode='json'),
                'events': [event.model_dump(mode='json') for event in events],
            },
            default=str,
        )
        for forbidden in (
            RAW_MODEL_MARKER,
            USER_TEXT_MARKER,
            URL_MARKER,
            SECTION_MARKER,
            PROVIDER_SECRET,
        ):
            assert forbidden not in persisted
    finally:
        store.close()
        repository.close()
        queue.close()
        for graph in created_graphs:
            await _close_runtime(graph.runtime)


@pytest.mark.asyncio
async def test_production_factory_malformed_json_sends_one_request_and_sanitizes_diagnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_retry_waits(monkeypatch)
    malformed = f'not-json {RAW_MODEL_MARKER} {URL_MARKER} {PROVIDER_SECRET}'
    requests = _install_synthetic_sdk(
        monkeypatch,
        lambda _request: httpx.Response(
            200,
            headers={'Content-Type': 'application/json'},
            json=_chat_completion_payload(malformed),
        ),
    )
    created_graphs = _install_production_graphiti_dependencies(monkeypatch)
    database = str(tmp_path / 'business.db')
    store = DocumentStore(database, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    document = _document('document-malformed-json')
    store.save(document)
    monkeypatch.setattr(jobs_module, '_utc_now', lambda: START)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=store,
        settings=_settings(tmp_path),
        worker_id='production-malformed-json-worker',
    )
    job = queue.enqueue(
        'document_ingest',
        _ingest_payload('document-malformed-json'),
        max_attempts=3,
        now=START,
    )
    try:
        assert await worker.run_once() is True
        failed = queue.get(job.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.max_attempts == 3
        assert len(requests) == 1
        assert len(created_graphs) == 1
        assert created_graphs[0].runtime.client.retry_malformed_json is False
        assert created_graphs[0].close_calls == 1
        assert failed.error is not None
        assert f'[{INGEST_MODEL_RESPONSE_NOT_JSON}]' in failed.error
        assert 'stage=validation' in failed.error
        assert 'retryable=no' in failed.error
        events = queue.list_events(job.job_id)
        assert not any(event.event_type == 'retry_scheduled' for event in events)
        stored = store.get(document.document_id)
        assert stored is not None
        assert stored.ingest_status == 'failed'
        assert stored.ingest_diagnostic is not None
        assert stored.ingest_diagnostic.code == INGEST_MODEL_RESPONSE_NOT_JSON
        assert stored.ingest_diagnostic.retryable is False
        assert stored.ingest_error == stored.ingest_diagnostic.public_message()
        persisted = json.dumps(
            {
                'job_error': failed.error,
                'document_error': stored.ingest_error,
                'diagnostic': stored.ingest_diagnostic.model_dump(mode='json'),
                'events': [event.model_dump(mode='json') for event in events],
            },
            default=str,
        )
        for forbidden in (
            RAW_MODEL_MARKER,
            USER_TEXT_MARKER,
            URL_MARKER,
            SECTION_MARKER,
            PROVIDER_SECRET,
        ):
            assert forbidden not in persisted
    finally:
        store.close()
        repository.close()
        queue.close()
        for graph in created_graphs:
            await _close_runtime(graph.runtime)


@pytest.mark.asyncio
async def test_production_client_keeps_bounded_retry_for_empty_and_transient_responses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disable_retry_waits(monkeypatch)
    messages = [
        Message(role='system', content='Extract synthetic entities and facts.'),
        Message(role='user', content='Synthetic document text.'),
    ]
    empty_requests = _install_synthetic_sdk(
        monkeypatch,
        lambda _request: httpx.Response(
            200,
            headers={'Content-Type': 'application/json'},
            json=_chat_completion_payload(''),
        ),
    )
    created_graphs = _install_production_graphiti_dependencies(monkeypatch)
    empty_graph = cast(
        _RuntimeBackedGraph,
        zep_graphiti._create_graphiti_client(
            cast(Any, _settings(tmp_path)),
            disable_malformed_json_retries=True,
        ),
    )
    try:
        assert isinstance(empty_graph, _RuntimeBackedGraph)
        assert empty_graph.runtime.client.retry_malformed_json is False
        with pytest.raises(EmptyResponseError):
            await empty_graph.runtime.client.generate_response(
                list(messages),
                response_model=CombinedExtraction,
                model='synthetic-model',
            )
        assert len(empty_requests) == 4
    finally:
        await empty_graph.close()
        await _close_runtime(empty_graph.runtime)

    transient_requests = _install_synthetic_sdk(
        monkeypatch,
        lambda _request: httpx.Response(
            503,
            headers={'Content-Type': 'application/json'},
            json={'error': {'message': 'temporarily unavailable', 'type': 'server_error'}},
        ),
    )
    transient_graph = cast(
        _RuntimeBackedGraph,
        zep_graphiti._create_graphiti_client(
            cast(Any, _settings(tmp_path)),
            disable_malformed_json_retries=True,
        ),
    )
    try:
        assert isinstance(transient_graph, _RuntimeBackedGraph)
        assert transient_graph.runtime.client.retry_malformed_json is False
        with pytest.raises(openai.InternalServerError):
            await transient_graph.runtime.client.generate_response(
                list(messages),
                response_model=CombinedExtraction,
                model='synthetic-model',
            )
        assert len(transient_requests) == 4
        assert len(created_graphs) == 2
    finally:
        await transient_graph.close()
        await _close_runtime(transient_graph.runtime)
