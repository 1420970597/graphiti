from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
import pytest_asyncio
from business_core.document_formats import EMPTY_DOCUMENT_ERROR, DocumentParseError
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from graph_service.business import documents_router as documents_router_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import StoredGenerationResultError
from graph_service.business.generation_diagnostics import (
    GEN_ANSWER_GENERATION_FAILED,
    STAGE_ANSWER_GENERATION,
    make_generation_diagnostic,
)
from graph_service.business.ingestion_diagnostics import (
    INGEST_MODEL_REFUSED,
    PUBLIC_DIAGNOSTIC_FALLBACK,
    IngestionDiagnostic,
    make_ingestion_diagnostic,
)
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.public_errors import (
    DOCUMENT_PARSE_FAILED_DETAIL,
    JOB_PUBLIC_AUTH_ERROR,
    JOB_PUBLIC_RATE_LIMITED_ERROR,
    JOB_PUBLIC_UNVERIFIED_ERROR,
    public_document_parse_error,
    public_job_error,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.worker import _public_error
from graph_service.business_app import app
from graph_service.config import get_settings


@pytest.fixture
def document_store(tmp_path):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    yield store
    store.close()


@pytest.fixture
def repository(document_store):
    value = BusinessRepository(document_store.database_path)
    yield value
    value.close()


@pytest.fixture
def job_queue(document_store):
    queue = SQLiteJobQueue(document_store.database_path)
    yield queue
    queue.close()


def _client_settings() -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key='test-key',
        openai_base_url=None,
        model_name='test-model',
        embedding_model_id=None,
        embedding_api_key=None,
        embedding_base_url=None,
        graphiti_embedding_model='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
    )


@pytest_asyncio.fixture
async def client(document_store, repository, job_queue, monkeypatch) -> AsyncIterator[AsyncClient]:
    monkeypatch.setattr(documents_router_module, 'get_settings', _client_settings)
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[_get_document_store] = lambda: document_store
    app.dependency_overrides[get_settings] = lambda: _client_settings()
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='public-error-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_settings, None)
    app.dependency_overrides.pop(get_business_principal, None)


@pytest.mark.parametrize(
    'message',
    [
        'antiword is required to extract legacy DOC files',
        'DOCX package contains encrypted content',
        'text cannot be decoded as utf-32-be',
        'text cannot be decoded as declared HTML charset cp1252',
        'text cannot be decoded as declared HTML charset shift_jis',
        'text cannot be decoded as declared HTML charset big5',
        'unsupported declared HTML charset; re-save the document as UTF-8 '
        'or declare a supported charset',
        'DOC extraction failed with exit code -9',
        'PDF content cannot be parsed as a text document',
        EMPTY_DOCUMENT_ERROR,
    ],
)
def test_document_parse_error_catalog_keeps_known_diagnostics(message):
    assert public_document_parse_error(DocumentParseError(message)) == message


@pytest.mark.parametrize(
    'message',
    [
        'synthetic adapter diagnostic at /private/synthetic/source.txt',
        'text cannot be decoded as synthetic-codec',
        'text cannot be decoded as declared HTML charset koi8-r',
        'DOC extraction failed with exit code synthetic',
        'Cancelled by user',
        'job timed out after exceeding its total time limit',
        'Graphiti ingestion failed [INGEST_MODEL_REFUSED] '
        '(stage=extraction; retryable=no): synthetic Guidance: synthetic',
        '',
    ],
)
def test_document_parse_error_catalog_is_default_deny(message):
    assert public_document_parse_error(DocumentParseError(message)) == (
        DOCUMENT_PARSE_FAILED_DETAIL
    )


def test_document_parse_error_extension_is_not_echoed():
    assert (
        public_document_parse_error(
            DocumentParseError('unsupported document extension: .synthetic')
        )
        == 'unsupported document extension'
    )


def test_stored_generation_result_error_only_publishes_fixed_messages():
    known = StoredGenerationResultError('stored generation result status must be review')
    assert _public_error(known) == 'stored generation result status must be review'

    injected = StoredGenerationResultError('synthetic-marker at /private/synthetic/model.bin')
    assert _public_error(injected) == 'stored generation result is invalid'


def test_public_job_error_projects_stored_history():
    assert public_job_error(None) is None
    assert public_job_error('') is None
    assert (
        public_job_error('synthetic-marker at /private/synthetic/model.bin')
        == JOB_PUBLIC_UNVERIFIED_ERROR
    )
    assert public_job_error('provider echoed synthetic-marker') == JOB_PUBLIC_UNVERIFIED_ERROR
    assert (
        public_job_error('job timed out after exceeding its no-progress time limit')
        == 'job timed out after exceeding its no-progress time limit'
    )
    assert (
        public_job_error('external provider returned HTTP 503')
        == 'external provider returned HTTP 503'
    )
    assert public_job_error('external provider returned HTTP 999') == JOB_PUBLIC_UNVERIFIED_ERROR
    assert (
        public_job_error('Job authorization is no longer valid; submit a new request')
        == 'Job authorization is no longer valid; submit a new request'
    )


def test_public_job_error_rebuilds_structured_diagnostics_from_catalog():
    diagnostic = make_ingestion_diagnostic(
        INGEST_MODEL_REFUSED,
        document_id='doc-1',
        chunk_id='synthetic:doc-1:0',
        page_start=2,
        page_end=3,
    )
    canonical = diagnostic.public_message()

    assert public_job_error(canonical) == canonical
    for text in (diagnostic.summary, diagnostic.guidance):
        tampered = canonical.replace(text, 'synthetic stored text')
        assert public_job_error(tampered) == JOB_PUBLIC_UNVERIFIED_ERROR
    unknown_code = (
        'Graphiti ingestion failed [INGEST_SYNTHETIC] (stage=extraction; retryable=no): '
        'synthetic Guidance: synthetic'
    )
    assert public_job_error(unknown_code) == JOB_PUBLIC_UNVERIFIED_ERROR
    wrong_stage = canonical.replace('stage=extraction', 'stage=validation')
    assert public_job_error(wrong_stage) == JOB_PUBLIC_UNVERIFIED_ERROR


def test_catalog_diagnostic_messages_round_trip_with_maximum_metadata():
    from graph_service.business.ingestion_diagnostics import _DIAGNOSTIC_CATALOG

    assert _DIAGNOSTIC_CATALOG
    for code, (stage, retryable, _status, summary, guidance) in _DIAGNOSTIC_CATALOG.items():
        message = IngestionDiagnostic(
            code=code,
            stage=stage,
            retryable=retryable,
            summary=summary,
            guidance=guidance,
            document_id='a' * 120,
            chunk_id='b' * 120,
            page_start=999999999,
            page_end=999999999,
        ).public_message()
        assert len(message) < 1000, code
        assert public_job_error(message) == message, code


def test_ingestion_diagnostic_ignores_injected_instance_fields():
    canonical = make_ingestion_diagnostic(INGEST_MODEL_REFUSED, document_id='doc-1')
    injected = IngestionDiagnostic(
        code=INGEST_MODEL_REFUSED,
        stage='synthetic-stage',
        retryable=True,
        summary='synthetic summary',
        guidance='synthetic guidance',
        document_id='doc-1',
    )
    assert injected.public_message() == canonical.public_message()
    assert injected.event_detail() == canonical.event_detail()

    unknown = IngestionDiagnostic(
        code='INGEST_SYNTHETIC',
        stage='extraction',
        retryable=False,
        summary='synthetic summary',
        guidance='synthetic guidance',
    )
    assert unknown.public_message() == PUBLIC_DIAGNOSTIC_FALLBACK
    assert public_job_error(unknown.public_message()) == PUBLIC_DIAGNOSTIC_FALLBACK
    assert unknown.event_detail() is None


def test_public_job_error_rebuilds_generation_diagnostics_from_catalog():
    diagnostic = make_generation_diagnostic(
        GEN_ANSWER_GENERATION_FAILED,
        stage=STAGE_ANSWER_GENERATION,
        task_id='00000000-0000-4000-8000-000000000001',
    )
    canonical = diagnostic.public_message()

    assert public_job_error(canonical) == canonical
    tampered = canonical.replace(diagnostic.summary, 'RAW_PROVIDER_MARKER').replace(
        diagnostic.guidance, 'SECRET_MARKER'
    )
    assert public_job_error(tampered) == canonical
    unknown_code = (
        'Graphiti generation failed [GEN_SYNTHETIC] '
        '(stage=answer_generation; retryable=no): synthetic Guidance: synthetic'
    )
    assert public_job_error(unknown_code) == JOB_PUBLIC_UNVERIFIED_ERROR
    wrong_stage = canonical.replace('stage=answer_generation', 'stage=preflight')
    assert public_job_error(wrong_stage) == JOB_PUBLIC_UNVERIFIED_ERROR


def test_public_error_publishes_attached_generation_diagnostic():
    diagnostic = make_generation_diagnostic(
        GEN_ANSWER_GENERATION_FAILED,
        stage=STAGE_ANSWER_GENERATION,
    )
    error = RuntimeError('RAW_PROVIDER_MARKER at /private/synthetic/model.bin')
    error.generation_diagnostic = diagnostic  # type: ignore[attr-defined]

    message = _public_error(error)

    assert message == diagnostic.public_message()
    assert 'RAW_PROVIDER_MARKER' not in message
    assert '/private/synthetic' not in message


def test_http_status_classification_stays_fixed():
    assert _public_error(HTTPException(status_code=429, detail='synthetic')) == (
        JOB_PUBLIC_RATE_LIMITED_ERROR
    )
    assert _public_error(HTTPException(status_code=401, detail='synthetic')) == (
        JOB_PUBLIC_AUTH_ERROR
    )
    assert _public_error(HTTPException(status_code=503, detail='synthetic')) == (
        'Task failed while calling the configured graph or model service'
    )


@pytest.mark.asyncio
async def test_historical_job_error_is_projected_on_get_list_cancel_and_replay(
    client, document_store, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('book.txt', b'Synthetic text body.', 'text/plain')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    headers = {'Idempotency-Key': 'historical-error-key'}
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest', headers=headers)
    assert queued.status_code == 202, queued.text
    job_id = queued.json()['job_id']

    claimed = job_queue.claim_next('historical-worker')
    assert claimed is not None and str(claimed.job_id) == job_id
    assert claimed.lease_token is not None
    raw_error = 'synthetic-marker at /private/synthetic/model.bin'
    job_queue.fail(claimed.job_id, claimed.lease_token, raw_error, retryable=False)

    fetched = await client.get(f'/api/v1/jobs/{job_id}')
    listed = await client.get('/api/v1/jobs')
    replayed = await client.post(f'/api/v1/documents/{document_id}/ingest', headers=headers)
    cancelled = await client.post(f'/api/v1/jobs/{job_id}/cancel')

    assert fetched.status_code == 200
    assert fetched.json()['error'] == JOB_PUBLIC_UNVERIFIED_ERROR
    listed_job = next(job for job in listed.json() if job['job_id'] == job_id)
    assert listed_job['error'] == JOB_PUBLIC_UNVERIFIED_ERROR
    assert replayed.status_code == 202
    assert replayed.json()['job_id'] == job_id
    assert replayed.json()['error'] == JOB_PUBLIC_UNVERIFIED_ERROR
    assert cancelled.status_code == 200
    assert cancelled.json()['error'] == JOB_PUBLIC_UNVERIFIED_ERROR
    for response in (fetched, replayed, cancelled):
        assert 'synthetic-marker' not in response.text
        assert '/private/synthetic' not in response.text
    # The read projection never rewrites stored history.
    assert job_queue.get(job_id).error == raw_error


@pytest.mark.asyncio
async def test_document_reconciliation_projects_unverified_historical_error(
    client, document_store, repository, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('book.txt', b'Synthetic text body.', 'text/plain')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')
    job_id = queued.json()['job_id']

    claimed = job_queue.claim_next('historical-worker')
    assert claimed is not None and str(claimed.job_id) == job_id
    assert claimed.lease_token is not None
    document_store.claim_ingestion(
        document_id,
        allow_unresolved_pages=True,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
    )
    raw_error = 'synthetic-marker at /private/synthetic/model.bin'
    job_queue.fail(claimed.job_id, claimed.lease_token, raw_error, retryable=False)

    from graph_service.business.worker import BusinessJobWorker

    worker = BusinessJobWorker(
        queue=job_queue,
        business_repository=repository,
        document_store=document_store,
        settings=SimpleNamespace(
            openai_api_key='test-key',
            openai_base_url='https://llm.example/v1',
            model_name='test-model',
        ),
        worker_id='projection-worker',
    )
    worker._reconcile_terminal_jobs()

    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.ingest_error == JOB_PUBLIC_UNVERIFIED_ERROR
    assert 'synthetic-marker' not in (stored.ingest_error or '')
