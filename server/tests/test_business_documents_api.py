import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import cast

import pymupdf as fitz
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from business_core.documents import PageContent
from graph_service.business import documents_router as documents_router_module
from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store, ingest_document_work
from graph_service.business.graph_ingestion import validate_graph_embedding_dimension
from graph_service.business.jobs import LeaseLostError, SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import get_settings
from graph_service.zep_graphiti import ZepGraphiti, get_graphiti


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
def job_queue(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    yield queue
    queue.close()


@pytest_asyncio.fixture
async def client(document_store, repository, job_queue) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[_get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_business_principal, None)


def _text_pdf() -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), 'Public source text about simulated logistics.')
    content = pdf.tobytes()
    pdf.close()
    return content


def _blank_pdf() -> bytes:
    pdf = fitz.open()
    pdf.new_page()
    content = pdf.tobytes()
    pdf.close()
    return content


@pytest.mark.asyncio
async def test_business_api_requires_bearer_token():
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        response = await value.get('/api/v1/health')

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_business_api_authenticates_configured_roles_and_hides_schema(monkeypatch, tmp_path):
    monkeypatch.setenv(
        'BUSINESS_API_TOKENS',
        json.dumps(
            {
                'test-secret': {
                    'subject': 'reader',
                    'roles': ['read_only'],
                    'corpus_ids': ['public-books'],
                    'graph_scopes': ['public-books-graph'],
                }
            }
        ),
    )
    monkeypatch.setenv('BUSINESS_DATABASE_PATH', str(tmp_path / 'business.db'))
    monkeypatch.setenv('BUSINESS_STORAGE_PATH', str(tmp_path / 'documents'))
    monkeypatch.setenv('OPENAI_API_KEY', 'test-placeholder')
    get_settings.cache_clear()
    get_business_repository.cache_clear()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
            identity = await value.get(
                '/api/v1/me', headers={'Authorization': 'Bearer test-secret'}
            )
            scoped_documents = await value.get(
                '/api/v1/documents',
                params={'corpus_id': 'public-books'},
                headers={'Authorization': 'Bearer test-secret'},
            )
            docs = await value.get('/docs')
    finally:
        get_business_repository().close()
        get_business_repository.cache_clear()
        get_document_store().close()
        get_document_store.cache_clear()
        get_settings.cache_clear()

    assert identity.status_code == 200
    assert identity.json() == {'subject': 'reader', 'roles': ['read_only']}
    assert scoped_documents.status_code == 200
    assert scoped_documents.json() == []
    assert docs.status_code == 404


@pytest.mark.asyncio
async def test_pdf_upload_preserves_pages_scope_and_chunks(client):
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'title': 'Public Book',
            'authorization_note': 'Publicly available publication',
        },
        files={'file': ('book.pdf', _text_pdf(), 'application/pdf')},
    )

    assert response.status_code == 201
    document = response.json()
    assert document['parse_status'] == 'parsed'
    assert document['corpus_id'] == 'public-books'
    assert document['group_id'] == 'public-books-graph'
    assert document['page_count'] == 1
    assert document['chunk_count'] == 1
    assert document['unresolved_pages'] == []


@pytest.mark.asyncio
async def test_pdf_upload_requires_authorization_and_rejects_duplicate_in_scope(client):
    parameters = {'corpus_id': 'public-books', 'group_id': 'public-books'}
    pdf_content = _text_pdf()
    missing_authorization = await client.post(
        '/api/v1/documents',
        params=parameters,
        files={'file': ('book.pdf', pdf_content, 'application/pdf')},
    )
    first = await client.post(
        '/api/v1/documents',
        params={**parameters, 'authorization_note': 'Open publication'},
        files={'file': ('book.pdf', pdf_content, 'application/pdf')},
    )
    duplicate = await client.post(
        '/api/v1/documents',
        params={**parameters, 'authorization_note': 'Open publication'},
        files={'file': ('same-content-different-name.pdf', pdf_content, 'application/pdf')},
    )

    assert missing_authorization.status_code == 422
    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert first.json()['document_id'] in duplicate.json()['detail']


@pytest.mark.asyncio
async def test_document_operations_enforce_corpus_and_graph_assignments(client, document_store):
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='scoped-preparer',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'public-books'},
        graph_scopes={'public-books-graph'},
    )
    parameters = {
        'corpus_id': 'public-books',
        'group_id': 'public-books-graph',
        'authorization_note': 'Open publication',
    }
    uploaded = await client.post(
        '/api/v1/documents',
        params=parameters,
        files={'file': ('book.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    allowed_list = await client.get('/api/v1/documents', params={'corpus_id': 'public-books'})
    allowed_get = await client.get(f'/api/v1/documents/{document_id}')

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='wrong-graph',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'public-books'},
        graph_scopes={'other-graph'},
    )
    denied_registration = await client.post(
        '/api/v1/documents',
        params=parameters,
        files={'file': ('denied.pdf', _text_pdf(), 'application/pdf')},
    )
    filtered_list = await client.get('/api/v1/documents')
    denied_get = await client.get(f'/api/v1/documents/{document_id}')
    denied_enrich = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')
    app.dependency_overrides[get_graphiti] = lambda: None
    try:
        denied_ingest = await client.post(f'/api/v1/documents/{document_id}/ingest')
    finally:
        app.dependency_overrides.pop(get_graphiti, None)

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='wrong-corpus',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'other-corpus'},
        graph_scopes={'public-books-graph'},
    )
    denied_corpus_filter = await client.get(
        '/api/v1/documents', params={'corpus_id': 'public-books'}
    )

    assert uploaded.status_code == 201
    assert allowed_list.status_code == 200
    assert [item['document_id'] for item in allowed_list.json()] == [document_id]
    assert allowed_get.status_code == 200
    assert denied_registration.status_code == 403
    assert filtered_list.status_code == 200
    assert filtered_list.json() == []
    assert denied_get.status_code == 403
    assert denied_enrich.status_code == 403
    assert denied_ingest.status_code == 403
    assert denied_corpus_filter.status_code == 403


@pytest.mark.asyncio
async def test_page_enrichment_records_model_provenance_and_rebuilds_chunks(
    client, document_store, monkeypatch
):
    class Enricher:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def enrich(self, **kwargs):
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text=f'{kwargs["extracted_text"]}\nRecognized diagram labels.',
                ocr_status='completed',
                ocr_confidence=0.97,
                image_status='completed',
                image_description='A labeled diagram.',
                enrichment_model_id=self.kwargs['model_id'],
            )

    monkeypatch.setattr(
        documents_router_module,
        'get_settings',
        lambda: SimpleNamespace(
            model_name='vision-test-model',
            openai_api_key='test-key',
            openai_base_url='https://example.invalid/v1',
        ),
    )
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books',
            'authorization_note': 'Open publication',
        },
        files={'file': ('book.pdf', _blank_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']

    response = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')

    stored = document_store.get(document_id)
    assert response.status_code == 200
    assert response.json()['ocr_confidence'] == 0.97
    assert stored.pages[0].enrichment_model_id == 'vision-test-model'
    assert stored.pages[0].text == 'Recognized diagram labels.'
    assert stored.chunks[0].enrichment_model_ids == ('vision-test-model',)
    assert stored.chunks[0].page_start == stored.chunks[0].page_end == 1


@pytest.mark.asyncio
async def test_failed_page_enrichment_is_retryable_and_ingestion_blocks_unresolved_pages(
    client, document_store, monkeypatch
):
    class RetryEnricher:
        failures_remaining = 1

        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            if type(self).failures_remaining:
                type(self).failures_remaining -= 1
                raise RuntimeError('temporary model outage')
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recovered scanned page text.',
                ocr_status='completed',
                ocr_confidence=0.91,
                image_status='not_applicable',
                enrichment_model_id=self.model_id,
            )

    monkeypatch.setattr(
        documents_router_module,
        'get_settings',
        lambda: SimpleNamespace(
            model_name='vision-test-model', openai_api_key='test-key', openai_base_url=None
        ),
    )
    monkeypatch.setattr(
        documents_router_module,
        'OpenAICompatiblePageEnricher',
        RetryEnricher,
    )
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books',
            'authorization_note': 'Open publication',
        },
        files={'file': ('scan.pdf', _blank_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']

    first_attempt = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')
    failed_page = document_store.get(document_id).pages[0]
    second_attempt = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')

    assert first_attempt.status_code == 502
    assert failed_page.ocr_status == 'failed'
    assert second_attempt.status_code == 200
    assert document_store.get(document_id).pages[0].ocr_status == 'completed'

    uploaded_with_text = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books',
            'authorization_note': 'Open publication',
        },
        files={'file': ('text.pdf', _text_pdf(), 'application/pdf')},
    )
    text_document_id = uploaded_with_text.json()['document_id']
    text_document = document_store.get(text_document_id)
    unresolved_page = text_document.pages[0].model_copy(update={'image_status': 'unresolved'})
    document_store.update(text_document.model_copy(update={'pages': [unresolved_page]}))
    app.dependency_overrides[get_graphiti] = lambda: None
    try:
        blocked = await client.post(f'/api/v1/documents/{text_document_id}/ingest')
    finally:
        app.dependency_overrides.pop(get_graphiti, None)

    assert blocked.status_code == 409
    assert 'still need OCR or image review' in blocked.json()['detail']


def test_graph_scope_pins_embedding_model_and_dimension(document_store):
    document_store.claim_embedding_profile(
        group_id='books', profile_id='model-a-4096', model_id='model-a', dimension=4096
    )
    document_store.claim_embedding_profile(
        group_id='books', profile_id='model-a-4096', model_id='model-a', dimension=4096
    )

    with pytest.raises(ValueError, match='pinned to a different embedding model'):
        document_store.claim_embedding_profile(
            group_id='books', profile_id='model-b-4096', model_id='model-b', dimension=4096
        )


@pytest.mark.asyncio
async def test_graph_scope_rejects_preexisting_vector_dimensions():
    class Driver:
        async def execute_query(self, query, **kwargs):
            if 'Entity' in query:
                return ([{'dimension': 384}], [], None)
            return ([], [], None)

    graphiti = cast(ZepGraphiti, SimpleNamespace(driver=Driver()))

    with pytest.raises(ValueError, match='existing vectors with dimensions 384'):
        await validate_graph_embedding_dimension(
            graphiti, 'legacy-scope', expected_dimension=4096
        )


@pytest.mark.asyncio
async def test_document_ingest_status_persists_immutable_model_updates(client, document_store):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books',
            'authorization_note': 'Open publication',
        },
        files={'file': ('book.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']

    processing = document_store.set_ingest_status(document_id, 'processing')
    completed = document_store.set_ingest_status(document_id, 'completed')

    assert processing.ingest_status == 'processing'
    assert completed.ingest_status == 'completed'
    assert document_store.get(document_id).ingest_status == 'completed'


@pytest.mark.asyncio
async def test_document_ingestion_is_queued_and_can_be_cancelled(
    client, document_store, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('queued.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']

    queued = await client.post(f'/api/v1/documents/{document_id}/ingest')

    assert queued.status_code == 202
    assert queued.json()['status'] == 'queued'
    assert queued.json()['document_id'] == document_id
    assert document_store.get(document_id).ingest_status == 'not_started'
    job = job_queue.get(queued.json()['job_id'])
    assert job.job_type == 'document_ingest'
    assert job.payload['corpus_id'] == 'public-books'
    assert 'api_key' not in job.payload

    cancelled = await client.post(f'/api/v1/jobs/{job.job_id}/cancel')

    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert document_store.get(document_id).ingest_status == 'failed'


@pytest.mark.asyncio
async def test_document_ingest_without_idempotency_key_can_be_retried(
    client, document_store
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('retry.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    first = await client.post(f'/api/v1/documents/{document_id}/ingest')
    await client.post(f'/api/v1/jobs/{first.json()["job_id"]}/cancel')

    retried = await client.post(f'/api/v1/documents/{document_id}/ingest')

    assert first.status_code == retried.status_code == 202
    assert first.json()['job_id'] != retried.json()['job_id']


@pytest.mark.asyncio
async def test_stale_ingestion_worker_does_not_mark_document_failed(
    client, document_store, monkeypatch
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('lease.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']

    async def validate_dimension(*_, **__):
        return None

    monkeypatch.setattr(
        documents_router_module, 'validate_graph_embedding_dimension', validate_dimension
    )
    monkeypatch.setattr(
        documents_router_module,
        'get_settings',
        lambda: SimpleNamespace(
            embedding_model_id='test-embedding',
            graphiti_embedding_model='test-embedding',
            embedding_base_url='https://embedding.example/v1',
        ),
    )

    def lose_lease(*_):
        raise LeaseLostError('lease reclaimed')

    with pytest.raises(LeaseLostError, match='lease reclaimed'):
        await ingest_document_work(
            document_id,
            document_store,
            cast(ZepGraphiti, SimpleNamespace()),
            allow_unresolved_pages=False,
            on_progress=lose_lease,
        )

    stored = document_store.get(document_id)
    assert stored.ingest_status == 'processing'
    assert stored.ingest_error is None


@pytest.mark.asyncio
async def test_interrupted_document_ingestion_is_marked_retryable(client, document_store):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books',
            'authorization_note': 'Open publication',
        },
        files={'file': ('book.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    document_store.set_ingest_status(document_id, 'processing')

    recovered_count = document_store.recover_interrupted_ingestions()
    recovered = document_store.get(document_id)

    assert recovered_count == 1
    assert recovered.ingest_status == 'failed'
    assert 'retry available' in recovered.ingest_error
