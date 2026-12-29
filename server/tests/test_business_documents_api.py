import asyncio
import json
import warnings
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from io import BytesIO
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from typing import cast
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf as fitz
import pytest
import pytest_asyncio
from business_core import document_formats
from business_core.document_formats import EMPTY_DOCUMENT_ERROR, ParsedTextDocument
from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    LEGACY_CHUNKING_STRATEGY_VERSION,
    CorpusScope,
    DocumentManifest,
    DocumentSourceBlock,
    PageContent,
    SourceLocator,
    chunk_pages,
    sha256_bytes,
)
from business_core.parsers import (
    PAGE_REGION_INVALID_ERROR,
    PAGE_REGION_TOO_LARGE_ERROR,
    PAGE_RENDER_TOO_LARGE_ERROR,
)
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from graph_service.business import documents_router as documents_router_module
from graph_service.business import page_enrichment_work as page_enrichment_work_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
    get_business_user_store,
)
from graph_service.business.document_store import (
    DocumentIngestionPreconditionError,
    DocumentStore,
    StoredDocument,
)
from graph_service.business.documents_router import (
    DocumentIngestionResult,
    get_document_store,
    get_model_call_admission,
    ingest_document_work,
)
from graph_service.business.graph_extraction_profiles import DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH
from graph_service.business.graph_ingestion import validate_graph_embedding_dimension
from graph_service.business.jobs import (
    JobCancelledError,
    LeaseLostError,
    SQLiteJobQueue,
)
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.model_admission import ModelCallAdmission
from graph_service.business.page_enrichment_work import enrich_document_pages_work
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.worker import BusinessJobWorker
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
        business_worker_concurrency=1,
        business_page_enrichment_concurrency=2,
        business_model_call_concurrency=4,
        business_model_call_actor_concurrency=1,
        business_model_call_actor_window_limit=30,
        business_model_call_actor_window_seconds=900,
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
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_settings, None)
    app.dependency_overrides.pop(get_business_principal, None)


@pytest.mark.asyncio
async def test_document_format_list_reflects_registered_extensions(client, monkeypatch):
    monkeypatch.setattr(
        documents_router_module,
        'supported_document_extensions',
        lambda: frozenset({'.pdf', '.custom'}),
    )

    response = await client.get('/api/v1/documents/formats')

    assert response.status_code == 200, response.text
    assert response.json() == {
        'extensions': ['.custom', '.pdf'],
        'max_file_bytes': documents_router_module.MAX_DOCUMENT_BYTES,
    }


@pytest.mark.asyncio
async def test_custom_paged_adapter_is_rejected_before_document_registration(client, monkeypatch):
    def parse_paged(content: bytes, document_id: str) -> ParsedTextDocument:
        return ParsedTextDocument(
            source_format='custom',
            content_type='application/x-custom',
            parser_version='custom-format-v1',
            source_blocks=(
                DocumentSourceBlock(
                    block_id=f'{document_id}:block:0',
                    document_id=document_id,
                    block_type='paragraph',
                    text='A source paragraph.',
                    sequence=0,
                    locator=SourceLocator(
                        kind='paragraph',
                        block_start=0,
                        block_end=0,
                        page_start=1,
                        page_end=1,
                    ),
                ),
            ),
        )

    monkeypatch.setitem(document_formats.DOCUMENT_FORMAT_ADAPTERS, '.paged', parse_paged)
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('source.paged', b'paged content', 'application/x-custom')},
    )
    registered = await client.get('/api/v1/documents?corpus_id=public-books')

    assert response.status_code == 422, response.text
    assert (
        response.json()['detail'] == 'document parser returned an invalid format or source locator'
    )
    assert registered.status_code == 200
    assert registered.json() == []


@pytest.mark.asyncio
async def test_document_format_list_requires_an_authenticated_principal(client):
    app.dependency_overrides.pop(get_business_principal, None)

    response = await client.get('/api/v1/documents/formats')

    assert response.status_code == 401


def _synthetic_docx_xml() -> bytes:
    return (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:p><w:r><w:t>Synthetic paragraph.</w:t></w:r></w:p></w:body>'
        b'</w:document>'
    )


def _docx_package(entries: list[tuple[str, bytes]]) -> bytes:
    buffer = BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
            for name, content in entries:
                archive.writestr(name, content)
    return buffer.getvalue()


def _synthetic_docx() -> bytes:
    return _docx_package([('word/document.xml', _synthetic_docx_xml())])


def _empty_body_docx() -> bytes:
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body><w:p><w:r><w:t> \t\u3000 </w:t></w:r></w:p>'
        '<w:sectPr/></w:body></w:document>'
    ).encode()
    return _docx_package([('word/document.xml', document_xml)])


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


def _blank_pdf_pages(page_count: int) -> bytes:
    pdf = fitz.open()
    for _ in range(page_count):
        pdf.new_page()
    content = pdf.tobytes()
    pdf.close()
    return content


def _text_pdf_pages(page_count: int) -> bytes:
    pdf = fitz.open()
    for page_number in range(1, page_count + 1):
        page = pdf.new_page()
        page.insert_text((72, 72), f'Public source text on page {page_number}.')
    content = pdf.tobytes()
    pdf.close()
    return content


def _chunk_profile_pdf() -> bytes:
    pdf = fitz.open()
    for page_number in range(1, 3):
        page = pdf.new_page()
        for line_number in range(36):
            page.insert_text(
                (48, 55 + line_number * 18),
                f'Page {page_number} line {line_number}. '
                'Alpha supports Beta across the northern corridor. '
                'The source describes coordinated movement and communications.',
                fontsize=8,
            )
    content = pdf.tobytes()
    pdf.close()
    return content


async def _upload_chunk_profile_document(client) -> tuple[str, bytes]:
    content = _chunk_profile_pdf()
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('profile.pdf', content, 'application/pdf')},
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id'], content


@pytest.mark.asyncio
async def test_business_api_requires_bearer_token():
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        response = await value.get('/api/v1/health')

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_business_api_authenticates_persisted_users_and_hides_schema(monkeypatch, tmp_path):
    monkeypatch.setenv('BUSINESS_DATABASE_PATH', str(tmp_path / 'business.db'))
    monkeypatch.setenv('BUSINESS_STORAGE_PATH', str(tmp_path / 'documents'))
    monkeypatch.setenv('BUSINESS_AUTH_BOOTSTRAP_USERNAME', 'reader')
    monkeypatch.setenv('BUSINESS_AUTH_BOOTSTRAP_PASSWORD', 'reader-test-password-2026')
    monkeypatch.setenv('OPENAI_API_KEY', 'test-placeholder')
    get_settings.cache_clear()
    get_business_repository.cache_clear()
    get_business_user_store.cache_clear()
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
            login = await value.post(
                '/api/v1/auth/login',
                json={
                    'username': 'reader',
                    'password': 'reader-test-password-2026',
                },
            )
            admin_headers = {'Authorization': f'Bearer {login.json()["access_token"]}'}
            created = await value.post(
                '/api/v1/users',
                headers=admin_headers,
                json={
                    'username': 'book-preparer',
                    'password': 'book-preparer-password',
                    'roles': ['data_preparer'],
                    'corpus_ids': ['public-books'],
                    'graph_scopes': ['public-books-graph'],
                },
            )
            scoped_login = await value.post(
                '/api/v1/auth/login',
                json={
                    'username': 'book-preparer',
                    'password': 'book-preparer-password',
                },
            )
            headers = {'Authorization': f'Bearer {scoped_login.json()["access_token"]}'}
            identity = await value.get('/api/v1/me', headers=headers)
            scoped_documents = await value.get(
                '/api/v1/documents',
                params={'corpus_id': 'public-books'},
                headers=headers,
            )
            unassigned_documents = await value.get(
                '/api/v1/documents',
                params={'corpus_id': 'private-books'},
                headers=headers,
            )
            disabled = await value.patch(
                f'/api/v1/users/{created.json()["user_id"]}',
                headers=admin_headers,
                json={
                    'is_active': False,
                    'password': 'a-new-book-preparer-password',
                },
            )
            revoked_session = await value.get('/api/v1/me', headers=headers)
            audit_rows = (
                get_business_repository()
                ._connection.execute(
                    'SELECT action, details_json FROM audit_events '
                    "WHERE action IN ('business_user_created', 'business_user_updated') "
                    'ORDER BY event_id'
                )
                .fetchall()
            )
            logout = await value.post('/api/v1/auth/logout', headers=admin_headers)
            expired_admin_session = await value.get('/api/v1/me', headers=admin_headers)
            docs = await value.get('/docs')
    finally:
        get_business_repository().close()
        get_business_repository.cache_clear()
        get_document_store().close()
        get_document_store.cache_clear()
        get_business_user_store().close()
        get_business_user_store.cache_clear()
        get_settings.cache_clear()

    assert login.status_code == 200
    assert created.status_code == 201
    assert scoped_login.status_code == 200
    assert identity.status_code == 200
    assert identity.json()['subject'] == 'book-preparer'
    assert identity.json()['roles'] == ['data_preparer']
    assert identity.json()['corpus_ids'] == ['public-books']
    assert identity.json()['graph_scopes'] == ['public-books-graph']
    assert scoped_documents.status_code == 200
    assert scoped_documents.json() == []
    assert unassigned_documents.status_code == 403
    assert disabled.status_code == 200
    assert revoked_session.status_code == 401
    assert [row['action'] for row in audit_rows] == [
        'business_user_created',
        'business_user_updated',
    ]
    assert 'book-preparer-password' not in audit_rows[0]['details_json']
    assert 'password' not in audit_rows[0]['details_json']
    assert 'a-new-book-preparer-password' not in audit_rows[1]['details_json']
    assert 'password_reset' in audit_rows[1]['details_json']
    assert logout.status_code == 204
    assert expired_admin_session.status_code == 401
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
    assert document['integrity_report'] == {
        'algorithm_version': '3',
        'declared_page_count': 1,
        'declared_page_count_verified': True,
        'parsed_page_count': 1,
        'missing_pages': [],
        'duplicate_text_pages': [],
        'empty_text_pages': [],
        'failed_pages': [],
        'visual_pages': [],
        'unresolved_visual_pages': [],
        'structure_complete': True,
    }

    page_image = await client.get(f'/api/v1/documents/{document["document_id"]}/pages/1/image')
    assert page_image.status_code == 200
    assert page_image.headers['content-type'] == 'image/png'
    assert page_image.headers['cache-control'] == 'private, no-store'
    assert page_image.headers['x-content-type-options'] == 'nosniff'
    assert page_image.headers['referrer-policy'] == 'no-referrer'
    assert page_image.headers['x-frame-options'] == 'DENY'
    assert page_image.content.startswith(b'\x89PNG\r\n\x1a\n')
    missing_page = await client.get(f'/api/v1/documents/{document["document_id"]}/pages/2/image')
    assert missing_page.status_code == 404


@pytest.mark.asyncio
async def test_pdf_upload_marks_truncated_trailing_page_failed_and_reports_it(client):
    content = _text_pdf_pages(2)
    truncated = content[: len(content) // 2]
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Publicly available publication',
        },
        files={'file': ('truncated.pdf', truncated, 'application/pdf')},
    )

    assert response.status_code == 201, response.text
    document = response.json()
    assert document['parse_status'] == 'parsed'
    assert document['page_count'] == 2
    assert document['unresolved_pages'] == [2]
    assert document['integrity_report']['empty_text_pages'] == [2]
    assert document['integrity_report']['failed_pages'] == [2]
    assert document['integrity_report']['missing_pages'] == []
    assert document['integrity_report']['structure_complete'] is True

    detail = await client.get(f'/api/v1/documents/{document["document_id"]}')
    assert detail.status_code == 200, detail.text
    pages = detail.json()['pages']
    assert [page['page_number'] for page in pages] == [1, 2]
    assert 'Public source text on page 1' in pages[0]['text']
    assert pages[0]['ocr_status'] == 'not_required'
    assert pages[1]['text'] == ''
    assert pages[1]['ocr_status'] == 'failed'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('file_name', 'content', 'content_type'),
    [
        ('empty.txt', b'', 'text/plain'),
        ('spaces.txt', b' \t\r\n', 'text/plain'),
        ('unicode-whitespace.md', '\u00a0\u2003\u3000\n'.encode(), 'text/markdown'),
        ('empty-body.html', b'<html><body></body></html>', 'text/html'),
        ('blank.html', b' \n\t ', 'text/html'),
        (
            'empty-body.docx',
            _empty_body_docx(),
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        ),
    ],
    ids=[
        'zero-bytes',
        'ascii-whitespace',
        'unicode-whitespace',
        'empty-html-body',
        'ascii-html-whitespace',
        'empty-docx-body',
    ],
)
async def test_document_registration_rejects_empty_text_documents(
    client, document_store, job_queue, file_name, content, content_type
):
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': (file_name, content, content_type)},
    )

    assert response.status_code == 422, response.text
    assert response.json() == {'detail': EMPTY_DOCUMENT_ERROR}
    assert document_store.list() == []
    assert list(document_store.storage_path.iterdir()) == []
    assert job_queue.list_jobs(job_type='document_ingest') == []


@pytest.mark.asyncio
async def test_minimal_text_html_and_pdf_uploads_preserve_content_metadata_and_scope(
    client, document_store
):
    uploads = (
        (
            'minimal.txt',
            b'A',
            'text/plain',
            'txt',
            0,
        ),
        (
            'minimal.md',
            b'B',
            'text/markdown',
            'md',
            0,
        ),
        (
            'minimal.html',
            b'<p>C</p>',
            'text/html',
            'html',
            0,
        ),
        (
            'minimal.pdf',
            _text_pdf(),
            'application/pdf',
            'pdf',
            1,
        ),
    )
    for index, (file_name, content, content_type, source_format, page_count) in enumerate(uploads):
        response = await client.post(
            '/api/v1/documents',
            params={
                'corpus_id': 'public-books',
                'group_id': 'public-books-graph',
                'title': f'Minimal source {index}',
                'author': 'Synthetic author',
                'source_url': f'https://sources.example/{file_name}',
                'authorization_note': 'Synthetic authorization',
                'usage_note': 'Synthetic usage',
            },
            files={'file': (file_name, content, content_type)},
        )

        assert response.status_code == 201, response.text
        summary = response.json()
        assert summary['source_format'] == source_format
        assert summary['page_count'] == page_count
        assert summary['source_block_count'] >= 1
        assert summary['chunk_count'] >= 1
        assert summary['title'] == f'Minimal source {index}'
        assert summary['author'] == 'Synthetic author'
        assert summary['source_url'] == f'https://sources.example/{file_name}'
        assert summary['authorization_note'] == 'Synthetic authorization'
        assert summary['usage_note'] == 'Synthetic usage'
        assert summary['corpus_id'] == 'public-books'
        assert summary['group_id'] == 'public-books-graph'
        stored = document_store.get(summary['document_id'])
        assert stored is not None
        assert document_store.read_original(stored.document_id) == content
        assert stored.chunks
        assert stored.source_blocks


@pytest.mark.asyncio
async def test_zero_chunk_image_only_pdf_remains_registrable_but_cannot_ingest(
    client, document_store, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Image-only PDF remains reviewable',
        },
        files={'file': ('image-only.pdf', _blank_pdf(), 'application/pdf')},
    )

    assert uploaded.status_code == 201, uploaded.text
    summary = uploaded.json()
    assert summary['source_format'] == 'pdf'
    assert summary['page_count'] == 1
    assert summary['source_block_count'] == 0
    assert summary['chunk_count'] == 0
    stored = document_store.get(summary['document_id'])
    assert stored is not None
    assert stored.chunks == []

    denied = await client.post(f'/api/v1/documents/{summary["document_id"]}/ingest')
    assert denied.status_code == 422
    assert denied.json() == {'detail': 'document has no extractable text chunks'}
    assert job_queue.list_jobs(job_type='document_ingest') == []

    with pytest.raises(DocumentIngestionPreconditionError) as exc_info:
        document_store.claim_ingestion(summary['document_id'], allow_unresolved_pages=False)
    assert exc_info.value.status_code == 422
    assert 'no extractable text chunks' in str(exc_info.value)


@pytest.mark.asyncio
async def test_page_image_rejects_stored_pdf_not_matching_registered_digest(client, document_store):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _text_pdf(), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    document = document_store.get(document_id)
    assert document is not None
    replacement = _blank_pdf()
    assert sha256_bytes(replacement) != document.file_sha256
    (document_store.storage_path / document.storage_key).write_bytes(replacement)

    response = await client.get(f'/api/v1/documents/{document_id}/pages/1/image')

    assert response.status_code == 409, response.text
    assert document.file_sha256 not in response.text
    assert document.storage_key not in response.text


@pytest.mark.parametrize('digest', [None, ''])
@pytest.mark.asyncio
async def test_page_image_rejects_missing_registered_digest(
    client, document_store, monkeypatch, digest
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _blank_pdf(), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    document = document_store.get(document_id)
    assert document is not None
    corrupted = document.model_copy(update={'file_sha256': digest})
    original_get = document_store.get
    monkeypatch.setattr(
        document_store,
        'get',
        lambda requested_id: corrupted
        if requested_id == document_id
        else original_get(requested_id),
    )

    response = await client.get(f'/api/v1/documents/{document_id}/pages/1/image')

    assert response.status_code == 409, response.text
    assert document.storage_key not in response.text


@pytest.mark.parametrize('digest', [None, ''])
@pytest.mark.asyncio
async def test_batch_page_enrichment_worker_rejects_missing_registered_digest(
    client, document_store, monkeypatch, digest
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _blank_pdf(), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    document = document_store.get(document_id)
    assert document is not None
    corrupted = document.model_copy(update={'file_sha256': digest})
    original_get = document_store.get
    monkeypatch.setattr(
        document_store,
        'get',
        lambda requested_id: corrupted
        if requested_id == document_id
        else original_get(requested_id),
    )
    calls = {'parser': 0, 'enricher': 0}

    class Parser:
        def __init__(self):
            calls['parser'] += 1
            raise RuntimeError('parser must not run without a registered source digest')

    class Enricher:
        def __init__(self, **_kwargs):
            calls['enricher'] += 1

    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)

    with pytest.raises(ValueError, match='stored PDF'):
        await enrich_document_pages_work(
            document_id,
            [1],
            document_store,
            model_id='vision-test-model',
            api_key='test-key',
            base_url=None,
            job_id='missing-digest-job',
            lease_token='missing-digest-lease',
            page_concurrency=1,
            check_cancelled=lambda: None,
            on_progress=lambda _stage, _progress, _detail: None,
        )

    assert calls == {'parser': 0, 'enricher': 0}


@pytest.mark.asyncio
async def test_page_image_rejects_misbound_document_record_after_scope(client, document_store):
    original = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _text_pdf(), 'application/pdf')},
    )
    other = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('other.pdf', _blank_pdf(), 'application/pdf')},
    )
    assert original.status_code == 201, original.text
    assert other.status_code == 201, other.text
    requested_id = original.json()['document_id']
    other_document = document_store.get(other.json()['document_id'])
    assert other_document is not None
    _misbind_stored_document(document_store, requested_id, other_document)

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='wrong-corpus-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'other-corpus'},
        graph_scopes={'public-books-graph'},
    )
    denied = await client.get(f'/api/v1/documents/{requested_id}/pages/1/image')
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    response = await client.get(f'/api/v1/documents/{requested_id}/pages/1/image')

    assert denied.status_code == 403
    assert response.status_code == 409, response.text
    assert other_document.file_sha256 not in response.text
    assert other_document.storage_key not in response.text


def _quadrant_pdf(
    *, rotation: int = 0, cropbox: tuple[float, float, float, float] | None = None
) -> bytes:
    pdf = fitz.open()
    page = pdf.new_page(width=200, height=100)
    page.draw_rect(fitz.Rect(0, 0, 100, 50), fill=(1, 0, 0), color=None)
    page.draw_rect(fitz.Rect(100, 0, 200, 50), fill=(0, 1, 0), color=None)
    page.draw_rect(fitz.Rect(0, 50, 100, 100), fill=(0, 0, 1), color=None)
    page.draw_rect(fitz.Rect(100, 50, 200, 100), fill=(1, 1, 0), color=None)
    if cropbox is not None:
        page.set_cropbox(fitz.Rect(*cropbox))
    if rotation:
        page.set_rotation(rotation)
    content = pdf.tobytes()
    pdf.close()
    return content


def _huge_page_pdf() -> bytes:
    pdf = fitz.open()
    pdf.new_page(width=4000, height=4000)
    content = pdf.tobytes()
    pdf.close()
    return content


def _png_sample(content: bytes, x_fraction: float, y_fraction: float) -> tuple[int, ...]:
    pixmap = fitz.Pixmap(content)
    x = min(pixmap.width - 1, max(0, int(pixmap.width * x_fraction)))
    y = min(pixmap.height - 1, max(0, int(pixmap.height * y_fraction)))
    index = y * pixmap.stride + x * pixmap.n
    return tuple(pixmap.samples[index : index + pixmap.n])


async def _upload_pdf(client, content: bytes, name: str) -> str:
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': (name, content, 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    return uploaded.json()['document_id']


@pytest.mark.asyncio
async def test_page_image_region_renders_clipped_png_without_persisting_metadata(
    client, document_store
):
    document_id = await _upload_pdf(client, _quadrant_pdf(), 'regions.pdf')
    detail_before = (await client.get(f'/api/v1/documents/{document_id}')).json()

    full_page = await client.get(f'/api/v1/documents/{document_id}/pages/1/image')
    region = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': '0,0,0.5,0.5'},
    )

    for response in (full_page, region):
        assert response.status_code == 200, response.text
        assert response.headers['content-type'] == 'image/png'
        assert response.headers['cache-control'] == 'private, no-store'
        assert response.content.startswith(b'\x89PNG\r\n\x1a\n')
    assert region.content != full_page.content
    assert _png_sample(region.content, 0.5, 0.5) == (255, 0, 0)
    assert _png_sample(full_page.content, 0.25, 0.25) == (255, 0, 0)
    region_pixmap = fitz.Pixmap(region.content)
    full_pixmap = fitz.Pixmap(full_page.content)
    assert region_pixmap.width < full_pixmap.width
    assert region_pixmap.height < full_pixmap.height
    # Rendering a region is a read: the stored document and its metadata stay put.
    assert (await client.get(f'/api/v1/documents/{document_id}')).json() == detail_before
    assert document_store.get(document_id) is not None


@pytest.mark.asyncio
async def test_page_image_region_uses_display_coordinates_for_rotated_page(client):
    document_id = await _upload_pdf(client, _quadrant_pdf(rotation=90), 'rotated.pdf')

    full_page = await client.get(f'/api/v1/documents/{document_id}/pages/1/image')
    top_left = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': '0,0,0.5,0.5'},
    )

    assert full_page.status_code == 200, full_page.text
    assert top_left.status_code == 200, top_left.text
    # Display coordinates: the top-left region of a rotated page is the
    # top-left part of the rotated image, not of the unrotated media box.
    assert _png_sample(top_left.content, 0.5, 0.5) == _png_sample(full_page.content, 0.25, 0.25)
    full_pixmap = fitz.Pixmap(full_page.content)
    region_pixmap = fitz.Pixmap(top_left.content)
    assert (region_pixmap.width, region_pixmap.height) == (
        full_pixmap.width // 2,
        full_pixmap.height // 2,
    )


@pytest.mark.asyncio
async def test_page_image_region_uses_cropped_display_rectangle(client):
    document_id = await _upload_pdf(
        client,
        _quadrant_pdf(cropbox=(50, 25, 150, 75)),
        'cropped.pdf',
    )

    top_left = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': '0,0,0.5,0.5'},
    )
    bottom_right = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': '0.5,0.5,1,1'},
    )

    assert top_left.status_code == 200, top_left.text
    assert bottom_right.status_code == 200, bottom_right.text
    assert _png_sample(top_left.content, 0.5, 0.5) == (255, 0, 0)
    assert _png_sample(bottom_right.content, 0.5, 0.5) == (255, 255, 0)


@pytest.mark.parametrize(
    'region',
    [
        '',
        '0.1,0.2,0.8',
        'nan,0,1,1',
        '0.5,0.1,0.5,0.9',
        '0.8,0.2,0.4,0.5',
        '-0.1,0,0.5,0.5',
        '0,0,1.1,1',
    ],
)
@pytest.mark.asyncio
async def test_page_image_region_rejects_invalid_rectangle(client, region):
    document_id = await _upload_pdf(client, _text_pdf(), 'invalid-region.pdf')

    response = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': region},
    )

    assert response.status_code == 422, response.text
    assert response.json()['detail'] == PAGE_REGION_INVALID_ERROR


@pytest.mark.asyncio
async def test_page_image_region_rejects_oversized_pixel_request(client):
    document_id = await _upload_pdf(client, _huge_page_pdf(), 'huge-page.pdf')

    oversized = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': '0,0,1,1'},
    )
    small = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': '0,0,0.01,0.01'},
    )

    assert oversized.status_code == 422, oversized.text
    assert oversized.json()['detail'] == PAGE_REGION_TOO_LARGE_ERROR
    assert small.status_code == 200, small.text
    assert small.headers['cache-control'] == 'private, no-store'


@pytest.mark.asyncio
async def test_page_image_rejects_oversized_full_page_render(client):
    document_id = await _upload_pdf(client, _huge_page_pdf(), 'huge-full-page.pdf')

    oversized = await client.get(f'/api/v1/documents/{document_id}/pages/1/image')
    small = await client.get(
        f'/api/v1/documents/{document_id}/pages/1/image',
        params={'region': '0,0,0.01,0.01'},
    )

    assert oversized.status_code == 422, oversized.text
    assert oversized.json()['detail'] == PAGE_RENDER_TOO_LARGE_ERROR
    # The same page stays viewable through a bounded region request.
    assert small.status_code == 200, small.text


@pytest.mark.asyncio
async def test_page_enrichment_rejects_oversized_page_and_records_failure(
    client, document_store, monkeypatch
):
    class UncallableEnricher:
        def __init__(self, **_kwargs):
            pass

        def enrich(self, **_kwargs):
            raise AssertionError('an oversized page must not reach the enricher')

    monkeypatch.setattr(
        documents_router_module,
        'get_settings',
        lambda: SimpleNamespace(
            model_name='vision-test-model', openai_api_key='test-key', openai_base_url=None
        ),
    )
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', UncallableEnricher)
    document_id = await _upload_pdf(client, _huge_page_pdf(), 'huge-enrichment.pdf')

    response = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')

    assert response.status_code == 422, response.text
    assert response.json()['detail'] == PAGE_RENDER_TOO_LARGE_ERROR
    stored_page = document_store.get(document_id).pages[0]
    assert stored_page.ocr_status == 'failed'


@pytest.mark.asyncio
async def test_page_image_region_keeps_scope_and_digest_checks(client, document_store):
    document_id = await _upload_pdf(client, _quadrant_pdf(), 'scoped-region.pdf')
    url = f'/api/v1/documents/{document_id}/pages/1/image'
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='wrong-corpus-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'other-corpus'},
        graph_scopes={'public-books-graph'},
    )
    denied_corpus = await client.get(url, params={'region': '0,0,0.5,0.5'})
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='wrong-graph-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'public-books'},
        graph_scopes={'other-graph'},
    )
    denied_graph = await client.get(url, params={'region': '0,0,0.5,0.5'})
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    missing_page = await client.get(
        f'/api/v1/documents/{document_id}/pages/2/image',
        params={'region': '0,0,0.5,0.5'},
    )
    document = document_store.get(document_id)
    assert document is not None
    (document_store.storage_path / document.storage_key).write_bytes(_blank_pdf())
    mismatched = await client.get(url, params={'region': '0,0,0.5,0.5'})

    assert denied_corpus.status_code == 403
    assert denied_graph.status_code == 403
    assert missing_page.status_code == 404
    assert mismatched.status_code == 409, mismatched.text
    assert document.file_sha256 not in mismatched.text
    assert document.storage_key not in mismatched.text


@pytest.mark.asyncio
async def test_document_chunk_endpoint_returns_full_authorized_source_chunk(client):
    text = 'The cited source continues beyond the short search preview. ' * 100
    uploaded = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={'file': ('long-evidence.txt', text, 'text/plain')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    detail = await client.get(f'/api/v1/documents/{document_id}')
    chunks = detail.json()['chunks']
    assert len(chunks) > 1

    response = await client.post(
        f'/api/v1/documents/{document_id}/chunks/lookup',
        json={'chunk_ids': [chunk['chunk_id'] for chunk in chunks]},
    )

    assert response.status_code == 200, response.text
    assert len(response.json()) == len(chunks)
    assert len(chunks[0]['text']) > 1_000
    assert response.json()[0]['text'] == chunks[0]['text']
    assert response.json()[0]['text_sha256'] == chunks[0]['text_sha256']
    missing = await client.post(
        f'/api/v1/documents/{document_id}/chunks/lookup',
        json={'chunk_ids': ['missing-chunk']},
    )
    assert missing.status_code == 404
    for corpus_ids, graph_scopes in [
        ({'other-books'}, {'public-books-graph'}),
        ({'public-books'}, {'other-books-graph'}),
    ]:
        app.dependency_overrides[get_business_principal] = (
            lambda c=corpus_ids, g=graph_scopes: BusinessPrincipal(
                subject='out-of-scope-reader',
                roles={BusinessRole.READ_ONLY},
                corpus_ids=c,
                graph_scopes=g,
            )
        )
        denied = await client.post(
            f'/api/v1/documents/{document_id}/chunks/lookup',
            json={'chunk_ids': [chunks[0]['chunk_id']]},
        )
        assert denied.status_code == 403


def _stored_document_payload(document_store, document_id: str) -> str:
    return document_store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?',
        (document_id,),
    ).fetchone()['payload']


def _misbind_stored_document(document_store, document_id: str, document: StoredDocument) -> None:
    document_store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (document.model_dump_json(), document_id),
    )
    document_store._connection.commit()


@pytest.mark.asyncio
async def test_document_chunk_lookup_rejects_misbound_document_record_after_scope(
    client, document_store
):
    first = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('first-evidence.txt', 'First source text. ' * 100, 'text/plain')},
    )
    second = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={
            'file': (
                'second-evidence.txt',
                'RESTRICTED_MISBOUND_TEXT_91c2 ' * 100,
                'text/plain',
            )
        },
    )
    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text
    requested_id = first.json()['document_id']
    other = document_store.get(second.json()['document_id'])
    assert other is not None
    _misbind_stored_document(document_store, requested_id, other)
    payload_before = _stored_document_payload(document_store, requested_id)
    requested_ids = [chunk.chunk_id for chunk in other.chunks]

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='wrong-graph-reader',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'public-books'},
        graph_scopes={'other-graph'},
    )
    denied = await client.post(
        f'/api/v1/documents/{requested_id}/chunks/lookup',
        json={'chunk_ids': requested_ids},
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    response = await client.post(
        f'/api/v1/documents/{requested_id}/chunks/lookup',
        json={'chunk_ids': requested_ids},
    )

    assert denied.status_code == 403
    assert response.status_code == 409, response.text
    assert 'RESTRICTED_MISBOUND_TEXT_91c2' not in response.text
    assert _stored_document_payload(document_store, requested_id) == payload_before


@pytest.mark.asyncio
async def test_document_chunk_lookup_preserves_order_for_legacy_text_document(
    client, document_store
):
    source_text = (
        'The cited source continues beyond the short search preview. 证据摘录持续保留。 ' * 100
    )
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('legacy-evidence.txt', source_text, 'text/plain')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    document = document_store.get(document_id)
    assert document is not None
    assert len(document.chunks) > 1
    legacy = document.model_copy(
        update={
            'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION,
            'chunks': [
                chunk.model_copy(
                    update={'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION}
                )
                for chunk in document.chunks
            ],
        }
    )
    document_store.update(legacy)
    payload_before = _stored_document_payload(document_store, document_id)
    requested_ids = [chunk.chunk_id for chunk in reversed(legacy.chunks)]

    response = await client.post(
        f'/api/v1/documents/{document_id}/chunks/lookup',
        json={'chunk_ids': requested_ids},
    )

    assert response.status_code == 200, response.text
    returned = response.json()
    assert [chunk['chunk_id'] for chunk in returned] == requested_ids
    assert [chunk['text'] for chunk in returned] == [
        chunk.text for chunk in reversed(legacy.chunks)
    ]
    assert [chunk['text_sha256'] for chunk in returned] == [
        chunk.text_sha256 for chunk in reversed(legacy.chunks)
    ]
    assert _stored_document_payload(document_store, document_id) == payload_before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'corruption',
    [
        'digest',
        'document_id',
        'corpus_id',
        'group_id',
        'blank_text',
        'duplicate_chunk_id',
    ],
)
async def test_document_chunk_lookup_rejects_corrupted_stored_chunks(
    client, document_store, corruption
):
    source_text = 'RESTRICTED_SOURCE_TEXT_7f3a ' * 200
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('corrupted-evidence.txt', source_text, 'text/plain')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    document = document_store.get(document_id)
    assert document is not None
    assert len(document.chunks) > 1
    first, second = document.chunks[0], document.chunks[1]
    if corruption == 'duplicate_chunk_id':
        replacement = second.model_copy(update={'chunk_id': first.chunk_id})
        chunks = [first, replacement, *document.chunks[2:]]
        requested_ids = [first.chunk_id]
    else:
        updates = {
            'digest': {'text_sha256': '0' * 64},
            'document_id': {'document_id': 'other-document'},
            'corpus_id': {'corpus_id': 'other-corpus'},
            'group_id': {'group_id': 'other-graph'},
            'blank_text': {
                'text': ' \n\t ',
                'text_sha256': sha256_bytes(b' \n\t '),
            },
        }[corruption]
        chunks = [first.model_copy(update=updates), *document.chunks[1:]]
        requested_ids = [second.chunk_id, first.chunk_id]
    document_store.update(document.model_copy(update={'chunks': chunks}))
    payload_before = _stored_document_payload(document_store, document_id)

    response = await client.post(
        f'/api/v1/documents/{document_id}/chunks/lookup',
        json={'chunk_ids': requested_ids},
    )

    assert response.status_code == 409, response.text
    assert 'RESTRICTED_SOURCE_TEXT_7f3a' not in response.text
    assert _stored_document_payload(document_store, document_id) == payload_before


@pytest.mark.asyncio
async def test_document_chunk_lookup_checks_not_found_and_scope_before_integrity(
    client, document_store
):
    source_text = 'RESTRICTED_SOURCE_TEXT_7f3a ' * 100
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('scoped-evidence.txt', source_text, 'text/plain')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    document = document_store.get(document_id)
    assert document is not None
    first = document.chunks[0]
    document_store.update(
        document.model_copy(
            update={
                'chunks': [
                    first.model_copy(update={'text_sha256': '0' * 64}),
                    *document.chunks[1:],
                ]
            }
        )
    )

    missing_document = await client.post(
        '/api/v1/documents/missing-document/chunks/lookup',
        json={'chunk_ids': [first.chunk_id]},
    )
    missing_chunk = await client.post(
        f'/api/v1/documents/{document_id}/chunks/lookup',
        json={'chunk_ids': ['missing-chunk']},
    )

    assert missing_document.status_code == 404
    assert missing_chunk.status_code == 404
    for corpus_ids, graph_scopes in [
        ({'other-books'}, {'public-books-graph'}),
        ({'public-books'}, {'other-books-graph'}),
    ]:
        app.dependency_overrides[get_business_principal] = (
            lambda c=corpus_ids, g=graph_scopes: BusinessPrincipal(
                subject='out-of-scope-reader',
                roles={BusinessRole.READ_ONLY},
                corpus_ids=c,
                graph_scopes=g,
            )
        )
        denied = await client.post(
            f'/api/v1/documents/{document_id}/chunks/lookup',
            json={'chunk_ids': [first.chunk_id]},
        )
        assert denied.status_code == 403
        assert 'RESTRICTED_SOURCE_TEXT_7f3a' not in denied.text


@pytest.mark.asyncio
async def test_markdown_upload_preserves_section_and_block_provenance(client):
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Publicly available publication',
            'chunk_min_characters': 120,
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 64,
        },
        files={
            'file': (
                'book.md',
                '# Fleet doctrine\n\nAlpha supports Beta.\n',
                'text/markdown',
            )
        },
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    assert summary['source_format'] == 'md'
    assert summary['page_count'] == 0
    assert summary['source_block_count'] == 2
    assert summary['chunk_count'] == 1
    assert summary['chunk_min_characters'] == 120
    assert summary['chunk_max_characters'] == 512
    assert summary['chunk_overlap_characters'] == 64
    assert summary['integrity_report']['structure_complete'] is True

    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    chunk = detail.json()['chunks'][0]
    assert chunk['page_start'] is None
    assert chunk['source_locators'][0]['section_path'] == ['Fleet doctrine']
    assert chunk['source_locators'][0]['block_start'] == 0
    assert detail.json()['chunk_max_characters'] == 512
    assert detail.json()['chunk_min_characters'] == 120
    assert detail.json()['chunk_overlap_characters'] == 64

    page_enrichment = await client.post(
        f'/api/v1/documents/{summary["document_id"]}/page-enrichment-jobs', json={}
    )
    assert page_enrichment.status_code == 422


@pytest.mark.asyncio
async def test_markdown_upload_applies_fidelity_rules_and_preserves_source_bytes(
    client, document_store
):
    source = (
        b'Fleet Overview\n'
        b'==============\n\n'
        b'> Quoted [Alpha](https://example.test) with ![chart](chart.png).\n\n'
        b'- Alpha acts\n'
        b'  and reports readiness.\n\n'
        b'# C#\n\n'
        b'```text\n'
        b'# literal [link](https://example.test)\n'
        b'```\n'
    )
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic benign fixture',
        },
        files={'file': ('notes.md', source, 'text/markdown')},
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    assert summary['source_format'] == 'md'
    assert summary['file_sha256'] == sha256_bytes(source)
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert document.parser_version == 'markdown-structure-v4'
    assert (document_store.storage_path / document.storage_key).read_bytes() == source

    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    blocks = detail.json()['source_blocks']
    assert [(block['block_type'], block['text'], block['section_path']) for block in blocks] == [
        ('heading', 'Fleet Overview', ['Fleet Overview']),
        ('paragraph', 'Quoted Alpha with chart.', ['Fleet Overview']),
        ('list_item', '- Alpha acts\n  and reports readiness.', ['Fleet Overview']),
        ('heading', 'C#', ['C#']),
        ('code_block', '# literal [link](https://example.test)', ['C#']),
    ]
    for block in blocks:
        locator = block['locator']
        assert locator['section_path'] == block['section_path']
        assert locator['char_start'] == 0
        assert locator['char_end'] == len(block['text'])


@pytest.mark.asyncio
async def test_markdown_upload_scopes_blockquote_headings_and_fences(client, document_store):
    source = (
        b'# Outer Section\n\n'
        b'> ## Quoted Heading\n'
        b'> ```text\n'
        b'> quoted code\n'
        b'After quote prose.\n\n'
        b'Inline `alpha ``` [kept](https://example.test) beta` stays literal.\n'
    )
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic benign fixture',
        },
        files={'file': ('blockquote.md', source, 'text/markdown')},
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    assert summary['source_format'] == 'md'
    assert summary['file_sha256'] == sha256_bytes(source)
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert document.parser_version == 'markdown-structure-v4'
    assert (document_store.storage_path / document.storage_key).read_bytes() == source

    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    blocks = detail.json()['source_blocks']
    assert [(block['block_type'], block['text'], block['section_path']) for block in blocks] == [
        ('heading', 'Outer Section', ['Outer Section']),
        ('heading', 'Quoted Heading', ['Outer Section', 'Quoted Heading']),
        ('code_block', 'quoted code', ['Outer Section', 'Quoted Heading']),
        ('paragraph', 'After quote prose.', ['Outer Section']),
        (
            'paragraph',
            'Inline `alpha ``` [kept](https://example.test) beta` stays literal.',
            ['Outer Section'],
        ),
    ]
    for block in blocks:
        locator = block['locator']
        assert locator['section_path'] == block['section_path']
        assert locator['char_start'] == 0
        assert locator['char_end'] == len(block['text'])


@pytest.mark.asyncio
async def test_markdown_upload_structures_frontmatter_and_normalizes_references(
    client, document_store
):
    source = (
        b'---\n'
        b'title: Fleet Handbook\n'
        b'tags:\n'
        b'  - alpha\n'
        b'---\n'
        b'# Fleet\n\n'
        b'Read [the handbook][hb] and note[^1].\n\n'
        b'<div class="callout">Embedded <span>HTML</span></div>\n\n'
        b'[hb]: https://example.test/handbook\n'
        b'[^1]: Kept note text.\n'
    )
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic benign fixture',
        },
        files={'file': ('handbook.md', source, 'text/markdown')},
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    assert summary['source_format'] == 'md'
    assert summary['file_sha256'] == sha256_bytes(source)
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert document.parser_version == 'markdown-structure-v4'
    assert (document_store.storage_path / document.storage_key).read_bytes() == source

    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    blocks = detail.json()['source_blocks']
    assert [(block['block_type'], block['text'], block['section_path']) for block in blocks] == [
        ('paragraph', 'title: Fleet Handbook', []),
        ('paragraph', 'tags:', []),
        ('paragraph', '- alpha', []),
        ('heading', 'Fleet', ['Fleet']),
        ('paragraph', 'Read the handbook and note[1].', ['Fleet']),
        ('paragraph', 'Embedded HTML', ['Fleet']),
        ('paragraph', '[1] Kept note text.', ['Fleet']),
    ]
    for block in blocks:
        locator = block['locator']
        assert locator['section_path'] == block['section_path']
        assert locator['char_start'] == 0
        assert locator['char_end'] == len(block['text'])


@pytest.mark.asyncio
async def test_html_upload_preserves_section_and_table_locators(client):
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'chunk_min_characters': 120,
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 64,
        },
        files={
            'file': (
                'book.html',
                '<h1>Fleet</h1><p>Alpha supports Beta.</p><table><tr><td>Alpha</td><td>Beta</td></tr></table>',
                'text/html',
            )
        },
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    assert summary['source_format'] == 'html'
    assert summary['content_type'] == 'text/html'
    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    blocks = detail.json()['source_blocks']
    assert [block['block_type'] for block in blocks] == ['heading', 'paragraph', 'table_row']
    assert blocks[1]['section_path'] == ['Fleet']
    assert blocks[2]['locator']['table_index'] == 0
    assert blocks[2]['locator']['row_index'] == 0


@pytest.mark.asyncio
async def test_text_upload_records_actual_codec_and_preserves_original_bytes(
    client, document_store
):
    source = b'<meta charset="iso-8859-1"><p>caf\xe9A \x80 \x93quoted\x94</p>'
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic benign fixture',
        },
        files={'file': ('legacy.html', source, 'text/html')},
    )

    assert uploaded.status_code == 201, uploaded.text
    summary = uploaded.json()
    assert summary['source_format'] == 'html'
    assert summary['text_encoding'] == 'cp1252'
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert document.text_encoding == 'cp1252'
    assert (document_store.storage_path / document.storage_key).read_bytes() == source

    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    block = detail.json()['source_blocks'][0]
    assert block['text'] == 'caféA € “quoted”'
    assert block['locator']['char_start'] == 0
    assert block['locator']['char_end'] == len(block['text'])


@pytest.mark.asyncio
async def test_text_upload_decodes_declared_cjk_charset_and_records_codec(client, document_store):
    source_text = '日本語の資料です。'
    source = f'<meta charset="Shift_JIS"><p>{source_text}</p>'.encode('shift_jis')
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic benign fixture',
        },
        files={'file': ('japanese.html', source, 'text/html')},
    )

    assert uploaded.status_code == 201, uploaded.text
    summary = uploaded.json()
    assert summary['source_format'] == 'html'
    assert summary['text_encoding'] == 'shift_jis'
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert document.text_encoding == 'shift_jis'

    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    block = detail.json()['source_blocks'][0]
    assert block['text'] == source_text


@pytest.mark.asyncio
async def test_text_upload_rejects_unknown_declared_charset(client):
    source = b'<meta charset="x-user-defined"><p>' + '公开资料段落。'.encode('gb18030') + b'</p>'
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic benign fixture',
        },
        files={'file': ('unknown-charset.html', source, 'text/html')},
    )

    assert uploaded.status_code == 422, uploaded.text
    assert uploaded.json() == {
        'detail': 'unsupported declared HTML charset; re-save the document as UTF-8 '
        'or declare a supported charset'
    }


@pytest.mark.asyncio
async def test_text_upload_ignores_meta_looking_text_in_attributes_and_raw_contexts(
    client,
    document_store,
):
    source = (
        b'<div title="<meta charset=\'windows-1252\'>">'
        b'<template><meta charset="iso-8859-1"></template>'
        b'<p>caf\xc3\xa9</p></div>'
    )
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Synthetic benign fixture',
        },
        files={'file': ('prose.html', source, 'text/html')},
    )

    assert uploaded.status_code == 201, uploaded.text
    summary = uploaded.json()
    assert summary['source_format'] == 'html'
    assert summary['text_encoding'] == 'utf-8'
    document = document_store.get(summary['document_id'])
    assert document is not None
    assert document.text_encoding == 'utf-8'
    assert (document_store.storage_path / document.storage_key).read_bytes() == source

    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    block = detail.json()['source_blocks'][0]
    assert block['text'] == 'café'
    assert block['locator']['char_start'] == 0
    assert block['locator']['char_end'] == len(block['text'])


@pytest.mark.asyncio
async def test_docx_upload_validates_package_and_maps_parse_errors_to_422(client, monkeypatch):
    async def upload(content: bytes):
        return await client.post(
            '/api/v1/documents',
            params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
            files={
                'file': (
                    'source.docx',
                    content,
                    'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                )
            },
        )

    valid = await upload(_synthetic_docx())
    assert valid.status_code == 201, valid.text
    assert valid.json()['source_format'] == 'docx'
    assert valid.json()['source_block_count'] == 1

    corrupt = await upload(b'PKnot-a-valid-zip-package')
    assert corrupt.status_code == 422
    assert corrupt.json()['detail'] == 'DOCX package is invalid'

    duplicate = await upload(
        _docx_package(
            [
                ('word/document.xml', _synthetic_docx_xml()),
                ('word/document.xml', _synthetic_docx_xml()),
            ]
        )
    )
    assert duplicate.status_code == 422
    assert 'duplicate member names' in duplicate.json()['detail']

    def fail_read(self, name):
        raise RuntimeError(
            "File 'word/document.xml' is encrypted, password required for extraction"
        )

    monkeypatch.setattr(ZipFile, 'read', fail_read)
    encrypted = await upload(_synthetic_docx())
    assert encrypted.status_code == 422
    assert 'encrypted' in encrypted.json()['detail']

    listed = await client.get('/api/v1/documents', params={'corpus_id': 'public-books'})
    assert listed.status_code == 200
    assert [item['document_id'] for item in listed.json()] == [valid.json()['document_id']]


@pytest.mark.asyncio
async def test_docx_header_only_upload_registers_with_part_provenance(client):
    document_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:body><w:sectPr/></w:body></w:document>'
    )
    header_xml = (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        b'<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        b'<w:p><w:r><w:t>Header only notice.</w:t></w:r></w:p></w:hdr>'
    )
    content = _docx_package([('word/document.xml', document_xml), ('word/header1.xml', header_xml)])
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph'},
        files={
            'file': (
                'header-only.docx',
                content,
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            )
        },
    )

    assert response.status_code == 201, response.text
    summary = response.json()
    assert summary['source_format'] == 'docx'
    assert summary['page_count'] == 0
    assert summary['source_block_count'] == 1
    assert summary['chunk_count'] == 1
    detail = await client.get(f'/api/v1/documents/{summary["document_id"]}')
    assert detail.status_code == 200
    payload = detail.json()
    block = payload['source_blocks'][0]
    assert block['text'] == 'Header only notice.'
    assert block['locator']['part_path'] == 'word/header1.xml'
    assert block['locator']['part_role'] == 'header'
    assert block['locator']['char_start'] == 0
    assert block['locator']['char_end'] == len('Header only notice.')
    assert block['locator']['page_start'] is None
    assert block['locator']['page_end'] is None
    chunk = payload['chunks'][0]
    assert chunk['page_start'] is None
    assert chunk['page_end'] is None
    assert chunk['source_locators'][0]['part_path'] == 'word/header1.xml'
    assert chunk['source_locators'][0]['part_role'] == 'header'


@pytest.mark.asyncio
async def test_chunk_profile_preview_is_read_only(client, document_store):
    document_id, _ = await _upload_chunk_profile_document(client)
    before = document_store.get(document_id)
    assert before is not None
    before_payload = document_store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', (document_id,)
    ).fetchone()['payload']

    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )

    after_payload = document_store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', (document_id,)
    ).fetchone()['payload']
    stored = document_store.get(document_id)
    assert preview.status_code == 200, preview.text
    assert len(preview.json()['chunks']) > 1
    assert len(preview.json()['source_blocks_sha256']) == 64
    assert len(preview.json()['preview_sha256']) == 64
    assert preview.json()['chunking_strategy_version'] == CHUNKING_STRATEGY_VERSION
    assert {chunk['chunking_strategy_version'] for chunk in preview.json()['chunks']} == {
        CHUNKING_STRATEGY_VERSION
    }
    assert after_payload == before_payload
    assert stored is not None
    assert stored.chunk_max_characters == 4_000
    assert stored.chunks == before.chunks


@pytest.mark.asyncio
async def test_chunk_profile_adoption_rechunks_without_changing_sources(client, document_store):
    document_id, original_file = await _upload_chunk_profile_document(client)
    before = document_store.get(document_id)
    assert before is not None
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    assert preview.status_code == 200, preview.text

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )

    assert adopted.status_code == 200, adopted.text
    result = document_store.get(document_id)
    assert result is not None
    assert result.chunk_min_characters == 80
    assert result.chunk_max_characters == 256
    assert result.chunk_overlap_characters == 32
    assert result.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
    assert len(result.chunks) == len(preview.json()['chunks']) > len(before.chunks)
    assert {chunk.chunking_strategy_version for chunk in result.chunks} == {
        CHUNKING_STRATEGY_VERSION
    }
    assert result.pages == before.pages
    assert result.source_blocks == before.source_blocks
    assert result.storage_key == before.storage_key
    assert result.file_name == before.file_name
    assert result.file_sha256 == before.file_sha256
    assert document_store.read_original(document_id) == original_file
    for chunk in result.chunks:
        assert chunk.text_sha256 == sha256_bytes(chunk.text.encode())
        assert chunk.source_locators


@pytest.mark.asyncio
async def test_chunk_profile_adoption_rejects_stale_source_digest(client, document_store):
    document_id, _ = await _upload_chunk_profile_document(client)
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    assert preview.status_code == 200, preview.text
    before = document_store.get(document_id)
    assert before is not None
    changed_first_block = before.source_blocks[0].model_copy(
        update={'text': before.source_blocks[0].text + ' OCR update.'}
    )
    document_store.update(
        before.model_copy(
            update={'source_blocks': [changed_first_block, *before.source_blocks[1:]]}
        )
    )

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )

    current = document_store.get(document_id)
    assert adopted.status_code == 409
    assert 'source blocks changed' in adopted.json()['detail']
    assert current is not None
    assert current.chunk_max_characters == before.chunk_max_characters
    assert current.chunks == before.chunks
    assert current.source_blocks[0] == changed_first_block


@pytest.mark.asyncio
async def test_chunk_profile_adoption_rejects_parameters_changed_after_preview(
    client, document_store
):
    document_id, _ = await _upload_chunk_profile_document(client)
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    assert preview.status_code == 200, preview.text

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )

    current = document_store.get(document_id)
    assert adopted.status_code == 409
    assert 'chunk profile changed after preview' in adopted.json()['detail']
    assert current is not None
    assert current.chunk_max_characters == 4_000


@pytest.mark.asyncio
async def test_chunk_profile_adoption_rejects_preview_based_on_old_profile(client, document_store):
    document_id, _ = await _upload_chunk_profile_document(client)
    first_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    stale_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 64,
        },
    )
    assert first_preview.status_code == stale_preview.status_code == 200

    first_adoption = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': first_preview.json()['source_blocks_sha256'],
            'preview_sha256': first_preview.json()['preview_sha256'],
        },
    )
    stale_adoption = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 100,
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 64,
            'source_blocks_sha256': stale_preview.json()['source_blocks_sha256'],
            'preview_sha256': stale_preview.json()['preview_sha256'],
        },
    )

    current = document_store.get(document_id)
    assert first_adoption.status_code == 200, first_adoption.text
    assert stale_adoption.status_code == 409
    assert 'chunk profile changed after preview' in stale_adoption.json()['detail']
    assert current is not None
    assert current.chunk_min_characters == 80
    assert current.chunk_max_characters == 256
    assert current.chunk_overlap_characters == 32


@pytest.mark.asyncio
async def test_chunk_profile_adoption_is_blocked_after_ingestion_claim(client, document_store):
    document_id, _ = await _upload_chunk_profile_document(client)
    preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
    )
    assert preview.status_code == 200, preview.text
    before = document_store.get(document_id)
    assert before is not None
    claimed = document_store.claim_ingestion(document_id, allow_unresolved_pages=True)
    assert claimed is not None
    assert claimed.ingest_status == 'processing'

    adopted = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            'chunk_min_characters': 80,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
            'source_blocks_sha256': preview.json()['source_blocks_sha256'],
            'preview_sha256': preview.json()['preview_sha256'],
        },
    )

    current = document_store.get(document_id)
    assert adopted.status_code == 409
    assert 'before graph ingestion starts' in adopted.json()['detail']
    assert current is not None
    assert current.ingest_status == 'processing'
    assert current.chunk_max_characters == before.chunk_max_characters
    assert current.chunks == before.chunks


@pytest.mark.asyncio
async def test_document_upload_rejects_overlap_not_smaller_than_chunk_length(client):
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Publicly available publication',
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 512,
        },
        files={'file': ('book.md', '# A\n\nAlpha supports Beta.', 'text/markdown')},
    )

    assert response.status_code == 422
    assert 'chunk_min_characters plus chunk_overlap_characters' in response.json()['detail']


@pytest.mark.asyncio
async def test_ingestion_is_blocked_when_integrity_report_has_missing_pages(
    client, document_store, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('incomplete.pdf', _text_pdf_pages(2), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    document = document_store.get(document_id)
    assert document is not None
    pages = document.pages[:1]
    scope = CorpusScope(
        corpus_id=document.corpus_id,
        group_id=document.group_id,
        display_name=document.corpus_id,
    )
    chunks = chunk_pages(pages, scope=scope, parser_version=document.parser_version)
    incomplete = document_store.update(
        document.model_copy(update={'pages': pages, 'chunks': chunks})
    )

    assert incomplete.integrity_report is not None
    assert incomplete.integrity_report.missing_pages == [2]
    response = await client.post(f'/api/v1/documents/{document_id}/ingest')

    assert response.status_code == 409
    assert 'missing pages: [2]' in response.json()['detail']
    assert job_queue.list_jobs(job_type='document_ingest') == []


def test_document_store_migrates_legacy_payloads_to_integrity_reports(tmp_path):
    database_path = str(tmp_path / 'business.db')
    storage_path = str(tmp_path / 'documents')
    document_store = DocumentStore(database_path, storage_path)
    page = PageContent(document_id='legacy-book', page_number=1, text='Legacy source text.')
    scope = CorpusScope(corpus_id='books', group_id='books-graph', display_name='books')
    chunks = chunk_pages([page], scope=scope, parser_version='legacy-parser')
    manifest = DocumentManifest(
        document_id='legacy-book',
        file_name='legacy.pdf',
        file_sha256='a' * 64,
        parser_version='legacy-parser',
        page_count=1,
        status='parsed',
    )
    document_store.save(
        StoredDocument(
            **manifest.model_dump(),
            corpus_id=scope.corpus_id,
            group_id=scope.group_id,
            storage_key='legacy-book.pdf',
            pages=[page],
            chunks=chunks,
        )
    )
    watermark_page = PageContent(
        document_id='old-watermark-report',
        page_number=1,
        text='USN',
        ocr_status='completed',
    )
    watermark_scope = CorpusScope(corpus_id='books', group_id='books-graph', display_name='books')
    watermark_chunks = chunk_pages(
        [watermark_page], scope=watermark_scope, parser_version='legacy-parser'
    )
    watermark_manifest = DocumentManifest(
        document_id='old-watermark-report',
        file_name='watermark.pdf',
        file_sha256='b' * 64,
        parser_version='legacy-parser',
        page_count=1,
        status='parsed',
    )
    document_store.save(
        StoredDocument(
            **watermark_manifest.model_dump(),
            corpus_id=watermark_scope.corpus_id,
            group_id=watermark_scope.group_id,
            storage_key='old-watermark-report.pdf',
            pages=[watermark_page],
            chunks=watermark_chunks,
        )
    )
    legacy_payload = json.loads(
        document_store._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?', ('legacy-book',)
        ).fetchone()['payload']
    )
    del legacy_payload['integrity_report']
    document_store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(legacy_payload), 'legacy-book'),
    )
    old_report_payload = json.loads(
        document_store._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?',
            ('old-watermark-report',),
        ).fetchone()['payload']
    )
    old_report_payload['integrity_report']['algorithm_version'] = '1'
    old_report_payload['integrity_report']['duplicate_text_pages'] = [1]
    document_store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(old_report_payload), 'old-watermark-report'),
    )
    document_store.close()

    migrated_store = DocumentStore(database_path, storage_path)
    migrated = migrated_store.get('legacy-book')
    assert migrated is not None
    assert migrated.integrity_report is not None
    assert migrated.integrity_report.declared_page_count == 1
    assert migrated.integrity_report.declared_page_count_verified is False
    migrated_watermark = migrated_store.get('old-watermark-report')
    assert migrated_watermark is not None
    assert migrated_watermark.integrity_report is not None
    assert migrated_watermark.integrity_report.algorithm_version == '3'
    assert migrated_watermark.integrity_report.duplicate_text_pages == []
    assert migrated_watermark.integrity_report.failed_pages == []
    persisted_payload = json.loads(
        migrated_store._connection.execute(
            'SELECT payload FROM business_documents WHERE document_id = ?', ('legacy-book',)
        ).fetchone()['payload']
    )
    assert persisted_payload['integrity_report']['structure_complete'] is True
    migrated_store.close()


@pytest.mark.asyncio
async def test_pdf_upload_keeps_rights_metadata_optional_and_rejects_duplicate_in_scope(client):
    parameters = {'corpus_id': 'public-books', 'group_id': 'public-books'}
    pdf_content = _text_pdf()
    without_rights_note = await client.post(
        '/api/v1/documents',
        params=parameters,
        files={'file': ('book.pdf', pdf_content, 'application/pdf')},
    )
    duplicate = await client.post(
        '/api/v1/documents',
        params={**parameters, 'authorization_note': 'Open publication'},
        files={'file': ('same-content-different-name.pdf', pdf_content, 'application/pdf')},
    )

    assert without_rights_note.status_code == 201
    stored_document = await client.get(
        f'/api/v1/documents/{without_rights_note.json()["document_id"]}'
    )
    assert stored_document.status_code == 200
    assert stored_document.json()['authorization_note'] == ''
    assert duplicate.status_code == 409
    assert without_rights_note.json()['document_id'] in duplicate.json()['detail']


@pytest.mark.asyncio
async def test_same_source_registers_independently_across_graph_scopes(client, document_store):
    pdf_content = _text_pdf()
    first = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph-a'},
        files={'file': ('book.pdf', pdf_content, 'application/pdf')},
    )
    second = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph-b'},
        files={'file': ('book.pdf', pdf_content, 'application/pdf')},
    )
    duplicate = await client.post(
        '/api/v1/documents',
        params={'corpus_id': 'public-books', 'group_id': 'public-books-graph-a'},
        files={'file': ('renamed.pdf', pdf_content, 'application/pdf')},
    )

    assert first.status_code == 201, first.text
    assert second.status_code == 201, second.text
    first_id = first.json()['document_id']
    second_id = second.json()['document_id']
    assert first_id != second_id
    assert second.json()['group_id'] == 'public-books-graph-b'
    assert duplicate.status_code == 409, duplicate.text
    detail = duplicate.json()['detail']
    assert first_id in detail
    assert second_id not in detail
    assert sorted(path.name for path in document_store.storage_path.iterdir()) == sorted(
        [f'{first_id}.pdf', f'{second_id}.pdf']
    )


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
    profile_values = {
        'chunk_min_characters': 0,
        'chunk_max_characters': 4_000,
        'chunk_overlap_characters': 400,
    }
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
    denied_image = await client.get(f'/api/v1/documents/{document_id}/pages/1/image')
    denied_enrich = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')
    denied_graph_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=profile_values
    )
    denied_graph_adoption = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **profile_values,
            'source_blocks_sha256': 'a' * 64,
            'preview_sha256': 'b' * 64,
        },
    )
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
    denied_corpus_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=profile_values
    )
    denied_corpus_adoption = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **profile_values,
            'source_blocks_sha256': 'a' * 64,
            'preview_sha256': 'b' * 64,
        },
    )

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='read-only',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'public-books'},
        graph_scopes={'public-books-graph'},
    )
    denied_role_preview = await client.post(
        f'/api/v1/documents/{document_id}/chunk-preview', json=profile_values
    )
    denied_role_adoption = await client.put(
        f'/api/v1/documents/{document_id}/chunk-profile',
        json={
            **profile_values,
            'source_blocks_sha256': 'a' * 64,
            'preview_sha256': 'b' * 64,
        },
    )

    assert uploaded.status_code == 201
    assert allowed_list.status_code == 200
    assert [item['document_id'] for item in allowed_list.json()] == [document_id]
    assert allowed_get.status_code == 200
    assert denied_registration.status_code == 403
    assert filtered_list.status_code == 200
    assert filtered_list.json() == []
    assert denied_get.status_code == 403
    assert denied_image.status_code == 403
    assert denied_enrich.status_code == 403
    assert denied_ingest.status_code == 403
    assert denied_corpus_filter.status_code == 403
    assert denied_graph_preview.status_code == 403
    assert denied_graph_adoption.status_code == 403
    assert denied_corpus_preview.status_code == 403
    assert denied_corpus_adoption.status_code == 403
    assert denied_role_preview.status_code == 403
    assert denied_role_adoption.status_code == 403


@pytest.mark.asyncio
async def test_page_enrichment_checks_stored_pdf_digest_before_parsing_or_model(
    client, document_store, monkeypatch
):
    calls = {'parse': 0, 'enrich': 0}

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            calls['parse'] += 1
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            calls['enrich'] += 1
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='completed',
                image_description='Diagram.',
                enrichment_model_id=self.model_id,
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
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _blank_pdf(), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    before = document_store.get(document_id)
    assert before is not None
    replacement = _text_pdf()
    assert sha256_bytes(replacement) != before.file_sha256
    (document_store.storage_path / before.storage_key).write_bytes(replacement)
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)

    response = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')

    assert response.status_code == 409, response.text
    assert calls == {'parse': 0, 'enrich': 0}
    assert document_store.get(document_id) == before
    assert before.file_sha256 not in response.text
    assert before.storage_key not in response.text


@pytest.mark.asyncio
async def test_page_enrichment_rejects_misbound_document_record_after_scope(
    client, document_store, monkeypatch
):
    calls = {'parse': 0, 'enrich': 0}

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            calls['parse'] += 1
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            calls['enrich'] += 1
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='completed',
                image_description='Diagram.',
                enrichment_model_id=self.model_id,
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
    original = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _blank_pdf(), 'application/pdf')},
    )
    other = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('other.pdf', _text_pdf(), 'application/pdf')},
    )
    assert original.status_code == 201, original.text
    assert other.status_code == 201, other.text
    requested_id = original.json()['document_id']
    other_document = document_store.get(other.json()['document_id'])
    assert other_document is not None
    _misbind_stored_document(document_store, requested_id, other_document)
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)
    payload_before = _stored_document_payload(document_store, requested_id)

    response = await client.post(f'/api/v1/documents/{requested_id}/pages/1/enrich')

    assert response.status_code == 409, response.text
    assert calls == {'parse': 0, 'enrich': 0}
    assert _stored_document_payload(document_store, requested_id) == payload_before
    assert other_document.file_sha256 not in response.text
    assert other_document.storage_key not in response.text


@pytest.mark.asyncio
async def test_batch_page_enrichment_rejects_misbound_document_record(
    client, document_store, monkeypatch
):
    calls = {'parser': 0, 'enricher': 0, 'parse': 0, 'enrich': 0}

    class Parser:
        def __init__(self):
            calls['parser'] += 1

        def render_page(self, pdf_bytes, page_number):
            calls['parse'] += 1
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            calls['enricher'] += 1
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            calls['enrich'] += 1
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='completed',
                image_description='Diagram.',
                enrichment_model_id=self.model_id,
            )

    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url=None,
        business_page_enrichment_concurrency=1,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    original = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _blank_pdf(), 'application/pdf')},
    )
    other = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('other.pdf', _text_pdf(), 'application/pdf')},
    )
    assert original.status_code == 201, original.text
    assert other.status_code == 201, other.text
    requested_id = original.json()['document_id']
    other_document = document_store.get(other.json()['document_id'])
    assert other_document is not None
    _misbind_stored_document(document_store, requested_id, other_document)
    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    payload_before = _stored_document_payload(document_store, requested_id)

    queued = await client.post(f'/api/v1/documents/{requested_id}/page-enrichment-jobs', json={})
    with pytest.raises(ValueError, match='identity'):
        await enrich_document_pages_work(
            requested_id,
            [1],
            document_store,
            model_id='vision-test-model',
            api_key='test-key',
            base_url=None,
            job_id='misbound-job',
            lease_token='misbound-lease',
            page_concurrency=1,
            check_cancelled=lambda: None,
            on_progress=lambda _stage, _progress, _detail: None,
        )

    assert queued.status_code == 409, queued.text
    assert _stored_document_payload(document_store, requested_id) == payload_before
    assert calls == {'parser': 0, 'enricher': 0, 'parse': 0, 'enrich': 0}


@pytest.mark.asyncio
async def test_batch_page_enrichment_rechecks_misbound_document_record_per_page(
    client, document_store, monkeypatch
):
    calls = {'parse': 0, 'enrich': 0}

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            calls['parse'] += 1
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            calls['enrich'] += 1
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='completed',
                image_description='Diagram.',
                enrichment_model_id=self.model_id,
            )

    original = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('original.pdf', _blank_pdf(), 'application/pdf')},
    )
    other = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('other.pdf', _text_pdf(), 'application/pdf')},
    )
    assert original.status_code == 201, original.text
    assert other.status_code == 201, other.text
    requested_id = original.json()['document_id']
    other_document = document_store.get(other.json()['document_id'])
    assert other_document is not None
    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    corrupted = {'done': False}

    def check_cancelled() -> None:
        if not corrupted['done']:
            corrupted['done'] = True
            _misbind_stored_document(document_store, requested_id, other_document)

    with pytest.raises(ValueError, match='identity'):
        await enrich_document_pages_work(
            requested_id,
            [1],
            document_store,
            model_id='vision-test-model',
            api_key='test-key',
            base_url=None,
            job_id='rebound-job',
            lease_token='rebound-lease',
            page_concurrency=1,
            check_cancelled=check_cancelled,
            on_progress=lambda _stage, _progress, _detail: None,
        )

    assert corrupted['done'] is True
    assert calls == {'parse': 0, 'enrich': 0}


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
async def test_batch_page_enrichment_job_tracks_progress_and_page_provenance(
    client, document_store, repository, job_queue, monkeypatch
):
    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text=f'Recognized page {kwargs["page_number"]}.',
                ocr_status='completed',
                ocr_confidence=0.95,
                image_status='completed',
                image_description=f'Diagram on page {kwargs["page_number"]}.',
                enrichment_model_id=self.model_id,
            )

    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url='https://example.invalid/v1',
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('batch.pdf', _blank_pdf_pages(2), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)

    out_of_range = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={'page_numbers': [3]},
    )
    invalid_page_type = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={'page_numbers': [True]},
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='other-corpus',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'different-corpus'},
        graph_scopes={'public-books-graph'},
    )
    denied_scope = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs', json={}
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='other-graph',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'public-books'},
        graph_scopes={'different-graph'},
    )
    denied_graph = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs', json={}
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    queued = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={},
        headers={'Idempotency-Key': 'batch-vision-1'},
    )
    duplicate = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={},
        headers={'Idempotency-Key': 'batch-vision-1'},
    )
    conflict = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={'page_numbers': [1]},
        headers={'Idempotency-Key': 'batch-vision-1'},
    )

    assert uploaded.status_code == 201
    assert out_of_range.status_code == 422
    assert invalid_page_type.status_code == 422
    assert denied_scope.status_code == 403
    assert denied_graph.status_code == 403
    assert queued.status_code == 202
    assert queued.json()['job_type'] == 'page_enrichment'
    assert duplicate.json()['job_id'] == queued.json()['job_id']
    assert conflict.status_code == 409
    queued_job = job_queue.get(queued.json()['job_id'])
    assert queued_job.payload['page_numbers'] == []
    assert 'api_key' not in queued_job.payload

    worker = BusinessJobWorker(
        queue=job_queue,
        business_repository=repository,
        document_store=document_store,
        settings=settings,
        worker_id='vision-worker',
    )
    assert await worker.run_once() is True

    completed = job_queue.get(queued.json()['job_id'])
    stored = document_store.get(document_id)
    assert completed.status.value == 'succeeded'
    assert completed.progress == 100
    assert completed.result == {
        'count_scope': 'current_attempt',
        'failed_pages': [],
        'processed_pages': [1, 2],
        'skipped_pages': [],
    }
    assert stored.ingest_status == 'not_started'
    assert [page.page_number for page in stored.pages] == [1, 2]
    assert [page.enrichment_model_id for page in stored.pages] == [
        'vision-test-model',
        'vision-test-model',
    ]
    assert [(chunk.page_start, chunk.page_end) for chunk in stored.chunks] == [(1, 2)]
    events = job_queue.list_events(completed.job_id)
    page_updates = [event for event in events if event.event_type == 'progress']
    assert sorted(event.detail['page_number'] for event in page_updates[:2]) == [1, 2]
    assert [event.progress for event in page_updates] == sorted(
        event.progress for event in page_updates
    )

    repeated_after_completion = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={},
        headers={'Idempotency-Key': 'batch-vision-1'},
    )
    assert repeated_after_completion.json()['job_id'] == queued.json()['job_id']


@pytest.mark.asyncio
async def test_batch_page_enrichment_uses_bounded_concurrency_and_monotonic_progress(
    client, document_store, repository, job_queue, monkeypatch
):
    active = 0
    maximum_active = 0
    state_lock = Lock()
    paired_requests = Barrier(2)

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            nonlocal active, maximum_active
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            try:
                paired_requests.wait(timeout=5)
                page_number = kwargs['page_number']
                return PageContent(
                    document_id=kwargs['document_id'],
                    page_number=page_number,
                    text=f'Recognized page {page_number}.',
                    ocr_status='completed',
                    image_status='completed',
                    image_description=f'Diagram on page {page_number}.',
                    enrichment_model_id=self.model_id,
                )
            finally:
                with state_lock:
                    active -= 1

    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url='https://example.invalid/v1',
        business_page_enrichment_concurrency=2,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('concurrent.pdf', _blank_pdf_pages(4), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    queued = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={'page_numbers': [1, 2, 3, 4]},
    )
    worker = BusinessJobWorker(
        queue=job_queue,
        business_repository=repository,
        document_store=document_store,
        settings=settings,
        worker_id='bounded-vision-worker',
    )

    assert queued.status_code == 202
    assert await worker.run_once() is True

    completed = job_queue.get(queued.json()['job_id'])
    stored = document_store.get(document_id)
    page_updates = [
        event
        for event in job_queue.list_events(completed.job_id)
        if event.event_type == 'progress' and event.detail.get('page_number') is not None
    ]
    assert completed.status.value == 'succeeded'
    assert completed.result == {
        'count_scope': 'current_attempt',
        'failed_pages': [],
        'processed_pages': [1, 2, 3, 4],
        'skipped_pages': [],
    }
    assert maximum_active == 2
    assert [page.enrichment_model_id for page in stored.pages] == [
        'vision-test-model',
        'vision-test-model',
        'vision-test-model',
        'vision-test-model',
    ]
    assert [event.detail['page_index'] for event in page_updates] == [1, 2, 3, 4]
    assert [event.progress for event in page_updates] == sorted(
        event.progress for event in page_updates
    )


@pytest.mark.asyncio
async def test_cancelling_concurrent_page_enrichment_awaits_inflight_pages(
    client, document_store, repository, job_queue, monkeypatch
):
    active = 0
    state_lock = Lock()
    both_started = Event()
    release_pages = Event()

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            nonlocal active
            with state_lock:
                active += 1
                if active == 2:
                    both_started.set()
            try:
                if not release_pages.wait(timeout=5):
                    raise TimeoutError('test did not release in-flight page requests')
                page_number = kwargs['page_number']
                return PageContent(
                    document_id=kwargs['document_id'],
                    page_number=page_number,
                    text=f'Recognized page {page_number}.',
                    ocr_status='completed',
                    image_status='completed',
                    image_description=f'Diagram on page {page_number}.',
                    enrichment_model_id=self.model_id,
                )
            finally:
                with state_lock:
                    active -= 1

    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url=None,
        business_page_enrichment_concurrency=2,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('cancel-concurrent.pdf', _blank_pdf_pages(2), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    before = document_store.get(document_id)
    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    queued = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={'page_numbers': [1, 2]},
    )
    worker = BusinessJobWorker(
        queue=job_queue,
        business_repository=repository,
        document_store=document_store,
        settings=settings,
        worker_id='cancel-concurrent-vision-worker',
    )
    worker_task = asyncio.create_task(worker.run_once())

    try:
        assert queued.status_code == 202
        started = await asyncio.wait_for(asyncio.to_thread(both_started.wait, 5), timeout=6)
        assert started
        cancellation = await client.post(f'/api/v1/jobs/{queued.json()["job_id"]}/cancel')
        assert cancellation.status_code == 200
        assert cancellation.json()['cancellation_requested'] is True
    finally:
        release_pages.set()
        if not worker_task.done():
            await asyncio.wait_for(worker_task, timeout=6)

    assert await asyncio.wait_for(worker_task, timeout=6) is True
    completed = job_queue.get(queued.json()['job_id'])
    assert completed.status.value == 'cancelled'
    assert active == 0
    assert document_store.get(document_id).pages == before.pages


@pytest.mark.asyncio
async def test_batch_page_enrichment_retry_skips_already_persisted_pages(
    client, document_store, repository, job_queue, monkeypatch
):
    calls = {1: 0, 2: 0}

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            page_number = kwargs['page_number']
            calls[page_number] += 1
            if page_number == 1 and calls[page_number] == 1:
                raise RuntimeError('temporary vision service failure')
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=page_number,
                text=f'Recognized page {page_number}.',
                ocr_status='completed',
                image_status='completed',
                image_description=f'Diagram {page_number}.',
                enrichment_model_id=self.model_id,
            )

    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url=None,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('retry-batch.pdf', _blank_pdf_pages(2), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    queued = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={'page_numbers': [1, 2]},
    )
    worker = BusinessJobWorker(
        queue=job_queue,
        business_repository=repository,
        document_store=document_store,
        settings=settings,
        worker_id='retrying-vision-worker',
    )

    assert await worker.run_once() is True
    retrying = job_queue.get(queued.json()['job_id'])
    partially_enriched = document_store.get(document_id)
    assert retrying.status.value == 'retry_wait'
    assert partially_enriched.pages[0].ocr_status == 'failed'
    assert partially_enriched.pages[1].image_status == 'completed'

    job_queue._connection.execute(
        'UPDATE business_jobs SET available_at = ? WHERE job_id = ?',
        (datetime.now(UTC).isoformat(timespec='microseconds'), str(retrying.job_id)),
    )
    assert await worker.run_once() is True

    completed = job_queue.get(retrying.job_id)
    stored = document_store.get(document_id)
    assert completed.status.value == 'succeeded'
    assert calls == {1: 2, 2: 1}
    assert completed.result == {
        'count_scope': 'current_attempt',
        'failed_pages': [],
        'processed_pages': [1],
        'skipped_pages': [2],
    }
    assert [page.enrichment_model_id for page in stored.pages] == [
        'vision-test-model',
        'vision-test-model',
    ]


@pytest.mark.asyncio
async def test_page_enrichment_job_rejects_documents_after_ingestion_starts(
    client, document_store, monkeypatch
):
    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url=None,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('already-ingested.pdf', _blank_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    document_store.set_ingest_status(document_id, 'processing')

    response = await client.post(f'/api/v1/documents/{document_id}/page-enrichment-jobs', json={})

    assert response.status_code == 409
    assert 'before graph ingestion starts' in response.json()['detail']


@pytest.mark.asyncio
async def test_cancelling_page_enrichment_job_does_not_change_ingest_status(
    client, document_store, monkeypatch
):
    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url=None,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('cancel-vision.pdf', _blank_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    queued = await client.post(f'/api/v1/documents/{document_id}/page-enrichment-jobs', json={})

    assert queued.status_code == 202, queued.text
    queued_at = datetime.fromisoformat(queued.json()['updated_at'].replace('Z', '+00:00'))
    cancelled = await client.post(f'/api/v1/jobs/{queued.json()["job_id"]}/cancel')

    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    # The enqueue projection carries the server record version, and the cancel
    # response never reports an older version than the record it replaced.
    cancelled_at = datetime.fromisoformat(cancelled.json()['updated_at'].replace('Z', '+00:00'))
    assert cancelled_at >= queued_at
    assert document_store.get(document_id).ingest_status == 'not_started'


@pytest.mark.asyncio
async def test_running_page_enrichment_cancel_response_reports_pending_request(
    client, document_store, job_queue, monkeypatch
):
    settings = SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url=None,
    )
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('cancel-running-vision.pdf', _blank_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    queued = await client.post(f'/api/v1/documents/{document_id}/page-enrichment-jobs', json={})
    job_id = queued.json()['job_id']
    claimed = job_queue.claim_next('cancel-test-worker')
    assert claimed is not None and str(claimed.job_id) == job_id

    response = await client.post(f'/api/v1/jobs/{job_id}/cancel')

    assert response.status_code == 200
    assert response.json()['status'] == 'running'
    assert response.json()['cancellation_requested'] is True
    assert document_store.get(document_id).ingest_status == 'not_started'


@pytest.mark.asyncio
async def test_page_enrichment_persistence_is_fenced_by_cancel_and_lease(
    client, document_store, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('fenced-vision.pdf', _blank_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    before = document_store.get(document_id)
    expected_page = before.pages[0]
    enriched_page = PageContent(
        document_id=document_id,
        page_number=1,
        text='Recognized page text.',
        ocr_status='completed',
        image_status='completed',
        image_description='Recognized diagram.',
        enrichment_model_id='vision-test-model',
    )
    cancelled_job = job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': document_id,
            'corpus_id': 'public-books',
            'graph_scope': 'public-books-graph',
            'page_numbers': [1],
        },
    )
    cancelled_claim = job_queue.claim_next('cancel-test-worker')
    assert cancelled_claim is not None
    assert cancelled_claim.lease_token is not None
    job_queue.request_cancel(cancelled_job.job_id)

    with pytest.raises(JobCancelledError):
        document_store.update_page_for_job(
            document_id=document_id,
            expected_page=expected_page,
            page=enriched_page,
            job_id=str(cancelled_job.job_id),
            lease_token=cancelled_claim.lease_token,
        )
    assert document_store.get(document_id).pages[0] == expected_page

    stale_job = job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': document_id,
            'corpus_id': 'public-books',
            'graph_scope': 'public-books-graph',
            'page_numbers': [1],
        },
    )
    stale_claim = job_queue.claim_next('stale-test-worker', lease_seconds=0.01)
    assert stale_claim is not None
    assert stale_claim.lease_token is not None
    await asyncio.sleep(0.03)
    replacement = job_queue.claim_next('replacement-worker')
    assert replacement is not None
    assert replacement.lease_token is not None
    assert replacement.job_id == stale_job.job_id

    with pytest.raises(LeaseLostError):
        document_store.update_page_for_job(
            document_id=document_id,
            expected_page=expected_page,
            page=enriched_page,
            job_id=str(stale_job.job_id),
            lease_token=stale_claim.lease_token,
        )
    assert document_store.get(document_id).pages[0] == expected_page

    document_store.set_ingest_status(document_id, 'processing')
    with pytest.raises(ValueError, match='before graph ingestion starts'):
        document_store.update_page_for_job(
            document_id=document_id,
            expected_page=expected_page,
            page=enriched_page,
            job_id=str(stale_job.job_id),
            lease_token=replacement.lease_token,
        )
    assert document_store.get(document_id).pages[0] == expected_page


@pytest.mark.asyncio
async def test_page_enrichment_compare_and_swap_preserves_newer_page_state(client, document_store):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('page-cas.pdf', _blank_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    original_page = document_store.get(document_id).pages[0]
    newer_unresolved_page = original_page.model_copy(update={'text': 'New page text.'})
    document_store.update_page(
        document_id=document_id,
        expected_page=original_page,
        page=newer_unresolved_page,
    )

    stale_failed_page = original_page.model_copy(update={'ocr_status': 'failed'})
    with pytest.raises(RuntimeError, match='page changed while enrichment was running'):
        document_store.update_page(
            document_id=document_id,
            expected_page=original_page,
            page=stale_failed_page,
        )
    assert document_store.get(document_id).pages[0] == newer_unresolved_page

    completed_page = newer_unresolved_page.model_copy(
        update={
            'ocr_status': 'completed',
            'image_status': 'completed',
            'image_description': 'Reviewed page image.',
            'enrichment_model_id': 'vision-test-model',
        }
    )
    document_store.update_page(
        document_id=document_id,
        expected_page=newer_unresolved_page,
        page=completed_page,
    )
    persisted_document, persisted = document_store.update_page(
        document_id=document_id,
        expected_page=newer_unresolved_page,
        page=stale_failed_page,
    )

    assert persisted is False
    assert persisted_document.pages[0] == completed_page
    assert document_store.get(document_id).pages[0] == completed_page


@pytest.mark.asyncio
async def test_page_enrichment_migrates_legacy_chunking_strategy(client, document_store):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('legacy-page.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    current = document_store.get(document_id)
    assert current is not None
    legacy = current.model_copy(
        update={
            'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION,
            'chunks': [
                chunk.model_copy(
                    update={'chunking_strategy_version': LEGACY_CHUNKING_STRATEGY_VERSION}
                )
                for chunk in current.chunks
            ],
        }
    )
    document_store.update(legacy)

    enriched_page = current.pages[0].model_copy(update={'text': 'Updated page text.'})
    updated, persisted = document_store.update_page(
        document_id=document_id,
        expected_page=current.pages[0],
        page=enriched_page,
    )

    assert persisted is True
    assert updated.chunking_strategy_version == CHUNKING_STRATEGY_VERSION
    assert {chunk.chunking_strategy_version for chunk in updated.chunks} == {
        CHUNKING_STRATEGY_VERSION
    }
    assert document_store.get(document_id).chunking_strategy_version == CHUNKING_STRATEGY_VERSION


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
        await validate_graph_embedding_dimension(graphiti, 'legacy-scope', expected_dimension=4096)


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
async def test_document_ingestion_is_queued_and_can_be_cancelled(client, document_store, job_queue):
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
    assert (
        datetime.fromisoformat(queued.json()['updated_at'].replace('Z', '+00:00')) == job.updated_at
    )
    assert job.payload['corpus_id'] == 'public-books'
    assert job.payload['graph_extraction_profile'] == {
        'version': None,
        'sha256': DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
        'profile': None,
    }
    assert document_store.get_graph_extraction_profile('public-books-graph')['pinned'] is True
    assert 'api_key' not in job.payload

    cancelled = await client.post(f'/api/v1/jobs/{job.job_id}/cancel')

    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert (
        datetime.fromisoformat(cancelled.json()['updated_at'].replace('Z', '+00:00'))
        >= job.updated_at
    )
    assert document_store.get(document_id).ingest_status == 'failed'


@pytest.mark.asyncio
async def test_other_ingest_job_failure_and_queued_cancel_preserve_current_owner(
    client, document_store, repository, job_queue
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('concurrent.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    payload = {
        'document_id': document_id,
        'corpus_id': 'public-books',
        'graph_scope': 'public-books-graph',
    }
    first_job = job_queue.enqueue('document_ingest', payload)
    first_attempt = job_queue.claim_next('first-worker')
    assert first_attempt is not None and first_attempt.lease_token is not None
    document_store.claim_ingestion(
        document_id,
        allow_unresolved_pages=False,
        job_id=str(first_job.job_id),
        lease_token=first_attempt.lease_token,
    )

    queued_job = job_queue.enqueue('document_ingest', payload)
    cancelled = await client.post(f'/api/v1/jobs/{queued_job.job_id}/cancel')
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'

    conflicting_job = job_queue.enqueue('document_ingest', payload)
    conflicting_attempt = job_queue.claim_next('second-worker')
    assert conflicting_attempt is not None and conflicting_attempt.lease_token is not None
    with pytest.raises(ValueError, match='already in progress'):
        document_store.claim_ingestion(
            document_id,
            allow_unresolved_pages=False,
            job_id=str(conflicting_job.job_id),
            lease_token=conflicting_attempt.lease_token,
        )
    terminal_job = job_queue.fail(
        conflicting_job.job_id,
        conflicting_attempt.lease_token,
        'document ingestion is already in progress',
        retryable=False,
    )
    worker = BusinessJobWorker(
        queue=job_queue,
        business_repository=repository,
        document_store=document_store,
        settings=SimpleNamespace(),
        worker_id='failure-reconciler',
    )
    worker._sync_failed_job(terminal_job)

    stored = document_store.get(document_id)
    assert stored.ingest_status == 'processing'
    assert stored.ingest_job_id == str(first_job.job_id)
    assert stored.ingest_lease_token == first_attempt.lease_token


@pytest.mark.asyncio
async def test_document_ingest_without_idempotency_key_can_be_retried(client, document_store):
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
    client, document_store, job_queue, monkeypatch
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
    queued = job_queue.enqueue('document_ingest', {'document_id': document_id})
    first_attempt = job_queue.claim_next(
        'first-ingestion-attempt', lease_seconds=1, now=datetime.now(UTC)
    )
    assert first_attempt is not None
    assert first_attempt.job_id == queued.job_id
    assert first_attempt.lease_token is not None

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
            ingestion_job_id=str(first_attempt.job_id),
            ingestion_lease_token=first_attempt.lease_token,
            on_progress=lose_lease,
        )

    stored = document_store.get(document_id)
    assert stored.ingest_status == 'processing'
    assert stored.ingest_error is None
    assert stored.ingest_job_id == str(first_attempt.job_id)
    assert stored.ingest_lease_token == first_attempt.lease_token

    retry_attempt = job_queue.claim_next(
        'retry-ingestion-attempt',
        now=first_attempt.lease_expires_at + timedelta(microseconds=1),
    )
    assert retry_attempt is not None
    assert retry_attempt.job_id == first_attempt.job_id
    assert retry_attempt.lease_token != first_attempt.lease_token
    document_store.claim_ingestion(
        document_id,
        allow_unresolved_pages=False,
        job_id=str(retry_attempt.job_id),
        lease_token=retry_attempt.lease_token,
    )

    stale_update = document_store.set_ingest_status(
        document_id,
        'completed',
        expected_job_id=str(first_attempt.job_id),
        expected_lease_token=first_attempt.lease_token,
    )
    assert stale_update is None
    refreshed = document_store.get(document_id)
    assert refreshed.ingest_status == 'processing'
    assert refreshed.ingest_lease_token == retry_attempt.lease_token

    async def ingest_chunk(*_, **__):
        return None

    monkeypatch.setattr(documents_router_module, 'ingest_document_chunk', ingest_chunk)
    progress_events = []
    recovered = await ingest_document_work(
        document_id,
        document_store,
        cast(ZepGraphiti, SimpleNamespace()),
        allow_unresolved_pages=False,
        ingestion_job_id=str(retry_attempt.job_id),
        ingestion_lease_token=retry_attempt.lease_token,
        on_progress=lambda stage, value, detail: progress_events.append((stage, value, detail)),
    )

    assert isinstance(recovered, DocumentIngestionResult)
    assert recovered.ingest_status == 'completed'
    assert recovered.chunks_ingested == 0
    assert recovered.chunks_skipped == recovered.chunk_count == 1
    assert recovered.count_scope == 'current_attempt'
    skipped_detail = next(
        detail for stage, _, detail in progress_events if detail and 'chunk_status' in detail
    )
    assert skipped_detail['chunk_status'] == 'skipped_already_ingested'
    assert progress_events[-1][2]['chunks_skipped'] == 1
    assert document_store.get(document_id).ingest_job_id is None
    assert document_store.get(document_id).ingest_lease_token is None


@pytest.mark.asyncio
async def test_document_ingest_progress_and_result_include_chunk_provenance_counts(
    client, document_store, monkeypatch
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('metrics.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(
        documents_router_module,
        'validate_graph_embedding_dimension',
        lambda *_args, **_kwargs: asyncio.sleep(0),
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

    async def ingest_chunk(*_args, **_kwargs):
        return ('episode-id', 2, 3)

    monkeypatch.setattr(documents_router_module, 'ingest_document_chunk', ingest_chunk)
    progress_events = []
    result = await ingest_document_work(
        document_id,
        document_store,
        cast(ZepGraphiti, SimpleNamespace()),
        allow_unresolved_pages=False,
        on_progress=lambda stage, value, detail: progress_events.append((stage, value, detail)),
    )

    assert isinstance(result, DocumentIngestionResult)
    assert result.chunks_ingested == 1
    assert result.chunks_skipped == 0
    assert result.entity_count == 2
    assert result.relationship_count == 3
    assert result.count_scope == 'current_attempt'
    chunk_detail = next(
        detail for stage, _, detail in progress_events if detail and 'chunk_status' in detail
    )
    assert chunk_detail['chunk_status'] == 'ingested'
    assert chunk_detail['chunk_id'] == document_store.get(document_id).chunks[0].chunk_id
    assert chunk_detail['page_start'] == chunk_detail['page_end'] == 1
    assert chunk_detail['chunk_entity_count'] == 2
    assert chunk_detail['chunk_relationship_count'] == 3
    assert progress_events[-1][2]['entity_count'] == 2
    assert progress_events[-1][2]['relationship_count'] == 3

    replayed = await ingest_document_work(
        document_id,
        document_store,
        cast(ZepGraphiti, SimpleNamespace()),
        allow_unresolved_pages=False,
    )
    assert isinstance(replayed, DocumentIngestionResult)
    assert replayed.chunks_ingested == 0
    assert replayed.chunks_skipped == replayed.chunk_count == 1
    assert replayed.entity_count == replayed.relationship_count == 0
    assert replayed.count_scope == 'current_attempt'


@pytest.mark.asyncio
async def test_document_ingest_failure_progress_identifies_source_pages(
    client, document_store, monkeypatch
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('failure.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(
        documents_router_module,
        'validate_graph_embedding_dimension',
        lambda *_args, **_kwargs: asyncio.sleep(0),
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

    async def fail_chunk(*_args, **_kwargs):
        raise RuntimeError('provider failure')

    monkeypatch.setattr(documents_router_module, 'ingest_document_chunk', fail_chunk)
    progress_events = []
    with pytest.raises(HTTPException) as error:
        await ingest_document_work(
            document_id,
            document_store,
            cast(ZepGraphiti, SimpleNamespace()),
            allow_unresolved_pages=False,
            on_progress=lambda stage, value, detail: progress_events.append((stage, value, detail)),
        )

    assert error.value.status_code == 502
    failed = progress_events[-1]
    assert failed[0] == 'ingestion_chunk_failed'
    assert failed[2]['chunk_status'] == 'failed'
    assert failed[2]['page_start'] == failed[2]['page_end'] == 1
    assert failed[2]['failure_type'] == 'RuntimeError'


@pytest.mark.asyncio
async def test_ingestion_claim_uses_latest_chunks_and_fences_page_writes(
    client, document_store, monkeypatch
):
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books',
            'authorization_note': 'Open publication',
        },
        files={'file': ('race.pdf', _text_pdf(), 'application/pdf')},
    )
    document_id = uploaded.json()['document_id']
    stale_document = document_store.get(document_id)
    assert stale_document is not None
    updated_page = stale_document.pages[0].model_copy(
        update={'text': 'Updated page evidence persisted before ingestion.'}
    )
    updated_document, persisted = document_store.update_page(
        document_id=document_id,
        expected_page=stale_document.pages[0],
        page=updated_page,
    )
    assert persisted is True
    assert updated_document.chunks[0].text == updated_page.text

    original_get = document_store.get
    first_read = True

    def return_stale_once(requested_document_id):
        nonlocal first_read
        if first_read:
            first_read = False
            return stale_document
        return original_get(requested_document_id)

    monkeypatch.setattr(document_store, 'get', return_stale_once)
    monkeypatch.setattr(
        documents_router_module,
        'get_settings',
        lambda: SimpleNamespace(
            embedding_model_id='test-embedding',
            graphiti_embedding_model='test-embedding',
            embedding_base_url='https://embedding.example/v1',
        ),
    )

    async def validate_dimension(*_, **__):
        return None

    monkeypatch.setattr(
        documents_router_module, 'validate_graph_embedding_dimension', validate_dimension
    )
    captured_chunks = []
    ingestion_started = asyncio.Event()
    release_ingestion = asyncio.Event()

    async def capture_chunk(_graphiti, _document, chunk, **_):
        captured_chunks.append(chunk.text)
        ingestion_started.set()
        await release_ingestion.wait()
        return None

    monkeypatch.setattr(documents_router_module, 'ingest_document_chunk', capture_chunk)
    ingestion = asyncio.create_task(
        ingest_document_work(
            document_id,
            document_store,
            cast(ZepGraphiti, SimpleNamespace()),
            allow_unresolved_pages=False,
        )
    )
    await asyncio.wait_for(ingestion_started.wait(), timeout=2)

    current = document_store.get(document_id)
    assert current is not None
    with pytest.raises(ValueError, match='only allowed before graph ingestion starts'):
        document_store.update_page(
            document_id=document_id,
            expected_page=current.pages[0],
            page=current.pages[0].model_copy(update={'text': 'Late page write'}),
        )

    release_ingestion.set()
    result = await ingestion
    assert captured_chunks == [updated_page.text]
    assert result.ingest_status == 'completed'
    assert document_store.get(document_id).ingest_status == 'completed'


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


def _enrichment_settings() -> SimpleNamespace:
    return SimpleNamespace(
        model_name='vision-test-model',
        openai_api_key='test-key',
        openai_base_url='https://provider.example.invalid/v1',
        business_model_call_concurrency=4,
        business_model_call_actor_concurrency=1,
        business_model_call_actor_window_limit=100,
        business_model_call_actor_window_seconds=60,
    )


@pytest.mark.asyncio
async def test_single_page_enrichment_bounds_actor_concurrency(client, monkeypatch):
    started = Event()
    release = Event()

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            started.set()
            if not release.wait(timeout=5):
                raise TimeoutError('test did not release the first enrichment')
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='not_applicable',
                enrichment_model_id=self.model_id,
            )

    settings = _enrichment_settings()
    monkeypatch.setattr(documents_router_module, 'get_settings', lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('admission.pdf', _blank_pdf_pages(2), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)

    first = asyncio.create_task(client.post(f'/api/v1/documents/{document_id}/pages/1/enrich'))
    assert await asyncio.wait_for(asyncio.to_thread(started.wait, 5), timeout=6)
    try:
        second = await asyncio.wait_for(
            client.post(f'/api/v1/documents/{document_id}/pages/2/enrich'),
            timeout=2,
        )
    finally:
        release.set()
    first_response = await asyncio.wait_for(first, timeout=6)

    assert first_response.status_code == 200, first_response.text
    assert second.status_code == 429, second.text
    assert second.json()['detail'] == (
        'active model call limit reached for this account; retry later'
    )
    assert int(second.headers['Retry-After']) >= 1
    assert 'provider.example.invalid' not in second.text
    assert 'test-key' not in second.text

    retried = await client.post(f'/api/v1/documents/{document_id}/pages/2/enrich')
    assert retried.status_code == 200, retried.text


@pytest.mark.asyncio
async def test_single_page_enrichment_renews_lease_while_model_runs(
    client, repository, monkeypatch
):
    started = Event()
    release = Event()

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            started.set()
            if not release.wait(timeout=10):
                raise TimeoutError('test did not release the first enrichment')
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='not_applicable',
                enrichment_model_id=self.model_id,
            )

    settings = _enrichment_settings()
    monkeypatch.setattr(documents_router_module, 'get_settings', lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_model_call_admission,
        lambda: ModelCallAdmission(
            repository,
            global_limit=4,
            actor_limit=1,
            actor_window_limit=100,
            actor_window_seconds=60,
            lease_seconds=1,
            max_lifetime_seconds=60,
        ),
    )
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('renew.pdf', _blank_pdf_pages(2), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)

    first = asyncio.create_task(client.post(f'/api/v1/documents/{document_id}/pages/1/enrich'))
    assert await asyncio.wait_for(asyncio.to_thread(started.wait, 10), timeout=11)
    try:
        # The lease is one second; the in-flight owner must renew it instead of
        # letting a second request reclaim the slot.
        await asyncio.sleep(1.6)
        second = await asyncio.wait_for(
            client.post(f'/api/v1/documents/{document_id}/pages/2/enrich'),
            timeout=5,
        )
    finally:
        release.set()
    first_response = await asyncio.wait_for(first, timeout=10)

    assert first_response.status_code == 200, first_response.text
    assert second.status_code == 429, second.text
    assert second.json()['detail'] == (
        'active model call limit reached for this account; retry later'
    )
    retried = await client.post(f'/api/v1/documents/{document_id}/pages/2/enrich')
    assert retried.status_code == 200, retried.text


@pytest.mark.asyncio
async def test_single_page_enrichment_stale_owner_cannot_overwrite_newer_result(
    client, repository, document_store, monkeypatch
):
    first_started = Event()
    second_started = Event()
    release_first = Event()
    release_second = Event()
    calls = {'count': 0}
    calls_lock = Lock()

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            with calls_lock:
                calls['count'] += 1
                index = calls['count']
            if index == 1:
                first_started.set()
                release_first.wait(timeout=15)
                text = 'stale enrichment'
            else:
                second_started.set()
                release_second.wait(timeout=15)
                text = 'newer enrichment'
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text=text,
                ocr_status='completed',
                image_status='not_applicable',
                enrichment_model_id=self.model_id,
            )

    settings = _enrichment_settings()
    monkeypatch.setattr(documents_router_module, 'get_settings', lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    monkeypatch.setitem(
        app.dependency_overrides,
        get_model_call_admission,
        lambda: ModelCallAdmission(
            repository,
            global_limit=4,
            actor_limit=1,
            actor_window_limit=100,
            actor_window_seconds=60,
            lease_seconds=1,
            max_lifetime_seconds=60,
        ),
    )
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('stale.pdf', _blank_pdf_pages(1), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)
    url = f'/api/v1/documents/{document_id}/pages/1/enrich'

    first = asyncio.create_task(client.post(url, headers={'Idempotency-Key': 'stale-1'}))
    assert await asyncio.wait_for(asyncio.to_thread(first_started.wait, 10), timeout=11)
    # Simulate the lease being declared lost while the worker is still running.
    repository._connection.execute("UPDATE business_model_call_admissions SET status = 'expired'")
    repository._connection.commit()
    second = asyncio.create_task(client.post(url, headers={'Idempotency-Key': 'stale-1'}))
    assert await asyncio.wait_for(asyncio.to_thread(second_started.wait, 10), timeout=11)

    release_first.set()
    first_response = await asyncio.wait_for(first, timeout=10)
    release_second.set()
    second_response = await asyncio.wait_for(second, timeout=10)

    # The stale owner's page write and receipt must not commit after the newer
    # owner took the lease, and the newer owner's result must survive.
    assert first_response.status_code == 409, first_response.text
    assert second_response.status_code == 200, second_response.text
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.pages[0].text == 'newer enrichment'


@pytest.mark.asyncio
async def test_single_page_enrichment_idempotency_replays_completed_page(client, monkeypatch):
    calls = 0

    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            nonlocal calls
            calls += 1
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='not_applicable',
                enrichment_model_id=self.model_id,
            )

    settings = _enrichment_settings()
    monkeypatch.setattr(documents_router_module, 'get_settings', lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('replay.pdf', _blank_pdf_pages(1), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)
    request_url = f'/api/v1/documents/{document_id}/pages/1/enrich'

    first = await client.post(request_url, headers={'Idempotency-Key': 'enrich-1'})
    second = await client.post(request_url, headers={'Idempotency-Key': 'enrich-1'})

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json() == second.json()
    assert calls == 1

    repeated = await client.post(
        f'/api/v1/documents/{document_id}/pages/1/enrich',
        headers={'Idempotency-Key': 'enrich-1'},
    )
    assert repeated.status_code == 200
    assert repeated.json() == first.json()
    assert calls == 1


@pytest.mark.asyncio
async def test_single_page_enrichment_idempotency_conflicts_and_stale_replay(
    client, document_store, monkeypatch
):
    class Parser:
        def render_page(self, pdf_bytes, page_number):
            return '', b'rendered-page', True

    class Enricher:
        def __init__(self, **kwargs):
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs):
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page.',
                ocr_status='completed',
                image_status='not_applicable',
                enrichment_model_id=self.model_id,
            )

    settings = _enrichment_settings()
    monkeypatch.setattr(documents_router_module, 'get_settings', lambda: settings)
    monkeypatch.setitem(app.dependency_overrides, get_settings, lambda: settings)
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': 'public-books',
            'group_id': 'public-books-graph',
            'authorization_note': 'Open publication',
        },
        files={'file': ('stale.pdf', _blank_pdf_pages(2), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    document_id = uploaded.json()['document_id']
    monkeypatch.setattr(documents_router_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(documents_router_module, 'OpenAICompatiblePageEnricher', Enricher)

    first = await client.post(
        f'/api/v1/documents/{document_id}/pages/1/enrich',
        headers={'Idempotency-Key': 'enrich-stale'},
    )
    assert first.status_code == 200, first.text
    different_page = await client.post(
        f'/api/v1/documents/{document_id}/pages/2/enrich',
        headers={'Idempotency-Key': 'enrich-stale'},
    )
    assert different_page.status_code == 409
    assert different_page.json()['detail'] == (
        'idempotency key is already bound to a different request'
    )

    stored = document_store.get(document_id)
    document_store.update_page(
        document_id=document_id,
        expected_page=stored.pages[0],
        page=stored.pages[0].model_copy(update={'text': 'Edited after enrichment'}),
    )
    stale = await client.post(
        f'/api/v1/documents/{document_id}/pages/1/enrich',
        headers={'Idempotency-Key': 'enrich-stale'},
    )
    assert stale.status_code == 409
    assert stale.json()['detail'] == (
        'the resource changed after the original request; use a new idempotency key'
    )
