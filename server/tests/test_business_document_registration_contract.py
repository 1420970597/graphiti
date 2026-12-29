"""Document registration metadata contract: multipart fields, legacy query, and mixing."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

CORPUS = 'public-books'
GRAPH = 'public-books-graph'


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


def _admin_principal() -> BusinessPrincipal:
    return BusinessPrincipal(
        subject='registration-contract-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )


@pytest_asyncio.fixture
async def client(document_store, repository, job_queue) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[_get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_principal] = _admin_principal
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_business_principal, None)


def _text_file(name: str = 'synthetic.md') -> dict[str, tuple[str, bytes, str]]:
    return {'file': (name, b'# Synthetic\n\nA synthetic registration source.', 'text/markdown')}


def _staging_files(document_store: DocumentStore):
    return list(document_store.storage_path.glob('.document-upload-*'))


@pytest.mark.asyncio
async def test_query_only_metadata_remains_supported(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': CORPUS,
            'group_id': GRAPH,
            'title': 'Query title',
            'author': 'Query author',
            'source_url': 'https://sources.example/query',
            'authorization_note': 'Public domain query source',
            'usage_note': 'Query usage',
            'chunk_max_characters': 512,
            'chunk_overlap_characters': 32,
            'chunking_strategy_version': 'recursive-sentence-first-v1',
        },
        files=_text_file('query-only.md'),
    )

    assert response.status_code == 201, response.text
    stored = document_store.get(response.json()['document_id'])
    assert stored is not None
    assert stored.corpus_id == CORPUS
    assert stored.group_id == GRAPH
    assert stored.title == 'Query title'
    assert stored.author == 'Query author'
    assert stored.source_url == 'https://sources.example/query'
    assert stored.authorization_note == 'Public domain query source'
    assert stored.usage_note == 'Query usage'
    assert stored.chunk_max_characters == 512
    assert stored.chunk_overlap_characters == 32
    assert stored.chunking_strategy_version == 'recursive-sentence-first-v1'


@pytest.mark.asyncio
async def test_multipart_only_metadata_registers_without_url_metadata(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        data={
            'corpus_id': CORPUS,
            'group_id': GRAPH,
            'title': 'Multipart title',
            'author': 'Multipart author',
            'source_url': 'https://sources.example/multipart',
            'authorization_note': 'Rights recorded in the multipart field',
            'usage_note': 'Usage recorded in the multipart field',
            'chunk_min_characters': '120',
            'chunk_max_characters': '512',
            'chunk_overlap_characters': '32',
            'chunking_strategy_version': 'recursive-boundaries-v2',
        },
        files=_text_file('multipart-only.md'),
    )

    assert response.status_code == 201, response.text
    assert response.request.url.query == b''
    stored = document_store.get(response.json()['document_id'])
    assert stored is not None
    assert (stored.corpus_id, stored.group_id) == (CORPUS, GRAPH)
    assert stored.title == 'Multipart title'
    assert stored.author == 'Multipart author'
    assert stored.source_url == 'https://sources.example/multipart'
    assert stored.authorization_note == 'Rights recorded in the multipart field'
    assert stored.usage_note == 'Usage recorded in the multipart field'
    assert stored.chunk_min_characters == 120
    assert stored.chunk_max_characters == 512
    assert stored.chunk_overlap_characters == 32
    assert stored.chunking_strategy_version == 'recursive-boundaries-v2'


@pytest.mark.asyncio
async def test_identical_values_in_form_and_query_are_accepted(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': CORPUS, 'title': 'Shared title'},
        data={
            'corpus_id': CORPUS,
            'group_id': GRAPH,
            'title': 'Shared title',
            'usage_note': 'Form only usage',
        },
        files=_text_file('mixed-identical.md'),
    )

    assert response.status_code == 201, response.text
    stored = document_store.get(response.json()['document_id'])
    assert stored is not None
    assert stored.title == 'Shared title'
    assert stored.usage_note == 'Form only usage'


@pytest.mark.asyncio
async def test_conflicting_values_in_form_and_query_are_rejected_without_side_effects(
    client, document_store
):
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': CORPUS, 'group_id': GRAPH, 'title': 'Query title'},
        data={'title': 'Form title'},
        files=_text_file('mixed-conflict.md'),
    )

    assert response.status_code == 422, response.text
    detail = response.json()['detail']
    assert 'title' in detail
    assert 'query' in detail
    assert 'multipart' in detail
    assert document_store.list() == []
    assert _staging_files(document_store) == []


@pytest.mark.asyncio
async def test_empty_scope_in_form_is_rejected(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        data={'corpus_id': '', 'group_id': GRAPH},
        files=_text_file('empty-form-scope.md'),
    )

    assert response.status_code == 422, response.text
    assert document_store.list() == []


@pytest.mark.asyncio
async def test_empty_and_whitespace_scope_strings_are_rejected(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': '   ', 'group_id': GRAPH},
        files=_text_file('blank-query-scope.md'),
    )

    assert response.status_code == 422, response.text
    assert document_store.list() == []

    response = await client.post(
        '/api/v1/documents',
        params={'corpus_id': '', 'group_id': GRAPH},
        files=_text_file('empty-query-scope.md'),
    )
    assert response.status_code == 422, response.text
    assert document_store.list() == []


@pytest.mark.asyncio
async def test_missing_scope_in_both_locations_is_rejected(client, document_store):
    response = await client.post('/api/v1/documents', files=_text_file('missing-scope.md'))

    assert response.status_code == 422, response.text
    detail = response.json()['detail']
    assert 'corpus_id' in detail
    assert 'group_id' in detail
    assert document_store.list() == []


@pytest.mark.asyncio
async def test_multipart_field_types_and_lengths_are_validated(client, document_store):
    overlong_title = await client.post(
        '/api/v1/documents',
        data={'corpus_id': CORPUS, 'group_id': GRAPH, 'title': 'x' * 501},
        files=_text_file('overlong-title.md'),
    )
    assert overlong_title.status_code == 422, overlong_title.text

    invalid_chunk_limit = await client.post(
        '/api/v1/documents',
        data={'corpus_id': CORPUS, 'group_id': GRAPH, 'chunk_max_characters': '255'},
        files=_text_file('invalid-chunk-limit.md'),
    )
    assert invalid_chunk_limit.status_code == 422, invalid_chunk_limit.text

    non_integer = await client.post(
        '/api/v1/documents',
        data={'corpus_id': CORPUS, 'group_id': GRAPH, 'chunk_min_characters': 'not-a-number'},
        files=_text_file('invalid-chunk-type.md'),
    )
    assert non_integer.status_code == 422, non_integer.text

    unsupported_strategy = await client.post(
        '/api/v1/documents',
        data={
            'corpus_id': CORPUS,
            'group_id': GRAPH,
            'chunking_strategy_version': 'unversioned-legacy',
        },
        files=_text_file('invalid-strategy.md'),
    )
    assert unsupported_strategy.status_code == 422, unsupported_strategy.text
    assert document_store.list() == []


@pytest.mark.asyncio
async def test_cross_field_chunk_budget_is_validated_for_multipart_metadata(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        data={
            'corpus_id': CORPUS,
            'group_id': GRAPH,
            'chunk_max_characters': '512',
            'chunk_overlap_characters': '512',
        },
        files=_text_file('invalid-chunk-budget.md'),
    )

    assert response.status_code == 422, response.text
    assert 'chunk_min_characters plus chunk_overlap_characters' in response.json()['detail']
    assert document_store.list() == []


@pytest.mark.asyncio
async def test_multipart_scope_uses_the_same_permission_checks(client, document_store):
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='limited-preparer',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )
    try:
        allowed = await client.post(
            '/api/v1/documents',
            data={'corpus_id': 'corpus-a', 'group_id': 'graph-a'},
            files=_text_file('allowed-scope.md'),
        )
        denied_corpus = await client.post(
            '/api/v1/documents',
            data={'corpus_id': 'corpus-b', 'group_id': 'graph-a'},
            files=_text_file('denied-corpus.md'),
        )
        denied_graph = await client.post(
            '/api/v1/documents',
            data={'corpus_id': 'corpus-a', 'group_id': 'graph-b'},
            files=_text_file('denied-graph.md'),
        )
    finally:
        app.dependency_overrides[get_business_principal] = _admin_principal

    assert allowed.status_code == 201, allowed.text
    assert denied_corpus.status_code == 403, denied_corpus.text
    assert denied_graph.status_code == 403, denied_graph.text
    assert len(document_store.list()) == 1


@pytest.mark.asyncio
async def test_multipart_file_name_keeps_the_existing_storage_boundary(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        data={'corpus_id': CORPUS, 'group_id': GRAPH},
        files=_text_file('../../escape/document.md'),
    )

    assert response.status_code == 201, response.text
    stored = document_store.get(response.json()['document_id'])
    assert stored is not None
    assert stored.file_name == 'document.md'
    assert stored.storage_key == f'{stored.document_id}.md'
    assert sorted(path.name for path in document_store.storage_path.iterdir()) == [
        stored.storage_key
    ]


@pytest.mark.asyncio
async def test_scope_identifiers_reject_control_and_edge_whitespace(client, document_store):
    for invalid in ('bad\x00scope', 'bad\nscope', ' badscope', 'badscope '):
        response = await client.post(
            '/api/v1/documents',
            data={'corpus_id': invalid, 'group_id': GRAPH},
            files=_text_file('invalid-scope.md'),
        )
        assert response.status_code == 422, response.text
        assert document_store.list() == []

    for invalid in ('bad\x00scope', 'bad\nscope', ' badscope', 'badscope '):
        response = await client.post(
            '/api/v1/documents',
            data={'corpus_id': CORPUS, 'group_id': invalid},
            files=_text_file('invalid-scope.md'),
        )
        assert response.status_code == 422, response.text
        assert document_store.list() == []


@pytest.mark.asyncio
async def test_scope_identifiers_accept_valid_unicode(client, document_store):
    response = await client.post(
        '/api/v1/documents',
        data={'corpus_id': 'corpus-甲', 'group_id': 'graph-Ω'},
        files=_text_file('unicode-scope.md'),
    )
    assert response.status_code == 201, response.text
    stored = document_store.get(response.json()['document_id'])
    assert stored is not None
    assert (stored.corpus_id, stored.group_id) == ('corpus-甲', 'graph-Ω')
