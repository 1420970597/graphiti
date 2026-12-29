from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from typing import Any, cast

import pytest
import pytest_asyncio
from business_core.documents import CorpusScope
from httpx import ASGITransport, AsyncClient

from graph_service.business import documents_router as documents_router_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import DocumentStore, GraphExtractionProfileState
from graph_service.business.documents_router import get_document_store, ingest_document
from graph_service.business.graph_extraction_profiles import (
    DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH,
    GraphExtractionProfile,
    profile_sha256,
)
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import get_settings

SCOPE = CorpusScope(
    corpus_id='public-books',
    group_id='public-books-graph',
    display_name='public-books',
)
SOURCE_TEXT = (
    'Public source describes coordinated movement across the northern corridor. '
    'Alpha supports Beta during the simulated exercise. '
) * 20
PRINCIPAL = BusinessPrincipal(subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN})


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key='test-key',
        openai_base_url='https://llm.example/v1',
        model_name='test-model',
        embedding_model_id='test-embedding',
        graphiti_embedding_model='test-embedding',
        embedding_base_url='https://embedding.example/v1',
    )


def _profile(instructions: str = 'Extract source-supported facts.') -> GraphExtractionProfile:
    return GraphExtractionProfile.model_validate(
        {
            'schema_version': 1,
            'entities': [{'name': 'Person', 'description': 'A named person.'}],
            'custom_extraction_instructions': instructions,
        }
    )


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


@pytest_asyncio.fixture
async def client(document_store, repository, job_queue, monkeypatch) -> AsyncIterator[AsyncClient]:
    monkeypatch.setattr(documents_router_module, 'get_settings', _settings)
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[_get_document_store] = lambda: document_store
    app.dependency_overrides[get_settings] = lambda: _settings()
    app.dependency_overrides[get_business_principal] = lambda: PRINCIPAL
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_document_store, None)
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_job_queue, None)
    app.dependency_overrides.pop(_get_document_store, None)
    app.dependency_overrides.pop(get_settings, None)
    app.dependency_overrides.pop(get_business_principal, None)


async def _upload_text(client: AsyncClient, *, variant: str = '') -> str:
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': SCOPE.corpus_id,
            'group_id': SCOPE.group_id,
            'authorization_note': 'Open publication',
            'chunk_min_characters': 0,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
        files={'file': ('source.txt', (SOURCE_TEXT + variant).encode(), 'text/plain')},
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id']


def _create_profile(
    document_store: DocumentStore, instructions: str
) -> GraphExtractionProfileState:
    return document_store.create_graph_extraction_profile(SCOPE.group_id, _profile(instructions))


@pytest.mark.asyncio
@pytest.mark.parametrize('profile_mode', ['default', 'explicit'])
async def test_rejected_ingest_enqueue_does_not_pin_extraction_profile(
    client, document_store, job_queue, profile_mode
):
    document_id = await _upload_text(client)
    expected_version = None
    expected_hash = DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH
    if profile_mode == 'explicit':
        created = _create_profile(document_store, 'Use explicit source statements.')
        expected_version = created['profile_version']
        expected_hash = created['profile_hash']

    legacy_job = job_queue.enqueue(
        'document_ingest',
        {
            'document_id': 'synthetic-other-document',
            'graph_scope': SCOPE.group_id,
            'corpus_id': SCOPE.corpus_id,
            'synthetic_marker': True,
        },
        idempotency_key='already-bound-key',
    )
    response = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        headers={'Idempotency-Key': 'already-bound-key'},
    )

    assert response.status_code == 409, response.text
    assert [
        job.job_id for job in job_queue.list_jobs(job_type='document_ingest')
    ] == [legacy_job.job_id]
    state = document_store.get_graph_extraction_profile(SCOPE.group_id)
    assert state['pinned'] is False
    assert state['locked'] is False
    assert state['profile_version'] == expected_version
    assert state['profile_hash'] == (expected_hash if profile_mode == 'explicit' else None)

    next_version = 2 if expected_version is not None else 1
    saved = _create_profile(document_store, 'Use a later profile revision.')
    assert saved['profile_version'] == next_version


@pytest.mark.asyncio
@pytest.mark.parametrize('profile_mode', ['default', 'explicit'])
async def test_ingest_job_insert_rollback_releases_profile_pin(
    client, document_store, job_queue, profile_mode
):
    document_id = await _upload_text(client)
    expected_version = None
    expected_hash = DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH
    if profile_mode == 'explicit':
        created = _create_profile(document_store, 'Use explicit source statements.')
        expected_version = created['profile_version']
        expected_hash = created['profile_hash']

    connection = sqlite3.connect(document_store.database_path)
    try:
        connection.execute(
            """CREATE TRIGGER reject_synthetic_document_ingest
            BEFORE INSERT ON business_jobs
            WHEN NEW.job_type = 'document_ingest'
            BEGIN
                SELECT RAISE(ABORT, 'synthetic enqueue failure');
            END"""
        )
        connection.commit()
    finally:
        connection.close()

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False), base_url='http://test'
    ) as raw_client:
        failed = await raw_client.post(
            f'/api/v1/documents/{document_id}/ingest',
            headers={'Idempotency-Key': 'rollback-key'},
        )

    assert failed.status_code == 500, failed.text
    assert job_queue.list_jobs(job_type='document_ingest') == []
    state = document_store.get_graph_extraction_profile(SCOPE.group_id)
    assert state['pinned'] is False
    assert state['profile_version'] == expected_version
    assert state['profile_hash'] == (expected_hash if profile_mode == 'explicit' else None)

    connection = sqlite3.connect(document_store.database_path)
    try:
        connection.execute('DROP TRIGGER reject_synthetic_document_ingest')
        connection.commit()
    finally:
        connection.close()

    retried = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        headers={'Idempotency-Key': 'rollback-key'},
    )
    assert retried.status_code == 202, retried.text
    state = document_store.get_graph_extraction_profile(SCOPE.group_id)
    assert state['pinned'] is True
    assert state['locked'] is True
    assert state['profile_version'] == expected_version
    assert state['profile_hash'] == expected_hash
    queued_job = job_queue.get(retried.json()['job_id'])
    assert queued_job.payload['graph_extraction_profile'] == {
        'version': expected_version,
        'sha256': expected_hash,
        'profile': state['profile'],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize('profile_mode', ['default', 'explicit'])
async def test_ingest_success_and_replay_preserve_pinned_profile(
    client, document_store, job_queue, profile_mode
):
    document_id = await _upload_text(client)
    expected_version = None
    expected_hash = DEFAULT_GRAPH_EXTRACTION_PROFILE_HASH
    if profile_mode == 'explicit':
        created = _create_profile(document_store, 'Use explicit source statements.')
        expected_version = created['profile_version']
        expected_hash = created['profile_hash']

    queued = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        headers={'Idempotency-Key': 'stable-key'},
    )
    assert queued.status_code == 202, queued.text
    job = job_queue.get(queued.json()['job_id'])
    assert job.payload['graph_extraction_profile']['version'] == expected_version
    assert job.payload['graph_extraction_profile']['sha256'] == expected_hash
    pinned_state = document_store.get_graph_extraction_profile(SCOPE.group_id)
    assert pinned_state['pinned'] is True
    assert pinned_state['locked'] is True
    assert pinned_state['profile_version'] == expected_version
    assert pinned_state['profile_hash'] == expected_hash

    replay = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        headers={'Idempotency-Key': 'stable-key'},
    )
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == queued.json()['job_id']
    assert len(job_queue.list_jobs(job_type='document_ingest')) == 1

    conflicting_payload = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        params={'allow_unresolved_pages': True},
        headers={'Idempotency-Key': 'stable-key'},
    )
    assert conflicting_payload.status_code == 409, conflicting_payload.text
    preserved_state = document_store.get_graph_extraction_profile(SCOPE.group_id)
    assert preserved_state['pinned'] is True
    assert preserved_state['profile_version'] == expected_version
    assert preserved_state['profile_hash'] == expected_hash
    preserved_job = job_queue.get(queued.json()['job_id'])
    assert preserved_job.payload == job.payload
    assert len(job_queue.list_jobs(job_type='document_ingest')) == 1


def _ingest_in_thread(
    database_path: str,
    storage_path: str,
    document_id: str,
    *,
    idempotency_key: str,
    barrier: Barrier,
) -> Any:
    store = DocumentStore(database_path, storage_path)
    queue = SQLiteJobQueue(database_path)
    try:
        barrier.wait(timeout=10)
        return asyncio.run(
            ingest_document(
                document_id,
                store,
                PRINCIPAL,
                cast(Any, _settings()),
                queue,
                idempotency_key=idempotency_key,
                allow_unresolved_pages=False,
            )
        )
    except BaseException as error:
        return error
    finally:
        store.close()
        queue.close()


@pytest.mark.asyncio
async def test_concurrent_ingest_rollback_preserves_accepted_pin_and_job(
    client, document_store, job_queue
):
    document_id = await _upload_text(client)
    failing_document_id = await _upload_text(client, variant=' concurrent rollback')
    created = _create_profile(document_store, 'Use explicit source statements.')
    assert created['profile_version'] == 1
    expected_hash = profile_sha256(_profile('Use explicit source statements.'))
    connection = sqlite3.connect(document_store.database_path)
    try:
        connection.execute(
            """CREATE TRIGGER reject_synthetic_concurrent_ingest
            BEFORE INSERT ON business_jobs
            WHEN NEW.job_type = 'document_ingest'
                AND NEW.idempotency_key = 'failing-key'
            BEGIN
                SELECT RAISE(ABORT, 'synthetic concurrent enqueue failure');
            END"""
        )
        connection.commit()
    finally:
        connection.close()

    barrier = Barrier(2)
    with ThreadPoolExecutor(max_workers=2) as executor:
        failing = executor.submit(
            _ingest_in_thread,
            document_store.database_path,
            str(document_store.storage_path),
            failing_document_id,
            idempotency_key='failing-key',
            barrier=barrier,
        )
        succeeding = executor.submit(
            _ingest_in_thread,
            document_store.database_path,
            str(document_store.storage_path),
            document_id,
            idempotency_key='succeeding-key',
            barrier=barrier,
        )
        failing_result = failing.result(timeout=30)
        succeeding_result = succeeding.result(timeout=30)

    assert isinstance(failing_result, sqlite3.IntegrityError)
    assert succeeding_result.job_type == 'document_ingest'
    jobs = job_queue.list_jobs(job_type='document_ingest')
    assert [job.job_id for job in jobs] == [succeeding_result.job_id]
    state = document_store.get_graph_extraction_profile(SCOPE.group_id)
    assert state['pinned'] is True
    assert state['profile_version'] == 1
    assert state['profile_hash'] == expected_hash
    assert jobs[0].payload['graph_extraction_profile'] == {
        'version': 1,
        'sha256': expected_hash,
        'profile': state['profile'],
    }
