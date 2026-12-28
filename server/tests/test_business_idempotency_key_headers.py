from __future__ import annotations

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pymupdf as fitz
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
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import get_settings

GRAPH_SCOPE = 'public-books-graph'
CORPUS_ID = 'public-books'
OVERSIZED_KEY = 'sensitive-header-value-' + 'x' * (201 - len('sensitive-header-value-'))
VALID_BOUNDARY_KEY = 'k' * 200
EXPECTED_REJECTION_DETAIL = 'Idempotency-Key must contain 1 to 200 characters'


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
async def client(document_store, repository, job_queue) -> AsyncIterator[AsyncClient]:
    settings = SimpleNamespace(
        model_name='synthetic-model',
        openai_api_key='synthetic-key',
        openai_base_url=None,
        embedding_model_id='synthetic-embedding',
        graphiti_embedding_model='synthetic-embedding',
        embedding_base_url=None,
    )
    overrides = {
        get_document_store: lambda: document_store,
        get_business_repository: lambda: repository,
        get_job_queue: lambda: job_queue,
        _get_document_store: lambda: document_store,
        get_business_principal: lambda: BusinessPrincipal(
            subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN}
        ),
        get_settings: lambda: settings,
    }
    previous = {
        dependency: app.dependency_overrides[dependency]
        for dependency in overrides
        if dependency in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
            yield value
    finally:
        for dependency in overrides:
            app.dependency_overrides.pop(dependency, None)
        app.dependency_overrides.update(previous)


async def _upload_text_document(client: AsyncClient, *, variant: str = '') -> str:
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': CORPUS_ID,
            'group_id': GRAPH_SCOPE,
            'authorization_note': 'Open synthetic publication',
            'chunk_min_characters': 0,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
        files={
            'file': (
                'synthetic.txt',
                (
                    b'Synthetic source describes coordinated movement across the test corridor. '
                    b'Alpha supports Beta during the simulated exercise. '
                )
                * 20
                + variant.encode(),
                'text/plain',
            )
        },
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id']


async def _upload_pdf_document(client: AsyncClient, *, variant: str = '') -> str:
    pdf = fitz.open()
    for index in range(2):
        page = pdf.new_page()
        if variant:
            page.insert_text((72, 72), f'{variant} page {index + 1}')
    try:
        content = pdf.tobytes()
    finally:
        pdf.close()
    response = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': CORPUS_ID,
            'group_id': GRAPH_SCOPE,
            'authorization_note': 'Open synthetic publication',
        },
        files={'file': ('synthetic.pdf', content, 'application/pdf')},
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id']


def _create_generation_task(repository: BusinessRepository):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Synthetic idempotency scenario',
            initial_situation={'area': 'synthetic-area'},
            forces=[{'unit': 'synthetic-unit'}],
        )
    )
    repository.submit_template_for_review(
        template.template_id, template.version, actor='synthetic-admin'
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-reviewer',
    )
    repository.set_template_status(
        template.template_id, template.version, TemplateStatus.PUBLISHED, actor='synthetic-admin'
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope=GRAPH_SCOPE,
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope=GRAPH_SCOPE,
        )
    )
    return snapshot, task


def _generation_payload(snapshot: Any) -> dict[str, Any]:
    return {
        'scenario_id': str(snapshot.scenario_id),
        'scenario_snapshot_version': snapshot.snapshot_version,
        'question_count': 1,
        'coverage_goals': ['synthetic goal'],
        'think_template_version': 'think-v1',
        'think_template': 'Synthetic think template.',
        'answer_template_version': 'answer-v1',
        'answer_template': 'Synthetic answer template.',
        'instruction': 'Use synthetic context.',
    }


def _assert_overlength_rejected(response, key: str) -> None:
    assert len(key) == 201
    assert response.status_code == 422, response.text
    assert response.json() == {'detail': EXPECTED_REJECTION_DETAIL}
    assert key not in response.text
    assert 'sensitive-header-value-' not in response.text


@pytest.mark.asyncio
async def test_ingest_rejects_overlength_idempotency_key_before_side_effects(
    client, document_store, job_queue
):
    document_id = await _upload_text_document(client)

    response = await client.post(
        f'/api/v1/documents/{document_id}/ingest',
        headers={'Idempotency-Key': OVERSIZED_KEY},
    )

    _assert_overlength_rejected(response, OVERSIZED_KEY)
    assert job_queue.list_jobs() == []
    state = document_store.get_graph_extraction_profile(GRAPH_SCOPE)
    assert state['pinned'] is False
    assert state['locked'] is False
    assert state['profile_hash'] is None
    document = document_store.get(document_id)
    assert document is not None
    assert document.ingest_status == 'not_started'


@pytest.mark.asyncio
async def test_ingest_preserves_absent_and_exact_boundary_idempotency_keys(client, job_queue):
    absent_document_id = await _upload_text_document(client)
    absent = await client.post(f'/api/v1/documents/{absent_document_id}/ingest')
    assert absent.status_code == 202, absent.text
    absent_job = job_queue.get(absent.json()['job_id'])
    assert absent_job.idempotency_key is None

    document_id = await _upload_text_document(client, variant='second')
    url = f'/api/v1/documents/{document_id}/ingest'
    first = await client.post(url, headers={'Idempotency-Key': VALID_BOUNDARY_KEY})
    assert first.status_code == 202, first.text
    first_job = job_queue.get(first.json()['job_id'])
    assert first_job.idempotency_key == VALID_BOUNDARY_KEY

    replay = await client.post(url, headers={'Idempotency-Key': VALID_BOUNDARY_KEY})
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == first.json()['job_id']

    conflict = await client.post(
        url,
        params={'allow_unresolved_pages': True},
        headers={'Idempotency-Key': VALID_BOUNDARY_KEY},
    )
    assert conflict.status_code == 409, conflict.text
    assert 'idempotency key' in conflict.json()['detail']
    assert len(job_queue.list_jobs(job_type='document_ingest')) == 2


@pytest.mark.asyncio
async def test_page_enrichment_rejects_overlength_idempotency_key_before_side_effects(
    client, document_store, job_queue
):
    document_id = await _upload_pdf_document(client)

    response = await client.post(
        f'/api/v1/documents/{document_id}/page-enrichment-jobs',
        json={'page_numbers': [1]},
        headers={'Idempotency-Key': OVERSIZED_KEY},
    )

    _assert_overlength_rejected(response, OVERSIZED_KEY)
    assert job_queue.list_jobs() == []
    document = document_store.get(document_id)
    assert document is not None
    assert document.ingest_status == 'not_started'
    assert all(page.text == '' for page in document.pages)


@pytest.mark.asyncio
async def test_page_enrichment_preserves_absent_and_exact_boundary_idempotency_keys(
    client, job_queue
):
    absent_document_id = await _upload_pdf_document(client)
    absent = await client.post(
        f'/api/v1/documents/{absent_document_id}/page-enrichment-jobs',
        json={'page_numbers': [1]},
    )
    assert absent.status_code == 202, absent.text
    absent_job = job_queue.get(absent.json()['job_id'])
    assert absent_job.idempotency_key is None

    document_id = await _upload_pdf_document(client, variant='second')
    url = f'/api/v1/documents/{document_id}/page-enrichment-jobs'
    first = await client.post(url, json={}, headers={'Idempotency-Key': VALID_BOUNDARY_KEY})
    assert first.status_code == 202, first.text
    first_job = job_queue.get(first.json()['job_id'])
    assert first_job.idempotency_key == VALID_BOUNDARY_KEY

    replay = await client.post(url, json={}, headers={'Idempotency-Key': VALID_BOUNDARY_KEY})
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == first.json()['job_id']

    conflict = await client.post(
        url,
        json={'page_numbers': [2]},
        headers={'Idempotency-Key': VALID_BOUNDARY_KEY},
    )
    assert conflict.status_code == 409, conflict.text
    assert 'idempotency key' in conflict.json()['detail']
    assert len(job_queue.list_jobs(job_type='page_enrichment')) == 2


@pytest.mark.asyncio
async def test_generation_rejects_overlength_idempotency_key_before_side_effects(
    client, repository, job_queue
):
    snapshot, task = _create_generation_task(repository)

    response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=_generation_payload(snapshot),
        headers={'Idempotency-Key': OVERSIZED_KEY},
    )

    _assert_overlength_rejected(response, OVERSIZED_KEY)
    assert job_queue.list_jobs() == []
    stored_task = repository.get_task(task.task_id)
    assert stored_task is not None
    assert stored_task.status is TaskStatus.QUEUED


@pytest.mark.asyncio
async def test_generation_preserves_absent_and_exact_boundary_idempotency_keys(
    client, repository, job_queue
):
    snapshot, absent_task = _create_generation_task(repository)
    body = _generation_payload(snapshot)
    absent = await client.post(
        f'/api/v1/tasks/{absent_task.task_id}/generate',
        json=body,
    )
    assert absent.status_code == 202, absent.text
    absent_job = job_queue.get(absent.json()['job_id'])
    assert absent_job.idempotency_key is None

    boundary_task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope=GRAPH_SCOPE,
        )
    )
    url = f'/api/v1/tasks/{boundary_task.task_id}/generate'
    first = await client.post(url, json=body, headers={'Idempotency-Key': VALID_BOUNDARY_KEY})
    assert first.status_code == 202, first.text
    first_job = job_queue.get(first.json()['job_id'])
    assert first_job.idempotency_key == VALID_BOUNDARY_KEY

    replay = await client.post(url, json=body, headers={'Idempotency-Key': VALID_BOUNDARY_KEY})
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == first.json()['job_id']

    conflict = await client.post(
        url,
        json={**body, 'question_count': 2},
        headers={'Idempotency-Key': VALID_BOUNDARY_KEY},
    )
    assert conflict.status_code == 409, conflict.text
    assert 'idempotency key' in conflict.json()['detail']
    assert len(job_queue.list_jobs(job_type='dataset_generation')) == 2
