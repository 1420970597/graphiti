from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from hashlib import sha256
from types import SimpleNamespace
from typing import Any

import pymupdf as fitz
import pytest
import pytest_asyncio
from graphiti_core.embedder.client import EMBEDDING_DIM
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_integrity import validate_document_source
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import (
    INGEST_ACTIVE_CONFLICT_DETAIL,
    PAGE_ENRICHMENT_ACTIVE_CONFLICT_DETAIL,
    PAGE_ENRICHMENT_OVERLAP_DETAIL,
    get_document_store,
)
from graph_service.business.jobs import (
    ACTOR_QUOTA_EXCEEDED_ERROR,
    QUEUE_CAPACITY_EXCEEDED_ERROR,
    ActiveResourceConflictError,
    IdempotencyConflictError,
    SQLiteJobQueue,
    document_ingest_resource_key,
    page_enrichment_resource_key,
)
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.provider_config import (
    PROVIDER_CONFIG_FINGERPRINT_KEY,
    PROVIDER_CONFIG_INVALID_ERROR,
    bind_provider_config,
    provider_config_fingerprint,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import get_settings

GRAPH_SCOPE = 'public-books-graph'
CORPUS_ID = 'public-books'
ADMIN = BusinessPrincipal(subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN})
DATA_ADMIN = BusinessPrincipal(subject='synthetic-data-admin', roles={BusinessRole.DATA_ADMIN})
REVIEWER = BusinessPrincipal(subject='synthetic-reviewer', roles={BusinessRole.REVIEWER})


def _settings(
    *,
    model_name: str = 'synthetic-vision-model',
    base_url: str = 'https://provider.invalid/v1',
    api_key: str = 'synthetic-key',
) -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key=api_key,
        openai_base_url=base_url,
        model_name=model_name,
        embedding_model_id='synthetic-embedding',
        graphiti_embedding_model='synthetic-embedding',
        embedding_base_url=None,
    )


class ApiHarness:
    def __init__(
        self,
        *,
        client: AsyncClient,
        document_store: DocumentStore,
        repository: BusinessRepository,
        state: dict[str, Any],
    ) -> None:
        self.client = client
        self.document_store = document_store
        self.repository = repository
        self.state = state

    @property
    def queue(self) -> SQLiteJobQueue:
        return self.state['queue']

    def replace_queue(
        self,
        *,
        active_limit: int | None = None,
        actor_active_limit: int | None = None,
    ) -> None:
        self.state['queue'].close()
        self.state['queue'] = SQLiteJobQueue(
            self.document_store.database_path,
            active_limit=active_limit,
            actor_active_limit=actor_active_limit,
        )

    def set_settings(self, settings: SimpleNamespace) -> None:
        self.state['settings'] = settings

    def set_principal(self, principal: BusinessPrincipal) -> None:
        self.state['principal'] = principal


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


@pytest_asyncio.fixture
async def harness(document_store, repository) -> AsyncIterator[ApiHarness]:
    state: dict[str, Any] = {
        'queue': SQLiteJobQueue(document_store.database_path),
        'settings': _settings(),
        'principal': ADMIN,
    }
    overrides = {
        get_document_store: lambda: document_store,
        get_business_repository: lambda: repository,
        get_job_queue: lambda: state['queue'],
        _get_document_store: lambda: document_store,
        get_business_principal: lambda: state['principal'],
        get_settings: lambda: state['settings'],
    }
    app.dependency_overrides.update(overrides)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            yield ApiHarness(
                client=client,
                document_store=document_store,
                repository=repository,
                state=state,
            )
    finally:
        for dependency in overrides:
            app.dependency_overrides.pop(dependency, None)
        state['queue'].close()


def _text_pdf_pages(page_count: int) -> bytes:
    document = fitz.open()
    try:
        for page_index in range(page_count):
            page = document.new_page()
            page.insert_text(
                (72, 72),
                f'Synthetic page {page_index + 1} describes coordinated movement '
                'across the test corridor.',
                fontsize=11,
            )
        return document.tobytes()
    finally:
        document.close()


async def _upload_pdf(harness: ApiHarness, page_count: int = 4) -> str:
    response = await harness.client.post(
        '/api/v1/documents',
        params={
            'corpus_id': CORPUS_ID,
            'group_id': GRAPH_SCOPE,
            'authorization_note': 'Open synthetic publication',
            'chunk_min_characters': 0,
            'chunk_max_characters': 256,
            'chunk_overlap_characters': 32,
        },
        files={'file': ('book.pdf', _text_pdf_pages(page_count), 'application/pdf')},
    )
    assert response.status_code == 201, response.text
    return response.json()['document_id']


def _legacy_ingest_payload(
    harness: ApiHarness,
    document_id: str,
    *,
    settings: SimpleNamespace | None = None,
    actor: str = ADMIN.subject,
    allow_unresolved_pages: bool = False,
) -> dict[str, Any]:
    document = harness.document_store.get(document_id)
    assert document is not None
    active_settings = settings or harness.state['settings']
    source_snapshot_sha256 = validate_document_source(document, requested_document_id=document_id)
    assert source_snapshot_sha256 is not None
    embedding_profile_id = sha256(
        (
            f'{active_settings.embedding_base_url or "fastembed-local"}\n'
            f'{active_settings.embedding_model_id or active_settings.graphiti_embedding_model}\n'
            f'{EMBEDDING_DIM}'
        ).encode()
    ).hexdigest()
    return {
        'document_id': document.document_id,
        'allow_unresolved_pages': allow_unresolved_pages,
        'graph_scope': document.group_id,
        'corpus_id': document.corpus_id,
        'actor': actor,
        'source_snapshot_sha256': source_snapshot_sha256,
        'embedding_profile_id': embedding_profile_id,
        'graph_extraction_profile': harness.document_store.get_graph_extraction_profile_snapshot(
            document.group_id
        ),
    }


@pytest.mark.asyncio
async def test_ingest_replays_identical_request_and_rejects_changed_options(harness) -> None:
    document_id = await _upload_pdf(harness)
    url = f'/api/v1/documents/{document_id}/ingest'

    first = await harness.client.post(url)
    assert first.status_code == 202, first.text
    replay = await harness.client.post(url)
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == first.json()['job_id']

    conflict = await harness.client.post(url, params={'allow_unresolved_pages': True})
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()['detail'] == INGEST_ACTIVE_CONFLICT_DETAIL
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1
    events = harness.queue.list_events(first.json()['job_id'])
    assert [event.event_type for event in events] == ['enqueued']


@pytest.mark.asyncio
async def test_ingest_replays_at_capacity_and_maps_quota_errors(harness) -> None:
    harness.replace_queue(active_limit=None, actor_active_limit=1)
    first_document = await _upload_pdf(harness)
    second_document = await _upload_pdf(harness)

    first = await harness.client.post(f'/api/v1/documents/{first_document}/ingest')
    assert first.status_code == 202, first.text
    replay = await harness.client.post(f'/api/v1/documents/{first_document}/ingest')
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == first.json()['job_id']

    quota = await harness.client.post(f'/api/v1/documents/{second_document}/ingest')
    assert quota.status_code == 429, quota.text
    assert quota.json()['detail'] == ACTOR_QUOTA_EXCEEDED_ERROR
    assert 'synthetic-admin' not in quota.text

    harness.replace_queue(active_limit=1)
    capacity = await harness.client.post(f'/api/v1/documents/{second_document}/ingest')
    assert capacity.status_code == 503, capacity.text
    assert capacity.json()['detail'] == QUEUE_CAPACITY_EXCEEDED_ERROR
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1


@pytest.mark.asyncio
async def test_ingest_capacity_rejection_does_not_pin_extraction_profile(harness) -> None:
    harness.replace_queue(active_limit=1)
    harness.queue.enqueue('synthetic_blocker', {'document_id': 'blocker'})
    document_id = await _upload_pdf(harness)

    response = await harness.client.post(f'/api/v1/documents/{document_id}/ingest')

    assert response.status_code == 503, response.text
    assert response.json()['detail'] == QUEUE_CAPACITY_EXCEEDED_ERROR
    profile = harness.document_store.get_graph_extraction_profile(GRAPH_SCOPE)
    assert profile['pinned'] is False
    assert harness.queue.list_jobs(job_type='document_ingest') == []


@pytest.mark.asyncio
async def test_page_enrichment_disjoint_batches_replay_and_overlap_guard(harness) -> None:
    document_id = await _upload_pdf(harness)
    url = f'/api/v1/documents/{document_id}/page-enrichment-jobs'

    first = await harness.client.post(url, json={'page_numbers': [1, 2]})
    assert first.status_code == 202, first.text
    disjoint = await harness.client.post(url, json={'page_numbers': [3, 4]})
    assert disjoint.status_code == 202, disjoint.text
    assert disjoint.json()['job_id'] != first.json()['job_id']

    replay = await harness.client.post(url, json={'page_numbers': [2, 1]})
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == first.json()['job_id']

    overlap = await harness.client.post(url, json={'page_numbers': [2]})
    assert overlap.status_code == 409, overlap.text
    assert overlap.json()['detail'] == PAGE_ENRICHMENT_OVERLAP_DETAIL
    assert len(harness.queue.list_jobs(job_type='page_enrichment')) == 2


@pytest.mark.asyncio
async def test_page_enrichment_provider_change_is_fixed_conflict(harness) -> None:
    document_id = await _upload_pdf(harness, page_count=1)
    url = f'/api/v1/documents/{document_id}/page-enrichment-jobs'

    first = await harness.client.post(url, json={'page_numbers': [1]})
    assert first.status_code == 202, first.text
    harness.set_settings(_settings(model_name='other-vision-model'))
    conflict = await harness.client.post(url, json={'page_numbers': [1]})

    assert conflict.status_code == 409, conflict.text
    assert conflict.json()['detail'] == PAGE_ENRICHMENT_ACTIVE_CONFLICT_DETAIL
    assert len(harness.queue.list_jobs(job_type='page_enrichment')) == 1


@pytest.mark.asyncio
async def test_page_enrichment_empty_selection_covers_all_pages_while_active(
    harness,
) -> None:
    document_id = await _upload_pdf(harness)
    url = f'/api/v1/documents/{document_id}/page-enrichment-jobs'

    all_pages = await harness.client.post(url, json={'page_numbers': []})
    assert all_pages.status_code == 202, all_pages.text
    explicit = await harness.client.post(url, json={'page_numbers': [1]})

    assert explicit.status_code == 409, explicit.text
    assert explicit.json()['detail'] == PAGE_ENRICHMENT_OVERLAP_DETAIL


@pytest.mark.asyncio
async def test_queue_depth_endpoint_is_operator_only_and_aggregate(harness) -> None:
    harness.replace_queue(active_limit=5, actor_active_limit=2)
    past = datetime(2000, 1, 1, tzinfo=UTC)
    harness.queue.enqueue(
        'document_ingest', {'document_id': 'doc-1'}, quota_actor='synthetic-admin', now=past
    )
    claimed = harness.queue.claim_next('worker-1', lease_seconds=1, now=past)
    assert claimed is not None

    response = await harness.client.get('/api/v1/jobs/queue-depth')

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {
        'active',
        'queued',
        'running',
        'retry_wait',
        'oldest_claimable_waiting_age_seconds',
        'expired_running_leases',
        'unreconciled_terminal',
        'actor_active',
        'active_limit',
        'actor_active_limit',
    }
    assert body == {
        'active': 1,
        'queued': 0,
        'running': 1,
        'retry_wait': 0,
        'oldest_claimable_waiting_age_seconds': None,
        'expired_running_leases': 1,
        'unreconciled_terminal': 0,
        'actor_active': 1,
        'active_limit': 5,
        'actor_active_limit': 2,
    }
    assert 'synthetic-admin' not in response.text
    assert 'doc-1' not in response.text
    assert str(claimed.job_id) not in response.text

    harness.set_principal(REVIEWER)
    forbidden = await harness.client.get('/api/v1/jobs/queue-depth')
    assert forbidden.status_code == 403, forbidden.text

    app.dependency_overrides.pop(get_business_principal)
    anonymous = await harness.client.get('/api/v1/jobs/queue-depth')
    assert anonymous.status_code == 401, anonymous.text


@pytest.mark.asyncio
async def test_queue_depth_endpoint_allows_data_admin(harness) -> None:
    harness.set_principal(DATA_ADMIN)

    response = await harness.client.get('/api/v1/jobs/queue-depth')

    assert response.status_code == 200, response.text
    assert response.json() == {
        'active': 0,
        'queued': 0,
        'running': 0,
        'retry_wait': 0,
        'oldest_claimable_waiting_age_seconds': None,
        'expired_running_leases': 0,
        'unreconciled_terminal': 0,
        'actor_active': 0,
        'active_limit': None,
        'actor_active_limit': None,
    }
    assert DATA_ADMIN.subject not in response.text


@pytest.mark.asyncio
async def test_page_enrichment_legacy_key_replays_across_page_order_normalization(
    harness,
) -> None:
    document_id = await _upload_pdf(harness)
    document = harness.document_store.get(document_id)
    assert document is not None
    settings = harness.state['settings']
    request_fields = {
        'document_id': document.document_id,
        'graph_scope': document.group_id,
        'corpus_id': document.corpus_id,
        'page_numbers': [2, 1],
        'actor': ADMIN.subject,
    }
    legacy = harness.queue.enqueue(
        'page_enrichment',
        {**request_fields, **bind_provider_config(settings).payload_fields()},
        idempotency_key='legacy-page-key',
        resource_key=page_enrichment_resource_key(document.document_id, [2, 1]),
        request_identity_payload={
            **request_fields,
            'model_id': settings.model_name,
            'base_url': settings.openai_base_url,
        },
    )
    url = f'/api/v1/documents/{document_id}/page-enrichment-jobs'

    replay = await harness.client.post(
        url, json={'page_numbers': [1, 2]}, headers={'Idempotency-Key': 'legacy-page-key'}
    )
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == str(legacy.job_id)

    harness.set_settings(_settings(model_name='other-vision-model'))
    provider_conflict = await harness.client.post(
        url, json={'page_numbers': [1, 2]}, headers={'Idempotency-Key': 'legacy-page-key'}
    )
    assert provider_conflict.status_code == 409, provider_conflict.text

    harness.set_settings(_settings())
    selection_conflict = await harness.client.post(
        url, json={'page_numbers': [1, 3]}, headers={'Idempotency-Key': 'legacy-page-key'}
    )
    assert selection_conflict.status_code == 409, selection_conflict.text
    assert len(harness.queue.list_jobs(job_type='page_enrichment')) == 1


@pytest.mark.asyncio
async def test_ingest_persists_effective_provider_binding(harness) -> None:
    document_id = await _upload_pdf(harness)
    response = await harness.client.post(f'/api/v1/documents/{document_id}/ingest')
    assert response.status_code == 202, response.text
    payload = harness.queue.get(response.json()['job_id']).payload
    assert payload['base_url'] == 'https://provider.invalid/v1'
    assert payload['model_id'] == 'synthetic-vision-model'
    assert payload[PROVIDER_CONFIG_FINGERPRINT_KEY] == provider_config_fingerprint(
        'https://provider.invalid/v1', 'synthetic-vision-model'
    )


@pytest.mark.asyncio
async def test_ingest_maps_invalid_provider_config_to_sanitized_503(harness) -> None:
    document_id = await _upload_pdf(harness)
    harness.set_settings(
        SimpleNamespace(
            openai_api_key='synthetic-key',
            openai_base_url='not-a-url',
            model_name='synthetic-vision-model',
            embedding_model_id='synthetic-embedding',
            graphiti_embedding_model='synthetic-embedding',
            embedding_base_url=None,
        )
    )
    response = await harness.client.post(f'/api/v1/documents/{document_id}/ingest')
    assert response.status_code == 503, response.text
    assert response.json()['detail'] == PROVIDER_CONFIG_INVALID_ERROR
    assert harness.queue.list_jobs(job_type='document_ingest') == []


def _complete_job(harness: ApiHarness, job_id: Any) -> None:
    claimed = harness.queue.claim_next('legacy-ingest-worker')
    assert claimed is not None
    assert claimed.job_id == job_id
    assert claimed.lease_token is not None
    completed = harness.queue.complete(job_id, claimed.lease_token, result={'legacy': True})
    assert completed.status == 'succeeded'


def _recorded_provider_legacy_payload(harness: ApiHarness, document_id: str) -> dict[str, Any]:
    settings = harness.state['settings']
    return {
        **_legacy_ingest_payload(harness, document_id, settings=settings),
        'model_id': settings.model_name,
        'base_url': settings.openai_base_url,
    }


@pytest.mark.asyncio
async def test_ingest_recorded_provider_legacy_key_replays_same_config_and_rejects_actor_scope(
    harness,
) -> None:
    document_id = await _upload_pdf(harness)
    legacy_payload = _recorded_provider_legacy_payload(harness, document_id)
    resource_key = document_ingest_resource_key(document_id)
    legacy = harness.queue.enqueue(
        'document_ingest',
        legacy_payload,
        idempotency_key='legacy-ingest-key',
        resource_key=resource_key,
        request_identity_payload=legacy_payload,
    )
    _complete_job(harness, legacy.job_id)
    harness.set_settings(
        _settings(
            model_name='synthetic-vision-model',
            base_url='https://provider.invalid/v1',
            api_key='rotated-key',
        )
    )
    url = f'/api/v1/documents/{document_id}/ingest'

    replay = await harness.client.post(url, headers={'Idempotency-Key': 'legacy-ingest-key'})
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == str(legacy.job_id)
    assert replay.json()['status'] == 'succeeded'
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1

    harness.set_principal(
        BusinessPrincipal(subject='different-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    actor_conflict = await harness.client.post(
        url, headers={'Idempotency-Key': 'legacy-ingest-key'}
    )
    assert actor_conflict.status_code == 409, actor_conflict.text
    assert 'idempotency key' in str(actor_conflict.json()['detail'])

    with pytest.raises(IdempotencyConflictError):
        harness.queue.enqueue(
            'document_ingest',
            {**legacy_payload, 'graph_scope': 'other-graph', 'actor': ADMIN.subject},
            idempotency_key='legacy-ingest-key',
            resource_key=resource_key,
            request_identity_payload={
                **legacy_payload,
                'graph_scope': 'other-graph',
                'actor': ADMIN.subject,
            },
        )
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1


@pytest.mark.asyncio
async def test_ingest_recorded_provider_legacy_active_replays_same_config_and_rejects_actor_drift(
    harness,
) -> None:
    document_id = await _upload_pdf(harness)
    legacy_payload = _recorded_provider_legacy_payload(harness, document_id)
    resource_key = document_ingest_resource_key(document_id)
    legacy = harness.queue.enqueue(
        'document_ingest',
        legacy_payload,
        resource_key=resource_key,
        request_identity_payload=legacy_payload,
    )
    harness.set_settings(
        _settings(
            model_name='synthetic-vision-model',
            base_url='https://provider.invalid/v1',
            api_key='rotated-key',
        )
    )
    url = f'/api/v1/documents/{document_id}/ingest'

    replay = await harness.client.post(url)
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == str(legacy.job_id)
    assert replay.json()['status'] == 'queued'
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1

    harness.set_principal(
        BusinessPrincipal(subject='different-admin', roles={BusinessRole.SYSTEM_ADMIN})
    )
    actor_conflict = await harness.client.post(url)
    assert actor_conflict.status_code == 409, actor_conflict.text
    assert actor_conflict.json()['detail'] == INGEST_ACTIVE_CONFLICT_DETAIL

    with pytest.raises(ActiveResourceConflictError):
        harness.queue.enqueue(
            'document_ingest',
            {**legacy_payload, 'graph_scope': 'other-graph'},
            resource_key=resource_key,
            request_identity_payload={**legacy_payload, 'graph_scope': 'other-graph'},
        )
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'changed_settings',
    [
        None,
        {'base_url': 'https://other-provider.invalid/v1'},
        {'model_name': 'different-vision-model'},
    ],
    ids=['same-config', 'base-url-drift', 'model-drift'],
)
async def test_ingest_fully_unbound_legacy_key_rejects_replay_and_provider_drift(
    harness, changed_settings: dict[str, str] | None
) -> None:
    document_id = await _upload_pdf(harness)
    legacy_payload = _legacy_ingest_payload(harness, document_id)
    resource_key = document_ingest_resource_key(document_id)
    legacy = harness.queue.enqueue(
        'document_ingest',
        legacy_payload,
        idempotency_key='unbound-ingest-key',
        resource_key=resource_key,
    )
    _complete_job(harness, legacy.job_id)
    if changed_settings is not None:
        harness.set_settings(_settings(**changed_settings))
    url = f'/api/v1/documents/{document_id}/ingest'

    conflict = await harness.client.post(url, headers={'Idempotency-Key': 'unbound-ingest-key'})
    assert conflict.status_code == 409, conflict.text
    assert 'idempotency key' in str(conflict.json()['detail'])
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1
    assert harness.queue.get(legacy.job_id).status == 'succeeded'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'changed_settings',
    [
        None,
        {'base_url': 'https://other-provider.invalid/v1'},
        {'model_name': 'different-vision-model'},
    ],
    ids=['same-config', 'base-url-drift', 'model-drift'],
)
async def test_ingest_fully_unbound_legacy_active_rejects_replay_and_provider_drift(
    harness, changed_settings: dict[str, str] | None
) -> None:
    document_id = await _upload_pdf(harness)
    legacy_payload = _legacy_ingest_payload(harness, document_id)
    resource_key = document_ingest_resource_key(document_id)
    legacy = harness.queue.enqueue('document_ingest', legacy_payload, resource_key=resource_key)
    if changed_settings is not None:
        harness.set_settings(_settings(**changed_settings))
    url = f'/api/v1/documents/{document_id}/ingest'

    conflict = await harness.client.post(url)
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()['detail'] == INGEST_ACTIVE_CONFLICT_DETAIL
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1
    assert harness.queue.get(legacy.job_id).status == 'queued'


@pytest.mark.asyncio
async def test_ingest_bound_job_rejects_provider_drift_before_replay(harness) -> None:
    document_id = await _upload_pdf(harness)
    url = f'/api/v1/documents/{document_id}/ingest'
    first = await harness.client.post(url, headers={'Idempotency-Key': 'bound-ingest-key'})
    assert first.status_code == 202, first.text

    harness.set_settings(_settings(model_name='different-vision-model'))
    keyed_conflict = await harness.client.post(url, headers={'Idempotency-Key': 'bound-ingest-key'})
    assert keyed_conflict.status_code == 409, keyed_conflict.text
    assert 'idempotency key' in str(keyed_conflict.json()['detail'])

    active_conflict = await harness.client.post(url)
    assert active_conflict.status_code == 409, active_conflict.text
    assert active_conflict.json()['detail'] == INGEST_ACTIVE_CONFLICT_DETAIL
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'changed_settings',
    [
        {'base_url': 'https://other-provider.invalid/v1'},
        {'model_name': 'different-vision-model'},
    ],
)
async def test_ingest_legacy_recorded_provider_payload_rejects_provider_drift(
    harness, changed_settings: dict[str, str]
) -> None:
    document_id = await _upload_pdf(harness)
    legacy_payload = _recorded_provider_legacy_payload(harness, document_id)
    resource_key = document_ingest_resource_key(document_id)
    legacy = harness.queue.enqueue(
        'document_ingest',
        legacy_payload,
        idempotency_key='legacy-provider-key',
        resource_key=resource_key,
        request_identity_payload=legacy_payload,
    )
    url = f'/api/v1/documents/{document_id}/ingest'
    replay = await harness.client.post(url, headers={'Idempotency-Key': 'legacy-provider-key'})
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == str(legacy.job_id)
    _complete_job(harness, legacy.job_id)
    harness.set_settings(_settings(**changed_settings))

    keyed_conflict = await harness.client.post(
        url, headers={'Idempotency-Key': 'legacy-provider-key'}
    )
    assert keyed_conflict.status_code == 409, keyed_conflict.text
    assert 'idempotency key' in str(keyed_conflict.json()['detail'])
    assert len(harness.queue.list_jobs(job_type='document_ingest')) == 1
