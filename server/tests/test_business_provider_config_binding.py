from __future__ import annotations

import json
import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest
from fastapi import HTTPException

from graph_service.business import documents_router as documents_router_module
from graph_service.business import worker as worker_module
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.documents_router import (
    PageEnrichmentJobsRequest,
    create_page_enrichment_job,
)
from graph_service.business.generation import (
    GenerationModelParameters,
    GenerationRequest,
    generation_request_identity_payload,
)
from graph_service.business.generation_router import generate_task_samples
from graph_service.business.jobs import (
    IdempotencyConflictError,
    JobStatus,
    SQLiteJobQueue,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.provider_config import (
    DEFAULT_PROVIDER_BASE_URL,
    PROVIDER_CONFIG_DRIFT_ERROR,
    PROVIDER_CONFIG_FINGERPRINT_KEY,
    PROVIDER_CONFIG_INVALID_ERROR,
    PROVIDER_CONFIG_UNVERIFIABLE_ERROR,
    ProviderConfigDriftError,
    ProviderConfigInvalidError,
    ProviderConfigUnverifiableError,
    bind_provider_config,
    canonical_provider_base_url,
    provider_config_fingerprint,
    validate_queued_provider_config,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

OLD_ENDPOINT = 'https://old-provider.invalid/v1'
NEW_ENDPOINT = 'https://new-provider.invalid/v1'
OLD_SECRET = 'unit-test-old-secret'
NEW_SECRET = 'unit-test-new-secret'
VISION_MODEL = 'vision-model'
GENERATION_MODEL = 'generation-model'


def _settings(
    *,
    base_url: str | None = OLD_ENDPOINT,
    model_name: str | None = VISION_MODEL,
    api_key: str = OLD_SECRET,
) -> Any:
    return SimpleNamespace(
        openai_api_key=api_key,
        openai_base_url=base_url,
        model_name=model_name,
        business_worker_concurrency=1,
        business_page_enrichment_concurrency=1,
    )


def _principal() -> BusinessPrincipal:
    return BusinessPrincipal(
        subject='provider-binding-test',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'books'},
        graph_scopes={'books-graph'},
    )


def _document() -> SimpleNamespace:
    return SimpleNamespace(
        document_id='book-1',
        corpus_id='books',
        group_id='books-graph',
        source_format='pdf',
        ingest_status='not_started',
        page_count=2,
    )


def _page_document_store() -> Any:
    document = _document()
    return SimpleNamespace(get=lambda document_id: document if document_id == 'book-1' else None)


async def _create_page_job(
    queue: SQLiteJobQueue,
    settings: Any,
    *,
    idempotency_key: str | None = None,
    page_numbers: list[int] | None = None,
) -> UUID:
    response = await create_page_enrichment_job(
        'book-1',
        PageEnrichmentJobsRequest(page_numbers=[1] if page_numbers is None else page_numbers),
        cast(Any, _page_document_store()),
        _principal(),
        settings,
        queue,
        idempotency_key=idempotency_key,
    )
    return response.job_id


def _legacy_page_payload(
    settings: Any,
    *,
    page_numbers: list[int] | None = None,
) -> dict[str, Any]:
    return {
        'document_id': 'book-1',
        'graph_scope': 'books-graph',
        'corpus_id': 'books',
        'page_numbers': [1] if page_numbers is None else page_numbers,
        'actor': _principal().subject,
        'model_id': settings.model_name,
        'base_url': settings.openai_base_url,
    }


def _complete_sole_job(queue: SQLiteJobQueue, job_id: UUID) -> None:
    claimed = queue.claim_next('legacy-replay-worker')
    assert claimed is not None
    assert claimed.job_id == job_id
    assert claimed.lease_token is not None
    completed = queue.complete(job_id, claimed.lease_token, result={'legacy': True})
    assert completed.status is JobStatus.SUCCEEDED


def _create_generation_task(repository: BusinessRepository) -> tuple[Any, GenerationRequest]:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Provider binding scenario',
            initial_situation={'area': 'synthetic-area'},
            forces=[{'unit': 'synthetic-unit'}],
        )
    )
    repository.submit_template_for_review(template.template_id, 1, actor='test-admin')
    repository.review_template(template.template_id, 1, approved=True, actor='test-reviewer')
    repository.set_template_status(
        template.template_id, 1, TemplateStatus.PUBLISHED, actor='test-admin'
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='books-graph',
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='books-graph',
        )
    )
    request = GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        coverage_goals=['relationship explanation'],
        think_template_version='think-v1',
        think_template='Explain the evidence step by step.',
        answer_template_version='answer-v1',
        answer_template='Provide a structured training answer.',
    )
    return task, request


def _legacy_generation_payload(
    task: Any,
    request: GenerationRequest,
    settings: Any,
    principal: BusinessPrincipal | None = None,
) -> dict[str, Any]:
    effective_principal = principal or _principal()
    request_payload = generation_request_identity_payload(request)
    return {
        'task_id': str(task.task_id),
        'request': request_payload,
        'graph_scope': task.graph_scope,
        'corpus_ids': sorted(effective_principal.corpus_ids or [])
        if not effective_principal.can_access_all_scopes
        else [],
        'all_scopes': effective_principal.can_access_all_scopes,
        'model_id': settings.model_name,
        'generation_parameters': GenerationModelParameters().model_dump(mode='json'),
        'base_url': settings.openai_base_url,
        'actor': effective_principal.subject,
    }


async def _create_generation_job(
    repository: BusinessRepository,
    queue: SQLiteJobQueue,
    settings: Any,
    *,
    idempotency_key: str | None = None,
) -> tuple[UUID, UUID]:
    task, request = _create_generation_task(repository)
    response = await generate_task_samples(
        task.task_id,
        request,
        repository,
        settings,
        _principal(),
        queue,
        idempotency_key=idempotency_key,
    )
    return task.task_id, response.job_id


def test_provider_binding_resolves_effective_config_without_credentials() -> None:
    default_binding = bind_provider_config(
        _settings(base_url=None, model_name='model-a', api_key='first-key')
    )
    equivalent_binding = bind_provider_config(
        _settings(
            base_url='https://API.OPENAI.COM/v1/',
            model_name='model-a',
            api_key='second-key',
        )
    )

    assert default_binding == equivalent_binding
    assert default_binding.base_url == DEFAULT_PROVIDER_BASE_URL
    assert default_binding.fingerprint == provider_config_fingerprint(
        DEFAULT_PROVIDER_BASE_URL, 'model-a'
    )
    assert len(default_binding.fingerprint) == 64
    assert 'first-key' not in default_binding.payload_fields().__repr__()
    assert 'second-key' not in equivalent_binding.payload_fields().__repr__()
    assert canonical_provider_base_url(None) == DEFAULT_PROVIDER_BASE_URL
    assert canonical_provider_base_url(' https://provider.invalid/v1/ ') == (
        'https://provider.invalid/v1'
    )
    assert canonical_provider_base_url('   ') is None


def test_provider_config_url_validation_rejects_unsafe_or_malformed_endpoints() -> None:
    assert canonical_provider_base_url(None) == DEFAULT_PROVIDER_BASE_URL
    assert canonical_provider_base_url(' http://LOCALHOST:8000/v1/ ') == (
        'http://localhost:8000/v1'
    )
    assert canonical_provider_base_url('HTTPS://Provider.Invalid/v1/') == (
        'https://provider.invalid/v1'
    )
    assert canonical_provider_base_url('http://[2001:DB8::1]:8080/v1/') == (
        'http://[2001:db8::1]:8080/v1'
    )
    assert canonical_provider_base_url('http://api:8000/v1') == 'http://api:8000/v1'
    assert canonical_provider_base_url('https://BÜCHER.example/v1') == (
        'https://xn--bcher-kva.example/v1'
    )
    assert canonical_provider_base_url('https://provider.invalid./v1') == (
        'https://provider.invalid./v1'
    )

    invalid_urls = [
        '',
        '   ',
        'provider.invalid/v1',
        '/v1',
        'https://',
        'https:///v1',
        'ftp://provider.invalid/v1',
        'file:///tmp/provider',
        'https://user:pass@provider.invalid/v1',
        'https://provider.invalid/v1?token=secret',
        'https://provider.invalid/v1#fragment',
        'https://provider.invalid/v1?',
        'https://provider.invalid/v1#',
        'https://provider.invalid/v 1',
        'https://provider.invalid/v1\n',
        'https://provider.invalid/\x00v1',
        'https://provider.invalid/v1\u200b',
        'https://provider.invalid:0/v1',
        'https://provider.invalid:65536/v1',
        'https://provider.invalid:abc/v1',
        'https://provider.invalid:/v1',
        'https://provider.invalid:80:90/v1',
        'https://provider.invalid:' + '1' * 5000 + '/v1',
        'https://[not-an-ipv6]/v1',
        'https://[fe80::1%25eth0]/v1',
        'https://256.256.256.256/v1',
        'https://provider..invalid/v1',
        'https://.provider.invalid/v1',
        'https://-provider.invalid/v1',
        'https://provider-.invalid/v1',
        'https://provider$invalid/v1',
        'https://bad_host.example/v1',
        'https://provider.invalid\\v1',
    ]
    for invalid_url in invalid_urls:
        assert canonical_provider_base_url(invalid_url) is None, repr(invalid_url)

    invalid_settings = _settings(
        base_url=(
            'https://synthetic-user:synthetic-password@provider.invalid/v1'
            '?token=synthetic-query#synthetic-fragment'
        ),
        model_name=VISION_MODEL,
        api_key=OLD_SECRET,
    )
    with pytest.raises(ProviderConfigInvalidError) as error:
        bind_provider_config(invalid_settings)
    assert str(error.value) == PROVIDER_CONFIG_INVALID_ERROR
    for sentinel in (
        'synthetic-user',
        'synthetic-password',
        'provider.invalid',
        'synthetic-query',
        'synthetic-fragment',
        OLD_SECRET,
    ):
        assert sentinel not in str(error.value)
    with pytest.raises(ProviderConfigInvalidError) as long_port_error:
        bind_provider_config(
            _settings(
                base_url='https://provider.invalid:' + '1' * 5000 + '/v1',
                model_name=VISION_MODEL,
                api_key=OLD_SECRET,
            )
        )
    assert str(long_port_error.value) == PROVIDER_CONFIG_INVALID_ERROR


def test_provider_config_validation_policy_for_bound_and_legacy_payloads() -> None:
    current_settings = _settings(base_url=NEW_ENDPOINT, model_name='model-b', api_key=NEW_SECRET)
    bound = bind_provider_config(
        _settings(base_url=NEW_ENDPOINT, model_name='model-b', api_key=OLD_SECRET)
    )
    bound_payload = {'model_id': 'model-b', **bound.payload_fields()}

    binding = validate_queued_provider_config(bound_payload, current_settings)
    assert binding.base_url == NEW_ENDPOINT
    assert binding.model_id == 'model-b'
    assert binding.fingerprint == bound.fingerprint

    legacy_matching = {
        'base_url': 'https://NEW-PROVIDER.invalid/v1/',
        'model_id': 'model-b',
    }
    assert validate_queued_provider_config(legacy_matching, current_settings).base_url == (
        NEW_ENDPOINT
    )

    default_current = _settings(base_url=None, model_name='model-b')
    legacy_default_recorded = {'base_url': None, 'model_id': 'model-b'}
    assert validate_queued_provider_config(legacy_default_recorded, default_current).base_url == (
        DEFAULT_PROVIDER_BASE_URL
    )
    legacy_default_explicit = {
        'base_url': DEFAULT_PROVIDER_BASE_URL,
        'model_id': 'model-b',
    }
    assert validate_queued_provider_config(legacy_default_explicit, default_current).base_url == (
        DEFAULT_PROVIDER_BASE_URL
    )

    with pytest.raises(ProviderConfigDriftError, match=PROVIDER_CONFIG_DRIFT_ERROR):
        validate_queued_provider_config(
            {'base_url': OLD_ENDPOINT, 'model_id': 'model-b'}, current_settings
        )
    with pytest.raises(ProviderConfigDriftError, match=PROVIDER_CONFIG_DRIFT_ERROR):
        validate_queued_provider_config(
            {'base_url': NEW_ENDPOINT, 'model_id': 'model-a'}, current_settings
        )
    with pytest.raises(ProviderConfigDriftError, match=PROVIDER_CONFIG_DRIFT_ERROR):
        validate_queued_provider_config(
            {
                'model_id': 'model-b',
                **bind_provider_config(
                    _settings(
                        base_url=OLD_ENDPOINT,
                        model_name='model-b',
                    )
                ).payload_fields(),
            },
            current_settings,
        )
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config({'model_id': 'model-b'}, current_settings)
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config({'base_url': NEW_ENDPOINT}, current_settings)
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config(
            {'base_url': 123, 'model_id': 'model-b'},
            current_settings,
        )
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config(
            {'base_url': '   ', 'model_id': 'model-b'},
            current_settings,
        )
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config(
            legacy_matching,
            _settings(base_url='   ', model_name='model-b'),
        )
    tampered_fingerprint = {**bound_payload, PROVIDER_CONFIG_FINGERPRINT_KEY: '0' * 64}
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config(tampered_fingerprint, current_settings)
    inconsistent_endpoint = {**bound_payload, 'base_url': OLD_ENDPOINT}
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config(inconsistent_endpoint, current_settings)
    with pytest.raises(ProviderConfigUnverifiableError, match=PROVIDER_CONFIG_UNVERIFIABLE_ERROR):
        validate_queued_provider_config(
            bound_payload, _settings(base_url=NEW_ENDPOINT, model_name=None)
        )


@pytest.mark.asyncio
async def test_routes_persist_effective_provider_binding_without_secrets() -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(':memory:')
    try:
        page_settings = _settings(
            base_url=None,
            model_name=VISION_MODEL,
            api_key=OLD_SECRET,
        )
        page_job_id = await _create_page_job(queue, page_settings)
        page_payload = queue.get(page_job_id).payload
        assert page_payload['base_url'] == DEFAULT_PROVIDER_BASE_URL
        assert page_payload['model_id'] == VISION_MODEL
        assert page_payload[PROVIDER_CONFIG_FINGERPRINT_KEY] == provider_config_fingerprint(
            DEFAULT_PROVIDER_BASE_URL, VISION_MODEL
        )
        serialized_page = repr(page_payload)
        assert OLD_SECRET not in serialized_page
        assert 'api_key' not in page_payload

        generation_settings = _settings(
            base_url=NEW_ENDPOINT,
            model_name=GENERATION_MODEL,
            api_key=OLD_SECRET,
        )
        _, generation_job_id = await _create_generation_job(repository, queue, generation_settings)
        generation_payload = queue.get(generation_job_id).payload
        assert generation_payload['base_url'] == NEW_ENDPOINT
        assert generation_payload['model_id'] == GENERATION_MODEL
        assert generation_payload[PROVIDER_CONFIG_FINGERPRINT_KEY] == (
            provider_config_fingerprint(NEW_ENDPOINT, GENERATION_MODEL)
        )
        serialized_generation = repr(generation_payload)
        assert OLD_SECRET not in serialized_generation
        assert 'api_key' not in generation_payload
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'invalid_base_url',
    [
        'not-a-url',
        (
            'https://synthetic-user:synthetic-password@provider.invalid/v1'
            '?token=synthetic-query#synthetic-fragment'
        ),
        'https://provider..invalid/v1',
        'https://provider.invalid:' + '1' * 5000 + '/v1',
    ],
)
async def test_routes_map_invalid_provider_config_to_sanitized_503_without_queue_writes(
    invalid_base_url: str,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(':memory:')
    try:
        page_settings = _settings(
            base_url=invalid_base_url,
            model_name=VISION_MODEL,
            api_key=OLD_SECRET,
        )
        with pytest.raises(HTTPException) as page_error:
            await _create_page_job(queue, page_settings)
        assert page_error.value.status_code == 503
        assert page_error.value.detail == PROVIDER_CONFIG_INVALID_ERROR
        assert queue.list_jobs() == []

        generation_settings = _settings(
            base_url=invalid_base_url,
            model_name=GENERATION_MODEL,
            api_key=OLD_SECRET,
        )
        task, request = _create_generation_task(repository)
        with pytest.raises(HTTPException) as generation_error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                generation_settings,
                _principal(),
                queue,
            )
        assert generation_error.value.status_code == 503
        assert generation_error.value.detail == PROVIDER_CONFIG_INVALID_ERROR
        assert queue.list_jobs() == []

        details = repr((page_error.value.detail, generation_error.value.detail))
        for sentinel in (
            invalid_base_url,
            'synthetic-user',
            'synthetic-password',
            'provider.invalid',
            'synthetic-query',
            'synthetic-fragment',
            OLD_SECRET,
        ):
            assert sentinel not in details
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_invalid_provider_config_preserves_scope_and_idempotency_header_semantics() -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(':memory:')
    invalid_base_url = (
        'https://synthetic-user:synthetic-password@provider.invalid/v1?token=synthetic-query'
    )
    invalid_page_settings = _settings(
        base_url=invalid_base_url,
        model_name=VISION_MODEL,
        api_key=OLD_SECRET,
    )
    invalid_generation_settings = _settings(
        base_url=invalid_base_url,
        model_name=GENERATION_MODEL,
        api_key=OLD_SECRET,
    )
    wrong_scope = BusinessPrincipal(
        subject='wrong-scope',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'other-corpus'},
        graph_scopes={'other-graph'},
    )
    try:
        with pytest.raises(HTTPException) as page_scope_error:
            await create_page_enrichment_job(
                'book-1',
                PageEnrichmentJobsRequest(page_numbers=[1]),
                cast(Any, _page_document_store()),
                wrong_scope,
                invalid_page_settings,
                queue,
                idempotency_key='page-key',
            )
        assert page_scope_error.value.status_code == 403

        with pytest.raises(HTTPException) as page_header_error:
            await create_page_enrichment_job(
                'book-1',
                PageEnrichmentJobsRequest(page_numbers=[1]),
                cast(Any, _page_document_store()),
                _principal(),
                invalid_page_settings,
                queue,
                idempotency_key='',
            )
        assert page_header_error.value.status_code == 422

        with pytest.raises(HTTPException) as page_provider_error:
            await _create_page_job(
                queue,
                invalid_page_settings,
                idempotency_key='k' * 200,
            )
        assert page_provider_error.value.status_code == 503
        assert page_provider_error.value.detail == PROVIDER_CONFIG_INVALID_ERROR
        assert queue.list_jobs() == []

        task, request = _create_generation_task(repository)
        with pytest.raises(HTTPException) as generation_scope_error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                invalid_generation_settings,
                wrong_scope,
                queue,
                idempotency_key='generation-key',
            )
        assert generation_scope_error.value.status_code == 403

        with pytest.raises(HTTPException) as generation_header_error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                invalid_generation_settings,
                _principal(),
                queue,
                idempotency_key='x' * 201,
            )
        assert generation_header_error.value.status_code == 422

        with pytest.raises(HTTPException) as generation_provider_error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                invalid_generation_settings,
                _principal(),
                queue,
                idempotency_key='g' * 200,
            )
        assert generation_provider_error.value.status_code == 503
        assert generation_provider_error.value.detail == PROVIDER_CONFIG_INVALID_ERROR
        assert queue.list_jobs() == []
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.QUEUED
        for error in (
            page_scope_error.value,
            page_header_error.value,
            page_provider_error.value,
            generation_scope_error.value,
            generation_header_error.value,
            generation_provider_error.value,
        ):
            assert invalid_base_url not in repr(error.detail)
            assert OLD_SECRET not in repr(error.detail)
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_page_route_replays_legacy_same_config_idempotency_key() -> None:
    queue = SQLiteJobQueue(':memory:')
    legacy_settings = _settings(
        base_url='https://Legacy-Provider.invalid/v1/',
        model_name=VISION_MODEL,
        api_key=OLD_SECRET,
    )
    try:
        legacy_job = queue.enqueue(
            'page_enrichment',
            _legacy_page_payload(legacy_settings),
            idempotency_key='legacy-page-key',
        )
        _complete_sole_job(queue, legacy_job.job_id)

        response = await create_page_enrichment_job(
            'book-1',
            PageEnrichmentJobsRequest(page_numbers=[1]),
            cast(Any, _page_document_store()),
            _principal(),
            _settings(
                base_url='https://Legacy-Provider.invalid/v1/',
                model_name=VISION_MODEL,
                api_key=NEW_SECRET,
            ),
            queue,
            idempotency_key='legacy-page-key',
        )

        assert response.job_id == legacy_job.job_id
        assert response.status == JobStatus.SUCCEEDED.value
        assert len(queue.list_jobs(job_type='page_enrichment')) == 1
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_generation_route_replays_legacy_same_config_idempotency_key() -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(':memory:')
    legacy_settings = _settings(
        base_url='https://Legacy-Provider.invalid/v1/',
        model_name=GENERATION_MODEL,
        api_key=OLD_SECRET,
    )
    try:
        task, request = _create_generation_task(repository)
        legacy_job = queue.enqueue(
            'dataset_generation',
            _legacy_generation_payload(task, request, legacy_settings),
            idempotency_key='legacy-generation-key',
        )
        _complete_sole_job(queue, legacy_job.job_id)

        response = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(
                base_url='https://Legacy-Provider.invalid/v1/',
                model_name=GENERATION_MODEL,
                api_key=NEW_SECRET,
            ),
            _principal(),
            queue,
            idempotency_key='legacy-generation-key',
        )

        assert response.job_id == legacy_job.job_id
        assert response.status == JobStatus.SUCCEEDED.value
        assert len(queue.list_jobs(job_type='dataset_generation')) == 1
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_generation_route_replays_legacy_active_job_without_idempotency_key() -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(':memory:')
    legacy_settings = _settings(
        base_url='https://legacy-provider.invalid/v1/',
        model_name=GENERATION_MODEL,
        api_key=OLD_SECRET,
    )
    try:
        task, request = _create_generation_task(repository)
        legacy_job = queue.enqueue(
            'dataset_generation',
            _legacy_generation_payload(task, request, legacy_settings),
        )

        response = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(
                base_url='https://legacy-provider.invalid/v1/',
                model_name=GENERATION_MODEL,
                api_key=NEW_SECRET,
            ),
            _principal(),
            queue,
        )

        assert response.job_id == legacy_job.job_id
        assert response.status == JobStatus.QUEUED.value
        assert len(queue.list_jobs(job_type='dataset_generation')) == 1
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('changed_base_url', 'changed_model', 'changed_page_numbers'),
    [
        (OLD_ENDPOINT, VISION_MODEL, [2]),
        (NEW_ENDPOINT, VISION_MODEL, [1]),
        (OLD_ENDPOINT, 'different-vision-model', [1]),
    ],
)
async def test_page_route_conflicts_with_legacy_job_on_request_or_provider_drift(
    changed_base_url: str,
    changed_model: str,
    changed_page_numbers: list[int],
) -> None:
    queue = SQLiteJobQueue(':memory:')
    legacy_settings = _settings(
        base_url=OLD_ENDPOINT,
        model_name=VISION_MODEL,
        api_key=OLD_SECRET,
    )
    try:
        legacy_job = queue.enqueue(
            'page_enrichment',
            _legacy_page_payload(legacy_settings),
            idempotency_key='legacy-drift-key',
        )
        with pytest.raises(HTTPException) as error:
            await create_page_enrichment_job(
                'book-1',
                PageEnrichmentJobsRequest(page_numbers=changed_page_numbers),
                cast(Any, _page_document_store()),
                _principal(),
                _settings(
                    base_url=changed_base_url,
                    model_name=changed_model,
                    api_key=NEW_SECRET,
                ),
                queue,
                idempotency_key='legacy-drift-key',
            )
        assert error.value.status_code == 409
        assert 'idempotency key' in str(error.value.detail)
        assert len(queue.list_jobs(job_type='page_enrichment')) == 1
        assert queue.get(legacy_job.job_id).status is JobStatus.QUEUED
    finally:
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('changed_base_url', 'changed_model', 'changed_question_count'),
    [
        (OLD_ENDPOINT, GENERATION_MODEL, 2),
        (NEW_ENDPOINT, GENERATION_MODEL, 1),
        (OLD_ENDPOINT, 'different-generation-model', 1),
    ],
)
async def test_generation_route_conflicts_with_legacy_job_on_request_or_provider_drift(
    changed_base_url: str,
    changed_model: str,
    changed_question_count: int,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(':memory:')
    legacy_settings = _settings(
        base_url=OLD_ENDPOINT,
        model_name=GENERATION_MODEL,
        api_key=OLD_SECRET,
    )
    try:
        task, request = _create_generation_task(repository)
        legacy_job = queue.enqueue(
            'dataset_generation',
            _legacy_generation_payload(task, request, legacy_settings),
            idempotency_key='legacy-generation-drift-key',
        )
        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request.model_copy(update={'question_count': changed_question_count}),
                repository,
                _settings(
                    base_url=changed_base_url,
                    model_name=changed_model,
                    api_key=NEW_SECRET,
                ),
                _principal(),
                queue,
                idempotency_key='legacy-generation-drift-key',
            )
        assert error.value.status_code == 409
        assert 'idempotency key' in str(error.value.detail)
        assert len(queue.list_jobs(job_type='dataset_generation')) == 1
        assert queue.get(legacy_job.job_id).status is JobStatus.QUEUED
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_generation_route_provider_drift_conflicts_with_active_legacy_job() -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(':memory:')
    legacy_settings = _settings(
        base_url=OLD_ENDPOINT,
        model_name=GENERATION_MODEL,
        api_key=OLD_SECRET,
    )
    try:
        task, request = _create_generation_task(repository)
        legacy_job = queue.enqueue(
            'dataset_generation',
            _legacy_generation_payload(task, request, legacy_settings),
        )
        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(
                    base_url=NEW_ENDPOINT,
                    model_name=GENERATION_MODEL,
                    api_key=NEW_SECRET,
                ),
                _principal(),
                queue,
            )
        assert error.value.status_code == 409
        assert error.value.detail == {
            'message': 'a different generation request is already active for this task',
            'active_job_id': str(legacy_job.job_id),
        }
        assert len(queue.list_jobs(job_type='dataset_generation')) == 1
    finally:
        repository.close()
        queue.close()


def test_queue_request_identity_preserves_legacy_hash_without_affecting_other_jobs(
    tmp_path,
) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'jobs.db'))
    settings = _settings(
        base_url='https://Legacy-Provider.invalid/v1/',
        model_name=VISION_MODEL,
        api_key=OLD_SECRET,
    )
    legacy_payload = _legacy_page_payload(settings)
    binding = bind_provider_config(settings)
    bound_payload = {
        **{
            key: value
            for key, value in legacy_payload.items()
            if key not in {'base_url', 'model_id'}
        },
        **binding.payload_fields(),
    }
    try:
        first = queue.enqueue(
            'page_enrichment',
            bound_payload,
            idempotency_key='identity-key',
            request_identity_payload=legacy_payload,
        )
        assert first.payload == bound_payload
        legacy_replay = queue.enqueue(
            'page_enrichment',
            legacy_payload,
            idempotency_key='identity-key',
        )
        assert legacy_replay.job_id == first.job_id
        with pytest.raises(IdempotencyConflictError):
            queue.enqueue(
                'page_enrichment',
                bound_payload,
                idempotency_key='identity-key',
                request_identity_payload={**legacy_payload, 'page_numbers': [2]},
            )

        other = queue.enqueue('other_job', {'value': 1}, idempotency_key='other-key')
        assert (
            queue.enqueue('other_job', {'value': 1}, idempotency_key='other-key').job_id
            == other.job_id
        )
        with pytest.raises(IdempotencyConflictError):
            queue.enqueue(
                'other_job',
                {'value': 1},
                idempotency_key='other-key',
                request_identity_payload={'value': 2},
            )
    finally:
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('job_kind', ['page_enrichment', 'dataset_generation'])
async def test_worker_rejects_provider_drift_before_constructing_clients(
    job_kind: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'business.db'))
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    task_id: UUID | None = None
    try:
        if job_kind == 'page_enrichment':
            job_id = await _create_page_job(
                queue,
                _settings(base_url=OLD_ENDPOINT, model_name=VISION_MODEL, api_key=OLD_SECRET),
            )

            async def unexpected_page_work(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise AssertionError('page enrichment client must not run after drift')

            monkeypatch.setattr(worker_module, 'enrich_document_pages_work', unexpected_page_work)

            def unexpected_enricher(**_kwargs: Any) -> Any:
                raise AssertionError('page enricher must not be constructed after drift')

            monkeypatch.setattr(
                documents_router_module,
                'OpenAICompatiblePageEnricher',
                unexpected_enricher,
            )
            document_store: Any = _page_document_store()
            new_settings = _settings(
                base_url=NEW_ENDPOINT,
                model_name=VISION_MODEL,
                api_key=NEW_SECRET,
            )
        else:
            task_id, job_id = await _create_generation_job(
                repository,
                queue,
                _settings(base_url=OLD_ENDPOINT, model_name=GENERATION_MODEL, api_key=OLD_SECRET),
            )

            def unexpected_generator(**_kwargs: Any) -> Any:
                raise AssertionError('generator must not be constructed after drift')

            def unexpected_graphiti(_settings: Any, **_kwargs: Any) -> Any:
                raise AssertionError('graph client must not be constructed after drift')

            monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
            monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
            document_store = cast(Any, SimpleNamespace())
            new_settings = _settings(
                base_url=NEW_ENDPOINT,
                model_name=GENERATION_MODEL,
                api_key=NEW_SECRET,
            )

        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=document_store,
            settings=new_settings,
            worker_id=f'{job_kind}-drift-worker',
        )
        with caplog.at_level(logging.WARNING):
            assert await worker.run_once() is True

        failed = queue.get(job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_DRIFT_ERROR
        assert OLD_ENDPOINT not in (failed.error or '')
        assert NEW_ENDPOINT not in (failed.error or '')
        assert OLD_SECRET not in (failed.error or '')
        assert NEW_SECRET not in (failed.error or '')
        assert OLD_ENDPOINT not in caplog.text
        assert NEW_ENDPOINT not in caplog.text
        assert OLD_SECRET not in caplog.text
        assert NEW_SECRET not in caplog.text
        assert queue.claim_next('no-retry-worker') is None
        if task_id is not None:
            task = repository.get_task(task_id)
            assert task is not None
            assert task.status is TaskStatus.FAILED
            assert task.error == PROVIDER_CONFIG_DRIFT_ERROR
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('job_kind', ['page_enrichment', 'dataset_generation'])
@pytest.mark.parametrize(
    'invalid_base_url',
    [
        'not-a-url',
        (
            'https://synthetic-user:synthetic-url-password@provider.invalid/v1'
            '?token=synthetic-query#synthetic-fragment'
        ),
        'https://provider..invalid/v1',
        'https://provider.invalid:' + '1' * 5000 + '/v1',
    ],
)
async def test_worker_rejects_invalid_current_provider_url_as_unverifiable_before_clients(
    job_kind: str,
    invalid_base_url: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'business.db'))
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    task_id: UUID | None = None
    try:
        if job_kind == 'page_enrichment':
            model_id = VISION_MODEL
            job_id = await _create_page_job(
                queue,
                _settings(base_url=OLD_ENDPOINT, model_name=model_id, api_key=OLD_SECRET),
            )

            async def unexpected_page_work(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise AssertionError('page enrichment client must not run after invalid config')

            def unexpected_enricher(**_kwargs: Any) -> Any:
                raise AssertionError('page enricher must not be constructed after invalid config')

            monkeypatch.setattr(worker_module, 'enrich_document_pages_work', unexpected_page_work)
            monkeypatch.setattr(
                documents_router_module,
                'OpenAICompatiblePageEnricher',
                unexpected_enricher,
            )
            document_store: Any = _page_document_store()
        else:
            model_id = GENERATION_MODEL
            task_id, job_id = await _create_generation_job(
                repository,
                queue,
                _settings(base_url=OLD_ENDPOINT, model_name=model_id, api_key=OLD_SECRET),
            )

            def unexpected_generator(**_kwargs: Any) -> Any:
                raise AssertionError('generator must not be constructed after invalid config')

            def unexpected_graphiti(_settings: Any, **_kwargs: Any) -> Any:
                raise AssertionError('graph client must not be constructed after invalid config')

            monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
            monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
            document_store = cast(Any, SimpleNamespace())

        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=document_store,
            settings=_settings(
                base_url=invalid_base_url,
                model_name=model_id,
                api_key=NEW_SECRET,
            ),
            worker_id=f'{job_kind}-invalid-current-worker',
        )
        with caplog.at_level(logging.WARNING):
            assert await worker.run_once() is True

        failed = queue.get(job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
        assert queue.claim_next('no-retry-worker') is None
        sentinels = (
            OLD_ENDPOINT,
            invalid_base_url,
            'synthetic-user',
            'synthetic-url-password',
            'provider.invalid',
            'synthetic-query',
            'synthetic-fragment',
            OLD_SECRET,
            NEW_SECRET,
        )
        for sentinel in sentinels:
            assert sentinel not in (failed.error or '')
            assert sentinel not in caplog.text
        if task_id is not None:
            task = repository.get_task(task_id)
            assert task is not None
            assert task.status is TaskStatus.FAILED
            assert task.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('job_kind', ['page_enrichment', 'dataset_generation'])
@pytest.mark.parametrize('current_base_url', ['invalid', OLD_ENDPOINT])
async def test_worker_rejects_malformed_legacy_provider_payload_as_unverifiable_before_clients(
    job_kind: str,
    current_base_url: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'business.db'))
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    task_id: UUID | None = None
    malformed_base_url = (
        'https://synthetic-user:synthetic-url-password@provider.invalid/v1'
        '?token=synthetic-query#synthetic-fragment'
    )
    payload_settings = _settings(
        base_url=malformed_base_url,
        model_name=VISION_MODEL if job_kind == 'page_enrichment' else GENERATION_MODEL,
        api_key=OLD_SECRET,
    )
    worker_base_url = malformed_base_url if current_base_url == 'invalid' else current_base_url
    try:
        if job_kind == 'page_enrichment':
            job = queue.enqueue(
                'page_enrichment',
                _legacy_page_payload(payload_settings),
            )

            async def unexpected_page_work(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
                raise AssertionError('page enrichment client must not run for malformed legacy')

            def unexpected_enricher(**_kwargs: Any) -> Any:
                raise AssertionError('page enricher must not be constructed for malformed legacy')

            monkeypatch.setattr(worker_module, 'enrich_document_pages_work', unexpected_page_work)
            monkeypatch.setattr(
                documents_router_module,
                'OpenAICompatiblePageEnricher',
                unexpected_enricher,
            )
            document_store: Any = _page_document_store()
        else:
            task, request = _create_generation_task(repository)
            task_id = task.task_id
            job = queue.enqueue(
                'dataset_generation',
                _legacy_generation_payload(task, request, payload_settings),
            )

            def unexpected_generator(**_kwargs: Any) -> Any:
                raise AssertionError('generator must not be constructed for malformed legacy')

            def unexpected_graphiti(_settings: Any, **_kwargs: Any) -> Any:
                raise AssertionError('graph client must not be constructed for malformed legacy')

            monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
            monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
            document_store = cast(Any, SimpleNamespace())

        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=document_store,
            settings=_settings(
                base_url=worker_base_url,
                model_name=payload_settings.model_name,
                api_key=NEW_SECRET,
            ),
            worker_id=f'{job_kind}-malformed-legacy-worker',
        )
        with caplog.at_level(logging.WARNING):
            assert await worker.run_once() is True

        failed = queue.get(job.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
        assert queue.claim_next('no-retry-worker') is None
        sentinels = (
            OLD_ENDPOINT,
            malformed_base_url,
            'synthetic-user',
            'synthetic-url-password',
            'provider.invalid',
            'synthetic-query',
            'synthetic-fragment',
            OLD_SECRET,
            NEW_SECRET,
        )
        for sentinel in sentinels:
            assert sentinel not in (failed.error or '')
            assert sentinel not in caplog.text
        if task_id is not None:
            task = repository.get_task(task_id)
            assert task is not None
            assert task.status is TaskStatus.FAILED
            assert task.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'payload_builder',
    [
        lambda payload: {key: value for key, value in payload.items() if key != 'base_url'},
        lambda payload: {**payload, 'provider_config_fingerprint': '0' * 64},
    ],
)
async def test_worker_rejects_unverifiable_legacy_or_binding_payload_without_clients(
    payload_builder: Callable[[dict[str, Any]], dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        queued = queue.enqueue(
            'page_enrichment',
            {
                'document_id': 'book-1',
                'corpus_id': 'books',
                'graph_scope': 'books-graph',
                'page_numbers': [1],
                'model_id': VISION_MODEL,
                'base_url': OLD_ENDPOINT,
            },
            max_attempts=3,
        )
        job = queue.get(queued.job_id)
        tampered_payload = payload_builder(job.payload)
        with queue._lock:
            queue._connection.execute(
                'UPDATE business_jobs SET payload = ? WHERE job_id = ?',
                (json.dumps(tampered_payload), str(job.job_id)),
            )
            queue._connection.commit()
        work_calls = 0

        async def unexpected_page_work(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            nonlocal work_calls
            work_calls += 1
            return {}

        monkeypatch.setattr(worker_module, 'enrich_document_pages_work', unexpected_page_work)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_page_document_store(),
            settings=_settings(base_url=OLD_ENDPOINT, model_name=VISION_MODEL, api_key=NEW_SECRET),
            worker_id='unverifiable-worker',
        )
        assert await worker.run_once() is True
        failed = queue.get(job.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
        assert work_calls == 0
        assert queue.claim_next('no-retry-worker') is None
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_allows_same_destination_credential_rotation_for_page_enrichment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        job_id = await _create_page_job(
            queue,
            _settings(
                base_url='https://provider.invalid/v1/',
                model_name=VISION_MODEL,
                api_key=OLD_SECRET,
            ),
        )
        captured: dict[str, Any] = {}

        async def capture_page_work(
            document_id: str,
            page_numbers: list[int],
            repository: Any,
            **kwargs: Any,
        ) -> dict[str, Any]:
            captured['document_id'] = document_id
            captured['page_numbers'] = page_numbers
            captured.update(kwargs)
            return {
                'processed_pages': [],
                'skipped_pages': [],
                'failed_pages': [],
                'count_scope': 'current_attempt',
            }

        monkeypatch.setattr(worker_module, 'enrich_document_pages_work', capture_page_work)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_page_document_store(),
            settings=_settings(
                base_url='https://PROVIDER.invalid/v1',
                model_name=VISION_MODEL,
                api_key=NEW_SECRET,
            ),
            worker_id='rotated-page-worker',
        )
        assert await worker.run_once() is True

        completed = queue.get(job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert captured['api_key'] == NEW_SECRET
        assert captured['base_url'] == 'https://provider.invalid/v1'
        assert captured['model_id'] == VISION_MODEL
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_allows_legacy_page_enrichment_default_endpoint_and_key_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        queued = queue.enqueue(
            'page_enrichment',
            {
                'document_id': 'book-1',
                'corpus_id': 'books',
                'graph_scope': 'books-graph',
                'page_numbers': [1],
                'model_id': VISION_MODEL,
                'base_url': None,
            },
        )
        captured: dict[str, Any] = {}

        async def capture_page_work(
            _document_id: str,
            _page_numbers: list[int],
            _repository: Any,
            **kwargs: Any,
        ) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                'processed_pages': [],
                'skipped_pages': [],
                'failed_pages': [],
                'count_scope': 'current_attempt',
            }

        monkeypatch.setattr(worker_module, 'enrich_document_pages_work', capture_page_work)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_page_document_store(),
            settings=_settings(
                base_url=None,
                model_name=VISION_MODEL,
                api_key=NEW_SECRET,
            ),
            worker_id='legacy-page-worker',
        )
        assert await worker.run_once() is True

        completed = queue.get(queued.job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert captured['api_key'] == NEW_SECRET
        assert captured['base_url'] == DEFAULT_PROVIDER_BASE_URL
        assert captured['model_id'] == VISION_MODEL
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_allows_same_destination_credential_rotation_for_generation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = SQLiteJobQueue(':memory:')
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        task_id, job_id = await _create_generation_job(
            repository,
            queue,
            _settings(
                base_url='https://provider.invalid/v1/',
                model_name=GENERATION_MODEL,
                api_key=OLD_SECRET,
            ),
        )
        captured: dict[str, Any] = {}

        class CaptureGenerator:
            def __init__(self, **kwargs: Any) -> None:
                captured['generator'] = kwargs

        class ClosingGraph:
            async def close(self) -> None:
                return None

        class CaptureGenerationService:
            def __init__(self, **kwargs: Any) -> None:
                captured['service'] = kwargs

            async def generate(self, _task_id: str, _request: GenerationRequest) -> Any:
                return SimpleNamespace(
                    model_dump=lambda mode: {
                        'task_id': str(task_id),
                        'sample_ids': [],
                        'status': TaskStatus.REVIEW.value,
                        'question_count': 0,
                    }
                )

        monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', CaptureGenerator)
        monkeypatch.setattr(
            worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: ClosingGraph()
        )
        monkeypatch.setattr(worker_module, 'GenerationService', CaptureGenerationService)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=cast(Any, SimpleNamespace()),
            settings=_settings(
                base_url='https://PROVIDER.invalid/v1',
                model_name=GENERATION_MODEL,
                api_key=NEW_SECRET,
            ),
            worker_id='rotated-generation-worker',
        )
        assert await worker.run_once() is True

        completed = queue.get(job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert captured['generator']['api_key'] == NEW_SECRET
        assert captured['generator']['base_url'] == 'https://provider.invalid/v1'
        assert captured['generator']['model_id'] == GENERATION_MODEL
        assert captured['service']['model_id'] == GENERATION_MODEL
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_worker_rejects_legacy_generation_endpoint_without_fingerprint_or_clients(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queue = SQLiteJobQueue(str(tmp_path / 'business.db'))
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        task, request = _create_generation_task(repository)
        job = queue.enqueue(
            'dataset_generation',
            {
                'task_id': str(task.task_id),
                'request': request.model_dump(mode='json'),
                'graph_scope': 'books-graph',
                'corpus_ids': ['books'],
                'all_scopes': False,
                'model_id': GENERATION_MODEL,
                'base_url': OLD_ENDPOINT,
                'actor': 'legacy-user',
            },
        )

        def unexpected_generator(**_kwargs: Any) -> Any:
            raise AssertionError('generator must not be constructed for legacy drift')

        def unexpected_graph(_settings: Any) -> Any:
            raise AssertionError('graph client must not be constructed for legacy drift')

        monkeypatch.setattr(
            worker_module,
            'OpenAICompatibleGenerator',
            unexpected_generator,
        )
        monkeypatch.setattr(
            worker_module,
            '_create_graphiti_client',
            unexpected_graph,
        )
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=cast(Any, SimpleNamespace()),
            settings=_settings(
                base_url=NEW_ENDPOINT,
                model_name=GENERATION_MODEL,
                api_key=NEW_SECRET,
            ),
            worker_id='legacy-generation-drift-worker',
        )
        assert await worker.run_once() is True

        failed = queue.get(job.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_DRIFT_ERROR
        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.status is TaskStatus.FAILED
        assert failed_task.error == PROVIDER_CONFIG_DRIFT_ERROR
        assert queue.claim_next('no-retry-worker') is None
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_worker_allows_document_ingest_with_matching_provider_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        enqueued = queue.enqueue(
            'document_ingest',
            {
                'document_id': 'book-1',
                'graph_scope': 'books-graph',
                'corpus_id': 'books',
                'base_url': NEW_ENDPOINT,
                'model_id': VISION_MODEL,
                PROVIDER_CONFIG_FINGERPRINT_KEY: provider_config_fingerprint(
                    NEW_ENDPOINT, VISION_MODEL
                ),
            },
        )
        job_id = enqueued.job_id

        class ClosingGraph:
            async def close(self) -> None:
                return None

        async def capture_ingest(*_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(model_dump=lambda mode: {'ok': True})

        monkeypatch.setattr(
            worker_module, '_create_graphiti_client', lambda *_args, **_kwargs: ClosingGraph()
        )
        monkeypatch.setattr(worker_module, 'ingest_document_work', capture_ingest)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=cast(
                Any,
                SimpleNamespace(
                    get=_page_document_store().get,
                    reconcile_failed_ingestion=lambda *args, **kwargs: None,
                    reconcile_cancelled_ingestion=lambda *args, **kwargs: None,
                ),
            ),
            settings=_settings(base_url=NEW_ENDPOINT, model_name=VISION_MODEL, api_key=NEW_SECRET),
            worker_id='ingest-matching-worker',
        )
        assert await worker.run_once() is True
        completed = queue.get(job_id)
        assert completed.status is JobStatus.SUCCEEDED
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_rejects_document_ingest_provider_drift_before_clients(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        enqueued = queue.enqueue(
            'document_ingest',
            {
                'document_id': 'book-1',
                'graph_scope': 'books-graph',
                'corpus_id': 'books',
                'base_url': OLD_ENDPOINT,
                'model_id': VISION_MODEL,
                PROVIDER_CONFIG_FINGERPRINT_KEY: provider_config_fingerprint(
                    OLD_ENDPOINT, VISION_MODEL
                ),
            },
        )
        job_id = enqueued.job_id

        async def unexpected_ingest(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('ingest client must not run after drift')

        def unexpected_graphiti(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('graph client must not be constructed after drift')

        monkeypatch.setattr(worker_module, 'ingest_document_work', unexpected_ingest)
        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=cast(
                Any,
                SimpleNamespace(
                    get=_page_document_store().get,
                    reconcile_failed_ingestion=lambda *args, **kwargs: None,
                    reconcile_cancelled_ingestion=lambda *args, **kwargs: None,
                ),
            ),
            settings=_settings(base_url=NEW_ENDPOINT, model_name=VISION_MODEL, api_key=NEW_SECRET),
            worker_id='ingest-drift-worker',
        )
        with caplog.at_level(logging.WARNING):
            assert await worker.run_once() is True

        failed = queue.get(job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_DRIFT_ERROR
        assert queue.claim_next('no-retry-worker') is None
    finally:
        queue.close()


def _ingest_worker_document_store() -> Any:
    return SimpleNamespace(
        get=_page_document_store().get,
        reconcile_failed_ingestion=lambda *args, **kwargs: None,
        reconcile_cancelled_ingestion=lambda *args, **kwargs: None,
    )


def _legacy_document_ingest_payload() -> dict[str, Any]:
    return {
        'document_id': 'book-1',
        'graph_scope': 'books-graph',
        'corpus_id': 'books',
        'allow_unresolved_pages': False,
    }


@pytest.mark.asyncio
async def test_worker_rejects_historical_unbound_document_ingest_payload_with_valid_settings(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        enqueued = queue.enqueue('document_ingest', _legacy_document_ingest_payload())

        async def unexpected_ingest(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('unbound historical ingest must not run')

        def unexpected_graphiti(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(
                'graph client must not be constructed for unbound historical ingest'
            )

        monkeypatch.setattr(worker_module, 'ingest_document_work', unexpected_ingest)
        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_ingest_worker_document_store(),
            settings=_settings(base_url=NEW_ENDPOINT, model_name=VISION_MODEL, api_key=NEW_SECRET),
            worker_id='unbound-legacy-ingest-worker',
        )
        with caplog.at_level(logging.WARNING):
            assert await worker.run_once() is True
        failed = queue.get(enqueued.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
        assert queue.claim_next('no-retry-worker') is None
        assert NEW_ENDPOINT not in caplog.text
        assert NEW_SECRET not in caplog.text
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_allows_historical_recorded_document_ingest_payload_with_matching_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        payload = {
            **_legacy_document_ingest_payload(),
            'base_url': 'https://NEW-PROVIDER.invalid/v1/',
            'model_id': VISION_MODEL,
        }
        enqueued = queue.enqueue('document_ingest', payload)
        captured: dict[str, Any] = {}

        class ClosingGraph:
            async def close(self) -> None:
                return None

        async def capture_ingest(document_id: str, *_args: Any, **_kwargs: Any) -> Any:
            captured['document_id'] = document_id
            return SimpleNamespace(model_dump=lambda mode: {'ok': True})

        monkeypatch.setattr(
            worker_module, '_create_graphiti_client', lambda *_args, **_kwargs: ClosingGraph()
        )
        monkeypatch.setattr(worker_module, 'ingest_document_work', capture_ingest)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_ingest_worker_document_store(),
            settings=_settings(base_url=NEW_ENDPOINT, model_name=VISION_MODEL, api_key=NEW_SECRET),
            worker_id='recorded-legacy-ingest-worker',
        )
        assert await worker.run_once() is True
        assert queue.get(enqueued.job_id).status is JobStatus.SUCCEEDED
        assert captured == {'document_id': 'book-1'}
    finally:
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'recorded_provider',
    [
        {'base_url': OLD_ENDPOINT, 'model_id': VISION_MODEL},
        {'base_url': NEW_ENDPOINT, 'model_id': 'different-model'},
    ],
)
async def test_worker_rejects_historical_recorded_document_ingest_provider_drift(
    recorded_provider: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        enqueued = queue.enqueue(
            'document_ingest',
            {**_legacy_document_ingest_payload(), **recorded_provider},
        )

        async def unexpected_ingest(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('ingest must not run after recorded provider drift')

        def unexpected_graphiti(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(
                'graph client must not be constructed after recorded provider drift'
            )

        monkeypatch.setattr(worker_module, 'ingest_document_work', unexpected_ingest)
        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_ingest_worker_document_store(),
            settings=_settings(base_url=NEW_ENDPOINT, model_name=VISION_MODEL, api_key=NEW_SECRET),
            worker_id='recorded-legacy-drift-worker',
        )
        assert await worker.run_once() is True
        failed = queue.get(enqueued.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_DRIFT_ERROR
        assert queue.claim_next('no-retry-worker') is None
    finally:
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'incomplete_settings',
    [
        SimpleNamespace(
            openai_api_key=OLD_SECRET,
            openai_base_url=OLD_ENDPOINT,
            model_name=None,
            business_worker_concurrency=1,
        ),
        SimpleNamespace(
            openai_api_key=OLD_SECRET,
            openai_base_url='not-a-url',
            model_name=VISION_MODEL,
            business_worker_concurrency=1,
        ),
    ],
)
async def test_worker_rejects_historical_unbound_document_ingest_with_incomplete_settings(
    incomplete_settings: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        enqueued = queue.enqueue('document_ingest', _legacy_document_ingest_payload())

        async def unexpected_ingest(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('ingest must not run with incomplete provider settings')

        def unexpected_graphiti(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('graph client must not be constructed with incomplete settings')

        monkeypatch.setattr(worker_module, 'ingest_document_work', unexpected_ingest)
        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_ingest_worker_document_store(),
            settings=incomplete_settings,
            worker_id='legacy-ingest-incomplete-worker',
        )
        with caplog.at_level(logging.WARNING):
            assert await worker.run_once() is True
        failed = queue.get(enqueued.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
        assert queue.claim_next('no-retry-worker') is None
        assert 'not-a-url' not in caplog.text
        assert OLD_SECRET not in caplog.text
    finally:
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'partial_binding',
    [
        {'model_id': VISION_MODEL},
        {'base_url': OLD_ENDPOINT},
        {PROVIDER_CONFIG_FINGERPRINT_KEY: '0' * 64},
    ],
)
async def test_worker_rejects_partial_document_ingest_provider_binding_as_unverifiable(
    partial_binding: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = SQLiteJobQueue(':memory:')
    try:
        enqueued = queue.enqueue(
            'document_ingest',
            {**_legacy_document_ingest_payload(), **partial_binding},
        )

        async def unexpected_ingest(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('ingest must not run for a partial provider binding')

        def unexpected_graphiti(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError('graph client must not be constructed for a partial binding')

        monkeypatch.setattr(worker_module, 'ingest_document_work', unexpected_ingest)
        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=cast(Any, SimpleNamespace()),
            document_store=_ingest_worker_document_store(),
            settings=_settings(base_url=OLD_ENDPOINT, model_name=VISION_MODEL, api_key=NEW_SECRET),
            worker_id='partial-ingest-binding-worker',
        )
        assert await worker.run_once() is True
        failed = queue.get(enqueued.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 1
        assert failed.error == PROVIDER_CONFIG_UNVERIFIABLE_ERROR
        assert queue.claim_next('no-retry-worker') is None
    finally:
        queue.close()
