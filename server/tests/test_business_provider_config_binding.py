from __future__ import annotations

import json
import logging
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID

import pytest

from graph_service.business import documents_router as documents_router_module
from graph_service.business import worker as worker_module
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.documents_router import (
    PageEnrichmentJobsRequest,
    create_page_enrichment_job,
)
from graph_service.business.generation import GenerationRequest
from graph_service.business.generation_router import generate_task_samples
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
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
    PROVIDER_CONFIG_UNVERIFIABLE_ERROR,
    ProviderConfigDriftError,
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


async def _create_page_job(queue: SQLiteJobQueue, settings: Any) -> UUID:
    response = await create_page_enrichment_job(
        'book-1',
        PageEnrichmentJobsRequest(page_numbers=[1]),
        cast(Any, _page_document_store()),
        _principal(),
        settings,
        queue,
    )
    return response.job_id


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


async def _create_generation_job(
    repository: BusinessRepository,
    queue: SQLiteJobQueue,
    settings: Any,
) -> tuple[UUID, UUID]:
    task, request = _create_generation_task(repository)
    response = await generate_task_samples(
        task.task_id,
        request,
        repository,
        settings,
        _principal(),
        queue,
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
@pytest.mark.parametrize('job_kind', ['page_enrichment', 'dataset_generation'])
async def test_worker_rejects_provider_drift_before_constructing_clients(
    job_kind: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    queue = SQLiteJobQueue(':memory:')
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

            def unexpected_graphiti(_settings: Any) -> Any:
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
            worker_module, '_create_graphiti_client', lambda _settings: ClosingGraph()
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
    queue = SQLiteJobQueue(':memory:')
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
