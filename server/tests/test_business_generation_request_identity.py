from __future__ import annotations

import asyncio
import threading
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
import pytest_asyncio
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import EvidenceRef
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

import graph_service.business.api_dependencies as api_dependencies_module
import graph_service.business.auth_router as auth_router_module
import graph_service.business_app as business_app_module
from graph_service.business import worker as worker_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_user_store,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import (
    GENERATION_REQUEST_MISMATCH_ERROR,
    GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    CoverageIterationPolicy,
    CoverageResult,
    DatasetSampleRepository,
    GenerationModelParameters,
    GenerationRequest,
    GenerationResult,
    generation_request_identity_payload,
)
from graph_service.business.generation_router import generate_task_samples
from graph_service.business.identity import BusinessUserStore
from graph_service.business.job_authorization import JOB_AUTHORIZATION_REVOKED_ERROR
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.provider_config import bind_provider_config
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.worker import BusinessJobWorker
from graph_service.business_app import app
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti

GRAPH_SCOPE = 'books-graph'
CORPUS_ID = 'books'


class _Settings:
    model_name = 'test-model'
    openai_api_key = 'test-key'
    openai_base_url = 'https://llm.example/v1'
    business_worker_concurrency = 1


def _settings() -> Any:
    return _Settings()


def _require_task_status(repository: BusinessRepository, task_id, status: TaskStatus) -> None:
    task = repository.get_task(task_id)
    assert task is not None
    assert task.status is status


def _require_sample_payload(repository: BusinessRepository, sample_id: str) -> dict[str, Any]:
    sample = DatasetSampleRepository(repository).get(sample_id)
    assert sample is not None
    return sample.model_dump(mode='json')


def _principal() -> BusinessPrincipal:
    return BusinessPrincipal(
        subject='test-preparer',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )


def _create_scenario_task(repository: BusinessRepository):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Generation request identity scenario',
            initial_situation={'area': 'test-area'},
            forces=[{'unit': 'test-unit'}],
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


def _generation_request(snapshot) -> GenerationRequest:
    return GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        question_count=1,
        coverage_goals=['goal-a'],
        think_template_version='think-v1',
        think_template='Explain the evidence step by step.',
        answer_template_version='answer-v1',
        answer_template='Provide a structured training answer.',
        instruction='Use only the configured evidence.',
    )


def _setup(tmp_path):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    snapshot, task = _create_scenario_task(repository)
    request = _generation_request(snapshot)
    return queue, repository, snapshot, task, request


def _sample(task, snapshot, sample_id: str) -> DatasetSample:
    return DatasetSample(
        sample_id=sample_id,
        task_id=str(task.task_id),
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        question='What relationship does the evidence describe?',
        answer='The evidence describes the documented relationship.',
        evidence=[
            EvidenceRef(
                kind='document_chunk',
                source_id=f'chunk-{sample_id}',
                document_id='book-1',
                page_start=1,
                page_end=1,
                excerpt='Source excerpt.',
            )
        ],
        status=DatasetStatus.NEEDS_REVIEW,
        provenance=GenerationProvenance(
            graph_version='test-graph-v1',
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            model_id='test-model',
            prompt_version='test-prompt-v1',
            generator_version='test-generator-v1',
            schema_version='dataset.sample.v1',
        ),
    )


def _generation_result(task, samples: list[DatasetSample], request: GenerationRequest):
    return GenerationResult(
        task_id=str(task.task_id),
        sample_ids=[sample.sample_id for sample in samples],
        status=TaskStatus.REVIEW,
        question_count=len(samples),
        retrieved_evidence_count=2,
        duplicate_question_count=0,
        unsupported_question_count=0,
        coverage_goals=request.coverage_goals,
        coverage=[
            CoverageResult(
                goal=goal,
                matched=True,
                evidence_count=2,
                generated_question_count=len(samples),
                duplicate_question_count=0,
                unsupported_question_count=0,
                supported_sample_count=len(samples),
                status='covered',
                candidate_coverage_unit_ids=['graph_edge:edge-1'],
                covered_coverage_unit_ids=['graph_edge:edge-1'],
            )
            for goal in request.coverage_goals
        ],
        uncovered_goals=[],
        stop_reason='question_budget_exhausted',
        coverage_note='Original generation coverage report.',
    ).model_dump(mode='json')


def _legacy_unavailable_result(
    task, samples: list[DatasetSample], request: GenerationRequest
) -> dict[str, Any]:
    return {
        'task_id': str(task.task_id),
        'sample_ids': [sample.sample_id for sample in samples],
        'status': TaskStatus.REVIEW.value,
        'question_count': len(samples),
        'retrieved_evidence_count': None,
        'duplicate_question_count': None,
        'unsupported_question_count': None,
        'coverage_goals': request.coverage_goals,
        'coverage': None,
        'uncovered_goals': None,
        'stop_reason': 'original_result_unavailable',
        'coverage_note': 'Legacy synthesized result.',
    }


def _historical_recovered_result(
    task, samples: list[DatasetSample], coverage_goals: list[str]
) -> dict[str, Any]:
    """Exact shape the historical worker synthesized from existing samples only."""
    return {
        'task_id': str(task.task_id),
        'sample_ids': [sample.sample_id for sample in samples],
        'status': TaskStatus.REVIEW.value,
        'question_count': len(samples),
        'retrieved_evidence_count': sum(
            1 for sample in samples for ref in sample.evidence if ref.kind != 'scenario_field'
        ),
        'duplicate_question_count': 0,
        'unsupported_question_count': 0,
        'coverage_goals': coverage_goals,
        'coverage': [],
        'uncovered_goals': [],
        'stop_reason': 'recovered_after_worker_interruption',
        'coverage_note': 'Recovered from samples persisted before worker interruption.',
    }


def _legacy_identity_payload(
    task,
    request: GenerationRequest,
    *,
    include_provider_fingerprint: bool = False,
    include_generation_parameters: bool = True,
) -> dict[str, Any]:
    settings = _settings()
    principal = _principal()
    payload: dict[str, Any] = {
        'task_id': str(task.task_id),
        'request': generation_request_identity_payload(request),
        'graph_scope': task.graph_scope,
        'corpus_ids': sorted(principal.corpus_ids or []),
        'all_scopes': principal.can_access_all_scopes,
        'model_id': settings.model_name,
        'base_url': settings.openai_base_url,
        'actor': principal.subject,
    }
    if include_generation_parameters:
        payload['generation_parameters'] = GenerationModelParameters().model_dump(mode='json')
    if include_provider_fingerprint:
        payload.update(bind_provider_config(settings).payload_fields())
    return payload


async def _create_accepted_samples(
    queue: SQLiteJobQueue,
    repository: BusinessRepository,
    snapshot,
    task,
    request: GenerationRequest,
    *,
    legacy_payload: dict[str, Any] | None = None,
    idempotency_key: str | None = None,
):
    if legacy_payload is None:
        response = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
            idempotency_key=idempotency_key,
        )
        queued = queue.get(response.job_id)
        assert queued is not None
    else:
        queued = queue.enqueue(
            'dataset_generation',
            legacy_payload,
            idempotency_key=idempotency_key,
        )
    return _complete_claimed_generation(
        queue,
        repository,
        snapshot,
        task,
        request,
        expected_job_id=queued.job_id,
    )


def _complete_claimed_generation(
    queue: SQLiteJobQueue,
    repository: BusinessRepository,
    snapshot,
    task,
    request: GenerationRequest,
    *,
    expected_job_id=None,
):
    """Persist the same atomic samples-and-result finalization the worker uses."""
    claimed = queue.claim_next('accepted-worker', lease_seconds=60)
    assert claimed is not None
    if expected_job_id is not None:
        assert str(claimed.job_id) == str(expected_job_id)
    assert claimed.lease_token is not None
    samples = [_sample(task, snapshot, 'sample-a')]
    result = _generation_result(task, samples, request)
    DatasetSampleRepository(repository).create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=result,
    )
    completed = queue.complete(claimed.job_id, claimed.lease_token, result=result)
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    assert completed.status is JobStatus.SUCCEEDED
    return completed, samples, result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'change',
    [
        {'question_count': 2},
        {'coverage_goals': ['goal-b']},
        {'think_template': 'Different think template.'},
        {'think_template_version': 'think-v2'},
        {'answer_template': 'Different answer template.'},
        {'answer_template_version': 'answer-v2'},
        {'instruction': 'Different instruction.'},
        {'include_think': False},
        {'scenario_snapshot_version': 2},
        {'scenario_id': uuid4()},
    ],
)
async def test_different_generation_request_is_rejected_when_samples_exist(tmp_path, change):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        accepted, samples, _ = await _create_accepted_samples(
            queue, repository, snapshot, task, request, idempotency_key='accepted-key'
        )
        original_sample_payloads = [
            sample.model_dump(mode='json')
            for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
        ]
        changed_request = request.model_copy(update=change)

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                changed_request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        detail = str(error.value.detail)
        assert 'already has generated samples' in detail
        assert 'new task' in detail
        jobs = queue.list_jobs(job_type='dataset_generation')
        assert [job.job_id for job in jobs] == [accepted.job_id]
        current_samples = DatasetSampleRepository(repository).list(task_id=str(task.task_id))
        assert [sample.model_dump(mode='json') for sample in current_samples] == (
            original_sample_payloads
        )
        _require_task_status(repository, task.task_id, TaskStatus.REVIEW)
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_same_accepted_request_replays_and_recovers_without_model_calls(
    tmp_path, monkeypatch
):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        accepted, samples, original_result = await _create_accepted_samples(
            queue, repository, snapshot, task, request, idempotency_key='accepted-key'
        )

        replay = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
            idempotency_key='accepted-key',
        )
        assert replay.job_id == accepted.job_id
        assert replay.status == JobStatus.SUCCEEDED.value

        retried = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
        )
        assert retried.job_id != accepted.job_id
        assert len(queue.list_jobs(job_type='dataset_generation')) == 2

        def unexpected_graphiti(*_args, **_kwargs):
            raise AssertionError('recovery must not construct a graph client')

        def unexpected_generator(**_kwargs):
            raise AssertionError('recovery must not construct a model generator')

        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=cast(Any, None),
            settings=_settings(),
            worker_id='same-request-recovery-worker',
        )
        assert await worker.run_once() is True

        completed = queue.get(retried.job_id)
        assert completed is not None
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.result == original_result
        assert [
            sample.model_dump(mode='json')
            for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
        ] == [sample.model_dump(mode='json') for sample in samples]
        _require_task_status(repository, task.task_id, TaskStatus.REVIEW)
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_legacy_samples_without_request_identity_are_not_guessed_equal(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        sample = _sample(task, snapshot, 'legacy-sample')
        DatasetSampleRepository(repository).create_many([sample])
        repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
        before = sample.model_dump(mode='json')

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        detail = str(error.value.detail)
        assert 'cannot be verified' in detail
        assert 'new task' in detail
        assert queue.list_jobs(job_type='dataset_generation') == []
        assert _require_sample_payload(repository, sample.sample_id) == before
        _require_task_status(repository, task.task_id, TaskStatus.REVIEW)
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_legacy_job_missing_full_identity_is_not_guessed_equal(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        legacy_payload = _legacy_identity_payload(
            task,
            request,
            include_generation_parameters=False,
        )
        accepted, samples, _ = await _create_accepted_samples(
            queue,
            repository,
            snapshot,
            task,
            request,
            legacy_payload=legacy_payload,
        )
        before = [sample.model_dump(mode='json') for sample in samples]

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        detail = str(error.value.detail)
        assert 'cannot be verified' in detail
        assert 'new task' in detail
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            accepted.job_id
        ]
        assert [
            sample.model_dump(mode='json')
            for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
        ] == before
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_verifiable_legacy_request_is_compared_by_full_request_hash(tmp_path, monkeypatch):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        legacy_payload = _legacy_identity_payload(task, request)
        accepted, samples, original_result = await _create_accepted_samples(
            queue,
            repository,
            snapshot,
            task,
            request,
            legacy_payload=legacy_payload,
        )

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request.model_copy(update={'question_count': 2}),
                repository,
                _settings(),
                _principal(),
                queue,
            )
        assert error.value.status_code == 409
        assert 'different generation request' in str(error.value.detail)
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            accepted.job_id
        ]

        replay = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
        )
        assert replay.job_id != accepted.job_id

        def unexpected_graphiti(*_args, **_kwargs):
            raise AssertionError('recovery must not construct a graph client')

        def unexpected_generator(**_kwargs):
            raise AssertionError('recovery must not construct a model generator')

        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=cast(Any, None),
            settings=_settings(),
            worker_id='legacy-request-recovery-worker',
        )
        assert await worker.run_once() is True

        completed = queue.get(replay.job_id)
        assert completed is not None
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.result == original_result
        assert [
            sample.sample_id
            for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
        ] == [sample.sample_id for sample in samples]
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_task_not_in_generation_ready_state_is_rejected_before_enqueue(tmp_path):
    queue, repository, _snapshot, task, request = _setup(tmp_path)
    try:
        repository.update_task(task.task_id, TaskStatus.FAILED, 10, 'failed earlier')

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        assert 'generation-ready state' in str(error.value.detail)
        assert queue.list_jobs(job_type='dataset_generation') == []
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_worker_rejects_different_request_job_before_model_or_sample_changes(
    tmp_path, monkeypatch
):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        accepted, samples, _ = await _create_accepted_samples(
            queue, repository, snapshot, task, request
        )
        before = [sample.model_dump(mode='json') for sample in samples]
        changed_request = request.model_copy(update={'question_count': 2})
        payload = _legacy_identity_payload(task, changed_request)
        payload.update(bind_provider_config(_settings()).payload_fields())
        queued = queue.enqueue('dataset_generation', payload)

        def unexpected_graphiti(*_args, **_kwargs):
            raise AssertionError('request guard must run before graph client construction')

        def unexpected_generator(**_kwargs):
            raise AssertionError('request guard must run before model generator construction')

        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=cast(Any, None),
            settings=_settings(),
            worker_id='request-guard-worker',
        )

        assert await worker.run_once() is True

        failed = queue.get(queued.job_id)
        assert failed is not None
        assert failed.status is JobStatus.FAILED
        assert failed.result is None
        assert failed.error is not None
        assert 'already has generated samples' in failed.error
        assert 'new task' in failed.error
        assert [
            sample.model_dump(mode='json')
            for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
        ] == before
        _require_task_status(repository, task.task_id, TaskStatus.REVIEW)
        accepted_job = queue.get(accepted.job_id)
        assert accepted_job is not None
        assert accepted_job.status is JobStatus.SUCCEEDED
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_worker_rejects_new_job_over_unverifiable_legacy_samples_before_models(
    tmp_path, monkeypatch
):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        sample = _sample(task, snapshot, 'legacy-sample')
        DatasetSampleRepository(repository).create_many([sample])
        repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
        before = sample.model_dump(mode='json')
        payload = _legacy_identity_payload(task, request)
        payload.update(bind_provider_config(_settings()).payload_fields())
        queued = queue.enqueue('dataset_generation', payload)

        def unexpected_graphiti(*_args, **_kwargs):
            raise AssertionError('request guard must run before graph client construction')

        def unexpected_generator(**_kwargs):
            raise AssertionError('request guard must run before model generator construction')

        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
        worker = BusinessJobWorker(
            queue=queue,
            business_repository=repository,
            document_store=cast(Any, None),
            settings=_settings(),
            worker_id='legacy-guard-worker',
        )

        assert await worker.run_once() is True

        failed = queue.get(queued.job_id)
        assert failed is not None
        assert failed.status is JobStatus.FAILED
        assert failed.error is not None
        assert 'cannot be verified' in failed.error
        assert 'new task' in failed.error
        assert _require_sample_payload(repository, sample.sample_id) == before
        _require_task_status(repository, task.task_id, TaskStatus.REVIEW)
    finally:
        queue.close()
        repository.close()


def test_concurrent_same_and_different_requests_keep_consistent_enqueue_state(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        asyncio.run(_create_accepted_samples(queue, repository, snapshot, task, request))
        database = queue.database_path
        before_jobs = queue.list_jobs(job_type='dataset_generation')
        same_request = request
        different_request = request.model_copy(update={'question_count': 2})
        barrier = threading.Barrier(2)

        def submit(changed: bool):
            thread_queue = SQLiteJobQueue(database)
            thread_repository = BusinessRepository(database)
            try:
                barrier.wait(timeout=5)
                try:
                    response = asyncio.run(
                        generate_task_samples(
                            task.task_id,
                            different_request if changed else same_request,
                            thread_repository,
                            _settings(),
                            _principal(),
                            thread_queue,
                        )
                    )
                    return ('accepted', str(response.job_id))
                except HTTPException as error:
                    return ('rejected', error.status_code, str(error.detail))
            finally:
                thread_queue.close()
                thread_repository.close()

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(submit, True), executor.submit(submit, False)]
            results = [future.result(timeout=10) for future in futures]

        rejected = [result for result in results if result[0] == 'rejected']
        accepted_results = [result for result in results if result[0] == 'accepted']
        assert len(rejected) == 1
        assert rejected[0][1] == 409
        assert (
            'already has generated samples' in rejected[0][2]
            or 'different generation request is already active' in rejected[0][2]
        )
        assert len(accepted_results) == 1
        jobs = queue.list_jobs(job_type='dataset_generation')
        assert len(jobs) == len(before_jobs) + 1
        assert accepted_results[0][1] in {str(job.job_id) for job in jobs}
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_router_rejects_same_request_without_result_anchor_before_enqueue(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
        sample = _sample(task, snapshot, 'orphan-sample')
        DatasetSampleRepository(repository).create_many([sample])
        before_sample = sample.model_dump(mode='json')
        old_job = queue.enqueue('dataset_generation', _legacy_identity_payload(task, request))
        claimed = queue.claim_next('old-worker', lease_seconds=60)
        assert claimed is not None
        assert claimed.job_id == old_job.job_id
        assert claimed.lease_token is not None
        queue.complete(claimed.job_id, claimed.lease_token, result=None)

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        assert error.value.detail == GENERATION_REQUEST_UNVERIFIABLE_ERROR
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            old_job.job_id
        ]
        assert _require_sample_payload(repository, sample.sample_id) == before_sample
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.REVIEW
        assert stored_task.progress == 90
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_router_rejects_legacy_unavailable_result_anchor_before_enqueue(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
        sample = _sample(task, snapshot, 'legacy-sample')
        DatasetSampleRepository(repository).create_many([sample])
        before_sample = sample.model_dump(mode='json')
        old_job = queue.enqueue('dataset_generation', _legacy_identity_payload(task, request))
        claimed = queue.claim_next('old-worker', lease_seconds=60)
        assert claimed is not None
        assert claimed.job_id == old_job.job_id
        assert claimed.lease_token is not None
        queue.complete(
            claimed.job_id,
            claimed.lease_token,
            result=_legacy_unavailable_result(task, [sample], request),
        )

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        assert error.value.detail == GENERATION_REQUEST_UNVERIFIABLE_ERROR
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            old_job.job_id
        ]
        assert _require_sample_payload(repository, sample.sample_id) == before_sample
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.REVIEW
        assert stored_task.progress == 90
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_router_enqueues_no_sample_request_without_mutating_task_or_samples(tmp_path):
    queue, repository, _snapshot, task, request = _setup(tmp_path)
    try:
        response = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
            idempotency_key='fresh-key',
        )
        replay = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
            idempotency_key='fresh-key',
        )

        assert response.status == JobStatus.QUEUED.value
        assert replay.job_id == response.job_id
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            response.job_id
        ]
        assert DatasetSampleRepository(repository).list(task_id=str(task.task_id)) == []
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.QUEUED
        assert stored_task.progress == 0
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_router_replays_historical_job_request_without_mutation(tmp_path):
    queue, repository, _snapshot, task, request = _setup(tmp_path)
    try:
        legacy_job = queue.enqueue(
            'dataset_generation',
            _legacy_identity_payload(task, request),
            idempotency_key='historical-key',
        )

        response = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
            idempotency_key='historical-key',
        )

        assert response.job_id == legacy_job.job_id
        assert response.status == JobStatus.QUEUED.value
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            legacy_job.job_id
        ]
        assert DatasetSampleRepository(repository).list(task_id=str(task.task_id)) == []
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.QUEUED
        assert stored_task.progress == 0
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_router_rejects_different_request_against_atomic_result_anchor(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        accepted, samples, _ = await _create_accepted_samples(
            queue, repository, snapshot, task, request, idempotency_key='anchor-key'
        )
        before_sample = _require_sample_payload(repository, samples[0].sample_id)

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request.model_copy(update={'question_count': 2}),
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        assert error.value.detail == GENERATION_REQUEST_MISMATCH_ERROR
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            accepted.job_id
        ]
        assert _require_sample_payload(repository, samples[0].sample_id) == before_sample
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.REVIEW
        assert stored_task.progress == 90
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stop_reason', ['recovered_after_worker_interruption', []])
async def test_router_rejects_unverifiable_result_anchor_before_enqueue(tmp_path, stop_reason):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
        sample = _sample(task, snapshot, 'historical-sample')
        DatasetSampleRepository(repository).create_many([sample])
        before_sample = sample.model_dump(mode='json')
        old_job = queue.enqueue('dataset_generation', _legacy_identity_payload(task, request))
        claimed = queue.claim_next('old-worker', lease_seconds=60)
        assert claimed is not None
        assert claimed.job_id == old_job.job_id
        assert claimed.lease_token is not None
        queue.complete(
            claimed.job_id,
            claimed.lease_token,
            result={
                **_historical_recovered_result(task, [sample], ['unrelated-goal']),
                'stop_reason': stop_reason,
            },
        )

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        assert error.value.detail == GENERATION_REQUEST_UNVERIFIABLE_ERROR
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            old_job.job_id
        ]
        assert _require_sample_payload(repository, sample.sample_id) == before_sample
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.REVIEW
        assert stored_task.progress == 90
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stop_reason', ['recovered_after_worker_interruption', {}])
async def test_router_idempotent_replay_of_unverifiable_result_is_not_success(
    tmp_path, stop_reason
):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
        sample = _sample(task, snapshot, 'historical-sample')
        DatasetSampleRepository(repository).create_many([sample])
        before_sample = sample.model_dump(mode='json')
        old_job = queue.enqueue(
            'dataset_generation',
            _legacy_identity_payload(task, request),
            idempotency_key='historical-recovered-key',
        )
        claimed = queue.claim_next('old-worker', lease_seconds=60)
        assert claimed is not None
        assert claimed.job_id == old_job.job_id
        assert claimed.lease_token is not None
        queue.complete(
            claimed.job_id,
            claimed.lease_token,
            result={
                **_historical_recovered_result(task, [sample], request.coverage_goals),
                'stop_reason': stop_reason,
            },
        )

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
                idempotency_key='historical-recovered-key',
            )

        assert error.value.status_code == 409
        assert error.value.detail == GENERATION_REQUEST_UNVERIFIABLE_ERROR
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            old_job.job_id
        ]
        assert _require_sample_payload(repository, sample.sample_id) == before_sample
        stored_task = repository.get_task(task.task_id)
        assert stored_task is not None
        assert stored_task.status is TaskStatus.REVIEW
        assert stored_task.progress == 90
    finally:
        queue.close()
        repository.close()


SIGNED_IN_USERNAME = 'signed-in-preparer'
SIGNED_IN_PASSWORD = 'signed-in-preparer-password'
ROOT_USERNAME = 'signed-in-root-admin'
ROOT_PASSWORD = 'signed-in-root-admin-password'


@dataclass
class SignedInGenerationApp:
    client: AsyncClient
    queue: SQLiteJobQueue
    repository: BusinessRepository
    users: BusinessUserStore
    documents: DocumentStore
    settings: Any


def _signed_in_settings(database: str) -> SimpleNamespace:
    return SimpleNamespace(
        model_name='test-model',
        openai_api_key='test-key',
        openai_base_url='https://llm.example/v1',
        business_worker_concurrency=1,
        business_auth_token_ttl_seconds=43200,
        business_session_cookie_secure=False,
        business_session_cookie_name='graphiti_business_session',
        business_csrf_cookie_name='graphiti_business_csrf',
        business_session_cookie_samesite='lax',
        business_trust_proxy_headers=False,
        business_audit_read_sample_rate=1.0,
        business_database_path=database,
        business_scenario_review_separation=False,
    )


@pytest_asyncio.fixture
async def signed_in_app(tmp_path, monkeypatch) -> AsyncIterator[SignedInGenerationApp]:
    database = str(tmp_path / 'signed-in.db')
    repository = BusinessRepository(database)
    users = BusinessUserStore(
        database,
        bootstrap_username=ROOT_USERNAME,
        bootstrap_password=ROOT_PASSWORD,
        audit_repository=repository,
    )
    documents = DocumentStore(database, str(tmp_path / 'signed-in-documents'))
    queue = SQLiteJobQueue(database)
    settings = _signed_in_settings(database)
    # The login route and the request-audit middleware call get_settings()
    # directly rather than through dependency injection.
    monkeypatch.setattr(auth_router_module, 'get_settings', lambda: settings)
    monkeypatch.setattr(business_app_module, 'get_settings', lambda: settings)
    monkeypatch.setattr(api_dependencies_module, 'get_settings', lambda: settings)
    overrides = {
        get_business_user_store: lambda: users,
        get_business_repository: lambda: repository,
        get_document_store: lambda: documents,
        _get_document_store: lambda: documents,
        get_job_queue: lambda: queue,
        get_settings: lambda: settings,
        get_graphiti: lambda: None,
    }
    previous = {
        key: app.dependency_overrides[key] for key in overrides if key in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://signed-in.test'
        ) as client:
            yield SignedInGenerationApp(client, queue, repository, users, documents, settings)
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        queue.close()
        documents.close()
        users.close()
        repository.close()


async def _login(client: AsyncClient, username: str, password: str) -> dict[str, str]:
    response = await client.post(
        '/api/v1/auth/login', json={'username': username, 'password': password}
    )
    assert response.status_code == 200, response.text
    return {'Authorization': f'Bearer {response.json()["access_token"]}'}


def _create_signed_in_user(users: BusinessUserStore) -> dict[str, Any]:
    return users.create_user(
        username=SIGNED_IN_USERNAME,
        password=SIGNED_IN_PASSWORD,
        roles=['data_preparer'],
        corpus_ids={CORPUS_ID},
        graph_scopes={GRAPH_SCOPE},
    )


async def _generate(
    client: AsyncClient,
    task_id,
    request: GenerationRequest,
    headers: dict[str, str],
    *,
    idempotency_key: str | None = None,
):
    request_headers = dict(headers)
    if idempotency_key is not None:
        request_headers['Idempotency-Key'] = idempotency_key
    return await client.post(
        f'/api/v1/tasks/{task_id}/generate',
        json=request.model_dump(mode='json'),
        headers=request_headers,
    )


def _unexpected_model_boundaries(monkeypatch) -> None:
    def unexpected_graphiti(*_args, **_kwargs):
        raise AssertionError('replay must not construct a graph client')

    def unexpected_generator(**_kwargs):
        raise AssertionError('replay must not construct a model generator')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)


@pytest.mark.asyncio
async def test_signed_in_generation_replays_under_fresh_key_without_new_model_call(
    signed_in_app: SignedInGenerationApp, monkeypatch
):
    user = _create_signed_in_user(signed_in_app.users)
    headers = await _login(signed_in_app.client, SIGNED_IN_USERNAME, SIGNED_IN_PASSWORD)
    snapshot, task = _create_scenario_task(signed_in_app.repository)
    request = _generation_request(snapshot)

    accepted_response = await _generate(
        signed_in_app.client,
        task.task_id,
        request,
        headers,
        idempotency_key='signed-in-original-key',
    )
    assert accepted_response.status_code == 202, accepted_response.text
    original_job_id = accepted_response.json()['job_id']
    queued = signed_in_app.queue.get(original_job_id)
    assert queued is not None
    assert queued.payload['actor_user_id'] == user['user_id']

    same_key = await _generate(
        signed_in_app.client,
        task.task_id,
        request,
        headers,
        idempotency_key='signed-in-original-key',
    )
    assert same_key.status_code == 202
    assert same_key.json()['job_id'] == original_job_id

    completed, samples, original_result = _complete_claimed_generation(
        signed_in_app.queue,
        signed_in_app.repository,
        snapshot,
        task,
        request,
        expected_job_id=queued.job_id,
    )
    original_sample_payloads = [
        sample.model_dump(mode='json')
        for sample in DatasetSampleRepository(signed_in_app.repository).list(
            task_id=str(task.task_id)
        )
    ]

    changed_response = await _generate(
        signed_in_app.client,
        task.task_id,
        request.model_copy(update={'question_count': 2}),
        headers,
        idempotency_key='signed-in-changed-key',
    )
    assert changed_response.status_code == 409
    assert changed_response.json()['detail'] == GENERATION_REQUEST_MISMATCH_ERROR

    replay_response = await _generate(
        signed_in_app.client,
        task.task_id,
        request,
        headers,
        idempotency_key='signed-in-fresh-key',
    )
    assert replay_response.status_code == 202, replay_response.text
    replay_job_id = replay_response.json()['job_id']
    assert replay_job_id != original_job_id
    replay_queued = signed_in_app.queue.get(replay_job_id)
    assert replay_queued is not None
    assert replay_queued.payload['actor_user_id'] == user['user_id']
    # The persisted account id stays outside the request identity hash.
    assert replay_queued.request_hash == queued.request_hash

    _unexpected_model_boundaries(monkeypatch)
    worker = BusinessJobWorker(
        queue=signed_in_app.queue,
        business_repository=signed_in_app.repository,
        document_store=signed_in_app.documents,
        settings=signed_in_app.settings,
        worker_id='signed-in-replay-worker',
        user_store=signed_in_app.users,
    )
    assert await worker.run_once() is True

    replayed = signed_in_app.queue.get(replay_job_id)
    assert replayed is not None
    assert replayed.status is JobStatus.SUCCEEDED
    assert replayed.result is not None
    assert replayed.result == original_result
    assert replayed.result['sample_ids'] == original_result['sample_ids']
    original = signed_in_app.queue.get(original_job_id)
    assert original is not None
    assert original.status is JobStatus.SUCCEEDED
    assert original.result == original_result
    stored_samples = DatasetSampleRepository(signed_in_app.repository).list(
        task_id=str(task.task_id)
    )
    assert [sample.model_dump(mode='json') for sample in stored_samples] == (
        original_sample_payloads
    )
    assert len(stored_samples) == len(samples) == 1
    jobs = signed_in_app.queue.list_jobs(job_type='dataset_generation')
    assert len(jobs) == 2
    assert {job.job_id for job in jobs} == {completed.job_id, replayed.job_id}
    stored_task = signed_in_app.repository.get_task(task.task_id)
    assert stored_task is not None
    assert stored_task.status is TaskStatus.REVIEW
    assert stored_task.progress == 90


@pytest.mark.asyncio
async def test_coverage_iteration_policy_is_stored_and_replays_idempotently(tmp_path):
    queue, repository, _snapshot, task, request = _setup(tmp_path)
    try:
        configured = request.model_copy(
            update={
                'coverage_iteration': CoverageIterationPolicy(
                    max_rounds_per_goal=3,
                    max_candidate_attempts=4,
                    coverage_threshold=0.5,
                )
            }
        )
        first = await generate_task_samples(
            task.task_id,
            configured,
            repository,
            _settings(),
            _principal(),
            queue,
            idempotency_key='coverage-policy-key',
        )
        replay = await generate_task_samples(
            task.task_id,
            configured,
            repository,
            _settings(),
            _principal(),
            queue,
            idempotency_key='coverage-policy-key',
        )

        assert replay.job_id == first.job_id
        queued = queue.get(first.job_id)
        assert queued is not None
        assert queued.payload['request']['coverage_iteration'] == {
            'version': 'coverage-iteration.v1',
            'max_rounds_per_goal': 3,
            'max_candidate_attempts': 4,
            'coverage_threshold': 0.5,
        }
        assert len(queue.list_jobs(job_type='dataset_generation')) == 1
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_well_formed_actor_identity_without_provider_binding_replays(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        payload = _legacy_identity_payload(task, request)
        payload['actor_user_id'] = str(uuid4())
        queued = queue.enqueue(
            'dataset_generation',
            payload,
            request_identity_payload={
                key: value for key, value in payload.items() if key != 'actor_user_id'
            },
        )
        accepted, samples, _ = _complete_claimed_generation(
            queue,
            repository,
            snapshot,
            task,
            request,
            expected_job_id=queued.job_id,
        )

        replay = await generate_task_samples(
            task.task_id,
            request,
            repository,
            _settings(),
            _principal(),
            queue,
        )

        assert replay.job_id != accepted.job_id
        replayed_job = queue.get(replay.job_id)
        assert replayed_job is not None
        assert replayed_job.result is None
        assert {job.job_id for job in queue.list_jobs(job_type='dataset_generation')} == {
            accepted.job_id,
            replay.job_id,
        }
        for sample in samples:
            assert _require_sample_payload(repository, sample.sample_id) == (
                sample.model_dump(mode='json')
            )
        _require_task_status(repository, task.task_id, TaskStatus.REVIEW)
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('include_provider_fingerprint', [False, True])
@pytest.mark.parametrize(
    'actor_user_id',
    ['', 0, False, [], {}, ['user-id'], {'user_id': 'user-id'}],
    ids=['empty-string', 'zero', 'false', 'empty-list', 'empty-object', 'list', 'object'],
)
async def test_malformed_actor_identity_on_anchored_job_is_unverifiable(
    tmp_path, actor_user_id, include_provider_fingerprint
):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        payload = _legacy_identity_payload(
            task, request, include_provider_fingerprint=include_provider_fingerprint
        )
        payload['actor_user_id'] = actor_user_id
        accepted, samples, _ = await _create_accepted_samples(
            queue, repository, snapshot, task, request, legacy_payload=payload
        )

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        assert error.value.detail == GENERATION_REQUEST_UNVERIFIABLE_ERROR
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            accepted.job_id
        ]
        for sample in samples:
            assert _require_sample_payload(repository, sample.sample_id) == (
                sample.model_dump(mode='json')
            )
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_actor_identity_does_not_widen_the_exact_payload_schema(tmp_path):
    queue, repository, snapshot, task, request = _setup(tmp_path)
    try:
        payload = _legacy_identity_payload(task, request)
        payload['actor_user_id'] = str(uuid4())
        payload['unexpected_field'] = 'unexpected-value'
        accepted, samples, _ = await _create_accepted_samples(
            queue, repository, snapshot, task, request, legacy_payload=payload
        )

        with pytest.raises(HTTPException) as error:
            await generate_task_samples(
                task.task_id,
                request,
                repository,
                _settings(),
                _principal(),
                queue,
            )

        assert error.value.status_code == 409
        assert error.value.detail == GENERATION_REQUEST_UNVERIFIABLE_ERROR
        assert [job.job_id for job in queue.list_jobs(job_type='dataset_generation')] == [
            accepted.job_id
        ]
        for sample in samples:
            assert _require_sample_payload(repository, sample.sample_id) == (
                sample.model_dump(mode='json')
            )
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_signed_in_fresh_key_replay_is_cancelled_after_authority_revoked(
    signed_in_app: SignedInGenerationApp, monkeypatch
):
    user = _create_signed_in_user(signed_in_app.users)
    headers = await _login(signed_in_app.client, SIGNED_IN_USERNAME, SIGNED_IN_PASSWORD)
    snapshot, task = _create_scenario_task(signed_in_app.repository)
    request = _generation_request(snapshot)

    accepted_response = await _generate(
        signed_in_app.client,
        task.task_id,
        request,
        headers,
        idempotency_key='revoked-original-key',
    )
    assert accepted_response.status_code == 202, accepted_response.text
    original_job_id = accepted_response.json()['job_id']
    _completed, samples, original_result = _complete_claimed_generation(
        signed_in_app.queue,
        signed_in_app.repository,
        snapshot,
        task,
        request,
        expected_job_id=original_job_id,
    )
    original_sample_payloads = [
        sample.model_dump(mode='json')
        for sample in DatasetSampleRepository(signed_in_app.repository).list(
            task_id=str(task.task_id)
        )
    ]

    replay_response = await _generate(
        signed_in_app.client,
        task.task_id,
        request,
        headers,
        idempotency_key='revoked-replay-key',
    )
    assert replay_response.status_code == 202, replay_response.text
    replay_job_id = replay_response.json()['job_id']
    assert replay_job_id != original_job_id

    updated = signed_in_app.users.update_user(user['user_id'], {'roles': ['read_only']})
    assert updated is not None

    _unexpected_model_boundaries(monkeypatch)
    worker = BusinessJobWorker(
        queue=signed_in_app.queue,
        business_repository=signed_in_app.repository,
        document_store=signed_in_app.documents,
        settings=signed_in_app.settings,
        worker_id='revoked-replay-worker',
        user_store=signed_in_app.users,
    )
    assert await worker.run_once() is True

    cancelled = signed_in_app.queue.get(replay_job_id)
    assert cancelled is not None
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.error == JOB_AUTHORIZATION_REVOKED_ERROR
    assert signed_in_app.queue.list_events(replay_job_id)[-1].detail == {'reason': 'role_revoked'}
    original = signed_in_app.queue.get(original_job_id)
    assert original is not None
    assert original.status is JobStatus.SUCCEEDED
    assert original.result == original_result
    stored_samples = DatasetSampleRepository(signed_in_app.repository).list(
        task_id=str(task.task_id)
    )
    assert [sample.model_dump(mode='json') for sample in stored_samples] == (
        original_sample_payloads
    )
    assert [sample.sample_id for sample in stored_samples] == [
        sample.sample_id for sample in samples
    ]
    stored_task = signed_in_app.repository.get_task(task.task_id)
    assert stored_task is not None
    assert stored_task.status is TaskStatus.REVIEW
    assert stored_task.progress == 90
