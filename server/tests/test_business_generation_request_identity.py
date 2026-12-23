from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast
from uuid import uuid4

import pytest
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import EvidenceRef
from fastapi import HTTPException

from graph_service.business import worker as worker_module
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.generation import (
    GENERATION_REQUEST_MISMATCH_ERROR,
    GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    CoverageIterationPolicy,
    CoverageResult,
    DatasetSampleRepository,
    GenerationModelParameters,
    GenerationRequest,
    GenerationResult,
)
from graph_service.business.generation_router import generate_task_samples
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.provider_config import bind_provider_config
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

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


def _setup(tmp_path):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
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
    request = GenerationRequest(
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
    request_payload = request.model_dump(mode='json')
    if request_payload.get('coverage_iteration') is None:
        # Requests accepted before the optional coverage iteration policy
        # existed stored no field at all.
        request_payload.pop('coverage_iteration', None)
    payload: dict[str, Any] = {
        'task_id': str(task.task_id),
        'request': request_payload,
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
    claimed = queue.claim_next('accepted-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.job_id == queued.job_id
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
        {'coverage_iteration': CoverageIterationPolicy(max_rounds_per_goal=2)},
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
