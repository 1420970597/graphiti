from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from typing import Any, cast
from uuid import uuid4

import pytest
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import EvidenceRef

from graph_service.business import worker as worker_module
from graph_service.business.generation import (
    GENERATION_REQUEST_MISMATCH_ERROR,
    GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    CoverageResult,
    DatasetSampleRepository,
    GenerationRequest,
    GenerationResult,
    GenerationService,
    validate_stored_generation_result,
)
from graph_service.business.jobs import JobCancelledError, JobStatus, SQLiteJobQueue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker


class _ClosingGraph:
    async def close(self) -> None:
        return None


def _worker_settings() -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key='test-key',
        openai_base_url='https://llm.example/v1',
        model_name='test-model',
        business_worker_concurrency=1,
    )


def _initialize_database(
    tmp_path,
    *,
    coverage_goals: list[str] | None = None,
    question_count: int | None = None,
    max_attempts: int = 3,
):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Recovery scenario',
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
            graph_scope='test-graph',
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='test-graph',
        )
    )
    goals = coverage_goals or ['goal-a']
    request = GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        question_count=question_count or len(goals),
        coverage_goals=goals,
        think_template_version='think-v1',
        think_template='Explain the evidence step by step.',
        answer_template_version='answer-v1',
        answer_template='Provide a structured training answer.',
    )
    job = queue.enqueue(
        'dataset_generation',
        {
            'task_id': str(task.task_id),
            'request': request.model_dump(mode='json'),
            'graph_scope': 'test-graph',
            'corpus_ids': ['books'],
            'all_scopes': False,
            'generation_parameters': {'temperature': 0.2},
            'model_id': 'test-model',
            'base_url': 'https://llm.example/v1',
            'actor': 'test-preparer',
        },
        max_attempts=max_attempts,
    )
    return queue, repository, snapshot, task, request, job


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


def _generation_result(
    task,
    samples: list[DatasetSample],
    *,
    coverage_goals: list[str],
    uncovered_goals: list[str] | None = None,
) -> dict[str, Any]:
    if uncovered_goals is None:
        uncovered_goals = [goal for goal in coverage_goals if goal != 'goal-a']
    stop_reason = 'coverage_goals_unresolved' if uncovered_goals else 'question_budget_exhausted'
    coverage = [
        CoverageResult(
            goal=goal,
            matched=goal == 'goal-a',
            evidence_count=2 if goal == 'goal-a' else 0,
            generated_question_count=1 if goal == 'goal-a' else 0,
            duplicate_question_count=1 if goal == 'goal-a' else 0,
            unsupported_question_count=1 if goal == 'goal-a' else 0,
            supported_sample_count=len(samples) if goal == 'goal-a' else 0,
            status='covered' if goal == 'goal-a' else 'no_evidence',
            candidate_coverage_unit_ids=['graph_edge:edge-1'] if goal == 'goal-a' else [],
            covered_coverage_unit_ids=['graph_edge:edge-1'] if goal == 'goal-a' else [],
        )
        for goal in coverage_goals
    ]
    return GenerationResult(
        task_id=str(task.task_id),
        sample_ids=[sample.sample_id for sample in samples],
        status=TaskStatus.REVIEW,
        question_count=len(samples),
        retrieved_evidence_count=3,
        duplicate_question_count=1,
        unsupported_question_count=1,
        coverage_goals=coverage_goals,
        coverage=coverage,
        uncovered_goals=uncovered_goals,
        stop_reason=stop_reason,
        coverage_note='Original generation coverage report.',
    ).model_dump(mode='json')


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


def _expire_lease(queue: SQLiteJobQueue, job_id) -> None:
    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET lease_expires_at = ? WHERE job_id = ?',
            ('2000-01-01T00:00:00.000000+00:00', str(job_id)),
        )
        queue._connection.commit()


def test_validate_stored_generation_result_accepts_legacy_result_without_inventories(tmp_path):
    queue, repository, snapshot, task, request, job = _initialize_database(tmp_path)
    samples = [_sample(task, snapshot, 'sample-a')]
    result = _generation_result(task, samples, coverage_goals=request.coverage_goals)
    legacy = {
        key: value
        for key, value in result.items()
        if key not in {'relation_type_coverage', 'source_coverage'}
    }

    recovered = validate_stored_generation_result(
        legacy,
        task_id=str(task.task_id),
        sample_ids=['sample-a'],
    )

    assert recovered['relation_type_coverage'] == []
    assert recovered['source_coverage'] == []
    assert recovered['sample_ids'] == ['sample-a']
    queue.close()
    repository.close()


class _StaticEvidenceGenerationService(GenerationService):
    async def _retrieve(self, group_id: str, query: str, *, limit: int) -> list[EvidenceRef]:
        return [
            EvidenceRef(
                kind='document_chunk',
                source_id='chunk-1',
                document_id='book-1',
                page_start=1,
                page_end=1,
                excerpt='Source excerpt.',
            )
        ]


def test_create_many_commits_samples_and_original_result_across_sqlite_reopen(tmp_path):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a', 'goal-b'], question_count=2
    )
    claimed = queue.claim_next('worker-a', lease_seconds=60)
    assert claimed is not None
    samples = [_sample(task, snapshot, 'sample-a'), _sample(task, snapshot, 'sample-b')]
    result = _generation_result(task, samples, coverage_goals=request.coverage_goals)
    sample_repository = DatasetSampleRepository(repository)

    sample_repository.create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=result,
    )

    running = queue.get(claimed.job_id)
    assert running.status is JobStatus.RUNNING
    assert running.result == result
    database = queue.database_path
    queue.close()
    repository.close()

    reopened_queue = SQLiteJobQueue(database)
    reopened_repository = BusinessRepository(database)
    try:
        assert reopened_queue.get(claimed.job_id).result == result
        restored = DatasetSampleRepository(reopened_repository).list(task_id=str(task.task_id))
        assert sorted(sample.sample_id for sample in restored) == ['sample-a', 'sample-b']
        assert all(sample.answer for sample in restored)
    finally:
        reopened_queue.close()
        reopened_repository.close()


def test_create_many_rolls_back_samples_and_result_on_result_write_failure(tmp_path):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1
    )
    claimed = queue.claim_next('worker-a', lease_seconds=60)
    assert claimed is not None
    samples = [_sample(task, snapshot, 'sample-a')]
    result = _generation_result(task, samples, coverage_goals=request.coverage_goals)
    sample_repository = DatasetSampleRepository(repository)
    with sqlite3.connect(queue.database_path) as raw_connection:
        raw_connection.execute(
            'CREATE TRIGGER fail_result_write BEFORE UPDATE OF result ON business_jobs '
            "BEGIN SELECT RAISE(ABORT, 'forced result write failure'); END"
        )
        raw_connection.commit()

    with pytest.raises(sqlite3.DatabaseError, match='forced result write failure'):
        sample_repository.create_many(
            samples,
            job_id=str(claimed.job_id),
            lease_token=claimed.lease_token,
            result=result,
        )

    assert sample_repository.list(task_id=str(task.task_id)) == []
    assert queue.get(claimed.job_id).result is None
    database = queue.database_path
    queue.close()
    repository.close()

    reopened_queue = SQLiteJobQueue(database)
    reopened_repository = BusinessRepository(database)
    try:
        assert reopened_queue.get(claimed.job_id).result is None
        assert DatasetSampleRepository(reopened_repository).list(task_id=str(task.task_id)) == []
    finally:
        reopened_queue.close()
        reopened_repository.close()


def test_create_many_guards_task_result_metadata_and_cancellation(tmp_path):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=2
    )
    claimed = queue.claim_next('worker-a', lease_seconds=60)
    assert claimed is not None
    sample_repository = DatasetSampleRepository(repository)
    valid = _sample(task, snapshot, 'sample-a')
    valid_result = _generation_result(task, [valid], coverage_goals=request.coverage_goals)
    job_id = str(claimed.job_id)
    lease_token = claimed.lease_token

    with pytest.raises(ValueError, match='requires job_id'):
        sample_repository.create_many([valid], result=valid_result)

    wrong_task_sample = valid.model_copy(update={'task_id': str(uuid4())})
    with pytest.raises(ValueError, match='task_id'):
        sample_repository.create_many(
            [wrong_task_sample],
            job_id=job_id,
            lease_token=lease_token,
            result=valid_result,
        )

    with pytest.raises(ValueError, match='result task_id'):
        sample_repository.create_many(
            [valid],
            job_id=job_id,
            lease_token=lease_token,
            result={**valid_result, 'task_id': str(uuid4())},
        )

    with pytest.raises(ValueError, match='sample_ids'):
        sample_repository.create_many(
            [valid],
            job_id=job_id,
            lease_token=lease_token,
            result={**valid_result, 'sample_ids': ['other-sample']},
        )

    assert sample_repository.list(task_id=str(task.task_id)) == []
    assert queue.get(claimed.job_id).result is None

    queue.request_cancel(claimed.job_id)
    with pytest.raises(JobCancelledError, match='cancellation'):
        sample_repository.create_many(
            [valid],
            job_id=job_id,
            lease_token=lease_token,
            result=valid_result,
        )

    assert sample_repository.list(task_id=str(task.task_id)) == []
    assert queue.get(claimed.job_id).result is None
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_generation_service_builds_result_before_persisting_samples_and_job_result(tmp_path):
    queue, repository, snapshot, task, request, job = _initialize_database(tmp_path)
    claimed = queue.claim_next('worker-a', lease_seconds=60)
    assert claimed is not None
    answers = iter(
        [
            '["What relationship is documented?"]',
            'Evidence reasoning.',
            'Training answer.',
        ]
    )

    async def llm_call(_: str) -> str:
        return next(answers)

    service = _StaticEvidenceGenerationService(
        business_repository=repository,
        sample_repository=DatasetSampleRepository(repository),
        graphiti=None,
        document_store=None,
        allowed_corpus_ids=None,
        llm_call=llm_call,
        model_id='test-model',
        defer_task_failure=True,
        job_id=str(claimed.job_id),
        job_lease_token=claimed.lease_token,
    )

    result = await service.generate(str(task.task_id), request)

    persisted = queue.get(claimed.job_id)
    assert persisted.status is JobStatus.RUNNING
    assert persisted.result == result.model_dump(mode='json')
    persisted_task = repository.get_task(task.task_id)
    assert persisted_task is not None
    assert persisted_task.status is TaskStatus.REVIEW
    sample_repository = DatasetSampleRepository(repository)
    assert [sample.sample_id for sample in sample_repository.list(task_id=str(task.task_id))] == (
        result.sample_ids
    )
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_recovers_original_generation_result_after_interruption(tmp_path, monkeypatch):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a', 'goal-b'], question_count=2
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    samples = [_sample(task, snapshot, 'sample-a'), _sample(task, snapshot, 'sample-b')]
    original = _generation_result(task, samples, coverage_goals=request.coverage_goals)
    DatasetSampleRepository(repository).create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=original,
    )
    database = queue.database_path
    queue.close()
    repository.close()

    reopened_queue = SQLiteJobQueue(database)
    reopened_repository = BusinessRepository(database)
    try:
        _expire_lease(reopened_queue, claimed.job_id)
        monkeypatch.setattr(
            worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: _ClosingGraph()
        )
        worker = BusinessJobWorker(
            queue=reopened_queue,
            business_repository=reopened_repository,
            document_store=cast(Any, None),
            settings=_worker_settings(),
            worker_id='recovery-worker',
        )

        assert await worker.run_once() is True

        completed = reopened_queue.get(claimed.job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.result == original
        assert completed.result is not None
        assert completed.result['coverage'] == original['coverage']
        assert completed.result['retrieved_evidence_count'] == 3
        assert completed.result['duplicate_question_count'] == 1
        assert completed.result['unsupported_question_count'] == 1
        assert completed.result['stop_reason'] == 'coverage_goals_unresolved'
        assert completed.result['uncovered_goals'] == ['goal-b']
        recovered_task = reopened_repository.get_task(task.task_id)
        assert recovered_task is not None
        assert recovered_task.status is TaskStatus.REVIEW
        restored = DatasetSampleRepository(reopened_repository).list(task_id=str(task.task_id))
        assert sorted(sample.sample_id for sample in restored) == ['sample-a', 'sample-b']
    finally:
        reopened_queue.close()
        reopened_repository.close()


@pytest.mark.asyncio
async def test_worker_rejects_reclaimed_legacy_samples_without_atomic_result(tmp_path, monkeypatch):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a', 'goal-b'], question_count=2
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    samples = [_sample(task, snapshot, 'legacy-sample')]
    DatasetSampleRepository(repository).create_many(samples)
    database = queue.database_path
    queue.close()
    repository.close()

    reopened_queue = SQLiteJobQueue(database)
    reopened_repository = BusinessRepository(database)
    try:
        _expire_lease(reopened_queue, claimed.job_id)

        def unexpected_graphiti(*_args, **_kwargs):
            raise AssertionError('missing result proof must be rejected before graph client')

        def unexpected_generator(**_kwargs):
            raise AssertionError('missing result proof must be rejected before model generator')

        monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
        monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
        worker = BusinessJobWorker(
            queue=reopened_queue,
            business_repository=reopened_repository,
            document_store=cast(Any, None),
            settings=_worker_settings(),
            worker_id='recovery-worker',
        )

        assert await worker.run_once() is True

        failed = reopened_queue.get(claimed.job_id)
        assert failed.status is JobStatus.FAILED
        assert failed.attempt == 2
        assert failed.error == GENERATION_REQUEST_UNVERIFIABLE_ERROR
        assert failed.result is None
        assert failed.domain_reconciled is True
        preserved_task = reopened_repository.get_task(task.task_id)
        assert preserved_task is not None
        assert preserved_task.status is TaskStatus.ANSWER_GENERATION
        assert preserved_task.progress == 65
        restored = DatasetSampleRepository(reopened_repository).list(task_id=str(task.task_id))
        assert [sample.sample_id for sample in restored] == ['legacy-sample']

        with reopened_queue._lock:
            reopened_queue._connection.execute(
                'UPDATE business_jobs SET domain_reconciled = 0 WHERE job_id = ?',
                (str(claimed.job_id),),
            )
            reopened_queue._connection.commit()
        restarted_worker = BusinessJobWorker(
            queue=reopened_queue,
            business_repository=reopened_repository,
            document_store=cast(Any, None),
            settings=_worker_settings(),
            worker_id='restarted-recovery-worker',
        )
        assert await restarted_worker.run_once() is False
        reconciled = reopened_queue.get(claimed.job_id)
        assert reconciled.domain_reconciled is True
        preserved_task = reopened_repository.get_task(task.task_id)
        assert preserved_task is not None
        assert preserved_task.status is TaskStatus.ANSWER_GENERATION
        assert preserved_task.progress == 65
        assert [
            sample.sample_id
            for sample in DatasetSampleRepository(reopened_repository).list(
                task_id=str(task.task_id)
            )
        ] == ['legacy-sample']
    finally:
        reopened_queue.close()
        reopened_repository.close()


@pytest.mark.asyncio
async def test_worker_rejects_same_request_without_result_anchor_and_preserves_review_task(
    tmp_path, monkeypatch
):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=3
    )
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    DatasetSampleRepository(repository).create_many([_sample(task, snapshot, 'orphan-sample')])
    old_claim = queue.claim_next('old-worker', lease_seconds=60)
    assert old_claim is not None
    assert old_claim.lease_token is not None
    queue.complete(old_claim.job_id, old_claim.lease_token, result=None)
    current = queue.enqueue('dataset_generation', dict(job.payload), max_attempts=3)
    before_samples = [
        sample.model_dump(mode='json')
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ]

    def unexpected_graphiti(*_args, **_kwargs):
        raise AssertionError('missing result proof must be rejected before graph client')

    def unexpected_generator(**_kwargs):
        raise AssertionError('missing result proof must be rejected before model generator')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=_worker_settings(),
        worker_id='same-request-no-anchor-worker',
    )

    assert await worker.run_once() is True

    failed = queue.get(current.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.attempt == 1
    assert failed.error == GENERATION_REQUEST_UNVERIFIABLE_ERROR
    assert failed.result is None
    assert failed.domain_reconciled is True
    preserved_task = repository.get_task(task.task_id)
    assert preserved_task is not None
    assert preserved_task.status is TaskStatus.REVIEW
    assert preserved_task.progress == 90
    assert [
        sample.model_dump(mode='json')
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ] == before_samples

    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET domain_reconciled = 0 WHERE job_id = ?',
            (str(current.job_id),),
        )
        queue._connection.commit()
    restarted_worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=_worker_settings(),
        worker_id='same-request-no-anchor-restart-worker',
    )
    assert await restarted_worker.run_once() is False
    assert queue.get(current.job_id).domain_reconciled is True
    preserved_task = repository.get_task(task.task_id)
    assert preserved_task is not None
    assert preserved_task.status is TaskStatus.REVIEW
    assert preserved_task.progress == 90
    assert [
        sample.model_dump(mode='json')
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ] == before_samples
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_rejects_stored_legacy_unavailable_result_as_ownership_proof(
    tmp_path, monkeypatch
):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=2
    )
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    samples = [_sample(task, snapshot, 'legacy-sample')]
    DatasetSampleRepository(repository).create_many(samples)
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    legacy_result = {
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
    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET result = ? WHERE job_id = ?',
            (json.dumps(legacy_result), str(claimed.job_id)),
        )
        queue._connection.commit()
    _expire_lease(queue, claimed.job_id)

    def unexpected_graphiti(*_args, **_kwargs):
        raise AssertionError('legacy result proof must be rejected before graph client')

    def unexpected_generator(**_kwargs):
        raise AssertionError('legacy result proof must be rejected before model generator')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=_worker_settings(),
        worker_id='legacy-result-worker',
    )

    assert await worker.run_once() is True

    failed = queue.get(claimed.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.attempt == 2
    assert failed.error == GENERATION_REQUEST_UNVERIFIABLE_ERROR
    assert failed.domain_reconciled is True
    preserved_task = repository.get_task(task.task_id)
    assert preserved_task is not None
    assert preserved_task.status is TaskStatus.REVIEW
    assert preserved_task.progress == 90
    assert [
        sample.sample_id
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ] == ['legacy-sample']
    queue.close()
    repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('stop_reason', ['recovered_after_worker_interruption', []])
async def test_worker_rejects_unverifiable_stored_result_as_ownership_proof(
    tmp_path, monkeypatch, stop_reason
):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=2
    )
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    samples = [_sample(task, snapshot, 'historical-sample')]
    DatasetSampleRepository(repository).create_many(samples)
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.lease_token is not None
    historical_result = _historical_recovered_result(task, samples, ['unrelated-goal'])
    historical_result['stop_reason'] = stop_reason
    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET result = ? WHERE job_id = ?',
            (json.dumps(historical_result), str(claimed.job_id)),
        )
        queue._connection.commit()
    _expire_lease(queue, claimed.job_id)

    def unexpected_graphiti(*_args, **_kwargs):
        raise AssertionError('historical result proof must be rejected before graph client')

    def unexpected_generator(**_kwargs):
        raise AssertionError('historical result proof must be rejected before model generator')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=_worker_settings(),
        worker_id='historical-result-worker',
    )

    assert await worker.run_once() is True

    failed = queue.get(claimed.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.attempt == 2
    assert failed.error == GENERATION_REQUEST_UNVERIFIABLE_ERROR
    assert failed.result == historical_result
    assert failed.domain_reconciled is True
    preserved_task = repository.get_task(task.task_id)
    assert preserved_task is not None
    assert preserved_task.status is TaskStatus.REVIEW
    assert preserved_task.progress == 90
    assert [
        sample.sample_id
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ] == ['historical-sample']
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_rejects_prior_historical_recovered_result_as_recovery_anchor(
    tmp_path, monkeypatch
):
    queue, repository, snapshot, task, request, prior_job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=2
    )
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    claimed = queue.claim_next('old-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.job_id == prior_job.job_id
    assert claimed.lease_token is not None
    samples = [_sample(task, snapshot, 'historical-sample')]
    DatasetSampleRepository(repository).create_many(samples)
    historical_result = _historical_recovered_result(task, samples, request.coverage_goals)
    queue.complete(claimed.job_id, claimed.lease_token, result=historical_result)
    current = queue.enqueue('dataset_generation', dict(prior_job.payload), max_attempts=2)

    def unexpected_graphiti(*_args, **_kwargs):
        raise AssertionError('historical result anchor must be rejected before graph client')

    def unexpected_generator(**_kwargs):
        raise AssertionError('historical result anchor must be rejected before model generator')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=_worker_settings(),
        worker_id='historical-anchor-worker',
    )

    assert await worker.run_once() is True

    failed = queue.get(current.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == GENERATION_REQUEST_UNVERIFIABLE_ERROR
    assert failed.domain_reconciled is True
    preserved_task = repository.get_task(task.task_id)
    assert preserved_task is not None
    assert preserved_task.status is TaskStatus.REVIEW
    assert preserved_task.progress == 90
    assert [
        sample.sample_id
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ] == ['historical-sample']
    queue.close()
    repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('scenario_id', str(uuid4())),
        ('scenario_snapshot_version', 2),
    ],
)
async def test_scenario_conflict_preserves_review_task_through_restart_reconciliation(
    tmp_path, monkeypatch, field, value
):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=3
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.lease_token is not None
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    samples = [_sample(task, snapshot, 'sample-a')]
    original = _generation_result(task, samples, coverage_goals=request.coverage_goals)
    DatasetSampleRepository(repository).create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=original,
    )
    tampered_payload = dict(claimed.payload)
    tampered_payload['request'] = {**tampered_payload['request'], field: value}
    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET payload = ? WHERE job_id = ?',
            (json.dumps(tampered_payload), str(claimed.job_id)),
        )
        queue._connection.commit()
    _expire_lease(queue, claimed.job_id)
    settings = _worker_settings()
    settings.openai_api_key = 'task'
    settings.neo4j_password = 'generated samples'

    def unexpected_graphiti(*_args, **_kwargs):
        raise AssertionError('scenario conflict must be rejected before graph client')

    def unexpected_generator(**_kwargs):
        raise AssertionError('scenario conflict must be rejected before model generator')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_graphiti)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_generator)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=settings,
        worker_id='scenario-conflict-worker',
    )

    assert await worker.run_once() is True

    failed = queue.get(claimed.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.attempt == 2
    assert failed.error == GENERATION_REQUEST_MISMATCH_ERROR
    assert failed.result == original
    assert failed.domain_reconciled is True
    preserved_task = repository.get_task(task.task_id)
    assert preserved_task is not None
    assert preserved_task.status is TaskStatus.REVIEW
    assert preserved_task.progress == 90
    assert [
        sample.model_dump(mode='json')
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ] == [sample.model_dump(mode='json') for sample in samples]

    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET domain_reconciled = 0 WHERE job_id = ?',
            (str(claimed.job_id),),
        )
        queue._connection.commit()
    database = queue.database_path
    queue.close()
    repository.close()

    reopened_queue = SQLiteJobQueue(database)
    reopened_repository = BusinessRepository(database)
    try:
        restarted_worker = BusinessJobWorker(
            queue=reopened_queue,
            business_repository=reopened_repository,
            document_store=cast(Any, None),
            settings=settings,
            worker_id='scenario-conflict-restart-worker',
        )
        assert await restarted_worker.run_once() is False
        reconciled = reopened_queue.get(claimed.job_id)
        assert reconciled.status is JobStatus.FAILED
        assert reconciled.error == GENERATION_REQUEST_MISMATCH_ERROR
        assert reconciled.domain_reconciled is True
        preserved_task = reopened_repository.get_task(task.task_id)
        assert preserved_task is not None
        assert preserved_task.status is TaskStatus.REVIEW
        assert preserved_task.progress == 90
        assert [
            sample.model_dump(mode='json')
            for sample in DatasetSampleRepository(reopened_repository).list(
                task_id=str(task.task_id)
            )
        ] == [sample.model_dump(mode='json') for sample in samples]
    finally:
        reopened_queue.close()
        reopened_repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('corruption', 'error_match'),
    [
        ('task_id', 'task id does not match'),
        ('sample_ids', 'sample ids do not match'),
        ('invalid', 'stored generation result is invalid'),
    ],
)
async def test_worker_rejects_invalid_or_mismatched_stored_generation_result(
    tmp_path, monkeypatch, corruption, error_match
):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=2
    )
    claimed = queue.claim_next('crashed-worker', lease_seconds=60)
    assert claimed is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    samples = [_sample(task, snapshot, 'sample-a')]
    original = _generation_result(task, samples, coverage_goals=request.coverage_goals)
    DatasetSampleRepository(repository).create_many(
        samples,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        result=original,
    )
    corrupted = dict(original)
    if corruption == 'task_id':
        corrupted['task_id'] = str(uuid4())
    elif corruption == 'sample_ids':
        corrupted['sample_ids'] = ['different-sample']
    else:
        corrupted.pop('coverage_note')
    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET result = ? WHERE job_id = ?',
            (json.dumps(corrupted), str(claimed.job_id)),
        )
        queue._connection.commit()
    _expire_lease(queue, claimed.job_id)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: _ClosingGraph()
    )
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=_worker_settings(),
        worker_id='recovery-worker',
    )

    assert await worker.run_once() is True

    failed = queue.get(claimed.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error is not None
    assert error_match in failed.error
    failed_task = repository.get_task(task.task_id)
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_recovery_validates_task_matches_job_request(tmp_path, monkeypatch):
    queue, repository, snapshot, task, request, job = _initialize_database(
        tmp_path, coverage_goals=['goal-a'], question_count=1, max_attempts=1
    )
    tampered_payload = dict(job.payload)
    tampered_payload['request'] = {**tampered_payload['request'], 'scenario_id': str(uuid4())}
    with queue._lock:
        queue._connection.execute(
            'UPDATE business_jobs SET payload = ? WHERE job_id = ?',
            (json.dumps(tampered_payload), str(job.job_id)),
        )
        queue._connection.commit()
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    sample = _sample(task, snapshot, 'sample-a')
    DatasetSampleRepository(repository).create_many([sample])
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: _ClosingGraph()
    )
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=cast(Any, None),
        settings=_worker_settings(),
        worker_id='recovery-worker',
    )

    assert await worker.run_once() is True

    failed = queue.get(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.attempt == 1
    assert failed.error == GENERATION_REQUEST_MISMATCH_ERROR
    assert failed.domain_reconciled is True
    preserved_task = repository.get_task(task.task_id)
    assert preserved_task is not None
    assert preserved_task.status is TaskStatus.ANSWER_GENERATION
    assert preserved_task.progress == 65
    assert [
        sample.sample_id
        for sample in DatasetSampleRepository(repository).list(task_id=str(task.task_id))
    ] == ['sample-a']
    queue.close()
    repository.close()
