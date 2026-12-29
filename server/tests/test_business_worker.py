from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import EvidenceRef, SourceLocator
from fastapi import HTTPException
from httpx import HTTPStatusError, Request, Response

from graph_service.business import worker as worker_module
from graph_service.business.generation import (
    GENERATION_REQUEST_MISMATCH_ERROR,
    GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    GENERATION_TASK_NOT_READY_ERROR,
    DatasetSampleRepository,
    GenerationRequest,
    GenerationRequestConflictError,
)
from graph_service.business.generation_diagnostics import (
    GEN_INTERNAL_FAILED,
    GEN_JOB_TIMEOUT,
    GEN_NO_SUPPORTED_SAMPLES,
    GEN_NO_USABLE_QUESTIONS,
    STAGE_ANSWER_GENERATION,
    STAGE_QUESTION_GENERATION,
    STAGE_UNKNOWN,
    make_generation_diagnostic,
    public_generation_message,
)
from graph_service.business.graph_review import relation_evidence_hash
from graph_service.business.jobs import (
    MALFORMED_JOB_QUARANTINE_ERROR,
    JobStatus,
    LeaseLostError,
    SQLiteJobQueue,
)
from graph_service.business.jobs_router import job_response
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.provider_config import (
    PROVIDER_CONFIG_INVALID_ERROR,
    ProviderConfigInvalidError,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.worker import BusinessJobWorker

CHUNK_ID = 'books:book-1:0'
CHUNK_TEXT = 'Public source describes the relationship.'
FILE_HASH = 'e' * 64


class FakeSettings:
    openai_api_key = 'test-key'
    openai_base_url = 'https://llm.example/v1'
    model_name = 'test-model'
    business_worker_concurrency = 4


class FakeGraph:
    def __init__(self, *, with_evidence: bool = True, on_search=None):
        self.with_evidence = with_evidence
        self.on_search = on_search

    async def search(self, *, group_ids, query, scope, limit):
        if self.on_search:
            self.on_search()
        if not self.with_evidence:
            return SimpleNamespace(edges=[], episodes=[])
        episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
        return SimpleNamespace(
            edges=[
                SimpleNamespace(
                    uuid='edge-1',
                    name='RELATED_TO',
                    fact='Entity A relates to Entity B.',
                    source_node_uuid='entity-a',
                    target_node_uuid='entity-b',
                    group_id='books-graph',
                    episodes=[episode_id],
                )
            ],
            episodes=[
                SimpleNamespace(
                    uuid=episode_id,
                    group_id='books-graph',
                    content=CHUNK_TEXT,
                    episode_metadata={
                        'document_id': 'book-1',
                        'file_sha256': FILE_HASH,
                        'chunk_id': CHUNK_ID,
                        'page_start': 8,
                        'page_end': 8,
                        'parser_version': 'test-parser-v1',
                        'enrichment_model_ids': [],
                        'business_ingestion_status': 'completed',
                    },
                )
            ],
        )

    async def close(self):
        return None


class FakeDocumentStore:
    def get(self, document_id):
        if document_id != 'book-1':
            return None
        chunk = SimpleNamespace(
            chunk_id=CHUNK_ID,
            document_id='book-1',
            corpus_id='books',
            group_id='books-graph',
            text=CHUNK_TEXT,
            text_sha256=hashlib.sha256(CHUNK_TEXT.encode()).hexdigest(),
            page_start=8,
            page_end=8,
            source_locators=(
                SourceLocator(
                    kind='pdf_page',
                    block_start=0,
                    block_end=0,
                    page_start=8,
                    page_end=8,
                ),
            ),
            parser_version='test-parser-v1',
            enrichment_model_ids=(),
        )
        return SimpleNamespace(
            document_id='book-1',
            corpus_id='books',
            group_id='books-graph',
            file_sha256=FILE_HASH,
            title='Public book',
            file_name='book.pdf',
            source_format='pdf',
            ingest_status='completed',
            page_count=8,
            chunks=[chunk],
        )


def setup_job(
    tmp_path, *, with_evidence=True, on_search=None, max_attempts=3, worker_concurrency=4
):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Synthetic scenario',
            initial_situation={'area': 'simulated-area'},
            forces=[{'unit': 'simulated-unit'}],
        )
    )
    repository.submit_template_for_review(template.template_id, 1, actor='test-admin')
    repository.review_template(
        template.template_id,
        1,
        approved=True,
        actor='test-reviewer',
    )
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
    payload = {
        'task_id': str(task.task_id),
        'request': request.model_dump(mode='json'),
        'graph_scope': 'books-graph',
        'corpus_ids': ['books'],
        'all_scopes': False,
        'model_id': 'test-model',
        'base_url': 'https://llm.example/v1',
        'actor': 'test-preparer',
    }
    job = queue.enqueue('dataset_generation', payload, max_attempts=max_attempts)
    samples = DatasetSampleRepository(repository)
    graph = FakeGraph(with_evidence=with_evidence, on_search=on_search)
    if with_evidence:
        episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
        source_reference = EvidenceRef(
            kind='episode',
            source_id=episode_id,
            document_id='book-1',
            source_title='Public book',
            page_start=8,
            page_end=8,
            source_locators=(
                SourceLocator(
                    kind='pdf_page',
                    block_start=0,
                    block_end=0,
                    page_start=8,
                    page_end=8,
                ),
            ),
            excerpt=CHUNK_TEXT,
            file_sha256=FILE_HASH,
            chunk_id=CHUNK_ID,
            chunk_sha256=hashlib.sha256(CHUNK_TEXT.encode()).hexdigest(),
            parser_version='test-parser-v1',
        )
        repository.save_graph_relation_review(
            graph_scope='books-graph',
            edge_uuid='edge-1',
            status='supported',
            reviewer='test-reviewer',
            note='Verified test relation against the source excerpt.',
            evidence_sha256=relation_evidence_hash(
                'Entity A relates to Entity B.',
                [source_reference],
                graph_scope='books-graph',
                edge_uuid='edge-1',
                edge_name='RELATED_TO',
                source_node_uuid='entity-a',
                target_node_uuid='entity-b',
            ),
        )
    settings = FakeSettings()
    settings.business_worker_concurrency = worker_concurrency
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=FakeDocumentStore(),  # type: ignore[arg-type]
        settings=settings,
        worker_id='worker-test',
    )
    return queue, repository, samples, task, job, worker, graph


@pytest.mark.asyncio
async def test_generation_progress_extends_worker_idle_deadline(tmp_path, monkeypatch):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    monkeypatch.setitem(
        worker_module.JOB_TIME_LIMITS,
        'dataset_generation',
        worker_module.JobTimeLimit(total_seconds=2.0, idle_seconds=0.1),
    )
    monkeypatch.setattr(worker_module, '_create_graphiti_client', lambda *_args, **_kwargs: graph)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: object())

    class ProgressingGenerationService:
        def __init__(self, **kwargs):
            self._progress = kwargs['on_progress']

        async def generate(self, task_id, _request):
            for index in range(8):
                await asyncio.sleep(0.02)
                self._progress('generating_questions', index + 1, {})
            return SimpleNamespace(
                model_dump=lambda mode: {
                    'task_id': task_id,
                    'sample_ids': [],
                    'status': TaskStatus.REVIEW.value,
                    'question_count': 0,
                    'retrieved_evidence_count': 0,
                    'duplicate_question_count': 0,
                    'unsupported_question_count': 0,
                    'coverage_goals': [],
                    'coverage': [],
                    'uncovered_goals': [],
                    'stop_reason': 'test',
                    'coverage_exhaustive': False,
                    'candidate_coverage_units': [],
                    'covered_coverage_unit_ids': [],
                    'uncovered_coverage_unit_ids': [],
                }
            )

    monkeypatch.setattr(worker_module, 'GenerationService', ProgressingGenerationService)

    assert await asyncio.wait_for(worker.run_once(), timeout=5) is True
    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert samples.list(task_id=str(task.task_id)) == []
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_completes_generation_and_persists_result(tmp_path, monkeypatch):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    answers = iter(
        [
            '["What relationship is documented between the entities?"]',
            'Evidence reasoning.',
            'Training answer.',
        ]
    )

    class FakeGenerator:
        async def __call__(self, prompt):
            return next(answers)

    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    assert await worker.run_once() is True

    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.domain_reconciled is True
    assert completed.result is not None
    assert completed.result['task_id'] == str(task.task_id)
    assert (
        completed.result['candidate_coverage_units'][0]['label'] == 'Entity A relates to Entity B.'
    )
    completed_task = repository.get_task(task.task_id)
    assert completed_task is not None
    assert completed_task.status is TaskStatus.REVIEW
    assert len(samples.list(task_id=str(task.task_id))) == 1
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_starts_only_configured_number_of_concurrent_slots(tmp_path, monkeypatch):
    queue, repository, _, _, _, worker, _ = setup_job(tmp_path, worker_concurrency=3)
    started = asyncio.Event()
    slot_ids = []

    async def initialize(_settings):
        return None

    async def wait_in_slot(*, worker_id=None):
        slot_ids.append(worker_id)
        if len(slot_ids) == 3:
            started.set()
        await asyncio.Event().wait()
        return False

    monkeypatch.setattr(worker_module, 'initialize_graphiti', initialize)
    monkeypatch.setattr(worker, 'run_once', wait_in_slot)
    run_task = asyncio.create_task(worker.run_forever())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert len(slot_ids) == 3
        assert len(set(slot_ids)) == 3
        assert slot_ids == ['worker-test-1', 'worker-test-2', 'worker-test-3']
    finally:
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_worker_stop_request_finishes_in_flight_job_without_claiming_more(
    tmp_path, monkeypatch
):
    queue, repository, _, _, _, worker, _ = setup_job(tmp_path, worker_concurrency=1)
    claimed = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def initialize(_settings):
        return None

    async def run_once(*, worker_id=None):
        claimed.append(worker_id)
        started.set()
        await release.wait()
        return True

    monkeypatch.setattr(worker_module, 'initialize_graphiti', initialize)
    monkeypatch.setattr(worker, 'run_once', run_once)
    run_task = asyncio.create_task(worker.run_forever())
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        worker.request_stop()
        release.set()
        await asyncio.wait_for(run_task, timeout=2)
    finally:
        if not run_task.done():
            run_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run_task
        queue.close()
        repository.close()

    assert claimed == ['worker-test-1']


@pytest.mark.asyncio
async def test_worker_stop_request_wakes_poll_sleep(tmp_path, monkeypatch):
    queue, repository, _, _, _, worker, _ = setup_job(tmp_path, worker_concurrency=1)
    polled = asyncio.Event()

    async def initialize(_settings):
        return None

    async def run_once(*, worker_id=None):
        polled.set()
        return False

    monkeypatch.setattr(worker_module, 'initialize_graphiti', initialize)
    monkeypatch.setattr(worker, 'run_once', run_once)
    monkeypatch.setattr(worker_module, 'POLL_SECONDS', 30)
    run_task = asyncio.create_task(worker.run_forever())
    try:
        await asyncio.wait_for(polled.wait(), timeout=2)
        worker.request_stop()
        await asyncio.wait_for(run_task, timeout=2)
    finally:
        if not run_task.done():
            run_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run_task
        queue.close()
        repository.close()


@pytest.mark.parametrize('failure_point', ['reconcile', 'claim'])
@pytest.mark.asyncio
async def test_worker_pool_recovers_from_transient_sqlite_errors(
    tmp_path, monkeypatch, failure_point
):
    queue, repository, _, _, job, worker, _ = setup_job(tmp_path, worker_concurrency=2)
    monkeypatch.setattr(worker_module, 'QUEUE_ERROR_BACKOFF_SECONDS', 0.01)
    monkeypatch.setattr(worker_module, 'MAX_QUEUE_ERROR_BACKOFF_SECONDS', 0.02)
    monkeypatch.setattr(worker_module, 'POLL_SECONDS', 0.01)

    async def initialize(_settings):
        return None

    async def dispatch(_job, _cancelled, _watch):
        return {'ok': True}

    monkeypatch.setattr(worker_module, 'initialize_graphiti', initialize)
    monkeypatch.setattr(worker, '_dispatch', dispatch)

    failed_slot = None
    failed_worker_id = None
    recovered = asyncio.Event()
    sibling_progressed = asyncio.Event()
    original_reconcile = worker._reconcile_terminal_jobs
    original_claim_next = queue.claim_next

    def reconcile_with_temporary_lock():
        nonlocal failed_slot
        current_task = asyncio.current_task()
        if failed_slot is None:
            failed_slot = current_task
            raise sqlite3.OperationalError('database is locked')
        if current_task is failed_slot:
            recovered.set()
        return original_reconcile()

    def claim_with_temporary_lock(worker_id, **kwargs):
        nonlocal failed_worker_id
        current_task = asyncio.current_task()
        if failure_point == 'claim' and failed_worker_id is None:
            failed_worker_id = worker_id
            raise sqlite3.OperationalError('database is locked')
        if failure_point == 'claim' and worker_id == failed_worker_id:
            recovered.set()
        if failure_point == 'reconcile' and current_task is failed_slot:
            recovered.set()
        elif (failure_point == 'reconcile' and failed_slot is not None) or (
            failure_point == 'claim' and worker_id != failed_worker_id
        ):
            sibling_progressed.set()
        return original_claim_next(worker_id, **kwargs)

    if failure_point == 'reconcile':
        monkeypatch.setattr(worker, '_reconcile_terminal_jobs', reconcile_with_temporary_lock)
    monkeypatch.setattr(queue, 'claim_next', claim_with_temporary_lock)

    run_task = asyncio.create_task(worker.run_forever())
    try:
        await asyncio.wait_for(
            asyncio.gather(recovered.wait(), sibling_progressed.wait()), timeout=2
        )
        for _ in range(100):
            if queue.get(job.job_id).status is JobStatus.SUCCEEDED:
                break
            await asyncio.sleep(0.01)
        assert queue.get(job.job_id).status is JobStatus.SUCCEEDED
        assert not run_task.done()
    finally:
        run_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run_task
        queue.close()
        repository.close()


def test_worker_sqlite_error_retry_only_handles_lock_errors_and_caps_backoff():
    assert worker_module._is_retryable_sqlite_error(sqlite3.OperationalError('database is locked'))
    assert not worker_module._is_retryable_sqlite_error(
        sqlite3.OperationalError('no such table: business_jobs')
    )
    assert worker_module._queue_error_backoff(1) == 0.25
    assert worker_module._queue_error_backoff(20) == worker_module.MAX_QUEUE_ERROR_BACKOFF_SECONDS


@pytest.mark.asyncio
async def test_worker_lease_heartbeat_retries_sqlite_contention(tmp_path, monkeypatch):
    queue, repository, _, _, job, worker, _ = setup_job(tmp_path)
    claimed = queue.claim_next('heartbeat-worker', lease_seconds=0.1)
    assert claimed is not None
    monkeypatch.setattr(worker_module, 'LEASE_SECONDS', 0.03)
    monkeypatch.setattr(worker_module, '_queue_error_backoff', lambda _errors: 0.001)
    original_renew = queue.renew_lease
    attempts = 0
    recovered = asyncio.Event()
    cancelled = Event()

    def renew_after_temporary_lock(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise sqlite3.OperationalError('database is locked')
        result = original_renew(*args, **kwargs)
        recovered.set()
        return result

    monkeypatch.setattr(queue, 'renew_lease', renew_after_temporary_lock)
    heartbeat = asyncio.create_task(worker._maintain_lease(claimed, cancelled))
    try:
        await asyncio.wait_for(recovered.wait(), timeout=0.5)
        assert attempts == 2
        assert not cancelled.is_set()
        assert queue.get(job.job_id).status is JobStatus.RUNNING
    finally:
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_document_ingest_retry_keeps_progress_monotonic_and_chunk_details(
    tmp_path, monkeypatch
):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    job = queue.enqueue(
        'document_ingest',
        {
            'document_id': 'book-1',
            'corpus_id': 'books',
            'graph_scope': 'books-graph',
            'allow_unresolved_pages': False,
            'base_url': 'https://llm.example/v1',
            'model_id': 'test-model',
        },
        max_attempts=2,
    )
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=FakeDocumentStore(),  # type: ignore[arg-type]
        settings=FakeSettings(),
        worker_id='retry-worker',
    )
    graph = FakeGraph()
    attempts = 0
    original_fail = queue.fail

    def retry_immediately(job_id, lease_token, error, **kwargs):
        kwargs['retry_delay_seconds'] = 0
        return original_fail(job_id, lease_token, error, **kwargs)

    async def ingest_with_retry(_document_id, _store, _graph, *, on_progress, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            on_progress('ingesting', 5, {'completed_chunks': 0, 'total_chunks': 27})
            on_progress('ingesting', 68, {'completed_chunks': 18, 'total_chunks': 27})
            raise HTTPException(status_code=502, detail='upstream unavailable')
        on_progress('ingesting', 5, {'completed_chunks': 0, 'total_chunks': 27})
        on_progress('ingesting', 8, {'completed_chunks': 1, 'total_chunks': 27})
        return SimpleNamespace(model_dump=lambda mode: {'document_id': 'book-1'})

    monkeypatch.setattr(queue, 'fail', retry_immediately)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'ingest_document_work', ingest_with_retry)

    try:
        assert await worker.run_once() is True
        retrying = queue.get(job.job_id)
        assert retrying.status is JobStatus.RETRY_WAIT
        assert retrying.progress == 68
        assert await worker.run_once() is True

        completed = queue.get(job.job_id)
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.attempt == 2
        progress_events = [
            event for event in queue.list_events(job.job_id) if event.event_type == 'progress'
        ]
        assert [event.progress for event in progress_events] == [5, 68, 68, 68]
        assert progress_events[-2].detail == {'completed_chunks': 0, 'total_chunks': 27}
        assert progress_events[-1].detail == {'completed_chunks': 1, 'total_chunks': 27}
    finally:
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_worker_completes_no_evidence_diagnostic_and_fails_generation_task(
    tmp_path, monkeypatch
):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path, with_evidence=False)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )

    assert await worker.run_once() is True

    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.domain_reconciled is True
    assert completed.result is not None
    assert completed.result['status'] == TaskStatus.FAILED.value
    assert completed.result['stop_reason'] == 'no_verified_graph_evidence'
    failed_task = repository.get_task(task.task_id)
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_completes_no_usable_questions_diagnostic_and_fails_generation_task(
    tmp_path, monkeypatch
):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    prompts: list[str] = []

    class FakeGenerator:
        async def __call__(self, prompt):
            prompts.append(prompt)
            return '[]'

    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    assert await worker.run_once() is True

    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.domain_reconciled is True
    assert completed.result is not None
    assert completed.result['status'] == TaskStatus.FAILED.value
    assert completed.result['sample_ids'] == []
    assert completed.result['question_count'] == 0
    assert completed.result['retrieved_evidence_count'] == 0
    assert completed.result['stop_reason'] == 'no_usable_questions'
    assert completed.result['coverage_exhaustive'] is False
    assert completed.result['coverage_goals'] == ['relationship explanation']
    coverage = completed.result['coverage'][0]
    assert coverage['matched'] is True
    assert coverage['status'] == 'no_questions'
    assert coverage['generated_question_count'] == 0
    assert coverage['duplicate_question_count'] == 0
    assert coverage['unsupported_question_count'] == 0
    assert coverage['supported_sample_count'] == 0
    assert coverage['candidate_coverage_unit_ids'] == ['graph_edge:edge-1']
    assert coverage['covered_coverage_unit_ids'] == []
    assert coverage['uncovered_coverage_unit_ids'] == ['graph_edge:edge-1']
    assert [unit['unit_id'] for unit in completed.result['candidate_coverage_units']] == [
        'graph_edge:edge-1'
    ]
    failed_unit = completed.result['candidate_coverage_units'][0]
    assert set(failed_unit) == {
        'unit_id',
        'unit_type',
        'graph_scope',
        'source_id',
        'label',
        'evidence_source_ids',
        'evidence_ref_sha256',
    }
    assert failed_unit['label'] == ''
    assert failed_unit['source_id'] == 'edge-1'
    assert failed_unit['graph_scope'] == 'books-graph'
    assert completed.result['covered_coverage_unit_ids'] == []
    assert completed.result['uncovered_coverage_unit_ids'] == ['graph_edge:edge-1']
    serialized_result = json.dumps(completed.result, ensure_ascii=False)
    assert 'Entity A relates to Entity B.' not in serialized_result
    assert CHUNK_TEXT not in serialized_result
    assert len(prompts) == 1
    failed_task = repository.get_task(task.task_id)
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    assert (
        failed_task.error
        == make_generation_diagnostic(
            GEN_NO_USABLE_QUESTIONS,
            stage=STAGE_QUESTION_GENERATION,
            task_id=str(task.task_id),
        ).public_message()
    )
    assert failed_task.progress >= 10
    assert samples.list(task_id=str(task.task_id)) == []
    progress_events = [
        event for event in queue.list_events(job.job_id) if event.event_type == 'progress'
    ]
    assert all(event.stage != 'review' for event in progress_events)
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_completes_no_supported_samples_diagnostic_and_fails_generation_task(
    tmp_path, monkeypatch
):
    queue, repository, samples, task, job, worker, _ = setup_job(tmp_path)

    class EmptyQuestionEvidenceGraph(FakeGraph):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('What relationship'):
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    graph = EmptyQuestionEvidenceGraph()
    prompts: list[str] = []

    class FakeGenerator:
        async def __call__(self, prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return '["What relationship is documented?"]'
            raise AssertionError('think and answer stages must not be called without evidence')

    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    assert await worker.run_once() is True

    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.domain_reconciled is True
    assert completed.result is not None
    assert completed.result['status'] == TaskStatus.FAILED.value
    assert completed.result['sample_ids'] == []
    assert completed.result['question_count'] == 0
    assert completed.result['retrieved_evidence_count'] == 0
    assert completed.result['duplicate_question_count'] == 0
    assert completed.result['unsupported_question_count'] == 1
    assert completed.result['stop_reason'] == 'no_supported_samples'
    assert completed.result['coverage_exhaustive'] is False
    assert completed.result['uncovered_goals'] == ['relationship explanation']
    coverage = completed.result['coverage'][0]
    assert coverage['matched'] is True
    assert coverage['status'] == 'no_supported_samples'
    assert coverage['generated_question_count'] == 1
    assert coverage['duplicate_question_count'] == 0
    assert coverage['unsupported_question_count'] == 1
    assert coverage['supported_sample_count'] == 0
    assert coverage['candidate_coverage_unit_ids'] == ['graph_edge:edge-1']
    assert coverage['covered_coverage_unit_ids'] == []
    assert coverage['uncovered_coverage_unit_ids'] == ['graph_edge:edge-1']
    assert [unit['unit_id'] for unit in completed.result['candidate_coverage_units']] == [
        'graph_edge:edge-1'
    ]
    failed_unit = completed.result['candidate_coverage_units'][0]
    assert set(failed_unit) == {
        'unit_id',
        'unit_type',
        'graph_scope',
        'source_id',
        'label',
        'evidence_source_ids',
        'evidence_ref_sha256',
    }
    assert failed_unit['label'] == ''
    assert failed_unit['source_id'] == 'edge-1'
    assert failed_unit['graph_scope'] == 'books-graph'
    assert completed.result['covered_coverage_unit_ids'] == []
    assert completed.result['uncovered_coverage_unit_ids'] == ['graph_edge:edge-1']
    serialized_result = json.dumps(completed.result, ensure_ascii=False)
    assert 'Entity A relates to Entity B.' not in serialized_result
    assert CHUNK_TEXT not in serialized_result
    assert 'What relationship is documented?' not in serialized_result
    assert len(prompts) == 1
    failed_task = repository.get_task(task.task_id)
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    assert (
        failed_task.error
        == make_generation_diagnostic(
            GEN_NO_SUPPORTED_SAMPLES,
            stage=STAGE_ANSWER_GENERATION,
            task_id=str(task.task_id),
        ).public_message()
    )
    assert failed_task.progress == 35
    assert samples.list(task_id=str(task.task_id)) == []
    progress_events = [
        event for event in queue.list_events(job.job_id) if event.event_type == 'progress'
    ]
    assert all(event.stage != 'review' for event in progress_events)
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_persists_structured_generation_diagnostic_for_model_failure(
    tmp_path, monkeypatch
):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path, max_attempts=1)
    prompts: list[str] = []
    marker = 'RAW_PROVIDER_MARKER at /private/synthetic/model.bin'

    class FailingGenerator:
        async def __call__(self, prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return '["What relationship is documented?"]'
            raise RuntimeError(marker)

    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FailingGenerator())

    assert await worker.run_once() is True

    stored = queue.get(job.job_id)
    assert stored.status is JobStatus.FAILED
    assert stored.error is not None
    assert stored.error.startswith('Graphiti generation failed [')
    assert 'stage=' in stored.error
    assert f'task={task.task_id}' in stored.error
    assert marker not in stored.error
    assert public_generation_message(stored.error) == stored.error
    failed_task = repository.get_task(task.task_id)
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    assert failed_task.error == stored.error
    assert samples.list(task_id=str(task.task_id)) == []
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_projects_legacy_generation_job_error_to_catalog(tmp_path):
    queue, repository, _samples, task, job, worker, _graph = setup_job(tmp_path)
    try:
        claimed = queue.claim_next('legacy-worker')
        assert claimed is not None and claimed.lease_token is not None
        queue.update_progress(
            claimed.job_id,
            claimed.lease_token,
            stage='generating_answers',
            progress=68,
            detail=None,
        )
        queue.fail(
            claimed.job_id,
            claimed.lease_token,
            'Task failed while calling the configured graph or model service',
            retryable=False,
        )
        worker._sync_failed_job(queue.get(job.job_id))

        failed_task = repository.get_task(task.task_id)
        assert failed_task is not None
        assert failed_task.error is not None
        assert failed_task.error.startswith('Graphiti generation failed [GEN_INTERNAL_FAILED] (')
        assert 'stage=answer_generation' in failed_task.error
        assert public_generation_message(failed_task.error) == failed_task.error
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_worker_cancellation_precedes_empty_question_diagnostic(tmp_path, monkeypatch):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    prompts: list[str] = []

    class FakeGenerator:
        async def __call__(self, prompt):
            prompts.append(prompt)
            return '[]'

    original_update_progress = queue.update_progress
    cancellation_requested = False

    def update_progress_then_cancel(job_id, lease_token, *, stage, progress, detail=None, now=None):
        nonlocal cancellation_requested
        updated = original_update_progress(
            job_id,
            lease_token,
            stage=stage,
            progress=progress,
            detail=detail,
            now=now,
        )
        if stage == 'generating_questions' and not cancellation_requested:
            cancellation_requested = True
            queue.request_cancel(job.job_id)
        return updated

    monkeypatch.setattr(queue, 'update_progress', update_progress_then_cancel)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    assert await worker.run_once() is True

    cancelled = queue.get(job.job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.domain_reconciled is True
    assert cancelled.result is None
    events = queue.list_events(job.job_id)
    assert events[-1].event_type == 'cancelled'
    termination = events[-1].detail
    assert termination is not None
    assert termination['category'] == 'manual_stop'
    assert termination['reason'] == 'manual_stop'
    assert termination['manual_stop'] is True
    assert termination['question_budget'] == 1
    assert termination['persisted_sample_count'] == 0
    cancelled_task = repository.get_task(task.task_id)
    assert cancelled_task is not None
    assert cancelled_task.status is TaskStatus.CANCELLED
    assert cancelled_task.error == 'Cancelled by user'
    assert samples.list(task_id=str(task.task_id)) == []
    assert len(prompts) == 1
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_checks_cancellation_after_graph_retrieval(tmp_path, monkeypatch):
    captured = {}

    def cancel_current_job():
        captured['queue'].request_cancel(captured['job_id'])

    queue, repository, samples, task, job, worker, graph = setup_job(
        tmp_path, on_search=cancel_current_job
    )
    captured.update(queue=queue, job_id=job.job_id)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )

    assert await worker.run_once() is True

    cancelled = queue.get(job.job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.domain_reconciled is True
    cancelled_task = repository.get_task(task.task_id)
    assert cancelled_task is not None
    assert cancelled_task.status is TaskStatus.CANCELLED
    assert samples.list(task_id=str(task.task_id)) == []
    queue.close()
    repository.close()


def test_worker_reconciles_job_failed_after_last_lease_expired(tmp_path):
    queue, repository, _, task, job, worker, _ = setup_job(tmp_path, max_attempts=1)
    start = datetime.now(UTC)
    claimed = queue.claim_next('crashed-worker', lease_seconds=5, now=start)
    assert claimed is not None
    assert claimed.job_id == job.job_id

    assert queue.claim_next('reconciler', now=start + timedelta(seconds=6)) is None
    worker._reconcile_terminal_jobs()

    failed = queue.get(job.job_id)
    failed_task = repository.get_task(task.task_id)
    assert failed.status is JobStatus.FAILED
    assert failed.domain_reconciled is True
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    queue.close()
    repository.close()


def test_stale_worker_stop_signal_does_not_cancel_reclaimed_job(tmp_path):
    queue, repository, _, task, job, worker, _ = setup_job(tmp_path, max_attempts=2)
    start = datetime.now(UTC)
    stale = queue.claim_next('old-worker', lease_seconds=1, now=start)
    assert stale is not None
    replacement = queue.claim_next('new-worker', now=start + timedelta(seconds=2))
    assert replacement is not None
    assert replacement.job_id == stale.job_id
    assert replacement.lease_token != stale.lease_token

    with pytest.raises(LeaseLostError):
        worker._check_job(stale, Event())

    current = queue.get(job.job_id)
    current_task = repository.get_task(task.task_id)
    assert current.status is JobStatus.RUNNING
    assert current.domain_reconciled is False
    assert current_task is not None
    assert current_task.status is TaskStatus.QUEUED
    queue.close()
    repository.close()


def test_sample_persistence_rejects_reclaimed_job_lease(tmp_path):
    queue, repository, samples, task, job, _, _ = setup_job(tmp_path, max_attempts=2)
    start = datetime.now(UTC)
    stale = queue.claim_next('old-worker', lease_seconds=1, now=start)
    replacement = queue.claim_next('new-worker', now=start + timedelta(seconds=2))
    assert stale is not None and replacement is not None

    sample = DatasetSample(
        sample_id='stale-sample',
        task_id=str(task.task_id),
        scenario_id=str(task.scenario_id),
        scenario_version=str(task.scenario_snapshot_version),
        question='What source-backed relationship is recorded?',
        answer='A simulated answer grounded in the cited source.',
        evidence=[
            EvidenceRef(
                kind='document_chunk',
                source_id=CHUNK_ID,
                document_id='book-1',
                page_start=8,
                page_end=8,
            )
        ],
        status=DatasetStatus.NEEDS_REVIEW,
        provenance=GenerationProvenance(
            graph_version='test-graph-v1',
            scenario_snapshot_id='test-snapshot-v1',
            model_id='test-model',
            prompt_version='test-prompt-v1',
            generator_version='test-generator-v1',
            schema_version='dataset.sample.v1',
        ),
    )

    with pytest.raises(LeaseLostError, match='lease was lost'):
        samples.create_many([sample], job_id=str(job.job_id), lease_token=stale.lease_token)

    assert samples.list(task_id=str(task.task_id)) == []
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_reconciles_final_expired_lease_on_following_cycle(tmp_path):
    queue, repository, _, task, job, worker, _ = setup_job(tmp_path, max_attempts=1)
    claimed = queue.claim_next('crashed-worker', lease_seconds=0.01)
    assert claimed is not None
    await asyncio.sleep(0.03)

    assert await worker.run_once() is False
    expired = queue.get(job.job_id)
    assert expired.status is JobStatus.FAILED
    assert expired.domain_reconciled is False

    assert await worker.run_once() is False
    reconciled = queue.get(job.job_id)
    failed_task = repository.get_task(task.task_id)
    assert reconciled.domain_reconciled is True
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_preserves_completed_samples_after_late_cancel_request(tmp_path, monkeypatch):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    answers = iter(
        [
            '["What relationship is documented between the entities?"]',
            'Evidence reasoning.',
            'Training answer.',
        ]
    )

    class FakeGenerator:
        async def __call__(self, prompt):
            return next(answers)

    original_create_many = DatasetSampleRepository.create_many

    def persist_then_cancel(sample_repository, generated, **kwargs):
        original_create_many(sample_repository, generated, **kwargs)
        queue.request_cancel(job.job_id)

    monkeypatch.setattr(DatasetSampleRepository, 'create_many', persist_then_cancel)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    assert await worker.run_once() is True

    completed = queue.get(job.job_id)
    completed_task = repository.get_task(task.task_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.cancellation_requested is False
    assert completed_task is not None and completed_task.status is TaskStatus.REVIEW
    assert len(samples.list(task_id=str(task.task_id))) == 1
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_finalizes_cancellation_before_sample_persistence(tmp_path, monkeypatch):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    answers = iter(
        [
            '["What relationship is documented between the entities?"]',
            'Evidence reasoning.',
            'Training answer.',
        ]
    )

    class FakeGenerator:
        async def __call__(self, prompt):
            return next(answers)

    original_create_many = DatasetSampleRepository.create_many

    def cancel_before_persist(sample_repository, generated, **kwargs):
        queue.request_cancel(job.job_id)
        return original_create_many(sample_repository, generated, **kwargs)

    monkeypatch.setattr(DatasetSampleRepository, 'create_many', cancel_before_persist)
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    assert await worker.run_once() is True

    cancelled = queue.get(job.job_id)
    cancelled_task = repository.get_task(task.task_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.domain_reconciled is True
    assert cancelled_task is not None and cancelled_task.status is TaskStatus.CANCELLED
    assert samples.list(task_id=str(task.task_id)) == []
    queue.close()
    repository.close()


def _mapping_worker(tmp_path):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=SimpleNamespace(),  # type: ignore[arg-type]
        settings=FakeSettings(),
        worker_id='mapping-worker',
    )
    return queue, repository, worker


async def _fail_dispatched_job(worker, queue, error, *, job_type='page_enrichment'):
    async def fail(_job, _cancelled, _watch):
        raise error

    worker._dispatch = fail  # type: ignore[method-assign]
    payload = (
        {'task_id': str(uuid5(NAMESPACE_URL, 'mapping-task')), 'graph_scope': 'books-graph'}
        if job_type == 'dataset_generation'
        else {'document_id': 'book-1', 'corpus_id': 'books', 'graph_scope': 'books-graph'}
    )
    job = queue.enqueue(job_type, payload, max_attempts=1)
    assert await worker.run_once() is True
    stored = queue.get(job.job_id)
    return stored, job_response(stored)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('error', 'expected_error'),
    [
        (
            ValueError('provider echoed synthetic-marker at /private/synthetic/model.bin'),
            'Task failed while calling the configured graph or model service',
        ),
        (
            RuntimeError('provider echoed synthetic-marker at /private/synthetic/model.bin'),
            'Task failed while calling the configured graph or model service',
        ),
        (
            KeyError('synthetic-marker'),
            'Task failed while calling the configured graph or model service',
        ),
        (
            HTTPException(
                status_code=502, detail='upstream synthetic-marker /private/synthetic/model.bin'
            ),
            'Task failed while calling the configured graph or model service',
        ),
        (
            HTTPException(status_code=429, detail='synthetic-marker'),
            'The model provider rate-limited the request; wait for the retry delay '
            'or check the provider quota',
        ),
        (
            HTTPException(status_code=401, detail='synthetic-marker'),
            'The model provider rejected the request credentials; verify the model settings',
        ),
        (
            HTTPException(status_code=400, detail='synthetic-marker'),
            'The task request was rejected; verify the job configuration and retry',
        ),
        (
            HTTPStatusError(
                'provider failed',
                request=Request('POST', 'https://provider.invalid/v1'),
                response=Response(503, text='synthetic-marker provider body'),
            ),
            'external provider returned HTTP 503',
        ),
    ],
)
async def test_worker_maps_untrusted_job_errors_to_fixed_public_messages(
    tmp_path, caplog, error, expected_error
):
    queue, repository, worker = _mapping_worker(tmp_path)
    try:
        with caplog.at_level('WARNING'):
            stored, response = await _fail_dispatched_job(worker, queue, error)

        assert stored.status is JobStatus.FAILED
        assert stored.domain_reconciled is True
        assert response.error == expected_error
        assert 'synthetic-marker' not in (response.error or '')
        assert '/private/synthetic' not in caplog.text
        assert 'synthetic-marker' not in caplog.text
        assert 'error_type=' in caplog.text
        assert f'error_type={type(error).__name__}' in caplog.text
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('stored_error', 'expected_code'),
    [
        ('synthetic-marker at /private/synthetic/model.bin', GEN_INTERNAL_FAILED),
        ('job timed out after exceeding its total time limit', GEN_JOB_TIMEOUT),
        (
            'Job authorization is no longer valid; submit a new request',
            'Job authorization is no longer valid; submit a new request',
        ),
    ],
)
async def test_task_failure_reconciliation_projects_stored_error(
    tmp_path, monkeypatch, stored_error, expected_code
):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path, with_evidence=False)
    try:
        claimed = queue.claim_next('crashed-worker')
        assert claimed is not None and claimed.lease_token is not None
        queue.fail(claimed.job_id, claimed.lease_token, stored_error, retryable=False)
        captured: dict[str, object] = {}

        def capture(task_id, **kwargs):
            captured['task_id'] = task_id
            captured.update(kwargs)
            return None

        monkeypatch.setattr(repository, 'reconcile_generation_task', capture)
        worker._sync_failed_job(queue.get(job.job_id))

        expected_error = (
            expected_code
            if expected_code == stored_error
            else make_generation_diagnostic(
                expected_code,
                stage=STAGE_UNKNOWN,
                task_id=str(task.task_id),
            ).public_message()
        )
        assert captured['error'] == expected_error
        assert 'synthetic-marker' not in str(captured['error'])
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('error', 'expected_error'),
    [
        (
            GenerationRequestConflictError(GENERATION_REQUEST_MISMATCH_ERROR),
            GENERATION_REQUEST_MISMATCH_ERROR,
        ),
        (
            GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR),
            GENERATION_REQUEST_UNVERIFIABLE_ERROR,
        ),
        (
            GenerationRequestConflictError(GENERATION_TASK_NOT_READY_ERROR),
            GENERATION_TASK_NOT_READY_ERROR,
        ),
        (
            ProviderConfigInvalidError(PROVIDER_CONFIG_INVALID_ERROR),
            PROVIDER_CONFIG_INVALID_ERROR,
        ),
    ],
)
async def test_worker_keeps_exact_trusted_job_error_messages(tmp_path, error, expected_error):
    queue, repository, worker = _mapping_worker(tmp_path)
    try:
        stored, response = await _fail_dispatched_job(
            worker,
            queue,
            error,
            job_type=(
                'dataset_generation'
                if isinstance(error, GenerationRequestConflictError)
                else 'page_enrichment'
            ),
        )

        assert stored.status is JobStatus.FAILED
        assert response.error == expected_error
    finally:
        repository.close()
        queue.close()


@pytest.mark.asyncio
async def test_worker_continues_after_malformed_queued_row(tmp_path, monkeypatch):
    queue, repository, _, _, _, worker, _ = setup_job(tmp_path, worker_concurrency=1)
    secret = 'worker-poison-secret'
    timestamp = '2000-01-01T00:00:00.000000+00:00'
    queue._connection.execute(
        'INSERT INTO business_jobs '
        '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
        'progress, stage, error, result, domain_reconciled, idempotency_key, resource_key, '
        'lease_owner, lease_token, lease_expires_at, cancellation_requested, available_at, '
        'created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            f'not-a-uuid-{secret}',
            'dataset_generation',
            '{"task_id": "not-a-uuid"}',
            'malformed-hash',
            'queued',
            0,
            1,
            0,
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            0,
            timestamp,
            timestamp,
            timestamp,
        ),
    )
    queue._connection.commit()

    async def initialize(_settings):
        return None

    async def dispatch(_job, _cancelled, _watch):
        return {'ok': True}

    monkeypatch.setattr(worker_module, 'initialize_graphiti', initialize)
    monkeypatch.setattr(worker, '_dispatch', dispatch)

    succeeded = asyncio.Event()

    async def poll():
        while True:
            job_rows = queue._connection.execute(
                "SELECT status FROM business_jobs WHERE job_type = 'dataset_generation'"
            ).fetchall()
            statuses = {row['status'] for row in job_rows}
            if 'succeeded' in statuses:
                succeeded.set()
                return
            await asyncio.sleep(0.05)

    run_task = asyncio.create_task(worker.run_forever())
    poll_task = asyncio.create_task(poll())
    try:
        await asyncio.wait_for(succeeded.wait(), timeout=5)
        worker.request_stop()
        await asyncio.wait_for(run_task, timeout=5)
        await asyncio.wait_for(poll_task, timeout=5)
    finally:
        if not run_task.done():
            run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await run_task
        if not poll_task.done():
            poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await poll_task

    assert not run_task.done() or run_task.cancelled() or run_task.done()
    quarantined = queue._connection.execute(
        'SELECT status, error FROM business_jobs WHERE job_id = ?',
        (f'not-a-uuid-{secret}',),
    ).fetchone()
    assert quarantined['status'] == 'failed'
    assert quarantined['error'] == MALFORMED_JOB_QUARANTINE_ERROR
    queue.close()
    repository.close()
