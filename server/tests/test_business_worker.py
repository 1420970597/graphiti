from __future__ import annotations

import asyncio
import hashlib
from datetime import UTC, datetime, timedelta
from threading import Event
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import EvidenceRef

from graph_service.business import worker as worker_module
from graph_service.business.generation import DatasetSampleRepository, GenerationRequest
from graph_service.business.jobs import JobStatus, LeaseLostError, SQLiteJobQueue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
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
            edges=[SimpleNamespace(uuid='edge-1', fact='Entity A relates to Entity B.', episodes=[episode_id])],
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
            ingest_status='completed',
            chunks=[chunk],
        )


def setup_job(tmp_path, *, with_evidence=True, on_search=None, max_attempts=3):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Synthetic scenario',
            initial_situation={'area': 'simulated-area'},
            forces=[{'unit': 'simulated-unit'}],
            simulated=True,
        )
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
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
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=FakeDocumentStore(),  # type: ignore[arg-type]
        settings=FakeSettings(),
        worker_id='worker-test',
    )
    return queue, repository, samples, task, job, worker, graph


@pytest.mark.asyncio
async def test_worker_completes_generation_and_persists_result(tmp_path, monkeypatch):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    answers = iter(
        ['["What relationship is documented between the entities?"]', 'Evidence reasoning.', 'Training answer.']
    )

    class FakeGenerator:
        async def __call__(self, prompt):
            return next(answers)

    monkeypatch.setattr(worker_module, '_create_graphiti_client', lambda _: graph)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    assert await worker.run_once() is True

    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.domain_reconciled is True
    assert completed.result is not None
    assert completed.result['task_id'] == str(task.task_id)
    completed_task = repository.get_task(task.task_id)
    assert completed_task is not None
    assert completed_task.status is TaskStatus.REVIEW
    assert len(samples.list(task_id=str(task.task_id))) == 1
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_worker_marks_permanent_generation_failure(tmp_path, monkeypatch):
    queue, repository, samples, task, job, worker, graph = setup_job(
        tmp_path, with_evidence=False
    )
    monkeypatch.setattr(worker_module, '_create_graphiti_client', lambda _: graph)

    assert await worker.run_once() is True

    failed = queue.get(job.job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.domain_reconciled is True
    failed_task = repository.get_task(task.task_id)
    assert failed_task is not None
    assert failed_task.status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []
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
    monkeypatch.setattr(worker_module, '_create_graphiti_client', lambda _: graph)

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
        samples.create_many(
            [sample], job_id=str(job.job_id), lease_token=stale.lease_token
        )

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
async def test_worker_preserves_completed_samples_after_late_cancel_request(
    tmp_path, monkeypatch
):
    queue, repository, samples, task, job, worker, graph = setup_job(tmp_path)
    answers = iter(
        ['["What relationship is documented between the entities?"]', 'Evidence reasoning.', 'Training answer.']
    )

    class FakeGenerator:
        async def __call__(self, prompt):
            return next(answers)

    original_create_many = DatasetSampleRepository.create_many

    def persist_then_cancel(sample_repository, generated, **kwargs):
        original_create_many(sample_repository, generated, **kwargs)
        queue.request_cancel(job.job_id)

    monkeypatch.setattr(DatasetSampleRepository, 'create_many', persist_then_cancel)
    monkeypatch.setattr(worker_module, '_create_graphiti_client', lambda _: graph)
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
        ['["What relationship is documented between the entities?"]', 'Evidence reasoning.', 'Training answer.']
    )

    class FakeGenerator:
        async def __call__(self, prompt):
            return next(answers)

    original_create_many = DatasetSampleRepository.create_many

    def cancel_before_persist(sample_repository, generated, **kwargs):
        queue.request_cancel(job.job_id)
        return original_create_many(sample_repository, generated, **kwargs)

    monkeypatch.setattr(DatasetSampleRepository, 'create_many', cancel_before_persist)
    monkeypatch.setattr(worker_module, '_create_graphiti_client', lambda _: graph)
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
