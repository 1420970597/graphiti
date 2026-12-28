from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import pytest

from graph_service.business import worker as worker_module
from graph_service.business.generation_diagnostics import (
    GEN_INTERNAL_FAILED,
    STAGE_UNKNOWN,
    make_generation_diagnostic,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.job_authorization import (
    JOB_AUTHORIZATION_REVOKED_ERROR,
    LEGACY_JOB_AUTHORIZATION_ERROR,
)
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

ACTOR_PASSWORD = 'synthetic-actor-password'
GRAPH_SCOPE = 'synthetic-graph'
OTHER_GRAPH_SCOPE = 'synthetic-other-graph'
CORPUS_ID = 'synthetic-corpus'
OTHER_CORPUS_ID = 'synthetic-other-corpus'


class FakeSettings:
    openai_api_key = 'ci-placeholder'
    openai_base_url = 'https://llm.invalid/v1'
    model_name = 'synthetic-model'
    business_worker_concurrency = 1
    business_page_enrichment_concurrency = 1


class FakeDocumentStore:
    def reconcile_cancelled_ingestion(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def reconcile_failed_ingestion(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def payload_for(
    job_type: str,
    actor_user_id: str | None,
    *,
    graph_scope: str = GRAPH_SCOPE,
    corpus_id: str = CORPUS_ID,
    corpus_ids: list[str] | None = None,
    all_scopes: bool = False,
) -> dict[str, Any]:
    if job_type == 'dataset_generation':
        return {
            'task_id': str(uuid4()),
            'graph_scope': graph_scope,
            'corpus_ids': [corpus_id] if corpus_ids is None else corpus_ids,
            'all_scopes': all_scopes,
            **({'actor_user_id': actor_user_id} if actor_user_id is not None else {}),
        }
    return {
        'document_id': 'synthetic-document',
        'graph_scope': graph_scope,
        'corpus_id': corpus_id,
        **({'actor_user_id': actor_user_id} if actor_user_id is not None else {}),
    }


def make_worker(
    tmp_path,
    *,
    user_store: BusinessUserStore | None,
) -> tuple[BusinessJobWorker, SQLiteJobQueue, BusinessRepository]:
    database = str(tmp_path / 'business-jobs.db')
    queue = SQLiteJobQueue(database)
    repository = BusinessRepository(database)
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=repository,
        document_store=FakeDocumentStore(),  # type: ignore[arg-type]
        settings=FakeSettings(),
        worker_id='synthetic-authorization-worker',
        user_store=user_store,
    )
    return worker, queue, repository


def create_actor(
    user_store: BusinessUserStore,
    *,
    roles: list[str] | None = None,
    corpus_ids: set[str] | None = None,
    graph_scopes: set[str] | None = None,
) -> dict[str, Any]:
    return user_store.create_user(
        username=f'synthetic-actor-{uuid4().hex[:12]}',
        password=ACTOR_PASSWORD,
        roles=roles or ['data_preparer'],
        corpus_ids={CORPUS_ID} if corpus_ids is None else corpus_ids,
        graph_scopes={GRAPH_SCOPE} if graph_scopes is None else graph_scopes,
    )


def install_dispatch_doubles(worker: BusinessJobWorker) -> list[tuple[str, Any]]:
    calls: list[tuple[str, Any]] = []

    async def fake_generate(job, _cancelled, authorization, _watch):
        calls.append(('dataset_generation', authorization))
        return {'synthetic': True}

    async def fake_ingest(job, _cancelled, _watch):
        calls.append(('document_ingest', None))
        return {'synthetic': True}

    async def fake_enrich(job, _cancelled, _watch):
        calls.append(('page_enrichment', None))
        return {'synthetic': True}

    worker._generate = fake_generate  # type: ignore[method-assign]
    worker._ingest = fake_ingest  # type: ignore[method-assign]
    worker._enrich_pages = fake_enrich  # type: ignore[method-assign]
    return calls


def forbid_dispatch(worker: BusinessJobWorker, monkeypatch) -> None:
    async def forbidden(*_args: Any, **_kwargs: Any):
        raise AssertionError('denied work must not dispatch')

    worker._generate = forbidden  # type: ignore[method-assign]
    worker._ingest = forbidden  # type: ignore[method-assign]
    worker._enrich_pages = forbidden  # type: ignore[method-assign]

    def forbidden_client(*_args: Any, **_kwargs: Any):
        raise AssertionError('denied work must not construct a provider client')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', forbidden_client)


@pytest.fixture
def identity_store(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'business-identity.db'))
    try:
        yield store
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('job_type', ['dataset_generation', 'document_ingest', 'page_enrichment'])
async def test_allowed_work_dispatches_with_current_grants(
    tmp_path, identity_store, monkeypatch, job_type
):
    actor = create_actor(identity_store)
    worker, queue, repository = make_worker(tmp_path, user_store=identity_store)
    calls = install_dispatch_doubles(worker)
    job = queue.enqueue(job_type, payload_for(job_type, actor['user_id']))

    assert await worker.run_once() is True

    completed = queue.get(job.job_id)
    assert completed.status is JobStatus.SUCCEEDED
    assert calls and calls[0][0] == job_type
    if job_type == 'dataset_generation':
        assert calls[0][1].corpus_ids == {CORPUS_ID}
    queue.close()
    repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('job_type', ['dataset_generation', 'document_ingest', 'page_enrichment'])
@pytest.mark.parametrize(
    ('update', 'reason'),
    [
        ({'is_active': False}, 'account_inactive'),
        ({'roles': ['reviewer']}, 'role_revoked'),
        ({'graph_scopes': {OTHER_GRAPH_SCOPE}}, 'graph_scope_revoked'),
        ({'corpus_ids': {OTHER_CORPUS_ID}}, 'corpus_scope_revoked'),
    ],
    ids=['inactive', 'role-revoked', 'graph-revoked', 'corpus-revoked'],
)
async def test_revoked_authorization_cancels_before_any_dispatch(
    tmp_path, identity_store, monkeypatch, job_type, update, reason
):
    actor = create_actor(identity_store)
    worker, queue, repository = make_worker(tmp_path, user_store=identity_store)
    forbid_dispatch(worker, monkeypatch)
    job = queue.enqueue(job_type, payload_for(job_type, actor['user_id']))
    identity_store.update_user(actor['user_id'], update)

    assert await worker.run_once() is True

    cancelled = queue.get(job.job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.error == JOB_AUTHORIZATION_REVOKED_ERROR
    assert cancelled.payload == job.payload
    event = queue.list_events(job.job_id)[-1]
    assert event.event_type == 'authorization_revoked'
    assert event.detail == {'reason': reason}
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_queued_corpus_scope_is_narrowed_but_never_broadened(
    tmp_path, identity_store, monkeypatch
):
    actor = create_actor(identity_store, corpus_ids={CORPUS_ID})
    worker, queue, repository = make_worker(tmp_path, user_store=identity_store)
    calls = install_dispatch_doubles(worker)
    narrowed = queue.enqueue(
        'dataset_generation',
        payload_for(
            'dataset_generation',
            actor['user_id'],
            corpus_ids=[CORPUS_ID, OTHER_CORPUS_ID],
        ),
    )
    all_scope_queued = queue.enqueue(
        'dataset_generation',
        payload_for('dataset_generation', actor['user_id'], all_scopes=True),
    )

    assert await worker.run_once() is True
    assert await worker.run_once() is True

    assert queue.get(narrowed.job_id).status is JobStatus.SUCCEEDED
    assert queue.get(all_scope_queued.job_id).status is JobStatus.SUCCEEDED
    assert [authorization.corpus_ids for _, authorization in calls] == [
        {CORPUS_ID},
        {CORPUS_ID},
    ]

    admin = create_actor(identity_store, roles=['data_admin'], corpus_ids=None, graph_scopes=None)
    explicit = queue.enqueue(
        'dataset_generation',
        payload_for('dataset_generation', admin['user_id'], corpus_ids=[CORPUS_ID]),
    )
    assert await worker.run_once() is True
    assert queue.get(explicit.job_id).status is JobStatus.SUCCEEDED
    assert calls[-1][1].corpus_ids == {CORPUS_ID}
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_retry_rechecks_authorization_before_redispatch(
    tmp_path, identity_store, monkeypatch
):
    actor = create_actor(identity_store)
    worker, queue, repository = make_worker(tmp_path, user_store=identity_store)
    attempts: list[int] = []

    async def fail_once(job, _cancelled, _authorization, _watch):
        attempts.append(job.attempt)
        if len(attempts) == 1:
            raise RuntimeError('synthetic retryable provider failure')
        raise AssertionError('revoked retry must not dispatch')

    worker._generate = fail_once  # type: ignore[method-assign]
    job = queue.enqueue('dataset_generation', payload_for('dataset_generation', actor['user_id']))

    assert await worker.run_once() is True
    retrying = queue.get(job.job_id)
    assert retrying.status is JobStatus.RETRY_WAIT
    assert retrying.attempt == 1

    queue._connection.execute(
        'UPDATE business_jobs SET available_at = ? WHERE job_id = ?',
        (
            (datetime.now(UTC) - timedelta(seconds=1)).isoformat(timespec='microseconds'),
            str(job.job_id),
        ),
    )
    identity_store.update_user(actor['user_id'], {'corpus_ids': {OTHER_CORPUS_ID}})

    assert await worker.run_once() is True

    cancelled = queue.get(job.job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.attempt == 2
    assert attempts == [1]
    queue.close()
    repository.close()


@pytest.mark.asyncio
async def test_legacy_job_without_account_id_is_retired_only_when_identity_is_configured(
    tmp_path, identity_store, monkeypatch
):
    worker, queue, repository = make_worker(tmp_path, user_store=identity_store)
    forbid_dispatch(worker, monkeypatch)
    legacy = queue.enqueue('document_ingest', payload_for('document_ingest', None))

    assert await worker.run_once() is True

    cancelled = queue.get(legacy.job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.error == LEGACY_JOB_AUTHORIZATION_ERROR
    assert queue.list_events(legacy.job_id)[-1].detail == {'reason': 'missing_actor_identity'}

    fixture_worker, fixture_queue, fixture_repository = make_worker(tmp_path, user_store=None)
    fixture_calls = install_dispatch_doubles(fixture_worker)
    fixture = fixture_queue.enqueue('document_ingest', payload_for('document_ingest', None))
    assert await fixture_worker.run_once() is True
    assert fixture_queue.get(fixture.job_id).status is JobStatus.SUCCEEDED
    assert [call[0] for call in fixture_calls] == ['document_ingest']

    unknown_actor = fixture_queue.enqueue(
        'document_ingest', payload_for('document_ingest', 'unresolvable-user-id')
    )
    assert await fixture_worker.run_once() is True
    denied = fixture_queue.get(unknown_actor.job_id)
    assert denied.status is JobStatus.CANCELLED
    assert denied.error == JOB_AUTHORIZATION_REVOKED_ERROR
    assert fixture_queue.list_events(unknown_actor.job_id)[-1].detail == {
        'reason': 'identity_unavailable'
    }

    queue.close()
    repository.close()
    fixture_queue.close()
    fixture_repository.close()


def test_actor_identity_is_not_part_of_request_identity_or_replay(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'identity-compatibility.db'))
    identity = {
        'document_id': 'synthetic-document',
        'graph_scope': GRAPH_SCOPE,
        'corpus_id': CORPUS_ID,
        'page_numbers': [1, 2],
        'model_id': 'synthetic-model',
        'base_url': 'https://llm.invalid/v1',
    }
    first = queue.enqueue(
        'page_enrichment',
        dict(identity),
        idempotency_key='synthetic-idempotency-key',
        request_identity_payload=identity,
    )

    replay = queue.enqueue(
        'page_enrichment',
        {**identity, 'actor_user_id': 'synthetic-stable-user-id'},
        idempotency_key='synthetic-idempotency-key',
        request_identity_payload=identity,
    )

    assert replay.job_id == first.job_id
    assert replay.request_hash == first.request_hash
    assert replay.payload == first.payload
    assert 'actor_user_id' not in replay.payload
    expected_hash = hashlib.sha256(
        f'page_enrichment\n{json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}'.encode()
    ).hexdigest()
    assert first.request_hash == expected_hash
    queue.close()


def test_cancel_revoked_authorization_keeps_history_and_requires_lease(tmp_path):
    queue = SQLiteJobQueue(str(tmp_path / 'authorization-cancel.db'))
    job = queue.enqueue('document_ingest', payload_for('document_ingest', None))
    claimed = queue.claim_next('synthetic-lease-worker')
    assert claimed is not None and claimed.lease_token is not None

    with pytest.raises(LeaseLostError):
        queue.cancel_revoked_authorization(
            job.job_id,
            'not-the-lease-token',
            error=JOB_AUTHORIZATION_REVOKED_ERROR,
            reason='account_inactive',
        )

    cancelled = queue.cancel_revoked_authorization(
        job.job_id,
        claimed.lease_token,
        error=JOB_AUTHORIZATION_REVOKED_ERROR,
        reason='account_inactive',
    )

    assert cancelled.status is JobStatus.CANCELLED
    assert cancelled.error == JOB_AUTHORIZATION_REVOKED_ERROR
    assert cancelled.payload == job.payload
    events = queue.list_events(job.job_id)
    assert [event.event_type for event in events] == [
        'enqueued',
        'claimed',
        'authorization_revoked',
    ]
    assert events[-1].detail == {'reason': 'account_inactive'}
    queue.close()


def create_task(repository: BusinessRepository) -> Any:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Synthetic authorization scenario',
            initial_situation={'area': 'synthetic-area'},
            forces=[{'unit': 'synthetic-unit'}],
        )
    )
    repository.submit_template_for_review(template.template_id, 1, actor='synthetic-admin')
    repository.review_template(template.template_id, 1, approved=True, actor='synthetic-reviewer')
    repository.set_template_status(
        template.template_id, 1, TemplateStatus.PUBLISHED, actor='synthetic-admin'
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope=GRAPH_SCOPE,
        )
    )
    return repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope=GRAPH_SCOPE,
        )
    )


def test_terminal_reconciliation_does_not_overwrite_newer_job_or_committed_output(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    resource_key = f'dataset-generation:{task.task_id}'
    old_job = queue.enqueue(
        'dataset_generation',
        {'task_id': str(task.task_id), 'graph_scope': GRAPH_SCOPE},
        resource_key=resource_key,
    )
    queue.request_cancel(old_job.job_id)
    old_job = queue.get(old_job.job_id)
    newer_job = queue.enqueue(
        'dataset_generation',
        {'task_id': str(task.task_id), 'graph_scope': GRAPH_SCOPE},
        resource_key=resource_key,
    )
    repository.update_task(task.task_id, TaskStatus.QUESTION_GENERATION, 10)

    worker._record_cancellation(old_job)
    worker._sync_task_failure(
        old_job, newer_job.model_copy(update={'status': JobStatus.RETRY_WAIT})
    )

    current = repository.get_task(task.task_id)
    assert current is not None
    assert current.status is TaskStatus.QUESTION_GENERATION

    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    worker._record_cancellation(old_job)
    committed = repository.get_task(task.task_id)
    assert committed is not None
    assert committed.status is TaskStatus.REVIEW
    queue.close()
    repository.close()


def test_terminal_reconciliation_updates_task_owned_by_the_job(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    job = queue.enqueue(
        'dataset_generation',
        {'task_id': str(task.task_id), 'graph_scope': GRAPH_SCOPE},
        resource_key=f'dataset-generation:{task.task_id}',
    )

    worker._record_cancellation(job.model_copy(update={'error': 'fixed synthetic reason'}))

    cancelled = repository.get_task(task.task_id)
    assert cancelled is not None
    assert cancelled.status is TaskStatus.CANCELLED
    assert cancelled.error == 'Cancelled by user'
    assert queue.list_events(job.job_id)[0].event_type == 'enqueued'
    queue.close()
    repository.close()


def _enqueue_generation(queue: SQLiteJobQueue, task: Any) -> Any:
    return queue.enqueue(
        'dataset_generation',
        {'task_id': str(task.task_id), 'graph_scope': GRAPH_SCOPE},
        resource_key=f'dataset-generation:{task.task_id}',
    )


def test_terminal_reconciliation_settles_explicitly_cancelled_job(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    job = _enqueue_generation(queue, task)
    # The cancel route turns a queued job terminal through request_cancel.
    assert queue.request_cancel(job.job_id).status is JobStatus.CANCELLED

    worker._reconcile_terminal_jobs()

    synced = repository.get_task(task.task_id)
    assert synced is not None
    assert synced.status is TaskStatus.CANCELLED
    assert synced.error == 'Cancelled by user'
    assert queue.get(job.job_id).domain_reconciled is True
    queue.close()
    repository.close()


def test_obsolete_generation_job_is_settled_without_touching_task(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    old_job = _enqueue_generation(queue, task)
    queue.request_cancel(old_job.job_id)
    _enqueue_generation(queue, task)
    repository.update_task(task.task_id, TaskStatus.QUESTION_GENERATION, 10)

    worker._reconcile_terminal_jobs()

    assert queue.get(old_job.job_id).domain_reconciled is True
    current = repository.get_task(task.task_id)
    assert current is not None
    assert current.status is TaskStatus.QUESTION_GENERATION
    assert current.progress == 10
    queue.close()
    repository.close()


def test_terminal_reconciliation_requeues_task_for_retry_wait(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    job = _enqueue_generation(queue, task)
    claimed = queue.claim_next('synthetic-retry-worker')
    assert claimed is not None and claimed.job_id == job.job_id
    assert claimed.lease_token is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 55)
    retry_wait = queue.fail(claimed.job_id, claimed.lease_token, 'synthetic retryable failure')
    assert retry_wait.status is JobStatus.RETRY_WAIT

    worker._sync_task_failure(claimed, retry_wait)

    requeued = repository.get_task(task.task_id)
    assert requeued is not None
    assert requeued.status is TaskStatus.QUEUED
    assert requeued.progress == 0
    queue.close()
    repository.close()


def test_retry_wait_sync_does_not_reset_progress_of_a_newer_attempt(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    job = _enqueue_generation(queue, task)
    first_attempt = queue.claim_next('synthetic-retry-worker')
    assert first_attempt is not None and first_attempt.attempt == 1
    assert first_attempt.lease_token is not None
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 55)
    retry_wait = queue.fail(
        first_attempt.job_id, first_attempt.lease_token, 'synthetic retryable failure'
    )
    assert retry_wait.status is JobStatus.RETRY_WAIT
    queue._connection.execute(
        'UPDATE business_jobs SET available_at = ? WHERE job_id = ?',
        (
            (datetime.now(UTC) - timedelta(seconds=1)).isoformat(timespec='microseconds'),
            str(job.job_id),
        ),
    )
    second_attempt = queue.claim_next('synthetic-retry-worker')
    assert second_attempt is not None
    assert second_attempt.attempt == 2
    assert second_attempt.status is JobStatus.RUNNING
    repository.update_task(task.task_id, TaskStatus.QUESTION_GENERATION, 80)

    worker._sync_task_failure(first_attempt, retry_wait)

    current = repository.get_task(task.task_id)
    assert current is not None
    assert current.status is TaskStatus.QUESTION_GENERATION
    assert current.progress == 80
    queue.close()
    repository.close()


def test_terminal_reconciliation_fails_task_with_redacted_error(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    job = _enqueue_generation(queue, task)
    repository.update_task(task.task_id, TaskStatus.THINK_GENERATION, 35)

    worker._sync_task_failure(
        job,
        job.model_copy(
            update={'status': JobStatus.FAILED, 'error': 'provider rejected ci-placeholder'}
        ),
    )

    failed = repository.get_task(task.task_id)
    assert failed is not None
    assert failed.status is TaskStatus.FAILED
    assert failed.progress == 35
    assert (
        failed.error
        == make_generation_diagnostic(
            GEN_INTERNAL_FAILED,
            stage=STAGE_UNKNOWN,
            task_id=str(task.task_id),
        ).public_message()
    )
    assert 'ci-placeholder' not in failed.error
    queue.close()
    repository.close()


@pytest.mark.parametrize('committed', [TaskStatus.REVIEW, TaskStatus.COMPLETED])
def test_terminal_reconciliation_preserves_committed_output_on_failure(tmp_path, committed):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    job = _enqueue_generation(queue, task)
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    if committed is TaskStatus.COMPLETED:
        repository.update_task(task.task_id, TaskStatus.COMPLETED, 100)

    worker._sync_task_failure(
        job, job.model_copy(update={'status': JobStatus.FAILED, 'error': 'synthetic failure'})
    )
    worker._record_cancellation(job.model_copy(update={'error': 'synthetic cancellation'}))

    current = repository.get_task(task.task_id)
    assert current is not None
    assert current.status is committed
    queue.close()
    repository.close()


def test_terminal_reconciliation_race_preserves_concurrently_committed_output(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    cancelled = queue.request_cancel(_enqueue_generation(queue, task).job_id)
    assert cancelled.status is JobStatus.CANCELLED
    database = str(tmp_path / 'business-jobs.db')

    lock_held = threading.Event()
    release = threading.Event()
    writer_errors: list[BaseException] = []
    reconcile_errors: list[BaseException] = []

    def commit_review_while_reconciling() -> None:
        connection = sqlite3.connect(database)
        try:
            connection.execute('BEGIN IMMEDIATE')
            connection.execute(
                "UPDATE dataset_tasks SET status = 'review', progress = 90 WHERE task_id = ?",
                (str(task.task_id),),
            )
            lock_held.set()
            if not release.wait(timeout=30):
                raise TimeoutError('reconciliation did not reach its write')
            connection.commit()
        except BaseException as error:  # noqa: BLE001 - re-raised in the test thread
            writer_errors.append(error)
        finally:
            connection.close()

    def reconcile() -> None:
        try:
            worker._record_cancellation(cancelled)
        except BaseException as error:  # noqa: BLE001 - re-raised in the test thread
            reconcile_errors.append(error)

    writer = threading.Thread(target=commit_review_while_reconciling)
    writer.start()
    assert lock_held.wait(timeout=30)
    reconciler = threading.Thread(target=reconcile)
    reconciler.start()
    # Give the reconciliation time to check state and block on the held write lock.
    time.sleep(0.5)
    release.set()
    reconciler.join(timeout=30)
    writer.join(timeout=30)

    assert not writer_errors
    assert not reconcile_errors
    assert not reconciler.is_alive()
    current = repository.get_task(task.task_id)
    assert current is not None
    assert current.status is TaskStatus.REVIEW
    assert current.progress == 90
    queue.close()
    repository.close()


def test_transient_database_failure_defers_terminal_reconciliation(tmp_path):
    worker, queue, repository = make_worker(tmp_path, user_store=None)
    task = create_task(repository)
    job = _enqueue_generation(queue, task)
    assert queue.request_cancel(job.job_id).status is JobStatus.CANCELLED

    blocker = sqlite3.connect(repository.database_path)
    repository._connection.execute('PRAGMA busy_timeout = 0')
    try:
        blocker.execute('BEGIN IMMEDIATE')
        worker._reconcile_terminal_jobs()
    finally:
        blocker.rollback()
        blocker.close()

    pending = queue.get(job.job_id)
    assert pending.domain_reconciled is False
    current = repository.get_task(task.task_id)
    assert current is not None
    assert current.status is TaskStatus.QUEUED

    worker._reconcile_terminal_jobs()

    assert queue.get(job.job_id).domain_reconciled is True
    settled = repository.get_task(task.task_id)
    assert settled is not None
    assert settled.status is TaskStatus.CANCELLED
    queue.close()
    repository.close()
