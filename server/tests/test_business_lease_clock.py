from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from business_core.documents import PageContent

from graph_service.business import document_store as document_store_module
from graph_service.business import jobs as jobs_module
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.jobs import Job, JobStatus, LeaseLostError, SQLiteJobQueue

START = datetime(2100, 1, 1, tzinfo=UTC)
BEFORE_LOCK_WAIT = START + timedelta(seconds=30)
AFTER_LEASE_EXPIRY = START + timedelta(seconds=61)


def _running_job(queue: SQLiteJobQueue, *, max_attempts: int = 3) -> tuple[Job, str]:
    enqueued = queue.enqueue(
        'document_ingest',
        {'document_id': 'document-1'},
        max_attempts=max_attempts,
        now=START,
    )
    claimed = queue.claim_next('worker-1', lease_seconds=60, now=START)
    assert claimed is not None
    assert claimed.job_id == enqueued.job_id
    assert claimed.lease_token is not None
    return claimed, claimed.lease_token


def _advance_clock_at_begin_immediate(
    connection: sqlite3.Connection,
    *,
    database: str,
    clock: dict[str, datetime],
    advanced_to: datetime,
) -> list[bool]:
    triggered = [False]

    def trace(statement: str) -> None:
        if triggered[0] or statement.strip().upper() != 'BEGIN IMMEDIATE':
            return
        triggered[0] = True
        # Hold the real database write lock through a second connection while time
        # advances, mirroring SQLite lock contention between pre-lock and post-lock reads.
        blocker = sqlite3.connect(database, timeout=5.0, isolation_level=None)
        try:
            blocker.execute('BEGIN IMMEDIATE')
            clock['now'] = advanced_to
            blocker.execute('COMMIT')
        finally:
            blocker.close()

    connection.set_trace_callback(trace)
    return triggered


def _save_two_page_document(store: DocumentStore) -> StoredDocument:
    document = StoredDocument(
        document_id='document-1',
        corpus_id='books',
        group_id='books-graph',
        storage_key='documents/document-1.pdf',
        file_name='document-1.pdf',
        file_sha256=hashlib.sha256(b'document-1').hexdigest(),
        parser_version='parser-v1',
        page_count=2,
        pages=[
            PageContent(document_id='document-1', page_number=1, text='Page one.'),
            PageContent(document_id='document-1', page_number=2, text='Page two.'),
        ],
        chunks=[],
    )
    saved, created = store.save(document)
    assert created is True
    return saved


class _MutableDatetime:
    clock: dict[str, datetime]

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        value = cls.clock['now']
        return value if tz is not None else value.astimezone()


def test_claim_next_reads_clock_after_acquiring_write_lock(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    try:
        claimed, original_token = _running_job(queue)
        clock = {'now': BEFORE_LOCK_WAIT}
        monkeypatch.setattr(jobs_module, '_utc_now', lambda: clock['now'])
        triggered = _advance_clock_at_begin_immediate(
            queue._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        recovered = queue.claim_next('worker-2', lease_seconds=60)

        assert triggered == [True]
        assert recovered is not None
        assert recovered.job_id == claimed.job_id
        assert recovered.lease_owner == 'worker-2'
        assert recovered.lease_token != original_token
        assert recovered.attempt == 2
        assert [event.event_type for event in queue.list_events(claimed.job_id)] == [
            'enqueued',
            'claimed',
            'lease_reclaimed',
        ]
    finally:
        queue.close()


def test_renew_lease_rejects_expired_lease_after_lock_wait(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    try:
        claimed, token = _running_job(queue)
        clock = {'now': BEFORE_LOCK_WAIT}
        monkeypatch.setattr(jobs_module, '_utc_now', lambda: clock['now'])
        triggered = _advance_clock_at_begin_immediate(
            queue._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        with pytest.raises(LeaseLostError):
            queue.renew_lease(claimed.job_id, token, lease_seconds=60)

        assert triggered == [True]
        current = queue.get(claimed.job_id)
        assert current.status is JobStatus.RUNNING
        assert current.lease_token == token
        assert current.lease_expires_at == START + timedelta(seconds=60)
        assert current.updated_at == START
    finally:
        queue.close()


def test_update_progress_rejects_expired_lease_after_lock_wait(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    try:
        claimed, token = _running_job(queue)
        clock = {'now': BEFORE_LOCK_WAIT}
        monkeypatch.setattr(jobs_module, '_utc_now', lambda: clock['now'])
        triggered = _advance_clock_at_begin_immediate(
            queue._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        with pytest.raises(LeaseLostError):
            queue.update_progress(claimed.job_id, token, stage='extract', progress=25)

        assert triggered == [True]
        current = queue.get(claimed.job_id)
        assert current.status is JobStatus.RUNNING
        assert current.stage is None
        assert current.progress == 0
        assert current.updated_at == START
    finally:
        queue.close()


def test_check_cancelled_does_not_close_expired_lease_after_lock_wait(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    try:
        claimed, token = _running_job(queue)
        requested = queue.request_cancel(claimed.job_id, now=START)
        assert requested.cancellation_requested is True
        clock = {'now': BEFORE_LOCK_WAIT}
        monkeypatch.setattr(jobs_module, '_utc_now', lambda: clock['now'])
        triggered = _advance_clock_at_begin_immediate(
            queue._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        with pytest.raises(LeaseLostError):
            queue.check_cancelled(claimed.job_id, token)

        assert triggered == [True]
        current = queue.get(claimed.job_id)
        assert current.status is JobStatus.RUNNING
        assert current.cancellation_requested is True
        assert [event.event_type for event in queue.list_events(claimed.job_id)] == [
            'enqueued',
            'claimed',
            'cancellation_requested',
        ]
    finally:
        queue.close()


def test_complete_rejects_expired_lease_after_lock_wait(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    try:
        claimed, token = _running_job(queue)
        clock = {'now': BEFORE_LOCK_WAIT}
        monkeypatch.setattr(jobs_module, '_utc_now', lambda: clock['now'])
        triggered = _advance_clock_at_begin_immediate(
            queue._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        with pytest.raises(LeaseLostError):
            queue.complete(claimed.job_id, token, result={'worker': 'stale'})

        assert triggered == [True]
        current = queue.get(claimed.job_id)
        assert current.status is JobStatus.RUNNING
        assert current.result is None
        assert current.lease_token == token
        assert [event.event_type for event in queue.list_events(claimed.job_id)] == [
            'enqueued',
            'claimed',
        ]
    finally:
        queue.close()


def test_fail_rejects_expired_lease_after_lock_wait(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    try:
        claimed, token = _running_job(queue)
        clock = {'now': BEFORE_LOCK_WAIT}
        monkeypatch.setattr(jobs_module, '_utc_now', lambda: clock['now'])
        triggered = _advance_clock_at_begin_immediate(
            queue._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        with pytest.raises(LeaseLostError):
            queue.fail(claimed.job_id, token, 'worker failed', retry_delay_seconds=5)

        assert triggered == [True]
        current = queue.get(claimed.job_id)
        assert current.status is JobStatus.RUNNING
        assert current.error is None
        assert current.available_at == START
        assert current.lease_token == token
        assert [event.event_type for event in queue.list_events(claimed.job_id)] == [
            'enqueued',
            'claimed',
        ]
    finally:
        queue.close()


def test_explicit_now_does_not_read_system_clock(tmp_path, monkeypatch):
    queue = SQLiteJobQueue(str(tmp_path / 'business.db'))

    def unexpected_clock() -> datetime:
        raise AssertionError('explicit now must not read the system clock')

    monkeypatch.setattr(jobs_module, '_utc_now', unexpected_clock)
    try:
        enqueued = queue.enqueue('document_ingest', {'document_id': 'document-1'}, now=START)
        claimed = queue.claim_next('worker-1', lease_seconds=60, now=START)
        assert claimed is not None
        assert claimed.job_id == enqueued.job_id
        assert claimed.lease_token is not None
        token = claimed.lease_token

        renewed = queue.renew_lease(
            claimed.job_id, token, lease_seconds=30, now=START + timedelta(seconds=5)
        )
        assert renewed.lease_expires_at == START + timedelta(seconds=35)

        progress = queue.update_progress(
            claimed.job_id,
            token,
            stage='extract',
            progress=25,
            now=START + timedelta(seconds=6),
        )
        assert progress.progress == 25
        assert progress.updated_at == START + timedelta(seconds=6)

        retrying = queue.fail(
            claimed.job_id,
            token,
            'retry later',
            retry_delay_seconds=10,
            now=START + timedelta(seconds=7),
        )
        assert retrying.status is JobStatus.RETRY_WAIT
        assert retrying.available_at == START + timedelta(seconds=17)

        second = queue.enqueue('document_ingest', {'document_id': 'document-2'}, now=START)
        second_claimed = queue.claim_next('worker-1', lease_seconds=60, now=START)
        assert second_claimed is not None
        assert second_claimed.job_id == second.job_id
        assert second_claimed.lease_token is not None
        completed = queue.complete(
            second_claimed.job_id,
            second_claimed.lease_token,
            result={'ok': True},
            now=START + timedelta(seconds=8),
        )
        assert completed.status is JobStatus.SUCCEEDED
        assert completed.result == {'ok': True}
        assert completed.updated_at == START + timedelta(seconds=8)

        third = queue.enqueue('document_ingest', {'document_id': 'document-3'}, now=START)
        cancelled = queue.request_cancel(third.job_id, now=START + timedelta(seconds=9))
        assert cancelled.status is JobStatus.CANCELLED
        assert cancelled.updated_at == START + timedelta(seconds=9)
    finally:
        queue.close()


def test_update_page_rejects_expired_lease_after_lock_wait(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    store = DocumentStore(database, str(tmp_path / 'documents'))
    try:
        saved = _save_two_page_document(store)
        claimed, token = _running_job(queue)
        expected_page = saved.pages[0]
        enriched_page = expected_page.model_copy(update={'text': 'Enriched page one.'})
        clock = {'now': BEFORE_LOCK_WAIT}
        _MutableDatetime.clock = clock
        monkeypatch.setattr(document_store_module, 'datetime', _MutableDatetime)
        triggered = _advance_clock_at_begin_immediate(
            store._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        with pytest.raises(LeaseLostError):
            store.update_page(
                document_id='document-1',
                expected_page=expected_page,
                page=enriched_page,
                job_id=str(claimed.job_id),
                lease_token=token,
            )

        assert triggered == [True]
        persisted = store.get('document-1')
        assert persisted is not None
        assert persisted.pages[0].text == 'Page one.'
    finally:
        store.close()
        queue.close()


def test_update_pages_for_job_rejects_expired_lease_after_lock_wait(tmp_path, monkeypatch):
    database = str(tmp_path / 'business.db')
    queue = SQLiteJobQueue(database)
    store = DocumentStore(database, str(tmp_path / 'documents'))
    try:
        saved = _save_two_page_document(store)
        claimed, token = _running_job(queue)
        updates = [
            (
                page,
                page.model_copy(update={'text': f'Enriched page {page.page_number}.'}),
            )
            for page in saved.pages
        ]
        clock = {'now': BEFORE_LOCK_WAIT}
        _MutableDatetime.clock = clock
        monkeypatch.setattr(document_store_module, 'datetime', _MutableDatetime)
        triggered = _advance_clock_at_begin_immediate(
            store._connection,
            database=database,
            clock=clock,
            advanced_to=AFTER_LEASE_EXPIRY,
        )

        with pytest.raises(LeaseLostError):
            store.update_pages_for_job(
                document_id='document-1',
                updates=updates,
                job_id=str(claimed.job_id),
                lease_token=token,
            )

        assert triggered == [True]
        persisted = store.get('document-1')
        assert persisted is not None
        assert [page.text for page in persisted.pages] == ['Page one.', 'Page two.']
    finally:
        store.close()
        queue.close()
