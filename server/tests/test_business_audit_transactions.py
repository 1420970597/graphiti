from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from graph_service.business.repository import BusinessRepository


def _assert_hash_chain(repository: BusinessRepository) -> list[sqlite3.Row]:
    rows = repository._connection.execute('SELECT * FROM audit_events ORDER BY event_id').fetchall()
    previous_hash = ''
    for row in rows:
        assert row['previous_hash'] == previous_hash
        event = {
            'actor': row['actor'],
            'action': row['action'],
            'object_ref': row['object_ref'],
            'method': row['method'],
            'status_code': row['status_code'],
            'created_at': row['created_at'],
            'previous_hash': row['previous_hash'],
            'details': json.loads(row['details_json']),
        }
        expected_hash = hashlib.sha256(
            json.dumps(event, sort_keys=True, separators=(',', ':')).encode()
        ).hexdigest()
        assert row['event_hash'] == expected_hash
        previous_hash = row['event_hash']
    return rows


def _append_identical_export_events(
    repository: BusinessRepository,
    barrier: threading.Barrier,
    count: int,
) -> None:
    barrier.wait(timeout=15)
    for _ in range(count):
        repository.record_audit(
            actor='operator',
            action='dataset_export_created',
            object_ref='same-export',
            method='POST',
            status_code=200,
            details={'reason': 'repeated'},
        )


def test_record_audit_serializes_concurrent_sqlite_connections(tmp_path) -> None:
    database_path = str(tmp_path / 'business-audit-connections.db')
    repositories = [BusinessRepository(database_path) for _ in range(4)]
    count_per_thread = 8
    try:
        barrier = threading.Barrier(len(repositories))
        with ThreadPoolExecutor(max_workers=len(repositories)) as executor:
            futures = [
                executor.submit(
                    _append_identical_export_events, repository, barrier, count_per_thread
                )
                for repository in repositories
            ]
            for future in futures:
                future.result(timeout=30)

        rows = _assert_hash_chain(repositories[0])
        assert len(rows) == len(repositories) * count_per_thread
        assert {row['action'] for row in rows} == {'dataset_export_created'}
        assert all(row['method'] == 'POST' for row in rows)
    finally:
        for repository in repositories:
            repository.close()


def test_record_audit_serializes_same_repository_threads(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business-audit-threads.db'))
    worker_count = 6
    count_per_thread = 10
    try:
        barrier = threading.Barrier(worker_count)
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(
                    _append_identical_export_events, repository, barrier, count_per_thread
                )
                for _ in range(worker_count)
            ]
            for future in futures:
                future.result(timeout=30)

        rows = _assert_hash_chain(repository)
        assert len(rows) == worker_count * count_per_thread
        assert {row['action'] for row in rows} == {'dataset_export_created'}
        assert all(row['method'] == 'POST' for row in rows)
    finally:
        repository.close()


def test_record_audit_standalone_rolls_back_own_transaction_on_failure(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business-audit-rollback.db'))
    try:
        repository.record_audit(
            actor='operator',
            action='dataset_export_created',
            object_ref='export-1',
            method='POST',
            status_code=200,
            details={'reason': 'repeated'},
        )
        assert repository._connection.in_transaction is False
        before = [
            tuple(row)
            for row in repository._connection.execute(
                'SELECT event_id, event_hash FROM audit_events ORDER BY event_id'
            ).fetchall()
        ]
        repository._connection.execute(
            """
            CREATE TRIGGER reject_failed_audit
            BEFORE INSERT ON audit_events
            WHEN NEW.action = 'reject_me'
            BEGIN
                SELECT RAISE(ABORT, 'injected audit failure');
            END
            """
        )

        with pytest.raises(sqlite3.IntegrityError, match='injected audit failure'):
            repository.record_audit(
                actor='operator',
                action='reject_me',
                object_ref='export-1',
                method='POST',
                status_code=500,
            )

        assert repository._connection.in_transaction is False
        after_failure = [
            tuple(row)
            for row in repository._connection.execute(
                'SELECT event_id, event_hash FROM audit_events ORDER BY event_id'
            ).fetchall()
        ]
        assert after_failure == before

        repository._connection.execute('DROP TRIGGER reject_failed_audit')
        repository.record_audit(
            actor='operator',
            action='dataset_export_created',
            object_ref='export-1',
            method='POST',
            status_code=200,
            details={'reason': 'repeated'},
        )
        rows = _assert_hash_chain(repository)
        assert len(rows) == 2
        assert rows[1]['action'] == 'dataset_export_created'
        assert rows[1]['previous_hash'] == rows[0]['event_hash']
    finally:
        repository.close()


def test_record_audit_commit_false_joins_caller_transaction_without_committing(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business-audit-caller-commit.db'))
    connection = repository._connection
    try:
        repository.record_audit(
            actor='operator',
            action='baseline',
            object_ref='baseline',
            method='POST',
            status_code=200,
        )
        baseline_hash = connection.execute(
            'SELECT event_hash FROM audit_events ORDER BY event_id DESC LIMIT 1'
        ).fetchone()['event_hash']

        connection.execute('BEGIN IMMEDIATE')
        try:
            for _ in range(2):
                repository.record_audit(
                    actor='operator',
                    action='dataset_export_revoked',
                    object_ref='same-export',
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={'reason': 'repeated'},
                )
            assert connection.in_transaction is True
            assert connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 3
        finally:
            if connection.in_transaction:
                connection.rollback()

        assert connection.in_transaction is False
        remaining = connection.execute(
            'SELECT event_id, event_hash FROM audit_events ORDER BY event_id'
        ).fetchall()
        assert len(remaining) == 1
        assert remaining[0]['event_hash'] == baseline_hash

        connection.execute('BEGIN IMMEDIATE')
        try:
            for _ in range(2):
                repository.record_audit(
                    actor='operator',
                    action='dataset_export_revoked',
                    object_ref='same-export',
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={'reason': 'repeated'},
                )
            assert connection.in_transaction is True
            connection.commit()
        except BaseException:
            if connection.in_transaction:
                connection.rollback()
            raise

        assert connection.in_transaction is False
        rows = _assert_hash_chain(repository)
        assert [row['action'] for row in rows] == [
            'baseline',
            'dataset_export_revoked',
            'dataset_export_revoked',
        ]
    finally:
        repository.close()


def test_record_audit_commit_false_failure_does_not_roll_back_caller_transaction(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business-audit-caller-failure.db'))
    connection = repository._connection
    try:
        connection.execute(
            """
            CREATE TRIGGER reject_failed_audit
            BEFORE INSERT ON audit_events
            WHEN NEW.action = 'reject_me'
            BEGIN
                SELECT RAISE(ABORT, 'injected audit failure');
            END
            """
        )
        connection.execute('BEGIN IMMEDIATE')
        try:
            repository.record_audit(
                actor='operator',
                action='caller_event',
                object_ref='caller-object',
                method='POST',
                status_code=200,
                commit=False,
            )
            with pytest.raises(sqlite3.IntegrityError, match='injected audit failure'):
                repository.record_audit(
                    actor='operator',
                    action='reject_me',
                    object_ref='caller-object',
                    method='POST',
                    status_code=500,
                    commit=False,
                )
            assert connection.in_transaction is True
            assert connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 1
            connection.rollback()
        finally:
            if connection.in_transaction:
                connection.rollback()

        assert connection.in_transaction is False
        assert connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 0
    finally:
        repository.close()


def _sampling_request(
    *, method: str = 'GET', path: str = '/api/v1/documents/formats', status: int = 200
):
    from types import SimpleNamespace

    return (
        SimpleNamespace(method=method, url=SimpleNamespace(path=path)),
        SimpleNamespace(status_code=status),
    )


def _set_sampling_rate(monkeypatch, rate: float) -> None:
    from types import SimpleNamespace

    import graph_service.business_app as business_app_module

    monkeypatch.setattr(
        business_app_module,
        'get_settings',
        lambda: SimpleNamespace(business_audit_read_sample_rate=rate),
    )


def test_read_audit_sampling_defaults_to_full_audit() -> None:
    import graph_service.business_app as business_app_module

    request, response = _sampling_request()
    assert business_app_module._skip_sampled_read_audit(request, response) is False


def test_read_audit_sampling_is_limited_to_the_exact_metadata_allowlist(monkeypatch) -> None:
    import graph_service.business_app as business_app_module

    assert (
        frozenset({'/api/v1/documents/formats'}) == business_app_module._SAMPLEABLE_READ_AUDIT_PATHS
    )
    _set_sampling_rate(monkeypatch, 0.0)

    assert business_app_module._skip_sampled_read_audit(*_sampling_request()) is True
    # Everything outside the exact allowlist keeps its unconditional audit.
    assert (
        business_app_module._skip_sampled_read_audit(*_sampling_request(path='/api/v1/me')) is False
    )
    assert (
        business_app_module._skip_sampled_read_audit(*_sampling_request(path='/api/v1/documents'))
        is False
    )
    assert business_app_module._skip_sampled_read_audit(*_sampling_request(method='POST')) is False
    # Failed reads are never sampled.
    assert business_app_module._skip_sampled_read_audit(*_sampling_request(status=404)) is False
    assert business_app_module._skip_sampled_read_audit(*_sampling_request(status=500)) is False


def test_read_audit_sampling_falls_back_to_full_audit_on_settings_error(
    monkeypatch,
) -> None:
    import graph_service.business_app as business_app_module

    def broken_settings():
        raise RuntimeError('synthetic settings failure')

    monkeypatch.setattr(business_app_module, 'get_settings', broken_settings)
    request, response = _sampling_request()
    assert business_app_module._skip_sampled_read_audit(request, response) is False


def test_settings_default_keeps_full_read_audit() -> None:
    from graph_service.config import Settings

    assert Settings.model_fields['business_audit_read_sample_rate'].default == 1.0
