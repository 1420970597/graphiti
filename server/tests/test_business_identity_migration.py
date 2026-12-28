from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest

from graph_service.business.identity import BusinessLoginThrottled, BusinessUserStore


def _create_legacy_login_attempts(
    database_path: Path,
    rows: tuple[tuple[str, int], ...],
    *,
    enforce_positive: bool = True,
) -> None:
    connection = sqlite3.connect(database_path)
    try:
        check = ' CHECK (attempts > 0)' if enforce_positive else ''
        connection.execute(
            'CREATE TABLE business_login_attempts ('
            'bucket_hash TEXT PRIMARY KEY, '
            'window_started_at TEXT NOT NULL, '
            f'attempts INTEGER NOT NULL{check})'
        )
        connection.execute(
            'CREATE INDEX business_login_attempts_window '
            'ON business_login_attempts(window_started_at)'
        )
        now = datetime.now(UTC).isoformat()
        connection.executemany(
            'INSERT INTO business_login_attempts VALUES (?, ?, ?)',
            [(bucket_hash, now, attempts) for bucket_hash, attempts in rows],
        )
        connection.commit()
    finally:
        connection.close()


def test_concurrent_initializers_serialize_clean_database_setup(tmp_path: Path) -> None:
    database_path = tmp_path / 'clean.db'
    worker_count = 8
    barrier = threading.Barrier(worker_count)

    def initialize(_: int) -> int:
        barrier.wait(timeout=10)
        store = BusinessUserStore(
            str(database_path),
            bootstrap_username='bootstrap-admin',
            bootstrap_password='a-strong-bootstrap-password',
        )
        try:
            return len(store.list_users())
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        user_counts = list(executor.map(initialize, range(worker_count)))

    assert user_counts == [1] * worker_count
    connection = sqlite3.connect(database_path)
    try:
        columns = [
            row[1]
            for row in connection.execute('PRAGMA table_info(business_login_attempts)').fetchall()
        ]
        assert columns == [
            'bucket_hash',
            'window_started_at',
            'failed_attempts',
            'pending_attempts',
            'cooldown_until',
        ]
        assert connection.execute('SELECT COUNT(*) FROM business_users').fetchone()[0] == 1
        assert (
            connection.execute('SELECT username FROM business_users').fetchone()[0]
            == 'bootstrap-admin'
        )
    finally:
        connection.close()


def test_concurrent_initializers_preserve_legacy_login_attempts(tmp_path: Path) -> None:
    database_path = tmp_path / 'legacy.db'
    locked_bucket = BusinessUserStore._login_bucket_hash('address-user', '192.0.2.3\0legacy-user')
    other_bucket = BusinessUserStore._login_bucket_hash('address', '192.0.2.4')
    _create_legacy_login_attempts(
        database_path,
        ((locked_bucket, BusinessUserStore._LOGIN_ACCOUNT_SOURCE_LIMIT), (other_bucket, 4)),
    )
    worker_count = 8
    barrier = threading.Barrier(worker_count)

    def initialize(_: int) -> tuple[int, int, int]:
        barrier.wait(timeout=10)
        store = BusinessUserStore(str(database_path))
        try:
            row = store._connection.execute(
                'SELECT COUNT(*), SUM(failed_attempts), SUM(pending_attempts) '
                'FROM business_login_attempts'
            ).fetchone()
            return (row[0], row[1], row[2])
        finally:
            store.close()

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        results = list(executor.map(initialize, range(worker_count)))

    expected = (2, BusinessUserStore._LOGIN_ACCOUNT_SOURCE_LIMIT + 4, 0)
    assert results == [expected] * worker_count

    connection = sqlite3.connect(database_path)
    try:
        assert [
            row[1]
            for row in connection.execute('PRAGMA table_info(business_login_attempts)').fetchall()
        ] == [
            'bucket_hash',
            'window_started_at',
            'failed_attempts',
            'pending_attempts',
            'cooldown_until',
        ]
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        assert 'business_login_attempts_legacy' not in tables
        assert (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'business_login_attempts_window'"
            ).fetchone()
            is not None
        )
        rows = {
            row[0]: (row[1], row[2])
            for row in connection.execute(
                'SELECT bucket_hash, failed_attempts, pending_attempts FROM business_login_attempts'
            ).fetchall()
        }
        assert rows == {
            locked_bucket: (BusinessUserStore._LOGIN_ACCOUNT_SOURCE_LIMIT, 0),
            other_bucket: (4, 0),
        }
    finally:
        connection.close()

    reopened = BusinessUserStore(str(database_path))
    try:
        with pytest.raises(BusinessLoginThrottled):
            reopened.begin_login_attempt('legacy-user', '192.0.2.3')
    finally:
        reopened.close()


def test_failed_legacy_migration_rolls_back_schema_and_attempts(tmp_path: Path) -> None:
    database_path = tmp_path / 'failed-migration.db'
    bucket_hash = BusinessUserStore._login_bucket_hash('address', '192.0.2.5')
    _create_legacy_login_attempts(
        database_path,
        ((bucket_hash, -1),),
        enforce_positive=False,
    )

    with pytest.raises(sqlite3.IntegrityError):
        BusinessUserStore(str(database_path))

    connection = sqlite3.connect(database_path)
    try:
        assert [
            row[1]
            for row in connection.execute('PRAGMA table_info(business_login_attempts)').fetchall()
        ] == ['bucket_hash', 'window_started_at', 'attempts']
        assert connection.execute(
            'SELECT bucket_hash, attempts FROM business_login_attempts'
        ).fetchall() == [(bucket_hash, -1)]
        assert (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'business_login_attempts_legacy'"
            ).fetchone()
            is None
        )
        assert (
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'business_login_attempts_window'"
            ).fetchone()
            is not None
        )
    finally:
        connection.close()
