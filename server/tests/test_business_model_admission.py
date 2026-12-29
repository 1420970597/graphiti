from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from graph_service.business.model_admission import (
    MODEL_CALL_ACTOR_LIMIT_DETAIL,
    MODEL_CALL_ACTOR_RATE_DETAIL,
    MODEL_CALL_CAPACITY_DETAIL,
    MODEL_CALL_CONFLICT_DETAIL,
    MODEL_CALL_IN_PROGRESS_DETAIL,
    ModelCallAdmission,
    ModelCallBusyError,
    ModelCallConflictError,
    ModelCallReplay,
    ModelCallTicket,
    content_digest,
    model_request_hash,
)
from graph_service.business.repository import BusinessRepository

NOW = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)


@pytest.fixture
def repository(tmp_path):
    value = BusinessRepository(str(tmp_path / 'business.db'))
    yield value
    value.close()


def _admission(repository: BusinessRepository, **overrides) -> ModelCallAdmission:
    options = {
        'global_limit': 2,
        'actor_limit': 1,
        'actor_window_limit': 100,
        'actor_window_seconds': 60,
        'lease_seconds': 60,
        'receipt_seconds': 3600,
    }
    options.update(overrides)
    return ModelCallAdmission(repository, **options)


def _admit(
    admission: ModelCallAdmission,
    *,
    actor: str = 'alice',
    operation: str = 'document_page_enrichment',
    request_hash: str = 'a' * 64,
    resource: str = 'document:doc-1:page:1',
    key: str | None = None,
    now: datetime | None = None,
) -> ModelCallTicket | ModelCallReplay:
    return admission.admit(
        actor_subject=actor,
        operation=operation,
        request_hash=request_hash,
        resource_ref=resource,
        idempotency_key=key,
        now=now,
    )


def _status(repository: BusinessRepository, admission_id: str) -> str:
    row = repository._connection.execute(
        'SELECT status FROM business_model_call_admissions WHERE admission_id = ?',
        (admission_id,),
    ).fetchone()
    assert row is not None
    return row['status']


def test_global_limit_rejects_then_releases(repository):
    admission = _admission(repository, global_limit=1, actor_limit=4)
    first = _admit(admission, actor='alice')
    assert isinstance(first, ModelCallTicket)

    with pytest.raises(ModelCallBusyError) as rejected:
        _admit(admission, actor='bob')
    assert rejected.value.scope == 'global'
    assert str(rejected.value) == MODEL_CALL_CAPACITY_DETAIL
    assert rejected.value.retry_after_seconds >= 1

    assert admission.fail(first)
    second = _admit(admission, actor='bob')
    assert isinstance(second, ModelCallTicket)


def test_actor_limit_is_independent_of_global_capacity(repository):
    admission = _admission(repository, global_limit=4, actor_limit=1)
    first = _admit(admission, actor='alice')
    assert isinstance(first, ModelCallTicket)

    with pytest.raises(ModelCallBusyError) as rejected:
        _admit(admission, actor='alice')
    assert rejected.value.scope == 'actor'
    assert str(rejected.value) == MODEL_CALL_ACTOR_LIMIT_DETAIL

    assert isinstance(_admit(admission, actor='bob'), ModelCallTicket)
    admission.fail(first)


def test_actor_window_bounds_sequential_cost(repository):
    admission = _admission(repository, global_limit=4, actor_limit=1, actor_window_limit=2)
    first = _admit(admission, actor='alice', now=NOW)
    assert isinstance(first, ModelCallTicket)
    admission.complete(first, outcome='x' * 64, now=NOW)
    second = _admit(admission, actor='alice', now=NOW + timedelta(seconds=1))
    assert isinstance(second, ModelCallTicket)
    admission.complete(second, outcome='y' * 64, now=NOW + timedelta(seconds=1))

    with pytest.raises(ModelCallBusyError) as rejected:
        _admit(admission, actor='alice', now=NOW + timedelta(seconds=2))
    assert rejected.value.scope == 'actor'
    assert str(rejected.value) == ('model call rate limit reached for this account; retry later')
    assert 1 <= rejected.value.retry_after_seconds <= 60

    later = NOW + timedelta(seconds=62)
    assert isinstance(_admit(admission, actor='alice', now=later), ModelCallTicket)


def test_completed_key_replays_recorded_outcome(repository):
    admission = _admission(repository)
    ticket = _admit(admission, key='key-1')
    assert isinstance(ticket, ModelCallTicket)
    assert admission.complete(ticket, outcome='outcome-1')

    replay = _admit(admission, key='key-1')
    assert replay == ModelCallReplay(idempotency_key='key-1', outcome='outcome-1')


def test_key_bound_to_different_request_is_a_conflict(repository):
    admission = _admission(repository)
    ticket = _admit(admission, key='key-1')
    assert isinstance(ticket, ModelCallTicket)
    admission.complete(ticket, outcome='outcome-1')

    # A different account reusing the same client key is isolated: it does not
    # collide with or replay the first account's admission.
    cross_account = _admit(admission, actor='bob', key='key-1')
    assert isinstance(cross_account, ModelCallTicket)
    admission.fail(cross_account)
    # A different operation is an independent namespace for the same actor.
    other_operation = _admit(admission, operation='teacher_scoring', key='key-1')
    assert isinstance(other_operation, ModelCallTicket)
    admission.fail(other_operation)
    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(admission, request_hash='b' * 64, key='key-1')
    assert str(rejected.value) == MODEL_CALL_CONFLICT_DETAIL
    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(admission, resource='sample:s-1', key='key-1')
    assert str(rejected.value) == MODEL_CALL_CONFLICT_DETAIL


def test_operation_namespaces_replay_exact_receipts_per_type(repository):
    admission = _admission(repository)
    document_ticket = _admit(
        admission,
        operation='document_page_enrichment',
        key='shared-key',
    )
    assert isinstance(document_ticket, ModelCallTicket)
    assert admission.complete(document_ticket, outcome='document-outcome')
    teacher_ticket = _admit(
        admission,
        operation='teacher_scoring',
        key='shared-key',
    )
    assert isinstance(teacher_ticket, ModelCallTicket)
    assert admission.complete(teacher_ticket, outcome='teacher-outcome')

    assert _admit(
        admission,
        operation='document_page_enrichment',
        key='shared-key',
    ) == ModelCallReplay(idempotency_key='shared-key', outcome='document-outcome')
    assert _admit(
        admission,
        operation='teacher_scoring',
        key='shared-key',
    ) == ModelCallReplay(idempotency_key='shared-key', outcome='teacher-outcome')


def test_identical_running_request_is_rejected_without_waiting(repository):
    admission = _admission(repository)
    ticket = _admit(admission, key='key-1')
    assert isinstance(ticket, ModelCallTicket)

    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(admission, key='key-1')
    assert str(rejected.value) == MODEL_CALL_IN_PROGRESS_DETAIL


def test_failed_request_can_retry_with_same_key(repository):
    admission = _admission(repository)
    first = _admit(admission, key='key-1')
    assert isinstance(first, ModelCallTicket)
    assert admission.fail(first)

    retried = _admit(admission, key='key-1')
    assert isinstance(retried, ModelCallTicket)
    assert retried.admission_id == first.admission_id


def test_failed_retry_attempts_charge_the_actor_window(repository):
    admission = _admission(repository, global_limit=4, actor_limit=4, actor_window_limit=2)
    first = _admit(admission, key='key-1', now=NOW)
    assert isinstance(first, ModelCallTicket)
    assert admission.fail(first, now=NOW)
    retried = _admit(admission, key='key-1', now=NOW + timedelta(seconds=1))
    assert isinstance(retried, ModelCallTicket)
    assert retried.admission_id == first.admission_id
    assert admission.fail(retried, now=NOW + timedelta(seconds=1))

    # Two actual attempts were made even though they shared one receipt row.
    with pytest.raises(ModelCallBusyError) as rejected:
        _admit(admission, key='key-1', now=NOW + timedelta(seconds=2))
    assert rejected.value.scope == 'actor'
    assert str(rejected.value) == MODEL_CALL_ACTOR_RATE_DETAIL
    assert 1 <= rejected.value.retry_after_seconds <= 60

    assert isinstance(
        _admit(admission, key='key-1', now=NOW + timedelta(seconds=62)), ModelCallTicket
    )


def test_replay_and_running_conflict_do_not_charge_the_window(repository):
    admission = _admission(repository, global_limit=4, actor_limit=4, actor_window_limit=2)
    completed = _admit(admission, key='key-1', now=NOW)
    assert isinstance(completed, ModelCallTicket)
    assert admission.complete(completed, outcome='outcome-1', now=NOW)
    assert _admit(admission, key='key-1', now=NOW) == ModelCallReplay('key-1', 'outcome-1')

    running = _admit(admission, key='key-2', now=NOW)
    assert isinstance(running, ModelCallTicket)
    with pytest.raises(ModelCallConflictError):
        _admit(admission, key='key-2', now=NOW)

    # Only the completed call and the running one were charged.
    with pytest.raises(ModelCallBusyError):
        _admit(admission, key='key-3', now=NOW)
    admission.fail(running)


def test_ledger_saturation_preserves_live_receipts_and_rejects_new_work(repository):
    admission = _admission(
        repository,
        global_limit=4,
        actor_limit=4,
        actor_window_limit=100,
        receipt_seconds=3600,
        max_rows=2,
    )
    first = _admit(admission, key='key-1', now=NOW)
    assert isinstance(first, ModelCallTicket)
    assert admission.complete(first, outcome='outcome-1', now=NOW)
    second = _admit(admission, key='key-2', now=NOW)
    assert isinstance(second, ModelCallTicket)
    assert admission.complete(second, outcome='outcome-2', now=NOW)

    with pytest.raises(ModelCallBusyError) as rejected:
        _admit(admission, actor='bob', now=NOW)
    assert rejected.value.scope == 'global'
    assert 1 <= rejected.value.retry_after_seconds <= 3600

    # Neither live receipt was silently dropped to make room.
    assert _admit(admission, key='key-1', now=NOW) == ModelCallReplay('key-1', 'outcome-1')
    assert _admit(admission, key='key-2', now=NOW) == ModelCallReplay('key-2', 'outcome-2')
    total = repository._connection.execute(
        'SELECT COUNT(*) FROM business_model_call_admissions'
    ).fetchone()[0]
    assert total == 2

    # Once the receipts age out, the bounded ledger accepts work again.
    later = NOW + timedelta(seconds=3601)
    assert isinstance(_admit(admission, actor='bob', now=later), ModelCallTicket)


def test_renewed_lease_is_not_reclaimed_by_another_instance(repository):
    admission = _admission(repository, lease_seconds=60)
    ticket = _admit(admission, key='key-1', now=NOW)
    assert isinstance(ticket, ModelCallTicket)
    assert admission.renew(ticket, now=NOW + timedelta(seconds=30))

    restarted = _admission(repository, lease_seconds=60)
    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(restarted, key='key-1', now=NOW + timedelta(seconds=80))
    assert str(rejected.value) == MODEL_CALL_IN_PROGRESS_DETAIL

    # An expired lease cannot be renewed back into ownership...
    assert not admission.renew(ticket, now=NOW + timedelta(seconds=200))
    # ...so a restart reclaims the row with a new lease.
    fresh = _admit(restarted, key='key-1', now=NOW + timedelta(seconds=201))
    assert isinstance(fresh, ModelCallTicket)
    assert fresh.admission_id == ticket.admission_id
    assert fresh.lease_token != ticket.lease_token


def test_completed_receipt_replays_after_restart(repository):
    first = _admission(repository)
    ticket = _admit(first, key='key-1', now=NOW)
    assert isinstance(ticket, ModelCallTicket)
    assert first.complete(ticket, outcome='outcome-1', now=NOW)

    restarted = _admission(repository)
    assert _admit(restarted, key='key-1', now=NOW + timedelta(seconds=1)) == ModelCallReplay(
        'key-1', 'outcome-1'
    )


def test_stale_settlement_preserves_the_newer_outcome(repository):
    admission = _admission(repository, lease_seconds=10)
    stale = _admit(admission, key='key-1', now=NOW)
    assert isinstance(stale, ModelCallTicket)
    newer = _admit(admission, key='key-1', now=NOW + timedelta(seconds=20))
    assert isinstance(newer, ModelCallTicket)
    assert newer.lease_token != stale.lease_token

    assert not admission.complete(stale, outcome='stale', now=NOW + timedelta(seconds=21))
    assert not admission.fail(stale, now=NOW + timedelta(seconds=21))
    assert admission.complete(newer, outcome='newer', now=NOW + timedelta(seconds=22))
    assert _admit(admission, key='key-1', now=NOW + timedelta(seconds=23)) == ModelCallReplay(
        'key-1', 'newer'
    )


@pytest.mark.asyncio
async def test_hold_lease_renews_while_local_work_is_in_flight(repository):
    admission = _admission(repository, lease_seconds=1)
    ticket = _admit(admission, now=datetime.now(UTC))
    assert isinstance(ticket, ModelCallTicket)
    renewals = 0
    original_renew = admission.renew

    def counting_renew(value, *, now=None):
        nonlocal renewals
        renewals += 1
        return original_renew(value, now=now)

    admission.renew = counting_renew  # type: ignore[method-assign]
    async with admission.hold_lease(ticket):
        await asyncio.sleep(1.2)

    assert renewals >= 2
    row = repository._connection.execute(
        'SELECT expires_at FROM business_model_call_admissions WHERE admission_id = ?',
        (ticket.admission_id,),
    ).fetchone()
    assert datetime.fromisoformat(row['expires_at']) > datetime.now(UTC) - timedelta(seconds=1)
    assert admission.fail(ticket)


def test_expired_running_row_is_reclaimed_after_restart(repository):
    admission = _admission(repository, lease_seconds=60)
    stale = _admit(admission, key='key-1', now=NOW)
    assert isinstance(stale, ModelCallTicket)

    restarted = _admission(repository, lease_seconds=60)
    fresh = _admit(restarted, key='key-1', now=NOW + timedelta(seconds=120))
    assert isinstance(fresh, ModelCallTicket)
    assert fresh.admission_id == stale.admission_id
    assert not restarted.complete(stale, outcome='late' * 10, now=NOW + timedelta(seconds=121))
    assert _status(repository, stale.admission_id) == 'running'


@pytest.mark.parametrize('in_transaction', [False, True])
def test_completion_after_unreaped_expiry_cannot_become_a_replay(repository, in_transaction):
    admission = _admission(repository, lease_seconds=10)
    stale = _admit(admission, key='key-1', now=NOW)
    assert isinstance(stale, ModelCallTicket)
    connection = repository._connection if in_transaction else None
    if connection is not None:
        connection.execute('BEGIN IMMEDIATE')
    try:
        assert not admission.complete(
            stale, outcome='x' * 64, now=NOW + timedelta(seconds=10), connection=connection
        )
        assert not admission.fail(stale, now=NOW + timedelta(seconds=10), connection=connection)
    finally:
        if connection is not None:
            connection.rollback()
    assert _status(repository, stale.admission_id) == 'running'

    # The key is still bound to its request, but the lost lease left no
    # replayable outcome: the retry runs again under a new lease.
    retried = _admit(admission, key='key-1', now=NOW + timedelta(seconds=22))
    assert isinstance(retried, ModelCallTicket)
    assert retried.admission_id == stale.admission_id
    assert retried.lease_token != stale.lease_token


def test_completion_can_join_a_caller_transaction(repository):
    admission = _admission(repository)
    ticket = _admit(admission)
    assert isinstance(ticket, ModelCallTicket)
    connection = repository._connection
    connection.execute('BEGIN IMMEDIATE')
    assert admission.complete(ticket, outcome='x' * 64, connection=connection)
    connection.rollback()

    assert _status(repository, ticket.admission_id) == 'running'
    admission.fail(ticket)


def test_terminal_rows_are_trimmed_to_a_bounded_ledger(repository):
    admission = _admission(
        repository,
        global_limit=8,
        actor_limit=8,
        actor_window_limit=100,
        actor_window_seconds=1,
        receipt_seconds=1,
        max_rows=2,
    )
    for index in range(6):
        ticket = _admit(admission, actor=f'actor-{index}', now=NOW + timedelta(seconds=index))
        assert isinstance(ticket, ModelCallTicket)
        admission.complete(ticket, outcome=f'{index:064d}', now=NOW + timedelta(seconds=index))

    _admit(admission, actor='fresh', now=NOW + timedelta(seconds=30))
    total = repository._connection.execute(
        'SELECT COUNT(*) FROM business_model_call_admissions'
    ).fetchone()[0]
    assert total <= 3


def test_ledger_stores_identity_hashes_not_request_content(repository):
    admission = _admission(repository)
    secret = 'SECRET-PROVIDER-MARKER'
    request_hash = model_request_hash(
        'teacher_scoring',
        {'api_key': secret, 'base_url': f'https://{secret}.invalid/v1'},
    )
    ticket = _admit(admission, request_hash=request_hash, key='key-1')
    assert isinstance(ticket, ModelCallTicket)
    admission.fail(ticket)

    rows = repository._connection.execute('SELECT * FROM business_model_call_admissions').fetchall()
    rendered = ' '.join(str(tuple(row)) for row in rows)
    assert secret not in rendered
    assert request_hash in rendered
    assert 'alice' in rendered


def test_content_digest_is_stable_for_reordered_mappings():
    assert content_digest({'b': 2, 'a': [1, {'d': 4, 'c': 3}]}) == content_digest(
        {'a': [1, {'c': 3, 'd': 4}], 'b': 2}
    )
    assert content_digest({'a': 1}) != content_digest({'a': 2})


def test_legacy_model_admission_schema_migrates(tmp_path):
    import sqlite3

    database_path = str(tmp_path / 'legacy-admission.db')
    with sqlite3.connect(database_path) as legacy:
        legacy.executescript(
            """
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES (8, '2026-01-01T00:00:00');
            CREATE TABLE business_model_call_admissions (
                admission_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE,
                actor_subject TEXT NOT NULL,
                operation TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                resource_ref TEXT NOT NULL,
                status TEXT NOT NULL,
                outcome TEXT,
                lease_token TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            INSERT INTO business_model_call_admissions VALUES
                ('adm-1', 'legacy-key', 'alice', 'document_page_enrichment', 'a'*64,
                 'document:doc-1:page:1', 'completed', 'outcome-1', 'token-1',
                 '2026-01-01T00:00:00', '2026-01-01T00:00:00', '2026-01-02T00:00:00');
            """
        )
        legacy.commit()

    repository = BusinessRepository(database_path)
    try:
        assert repository._connection.execute(
            'SELECT 1 FROM schema_migrations WHERE version = 12'
        ).fetchone() is not None
        # Legacy row preserved.
        row = repository._connection.execute(
            "SELECT admission_id FROM business_model_call_admissions WHERE admission_id='adm-1'"
        ).fetchone()
        assert row is not None
        # Global unique gone: same key by another actor or operation inserts.
        repository._connection.execute(
            'INSERT INTO business_model_call_admissions '
            '(admission_id, idempotency_key, actor_subject, operation, request_hash, '
            'resource_ref, status, outcome, lease_token, created_at, updated_at, expires_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ('adm-2', 'legacy-key', 'bob', 'document_page_enrichment', 'b' * 64,
             'document:doc-2:page:1', 'completed', 'outcome-2', 'token-2',
             '2026-01-01T00:00:00', '2026-01-01T00:00:00', '2026-01-02T00:00:00'),
        )
        repository._connection.execute(
            'INSERT INTO business_model_call_admissions '
            '(admission_id, idempotency_key, actor_subject, operation, request_hash, '
            'resource_ref, status, outcome, lease_token, created_at, updated_at, expires_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ('adm-3', 'legacy-key', 'alice', 'teacher_scoring', 'c' * 64,
             'sample:sample-1', 'completed', 'outcome-3', 'token-3',
             '2026-01-01T00:00:00', '2026-01-01T00:00:00', '2026-01-02T00:00:00'),
        )
        repository._connection.commit()
    finally:
        repository.close()


def test_existing_actor_key_index_is_expanded_to_operation_scope(tmp_path):
    import sqlite3

    database_path = str(tmp_path / 'existing-admission-index.db')
    setup = BusinessRepository(database_path)
    setup.close()
    with sqlite3.connect(database_path) as legacy:
        legacy.execute('DROP INDEX business_model_call_admissions_actor_key_scope')
        legacy.execute(
            'CREATE UNIQUE INDEX business_model_call_admissions_actor_key_scope '
            'ON business_model_call_admissions(actor_subject, idempotency_key) '
            'WHERE idempotency_key IS NOT NULL'
        )
        legacy.commit()

    repository = BusinessRepository(database_path)
    try:
        index_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' "
            "AND name = 'business_model_call_admissions_actor_key_scope'"
        ).fetchone()['sql']
        assert 'operation' in index_sql.lower()
        admission = ModelCallAdmission(repository)
        document_ticket = admission.admit(
            actor_subject='alice',
            operation='document_page_enrichment',
            request_hash='a' * 64,
            resource_ref='document:doc-1:page:1',
            idempotency_key='shared-key',
        )
        assert isinstance(document_ticket, ModelCallTicket)
        admission.complete(document_ticket, outcome='document-outcome')
        teacher_ticket = admission.admit(
            actor_subject='alice',
            operation='teacher_scoring',
            request_hash='b' * 64,
            resource_ref='sample:sample-1',
            idempotency_key='shared-key',
        )
        assert isinstance(teacher_ticket, ModelCallTicket)
        admission.complete(teacher_ticket, outcome='teacher-outcome')
    finally:
        repository.close()


def test_fresh_model_admission_indexes_exist(repository):
    indexes = repository._connection.execute(
        "SELECT name FROM sqlite_master WHERE type='index' "
        "AND tbl_name='business_model_call_admissions'"
    ).fetchall()
    index_names = {row['name'] for row in indexes}
    assert {
        'business_model_call_admissions_running',
        'business_model_call_admissions_actor',
        'business_model_call_admissions_updated',
        'business_model_call_admissions_actor_key_scope',
    } <= index_names


def test_legacy_model_admission_unique_index_survives_migration(tmp_path):
    import sqlite3

    database_path = str(tmp_path / 'legacy-admission-unique.db')
    with sqlite3.connect(database_path) as legacy:
        legacy.executescript(
            """
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES (8, '2026-01-01T00:00:00');
            CREATE TABLE business_model_call_admissions (
                admission_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE,
                actor_subject TEXT NOT NULL,
                operation TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                resource_ref TEXT NOT NULL,
                status TEXT NOT NULL,
                outcome TEXT,
                lease_token TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            """
        )
        legacy.commit()

    repository = BusinessRepository(database_path)
    try:
        # Every supporting index exists after migration.
        indexes = repository._connection.execute(
            "SELECT name FROM sqlite_master WHERE type='index' "
            "AND tbl_name='business_model_call_admissions'"
        ).fetchall()
        index_names = {row['name'] for row in indexes}
        assert {
            'business_model_call_admissions_running',
            'business_model_call_admissions_actor',
            'business_model_call_admissions_updated',
            'business_model_call_admissions_actor_key_scope',
        } <= index_names

        admission = ModelCallAdmission(repository)
        ticket = admission.admit(
            actor_subject='alice',
            operation='document_page_enrichment',
            request_hash='a' * 64,
            resource_ref='document:doc-1:page:1',
            idempotency_key='shared-key',
        )
        assert isinstance(ticket, ModelCallTicket)
        admission.complete(ticket, outcome='outcome-1')

        # Same actor + same key is a replay, not a new reservation.
        replay = admission.admit(
            actor_subject='alice',
            operation='document_page_enrichment',
            request_hash='a' * 64,
            resource_ref='document:doc-1:page:1',
            idempotency_key='shared-key',
        )
        assert isinstance(replay, ModelCallReplay)

        # Different actor can reserve the same client key independently.
        other = admission.admit(
            actor_subject='bob',
            operation='document_page_enrichment',
            request_hash='b' * 64,
            resource_ref='document:doc-2:page:1',
            idempotency_key='shared-key',
        )
        assert isinstance(other, ModelCallTicket)
        admission.fail(other)

        # Same actor + same key + different operation is independent.
        other_operation = admission.admit(
            actor_subject='alice',
            operation='teacher_scoring',
            request_hash='c' * 64,
            resource_ref='sample:sample-1',
            idempotency_key='shared-key',
        )
        assert isinstance(other_operation, ModelCallTicket)
        admission.fail(other_operation)
    finally:
        repository.close()
