from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from graph_service.business.model_admission import (
    MODEL_CALL_ACTOR_LIMIT_DETAIL,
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

    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(admission, actor='bob', key='key-1')
    assert str(rejected.value) == MODEL_CALL_CONFLICT_DETAIL
    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(admission, operation='teacher_scoring', key='key-1')
    assert str(rejected.value) == MODEL_CALL_CONFLICT_DETAIL
    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(admission, request_hash='b' * 64, key='key-1')
    assert str(rejected.value) == MODEL_CALL_CONFLICT_DETAIL
    with pytest.raises(ModelCallConflictError) as rejected:
        _admit(admission, resource='sample:s-1', key='key-1')
    assert str(rejected.value) == MODEL_CALL_CONFLICT_DETAIL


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


def test_completion_after_expiry_cannot_become_a_replay(repository):
    admission = _admission(repository, lease_seconds=10)
    stale = _admit(admission, key='key-1', now=NOW)
    assert isinstance(stale, ModelCallTicket)
    _admit(admission, actor='bob', now=NOW + timedelta(seconds=20))
    assert not admission.complete(stale, outcome='x' * 64, now=NOW + timedelta(seconds=21))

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
