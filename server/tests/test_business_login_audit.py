from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service import business_app as business_app_module
from graph_service.business.auth import get_business_user_store
from graph_service.business.identity import BusinessUserStore, normalize_username
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app


@pytest.fixture(autouse=True)
def _isolate_fixed_window_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep these tests on the fixed-window limits.

    The progressive account-plus-source cooldown has dedicated coverage in
    test_business_login_throttle.py; here every attempt must keep reaching the
    15-minute window limits and their audit outcomes.
    """

    monkeypatch.setattr(
        BusinessUserStore,
        '_LOGIN_COOLDOWN_START_FAILURES',
        BusinessUserStore._LOGIN_ACCOUNT_SOURCE_LIMIT + 1,
    )


ADMIN_USERNAME = 'synthetic-login-admin'
ADMIN_PASSWORD = 'synthetic-login-admin-password'
INVALID_SUBMITTED_USERNAME = 'SUBMITTED-UNKNOWN-ACCOUNT-7f3c'
INVALID_PASSWORD = 'SUBMITTED-WRONG-PASSWORD-9a12'
HEADER_MARKER = 'SENSITIVE-HEADER-VALUE-5b7e'
USER_AGENT_MARKER = 'SENSITIVE-AGENT-VALUE-c41d'
BEARER_MARKER = 'SENSITIVE-BEARER-TOKEN-7d2f'
COOKIE_MARKER = 'SENSITIVE-COOKIE-VALUE-a64b'
FORWARDED_MARKER = '198.51.100.77'
RAW_BODY_MARKER = 'SENSITIVE-RAW-BODY-VALUE-3e91'
AUDIT_ERROR_MARKER = 'SENSITIVE-AUDIT-ERROR-MARKER-e28a'
FIXED_AUDIT_FAILURE = {'detail': 'business audit record could not be persisted'}
FIXED_LOGIN_FAILURE = {'detail': 'username or password is invalid'}


@pytest_asyncio.fixture
async def harness(tmp_path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SimpleNamespace]:
    database_path = str(tmp_path / 'business-login-audit.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(
        database_path,
        bootstrap_username=ADMIN_USERNAME,
        bootstrap_password=ADMIN_PASSWORD,
        audit_repository=repository,
    )
    admin = users.list_users()[0]
    previous: dict[Any, Any] = {}
    for key in (get_business_user_store, get_business_repository):
        if key in app.dependency_overrides:
            previous[key] = app.dependency_overrides[key]
    app.dependency_overrides[get_business_user_store] = lambda: users
    app.dependency_overrides[get_business_repository] = lambda: repository
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app, raise_app_exceptions=False),
            base_url='http://login-audit.test',
        ) as client:
            yield SimpleNamespace(
                client=client,
                repository=repository,
                users=users,
                admin=admin,
            )
    finally:
        for key in (get_business_user_store, get_business_repository):
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        users.close()
        repository.close()


def _audit_rows(repository: BusinessRepository) -> list[sqlite3.Row]:
    return repository._connection.execute('SELECT * FROM audit_events ORDER BY event_id').fetchall()


def _serialized_audit_rows(repository: BusinessRepository) -> str:
    return json.dumps([dict(row) for row in _audit_rows(repository)], sort_keys=True)


def _assert_hash_chain(repository: BusinessRepository) -> list[sqlite3.Row]:
    rows = _audit_rows(repository)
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


def _login_events(repository: BusinessRepository) -> list[sqlite3.Row]:
    return [row for row in _audit_rows(repository) if row['action'] == 'business_login']


def _assert_login_event(
    event: sqlite3.Row,
    *,
    actor: str,
    outcome: str,
    status_code: int,
    target: str | None = None,
    source: str | None = None,
) -> None:
    assert event['actor'] == actor
    assert event['action'] == 'business_login'
    assert event['object_ref'] == '/api/v1/auth/login'
    assert event['method'] == 'POST'
    assert event['status_code'] == status_code
    expected_details = {
        'operation': 'login',
        'outcome': outcome,
    }
    if target is not None:
        expected_details['target'] = target
    if source is not None:
        expected_details['source'] = source
    assert json.loads(event['details_json']) == expected_details


@pytest.mark.asyncio
async def test_login_records_one_fixed_audit_event_per_outcome_without_sensitive_values(
    harness: SimpleNamespace,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repository: BusinessRepository = harness.repository
    users: BusinessUserStore = harness.users
    client: AsyncClient = harness.client

    submitted_admin_username = f'  {ADMIN_USERNAME.upper()}  '
    login = await client.post(
        '/api/v1/auth/login',
        headers={'X-Real-IP': HEADER_MARKER, 'User-Agent': USER_AGENT_MARKER},
        json={'username': submitted_admin_username, 'password': ADMIN_PASSWORD},
    )
    assert login.status_code == 200
    token = login.json()['access_token']
    events = _login_events(repository)
    assert len(events) == 1
    _assert_login_event(
        events[0],
        actor=harness.admin['user_id'],
        outcome='success',
        status_code=200,
    )
    serialized = _serialized_audit_rows(repository)
    for sensitive in (
        submitted_admin_username,
        ADMIN_USERNAME,
        ADMIN_PASSWORD,
        token,
        HEADER_MARKER,
        USER_AGENT_MARKER,
    ):
        assert sensitive not in serialized

    sensitive_headers = {
        'Authorization': f'Bearer {BEARER_MARKER}',
        'Cookie': f'graphiti_business_session={COOKIE_MARKER}',
        'X-Real-IP': HEADER_MARKER,
        'X-Forwarded-For': FORWARDED_MARKER,
        'User-Agent': USER_AGENT_MARKER,
    }
    invalid = await client.post(
        '/api/v1/auth/login',
        headers=sensitive_headers,
        json={
            'username': INVALID_SUBMITTED_USERNAME,
            'password': INVALID_PASSWORD,
            'raw_body_marker': RAW_BODY_MARKER,
        },
    )
    invalid_body = invalid.json()
    assert invalid.status_code == 401
    assert invalid_body == FIXED_LOGIN_FAILURE
    assert invalid.headers['www-authenticate'] == 'Bearer'
    events = _login_events(repository)
    assert len(events) == 2
    _assert_login_event(
        events[-1],
        actor='anonymous',
        outcome='invalid_credentials',
        status_code=401,
        target=normalize_username(INVALID_SUBMITTED_USERNAME),
        source='127.0.0.1',
    )
    serialized = _serialized_audit_rows(repository)
    for sensitive in (
        INVALID_PASSWORD,
        HEADER_MARKER,
        USER_AGENT_MARKER,
        BEARER_MARKER,
        COOKIE_MARKER,
        FORWARDED_MARKER,
        RAW_BODY_MARKER,
    ):
        assert sensitive not in serialized

    throttle_username = 'synthetic-throttle-user'
    throttle_password = 'synthetic-throttle-password'
    users.create_user(
        username=throttle_username,
        password=throttle_password,
        roles=['read_only'],
        corpus_ids=set(),
        graph_scopes=set(),
    )
    for _ in range(users._LOGIN_ACCOUNT_SOURCE_LIMIT):
        failed = await client.post(
            '/api/v1/auth/login',
            json={'username': throttle_username, 'password': INVALID_PASSWORD},
        )
        assert failed.status_code == 401
        assert failed.json() == invalid_body
        assert failed.headers['www-authenticate'] == 'Bearer'
    failed_events = _login_events(repository)[2:]
    assert len(failed_events) == users._LOGIN_ACCOUNT_SOURCE_LIMIT
    for event in failed_events:
        _assert_login_event(
            event,
            actor='anonymous',
            outcome='invalid_credentials',
            status_code=401,
            target=throttle_username,
            source='127.0.0.1',
        )

    before_rate_limit = len(_login_events(repository))
    rate_limited = await client.post(
        '/api/v1/auth/login',
        headers=sensitive_headers,
        json={
            'username': f'  {throttle_username.upper()}  ',
            'password': throttle_password,
            'raw_body_marker': RAW_BODY_MARKER,
        },
    )
    assert rate_limited.status_code == 429
    assert rate_limited.json() == {'detail': 'too many login attempts'}
    assert 1 <= int(rate_limited.headers['retry-after']) <= users._LOGIN_RETRY_AFTER_MAX
    events = _login_events(repository)
    assert len(events) == before_rate_limit + 1
    _assert_login_event(
        events[-1],
        actor='anonymous',
        outcome='rate_limited',
        status_code=429,
        target=throttle_username,
        source='127.0.0.1',
    )
    serialized = _serialized_audit_rows(repository)
    for sensitive in (
        throttle_password,
        INVALID_PASSWORD,
        HEADER_MARKER,
        USER_AGENT_MARKER,
        BEARER_MARKER,
        COOKIE_MARKER,
        FORWARDED_MARKER,
        RAW_BODY_MARKER,
    ):
        assert sensitive not in serialized

    all_events = _assert_hash_chain(repository)
    assert len(all_events) == before_rate_limit + 1
    for row in all_events:
        details = json.loads(row['details_json'])
        if details['outcome'] == 'success':
            assert details.keys() == {'operation', 'outcome'}
        else:
            assert details.keys() == {'operation', 'outcome', 'target', 'source'}
    for sensitive in (
        ADMIN_PASSWORD,
        INVALID_SUBMITTED_USERNAME,
        INVALID_PASSWORD,
        throttle_username,
        throttle_password,
        HEADER_MARKER,
        USER_AGENT_MARKER,
        BEARER_MARKER,
        COOKIE_MARKER,
        FORWARDED_MARKER,
        RAW_BODY_MARKER,
    ):
        assert sensitive not in caplog.text


@pytest.mark.asyncio
async def test_login_audit_failure_rolls_back_session_and_returns_fixed_sanitized_error(
    harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    repository: BusinessRepository = harness.repository
    users: BusinessUserStore = harness.users
    client: AsyncClient = harness.client
    original_record_audit = repository.record_audit

    def fail_after_login_audit_insert(**kwargs):
        original_record_audit(**kwargs)
        if kwargs.get('action') == 'business_login':
            raise sqlite3.OperationalError(AUDIT_ERROR_MARKER)

    invalid_username = 'synthetic-invalid-login-user'
    invalid_password = 'synthetic-invalid-login-password'
    limited_username = 'synthetic-limited-login-user'
    limited_password = 'synthetic-limited-login-password'
    users.create_user(
        username=invalid_username,
        password=invalid_password,
        roles=['read_only'],
        corpus_ids=set(),
        graph_scopes=set(),
    )
    users.create_user(
        username=limited_username,
        password=limited_password,
        roles=['read_only'],
        corpus_ids=set(),
        graph_scopes=set(),
    )
    for _ in range(users._LOGIN_ACCOUNT_SOURCE_LIMIT):
        reservation = users.begin_login_attempt(limited_username, '127.0.0.1')
        assert reservation is not None
        users.finish_login_attempt(reservation, succeeded=False)

    monkeypatch.setattr(repository, 'record_audit', fail_after_login_audit_insert)

    success_failure = await client.post(
        '/api/v1/auth/login',
        json={'username': ADMIN_USERNAME, 'password': ADMIN_PASSWORD},
    )
    invalid_failure = await client.post(
        '/api/v1/auth/login',
        json={'username': invalid_username, 'password': INVALID_PASSWORD},
    )
    rate_limit_failure = await client.post(
        '/api/v1/auth/login',
        json={'username': limited_username, 'password': limited_password},
    )

    for response in (success_failure, invalid_failure, rate_limit_failure):
        assert response.status_code == 503
        assert response.json() == FIXED_AUDIT_FAILURE
        for sensitive in (
            AUDIT_ERROR_MARKER,
            ADMIN_USERNAME,
            ADMIN_PASSWORD,
            invalid_username,
            invalid_password,
            limited_username,
            limited_password,
        ):
            assert sensitive not in response.text
    assert 'access_token' not in success_failure.json()
    assert users._connection.execute('SELECT COUNT(*) FROM business_sessions').fetchone()[0] == 0
    assert _audit_rows(repository) == []
    assert repository._connection.in_transaction is False
    for sensitive in (
        AUDIT_ERROR_MARKER,
        ADMIN_PASSWORD,
        INVALID_PASSWORD,
        invalid_password,
        limited_password,
    ):
        assert sensitive not in caplog.text

    login_buckets = users._connection.execute(
        'SELECT failed_attempts, pending_attempts FROM business_login_attempts'
    ).fetchall()
    assert all(row['pending_attempts'] == 0 for row in login_buckets)

    admin_pair = users._login_bucket_hash('address-user', f'127.0.0.1\0{ADMIN_USERNAME}')
    admin_row = users._connection.execute(
        'SELECT failed_attempts, pending_attempts FROM business_login_attempts '
        'WHERE bucket_hash = ?',
        (admin_pair,),
    ).fetchone()
    assert admin_row['failed_attempts'] == 0
    assert admin_row['pending_attempts'] == 0

    invalid_pair = users._login_bucket_hash('address-user', f'127.0.0.1\0{invalid_username}')
    invalid_row = users._connection.execute(
        'SELECT failed_attempts, pending_attempts FROM business_login_attempts '
        'WHERE bucket_hash = ?',
        (invalid_pair,),
    ).fetchone()
    assert invalid_row['failed_attempts'] == 1
    assert invalid_row['pending_attempts'] == 0

    limited_pair = users._login_bucket_hash('address-user', f'127.0.0.1\0{limited_username}')
    limited_row = users._connection.execute(
        'SELECT failed_attempts, pending_attempts FROM business_login_attempts '
        'WHERE bucket_hash = ?',
        (limited_pair,),
    ).fetchone()
    assert limited_row['failed_attempts'] == users._LOGIN_ACCOUNT_SOURCE_LIMIT
    assert limited_row['pending_attempts'] == 0
    # The throttled pair does not lock the account for another source.
    reservation = users.begin_login_attempt(limited_username, '203.0.113.5')
    assert reservation is not None
    users.finish_login_attempt(reservation, succeeded=True)

    monkeypatch.setattr(repository, 'record_audit', original_record_audit)
    recovered = await client.post(
        '/api/v1/auth/login',
        json={'username': ADMIN_USERNAME, 'password': ADMIN_PASSWORD},
    )
    assert recovered.status_code == 200
    events = _assert_hash_chain(repository)
    assert len(events) == 1
    _assert_login_event(
        events[0],
        actor=harness.admin['user_id'],
        outcome='success',
        status_code=200,
    )


@pytest.mark.asyncio
async def test_authenticated_route_audits_remain_single_events_after_login(
    harness: SimpleNamespace,
) -> None:
    repository: BusinessRepository = harness.repository
    client: AsyncClient = harness.client

    login = await client.post(
        '/api/v1/auth/login',
        json={'username': ADMIN_USERNAME, 'password': ADMIN_PASSWORD},
    )
    assert login.status_code == 200
    token = login.json()['access_token']
    headers = {'Authorization': f'Bearer {token}'}

    identity = await client.get('/api/v1/me', headers=headers)
    logout = await client.post('/api/v1/auth/logout', headers=headers)

    assert identity.status_code == 200
    assert logout.status_code == 204
    rows = _assert_hash_chain(repository)
    assert [row['action'] for row in rows] == ['business_login', 'GET', 'POST']
    assert [(row['object_ref'], row['status_code']) for row in rows] == [
        ('/api/v1/auth/login', 200),
        ('/api/v1/me', 200),
        ('/api/v1/auth/logout', 204),
    ]
    assert [row['actor'] for row in rows[1:]] == [ADMIN_USERNAME, ADMIN_USERNAME]
    assert len(_login_events(repository)) == 1


@pytest.mark.asyncio
async def test_login_rate_limit_source_trusts_only_single_x_real_ip_from_proxy(
    harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: AsyncClient = harness.client
    users: BusinessUserStore = harness.users
    observed: list[str] = []
    original_begin = users.begin_login_attempt

    def capture_begin(username: str, remote_address: str):
        observed.append(remote_address)
        return original_begin(username, remote_address)

    monkeypatch.setattr(users, 'begin_login_attempt', capture_begin)

    def settings(*, trust: bool) -> SimpleNamespace:
        return SimpleNamespace(
            business_trust_proxy_headers=trust,
            business_auth_token_ttl_seconds=43200,
        )

    forwarded = {
        'X-Real-IP': '203.0.113.7',
        'X-Forwarded-For': '198.51.100.9',
    }
    monkeypatch.setattr(
        'graph_service.business.auth_router.get_settings', lambda: settings(trust=False)
    )
    untrusted = await client.post(
        '/api/v1/auth/login',
        headers=forwarded,
        json={'username': ADMIN_USERNAME, 'password': INVALID_PASSWORD},
    )
    assert untrusted.status_code == 401
    assert observed[-1] == '127.0.0.1'
    _assert_login_event(
        _login_events(harness.repository)[-1],
        actor='anonymous',
        outcome='invalid_credentials',
        status_code=401,
        target=normalize_username(ADMIN_USERNAME),
        source='127.0.0.1',
    )
    untrusted_audit = _serialized_audit_rows(harness.repository)
    assert forwarded['X-Real-IP'] not in untrusted_audit
    assert forwarded['X-Forwarded-For'] not in untrusted_audit

    monkeypatch.setattr(
        'graph_service.business.auth_router.get_settings', lambda: settings(trust=True)
    )
    trusted = await client.post(
        '/api/v1/auth/login',
        headers=forwarded,
        json={'username': ADMIN_USERNAME, 'password': INVALID_PASSWORD},
    )
    assert trusted.status_code == 401
    assert observed[-1] == forwarded['X-Real-IP']
    _assert_login_event(
        _login_events(harness.repository)[-1],
        actor='anonymous',
        outcome='invalid_credentials',
        status_code=401,
        target=normalize_username(ADMIN_USERNAME),
        source=forwarded['X-Real-IP'],
    )
    assert forwarded['X-Forwarded-For'] not in _serialized_audit_rows(harness.repository)

    # Only one parseable address is accepted; chains, garbage and empty values
    # fall back to the direct peer, and X-Forwarded-For alone is never used.
    fallback_headers = (
        {'X-Real-IP': '203.0.113.7, 198.51.100.9'},
        {'X-Real-IP': 'not-an-ip'},
        {'X-Real-IP': 'fe80::1%eth0'},
        {'X-Real-IP': ''},
        {'X-Forwarded-For': '198.51.100.9'},
    )
    for headers in fallback_headers:
        response = await client.post(
            '/api/v1/auth/login',
            headers=headers,
            json={'username': ADMIN_USERNAME, 'password': INVALID_PASSWORD},
        )
        assert response.status_code == 401
        assert observed[-1] == '127.0.0.1', headers
        _assert_login_event(
            _login_events(harness.repository)[-1],
            actor='anonymous',
            outcome='invalid_credentials',
            status_code=401,
            target=normalize_username(ADMIN_USERNAME),
            source='127.0.0.1',
        )
    audit_text = _serialized_audit_rows(harness.repository)
    for untrusted_value in ('198.51.100.9', 'not-an-ip', 'fe80::1%eth0'):
        assert untrusted_value not in audit_text


@pytest.mark.asyncio
async def test_record_login_audit_requires_normalized_attempt_details_for_failures(
    harness: SimpleNamespace,
) -> None:
    users: BusinessUserStore = harness.users
    repository: BusinessRepository = harness.repository

    for outcome, status_code in (
        ('invalid_credentials', 401),
        ('rate_limited', 429),
    ):
        with pytest.raises(ValueError, match='target and source'):
            users.record_login_audit(
                actor='anonymous',
                outcome=outcome,
                status_code=status_code,
            )
        with pytest.raises(ValueError, match='target and source'):
            users.record_login_audit(
                actor='anonymous',
                outcome=outcome,
                status_code=status_code,
                target='STRAßE',
            )

    users.record_login_audit(
        actor='anonymous',
        outcome='rate_limited',
        status_code=429,
        target='  STRAßE  ',
        source='::ffff:203.0.113.7',
    )
    event = _login_events(repository)[-1]
    _assert_login_event(
        event,
        actor='anonymous',
        outcome='rate_limited',
        status_code=429,
        target='strasse',
        source='203.0.113.7',
    )
    assert _assert_hash_chain(repository)

    users.record_login_audit(
        actor=harness.admin['user_id'],
        outcome='success',
        status_code=200,
    )
    success = _login_events(repository)[-1]
    _assert_login_event(
        success,
        actor=harness.admin['user_id'],
        outcome='success',
        status_code=200,
    )
