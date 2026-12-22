"""Regression coverage for source-scoped login throttling (issue #124).

Every request goes through the normal login entry point with synthetic
accounts, addresses and passwords. No real target, credential or model is
used.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service.business import auth_router
from graph_service.business.auth import get_business_user_store
from graph_service.business.identity import BusinessLoginThrottled, BusinessUserStore
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

PEER_ADDRESS = '198.51.100.40'
INVALID_BODY = {'detail': 'username or password is invalid'}
THROTTLED_BODY = {'detail': 'too many login attempts'}
USER_PASSWORD = 'a-synthetic-login-password'


class _Settings:
    def __init__(self, *, trust_proxy_headers: bool) -> None:
        self.business_trust_proxy_headers = trust_proxy_headers
        self.business_auth_token_ttl_seconds = 43200


@pytest_asyncio.fixture
async def harness(tmp_path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SimpleNamespace]:
    database_path = str(tmp_path / 'business-login-throttle.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(database_path, audit_repository=repository)
    app.dependency_overrides[get_business_user_store] = lambda: users
    app.dependency_overrides[get_business_repository] = lambda: repository
    monkeypatch.setattr('graph_service.business_app.get_business_repository', lambda: repository)
    try:
        async with AsyncClient(
            transport=ASGITransport(
                app=app,
                raise_app_exceptions=False,
                client=(PEER_ADDRESS, 4000),
            ),
            base_url='http://login-throttle.test',
        ) as client:
            yield SimpleNamespace(client=client, users=users, repository=repository)
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        users.close()
        repository.close()


def _create_user(users: BusinessUserStore, username: str) -> None:
    users.create_user(
        username=username,
        password=USER_PASSWORD,
        roles=['read_only'],
        corpus_ids=set(),
        graph_scopes=set(),
    )


async def _login(
    client: AsyncClient,
    username: str,
    *,
    password: str = 'wrong-synthetic-password',
    headers: dict[str, str] | None = None,
):
    return await client.post(
        '/api/v1/auth/login',
        json={'username': username, 'password': password},
        headers=headers or {},
    )


def _failed_attempts(users: BusinessUserStore, kind: str, value: str) -> int | None:
    bucket_hash = users._login_bucket_hash(kind, value)
    with users._lock:
        row = users._connection.execute(
            'SELECT failed_attempts FROM business_login_attempts WHERE bucket_hash = ?',
            (bucket_hash,),
        ).fetchone()
    return None if row is None else row['failed_attempts']


@pytest.mark.asyncio
async def test_throttle_is_source_scoped_with_fixed_429_retry_after_and_recovery(
    harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: AsyncClient = harness.client
    users: BusinessUserStore = harness.users
    _create_user(users, 'scope-user')

    for _ in range(users._LOGIN_ACCOUNT_SOURCE_LIMIT):
        failed = await _login(client, 'scope-user')
        assert failed.status_code == 401
        assert failed.json() == INVALID_BODY

    throttled = await _login(client, 'scope-user')
    assert throttled.status_code == 429
    assert throttled.json() == THROTTLED_BODY
    assert 'www-authenticate' not in throttled.headers
    retry_after = throttled.headers['retry-after']
    assert retry_after.isdigit()
    assert 1 <= int(retry_after) <= users._LOGIN_RETRY_AFTER_MAX

    # A generic unknown account gets the same fixed throttle shape once its
    # own source/account budget is spent; the response never distinguishes it.
    for _ in range(users._LOGIN_ACCOUNT_SOURCE_LIMIT):
        unknown = await _login(client, 'unknown-synthetic-account')
        assert unknown.status_code == 401
        assert unknown.json() == INVALID_BODY
    unknown_throttled = await _login(client, 'unknown-synthetic-account')
    assert unknown_throttled.status_code == 429
    assert unknown_throttled.json() == THROTTLED_BODY
    assert unknown_throttled.headers['retry-after'].isdigit()

    # A different verified source can still authenticate the throttled
    # account: no account-only bucket exists.
    monkeypatch.setattr(auth_router, 'get_settings', lambda: _Settings(trust_proxy_headers=True))
    other_source = await _login(
        client,
        'scope-user',
        password=USER_PASSWORD,
        headers={'X-Real-IP': '203.0.113.70'},
    )
    assert other_source.status_code == 200

    # Expiry releases the original source without restarting the process.
    expired_at = (datetime.now(UTC) - users._LOGIN_WINDOW - timedelta(seconds=1)).isoformat()
    with users._lock:
        users._connection.execute(
            'UPDATE business_login_attempts SET window_started_at = ?',
            (expired_at,),
        )
        users._connection.commit()
    monkeypatch.setattr(auth_router, 'get_settings', lambda: _Settings(trust_proxy_headers=False))
    recovered = await _login(client, 'scope-user', password=USER_PASSWORD)
    assert recovered.status_code == 200


@pytest.mark.asyncio
async def test_login_source_follows_the_trusted_proxy_boundary_only(
    harness: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client: AsyncClient = harness.client
    users: BusinessUserStore = harness.users
    forwarded = '203.0.113.9'

    monkeypatch.setattr(auth_router, 'get_settings', lambda: _Settings(trust_proxy_headers=False))
    untrusted = await _login(client, 'forwarded-off-user', headers={'X-Real-IP': forwarded})
    assert untrusted.status_code == 401
    assert _failed_attempts(users, 'address', PEER_ADDRESS) == 1
    assert _failed_attempts(users, 'address', forwarded) is None

    monkeypatch.setattr(auth_router, 'get_settings', lambda: _Settings(trust_proxy_headers=True))
    trusted = await _login(client, 'forwarded-on-user', headers={'X-Real-IP': forwarded})
    assert trusted.status_code == 401
    assert _failed_attempts(users, 'address', forwarded) == 1
    assert _failed_attempts(users, 'address', PEER_ADDRESS) == 1

    malformed = await _login(client, 'forwarded-malformed-user', headers={'X-Real-IP': 'not-an-ip'})
    assert malformed.status_code == 401
    assert _failed_attempts(users, 'address', PEER_ADDRESS) == 2


def test_source_and_account_identity_are_normalized(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'normalized-login-limits.db'))
    store._LOGIN_ACCOUNT_SOURCE_LIMIT = 1
    try:
        first = store.begin_login_attempt('Straße', '::ffff:192.0.2.10')
        store.finish_login_attempt(first, succeeded=False)

        # The canonical account and the IPv4 form of the same source share
        # one bucket; whitespace and IPv6 spelling do not create new ones.
        for username, address in (
            ('STRASSE', '192.0.2.10'),
            ('straße', ' 192.0.2.10 '),
        ):
            with pytest.raises(BusinessLoginThrottled):
                store.begin_login_attempt(username, address)

        other_source = store.begin_login_attempt('Straße', '192.0.2.11')
        store.finish_login_attempt(other_source, succeeded=True)
    finally:
        store.close()


def test_concurrent_reservations_never_exceed_the_source_limit(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'concurrent-login-limits.db'))
    store._LOGIN_SOURCE_LIMIT = 2
    try:

        def reserve(_: int):
            try:
                return store.begin_login_attempt('shared-user', '192.0.2.30')
            except BusinessLoginThrottled as throttled:
                assert 1 <= throttled.retry_after_seconds <= store._LOGIN_RETRY_AFTER_MAX
                return None

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(reserve, range(6)))

        reservations = [result for result in results if result is not None]
        assert len(reservations) == store._LOGIN_SOURCE_LIMIT
        for reservation in reservations:
            store.finish_login_attempt(reservation, succeeded=False)
        with pytest.raises(BusinessLoginThrottled):
            store.begin_login_attempt('shared-user', '192.0.2.30')
    finally:
        store.close()


def test_retry_after_stays_bounded_for_a_corrupt_legacy_window(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'legacy-window-login-limits.db'))
    pair_hash = store._login_bucket_hash('address-user', '192.0.2.3\0legacy-user')
    with store._lock:
        store._connection.execute(
            'INSERT INTO business_login_attempts '
            '(bucket_hash, window_started_at, failed_attempts, pending_attempts) '
            'VALUES (?, ?, ?, 0)',
            (pair_hash, 'not-a-timestamp', store._LOGIN_ACCOUNT_SOURCE_LIMIT),
        )
        store._connection.commit()
    try:
        with pytest.raises(BusinessLoginThrottled) as throttled:
            store.begin_login_attempt('legacy-user', '192.0.2.3')
        assert throttled.value.retry_after_seconds == store._LOGIN_RETRY_AFTER_MAX
    finally:
        store.close()
