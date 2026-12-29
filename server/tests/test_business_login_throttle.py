"""Regression coverage for source-scoped login throttling (issue #124).

Every request goes through the normal login entry point with synthetic
accounts, addresses and passwords. No real target, credential or model is
used.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service.business import auth_router, identity
from graph_service.business.auth import get_business_user_store
from graph_service.business.identity import BusinessLoginThrottled, BusinessUserStore
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

PEER_ADDRESS = '198.51.100.40'
INVALID_BODY = {'detail': 'username or password is invalid'}
THROTTLED_BODY = {'detail': 'too many login attempts'}
USER_PASSWORD = 'a-synthetic-login-password'


class _SyntheticDatetime(datetime):
    """A frozen UTC clock for the login throttle, set per test."""

    current = datetime(2026, 1, 1, tzinfo=UTC)

    @classmethod
    def now(cls, tz=None):
        return cls.current if tz is None else cls.current.astimezone(tz)


def _freeze_clock(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    _SyntheticDatetime.current = moment
    monkeypatch.setattr(identity, 'datetime', _SyntheticDatetime)


def _advance_clock(**offset: float) -> None:
    _SyntheticDatetime.current += timedelta(**offset)


def _pair_row(store: BusinessUserStore, username: str, source: str):
    bucket_hash = store._login_bucket_hash('address-user', f'{source}\0{username}')
    return store._connection.execute(
        'SELECT failed_attempts, pending_attempts, cooldown_until '
        'FROM business_login_attempts WHERE bucket_hash = ?',
        (bucket_hash,),
    ).fetchone()


def _fail_once(store: BusinessUserStore, username: str, source: str) -> None:
    reservation = store.begin_login_attempt(username, source)
    store.finish_login_attempt(reservation, succeeded=False)


class _Settings:
    def __init__(self, *, trust_proxy_headers: bool) -> None:
        self.business_trust_proxy_headers = trust_proxy_headers
        self.business_auth_token_ttl_seconds = 43200
        self.business_session_cookie_secure = False
        self.business_session_cookie_name = 'graphiti_business_session'
        self.business_csrf_cookie_name = 'graphiti_business_csrf'
        self.business_session_cookie_samesite = 'lax'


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
    # This test drives the fixed 15-minute window limits; the progressive
    # pair cooldown has its own tests below.
    users._LOGIN_COOLDOWN_START_FAILURES = users._LOGIN_ACCOUNT_SOURCE_LIMIT + 1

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
async def test_early_cooldown_uses_the_same_fixed_429_as_the_window_limit(
    harness: SimpleNamespace,
) -> None:
    client: AsyncClient = harness.client
    users: BusinessUserStore = harness.users
    _create_user(users, 'early-cooldown-user')

    for _ in range(users._LOGIN_COOLDOWN_START_FAILURES):
        failed = await _login(client, 'early-cooldown-user')
        assert failed.status_code == 401
        assert failed.json() == INVALID_BODY

    # Before the hard window limit, the pause answers the identical fixed
    # throttle body and numeric Retry-After header, without an auth challenge.
    paused = await _login(client, 'early-cooldown-user')
    assert paused.status_code == 429
    assert paused.json() == THROTTLED_BODY
    assert 'www-authenticate' not in paused.headers
    retry_after = paused.headers['retry-after']
    assert retry_after.isdigit()
    assert 1 <= int(retry_after) <= users._LOGIN_COOLDOWN_MAX_SECONDS

    # Another account from the same source still gets the ordinary 401.
    _create_user(users, 'shared-source-user')
    other = await _login(client, 'shared-source-user')
    assert other.status_code == 401
    assert other.json() == INVALID_BODY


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

        # A zone id is host-local routing state, not part of a client identity:
        # it shares the bounded unknown bucket instead of creating a new one.
        zone_attempt = store.begin_login_attempt('zone-user', 'fe80::1%eth0')
        store.finish_login_attempt(zone_attempt, succeeded=False)
        assert _failed_attempts(store, 'address', 'unknown') == 1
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


def test_progressive_cooldown_grows_caps_and_expires(tmp_path, monkeypatch) -> None:
    store = BusinessUserStore(str(tmp_path / 'progressive-login-cooldown.db'))
    _freeze_clock(monkeypatch, datetime(2026, 1, 1, tzinfo=UTC))
    source = '192.0.2.60'
    try:
        for _ in range(store._LOGIN_COOLDOWN_START_FAILURES - 1):
            _fail_once(store, 'cooldown-user', source)
        assert _pair_row(store, 'cooldown-user', source)['cooldown_until'] is None

        # Every completed failure after the threshold doubles the pause. The
        # clock only moves as far as the current pause, so each attempt is
        # admitted exactly when the previous pause ends.
        delays: list[int] = []
        for _ in range(6):
            _fail_once(store, 'cooldown-user', source)
            row = _pair_row(store, 'cooldown-user', source)
            retry = store._login_cooldown_retry_after_seconds(
                row['cooldown_until'], _SyntheticDatetime.current
            )
            delays.append(retry)
            _advance_clock(seconds=retry)
        expected = [
            min(
                store._LOGIN_COOLDOWN_BASE_SECONDS * 2**step,
                store._LOGIN_COOLDOWN_MAX_SECONDS,
            )
            for step in range(6)
        ]
        assert delays == expected
        assert delays[-1] == store._LOGIN_COOLDOWN_MAX_SECONDS

        # A rejected request answers the same fixed throttle and never
        # extends the pause or takes a pending slot.
        _fail_once(store, 'cooldown-user', source)
        before = _pair_row(store, 'cooldown-user', source)
        for _ in range(3):
            with pytest.raises(BusinessLoginThrottled) as throttled:
                store.begin_login_attempt('cooldown-user', source)
            assert 1 <= throttled.value.retry_after_seconds <= store._LOGIN_RETRY_AFTER_MAX
        after = _pair_row(store, 'cooldown-user', source)
        assert after['cooldown_until'] == before['cooldown_until']
        assert after['pending_attempts'] == 0

        # Expiry wins: an old window releases the pair even with a stored
        # pause, because a pause can never outlive its 15-minute window.
        expired_at = (
            _SyntheticDatetime.current - store._LOGIN_WINDOW - timedelta(seconds=1)
        ).isoformat()
        with store._lock:
            store._connection.execute(
                'UPDATE business_login_attempts SET window_started_at = ?',
                (expired_at,),
            )
            store._connection.commit()
        reservation = store.begin_login_attempt('cooldown-user', source)
        store.finish_login_attempt(reservation, succeeded=True)
        row = _pair_row(store, 'cooldown-user', source)
        assert row['failed_attempts'] == 0
        assert row['cooldown_until'] is None
    finally:
        store.close()


def test_cooldown_is_pair_scoped_and_ignores_incomplete_attempts(tmp_path, monkeypatch) -> None:
    store = BusinessUserStore(str(tmp_path / 'scoped-login-cooldown.db'))
    _freeze_clock(monkeypatch, datetime(2026, 1, 1, tzinfo=UTC))
    source = '192.0.2.61'
    try:
        # An attempt that did not complete (audit failure, cancellation) only
        # releases its reservation: it is not a credential failure and starts
        # no pause.
        for _ in range(5):
            reservation = store.begin_login_attempt('audit-user', source)
            store.finish_login_attempt(reservation, succeeded=None)
        row = _pair_row(store, 'audit-user', source)
        assert row['failed_attempts'] == 0
        assert row['cooldown_until'] is None

        for _ in range(store._LOGIN_COOLDOWN_START_FAILURES):
            _fail_once(store, 'audit-user', source)
        with pytest.raises(BusinessLoginThrottled):
            store.begin_login_attempt('audit-user', source)

        # Only the failed pair is paused: another account from the same source
        # and the same account from another source both proceed.
        other_account = store.begin_login_attempt('other-user', source)
        store.finish_login_attempt(other_account, succeeded=True)
        other_source = store.begin_login_attempt('audit-user', '192.0.2.62')
        store.finish_login_attempt(other_source, succeeded=True)

        # Success on the paused pair clears its failures and pause.
        _advance_clock(seconds=store._LOGIN_COOLDOWN_MAX_SECONDS)
        reservation = store.begin_login_attempt('audit-user', source)
        store.finish_login_attempt(reservation, succeeded=True)
        row = _pair_row(store, 'audit-user', source)
        assert row['failed_attempts'] == 0
        assert row['cooldown_until'] is None
    finally:
        store.close()


def test_retry_after_stays_bounded_for_extreme_timestamps(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'extreme-login-timestamps.db'))
    pair_hash = store._login_bucket_hash('address-user', '192.0.2.3\0extreme-user')
    extreme = '9999-12-31T23:59:59.999999+00:00'
    try:
        with store._lock:
            store._connection.execute(
                'INSERT INTO business_login_attempts '
                '(bucket_hash, window_started_at, failed_attempts, pending_attempts) '
                'VALUES (?, ?, ?, 0)',
                (pair_hash, extreme, store._LOGIN_ACCOUNT_SOURCE_LIMIT),
            )
            store._connection.commit()

        # Adding the window to a year-9999 timestamp overflows; the response
        # still carries a bounded numeric wait instead of failing the login.
        with pytest.raises(BusinessLoginThrottled) as throttled:
            store.begin_login_attempt('extreme-user', '192.0.2.3')
        assert throttled.value.retry_after_seconds == store._LOGIN_RETRY_AFTER_MAX

        # A corrupt or far-future pause is clamped the same way, an expired one
        # is ignored, and the window is fresh again.
        now_text = datetime.now(UTC).isoformat()
        for cooldown, expected in (
            (extreme, store._LOGIN_RETRY_AFTER_MAX),
            ('not-a-timestamp', store._LOGIN_RETRY_AFTER_MAX),
            ('0001-01-01T00:00:00+00:00', 0),
        ):
            with store._lock:
                store._connection.execute(
                    'UPDATE business_login_attempts SET window_started_at = ?, '
                    'failed_attempts = 0, cooldown_until = ? WHERE bucket_hash = ?',
                    (now_text, cooldown, pair_hash),
                )
                store._connection.commit()
            if expected:
                with pytest.raises(BusinessLoginThrottled) as throttled:
                    store.begin_login_attempt('extreme-user', '192.0.2.3')
                assert throttled.value.retry_after_seconds == expected
            else:
                reservation = store.begin_login_attempt('extreme-user', '192.0.2.3')
                store.finish_login_attempt(reservation, succeeded=True)
    finally:
        store.close()


def test_existing_login_attempts_gain_a_null_cooldown_column(tmp_path) -> None:
    database_path = str(tmp_path / 'pre-cooldown-login-limits.db')
    pair_hash = BusinessUserStore._login_bucket_hash('address-user', '192.0.2.3\0old-schema-user')
    connection = sqlite3.connect(database_path)
    connection.execute(
        'CREATE TABLE business_login_attempts ('
        'bucket_hash TEXT PRIMARY KEY, window_started_at TEXT NOT NULL, '
        'failed_attempts INTEGER NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0), '
        'pending_attempts INTEGER NOT NULL DEFAULT 0 CHECK (pending_attempts >= 0))'
    )
    connection.execute(
        'INSERT INTO business_login_attempts VALUES (?, ?, 2, 0)',
        (pair_hash, datetime.now(UTC).isoformat()),
    )
    connection.commit()
    connection.close()

    store = BusinessUserStore(database_path)
    try:
        row = store._connection.execute(
            'SELECT failed_attempts, pending_attempts, cooldown_until '
            'FROM business_login_attempts WHERE bucket_hash = ?',
            (pair_hash,),
        ).fetchone()
        assert row['failed_attempts'] == 2
        assert row['cooldown_until'] is None

        # The first completed failure after the upgrade starts the pause.
        _fail_once(store, 'old-schema-user', '192.0.2.3')
        row = _pair_row(store, 'old-schema-user', '192.0.2.3')
        assert row['failed_attempts'] == store._LOGIN_COOLDOWN_START_FAILURES
        assert row['cooldown_until'] is not None
    finally:
        store.close()


def test_concurrent_failures_keep_the_pending_fence_and_one_bounded_cooldown(
    tmp_path, monkeypatch
) -> None:
    store = BusinessUserStore(str(tmp_path / 'concurrent-login-cooldown.db'))
    _freeze_clock(monkeypatch, datetime(2026, 1, 1, tzinfo=UTC))
    source = '192.0.2.63'

    def attempt(_: int) -> None:
        try:
            reservation = store.begin_login_attempt('race-user', source)
        except BusinessLoginThrottled as throttled:
            assert 1 <= throttled.retry_after_seconds <= store._LOGIN_RETRY_AFTER_MAX
            return
        store.finish_login_attempt(reservation, succeeded=False)

    try:
        with ThreadPoolExecutor(max_workers=6) as executor:
            list(executor.map(attempt, range(6)))

        row = _pair_row(store, 'race-user', source)
        assert row['pending_attempts'] == 0
        assert store._LOGIN_COOLDOWN_START_FAILURES <= row['failed_attempts'] <= 6
        assert row['cooldown_until'] is not None
        before = row['cooldown_until']
        with pytest.raises(BusinessLoginThrottled):
            store.begin_login_attempt('race-user', source)
        assert _pair_row(store, 'race-user', source)['cooldown_until'] == before
    finally:
        store.close()
