"""Bounded per-account sessions and public self-service account management."""

from __future__ import annotations

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from threading import Barrier, Event
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from graph_service import business_app as business_app_module
from graph_service.business.auth import get_business_user_store
from graph_service.business.identity import (
    BusinessAuditPersistenceError,
    BusinessPasswordPolicyError,
    BusinessSessionInvalidError,
    BusinessUserStore,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

USERNAME = 'synthetic-session-user'
OTHER_USERNAME = 'synthetic-other-user'
PASSWORD = 'a-strong-synthetic-password'
NEW_PASSWORD = 'a-new-strong-synthetic-password'


def _create_user(
    store: BusinessUserStore,
    username: str = USERNAME,
    roles: list[str] | None = None,
) -> dict[str, Any]:
    return store.create_user(
        username=username,
        password=PASSWORD,
        roles=roles or ['read_only'],
        corpus_ids={'corpus-a'},
        graph_scopes={'graph-a'},
    )


def _login(store: BusinessUserStore, username: str = USERNAME) -> str:
    session = store.create_session(username, PASSWORD)
    assert session is not None
    return session[0]


def _active_rows(store: BusinessUserStore, user_id: str) -> list[sqlite3.Row]:
    return store._connection.execute(
        'SELECT token_hash, session_id, created_at FROM business_sessions '
        'WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ?',
        (user_id, datetime.now(UTC).isoformat()),
    ).fetchall()


def _pin_created_at(store: BusinessUserStore, token: str, created_at: datetime) -> None:
    store._connection.execute(
        'UPDATE business_sessions SET created_at = ? WHERE token_hash = ?',
        (created_at.isoformat(), store._token_hash(token)),
    )
    store._connection.commit()


def test_login_keeps_a_bounded_number_of_sessions_and_evicts_the_oldest(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'session-cap.db'))
    store._MAX_ACTIVE_SESSIONS_PER_USER = 2
    user = _create_user(store)
    issued: list[str] = []
    base = datetime.now(UTC) - timedelta(minutes=10)
    try:
        for index in range(4):
            token = _login(store)
            issued.append(token)
            _pin_created_at(store, token, base + timedelta(minutes=index))

        assert len(_active_rows(store, user['user_id'])) == 2
        assert store.get_session_user(issued[0]) is None
        assert store.get_session_user(issued[1]) is None
        assert store.get_session_user(issued[2]) is not None
        assert store.get_session_user(issued[3]) is not None
    finally:
        store.close()


def test_expired_and_revoked_sessions_do_not_consume_capacity(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'session-capacity.db'))
    store._MAX_ACTIVE_SESSIONS_PER_USER = 1
    user = _create_user(store)
    try:
        expired_token = _login(store)
        expired_hash = store._token_hash(expired_token)
        store._connection.execute(
            'UPDATE business_sessions SET expires_at = ? WHERE token_hash = ?',
            ((datetime.now(UTC) - timedelta(minutes=1)).isoformat(), expired_hash),
        )
        store._connection.commit()

        next_token = _login(store)

        assert store.get_session_user(expired_token) is None
        assert store.get_session_user(next_token) is not None
        # Expiry alone does not revoke the row; it simply stops counting.
        expired_row = store._connection.execute(
            'SELECT revoked_at FROM business_sessions WHERE token_hash = ?', (expired_hash,)
        ).fetchone()
        assert expired_row['revoked_at'] is None

        assert store.revoke_session(next_token)
        third_token = _login(store)
        assert store.get_session_user(third_token) is not None
        assert len(_active_rows(store, user['user_id'])) == 1
    finally:
        store.close()


def test_concurrent_logins_never_exceed_the_session_cap(tmp_path):
    database_path = str(tmp_path / 'concurrent-sessions.db')
    first = BusinessUserStore(database_path)
    second = BusinessUserStore(database_path)
    first._MAX_ACTIVE_SESSIONS_PER_USER = 2
    second._MAX_ACTIVE_SESSIONS_PER_USER = 2
    user = _create_user(first)
    barrier = Barrier(6)

    def overlapping_verify(store: BusinessUserStore):
        original = store._verify_password

        def verify(password: str, encoded: str) -> bool:
            barrier.wait(timeout=30)
            return original(password, encoded)

        return verify

    first._verify_password = overlapping_verify(first)
    second._verify_password = overlapping_verify(second)
    try:
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = [
                executor.submit(
                    (first if index % 2 == 0 else second).create_session, USERNAME, PASSWORD
                )
                for index in range(6)
            ]
            results = [future.result(timeout=120) for future in futures]

        assert all(result is not None for result in results)
        assert len(_active_rows(first, user['user_id'])) == 2
    finally:
        first.close()
        second.close()


def test_session_descriptors_are_scoped_and_hide_credentials(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'session-descriptors.db'))
    alice = _create_user(store)
    bob = _create_user(store, OTHER_USERNAME)
    try:
        alice_current = _login(store)
        alice_other = _login(store)
        bob_token = _login(store, OTHER_USERNAME)
        bob_session = store.list_own_sessions(bob['user_id'], current_token=bob_token)[0]

        sessions = store.list_own_sessions(alice['user_id'], current_token=alice_current)

        assert len(sessions) == 2
        assert all(
            set(session) == {'session_id', 'created_at', 'expires_at', 'current'}
            for session in sessions
        )
        assert sum(session['current'] for session in sessions) == 1
        serialized = json.dumps(sessions, default=str)
        for secret in (
            alice_current,
            alice_other,
            bob_token,
            store._token_hash(alice_current),
            bob_session['session_id'],
        ):
            assert secret not in serialized

        # A caller can only revoke its own descriptors.
        assert (
            store.revoke_own_session(
                alice['user_id'], bob_session['session_id'], current_token=alice_current
            )
            is None
        )
        assert store.get_session_user(bob_token) is not None

        current_session = next(session for session in sessions if session['current'])
        assert store.revoke_own_session(
            alice['user_id'],
            current_session['session_id'],
            current_token=alice_current,
        ) == {'session_id': current_session['session_id'], 'current': True}
        assert store.get_session_user(alice_current) is None
        assert store.get_session_user(alice_other) is not None
        assert store.get_session_user(bob_token) is not None
    finally:
        store.close()


def test_password_change_verifies_the_existing_password_and_revokes_other_sessions(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'password-change.db'))
    user = _create_user(store)
    try:
        current = _login(store)
        other = _login(store)
        third = _login(store)

        assert (
            store.change_own_password(
                user['user_id'],
                current_password='wrong-current-password',
                new_password=NEW_PASSWORD,
                current_token=current,
            )
            is False
        )
        assert store.get_session_user(other) is not None
        assert store.create_session(USERNAME, PASSWORD) is not None

        assert (
            store.change_own_password(
                user['user_id'],
                current_password=PASSWORD,
                new_password=NEW_PASSWORD,
                current_token=current,
            )
            is True
        )
        assert store.get_session_user(current) is not None
        assert store.get_session_user(other) is None
        assert store.get_session_user(third) is None
        assert store.create_session(USERNAME, PASSWORD) is None
        assert store.create_session(USERNAME, NEW_PASSWORD) is not None
    finally:
        store.close()


def test_password_change_does_not_overwrite_a_concurrent_admin_reset(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'password-change-race.db'))
    user = _create_user(store)
    current = _login(store)
    _login(store)
    verification_started = Event()
    continue_change = Event()
    original_verify = store._verify_password

    def delayed_verify(password: str, encoded: str) -> bool:
        verification_started.set()
        assert continue_change.wait(timeout=10)
        return original_verify(password, encoded)

    store._verify_password = delayed_verify
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            change = executor.submit(
                store.change_own_password,
                user['user_id'],
                current_password=PASSWORD,
                new_password=NEW_PASSWORD,
                current_token=current,
            )
            assert verification_started.wait(timeout=10)
            store.update_user(user['user_id'], {'password': 'an-admin-reset-password'})
            continue_change.set()
            assert change.result(timeout=10) is False

        assert store.create_session(USERNAME, 'an-admin-reset-password') is not None
        assert store.create_session(USERNAME, NEW_PASSWORD) is None
    finally:
        continue_change.set()
        store._verify_password = original_verify
        store.close()


def test_legacy_sessions_above_the_cap_are_trimmed_at_the_next_login(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'legacy-session-cap.db'))
    user = _create_user(store)
    try:
        issued = [_login(store) for _ in range(4)]
        base = datetime.now(UTC) - timedelta(minutes=10)
        for index, token in enumerate(issued):
            _pin_created_at(store, token, base + timedelta(minutes=index))
        # Rows created before the bound are not swept at startup.
        assert len(_active_rows(store, user['user_id'])) == 4

        store._MAX_ACTIVE_SESSIONS_PER_USER = 2
        newest = _login(store)
        _pin_created_at(store, newest, base + timedelta(minutes=10))

        assert len(_active_rows(store, user['user_id'])) == 2
        assert store.get_session_user(issued[0]) is None
        assert store.get_session_user(issued[1]) is None
        assert store.get_session_user(issued[2]) is None
        assert store.get_session_user(issued[3]) is not None
        assert store.get_session_user(newest) is not None
    finally:
        store.close()


def test_self_service_writes_reject_a_session_invalidated_while_queued(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'queued-session-check.db'))
    user = _create_user(store)
    caller = _login(store)
    target = _login(store)
    target_id = next(
        session['session_id']
        for session in store.list_own_sessions(user['user_id'], current_token=caller)
        if not session['current']
    )
    # The request dependency accepted the token earlier; a concurrent logout
    # revokes it before the queued threadpool write runs.
    assert store.revoke_session(caller)
    try:
        with pytest.raises(BusinessSessionInvalidError):
            store.revoke_own_session(user['user_id'], target_id, current_token=caller)
        assert store.get_session_user(target) is not None

        with pytest.raises(BusinessSessionInvalidError):
            store.revoke_other_sessions(user['user_id'], current_token=caller)
        assert store.get_session_user(target) is not None

        with pytest.raises(BusinessSessionInvalidError):
            store.change_own_password(
                user['user_id'],
                current_password=PASSWORD,
                new_password=NEW_PASSWORD,
                current_token=caller,
            )
        assert store.create_session(USERNAME, PASSWORD) is not None
        assert store.create_session(USERNAME, NEW_PASSWORD) is None
    finally:
        store.close()


@pytest.mark.parametrize('operation', ['revoke_one', 'revoke_others', 'change_password'])
def test_self_service_checks_expiry_after_acquiring_write_lock(tmp_path, monkeypatch, operation):
    store = BusinessUserStore(str(tmp_path / 'session-write-clock.db'))
    try:
        user_id = _create_user(store)['user_id']
        caller = _login(store)
        target = _login(store)
        target_id = next(
            session['session_id']
            for session in store.list_own_sessions(user_id, current_token=caller)
            if not session['current']
        )
        before = datetime.now(UTC)
        expiry = before + timedelta(seconds=1)
        store._connection.execute(
            'UPDATE business_sessions SET expires_at = ? WHERE token_hash = ?',
            (expiry.isoformat(), store._token_hash(caller)),
        )
        store._connection.commit()

        class WriteClock:
            @staticmethod
            def now(tz: Any) -> datetime:
                return expiry if store._connection.in_transaction else before

        monkeypatch.setattr('graph_service.business.identity.datetime', WriteClock)
        with pytest.raises(BusinessSessionInvalidError):
            if operation == 'revoke_one':
                store.revoke_own_session(user_id, target_id, current_token=caller)
            elif operation == 'revoke_others':
                store.revoke_other_sessions(user_id, current_token=caller)
            else:
                store.change_own_password(
                    user_id,
                    current_password=PASSWORD,
                    new_password=NEW_PASSWORD,
                    current_token=caller,
                )
        assert store.get_session_user(target) is not None
    finally:
        store.close()


def test_self_service_writes_reject_a_deactivated_or_expired_account(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'inactive-session-check.db'))
    user = _create_user(store)
    caller = _login(store)
    target = _login(store)
    target_id = next(
        session['session_id']
        for session in store.list_own_sessions(user['user_id'], current_token=caller)
        if not session['current']
    )
    try:
        # Deactivate without revoking the rows so the account-activity check
        # inside the transaction is what rejects the write.
        store._connection.execute(
            'UPDATE business_users SET is_active = 0 WHERE user_id = ?', (user['user_id'],)
        )
        store._connection.commit()
        with pytest.raises(BusinessSessionInvalidError):
            store.revoke_own_session(user['user_id'], target_id, current_token=caller)
        target_row = store._connection.execute(
            'SELECT revoked_at FROM business_sessions WHERE token_hash = ?',
            (store._token_hash(target),),
        ).fetchone()
        assert target_row['revoked_at'] is None

        store._connection.execute(
            'UPDATE business_users SET is_active = 1 WHERE user_id = ?', (user['user_id'],)
        )
        store._connection.execute(
            'UPDATE business_sessions SET expires_at = ? WHERE token_hash = ?',
            (
                (datetime.now(UTC) - timedelta(minutes=1)).isoformat(),
                store._token_hash(caller),
            ),
        )
        store._connection.commit()
        with pytest.raises(BusinessSessionInvalidError):
            store.revoke_other_sessions(user['user_id'], current_token=caller)
        assert store.get_session_user(target) is not None
    finally:
        store.close()


def test_password_change_rejects_a_session_logged_out_during_verification(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'password-session-race.db'))
    user = _create_user(store)
    current = _login(store)
    other = _login(store)
    verification_started = Event()
    continue_change = Event()
    original_verify = store._verify_password

    def delayed_verify(password: str, encoded: str) -> bool:
        verification_started.set()
        assert continue_change.wait(timeout=10)
        return original_verify(password, encoded)

    store._verify_password = delayed_verify
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            change = executor.submit(
                store.change_own_password,
                user['user_id'],
                current_password=PASSWORD,
                new_password=NEW_PASSWORD,
                current_token=current,
            )
            assert verification_started.wait(timeout=10)
            assert store.revoke_session(current)
            continue_change.set()
            with pytest.raises(BusinessSessionInvalidError):
                change.result(timeout=10)

        assert store.get_session_user(other) is not None
        assert store.create_session(USERNAME, PASSWORD) is not None
        assert store.create_session(USERNAME, NEW_PASSWORD) is None
    finally:
        continue_change.set()
        store._verify_password = original_verify
        store.close()


def test_password_change_rejects_unencodable_text_without_echoing_it(tmp_path):
    store = BusinessUserStore(str(tmp_path / 'password-unicode.db'))
    user = _create_user(store)
    current = _login(store)
    try:
        with pytest.raises(BusinessPasswordPolicyError) as rejected:
            store.change_own_password(
                user['user_id'],
                current_password=PASSWORD,
                new_password='synthetic-unicode-password-\ud800',
                current_token=current,
            )
        assert str(rejected.value) == 'password must contain only valid Unicode text'
        assert '\ud800' not in str(rejected.value)
        assert store.create_session(USERNAME, PASSWORD) is not None
        assert store.create_session(USERNAME, 'synthetic-unicode-password-\ud800') is None
    finally:
        store.close()


def _failing_audit(_payload: dict[str, Any]) -> None:
    raise BusinessAuditPersistenceError('synthetic audit failure')


def test_login_cap_and_self_service_mutations_roll_back_when_audit_fails(tmp_path):
    database_path = str(tmp_path / 'session-audit-rollback.db')
    repository = BusinessRepository(database_path)
    store = BusinessUserStore(database_path, audit_repository=repository)
    store._MAX_ACTIVE_SESSIONS_PER_USER = 1
    user = _create_user(store)
    try:
        first = _login(store)
        with pytest.raises(BusinessAuditPersistenceError):
            store.create_session(USERNAME, PASSWORD, audit_callback=_failing_audit)
        # The failed login kept both its insert and the eviction of the old session rolled back.
        assert store.get_session_user(first) is not None
        assert len(_active_rows(store, user['user_id'])) == 1

        session_id = store.list_own_sessions(user['user_id'], current_token=first)[0]['session_id']
        with pytest.raises(BusinessAuditPersistenceError):
            store.revoke_own_session(
                user['user_id'],
                session_id,
                current_token=first,
                audit_callback=_failing_audit,
            )
        assert store.get_session_user(first) is not None

        with pytest.raises(BusinessAuditPersistenceError):
            store.change_own_password(
                user['user_id'],
                current_password=PASSWORD,
                new_password=NEW_PASSWORD,
                current_token=first,
                audit_callback=_failing_audit,
            )
        assert store.get_session_user(first) is not None
        assert store.create_session(USERNAME, PASSWORD) is not None
        assert store.create_session(USERNAME, NEW_PASSWORD) is None
    finally:
        store.close()
        repository.close()


@pytest.mark.asyncio
async def test_self_service_session_and_password_api_for_normal_user(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    database_path = str(tmp_path / 'self-service-api.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(database_path, audit_repository=repository)
    _create_user(users, 'api-reader')
    other_user = _create_user(users, 'api-other')
    current = _login(users, 'api-reader')
    _login(users, 'api-reader')
    other_token = _login(users, 'api-other')
    other_session = users.list_own_sessions(other_user['user_id'], current_token=other_token)[0]

    app.dependency_overrides[get_business_user_store] = lambda: users
    app.dependency_overrides[get_business_repository] = lambda: repository
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    headers = {'Authorization': f'Bearer {current}'}
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            anonymous = await client.get('/api/v1/auth/sessions')
            not_admin = await client.get('/api/v1/users', headers=headers)
            listed = await client.get('/api/v1/auth/sessions', headers=headers)
            sessions = listed.json()['sessions']
            other_id = next(session['session_id'] for session in sessions if not session['current'])

            foreign = await client.delete(
                f'/api/v1/auth/sessions/{other_session["session_id"]}', headers=headers
            )
            revoked = await client.delete(f'/api/v1/auth/sessions/{other_id}', headers=headers)
            revoked_again = await client.delete(
                f'/api/v1/auth/sessions/{other_id}', headers=headers
            )

            _login(users, 'api-reader')
            revoke_others = await client.post(
                '/api/v1/auth/sessions/revoke-others', headers=headers
            )
            remaining = await client.get('/api/v1/auth/sessions', headers=headers)

            wrong_password = await client.post(
                '/api/v1/auth/password',
                headers=headers,
                json={
                    'current_password': 'wrong-current-password',
                    'new_password': NEW_PASSWORD,
                },
            )
            changed = await client.post(
                '/api/v1/auth/password',
                headers=headers,
                json={'current_password': PASSWORD, 'new_password': NEW_PASSWORD},
            )
            after_change = await client.get('/api/v1/auth/sessions', headers=headers)
            old_login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'api-reader', 'password': PASSWORD},
            )
            new_login = await client.post(
                '/api/v1/auth/login',
                json={'username': 'api-reader', 'password': NEW_PASSWORD},
            )

        assert anonymous.status_code == 401
        assert not_admin.status_code == 403
        assert listed.status_code == 200
        assert listed.json()['total'] == 2
        assert sum(session['current'] for session in sessions) == 1
        assert all(
            set(session) == {'session_id', 'created_at', 'expires_at', 'current'}
            for session in sessions
        )
        assert foreign.status_code == 404
        assert revoked.status_code == 204
        assert revoked_again.status_code == 404
        assert revoke_others.status_code == 200
        assert revoke_others.json() == {'revoked': 1}
        assert remaining.json()['total'] == 1
        assert remaining.json()['sessions'][0]['current'] is True
        assert users.get_session_user(other_token) is not None
        assert wrong_password.status_code == 400
        assert wrong_password.json() == {'detail': 'current password is invalid'}
        assert changed.status_code == 204
        assert after_change.status_code == 200
        assert after_change.json()['total'] == 1
        assert old_login.status_code == 401
        assert new_login.status_code == 200

        audit_rows = [
            dict(row)
            for row in repository._connection.execute(
                'SELECT * FROM audit_events ORDER BY event_id'
            ).fetchall()
        ]
        domain_audit_text = json.dumps(
            [row for row in audit_rows if str(row['action']).startswith('business_')]
        )
        all_audit_text = json.dumps(audit_rows)
        for action in (
            'business_session_revoked',
            'business_sessions_revoked',
            'business_password_changed',
        ):
            assert action in domain_audit_text
        for secret in (
            current,
            other_token,
            PASSWORD,
            NEW_PASSWORD,
            users._token_hash(current),
        ):
            assert secret not in all_audit_text
        # Detailed domain audits never mention another account's session.
        assert other_session['session_id'] not in domain_audit_text
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        users.close()
        repository.close()


@pytest.mark.asyncio
async def test_password_change_validation_response_is_fixed_and_credential_free(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    database_path = str(tmp_path / 'password-validation.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(database_path, audit_repository=repository)
    _create_user(users, 'validation-reader')
    token = _login(users, 'validation-reader')

    app.dependency_overrides[get_business_user_store] = lambda: users
    app.dependency_overrides[get_business_repository] = lambda: repository
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    headers = {'Authorization': f'Bearer {token}'}
    dummy_current = 'dummy-current-credential'
    dummy_new = 'dummy-new-credential-1234'
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            responses = [
                await client.post('/api/v1/auth/password', headers=headers, json=payload)
                for payload in (
                    {},
                    {'current_password': dummy_current},
                    {'current_password': 1234, 'new_password': dummy_new},
                    {
                        'current_password': dummy_current,
                        'new_password': dummy_new,
                        'unexpected': dummy_current,
                    },
                    [],
                )
            ]
            responses.append(
                await client.post(
                    '/api/v1/auth/password',
                    headers={**headers, 'Content-Type': 'application/json'},
                    content=b'null',
                )
            )
            # Lone surrogates are only representable as escaped JSON text.
            unicode_body = json.dumps(
                {
                    'current_password': dummy_current,
                    'new_password': f'{dummy_new}\ud800',
                }
            )
            responses.append(
                await client.post(
                    '/api/v1/auth/password',
                    headers={**headers, 'Content-Type': 'application/json'},
                    content=unicode_body.encode(),
                )
            )
            responses.append(
                await client.post(
                    '/api/v1/auth/password',
                    headers={**headers, 'Content-Type': 'application/json'},
                    content=b'{"current_password":',
                )
            )
            still_valid = await client.get('/api/v1/me', headers=headers)

        for response in responses:
            assert response.status_code == 422
            assert response.json() == {'detail': 'invalid password change request'}
            assert len(response.text) <= 100
            for leaked in (
                dummy_current,
                dummy_new,
                'current_password',
                'new_password',
                'input',
                'ctx',
                'ud800',
            ):
                assert leaked not in response.text
        assert still_valid.status_code == 200
        assert users.create_session('validation-reader', PASSWORD) is not None
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        users.close()
        repository.close()


class _InvalidatingStore:
    """Revoke the caller just before the queued self-service write runs.

    Mirrors the review race: the auth dependency already accepted the bearer
    token, then a concurrent logout lands before the threadpool write.
    """

    def __init__(self, store: BusinessUserStore, caller_token: str) -> None:
        self._store = store
        self._caller_token = caller_token

    def revoke_own_session(self, *args: Any, **kwargs: Any) -> Any:
        self._store.revoke_session(self._caller_token)
        return self._store.revoke_own_session(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)


@pytest.mark.asyncio
async def test_invalidated_session_during_queued_revoke_maps_to_fixed_401(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    database_path = str(tmp_path / 'queued-revoke-401.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(database_path, audit_repository=repository)
    _create_user(users, 'queued-reader')
    caller = _login(users, 'queued-reader')
    target = _login(users, 'queued-reader')
    caller_user = users.get_session_user(caller)
    assert caller_user is not None
    target_id = next(
        session['session_id']
        for session in users.list_own_sessions(caller_user['user_id'], current_token=caller)
        if not session['current']
    )
    proxy = _InvalidatingStore(users, caller)

    app.dependency_overrides[get_business_user_store] = lambda: proxy
    app.dependency_overrides[get_business_repository] = lambda: repository
    monkeypatch.setattr(business_app_module, 'get_business_repository', lambda: repository)
    headers = {'Authorization': f'Bearer {caller}'}
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            response = await client.delete(f'/api/v1/auth/sessions/{target_id}', headers=headers)

        assert response.status_code == 401
        assert response.json() == {'detail': 'business session is invalid or expired'}
        assert response.headers['www-authenticate'] == 'Bearer'
        assert users.get_session_user(target) is not None
    finally:
        app.dependency_overrides.pop(get_business_user_store, None)
        app.dependency_overrides.pop(get_business_repository, None)
        users.close()
        repository.close()
