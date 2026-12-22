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
from graph_service.business.identity import BusinessAuditPersistenceError, BusinessUserStore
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
