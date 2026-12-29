from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from graph_service.business.auth import BusinessRole
from graph_service.business.auth_router import UserCreateRequest, UserUpdateRequest
from graph_service.business.identity import (
    MAX_USER_SCOPE_ENTRIES,
    MAX_USER_SCOPE_ENTRY_LENGTH,
    BusinessUserStore,
)

LEGACY_IDENTITY_SCHEMA = """
CREATE TABLE business_users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL COLLATE NOCASE UNIQUE,
    password_hash TEXT NOT NULL,
    roles_json TEXT NOT NULL,
    corpus_ids_json TEXT,
    graph_scopes_json TEXT,
    is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE business_sessions (
    token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES business_users(user_id),
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT
);
"""


def _seed_legacy_identity(
    database_path: Path,
    users: tuple[tuple[str, str, str], ...],
    *,
    sessions: tuple[tuple[str, str], ...] = (),
) -> None:
    now = datetime.now(UTC)
    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(LEGACY_IDENTITY_SCHEMA)
        for user_id, username, password in users:
            connection.execute(
                'INSERT INTO business_users VALUES (?, ?, ?, ?, NULL, NULL, 1, ?, ?)',
                (
                    user_id,
                    username,
                    BusinessUserStore._password_hash(password),
                    '["read_only"]',
                    now.isoformat(),
                    now.isoformat(),
                ),
            )
        for token, user_id in sessions:
            connection.execute(
                'INSERT INTO business_sessions VALUES (?, ?, ?, ?, NULL)',
                (
                    BusinessUserStore._token_hash(token),
                    user_id,
                    now.isoformat(),
                    (now + timedelta(hours=1)).isoformat(),
                ),
            )
        connection.commit()
    finally:
        connection.close()


def _create_user(
    store: BusinessUserStore,
    username: str,
    *,
    password: str = 'a-strong-user-password',
    corpus_ids: set[str] | None = None,
    graph_scopes: set[str] | None = None,
) -> dict:
    return store.create_user(
        username=username,
        password=password,
        roles=['read_only'],
        corpus_ids=corpus_ids,
        graph_scopes=graph_scopes,
    )


def _session_user(store: BusinessUserStore, token: str) -> dict:
    user = store.get_session_user(token)
    assert user is not None
    return user


def test_equivalent_usernames_share_one_identity(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'equivalent-usernames.db'))
    try:
        user = _create_user(store, 'Äbcdef', password='a-strong-shared-password')
        for equivalent in ('äbcdef', 'ÄBCDEF', 'A\u0308bcdef'):
            with pytest.raises(ValueError, match='username already exists'):
                _create_user(store, equivalent, password='another-strong-password')

        fullwidth = _create_user(store, 'Ｆullwidth', password='a-strong-fullwidth-password')
        assert fullwidth['username'] == 'Fullwidth'
        with pytest.raises(ValueError, match='username already exists'):
            _create_user(store, 'ｆULLWIDTH', password='another-strong-password')

        session = store.create_session('äBCDEF', 'a-strong-shared-password')
        assert session is not None
        assert _session_user(store, session[0])['user_id'] == user['user_id']
    finally:
        store.close()


@pytest.mark.parametrize(
    'username',
    ('bad\nname', 'bad\x00name', 'bad\tname', 'bad\u200bname', 'good-name\n'),
)
def test_new_usernames_reject_control_and_format_characters(tmp_path, username: str) -> None:
    store = BusinessUserStore(str(tmp_path / 'username-characters.db'))
    try:
        with pytest.raises(ValueError, match='control or formatting'):
            _create_user(store, username)
        assert store.list_users() == []
    finally:
        store.close()


def test_bootstrap_username_is_validated_before_creating_a_user(tmp_path) -> None:
    database_path = str(tmp_path / 'bootstrap-username.db')
    with pytest.raises(ValueError, match='control or formatting'):
        BusinessUserStore(
            database_path,
            bootstrap_username='bad\nadmin',
            bootstrap_password='a-strong-bootstrap-password',
        )
    reopened = BusinessUserStore(database_path)
    try:
        assert not reopened.has_users()
    finally:
        reopened.close()


def test_user_scope_assignments_are_bounded(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'scope-bounds.db'))
    too_many = {f'scope-{index}' for index in range(MAX_USER_SCOPE_ENTRIES + 1)}
    too_long = {'s' * (MAX_USER_SCOPE_ENTRY_LENGTH + 1)}
    try:
        for corpus_ids, graph_scopes in (
            (too_many, None),
            (None, too_many),
            (too_long, None),
            (None, too_long),
        ):
            with pytest.raises(ValueError, match='at most'):
                _create_user(
                    store,
                    'bounded-user',
                    corpus_ids=corpus_ids,
                    graph_scopes=graph_scopes,
                )

        user = _create_user(
            store,
            'bounded-user',
            corpus_ids={f'scope-{index}' for index in range(MAX_USER_SCOPE_ENTRIES)},
            graph_scopes={'g' * MAX_USER_SCOPE_ENTRY_LENGTH},
        )
        assert len(user['corpus_ids']) == MAX_USER_SCOPE_ENTRIES
        assert user['graph_scopes'] == ['g' * MAX_USER_SCOPE_ENTRY_LENGTH]

        with pytest.raises(ValueError, match='at most'):
            store.update_user(user['user_id'], {'graph_scopes': too_many})
        with pytest.raises(ValueError, match='at most'):
            store.update_user(user['user_id'], {'corpus_ids': too_long})
        unchanged = store.get_user(user['user_id'])
        assert unchanged is not None
        assert len(unchanged['corpus_ids']) == MAX_USER_SCOPE_ENTRIES
        assert unchanged['graph_scopes'] == ['g' * MAX_USER_SCOPE_ENTRY_LENGTH]
    finally:
        store.close()


@pytest.mark.parametrize(
    'scope',
    ('bad\x00scope', 'bad\nscope', ' badscope', 'badscope ', 'bad\u200bscope'),
)
def test_user_scope_assignments_reject_control_format_and_edge_whitespace(
    tmp_path, scope: str
) -> None:
    store = BusinessUserStore(str(tmp_path / 'scope-invalid.db'))
    try:
        with pytest.raises(ValueError, match='control or formatting|leading or trailing'):
            _create_user(store, 'invalid-scope-user', corpus_ids={scope})
        with pytest.raises(ValueError, match='control or formatting|leading or trailing'):
            _create_user(store, 'invalid-scope-user-2', graph_scopes={scope})
        assert store.list_users() == []
    finally:
        store.close()


def test_user_scope_assignments_accept_valid_unicode(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'scope-unicode.db'))
    try:
        user = _create_user(
            store,
            'unicode-scope-user',
            corpus_ids={'corpus-甲', 'scope-é'},
            graph_scopes={'graph-Ω'},
        )
        assert sorted(user['corpus_ids']) == ['corpus-甲', 'scope-é']
        assert user['graph_scopes'] == ['graph-Ω']
    finally:
        store.close()


def test_user_request_models_apply_the_same_bounds() -> None:
    too_many = {f'scope-{index}' for index in range(MAX_USER_SCOPE_ENTRIES + 1)}
    too_long = {'s' * (MAX_USER_SCOPE_ENTRY_LENGTH + 1)}
    cases: tuple[dict[str, Any], ...] = (
        {'corpus_ids': too_many},
        {'graph_scopes': too_many},
        {'corpus_ids': too_long},
        {'graph_scopes': too_long},
    )
    for kwargs in cases:
        with pytest.raises(ValidationError):
            UserCreateRequest(
                username='analyst',
                password='a-strong-user-password',
                roles={BusinessRole.READ_ONLY},
                **kwargs,
            )
        with pytest.raises(ValidationError):
            UserUpdateRequest(**kwargs)
    with pytest.raises(ValidationError) as exc:
        UserCreateRequest(
            username='bad\nname',
            password='a-strong-user-password',
            roles={BusinessRole.READ_ONLY},
        )
    assert exc.value.errors(include_input=False)[0]['type'] == 'business_request_limit'

    accepted = UserCreateRequest(
        username='analyst',
        password='a-strong-user-password',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={f'scope-{index}' for index in range(MAX_USER_SCOPE_ENTRIES)},
        graph_scopes={'g' * MAX_USER_SCOPE_ENTRY_LENGTH},
    )
    assert accepted.corpus_ids is not None
    assert len(accepted.corpus_ids) == MAX_USER_SCOPE_ENTRIES
    with pytest.raises(ValidationError):
        UserUpdateRequest.model_validate(
            {'corpus_ids': [' Corpus-A '] * MAX_USER_SCOPE_ENTRIES}
        )


def test_user_request_models_reject_invalid_scope_identifiers() -> None:
    for scope in ('bad\x00scope', 'bad\nscope', ' badscope', 'badscope '):
        with pytest.raises(ValidationError):
            UserCreateRequest(
                username='analyst',
                password='a-strong-user-password',
                roles={BusinessRole.READ_ONLY},
                corpus_ids={scope},
            )
        with pytest.raises(ValidationError):
            UserUpdateRequest(graph_scopes={scope})
    accepted = UserCreateRequest(
        username='analyst',
        password='a-strong-user-password',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'corpus-甲'},
        graph_scopes={'graph-Ω'},
    )
    assert accepted.corpus_ids == {'corpus-甲'}
    assert accepted.graph_scopes == {'graph-Ω'}


def test_new_username_and_login_share_whitespace_normalization(tmp_path) -> None:
    store = BusinessUserStore(str(tmp_path / 'username-normalization.db'))
    try:
        # NFKC expands a spacing diaeresis into a space followed by a combining mark.
        username = '\u00a8analyst'
        user = _create_user(store, username)
        assert user['username'] == '\u0308analyst'
        session = store.create_session(username, 'a-strong-user-password')
        assert session is not None
        assert _session_user(store, session[0])['user_id'] == user['user_id']
    finally:
        store.close()


def test_legacy_equivalent_usernames_are_preserved_without_merging(tmp_path) -> None:
    database_path = tmp_path / 'legacy-equivalent-usernames.db'
    _seed_legacy_identity(
        database_path,
        (
            ('legacy-user-a', 'Äbcdef', 'password-for-legacy-a'),
            ('legacy-user-b', 'äbcdef', 'password-for-legacy-b'),
        ),
        sessions=(('legacy-token-a', 'legacy-user-a'), ('legacy-token-b', 'legacy-user-b')),
    )
    store = BusinessUserStore(str(database_path))
    try:
        listed = {user['user_id']: user for user in store.list_users()}
        assert set(listed) == {'legacy-user-a', 'legacy-user-b'}
        assert listed['legacy-user-a']['username'] == 'Äbcdef'
        assert listed['legacy-user-b']['username'] == 'äbcdef'
        keys = dict(store._connection.execute('SELECT user_id, username_key FROM business_users'))
        assert keys == {'legacy-user-a': None, 'legacy-user-b': None}

        assert _session_user(store, 'legacy-token-a')['user_id'] == 'legacy-user-a'
        assert _session_user(store, 'legacy-token-b')['user_id'] == 'legacy-user-b'

        session_a = store.create_session('Äbcdef', 'password-for-legacy-a')
        session_b = store.create_session('äbcdef', 'password-for-legacy-b')
        assert session_a is not None
        assert session_b is not None
        assert _session_user(store, session_a[0])['user_id'] == 'legacy-user-a'
        assert _session_user(store, session_b[0])['user_id'] == 'legacy-user-b'

        # A composed equivalent is ambiguous, so no account is guessed.
        assert store.create_session('A\u0308bcdef', 'password-for-legacy-a') is None
        assert store.create_session('A\u0308bcdef', 'password-for-legacy-b') is None
        with pytest.raises(ValueError, match='username already exists'):
            _create_user(store, 'ÄBCDEF')

        assert _create_user(store, 'unrelated-user')['username'] == 'unrelated-user'
    finally:
        store.close()

    # A later startup must not "resolve" the ambiguity by assigning a key.
    reopened = BusinessUserStore(str(database_path))
    try:
        assert dict(
            reopened._connection.execute(
                'SELECT user_id, username_key FROM business_users '
                "WHERE user_id IN ('legacy-user-a', 'legacy-user-b')"
            )
        ) == {'legacy-user-a': None, 'legacy-user-b': None}
        assert _session_user(reopened, 'legacy-token-a')['user_id'] == 'legacy-user-a'
        assert _session_user(reopened, 'legacy-token-b')['user_id'] == 'legacy-user-b'
    finally:
        reopened.close()


def test_unique_legacy_username_is_backfilled_and_matched_by_equivalent_login(
    tmp_path,
) -> None:
    database_path = tmp_path / 'legacy-unique-username.db'
    _seed_legacy_identity(database_path, (('legacy-user', 'Äbcdef', 'legacy-password'),))
    store = BusinessUserStore(str(database_path))
    try:
        row = store._connection.execute(
            'SELECT username, username_key FROM business_users WHERE user_id = ?',
            ('legacy-user',),
        ).fetchone()
        assert (row['username'], row['username_key']) == ('Äbcdef', 'äbcdef')

        session = store.create_session('äBCDEF', 'legacy-password')
        assert session is not None
        assert _session_user(store, session[0])['user_id'] == 'legacy-user'
        with pytest.raises(ValueError, match='username already exists'):
            _create_user(store, 'äbcdef')
    finally:
        store.close()


def test_legacy_username_with_control_characters_remains_readable_and_loginable(
    tmp_path,
) -> None:
    database_path = tmp_path / 'legacy-control-username.db'
    _seed_legacy_identity(database_path, (('legacy-user', 'legacy\nname', 'legacy-password'),))
    store = BusinessUserStore(str(database_path))
    try:
        assert [user['username'] for user in store.list_users()] == ['legacy\nname']
        session = store.create_session('legacy\nname', 'legacy-password')
        assert session is not None
        assert _session_user(store, session[0])['user_id'] == 'legacy-user'
    finally:
        store.close()
