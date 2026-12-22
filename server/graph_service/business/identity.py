from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from graph_service.business.repository import BusinessRepository

_SQLITE_NOCASE_TRANSLATION = str.maketrans(
    'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz'
)
LOGIN_AUDIT_ACTION = 'business_login'
LOGIN_AUDIT_OBJECT_REF = '/api/v1/auth/login'
LOGIN_AUDIT_METHOD = 'POST'
LOGIN_AUDIT_OPERATION = 'login'
LOGIN_AUDIT_ANONYMOUS_ACTOR = 'anonymous'
LOGIN_AUDIT_OUTCOME_SUCCESS = 'success'
LOGIN_AUDIT_OUTCOME_INVALID_CREDENTIALS = 'invalid_credentials'
LOGIN_AUDIT_OUTCOME_RATE_LIMITED = 'rate_limited'
_LEGACY_EXAMPLE_BOOTSTRAP_PASSWORD = 'replace-with-a-unique-password-at-least-12-characters'
_LEGACY_EXAMPLE_BOOTSTRAP_MESSAGE = (
    'the example bootstrap password is a published placeholder; configure a unique '
    'BUSINESS_AUTH_BOOTSTRAP_PASSWORD before first start'
)
_LOGIN_AUDIT_OUTCOMES = frozenset(
    {
        LOGIN_AUDIT_OUTCOME_SUCCESS,
        LOGIN_AUDIT_OUTCOME_INVALID_CREDENTIALS,
        LOGIN_AUDIT_OUTCOME_RATE_LIMITED,
    }
)
_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS business_users (
        user_id TEXT PRIMARY KEY,
        username TEXT NOT NULL COLLATE NOCASE UNIQUE,
        password_hash TEXT NOT NULL,
        roles_json TEXT NOT NULL,
        corpus_ids_json TEXT,
        graph_scopes_json TEXT,
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS business_sessions (
        token_hash TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES business_users(user_id),
        created_at TEXT NOT NULL,
        expires_at TEXT NOT NULL,
        revoked_at TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS business_sessions_user_id
        ON business_sessions(user_id, expires_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS business_login_attempts (
        bucket_hash TEXT PRIMARY KEY,
        window_started_at TEXT NOT NULL,
        failed_attempts INTEGER NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
        pending_attempts INTEGER NOT NULL DEFAULT 0 CHECK (pending_attempts >= 0)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS business_login_attempts_window
        ON business_login_attempts(window_started_at)
    """,
)


@dataclass(frozen=True)
class LoginAttemptReservation:
    buckets: tuple[tuple[str, str, bool], ...]


class BusinessAuditPersistenceError(RuntimeError):
    """Raised when a required business audit event cannot be persisted."""


class BusinessUserStore:
    """Persistent account and revocable bearer-session storage."""

    _SCRYPT_N = 2**14
    _SCRYPT_R = 8
    _SCRYPT_P = 1
    _SCRYPT_LENGTH = 64
    _LOGIN_WINDOW = timedelta(minutes=15)
    _LOGIN_USER_IP_LIMIT: int = 10
    _LOGIN_IP_LIMIT: int = 30
    _LOGIN_ACCOUNT_LIMIT: int = 30
    _LOGIN_BUCKET_CLEANUP_INTERVAL: int = 64
    _LOGIN_BUCKET_MAX_ROWS: int = 10_000

    def __init__(
        self,
        database_path: str,
        *,
        bootstrap_username: str | None = None,
        bootstrap_password: str | None = None,
        audit_repository: BusinessRepository | None = None,
    ) -> None:
        if audit_repository is not None and audit_repository.database_path != database_path:
            raise ValueError('audit repository must use the user database')
        if database_path != ':memory:':
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._audit_repository = audit_repository
        self._owns_connection = audit_repository is None
        self._connection = (
            audit_repository._connection
            if audit_repository is not None
            else sqlite3.connect(database_path, check_same_thread=False, timeout=30)
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = audit_repository._lock if audit_repository is not None else threading.RLock()
        self._login_attempts_since_cleanup = 0
        try:
            self._connection.execute('PRAGMA foreign_keys = ON')
            self._connection.execute('PRAGMA busy_timeout = 30000')
            if database_path != ':memory:':
                self._enable_wal_mode()
            self._initialize_schema()
            self._bootstrap_user(bootstrap_username, bootstrap_password)
        except Exception:
            if self._owns_connection:
                self._connection.close()
            raise

    def _enable_wal_mode(self) -> None:
        deadline = time.monotonic() + 30
        while True:
            try:
                self._connection.execute('PRAGMA journal_mode = WAL')
                return
            except sqlite3.OperationalError as error:
                message = str(error).lower()
                if ('locked' not in message and 'busy' not in message) or (
                    time.monotonic() >= deadline
                ):
                    raise
                time.sleep(0.01)

    def _initialize_schema(self) -> None:
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                for statement in _SCHEMA_STATEMENTS:
                    self._connection.execute(statement)
                login_attempt_columns = {
                    row['name']
                    for row in self._connection.execute(
                        'PRAGMA table_info(business_login_attempts)'
                    ).fetchall()
                }
                if 'attempts' in login_attempt_columns:
                    self._migrate_legacy_login_attempts()
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def _migrate_legacy_login_attempts(self) -> None:
        self._connection.execute('DROP INDEX IF EXISTS business_login_attempts_window')
        self._connection.execute(
            'ALTER TABLE business_login_attempts RENAME TO business_login_attempts_legacy'
        )
        self._connection.execute(
            'CREATE TABLE business_login_attempts ('
            'bucket_hash TEXT PRIMARY KEY, '
            'window_started_at TEXT NOT NULL, '
            'failed_attempts INTEGER NOT NULL DEFAULT 0 '
            'CHECK (failed_attempts >= 0), '
            'pending_attempts INTEGER NOT NULL DEFAULT 0 '
            'CHECK (pending_attempts >= 0))'
        )
        self._connection.execute(
            'INSERT INTO business_login_attempts '
            '(bucket_hash, window_started_at, failed_attempts, pending_attempts) '
            'SELECT bucket_hash, window_started_at, attempts, 0 '
            'FROM business_login_attempts_legacy'
        )
        self._connection.execute('DROP TABLE business_login_attempts_legacy')
        self._connection.execute(
            'CREATE INDEX business_login_attempts_window '
            'ON business_login_attempts(window_started_at)'
        )

    def close(self) -> None:
        if self._owns_connection:
            with self._lock:
                self._connection.close()

    def record_audit(self, **event: Any) -> None:
        if self._audit_repository is None:
            raise BusinessAuditPersistenceError('audit repository is not configured')
        try:
            self._audit_repository.record_audit(commit=False, **event)
        except Exception as error:
            raise BusinessAuditPersistenceError('user audit record could not be written') from error

    def record_login_audit(
        self,
        *,
        actor: str,
        outcome: str,
        status_code: int,
        commit: bool = True,
    ) -> None:
        if outcome not in _LOGIN_AUDIT_OUTCOMES:
            raise ValueError('unsupported business login audit outcome')
        if not actor:
            raise ValueError('business login audit actor must be non-empty')
        expected_status = 200 if outcome == LOGIN_AUDIT_OUTCOME_SUCCESS else 401
        if status_code != expected_status:
            raise ValueError('business login audit status does not match outcome')
        event: dict[str, Any] = {
            'actor': actor,
            'action': LOGIN_AUDIT_ACTION,
            'object_ref': LOGIN_AUDIT_OBJECT_REF,
            'method': LOGIN_AUDIT_METHOD,
            'status_code': status_code,
            'details': {
                'operation': LOGIN_AUDIT_OPERATION,
                'outcome': outcome,
            },
        }
        if not commit:
            self.record_audit(**event)
            return
        try:
            with self._lock:
                self._connection.execute('BEGIN IMMEDIATE')
                try:
                    self.record_audit(**event)
                    self._connection.commit()
                except BaseException:
                    if self._connection.in_transaction:
                        self._connection.rollback()
                    raise
        except BusinessAuditPersistenceError:
            raise
        except Exception as error:
            raise BusinessAuditPersistenceError('user audit record could not be written') from error

    def has_users(self) -> bool:
        with self._lock:
            return (
                self._connection.execute('SELECT 1 FROM business_users LIMIT 1').fetchone()
                is not None
            )

    @staticmethod
    def _password_hash(password: str) -> str:
        salt = secrets.token_bytes(16)
        derived = hashlib.scrypt(
            password.encode('utf-8'),
            salt=salt,
            n=BusinessUserStore._SCRYPT_N,
            r=BusinessUserStore._SCRYPT_R,
            p=BusinessUserStore._SCRYPT_P,
            dklen=BusinessUserStore._SCRYPT_LENGTH,
        )
        return '$'.join(
            (
                'scrypt',
                str(BusinessUserStore._SCRYPT_N),
                str(BusinessUserStore._SCRYPT_R),
                str(BusinessUserStore._SCRYPT_P),
                base64.urlsafe_b64encode(salt).decode('ascii'),
                base64.urlsafe_b64encode(derived).decode('ascii'),
            )
        )

    @staticmethod
    def _verify_password(password: str, encoded: str) -> bool:
        try:
            scheme, n, r, p, salt_text, expected_text = encoded.split('$')
            if scheme != 'scrypt':
                return False
            salt = base64.urlsafe_b64decode(salt_text.encode('ascii'))
            expected = base64.urlsafe_b64decode(expected_text.encode('ascii'))
            actual = hashlib.scrypt(
                password.encode('utf-8'),
                salt=salt,
                n=int(n),
                r=int(r),
                p=int(p),
                dklen=len(expected),
            )
            return hmac.compare_digest(actual, expected)
        except (ValueError, TypeError, UnicodeError):
            return False

    @staticmethod
    def _token_hash(token: str) -> str:
        return hashlib.sha256(token.encode('utf-8')).hexdigest()

    @staticmethod
    def _user_from_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            'user_id': row['user_id'],
            'username': row['username'],
            'subject': row['username'],
            'roles': json.loads(row['roles_json']),
            'corpus_ids': json.loads(row['corpus_ids_json'])
            if row['corpus_ids_json'] is not None
            else None,
            'graph_scopes': json.loads(row['graph_scopes_json'])
            if row['graph_scopes_json'] is not None
            else None,
            'is_active': bool(row['is_active']),
            'created_at': row['created_at'],
            'updated_at': row['updated_at'],
        }

    def _bootstrap_user(self, username: str | None, password: str | None) -> None:
        if bool(username) != bool(password):
            raise ValueError('both bootstrap username and password must be configured')
        if not username or not password or self.has_users():
            return
        # Older copies of the deployment template shipped this published value.
        # Reject only that exact placeholder on an empty user table: ordinary
        # secrets, existing users, and stored password hashes are never touched.
        if password == _LEGACY_EXAMPLE_BOOTSTRAP_PASSWORD:
            raise ValueError(_LEGACY_EXAMPLE_BOOTSTRAP_MESSAGE)
        normalized_username = username.strip()
        if len(normalized_username) < 3 or len(normalized_username) > 64:
            raise ValueError('username must be between 3 and 64 characters')
        if len(password) < 12 or len(password) > 1024:
            raise ValueError('password must be between 12 and 1024 characters')
        now = datetime.now(UTC).isoformat()
        user_id = str(uuid4())
        password_hash = self._password_hash(password)
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                existing = self._connection.execute(
                    'SELECT 1 FROM business_users LIMIT 1'
                ).fetchone()
                if existing is not None:
                    self._connection.rollback()
                    return
                self._connection.execute(
                    'INSERT INTO business_users '
                    '(user_id, username, password_hash, roles_json, corpus_ids_json, '
                    'graph_scopes_json, is_active, created_at, updated_at) '
                    'VALUES (?, ?, ?, ?, NULL, NULL, 1, ?, ?)',
                    (
                        user_id,
                        normalized_username,
                        password_hash,
                        json.dumps(['system_admin']),
                        now,
                        now,
                    ),
                )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def create_user(
        self,
        *,
        username: str,
        password: str,
        roles: list[str],
        corpus_ids: set[str] | None,
        graph_scopes: set[str] | None,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        normalized_username = username.strip()
        if len(normalized_username) < 3 or len(normalized_username) > 64:
            raise ValueError('username must be between 3 and 64 characters')
        if len(password) < 12 or len(password) > 1024:
            raise ValueError('password must be between 12 and 1024 characters')
        if not roles:
            raise ValueError('at least one role is required')
        now = datetime.now(UTC).isoformat()
        user_id = str(uuid4())
        password_hash = self._password_hash(password)
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                try:
                    self._connection.execute(
                        'INSERT INTO business_users '
                        '(user_id, username, password_hash, roles_json, corpus_ids_json, '
                        'graph_scopes_json, is_active, created_at, updated_at) '
                        'VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)',
                        (
                            user_id,
                            normalized_username,
                            password_hash,
                            json.dumps(sorted(set(roles))),
                            json.dumps(sorted(corpus_ids)) if corpus_ids is not None else None,
                            json.dumps(sorted(graph_scopes)) if graph_scopes is not None else None,
                            now,
                            now,
                        ),
                    )
                except sqlite3.IntegrityError as error:
                    raise ValueError('username already exists') from error
                row = self._connection.execute(
                    'SELECT * FROM business_users WHERE user_id = ?', (user_id,)
                ).fetchone()
                user = self._user_from_row(row)
                if audit_callback is not None:
                    audit_callback(user)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return user

    def list_users(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                'SELECT * FROM business_users ORDER BY username COLLATE NOCASE'
            ).fetchall()
        return [self._user_from_row(row) for row in rows]

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                'SELECT * FROM business_users WHERE user_id = ?', (user_id,)
            ).fetchone()
        return self._user_from_row(row) if row else None

    def update_user(
        self,
        user_id: str,
        updates: dict[str, Any],
        *,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any] | None:
        allowed = {'roles', 'corpus_ids', 'graph_scopes', 'is_active', 'password'}
        if not updates or set(updates) - allowed:
            raise ValueError('user update contains unsupported or missing fields')
        if 'roles' in updates and not updates['roles']:
            raise ValueError('at least one role is required')
        if 'password' in updates and not 12 <= len(updates['password']) <= 1024:
            raise ValueError('password must be between 12 and 1024 characters')
        assignments: list[str] = []
        values: list[Any] = []
        for key, column in (
            ('roles', 'roles_json'),
            ('corpus_ids', 'corpus_ids_json'),
            ('graph_scopes', 'graph_scopes_json'),
        ):
            if key in updates:
                value = updates[key]
                assignments.append(f'{column} = ?')
                values.append(json.dumps(sorted(set(value))) if value is not None else None)
        if 'is_active' in updates:
            assignments.append('is_active = ?')
            values.append(int(updates['is_active']))
        if 'password' in updates:
            assignments.append('password_hash = ?')
            values.append(self._password_hash(updates['password']))
        assignments.append('updated_at = ?')
        values.append(datetime.now(UTC).isoformat())
        values.append(user_id)

        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                if 'roles' in updates or updates.get('is_active') is False:
                    target = self.get_user(user_id)
                    if target is None:
                        self._connection.rollback()
                        return None
                    target_roles = updates.get('roles', target['roles'])
                    target_active = updates.get('is_active', target['is_active'])
                    removes_admin = 'system_admin' in target['roles'] and (
                        'system_admin' not in target_roles or not target_active
                    )
                    if removes_admin:
                        admin_rows = self._connection.execute(
                            'SELECT roles_json FROM business_users WHERE is_active = 1 '
                            'AND user_id != ?',
                            (user_id,),
                        ).fetchall()
                        active_admins = sum(
                            'system_admin' in json.loads(row['roles_json']) for row in admin_rows
                        )
                        if active_admins == 0:
                            raise ValueError(
                                'the last active system administrator cannot be removed'
                            )
                cursor = self._connection.execute(
                    f'UPDATE business_users SET {", ".join(assignments)} WHERE user_id = ?',
                    values,
                )
                if cursor.rowcount != 1:
                    self._connection.rollback()
                    return None
                if 'password' in updates or updates.get('is_active') is False:
                    self._connection.execute(
                        'UPDATE business_sessions SET revoked_at = ? '
                        'WHERE user_id = ? AND revoked_at IS NULL',
                        (datetime.now(UTC).isoformat(), user_id),
                    )
                row = self._connection.execute(
                    'SELECT * FROM business_users WHERE user_id = ?', (user_id,)
                ).fetchone()
                user = self._user_from_row(row)
                if audit_callback is not None:
                    audit_callback(user)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return user

    def create_session(
        self,
        username: str,
        password: str,
        *,
        ttl_seconds: int = 43200,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[str, datetime] | None:
        normalized_username = username.strip()
        with self._lock:
            row = self._connection.execute(
                'SELECT * FROM business_users WHERE username = ? COLLATE NOCASE',
                (normalized_username,),
            ).fetchone()
        dummy_hash = getattr(self, '_dummy_password_hash', None)
        if dummy_hash is None:
            self._dummy_password_hash = self._password_hash(secrets.token_urlsafe(32))
            dummy_hash = self._dummy_password_hash
        valid_password = self._verify_password(
            password, row['password_hash'] if row else dummy_hash
        )
        if row is None or not row['is_active'] or not valid_password:
            return None
        token = secrets.token_urlsafe(48)
        created_at = datetime.now(UTC)
        expires_at = created_at + timedelta(seconds=ttl_seconds)
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                current = self._connection.execute(
                    'SELECT * FROM business_users WHERE user_id = ?',
                    (row['user_id'],),
                ).fetchone()
                if (
                    current is None
                    or not current['is_active']
                    or not hmac.compare_digest(current['password_hash'], row['password_hash'])
                ):
                    self._connection.rollback()
                    return None
                self._connection.execute(
                    'INSERT INTO business_sessions (token_hash, user_id, created_at, expires_at) '
                    'VALUES (?, ?, ?, ?)',
                    (
                        self._token_hash(token),
                        row['user_id'],
                        created_at.isoformat(),
                        expires_at.isoformat(),
                    ),
                )
                if audit_callback is not None:
                    audit_callback(self._user_from_row(current))
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return token, expires_at

    @staticmethod
    def _login_bucket_hash(kind: str, value: str) -> str:
        return hashlib.sha256(f'{kind}\0{value}'.encode()).hexdigest()

    def begin_login_attempt(
        self, username: str, remote_address: str
    ) -> LoginAttemptReservation | None:
        """Reserve capacity before password verification to bound concurrent checks."""
        now = datetime.now(UTC)
        now_text = now.isoformat()
        cutoff_text = (now - self._LOGIN_WINDOW).isoformat()
        normalized_address = remote_address.strip() or 'unknown'
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                if self._login_attempts_since_cleanup >= self._LOGIN_BUCKET_CLEANUP_INTERVAL:
                    self._connection.execute(
                        'DELETE FROM business_login_attempts WHERE window_started_at < ?',
                        (cutoff_text,),
                    )
                    self._login_attempts_since_cleanup = 0
                account = self._connection.execute(
                    'SELECT username FROM business_users WHERE username = ? COLLATE NOCASE',
                    (username.strip(),),
                ).fetchone()
                normalized_username = (
                    account['username']
                    if account
                    else username.strip().translate(_SQLITE_NOCASE_TRANSLATION)
                )
                buckets = (
                    (
                        self._login_bucket_hash('address', normalized_address),
                        self._LOGIN_IP_LIMIT,
                        False,
                    ),
                    (
                        self._login_bucket_hash(
                            'address-user', f'{normalized_address}\0{normalized_username}'
                        ),
                        self._LOGIN_USER_IP_LIMIT,
                        True,
                    ),
                    (
                        self._login_bucket_hash('account', normalized_username),
                        self._LOGIN_ACCOUNT_LIMIT,
                        True,
                    ),
                )
                rows = {
                    row['bucket_hash']: row
                    for row in self._connection.execute(
                        'SELECT bucket_hash, window_started_at, failed_attempts, pending_attempts '
                        'FROM business_login_attempts WHERE bucket_hash IN (?, ?, ?)',
                        tuple(bucket_hash for bucket_hash, _, _ in buckets),
                    ).fetchall()
                }
                for bucket_hash, limit, _ in buckets:
                    row = rows.get(bucket_hash)
                    if (
                        row is not None
                        and row['window_started_at'] >= cutoff_text
                        and row['failed_attempts'] + row['pending_attempts'] >= limit
                    ):
                        self._connection.rollback()
                        return None

                missing_buckets = sum(
                    1
                    for bucket_hash, _, _ in buckets
                    if bucket_hash not in rows
                    or rows[bucket_hash]['window_started_at'] < cutoff_text
                )
                active_bucket_count = self._connection.execute(
                    'SELECT COUNT(*) FROM business_login_attempts WHERE window_started_at >= ?',
                    (cutoff_text,),
                ).fetchone()[0]
                if active_bucket_count + missing_buckets > self._LOGIN_BUCKET_MAX_ROWS:
                    self._connection.rollback()
                    return None

                reserved_buckets: list[tuple[str, str, bool]] = []
                for bucket_hash, _, reset_on_success in buckets:
                    row = rows.get(bucket_hash)
                    if row is None or row['window_started_at'] < cutoff_text:
                        self._connection.execute(
                            'INSERT INTO business_login_attempts '
                            '(bucket_hash, window_started_at, failed_attempts, pending_attempts) '
                            'VALUES (?, ?, 0, 1) '
                            'ON CONFLICT(bucket_hash) DO UPDATE SET '
                            'window_started_at = excluded.window_started_at, '
                            'failed_attempts = 0, pending_attempts = 1',
                            (bucket_hash, now_text),
                        )
                        bucket_window = now_text
                    else:
                        self._connection.execute(
                            'UPDATE business_login_attempts '
                            'SET pending_attempts = pending_attempts + 1 '
                            'WHERE bucket_hash = ?',
                            (bucket_hash,),
                        )
                        bucket_window = row['window_started_at']
                    reserved_buckets.append((bucket_hash, bucket_window, reset_on_success))
                self._login_attempts_since_cleanup += 1
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return LoginAttemptReservation(tuple(reserved_buckets))

    def finish_login_attempt(
        self, reservation: LoginAttemptReservation, *, succeeded: bool | None
    ) -> None:
        """Release reserved capacity, counting only completed credential failures."""
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                for bucket_hash, window_started_at, reset_on_success in reservation.buckets:
                    self._connection.execute(
                        'UPDATE business_login_attempts '
                        'SET pending_attempts = MAX(pending_attempts - 1, 0), '
                        'failed_attempts = CASE WHEN ? THEN 0 ELSE failed_attempts + ? END '
                        'WHERE bucket_hash = ? AND window_started_at = ? '
                        'AND pending_attempts > 0',
                        (
                            int(succeeded is True and reset_on_success),
                            int(succeeded is False),
                            bucket_hash,
                            window_started_at,
                        ),
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def get_session_user(self, token: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                'SELECT u.* FROM business_sessions s '
                'JOIN business_users u ON u.user_id = s.user_id '
                'WHERE s.token_hash = ? AND s.revoked_at IS NULL AND s.expires_at > ? '
                'AND u.is_active = 1',
                (self._token_hash(token), datetime.now(UTC).isoformat()),
            ).fetchone()
        return self._user_from_row(row) if row else None

    def revoke_session(self, token: str) -> bool:
        with self._lock:
            cursor = self._connection.execute(
                'UPDATE business_sessions SET revoked_at = ? '
                'WHERE token_hash = ? AND revoked_at IS NULL',
                (datetime.now(UTC).isoformat(), self._token_hash(token)),
            )
            self._connection.commit()
        return cursor.rowcount == 1
