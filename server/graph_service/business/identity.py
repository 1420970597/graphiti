"""Persistent business accounts, sessions and login attempt limits.

Usernames have two representations:

- the display name stored in ``business_users.username`` (NFKC normalized and stripped,
  original case preserved), and
- the canonical identity key stored in ``business_users.username_key``
  (NFKC normalized and stripped, then casefolded).

The key is the uniqueness and lookup identity. SQLite's ``NOCASE`` collation
only folds ASCII, so it cannot keep ``Äbcdef`` and ``äbcdef`` apart. The key
column has a unique index; the legacy ``username COLLATE NOCASE UNIQUE``
constraint is kept so existing databases and APIs keep working.

Existing databases are upgraded in place. Every legacy row keeps its
``user_id``, ``username``, password hash and sessions. Rows whose normalized
names are unique receive their key. Rows that would collide keep
``username_key = NULL`` and are never merged, renamed or assigned to each
other: each can still authenticate with its exact stored spelling, while an
ambiguous equivalent spelling fails closed. New accounts cannot take a key
that any legacy row (keyed or ambiguous) would normalize to.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import math
import secrets
import sqlite3
import threading
import time
import unicodedata
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from graph_service.business.credential_validation import is_published_placeholder
from graph_service.business.repository import BusinessRepository
from graph_service.business.secret_provider import environment_secret_provider
from graph_service.config import get_settings

USERNAME_MIN_LENGTH = 3
USERNAME_MAX_LENGTH = 64
# Scope assignments are identifiers, not display names: entries are bounded
# but never stripped, casefolded or otherwise rewritten. The entry bound
# matches document corpus/group identifiers, and the count matches the other
# business scope filters.
MAX_USER_SCOPE_ENTRIES = 100
MAX_USER_SCOPE_ENTRY_LENGTH = 200
# Control, format, surrogate, private-use and unassigned code points have no
# place in a new account name; they are the classic confusable/invisible
# characters. Historical rows are never re-validated against this set.
_DISALLOWED_USERNAME_CATEGORIES = frozenset({'Cc', 'Cf', 'Cs', 'Co', 'Cn'})

LOGIN_AUDIT_ACTION = 'business_login'
LOGIN_AUDIT_OBJECT_REF = '/api/v1/auth/login'
LOGIN_AUDIT_METHOD = 'POST'
LOGIN_AUDIT_OPERATION = 'login'
LOGIN_AUDIT_ANONYMOUS_ACTOR = 'anonymous'
LOGIN_AUDIT_OUTCOME_SUCCESS = 'success'
LOGIN_AUDIT_OUTCOME_INVALID_CREDENTIALS = 'invalid_credentials'
LOGIN_AUDIT_OUTCOME_RATE_LIMITED = 'rate_limited'
_PUBLISHED_BOOTSTRAP_PLACEHOLDER_MESSAGE = (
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
        username_key TEXT,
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
        session_id TEXT,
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
    CREATE INDEX IF NOT EXISTS business_sessions_expires_at
        ON business_sessions(expires_at, token_hash)
    """,
    """
    CREATE INDEX IF NOT EXISTS business_sessions_revoked_at
        ON business_sessions(revoked_at, token_hash) WHERE revoked_at IS NOT NULL
    """,
    """
    CREATE TABLE IF NOT EXISTS business_login_attempts (
        bucket_hash TEXT PRIMARY KEY,
        window_started_at TEXT NOT NULL,
        failed_attempts INTEGER NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
        pending_attempts INTEGER NOT NULL DEFAULT 0 CHECK (pending_attempts >= 0),
        cooldown_until TEXT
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


def normalize_username(username: str) -> str:
    """Return the canonical identity key for a username.

    NFKC folds compatibility equivalents (full-width forms, ligatures and
    combining sequences) and casefold folds case in every script, so
    ``Straße`` and ``STRASSE`` share one key. The key is internal: the API
    keeps exposing the stored display name.
    """

    return _normalize_username_display(username).casefold()


def _normalize_username_display(username: str) -> str:
    return unicodedata.normalize('NFKC', username).strip()


def _normalize_login_source(source_address: str) -> str:
    """Return one stable identity for a verified client address.

    The caller resolves the address at the trusted proxy boundary before
    calling the store; forwarding headers are never read here. IPv4-mapped
    IPv6 addresses collapse to their IPv4 form and IPv6 text is compressed, so
    equivalent spellings share one bucket. Anything that is not an address,
    including an IPv6 zone id (host-local routing state, not client identity),
    maps to the shared ``unknown`` bucket instead of becoming an unbounded
    caller-controlled key. Every client behind one NAT or outer proxy shares
    that source bucket, while the account-plus-source bucket still isolates
    each account.
    """

    candidate = source_address.strip()
    if not candidate:
        return 'unknown'
    try:
        address = ipaddress.ip_address(candidate)
    except ValueError:
        return 'unknown'
    if getattr(address, 'scope_id', None) is not None:
        return 'unknown'
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return str(address)


def _has_disallowed_username_characters(value: str) -> bool:
    return any(
        unicodedata.category(character) in _DISALLOWED_USERNAME_CATEGORIES for character in value
    )


def validate_new_username(username: str) -> str:
    """Validate a username being created and return its NFKC display form.

    Only new rows go through this: historical accounts are never
    re-validated, so stored names with legacy characters stay readable and
    usable.
    """

    if _has_disallowed_username_characters(username):
        raise ValueError('username must not contain control or formatting characters')
    display_name = _normalize_username_display(username)
    if _has_disallowed_username_characters(display_name):
        raise ValueError('username must not contain control or formatting characters')
    if not USERNAME_MIN_LENGTH <= len(display_name) <= USERNAME_MAX_LENGTH:
        raise ValueError(
            f'username must be between {USERNAME_MIN_LENGTH} and {USERNAME_MAX_LENGTH} characters'
        )
    return display_name


def validate_scope_identifier(value: object, *, field_name: str) -> str:
    """Validate one scope/corpus/group identifier without rewriting it.

    Scope identifiers are used in logs, audit object_ref values and graph
    filters, so they share the username character-category standard: no
    control or formatting characters and no leading or trailing whitespace.
    Legitimate Unicode and the documented length bound remain accepted.
    """

    if not isinstance(value, str):
        raise ValueError(f'{field_name} must be a string')
    if not value:
        raise ValueError(f'{field_name} must be non-empty')
    if len(value) > MAX_USER_SCOPE_ENTRY_LENGTH:
        raise ValueError(f'{field_name} must be at most {MAX_USER_SCOPE_ENTRY_LENGTH} characters')
    if _has_disallowed_username_characters(value):
        raise ValueError(f'{field_name} must not contain control or formatting characters')
    if value != value.strip():
        raise ValueError(f'{field_name} must not have leading or trailing whitespace')
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as error:
        raise ValueError(f'{field_name} must contain only valid Unicode text') from error
    return value


def validate_scope_assignment(values: Collection[object] | None, *, field_name: str) -> None:
    """Bound a new corpus/graph scope assignment without rewriting identifiers."""

    if values is None:
        return
    if len(values) > MAX_USER_SCOPE_ENTRIES:
        raise ValueError(f'{field_name} must contain at most {MAX_USER_SCOPE_ENTRIES} entries')
    for value in values:
        if not isinstance(value, str):
            raise ValueError(f'{field_name} entries must be strings')
        if not value:
            raise ValueError(f'{field_name} entries must be non-empty')
        if len(value) > MAX_USER_SCOPE_ENTRY_LENGTH:
            raise ValueError(
                f'{field_name} entries must be at most {MAX_USER_SCOPE_ENTRY_LENGTH} characters'
            )
        if _has_disallowed_username_characters(value):
            raise ValueError(
                f'{field_name} entries must not contain control or formatting characters'
            )
        if value != value.strip():
            raise ValueError(f'{field_name} entries must not have leading or trailing whitespace')
        try:
            value.encode('utf-8')
        except UnicodeEncodeError as error:
            raise ValueError(
                f'{field_name} entries must contain only valid Unicode text'
            ) from error


class BusinessAuditPersistenceError(RuntimeError):
    """Raised when a required business audit event cannot be persisted."""


class BusinessSessionInvalidError(RuntimeError):
    """The caller's own session ended before a queued self-service write ran.

    The request dependency validates the bearer token on the event loop, but
    the write then runs on the threadpool. A concurrent logout, account
    deactivation, eviction or expiry can invalidate the session in between, so
    each self-service write re-checks it inside its own SQLite transaction.
    """


class BusinessPasswordPolicyError(ValueError):
    """A self-service password was rejected by the fixed password policy.

    Messages are fixed text and never embed the rejected value or a codec
    error, so the API can return them without echoing credentials.
    """


class BusinessLoginThrottled(RuntimeError):
    """The verified login source has exhausted its bounded attempt budget.

    ``retry_after_seconds`` is always a positive integer bounded by the login
    window, so the API can return it as a numeric ``Retry-After`` without
    exposing bucket identities or window start times.
    """

    def __init__(self, retry_after_seconds: int) -> None:
        super().__init__('too many login attempts')
        self.retry_after_seconds = retry_after_seconds


class BusinessUserStore:
    """Persistent account and revocable bearer-session storage.

    Each account has at most ``_MAX_ACTIVE_SESSIONS_PER_USER`` usable sessions.
    A successful login inserts its session and revokes the oldest active
    sessions (ordered by ``created_at``, then ``token_hash``) in the same
    ``BEGIN IMMEDIATE`` transaction, so concurrent logins serialize and can
    never exceed the cap. Expired or revoked rows do not consume capacity and
    the session that was just issued is never evicted. Self-service session
    revocation may end the caller's own current session; a self-service
    password change keeps the caller's current session and revokes their other
    active sessions.

    The cap is enforced at issuance, not by a startup sweep: an account that
    already has more usable sessions than the cap (for example legacy data
    created before the bound) keeps them until its next successful login,
    which trims the excess to the cap inside the same transaction. Each
    self-service write also re-checks the caller's session inside its write
    transaction, because the request dependency's check can be stale by the
    time the queued threadpool work runs.

    Login attempts are bounded per verified source address and per canonical
    account plus source address. There is deliberately no account-only
    bucket, so failures from other sources can never lock the real owner out.
    A shared source (NAT or one outer proxy that hides client addresses)
    shares the source budget; the account-plus-source budget still isolates
    each account. A pair with repeated completed failures also waits a short,
    capped pause that grows with the failure streak, so guessing slows down
    before the hard window limit is reached. Rejected attempts raise
    ``BusinessLoginThrottled`` with a bounded retry delay, and bucket rows are
    capped, hashed and expired on a fixed cadence so a request can neither grow
    storage without bound nor choose its own source identity through a
    forwarding header.
    """

    _SCRYPT_N = 2**14
    _SCRYPT_R = 8
    _SCRYPT_P = 1
    _SCRYPT_LENGTH = 64
    _MAX_ACTIVE_SESSIONS_PER_USER: int = 10
    _LOGIN_WINDOW = timedelta(minutes=15)
    # One verified source address may start this many login attempts per
    # window, across every username. A shared NAT egress is one source.
    _LOGIN_SOURCE_LIMIT: int = 30
    # One canonical account from one verified source may start this many
    # attempts per window. A successful login clears this pair.
    _LOGIN_ACCOUNT_SOURCE_LIMIT: int = 10
    # A pair that keeps failing waits a short, growing pause before its next
    # password check. The first two completed failures keep the generic 401;
    # from the third failure the pause starts at 5 seconds and doubles up to
    # one minute. This is rejection-style backpressure: the request answers 429
    # with the same fixed body as the hard window limit, and nothing sleeps or
    # holds a thread while waiting. A rejected request never extends a pause,
    # the hard limits above still apply, and a successful login clears both the
    # failure count and the pause for that pair.
    _LOGIN_COOLDOWN_START_FAILURES: int = 3
    _LOGIN_COOLDOWN_BASE_SECONDS: int = 5
    _LOGIN_COOLDOWN_MAX_SECONDS: int = 60
    _LOGIN_BUCKET_CLEANUP_INTERVAL: int = 64
    _LOGIN_BUCKET_MAX_ROWS: int = 10_000
    _LOGIN_RETRY_AFTER_MAX: int = int(_LOGIN_WINDOW.total_seconds())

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
            audit_repository.connection
            if audit_repository is not None
            else sqlite3.connect(database_path, check_same_thread=False, timeout=30)
        )
        self._connection.row_factory = sqlite3.Row
        self._lock = audit_repository.lock if audit_repository is not None else threading.RLock()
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
                self._migrate_username_keys()
                self._migrate_session_ids()
                login_attempt_columns = {
                    row['name']
                    for row in self._connection.execute(
                        'PRAGMA table_info(business_login_attempts)'
                    ).fetchall()
                }
                if 'attempts' in login_attempt_columns:
                    self._migrate_legacy_login_attempts()
                    login_attempt_columns = {
                        row['name']
                        for row in self._connection.execute(
                            'PRAGMA table_info(business_login_attempts)'
                        ).fetchall()
                    }
                if 'cooldown_until' not in login_attempt_columns:
                    # Nullable with no backfill: existing rows simply have no
                    # pause, and the next completed failure may set one.
                    self._connection.execute(
                        'ALTER TABLE business_login_attempts ADD COLUMN cooldown_until TEXT'
                    )
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise

    def _migrate_username_keys(self) -> None:
        """Add and populate the canonical username key for an existing database.

        Runs inside the schema transaction so concurrent initializers serialize.
        The backfill never changes a stored username, user id, password hash or
        session; equivalent legacy names simply keep a NULL key.
        """

        user_columns = {
            row['name']
            for row in self._connection.execute('PRAGMA table_info(business_users)').fetchall()
        }
        if 'username_key' not in user_columns:
            self._connection.execute('ALTER TABLE business_users ADD COLUMN username_key TEXT')
            self._backfill_username_keys()
        self._connection.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS business_users_username_key '
            'ON business_users(username_key)'
        )

    def _backfill_username_keys(self) -> None:
        rows = self._connection.execute('SELECT user_id, username FROM business_users').fetchall()
        keys = {row['user_id']: normalize_username(row['username']) for row in rows}
        key_counts = Counter(keys.values())
        self._connection.executemany(
            'UPDATE business_users SET username_key = ? WHERE user_id = ?',
            [
                (key if key and key_counts[key] == 1 else None, user_id)
                for user_id, key in keys.items()
            ],
        )

    def _migrate_session_ids(self) -> None:
        """Add the opaque public session id to an existing session table.

        Legacy rows receive a random id once; the id is a descriptor, not a
        credential, and the bearer token hash is never exposed. Runs inside the
        schema transaction so concurrent initializers serialize.
        """

        session_columns = {
            row['name']
            for row in self._connection.execute('PRAGMA table_info(business_sessions)').fetchall()
        }
        if 'session_id' not in session_columns:
            self._connection.execute('ALTER TABLE business_sessions ADD COLUMN session_id TEXT')
        self._connection.execute(
            'UPDATE business_sessions SET session_id = lower(hex(randomblob(16))) '
            "WHERE session_id IS NULL OR session_id = ''"
        )
        self._connection.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS business_sessions_session_id '
            'ON business_sessions(session_id)'
        )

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
        target: str | None = None,
        source: str | None = None,
        commit: bool = True,
    ) -> None:
        """Record one login outcome in the restricted append-only audit trail.

        Successful logins identify the authenticated account through ``actor``
        (its user id) and keep the original compact details contract. Failed and
        rate-limited logins have no authenticated actor, so they additionally
        require the attempted account ``target`` and the trusted request
        ``source``. Both values are normalized with the same canonical username
        and login-source rules used by the throttle buckets; passwords, tokens,
        cookies and raw request payloads are never accepted here.
        """

        if outcome not in _LOGIN_AUDIT_OUTCOMES:
            raise ValueError('unsupported business login audit outcome')
        if not actor:
            raise ValueError('business login audit actor must be non-empty')
        expected_status = {
            LOGIN_AUDIT_OUTCOME_SUCCESS: 200,
            LOGIN_AUDIT_OUTCOME_INVALID_CREDENTIALS: 401,
            LOGIN_AUDIT_OUTCOME_RATE_LIMITED: 429,
        }[outcome]
        if status_code != expected_status:
            raise ValueError('business login audit status does not match outcome')
        requires_attempt_details = outcome in {
            LOGIN_AUDIT_OUTCOME_INVALID_CREDENTIALS,
            LOGIN_AUDIT_OUTCOME_RATE_LIMITED,
        }
        if requires_attempt_details and (target is None or source is None):
            raise ValueError('failed business login audits require target and source')
        details: dict[str, Any] = {
            'operation': LOGIN_AUDIT_OPERATION,
            'outcome': outcome,
        }
        if target is not None:
            details['target'] = normalize_username(target)
        if source is not None:
            details['source'] = _normalize_login_source(source)
        event: dict[str, Any] = {
            'actor': actor,
            'action': LOGIN_AUDIT_ACTION,
            'object_ref': LOGIN_AUDIT_OBJECT_REF,
            'method': LOGIN_AUDIT_METHOD,
            'status_code': status_code,
            'details': details,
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
        # Deployment templates ship published ``replace-with-...`` values.
        # Reject them on an empty user table: ordinary secrets, existing users,
        # and stored password hashes are never touched.
        if is_published_placeholder(password):
            raise ValueError(_PUBLISHED_BOOTSTRAP_PLACEHOLDER_MESSAGE)
        normalized_username = validate_new_username(username)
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
                    '(user_id, username, username_key, password_hash, roles_json, '
                    'corpus_ids_json, graph_scopes_json, is_active, created_at, updated_at) '
                    'VALUES (?, ?, ?, ?, ?, NULL, NULL, 1, ?, ?)',
                    (
                        user_id,
                        normalized_username,
                        normalize_username(normalized_username),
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
        normalized_username = validate_new_username(username)
        username_key = normalize_username(normalized_username)
        validate_scope_assignment(corpus_ids, field_name='corpus_ids')
        validate_scope_assignment(graph_scopes, field_name='graph_scopes')
        if len(password) < 12 or len(password) > 1024:
            raise ValueError('password must be between 12 and 1024 characters')
        if is_published_placeholder(password):
            raise ValueError('password must not be a published example placeholder')
        if not roles:
            raise ValueError('at least one role is required')
        now = datetime.now(UTC).isoformat()
        user_id = str(uuid4())
        password_hash = self._password_hash(password)
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                self._reject_legacy_username_collision(username_key)
                try:
                    self._connection.execute(
                        'INSERT INTO business_users '
                        '(user_id, username, username_key, password_hash, roles_json, '
                        'corpus_ids_json, graph_scopes_json, is_active, created_at, '
                        'updated_at) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)',
                        (
                            user_id,
                            normalized_username,
                            username_key,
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

    def _reject_legacy_username_collision(self, username_key: str) -> None:
        """Refuse a key that an ambiguous legacy row would also normalize to.

        Ambiguous rows keep ``username_key = NULL`` so the unique index cannot
        cover them. A new row must not make one of them reachable through the
        canonical key (that would implicitly pick one account).
        """

        legacy_rows = self._connection.execute(
            'SELECT username FROM business_users WHERE username_key IS NULL'
        ).fetchall()
        if any(normalize_username(row['username']) == username_key for row in legacy_rows):
            raise ValueError('username already exists')

    def list_users(self) -> list[dict[str, Any]]:
        users, _ = self.list_users_page()
        return users

    def list_users_page(
        self,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """Return a stable user page and the visible total in one store call."""

        if limit is not None and limit < 1:
            raise ValueError('limit must be positive')
        if offset < 0:
            raise ValueError('offset must be non-negative')
        query = 'SELECT * FROM business_users ORDER BY username COLLATE NOCASE, user_id'
        parameters: list[Any] = []
        if limit is not None:
            query += ' LIMIT ? OFFSET ?'
            parameters.extend((limit, offset))
        elif offset:
            query += ' LIMIT -1 OFFSET ?'
            parameters.append(offset)
        with self._lock:
            total = int(
                self._connection.execute(
                    'SELECT COUNT(*) AS user_count FROM business_users'
                ).fetchone()['user_count']
            )
            rows = self._connection.execute(query, parameters).fetchall()
        return [self._user_from_row(row) for row in rows], total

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
        if 'password' in updates and is_published_placeholder(updates['password']):
            raise ValueError('password must not be a published example placeholder')
        if 'corpus_ids' in updates:
            validate_scope_assignment(updates['corpus_ids'], field_name='corpus_ids')
        if 'graph_scopes' in updates:
            validate_scope_assignment(updates['graph_scopes'], field_name='graph_scopes')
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

    def _find_login_user(self, username: str) -> sqlite3.Row | None:
        """Resolve a login name without guessing between equivalent legacy rows.

        Exact (ASCII-case-insensitive) stored names win, which keeps every
        historical account usable with its own spelling. The canonical key
        then resolves any NFKC/casefold equivalent for accounts that have one.
        Ambiguous legacy rows have no key, so an equivalent spelling that does
        not exactly match one stored name fails closed instead of choosing an
        account.
        """

        candidate = username.strip()
        row = self._connection.execute(
            'SELECT * FROM business_users WHERE username = ? COLLATE NOCASE',
            (candidate,),
        ).fetchone()
        if row is not None:
            return row
        return self._connection.execute(
            'SELECT * FROM business_users WHERE username_key = ?',
            (normalize_username(username),),
        ).fetchone()

    def create_session(
        self,
        username: str,
        password: str,
        *,
        ttl_seconds: int = 43200,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> tuple[str, datetime] | None:
        # A published template placeholder is not a secret and must never
        # authenticate, even if a legacy database stored it as a password.
        if is_published_placeholder(password):
            return None
        with self._lock:
            row = self._find_login_user(username)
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
        token_hash = self._token_hash(token)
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
                    'INSERT INTO business_sessions '
                    '(token_hash, session_id, user_id, created_at, expires_at) '
                    'VALUES (?, ?, ?, ?, ?)',
                    (
                        token_hash,
                        uuid4().hex,
                        row['user_id'],
                        created_at.isoformat(),
                        expires_at.isoformat(),
                    ),
                )
                self._enforce_session_cap(
                    row['user_id'],
                    keep_token_hash=token_hash,
                    now_text=created_at.isoformat(),
                )
                if audit_callback is not None:
                    audit_callback(self._user_from_row(current))
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return token, expires_at

    def _enforce_session_cap(self, user_id: str, *, keep_token_hash: str, now_text: str) -> int:
        """Revoke oldest active sessions beyond the per-account cap.

        Runs inside the caller's write transaction. Only usable sessions
        (not revoked and not expired) count, the newly issued session is never
        a candidate, and ties on ``created_at`` break on ``token_hash`` so the
        survivor set is deterministic. The excess rows are selected and
        revoked in one set-based statement that projects only ``token_hash``,
        so an account with many legacy sessions is bounded by the database
        instead of materializing every active row in Python. Returns the
        number of revoked sessions.
        """

        cursor = self._connection.execute(
            'UPDATE business_sessions SET revoked_at = ? '
            'WHERE token_hash IN ('
            'SELECT token_hash FROM business_sessions '
            'WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ? '
            'AND token_hash != ? '
            'ORDER BY created_at DESC, token_hash DESC '
            'LIMIT -1 OFFSET ?'
            ')',
            (
                now_text,
                user_id,
                now_text,
                keep_token_hash,
                self._MAX_ACTIVE_SESSIONS_PER_USER - 1,
            ),
        )
        return cursor.rowcount

    @staticmethod
    def _login_bucket_hash(kind: str, value: str) -> str:
        return hashlib.sha256(f'{kind}\0{value}'.encode()).hexdigest()

    @classmethod
    def _login_retry_after_seconds(cls, window_started_at: str, now: datetime) -> int:
        """Return the bounded whole-second wait until one bucket window ends.

        Stored timestamps are normally written by this class, but a legacy or
        corrupt value must not produce an unbounded or non-numeric header, so
        an unparseable value waits the whole window. A naive timestamp is
        interpreted as UTC, matching every writer here. A parseable but extreme
        timestamp can overflow datetime arithmetic when the window is added
        (for example near year 9999, or year 1 with a positive offset), so
        overflow keeps the same bounded fallback instead of failing the login.
        """

        try:
            started = datetime.fromisoformat(window_started_at)
            if started.tzinfo is None:
                started = started.replace(tzinfo=UTC)
            remaining = (started + cls._LOGIN_WINDOW - now).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return cls._LOGIN_RETRY_AFTER_MAX
        return min(max(math.ceil(remaining), 1), cls._LOGIN_RETRY_AFTER_MAX)

    @classmethod
    def _login_cooldown_retry_after_seconds(cls, cooldown_until: str | None, now: datetime) -> int:
        """Return the bounded wait for an active pair pause, or zero.

        The same clamp as the window limit keeps ``Retry-After`` numeric and
        between 1 and 900 seconds. Parsing and subtraction are guarded because
        a corrupt or extreme stored timestamp must never break a login.
        """

        if not cooldown_until:
            return 0
        try:
            until = datetime.fromisoformat(cooldown_until)
            if until.tzinfo is None:
                until = until.replace(tzinfo=UTC)
            remaining = (until - now).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return cls._LOGIN_RETRY_AFTER_MAX
        if remaining <= 0:
            return 0
        return min(max(math.ceil(remaining), 1), cls._LOGIN_RETRY_AFTER_MAX)

    def _login_cooldown_seconds(self, consecutive_failures: int) -> int:
        """Return the short pause for a failure streak, capped and monotonic."""

        exponent = max(consecutive_failures - self._LOGIN_COOLDOWN_START_FAILURES, 0)
        # The cap bounds the shift as well; failure counts are already bounded
        # by the pair limit, but a test or future caller may not be.
        delay = self._LOGIN_COOLDOWN_BASE_SECONDS * (2 ** min(exponent, 8))
        return min(delay, self._LOGIN_COOLDOWN_MAX_SECONDS)

    def begin_login_attempt(self, username: str, source_address: str) -> LoginAttemptReservation:
        """Reserve capacity before password verification to bound concurrent checks.

        ``source_address`` is the identity the caller has already established
        at the trusted proxy boundary; forwarding headers are never read here.
        Two buckets are checked in one ``BEGIN IMMEDIATE`` transaction:

        - the verified source address, which bounds password-hash work and
          bucket-row growth from one client, and
        - the canonical account plus source address, which bounds guessing one
          account from one client while a successful login clears the pair.

        There is no account-only bucket: unauthenticated failures from other
        sources must never deny the real owner, so distributed guessing is
        bounded only by the per-source budget instead of locking the account.
        At the row cap, new buckets are refused with a bounded retry instead
        of growing storage; buckets that already exist keep working. Rejected
        attempts raise :class:`BusinessLoginThrottled`; the caller releases a
        reservation through :meth:`finish_login_attempt`.
        """

        now = datetime.now(UTC)
        now_text = now.isoformat()
        cutoff_text = (now - self._LOGIN_WINDOW).isoformat()
        normalized_source = _normalize_login_source(source_address)
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                if self._login_attempts_since_cleanup >= self._LOGIN_BUCKET_CLEANUP_INTERVAL:
                    self._connection.execute(
                        'DELETE FROM business_login_attempts WHERE window_started_at < ?',
                        (cutoff_text,),
                    )
                    self._login_attempts_since_cleanup = 0
                normalized_username = normalize_username(username)
                # The kind strings stay stable with the previous schema so
                # unexpired source and source/account rows keep applying
                # across an upgrade; legacy account-only rows are ignored and
                # expire through the same cleanup.
                buckets = (
                    (
                        self._login_bucket_hash('address', normalized_source),
                        self._LOGIN_SOURCE_LIMIT,
                        False,
                    ),
                    (
                        self._login_bucket_hash(
                            'address-user', f'{normalized_source}\0{normalized_username}'
                        ),
                        self._LOGIN_ACCOUNT_SOURCE_LIMIT,
                        True,
                    ),
                )
                bucket_hashes = tuple(bucket_hash for bucket_hash, _, _ in buckets)
                rows = {
                    row['bucket_hash']: row
                    for row in self._connection.execute(
                        'SELECT bucket_hash, window_started_at, failed_attempts, '
                        'pending_attempts, cooldown_until '
                        'FROM business_login_attempts WHERE bucket_hash IN (?, ?)',
                        bucket_hashes,
                    ).fetchall()
                }
                retry_after = 0
                for bucket_hash, limit, pair_scoped in buckets:
                    row = rows.get(bucket_hash)
                    if row is None or row['window_started_at'] < cutoff_text:
                        continue
                    if row['failed_attempts'] + row['pending_attempts'] >= limit:
                        retry_after = max(
                            retry_after,
                            self._login_retry_after_seconds(row['window_started_at'], now),
                        )
                    if pair_scoped:
                        # Read-only check: a rejected request never extends the
                        # pause, and the hard window limit above is unchanged.
                        retry_after = max(
                            retry_after,
                            self._login_cooldown_retry_after_seconds(row['cooldown_until'], now),
                        )
                if retry_after:
                    raise BusinessLoginThrottled(retry_after)

                missing_buckets = sum(
                    1
                    for bucket_hash in bucket_hashes
                    if bucket_hash not in rows
                    or rows[bucket_hash]['window_started_at'] < cutoff_text
                )
                active = self._connection.execute(
                    'SELECT COUNT(*), MIN(window_started_at) FROM business_login_attempts '
                    'WHERE window_started_at >= ?',
                    (cutoff_text,),
                ).fetchone()
                if active[0] + missing_buckets > self._LOGIN_BUCKET_MAX_ROWS:
                    # Force one bounded expiry pass before refusing: the row
                    # cap is a storage guard, not an account lock.
                    self._connection.execute(
                        'DELETE FROM business_login_attempts WHERE window_started_at < ?',
                        (cutoff_text,),
                    )
                    self._login_attempts_since_cleanup = 0
                    active = self._connection.execute(
                        'SELECT COUNT(*), MIN(window_started_at) FROM business_login_attempts '
                        'WHERE window_started_at >= ?',
                        (cutoff_text,),
                    ).fetchone()
                    if active[0] + missing_buckets > self._LOGIN_BUCKET_MAX_ROWS:
                        raise BusinessLoginThrottled(
                            self._login_retry_after_seconds(active[1] or now_text, now)
                        )

                reserved_buckets: list[tuple[str, str, bool]] = []
                for bucket_hash, _, reset_on_success in buckets:
                    row = rows.get(bucket_hash)
                    if row is None or row['window_started_at'] < cutoff_text:
                        self._connection.execute(
                            'INSERT INTO business_login_attempts '
                            '(bucket_hash, window_started_at, failed_attempts, '
                            'pending_attempts, cooldown_until) '
                            'VALUES (?, ?, 0, 1, NULL) '
                            'ON CONFLICT(bucket_hash) DO UPDATE SET '
                            'window_started_at = excluded.window_started_at, '
                            'failed_attempts = 0, pending_attempts = 1, '
                            'cooldown_until = NULL',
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
        """Release reserved capacity and record only completed credential failures.

        A completed failure on the account-plus-source pair also starts or
        extends its short pause. ``succeeded=None`` means the attempt did not
        complete (for example an audit write failed); it only releases the
        reservation and never counts as a credential failure or starts a
        pause. A success clears the pair's failures and pause in the same
        transaction, while the source bucket keeps its own count.
        """

        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                now = datetime.now(UTC)
                for bucket_hash, window_started_at, reset_on_success in reservation.buckets:
                    reset_success = succeeded is True and reset_on_success
                    cursor = self._connection.execute(
                        'UPDATE business_login_attempts '
                        'SET pending_attempts = MAX(pending_attempts - 1, 0), '
                        'failed_attempts = CASE WHEN ? THEN 0 ELSE failed_attempts + ? END, '
                        'cooldown_until = CASE WHEN ? THEN NULL ELSE cooldown_until END '
                        'WHERE bucket_hash = ? AND window_started_at = ? '
                        'AND pending_attempts > 0',
                        (
                            int(reset_success),
                            int(succeeded is False),
                            int(reset_success),
                            bucket_hash,
                            window_started_at,
                        ),
                    )
                    if reset_on_success and succeeded is False and cursor.rowcount == 1:
                        row = self._connection.execute(
                            'SELECT failed_attempts FROM business_login_attempts '
                            'WHERE bucket_hash = ? AND window_started_at = ?',
                            (bucket_hash, window_started_at),
                        ).fetchone()
                        if (
                            row is not None
                            and row['failed_attempts'] >= self._LOGIN_COOLDOWN_START_FAILURES
                        ):
                            delay = self._login_cooldown_seconds(row['failed_attempts'])
                            self._connection.execute(
                                'UPDATE business_login_attempts SET cooldown_until = ? '
                                'WHERE bucket_hash = ? AND window_started_at = ?',
                                (
                                    (now + timedelta(seconds=delay)).isoformat(),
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

    def _require_own_session(self, user_id: str, current_token: str | None, now_text: str) -> None:
        """Re-check that the caller's session is still usable.

        Runs inside the caller's write transaction: the session must belong to
        the same active account, be unexpired and not revoked. A concurrent
        logout, admin deactivation, eviction or expiry therefore aborts the
        queued write instead of applying it on an old authorization snapshot.
        """

        if not current_token:
            raise BusinessSessionInvalidError('business session is invalid or expired')
        row = self._connection.execute(
            'SELECT 1 FROM business_sessions s '
            'JOIN business_users u ON u.user_id = s.user_id '
            'WHERE s.token_hash = ? AND s.user_id = ? AND s.revoked_at IS NULL '
            'AND s.expires_at > ? AND u.is_active = 1',
            (self._token_hash(current_token), user_id, now_text),
        ).fetchone()
        if row is None:
            raise BusinessSessionInvalidError('business session is invalid or expired')

    def list_own_sessions(
        self, user_id: str, *, current_token: str | None = None
    ) -> list[dict[str, Any]]:
        """List the caller's usable sessions without exposing credentials.

        Descriptors contain only the opaque session id, timestamps and whether
        the row belongs to the presented token. Bearer tokens and token hashes
        never leave the store.
        """

        current_hash = self._token_hash(current_token) if current_token else None
        with self._lock:
            rows = self._connection.execute(
                'SELECT session_id, token_hash, created_at, expires_at '
                'FROM business_sessions '
                'WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ? '
                'AND session_id IS NOT NULL '
                'ORDER BY created_at DESC, session_id DESC',
                (user_id, datetime.now(UTC).isoformat()),
            ).fetchall()
        return [
            {
                'session_id': row['session_id'],
                'created_at': row['created_at'],
                'expires_at': row['expires_at'],
                'current': current_hash is not None
                and hmac.compare_digest(row['token_hash'], current_hash),
            }
            for row in rows
        ]

    def revoke_own_session(
        self,
        user_id: str,
        session_id: str,
        *,
        current_token: str | None = None,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any] | None:
        """Revoke one session owned by ``user_id``.

        Returns ``None`` when the caller has no such session, so the API can
        answer 404 without revealing other accounts' sessions. Otherwise
        returns the revoked descriptor with its ``current`` flag; revoking the
        current session ends it immediately.
        """

        current_hash = self._token_hash(current_token) if current_token else None
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                now_text = datetime.now(UTC).isoformat()
                self._require_own_session(user_id, current_token, now_text)
                row = self._connection.execute(
                    'SELECT token_hash FROM business_sessions '
                    'WHERE session_id = ? AND user_id = ? AND revoked_at IS NULL',
                    (session_id, user_id),
                ).fetchone()
                if row is None:
                    self._connection.rollback()
                    return None
                was_current = current_hash is not None and hmac.compare_digest(
                    row['token_hash'], current_hash
                )
                self._connection.execute(
                    'UPDATE business_sessions SET revoked_at = ? '
                    'WHERE session_id = ? AND user_id = ? AND revoked_at IS NULL',
                    (now_text, session_id, user_id),
                )
                result = {'session_id': session_id, 'current': was_current}
                if audit_callback is not None:
                    audit_callback(result)
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return result

    def revoke_other_sessions(
        self,
        user_id: str,
        *,
        current_token: str,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> int:
        """Revoke every usable session of ``user_id`` except the current one."""

        current_hash = self._token_hash(current_token)
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                now_text = datetime.now(UTC).isoformat()
                self._require_own_session(user_id, current_token, now_text)
                cursor = self._connection.execute(
                    'UPDATE business_sessions SET revoked_at = ? '
                    'WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ? '
                    'AND token_hash != ?',
                    (now_text, user_id, now_text, current_hash),
                )
                revoked = cursor.rowcount
                if audit_callback is not None:
                    audit_callback({'revoked': revoked})
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return revoked

    def change_own_password(
        self,
        user_id: str,
        *,
        current_password: str,
        new_password: str,
        current_token: str,
        audit_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> bool:
        """Verify the existing password, replace it and revoke other sessions.

        Password verification happens outside the write lock; the transaction
        then re-checks that the verified hash is still current before writing,
        so a concurrent reset cannot be overwritten. Returns ``False`` when the
        current password is invalid or the account changed concurrently.
        """

        if not 12 <= len(new_password) <= 1024:
            raise BusinessPasswordPolicyError('password must be between 12 and 1024 characters')
        if is_published_placeholder(new_password):
            raise BusinessPasswordPolicyError(
                'password must not be a published example placeholder'
            )
        with self._lock:
            row = self._connection.execute(
                'SELECT * FROM business_users WHERE user_id = ?', (user_id,)
            ).fetchone()
        if row is None or not self._verify_password(current_password, row['password_hash']):
            return False
        try:
            new_hash = self._password_hash(new_password)
        except UnicodeError:
            # A lone surrogate cannot be encoded; the codec message contains
            # the offending text, so replace it with fixed policy text.
            raise BusinessPasswordPolicyError(
                'password must contain only valid Unicode text'
            ) from None
        current_hash = self._token_hash(current_token)
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                current = self._connection.execute(
                    'SELECT * FROM business_users WHERE user_id = ?', (user_id,)
                ).fetchone()
                if current is None or not hmac.compare_digest(
                    current['password_hash'], row['password_hash']
                ):
                    # A concurrent reset wins: report the ordinary CAS failure
                    # without writing. A reset also revokes sessions, so the
                    # session re-check below only guards a real update.
                    self._connection.rollback()
                    return False
                now_text = datetime.now(UTC).isoformat()
                self._require_own_session(user_id, current_token, now_text)
                self._connection.execute(
                    'UPDATE business_users SET password_hash = ?, updated_at = ? WHERE user_id = ?',
                    (new_hash, now_text, user_id),
                )
                self._connection.execute(
                    'UPDATE business_sessions SET revoked_at = ? '
                    'WHERE user_id = ? AND revoked_at IS NULL AND expires_at > ? '
                    'AND token_hash != ?',
                    (now_text, user_id, now_text, current_hash),
                )
                if audit_callback is not None:
                    audit_callback(self._user_from_row(current))
                self._connection.commit()
            except Exception:
                self._connection.rollback()
                raise
        return True


@lru_cache
def get_business_user_store() -> BusinessUserStore:
    settings = get_settings()
    bootstrap_password = environment_secret_provider(settings).bootstrap_password()
    return BusinessUserStore(
        settings.business_database_path,
        bootstrap_username=settings.business_auth_bootstrap_username,
        bootstrap_password=bootstrap_password,
        audit_repository=BusinessRepository(settings.business_database_path),
    )
