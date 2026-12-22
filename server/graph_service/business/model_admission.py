"""Bounded admission and durable idempotency receipts for synchronous model calls.

The direct single-page enrichment API (``POST /documents/{document_id}/pages/
{page_number}/enrich``) and teacher scoring (``POST /samples/{sample_id}/score``)
run inside the API request. They call an external model, so they need admission
control even though they are not jobs. The ledger lives in the business SQLite
database so every API process shares one bound and an accepted idempotency key
survives a restart.

Rules:

- At most ``global_limit`` calls run at once across the deployment and at most
  ``actor_limit`` for one authenticated subject. An actor also has a rolling
  window call budget. Every rejection is a fixed, sanitized message with a
  bounded ``Retry-After``; nothing waits for a slot.
- A running reservation holds a fixed lease. A crashed process leaves a running
  row that the next admission marks expired, so a restart never blocks forever
  and never replays unfinished work. A call that outlives its lease may briefly
  exceed the bound until it returns.
- An optional idempotency key binds one actor, operation, resource and
  canonical request hash. A completed request replays its recorded outcome; the
  caller re-reads the persisted resource and verifies the outcome before
  returning it. A different request under the same key is a fixed conflict, and
  an identical request that is still running is a fixed conflict instead of
  unbounded waiting.
- A failed or cancelled call releases its reservation for a retry with the same
  key. A completion that lost its lease is not recorded, so a stale response can
  never become a replay. Terminal rows are retained for a bounded receipt
  window and trimmed in bounded batches.

Only hashed request identities and the actor subject are stored: no request
payload, provider endpoint, credential or model output is persisted here.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from graph_service.business.repository import BusinessRepository

MODEL_CALL_REQUEST_VERSION = 1
MODEL_CALL_RETRY_AFTER_SECONDS = 5
MODEL_CALL_LEASE_SECONDS = 600
MODEL_CALL_RECEIPT_SECONDS = 24 * 60 * 60
MODEL_CALL_MAX_ROWS = 10_000
MODEL_CALL_TRIM_BATCH = 100
DEFAULT_MODEL_CALL_CONCURRENCY = 4
DEFAULT_MODEL_CALL_ACTOR_CONCURRENCY = 1
DEFAULT_MODEL_CALL_ACTOR_WINDOW_LIMIT = 30
DEFAULT_MODEL_CALL_ACTOR_WINDOW_SECONDS = 15 * 60

MODEL_CALL_CAPACITY_DETAIL = 'model call capacity is at capacity; retry later'
MODEL_CALL_ACTOR_LIMIT_DETAIL = 'active model call limit reached for this account; retry later'
MODEL_CALL_ACTOR_RATE_DETAIL = 'model call rate limit reached for this account; retry later'
MODEL_CALL_CONFLICT_DETAIL = 'idempotency key is already bound to a different request'
MODEL_CALL_IN_PROGRESS_DETAIL = 'an identical request is already in progress; retry later'
MODEL_CALL_STALE_DETAIL = (
    'the resource changed after the original request; use a new idempotency key'
)

_RUNNING = 'running'
_COMPLETED = 'completed'
_FAILED = 'failed'
_EXPIRED = 'expired'
_MAX_IDENTITY_LENGTH = 200
_MAX_RESOURCE_REF_LENGTH = 500
_MAX_OUTCOME_LENGTH = 200


class ModelCallAdmissionError(Exception):
    """Base class for admission rejections with fixed, sanitized messages."""


class ModelCallBusyError(ModelCallAdmissionError):
    """Raised when a concurrency or rolling-window limit rejects a call."""

    def __init__(
        self,
        detail: str,
        *,
        scope: Literal['global', 'actor'],
        retry_after_seconds: int = MODEL_CALL_RETRY_AFTER_SECONDS,
    ) -> None:
        super().__init__(detail)
        self.scope = scope
        self.retry_after_seconds = retry_after_seconds


class ModelCallConflictError(ModelCallAdmissionError):
    """Raised when an idempotency key is reused for a different request."""


@dataclass(frozen=True)
class ModelCallTicket:
    """One running admission owned by the caller until it completes or fails."""

    admission_id: str
    lease_token: str
    idempotency_key: str | None


@dataclass(frozen=True)
class ModelCallReplay:
    """A completed idempotent request; the caller verifies the current resource."""

    idempotency_key: str
    outcome: str


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
        allow_nan=False,
    )


def content_digest(value: Any) -> str:
    """Return a stable digest for a JSON-serializable persisted value."""

    return hashlib.sha256(_canonical_json(value).encode('utf-8')).hexdigest()


def model_request_hash(operation: str, request_fields: Mapping[str, Any]) -> str:
    """Return the canonical identity hash for one actor-independent request.

    The caller passes only non-secret fields that fully determine the model
    input, including the provider target fingerprint and relevant immutable
    source identities. The authenticated actor is checked separately from the
    persisted reservation row.
    """

    payload = {
        'version': MODEL_CALL_REQUEST_VERSION,
        'operation': operation,
        **request_fields,
    }
    return content_digest(payload)


def admission_rejection(error: ModelCallAdmissionError) -> tuple[int, str, dict[str, str]]:
    """Map an admission rejection to plain HTTP status, detail and headers.

    Kept free of FastAPI/Starlette imports so this module stays a pure business
    module; routers build the actual ``HTTPException`` from these values.
    """

    if isinstance(error, ModelCallBusyError):
        status_code = 503 if error.scope == 'global' else 429
        return status_code, str(error), {'Retry-After': str(error.retry_after_seconds)}
    return 409, str(error), {}


class ModelCallAdmission:
    """SQLite-backed admission ledger shared through a ``BusinessRepository``.

    The repository connection and lock are reused (like ``DatasetSampleRepository``)
    so a reservation, a domain write and its idempotency receipt can share one
    transaction when the caller needs them to commit together.
    """

    def __init__(
        self,
        business_repository: BusinessRepository,
        *,
        global_limit: int = DEFAULT_MODEL_CALL_CONCURRENCY,
        actor_limit: int = DEFAULT_MODEL_CALL_ACTOR_CONCURRENCY,
        actor_window_limit: int = DEFAULT_MODEL_CALL_ACTOR_WINDOW_LIMIT,
        actor_window_seconds: int = DEFAULT_MODEL_CALL_ACTOR_WINDOW_SECONDS,
        lease_seconds: int = MODEL_CALL_LEASE_SECONDS,
        receipt_seconds: int = MODEL_CALL_RECEIPT_SECONDS,
        max_rows: int = MODEL_CALL_MAX_ROWS,
    ) -> None:
        for name, value in (
            ('global_limit', global_limit),
            ('actor_limit', actor_limit),
            ('actor_window_limit', actor_window_limit),
            ('actor_window_seconds', actor_window_seconds),
            ('lease_seconds', lease_seconds),
            ('receipt_seconds', receipt_seconds),
            ('max_rows', max_rows),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if receipt_seconds < actor_window_seconds:
            raise ValueError('receipt_seconds must not be shorter than actor_window_seconds')
        self._connection = business_repository._connection
        self._lock = business_repository._lock
        self.global_limit = global_limit
        self.actor_limit = actor_limit
        self.actor_window_limit = actor_window_limit
        self.actor_window_seconds = actor_window_seconds
        self.lease_seconds = lease_seconds
        self.receipt_seconds = receipt_seconds
        self.max_rows = max_rows

    def admit(
        self,
        *,
        actor_subject: str,
        operation: str,
        request_hash: str,
        resource_ref: str,
        idempotency_key: str | None = None,
        now: datetime | None = None,
    ) -> ModelCallTicket | ModelCallReplay:
        """Reserve one model call or replay a completed identical request.

        Raises ``ModelCallBusyError`` when a concurrency or rolling-window limit
        is reached and ``ModelCallConflictError`` when the key is bound to
        different work or identical work is still running.
        """

        _require_bounded_text('actor_subject', actor_subject, _MAX_IDENTITY_LENGTH)
        _require_bounded_text('operation', operation, _MAX_IDENTITY_LENGTH)
        _require_bounded_text('request_hash', request_hash, 128)
        _require_bounded_text('resource_ref', resource_ref, _MAX_RESOURCE_REF_LENGTH)
        if idempotency_key is not None:
            _require_bounded_text('idempotency_key', idempotency_key, _MAX_IDENTITY_LENGTH)

        current = _utc(now)
        now_text = current.isoformat()
        expires_text = (current + timedelta(seconds=self.lease_seconds)).isoformat()
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                self._expire_and_trim(current, now_text)
                existing = None
                if idempotency_key is not None:
                    existing = self._connection.execute(
                        'SELECT admission_id, actor_subject, operation, request_hash, '
                        'resource_ref, status, outcome '
                        'FROM business_model_call_admissions WHERE idempotency_key = ?',
                        (idempotency_key,),
                    ).fetchone()
                    if existing is not None:
                        if (
                            existing['actor_subject'] != actor_subject
                            or existing['operation'] != operation
                            or existing['request_hash'] != request_hash
                            or existing['resource_ref'] != resource_ref
                        ):
                            raise ModelCallConflictError(MODEL_CALL_CONFLICT_DETAIL)
                        if existing['status'] == _COMPLETED:
                            self._connection.commit()
                            return ModelCallReplay(
                                idempotency_key=idempotency_key,
                                outcome=existing['outcome'],
                            )
                        if existing['status'] == _RUNNING:
                            raise ModelCallConflictError(MODEL_CALL_IN_PROGRESS_DETAIL)

                self._check_limits(actor_subject, current, now_text)
                lease_token = str(uuid4())
                if existing is not None:
                    admission_id = existing['admission_id']
                    self._connection.execute(
                        'UPDATE business_model_call_admissions '
                        'SET status = ?, outcome = NULL, lease_token = ?, updated_at = ?, '
                        'expires_at = ? WHERE admission_id = ?',
                        (_RUNNING, lease_token, now_text, expires_text, admission_id),
                    )
                else:
                    admission_id = str(uuid4())
                    self._connection.execute(
                        'INSERT INTO business_model_call_admissions '
                        '(admission_id, idempotency_key, actor_subject, operation, '
                        'request_hash, resource_ref, status, outcome, lease_token, '
                        'created_at, updated_at, expires_at) '
                        'VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)',
                        (
                            admission_id,
                            idempotency_key,
                            actor_subject,
                            operation,
                            request_hash,
                            resource_ref,
                            _RUNNING,
                            lease_token,
                            now_text,
                            now_text,
                            expires_text,
                        ),
                    )
                self._connection.commit()
                return ModelCallTicket(
                    admission_id=admission_id,
                    lease_token=lease_token,
                    idempotency_key=idempotency_key,
                )
            except BaseException:
                self._connection.rollback()
                raise

    def complete(
        self,
        ticket: ModelCallTicket,
        *,
        outcome: str,
        now: datetime | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> bool:
        """Record a successful outcome; returns False when the lease was lost.

        Pass ``connection`` to run inside a caller-owned transaction (for
        example the same transaction that persists the scored sample), making
        the domain write and the replay receipt commit or roll back together.
        """

        _require_bounded_text('outcome', outcome, _MAX_OUTCOME_LENGTH)
        current = _utc(now)
        now_text = current.isoformat()
        expires_text = (current + timedelta(seconds=self.receipt_seconds)).isoformat()
        statement = (
            'UPDATE business_model_call_admissions '
            'SET status = ?, outcome = ?, updated_at = ?, expires_at = ? '
            'WHERE admission_id = ? AND lease_token = ? AND status = ?'
        )
        values = (
            _COMPLETED,
            outcome,
            now_text,
            expires_text,
            ticket.admission_id,
            ticket.lease_token,
            _RUNNING,
        )
        if connection is not None:
            return connection.execute(statement, values).rowcount == 1
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                changed = self._connection.execute(statement, values).rowcount == 1
                self._connection.commit()
                return changed
            except BaseException:
                self._connection.rollback()
                raise

    def fail(
        self,
        ticket: ModelCallTicket,
        *,
        now: datetime | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> bool:
        """Release a failed or cancelled reservation so the key can be retried."""

        now_text = _utc(now).isoformat()
        statement = (
            'UPDATE business_model_call_admissions '
            'SET status = ?, outcome = NULL, updated_at = ?, expires_at = ? '
            'WHERE admission_id = ? AND lease_token = ? AND status = ?'
        )
        values = (
            _FAILED,
            now_text,
            now_text,
            ticket.admission_id,
            ticket.lease_token,
            _RUNNING,
        )
        if connection is not None:
            return connection.execute(statement, values).rowcount == 1
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                changed = self._connection.execute(statement, values).rowcount == 1
                self._connection.commit()
                return changed
            except BaseException:
                self._connection.rollback()
                raise

    def _check_limits(self, actor_subject: str, current: datetime, now_text: str) -> None:
        running = self._connection.execute(
            'SELECT COUNT(*) FROM business_model_call_admissions WHERE status = ?',
            (_RUNNING,),
        ).fetchone()[0]
        if running >= self.global_limit:
            raise ModelCallBusyError(MODEL_CALL_CAPACITY_DETAIL, scope='global')
        actor_running = self._connection.execute(
            'SELECT COUNT(*) FROM business_model_call_admissions '
            'WHERE actor_subject = ? AND status = ?',
            (actor_subject, _RUNNING),
        ).fetchone()[0]
        if actor_running >= self.actor_limit:
            raise ModelCallBusyError(MODEL_CALL_ACTOR_LIMIT_DETAIL, scope='actor')
        window_start = (current - timedelta(seconds=self.actor_window_seconds)).isoformat()
        window = self._connection.execute(
            'SELECT COUNT(*), MIN(created_at) FROM business_model_call_admissions '
            'WHERE actor_subject = ? AND created_at >= ?',
            (actor_subject, window_start),
        ).fetchone()
        if window[0] >= self.actor_window_limit:
            retry_after = self.actor_window_seconds
            oldest = window[1]
            if isinstance(oldest, str):
                try:
                    released_at = datetime.fromisoformat(oldest) + timedelta(
                        seconds=self.actor_window_seconds
                    )
                    retry_after = int((released_at - current).total_seconds()) + 1
                except ValueError:
                    pass
            retry_after = min(max(retry_after, 1), self.actor_window_seconds)
            raise ModelCallBusyError(
                MODEL_CALL_ACTOR_RATE_DETAIL,
                scope='actor',
                retry_after_seconds=retry_after,
            )

    def _expire_and_trim(self, current: datetime, now_text: str) -> None:
        self._connection.execute(
            'UPDATE business_model_call_admissions SET status = ?, updated_at = ? '
            'WHERE status = ? AND expires_at <= ?',
            (_EXPIRED, now_text, _RUNNING, now_text),
        )
        cutoff_text = (current - timedelta(seconds=self.receipt_seconds)).isoformat()
        self._connection.execute(
            'DELETE FROM business_model_call_admissions WHERE admission_id IN ('
            'SELECT admission_id FROM business_model_call_admissions '
            'WHERE status != ? AND updated_at < ? ORDER BY updated_at LIMIT ?)',
            (_RUNNING, cutoff_text, MODEL_CALL_TRIM_BATCH),
        )
        total = self._connection.execute(
            'SELECT COUNT(*) FROM business_model_call_admissions'
        ).fetchone()[0]
        excess = total - self.max_rows
        if excess > 0:
            self._connection.execute(
                'DELETE FROM business_model_call_admissions WHERE admission_id IN ('
                'SELECT admission_id FROM business_model_call_admissions '
                'WHERE status != ? ORDER BY updated_at LIMIT ?)',
                (_RUNNING, excess),
            )


def _utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _require_bounded_text(name: str, value: object, max_length: int) -> None:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise ValueError(f'{name} must contain 1 to {max_length} characters')
