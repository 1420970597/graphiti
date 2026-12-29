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
  window call budget: every actual attempt is charged, including a failed
  attempt that is retried with the same idempotency key, while a successful
  replay and an in-progress conflict are not. Every rejection is a fixed,
  sanitized message with a bounded ``Retry-After``; nothing waits for a slot.
- A running reservation holds a lease that the owning request renews while its
  local model work is still in flight, up to a bounded lifetime. A crashed
  process stops renewing, so the next admission marks its row expired: a
  restart never blocks forever and never replays unfinished work. A call that
  outlives the bounded lifetime may briefly exceed the bound until it returns,
  and its late settlement is rejected because the lease is checked again in
  the same write transaction that persists the result and receipt.
- An optional idempotency key binds one actor, operation, resource and
  canonical request hash. A completed request replays its recorded outcome; the
  caller re-reads the persisted resource and verifies the outcome before
  returning it. A different request under the same key is a fixed conflict, and
  an identical request that is still running is a fixed conflict instead of
  unbounded waiting.
- A failed or cancelled call releases its reservation for a retry with the same
  key. A completion that lost its lease is not recorded, so a stale response can
  never become a replay. Terminal rows are retained for a bounded receipt
  window and trimmed in bounded batches; the cap never silently drops a live
  window entry or replay receipt, it rejects new work with a bounded busy
  response instead.

Unavoidable limits: a killed process or a local thread that never returns
cannot be cancelled from inside the request. It stops renewing, so its row
expires after the lease and any late write is fenced; the stuck worker itself
keeps its slot only until the bounded renewal lifetime ends.

Only hashed request identities and the actor subject are stored: no request
payload, provider endpoint, credential or model output is persisted here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal
from uuid import uuid4

from graph_service.business.repository import BusinessRepository

MODEL_CALL_REQUEST_VERSION = 1
MODEL_CALL_RETRY_AFTER_SECONDS = 5
MODEL_CALL_LEASE_SECONDS = 600
MODEL_CALL_MAX_LIFETIME_SECONDS = 60 * 60
MODEL_CALL_RENEW_INTERVAL_DIVISOR = 3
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
        max_lifetime_seconds: int = MODEL_CALL_MAX_LIFETIME_SECONDS,
        receipt_seconds: int = MODEL_CALL_RECEIPT_SECONDS,
        max_rows: int = MODEL_CALL_MAX_ROWS,
    ) -> None:
        for name, value in (
            ('global_limit', global_limit),
            ('actor_limit', actor_limit),
            ('actor_window_limit', actor_window_limit),
            ('actor_window_seconds', actor_window_seconds),
            ('lease_seconds', lease_seconds),
            ('max_lifetime_seconds', max_lifetime_seconds),
            ('receipt_seconds', receipt_seconds),
            ('max_rows', max_rows),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if receipt_seconds < actor_window_seconds:
            raise ValueError('receipt_seconds must not be shorter than actor_window_seconds')
        if max_lifetime_seconds < lease_seconds:
            raise ValueError('max_lifetime_seconds must not be shorter than lease_seconds')
        self._connection = business_repository._connection
        self._lock = business_repository._lock
        self.database_path = business_repository.database_path
        self.global_limit = global_limit
        self.actor_limit = actor_limit
        self.actor_window_limit = actor_window_limit
        self.actor_window_seconds = actor_window_seconds
        self.lease_seconds = lease_seconds
        self.max_lifetime_seconds = max_lifetime_seconds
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

        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                current = _utc(now)
                now_text = current.isoformat()
                expires_text = (current + timedelta(seconds=self.lease_seconds)).isoformat()
                ledger_rows = self._expire_and_trim(current, now_text)
                existing = None
                if idempotency_key is not None:
                    existing = self._connection.execute(
                        'SELECT admission_id, actor_subject, operation, request_hash, '
                        'resource_ref, status, outcome '
                        'FROM business_model_call_admissions '
                        'WHERE idempotency_key = ? AND actor_subject = ?',
                        (idempotency_key, actor_subject),
                    ).fetchone()
                    if existing is None:
                        existing = self._connection.execute(
                            'SELECT admission_id, actor_subject, operation, request_hash, '
                            'resource_ref, status, outcome '
                            'FROM business_model_call_admissions '
                            'WHERE idempotency_key = ? AND actor_subject IS NULL',
                            (idempotency_key,),
                        ).fetchone()
                    if existing is not None:
                        if (
                            existing['actor_subject'] is not None
                            and existing['actor_subject'] != actor_subject
                        ) or (
                            existing['operation'] != operation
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

                self._check_limits(actor_subject, current)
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
                    if ledger_rows >= self.max_rows:
                        raise ModelCallBusyError(
                            MODEL_CALL_CAPACITY_DETAIL,
                            scope='global',
                            retry_after_seconds=self._ledger_retry_after(current),
                        )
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
                self._connection.execute(
                    'INSERT INTO business_model_call_attempts '
                    '(admission_id, actor_subject, started_at) VALUES (?, ?, ?)',
                    (admission_id, actor_subject, now_text),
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
        return self._settle(ticket, outcome=outcome, now=now, connection=connection)

    def fail(
        self,
        ticket: ModelCallTicket,
        *,
        now: datetime | None = None,
        connection: sqlite3.Connection | None = None,
    ) -> bool:
        """Release a failed or cancelled reservation so the key can be retried."""

        return self._settle(ticket, outcome=None, now=now, connection=connection)

    def _settle(
        self,
        ticket: ModelCallTicket,
        *,
        outcome: str | None,
        now: datetime | None,
        connection: sqlite3.Connection | None,
    ) -> bool:
        def update(database: sqlite3.Connection) -> bool:
            # Read the clock after obtaining the write lock. A ticket can
            # expire while waiting for another transaction, before reaping.
            current = _utc(now)
            now_text = current.isoformat()
            status = _FAILED if outcome is None else _COMPLETED
            expiry = (
                current if outcome is None else current + timedelta(seconds=self.receipt_seconds)
            )
            cursor = database.execute(
                'UPDATE business_model_call_admissions '
                'SET status = ?, outcome = ?, updated_at = ?, expires_at = ? '
                'WHERE admission_id = ? AND lease_token = ? AND status = ? AND expires_at > ?',
                (
                    status,
                    outcome,
                    now_text,
                    expiry.isoformat(),
                    ticket.admission_id,
                    ticket.lease_token,
                    _RUNNING,
                    now_text,
                ),
            )
            return cursor.rowcount == 1

        if connection is not None:
            return update(connection)
        with self._lock, self._connection:
            self._connection.execute('BEGIN IMMEDIATE')
            return update(self._connection)

    def renew(self, ticket: ModelCallTicket, *, now: datetime | None = None) -> bool:
        """Extend a running lease; returns False once the ticket lost ownership.

        Renewal keeps a long local call inside the concurrency bound, but it is
        not a promise that the work finishes: a crashed process cannot renew,
        and the bounded lifetime in ``hold_lease`` stops a leaked call from
        renewing forever. Late settlement is rejected by ``complete``/``fail``
        because they check the lease token and expiry in the same write.
        """

        with self._lock, self._connection:
            self._connection.execute('BEGIN IMMEDIATE')
            current = _utc(now)
            now_text = current.isoformat()
            cursor = self._connection.execute(
                'UPDATE business_model_call_admissions '
                'SET updated_at = ?, expires_at = ? '
                'WHERE admission_id = ? AND lease_token = ? AND status = ? AND expires_at > ?',
                (
                    now_text,
                    (current + timedelta(seconds=self.lease_seconds)).isoformat(),
                    ticket.admission_id,
                    ticket.lease_token,
                    _RUNNING,
                    now_text,
                ),
            )
            return cursor.rowcount == 1

    @asynccontextmanager
    async def hold_lease(self, ticket: ModelCallTicket) -> AsyncIterator[None]:
        """Renew ``ticket`` while the guarded local work is still in flight.

        Renewal stops when the block exits, when ownership is lost, or at
        ``max_lifetime_seconds``. The caller still settles the ticket itself
        (``complete`` or ``fail``): this only prevents a live local call from
        being expired by another admission. A cancellation is drained by the
        caller's owned-work helper before the ticket is released, so an
        unjoined worker is never counted as released.
        """

        interval = max(self.lease_seconds / MODEL_CALL_RENEW_INTERVAL_DIVISOR, 0.01)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.max_lifetime_seconds

        async def renew_until_settled() -> None:
            while True:
                await asyncio.sleep(interval)
                if loop.time() >= deadline:
                    return
                if not self.renew(ticket):
                    return

        task = asyncio.create_task(renew_until_settled())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task

    def _check_limits(self, actor_subject: str, current: datetime) -> None:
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
            'SELECT COUNT(*), MIN(started_at) FROM business_model_call_attempts '
            'WHERE actor_subject = ? AND started_at >= ?',
            (actor_subject, window_start),
        ).fetchone()
        if window[0] >= self.actor_window_limit:
            raise ModelCallBusyError(
                MODEL_CALL_ACTOR_RATE_DETAIL,
                scope='actor',
                retry_after_seconds=self._bounded_retry_after(
                    window[1], self.actor_window_seconds, current
                ),
            )

    def _expire_and_trim(self, current: datetime, now_text: str) -> int:
        """Expire dead leases and trim only bookkeeping that no longer counts.

        A running row is expired only when its lease was not renewed, which
        covers a crashed or restarted process. The rolling-window attempt rows
        and the terminal receipts are deleted strictly after their live
        window, in bounded batches. The returned ledger size lets admission
        reject new rows instead of deleting a receipt that is still replayable.
        """

        self._connection.execute(
            'UPDATE business_model_call_admissions SET status = ?, updated_at = ? '
            'WHERE status = ? AND expires_at <= ?',
            (_EXPIRED, now_text, _RUNNING, now_text),
        )
        window_start = (current - timedelta(seconds=self.actor_window_seconds)).isoformat()
        self._connection.execute(
            'DELETE FROM business_model_call_attempts WHERE attempt_id IN ('
            'SELECT attempt_id FROM business_model_call_attempts '
            'WHERE started_at < ? ORDER BY started_at LIMIT ?)',
            (window_start, MODEL_CALL_TRIM_BATCH),
        )
        cutoff_text = (current - timedelta(seconds=self.receipt_seconds)).isoformat()
        self._connection.execute(
            'DELETE FROM business_model_call_admissions WHERE admission_id IN ('
            'SELECT admission_id FROM business_model_call_admissions '
            'WHERE status != ? AND updated_at < ? ORDER BY updated_at LIMIT ?)',
            (_RUNNING, cutoff_text, MODEL_CALL_TRIM_BATCH),
        )
        return self._connection.execute(
            'SELECT COUNT(*) FROM business_model_call_admissions'
        ).fetchone()[0]

    def _ledger_retry_after(self, current: datetime) -> int:
        running_expiry, terminal_updated = self._connection.execute(
            'SELECT MIN(CASE WHEN status = ? THEN expires_at END), '
            'MIN(CASE WHEN status != ? THEN updated_at END) '
            'FROM business_model_call_admissions',
            (_RUNNING, _RUNNING),
        ).fetchone()
        candidates: list[datetime] = []
        if isinstance(running_expiry, str):
            with suppress(ValueError):
                candidates.append(datetime.fromisoformat(running_expiry))
        if isinstance(terminal_updated, str):
            with suppress(ValueError):
                candidates.append(
                    datetime.fromisoformat(terminal_updated)
                    + timedelta(seconds=self.receipt_seconds)
                )
        if not candidates:
            return MODEL_CALL_RETRY_AFTER_SECONDS
        retry_after = int((min(candidates) - current).total_seconds()) + 1
        return min(max(retry_after, 1), self.receipt_seconds)

    def _bounded_retry_after(self, oldest: object, window_seconds: int, current: datetime) -> int:
        retry_after = window_seconds
        if isinstance(oldest, str):
            try:
                released_at = datetime.fromisoformat(oldest) + timedelta(seconds=window_seconds)
                retry_after = int((released_at - current).total_seconds()) + 1
            except ValueError:
                pass
        return min(max(retry_after, 1), window_seconds)


def _utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(UTC)
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _require_bounded_text(name: str, value: object, max_length: int) -> None:
    if not isinstance(value, str) or not value or len(value) > max_length:
        raise ValueError(f'{name} must contain 1 to {max_length} characters')
