from __future__ import annotations

import hashlib
import hmac
import json
import logging
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from graph_service.business.provider_config import (
    PROVIDER_CONFIG_FINGERPRINT_KEY,
    provider_config_fingerprint,
)

logger = logging.getLogger(__name__)
_FINAL_STAGES = frozenset({'review', 'completed'})
_WAL_RETRY_INTERVAL_SECONDS = 0.01
_MALFORMED_RECONCILIATION_LOG_INTERVAL_SECONDS = 60.0
_MALFORMED_LIST_LOG_INTERVAL_SECONDS = 60.0
# Fixed, sanitized error stored on a quarantined job record. It deliberately
# carries no row content, payload, UUID, timestamp, or secret material.
MALFORMED_JOB_QUARANTINE_ERROR = 'job record is malformed and was quarantined'
MAX_IDEMPOTENCY_KEY_LENGTH = 200
MAX_IDEMPOTENCY_ALIASES_PER_JOB = 8
STAGE_ARTIFACT_SCHEMA_VERSION = 'stage-artifact.v1'
STAGE_REPRODUCIBILITY_VERSION = 'stage-reproducibility.v1'
MAX_STAGE_ARTIFACTS_PER_SIDE = 100
_STAGE_SHA256_PATTERN = r'^[0-9a-f]{64}$'
DOCUMENT_INGEST_JOB_TYPE = 'document_ingest'
PAGE_ENRICHMENT_JOB_TYPE = 'page_enrichment'
GENERATION_JOB_TYPE = 'dataset_generation'
GENERATION_RESOURCE_KEY_PREFIX = 'dataset-generation:'
# One predicate for every generation job of a task, shared by the queue and by
# the repository's reconciliation transaction so both read the same history on
# their own SQLite connection.
GENERATION_TASK_JOB_FILTER = (
    'job_type = ? AND resource_key = ? AND '
    'CASE WHEN json_valid(payload) THEN CASE WHEN '
    "json_type(payload, '$.task_id') = 'text' THEN "
    "json_extract(payload, '$.task_id') = ? ELSE 0 END ELSE 0 END"
)


def generation_resource_key(task_id: str) -> str:
    """Return the active-resource key shared by all jobs for one generation task."""
    if not isinstance(task_id, str) or not task_id:
        raise ValueError('task_id must be a non-empty string')
    return f'{GENERATION_RESOURCE_KEY_PREFIX}{task_id}'


QUEUE_CAPACITY_EXCEEDED_ERROR = 'job queue is at capacity; retry later'
ACTOR_QUOTA_EXCEEDED_ERROR = 'active job limit reached for this account; retry later'
ACTIVE_RESOURCE_OVERLAP_ERROR = 'requested work overlaps an active job for the same resource'

CANCELLATION_REASON_CANCELLED = 'cancelled'
CANCELLATION_REASON_REQUESTED = 'cancellation_requested'
CANCELLATION_REASON_ALREADY_REQUESTED = 'cancellation_already_requested'
CANCELLATION_REASON_ALREADY_CANCELLED = 'already_cancelled'
CANCELLATION_REASON_FINAL_STAGE = 'final_stage'
CANCELLATION_REASON_ALREADY_SUCCEEDED = 'already_succeeded'
CANCELLATION_REASON_ALREADY_FAILED = 'already_failed'


def _active_status_values() -> tuple[str, str, str]:
    return (
        JobStatus.QUEUED.value,
        JobStatus.RUNNING.value,
        JobStatus.RETRY_WAIT.value,
    )


def _bounded_resource_key(prefix: str, identity: str) -> str:
    value = f'{prefix}:{identity}'
    if len(value) <= 200:
        return value
    digest = hashlib.sha256(identity.encode()).hexdigest()
    prefix_digest = hashlib.sha256(prefix.encode()).hexdigest()[:32]
    return f'{prefix[:80]}:{prefix_digest}:sha256:{digest}'


def document_ingest_resource_key(document_id: str) -> str:
    """Return the stable active-resource identity shared by one document's ingestion."""
    if not isinstance(document_id, str) or not document_id:
        raise ValueError('document_id must be a non-empty string')
    return _bounded_resource_key('document-ingest', document_id)


def page_enrichment_resource_key(document_id: str, page_numbers: Iterable[int] | None) -> str:
    """Return the stable identity for one normalized page-enrichment selection."""
    if not isinstance(document_id, str) or not document_id:
        raise ValueError('document_id must be a non-empty string')
    pages = sorted(
        {
            page_number
            for page_number in page_numbers or ()
            if isinstance(page_number, int) and not isinstance(page_number, bool)
        }
    )
    identity = 'all-needed' if not pages else ','.join(str(page_number) for page_number in pages)
    return _bounded_resource_key(f'page-enrichment:{document_id}', identity)


def _legacy_duplicate_resource_key(resource_key: str, job_id: str) -> str:
    return _bounded_resource_key(resource_key, f'legacy-duplicate:{job_id}')


def _page_number_set(value: Any) -> frozenset[int] | None:
    """Return a normalized page selection, or None when it is not a valid list."""
    if not isinstance(value, list):
        return None
    pages: set[int] = set()
    for page_number in value:
        if not isinstance(page_number, int) or isinstance(page_number, bool) or page_number < 1:
            return None
        pages.add(page_number)
    return frozenset(pages)


def _is_sqlite_lock_error(error: sqlite3.OperationalError) -> bool:
    error_code = getattr(error, 'sqlite_errorcode', None)
    if isinstance(error_code, int):
        return (error_code & 0xFF) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    message = str(error).lower()
    return 'locked' in message or 'busy' in message


class JobStatus(StrEnum):
    QUEUED = 'queued'
    RUNNING = 'running'
    RETRY_WAIT = 'retry_wait'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


class Job(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    job_id: UUID
    job_type: str
    payload: dict[str, Any]
    request_hash: str = ''
    status: JobStatus
    attempt: int = Field(ge=0)
    max_attempts: int = Field(ge=1)
    progress: int = Field(ge=0, le=100)
    stage: str | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    domain_reconciled: bool = False
    idempotency_key: str | None = None
    resource_key: str | None = None
    actor_subject: str | None = None
    lease_owner: str | None = None
    lease_token: str | None = None
    lease_expires_at: datetime | None = None
    cancellation_requested: bool
    available_at: datetime
    created_at: datetime
    updated_at: datetime


def generation_task_id(job: Job) -> UUID | None:
    """Return the task UUID recorded on a generation job payload, if it is valid."""
    task_id = job.payload.get('task_id')
    if not isinstance(task_id, str) or not task_id:
        return None
    try:
        return UUID(task_id)
    except ValueError:
        return None


class StageArtifactRef(BaseModel):
    """Immutable, content-addressed reference to one stage input or output.

    The SHA-256 digest and optional byte size identify the exact content while
    ``uri`` locates the immutable stored artifact. The reference itself is
    serialized as part of the append-only stage event; it never carries inline
    artifact content.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    name: str = Field(min_length=1, max_length=200)
    kind: str = Field(min_length=1, max_length=100)
    uri: str = Field(min_length=1, max_length=2000)
    sha256: str = Field(pattern=_STAGE_SHA256_PATTERN)
    size_bytes: int | None = Field(default=None, ge=0)
    media_type: str | None = Field(default=None, max_length=200)

    @field_validator('name', 'kind', 'uri', 'media_type')
    @classmethod
    def _validate_bounded_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError('artifact reference text fields must not be blank')
        if any(ord(character) < 32 or ord(character) == 127 for character in value):
            raise ValueError('artifact reference text fields must not contain control characters')
        return value

    @classmethod
    def for_bytes(
        cls,
        *,
        name: str,
        kind: str,
        uri: str,
        content: bytes,
        media_type: str | None = None,
    ) -> StageArtifactRef:
        """Build a reference for exact bytes without retaining their content."""
        if not isinstance(content, bytes):
            raise ValueError('artifact content must be bytes')
        return cls(
            name=name,
            kind=kind,
            uri=uri,
            sha256=hashlib.sha256(content).hexdigest(),
            size_bytes=len(content),
            media_type=media_type,
        )

    @classmethod
    def for_json(
        cls,
        *,
        name: str,
        kind: str,
        uri: str,
        value: Any,
        media_type: str = 'application/json',
    ) -> StageArtifactRef:
        """Build a reference for canonical JSON stage input or output."""
        encoded = _canonical_json(value).encode('utf-8', 'surrogatepass')
        return cls.for_bytes(
            name=name,
            kind=kind,
            uri=uri,
            content=encoded,
            media_type=media_type,
        )


class JobEvent(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    event_id: int
    job_id: UUID
    event_type: str
    status: JobStatus
    stage: str | None = None
    progress: int = Field(ge=0, le=100)
    attempt: int = Field(ge=0)
    detail: dict[str, Any] | None = None
    input_artifacts: tuple[StageArtifactRef, ...] = ()
    output_artifacts: tuple[StageArtifactRef, ...] = ()
    input_snapshot_sha256: str | None = None
    output_snapshot_sha256: str | None = None
    reproducibility_sha256: str | None = None
    occurred_at: datetime


class JobQueueError(Exception):
    """Base error raised by the persistent job queue."""


class ActiveResourceConflictError(JobQueueError):
    def __init__(self, job: Job):
        super().__init__('an active job already owns this resource')
        self.job_id = job.job_id
        actor = job.actor_subject
        if actor is None:
            payload_actor = job.payload.get('actor') if isinstance(job.payload, dict) else None
            if isinstance(payload_actor, str) and payload_actor:
                actor = payload_actor
        self.actor_subject = actor


class ActiveResourceOverlapError(JobQueueError):
    """Raised when new work overlaps an active job that owns part of the same resource."""

    def __init__(self) -> None:
        super().__init__(ACTIVE_RESOURCE_OVERLAP_ERROR)


class QueueCapacityExceededError(JobQueueError):
    """Raised when the global active-job backlog is at its configured limit."""

    def __init__(self, limit: int):
        super().__init__(QUEUE_CAPACITY_EXCEEDED_ERROR)
        self.limit = limit


class ActorQuotaExceededError(JobQueueError):
    """Raised when one authenticated actor already owns the maximum active work."""

    def __init__(self, limit: int):
        super().__init__(ACTOR_QUOTA_EXCEEDED_ERROR)
        self.limit = limit


@dataclass(frozen=True)
class QueueDepth:
    """Aggregate active-work counters, without job, user or scope identifiers."""

    active: int
    queued: int
    running: int
    retry_wait: int
    oldest_claimable_waiting_age_seconds: float | None
    expired_running_leases: int
    unreconciled_terminal: int


@dataclass(frozen=True)
class JobListPage:
    """One ordered page of visible jobs plus the total matching visible jobs."""

    jobs: list[Job]
    total: int


@dataclass(frozen=True)
class JobEventPage:
    """One ordered event window plus continuation metadata for older events."""

    events: list[JobEvent]
    total: int
    has_more: bool
    next_before_event_id: int | None


@dataclass(frozen=True)
class CancellationOutcome:
    """Request-specific result of one cancellation attempt.

    ``effective`` is true when the job is cancelled or its cancellation is
    already pending at the next worker boundary. It is false when the request
    was ignored because the job is terminal or is protected in a final stage.
    ``reason`` is a fixed machine code that can be returned by the API and
    recorded in the job event audit trail without exposing payload data.
    """

    job: Job
    effective: bool
    reason: str


class JobNotFoundError(JobQueueError):
    pass


class IdempotencyConflictError(JobQueueError):
    pass


class LeaseLostError(JobQueueError):
    pass


class JobCancelledError(JobQueueError):
    pass


class SQLiteJobQueue:
    """SQLite-backed queue for durable jobs in a single-writer deployment."""

    def __init__(
        self,
        database_path: str = 'business.db',
        *,
        busy_timeout_ms: int = 10_000,
        active_limit: int | None = None,
        actor_active_limit: int | None = None,
    ):
        if busy_timeout_ms < 0:
            raise ValueError('busy_timeout_ms must be non-negative')
        if active_limit is not None and active_limit < 1:
            raise ValueError('active_limit must be at least 1 when configured')
        if actor_active_limit is not None and actor_active_limit < 1:
            raise ValueError('actor_active_limit must be at least 1 when configured')
        self.database_path = database_path
        self.active_limit = active_limit
        self.actor_active_limit = actor_active_limit
        if database_path != ':memory:':
            Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._busy_timeout_ms = busy_timeout_ms
        self._malformed_reconciliation_logged_at: float | None = None
        self._malformed_list_logged_at: float | None = None
        self._connection = sqlite3.connect(
            database_path,
            timeout=busy_timeout_ms / 1000,
            check_same_thread=False,
            isolation_level=None,
        )
        try:
            self._connection.row_factory = sqlite3.Row
            self._connection.execute('PRAGMA foreign_keys = ON')
            self._connection.execute(f'PRAGMA busy_timeout = {busy_timeout_ms}')
            if database_path != ':memory:':
                self._enable_wal_mode()
            self._initialize()
        except BaseException:
            self._connection.close()
            raise

    def _enable_wal_mode(self) -> None:
        deadline = time.monotonic() + self._busy_timeout_ms / 1000
        while True:
            try:
                self._connection.execute('PRAGMA journal_mode = WAL')
                return
            except sqlite3.OperationalError as error:
                if not _is_sqlite_lock_error(error) or self._busy_timeout_ms == 0:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(_WAL_RETRY_INTERVAL_SECONDS, remaining))

    def _initialize(self) -> None:
        with self._lock:
            self._connection.execute('PRAGMA foreign_keys = OFF')
            try:
                self._connection.execute('BEGIN IMMEDIATE')
                try:
                    self._initialize_schema()
                    self._connection.commit()
                except BaseException:
                    self._connection.rollback()
                    raise
            finally:
                # SQLite ignores PRAGMA foreign_keys changes inside a transaction,
                # so it must be restored only after commit or rollback completes.
                self._connection.execute('PRAGMA foreign_keys = ON')

    def _initialize_schema(self) -> None:
        for statement in (
            """
            CREATE TABLE IF NOT EXISTS business_jobs (
                job_id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                progress INTEGER NOT NULL,
                stage TEXT,
                error TEXT,
                result TEXT,
                domain_reconciled INTEGER NOT NULL DEFAULT 0,
                idempotency_key TEXT,
                resource_key TEXT,
                actor_subject TEXT,
                lease_owner TEXT,
                lease_token TEXT,
                lease_expires_at TEXT,
                cancellation_requested INTEGER NOT NULL,
                available_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS business_job_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES business_jobs(job_id),
                event_type TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT,
                progress INTEGER NOT NULL,
                attempt INTEGER NOT NULL,
                detail TEXT,
                input_artifacts TEXT,
                output_artifacts TEXT,
                input_snapshot_sha256 TEXT,
                output_snapshot_sha256 TEXT,
                reproducibility_sha256 TEXT,
                occurred_at TEXT NOT NULL
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS business_job_events_job
            ON business_job_events(job_id, event_id)
            """,
            """
            CREATE INDEX IF NOT EXISTS business_job_events_occurred_at
            ON business_job_events(occurred_at, event_id)
            """,
            """
            CREATE TABLE IF NOT EXISTS business_job_queue_migrations (
                migration TEXT PRIMARY KEY,
                applied_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS business_job_queue_rotation (
                singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                last_actor_key TEXT
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS business_job_idempotency_aliases (
                idempotency_key TEXT NOT NULL,
                actor_subject TEXT,
                job_type TEXT NOT NULL,
                job_id TEXT NOT NULL REFERENCES business_jobs(job_id),
                created_at TEXT NOT NULL
            )
            """,
        ):
            self._connection.execute(statement)
        columns = {
            row['name'] for row in self._connection.execute('PRAGMA table_info(business_jobs)')
        }
        if 'result' not in columns:
            self._connection.execute('ALTER TABLE business_jobs ADD COLUMN result TEXT')
        if 'domain_reconciled' not in columns:
            self._connection.execute(
                'ALTER TABLE business_jobs ADD COLUMN domain_reconciled INTEGER NOT NULL DEFAULT 0'
            )
        if 'resource_key' not in columns:
            self._connection.execute('ALTER TABLE business_jobs ADD COLUMN resource_key TEXT')
        if 'actor_subject' not in columns:
            self._connection.execute('ALTER TABLE business_jobs ADD COLUMN actor_subject TEXT')
        if 'resource_identity' not in columns:
            self._connection.execute('ALTER TABLE business_jobs ADD COLUMN resource_identity TEXT')

        self._migrate_idempotency_actor_scope()
        self._migrate_idempotency_actor_operation_scope()
        self._migrate_resource_keys()
        self._migrate_stage_artifact_columns()
        # The actor-scope migration rebuilds both tables and drops every index
        # attached to them, so every required index is ensured after migration.
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_jobs_ready '
            'ON business_jobs(status, available_at, created_at)'
        )
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_jobs_expired_lease '
            'ON business_jobs(status, lease_expires_at)'
        )
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_job_idempotency_aliases_job '
            'ON business_job_idempotency_aliases(job_id)'
        )
        self._connection.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS business_jobs_active_resource '
            'ON business_jobs(resource_key) WHERE resource_key IS NOT NULL '
            "AND status IN ('queued', 'running', 'retry_wait')"
        )
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_jobs_resource '
            'ON business_jobs(resource_key, created_at, job_id)'
        )
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_jobs_resource_identity '
            'ON business_jobs(resource_identity, status) '
            'WHERE resource_identity IS NOT NULL'
        )
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_jobs_actor_active '
            'ON business_jobs(actor_subject, status) WHERE actor_subject IS NOT NULL'
        )
        self._connection.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS business_jobs_idempotency_actor_scope '
            "ON business_jobs(COALESCE(actor_subject, ''), job_type, idempotency_key) "
            'WHERE idempotency_key IS NOT NULL'
        )
        self._connection.execute(
            'DROP INDEX IF EXISTS business_job_idempotency_aliases_actor_scope'
        )
        self._connection.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS business_job_idempotency_aliases_actor_scope '
            'ON business_job_idempotency_aliases('
            "COALESCE(actor_subject, ''), job_type, idempotency_key) "
            'WHERE idempotency_key IS NOT NULL'
        )
        # Partial over unreconciled rows only: the queue-depth terminal
        # count seeks terminal statuses here instead of reading retained
        # history or decoding payloads.
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_jobs_unreconciled '
            'ON business_jobs(status) WHERE domain_reconciled = 0'
        )
        self._connection.execute(
            'CREATE INDEX IF NOT EXISTS business_jobs_list_order '
            'ON business_jobs(updated_at DESC, job_id DESC)'
        )
        self._connection.execute(
            """
            CREATE TRIGGER IF NOT EXISTS business_job_events_stage_artifacts_immutable
            BEFORE UPDATE OF input_artifacts, output_artifacts, input_snapshot_sha256,
                output_snapshot_sha256, reproducibility_sha256
            ON business_job_events
            WHEN OLD.input_artifacts IS NOT NEW.input_artifacts
                OR OLD.output_artifacts IS NOT NEW.output_artifacts
                OR OLD.input_snapshot_sha256 IS NOT NEW.input_snapshot_sha256
                OR OLD.output_snapshot_sha256 IS NOT NEW.output_snapshot_sha256
                OR OLD.reproducibility_sha256 IS NOT NEW.reproducibility_sha256
            BEGIN
                SELECT RAISE(ABORT, 'job event stage artifacts are immutable');
            END
            """
        )

    def _migrate_stage_artifact_columns(self) -> None:
        columns = {
            row['name']
            for row in self._connection.execute('PRAGMA table_info(business_job_events)')
        }
        for column in (
            'input_artifacts',
            'output_artifacts',
            'input_snapshot_sha256',
            'output_snapshot_sha256',
            'reproducibility_sha256',
        ):
            if column not in columns:
                self._connection.execute(
                    f'ALTER TABLE business_job_events ADD COLUMN {column} TEXT'
                )
        migration = 'stage_artifact_columns_v1'
        applied = self._connection.execute(
            'SELECT 1 FROM business_job_queue_migrations WHERE migration = ?',
            (migration,),
        ).fetchone()
        if applied is None:
            self._connection.execute(
                'INSERT INTO business_job_queue_migrations (migration, applied_at) VALUES (?, ?)',
                (migration, _iso(_utc_now())),
            )

    def _migrate_idempotency_actor_scope(self) -> None:
        migration = 'idempotency_actor_scope_v1'
        applied = self._connection.execute(
            'SELECT 1 FROM business_job_queue_migrations WHERE migration = ?',
            (migration,),
        ).fetchone()
        if applied is not None:
            return
        self._connection.execute('PRAGMA legacy_alter_table = ON')
        legacy_columns = {
            row['name'] for row in self._connection.execute('PRAGMA table_info(business_jobs)')
        }
        has_resource_identity = 'resource_identity' in legacy_columns
        # Rebuild business_jobs without the legacy global UNIQUE on idempotency_key.
        self._connection.execute(
            'ALTER TABLE business_jobs RENAME TO business_jobs_legacy_idempotency'
        )
        self._connection.execute(
            """CREATE TABLE business_jobs (
                job_id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                progress INTEGER NOT NULL,
                stage TEXT,
                error TEXT,
                result TEXT,
                domain_reconciled INTEGER NOT NULL DEFAULT 0,
                idempotency_key TEXT,
                resource_key TEXT,
                actor_subject TEXT,
                lease_owner TEXT,
                lease_token TEXT,
                lease_expires_at TEXT,
                cancellation_requested INTEGER NOT NULL,
                available_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                resource_identity TEXT
            )"""
        )
        columns = [
            'job_id',
            'job_type',
            'payload',
            'request_hash',
            'status',
            'attempt',
            'max_attempts',
            'progress',
            'stage',
            'error',
            'result',
            'domain_reconciled',
            'idempotency_key',
            'resource_key',
            'actor_subject',
            'lease_owner',
            'lease_token',
            'lease_expires_at',
            'cancellation_requested',
            'available_at',
            'created_at',
            'updated_at',
        ]
        if has_resource_identity:
            columns.append('resource_identity')
        select_columns = list(columns)
        if not has_resource_identity:
            select_columns = [c if c != 'resource_identity' else 'NULL' for c in select_columns]
        self._connection.execute(
            'INSERT INTO business_jobs (' + ', '.join(columns) + ') '
            'SELECT ' + ', '.join(select_columns) + ' FROM business_jobs_legacy_idempotency'
        )
        self._connection.execute('DROP TABLE business_jobs_legacy_idempotency')
        alias_columns = {
            row['name']
            for row in self._connection.execute(
                'PRAGMA table_info(business_job_idempotency_aliases)'
            )
        }
        has_alias_job_type = 'job_type' in alias_columns
        # Rebuild aliases without the legacy PRIMARY KEY on idempotency_key and
        # include the operation (job_type) in the actor-scoped namespace.
        self._connection.execute(
            'ALTER TABLE business_job_idempotency_aliases RENAME TO business_job_idempotency_aliases_legacy'
        )
        self._connection.execute(
            """CREATE TABLE business_job_idempotency_aliases (
                idempotency_key TEXT NOT NULL,
                actor_subject TEXT,
                job_type TEXT NOT NULL,
                job_id TEXT NOT NULL REFERENCES business_jobs(job_id),
                created_at TEXT NOT NULL
            )"""
        )
        alias_job_type = (
            "COALESCE(a.job_type, j.job_type, '')"
            if has_alias_job_type
            else ("COALESCE(j.job_type, '')")
        )
        self._connection.execute(
            'INSERT INTO business_job_idempotency_aliases '
            '(idempotency_key, actor_subject, job_type, job_id, created_at) '
            f'SELECT a.idempotency_key, j.actor_subject, {alias_job_type}, '
            'a.job_id, a.created_at '
            'FROM business_job_idempotency_aliases_legacy AS a '
            'LEFT JOIN business_jobs AS j ON j.job_id = a.job_id'
        )
        self._connection.execute('DROP TABLE business_job_idempotency_aliases_legacy')
        self._connection.execute('PRAGMA legacy_alter_table = OFF')
        self._connection.execute(
            'INSERT INTO business_job_queue_migrations (migration, applied_at) VALUES (?, ?)',
            (migration, _iso(_utc_now())),
        )

    def _migrate_idempotency_actor_operation_scope(self) -> None:
        migration = 'idempotency_actor_operation_scope_v2'
        applied = self._connection.execute(
            'SELECT 1 FROM business_job_queue_migrations WHERE migration = ?',
            (migration,),
        ).fetchone()
        if applied is not None:
            return
        alias_columns = {
            row['name']
            for row in self._connection.execute(
                'PRAGMA table_info(business_job_idempotency_aliases)'
            )
        }
        if 'job_type' not in alias_columns:
            self._connection.execute('PRAGMA legacy_alter_table = ON')
            self._connection.execute(
                'ALTER TABLE business_job_idempotency_aliases RENAME TO '
                'business_job_idempotency_aliases_operation_legacy'
            )
            self._connection.execute(
                """CREATE TABLE business_job_idempotency_aliases (
                    idempotency_key TEXT NOT NULL,
                    actor_subject TEXT,
                    job_type TEXT NOT NULL,
                    job_id TEXT NOT NULL REFERENCES business_jobs(job_id),
                    created_at TEXT NOT NULL
                )"""
            )
            self._connection.execute(
                'INSERT INTO business_job_idempotency_aliases '
                '(idempotency_key, actor_subject, job_type, job_id, created_at) '
                "SELECT a.idempotency_key, j.actor_subject, COALESCE(j.job_type, ''), "
                'a.job_id, a.created_at '
                'FROM business_job_idempotency_aliases_operation_legacy AS a '
                'LEFT JOIN business_jobs AS j ON j.job_id = a.job_id'
            )
            self._connection.execute('DROP TABLE business_job_idempotency_aliases_operation_legacy')
            self._connection.execute('PRAGMA legacy_alter_table = OFF')
        self._connection.execute(
            'INSERT INTO business_job_queue_migrations (migration, applied_at) VALUES (?, ?)',
            (migration, _iso(_utc_now())),
        )

    def _migrate_resource_keys(self) -> None:
        self._migrate_generation_resource_keys()
        self._migrate_document_resource_keys()
        self._migrate_document_resource_identity()

    def _migrate_generation_resource_keys(self) -> None:
        migration = 'resource_key_backfill_v1'
        applied = self._connection.execute(
            'SELECT 1 FROM business_job_queue_migrations WHERE migration = ?',
            (migration,),
        ).fetchone()
        if applied is not None:
            return
        self._backfill_resource_keys()
        self._connection.execute(
            'INSERT INTO business_job_queue_migrations (migration, applied_at) VALUES (?, ?)',
            (migration, _iso(_utc_now())),
        )

    def _backfill_resource_keys(self) -> None:
        active_statuses = (
            JobStatus.QUEUED.value,
            JobStatus.RUNNING.value,
            JobStatus.RETRY_WAIT.value,
        )
        legacy_rows = self._connection.execute(
            'SELECT job_id, payload, status, resource_key, created_at '
            'FROM business_jobs WHERE resource_key IS NULL AND job_type = ? '
            'ORDER BY created_at, job_id',
            ('dataset_generation',),
        ).fetchall()

        active_legacy_keys: dict[str, str] = {}
        for row in legacy_rows:
            resource_key = self._generation_resource_key(row['payload'])
            if resource_key is None:
                continue
            if row['status'] in active_statuses:
                active_legacy_keys[row['job_id']] = resource_key
            else:
                self._connection.execute(
                    'UPDATE business_jobs SET resource_key = ? WHERE job_id = ?',
                    (resource_key, row['job_id']),
                )

        active_rows = self._connection.execute(
            'SELECT job_id, status, resource_key, created_at FROM business_jobs '
            'WHERE job_type = ? AND status IN (?, ?, ?) '
            'ORDER BY created_at, job_id',
            ('dataset_generation', *active_statuses),
        ).fetchall()
        active_keys: dict[str, str] = {}
        canonical_by_key: dict[str, str] = {}
        for row in active_rows:
            resource_key = row['resource_key'] or active_legacy_keys.get(row['job_id'])
            if resource_key is None:
                continue
            active_keys[row['job_id']] = resource_key
            canonical_by_key.setdefault(resource_key, row['job_id'])

        now = _iso(_utc_now())
        for row in active_rows:
            resource_key = active_keys.get(row['job_id'])
            if resource_key is None:
                continue
            canonical_job_id = canonical_by_key[resource_key]
            if row['job_id'] != canonical_job_id:
                self._retire_legacy_duplicate(
                    row['job_id'],
                    resource_key=resource_key,
                    canonical_job_id=canonical_job_id,
                    now=now,
                )

        for row in active_rows:
            resource_key = active_keys.get(row['job_id'])
            if resource_key is None or row['job_id'] != canonical_by_key[resource_key]:
                continue
            if row['resource_key'] != resource_key:
                self._connection.execute(
                    'UPDATE business_jobs SET resource_key = ? WHERE job_id = ?',
                    (resource_key, row['job_id']),
                )

    @staticmethod
    def _generation_resource_key(payload_text: str) -> str | None:
        try:
            payload = json.loads(payload_text)
        except (TypeError, ValueError):
            return None
        task_id = payload.get('task_id') if isinstance(payload, dict) else None
        if not isinstance(task_id, str) or not task_id:
            return None
        return generation_resource_key(task_id)

    def _migrate_document_resource_keys(self) -> None:
        migration = 'resource_key_backfill_v2'
        applied = self._connection.execute(
            'SELECT 1 FROM business_job_queue_migrations WHERE migration = ?',
            (migration,),
        ).fetchone()
        if applied is not None:
            return
        self._backfill_document_resource_keys()
        self._connection.execute(
            'INSERT INTO business_job_queue_migrations (migration, applied_at) VALUES (?, ?)',
            (migration, _iso(_utc_now())),
        )

    def _backfill_document_resource_keys(self) -> None:
        """Assign document/page active identities without overwriting or retiring rows.

        Pre-upgrade rows keep their status, lease, result and error. One active row per
        natural identity keeps that identity; any other active duplicate receives a
        deterministic legacy-duplicate identity so the partial unique index stays valid
        and both jobs remain visible for reconciliation. No new duplicate can be
        enqueued after the migration because enqueue looks up the natural identity.
        """
        active_statuses = _active_status_values()
        claimed_keys = {
            row['resource_key']
            for row in self._connection.execute(
                'SELECT resource_key FROM business_jobs WHERE resource_key IS NOT NULL '
                'AND status IN (?, ?, ?)',
                active_statuses,
            )
        }
        active_legacy_rows: list[tuple[str, str, str]] = []
        last_rowid = 0
        while True:
            # Stream unbounded history in bounded batches. Only active legacy rows
            # stay in memory because they compete for one natural identity.
            legacy_rows = self._connection.execute(
                'SELECT rowid, job_id, job_type, payload, status, created_at '
                'FROM business_jobs WHERE rowid > ? AND resource_key IS NULL '
                'AND job_type IN (?, ?) ORDER BY rowid LIMIT ?',
                (
                    last_rowid,
                    DOCUMENT_INGEST_JOB_TYPE,
                    PAGE_ENRICHMENT_JOB_TYPE,
                    200,
                ),
            ).fetchall()
            if not legacy_rows:
                break
            for row in legacy_rows:
                natural_key = self._document_resource_key(row['job_type'], row['payload'])
                if natural_key is None:
                    continue
                if row['status'] in active_statuses:
                    active_legacy_rows.append((row['job_id'], natural_key, row['created_at']))
                else:
                    self._connection.execute(
                        'UPDATE business_jobs SET resource_key = ? WHERE job_id = ?',
                        (natural_key, row['job_id']),
                    )
            last_rowid = legacy_rows[-1]['rowid']

        for job_id, natural_key, _created_at in sorted(
            active_legacy_rows, key=lambda item: (item[2], item[0])
        ):
            assigned_key = natural_key
            if natural_key in claimed_keys:
                assigned_key = _legacy_duplicate_resource_key(natural_key, job_id)
            claimed_keys.add(assigned_key)
            self._connection.execute(
                'UPDATE business_jobs SET resource_key = ?, resource_identity = ? WHERE job_id = ?',
                (
                    assigned_key,
                    natural_key if assigned_key != natural_key else None,
                    job_id,
                ),
            )

    def _migrate_document_resource_identity(self) -> None:
        migration = 'resource_identity_backfill_v3'
        applied = self._connection.execute(
            'SELECT 1 FROM business_job_queue_migrations WHERE migration = ?',
            (migration,),
        ).fetchone()
        if applied is not None:
            return
        self._backfill_document_resource_identity()
        self._connection.execute(
            'INSERT INTO business_job_queue_migrations (migration, applied_at) VALUES (?, ?)',
            (migration, _iso(_utc_now())),
        )

    def _backfill_document_resource_identity(self) -> None:
        """Record the natural identity of active legacy duplicates in bounded batches.

        The resource key of a duplicate stays untouched; the identity only lets
        enqueue find it after its canonical row goes terminal. Rows are read with
        keyset pagination so an unbounded historical table is never loaded at once.
        """
        active_statuses = _active_status_values()
        last_rowid = 0
        while True:
            rows = self._connection.execute(
                'SELECT rowid, job_id, job_type, payload, resource_key '
                'FROM business_jobs WHERE rowid > ? AND resource_identity IS NULL '
                'AND resource_key IS NOT NULL AND job_type IN (?, ?) '
                'AND status IN (?, ?, ?) ORDER BY rowid LIMIT ?',
                (
                    last_rowid,
                    DOCUMENT_INGEST_JOB_TYPE,
                    PAGE_ENRICHMENT_JOB_TYPE,
                    *active_statuses,
                    200,
                ),
            ).fetchall()
            if not rows:
                return
            for row in rows:
                natural_key = self._document_resource_key(row['job_type'], row['payload'])
                if natural_key is None or natural_key == row['resource_key']:
                    continue
                self._connection.execute(
                    'UPDATE business_jobs SET resource_identity = ? WHERE job_id = ?',
                    (natural_key, row['job_id']),
                )
            last_rowid = rows[-1]['rowid']

    @staticmethod
    def _document_resource_key(job_type: str, payload_text: str) -> str | None:
        try:
            payload = json.loads(payload_text)
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        document_id = payload.get('document_id')
        if not isinstance(document_id, str) or not document_id:
            return None
        if job_type == DOCUMENT_INGEST_JOB_TYPE:
            return document_ingest_resource_key(document_id)
        if job_type != PAGE_ENRICHMENT_JOB_TYPE:
            return None
        page_numbers = payload.get('page_numbers')
        if not isinstance(page_numbers, list):
            page_numbers = []
        return page_enrichment_resource_key(document_id, page_numbers)

    def _retire_legacy_duplicate(
        self,
        job_id: str,
        *,
        resource_key: str,
        canonical_job_id: str,
        now: str,
    ) -> None:
        error = (
            'legacy duplicate job retired during resource migration; '
            f'canonical job {canonical_job_id} owns this resource'
        )
        self._connection.execute(
            'UPDATE business_jobs SET status = ?, error = ?, resource_key = ?, '
            'domain_reconciled = 1, lease_owner = NULL, lease_token = NULL, '
            'lease_expires_at = NULL, cancellation_requested = 0, updated_at = ? '
            'WHERE job_id = ?',
            (JobStatus.FAILED.value, error, resource_key, now, job_id),
        )
        retired = self._connection.execute(
            'SELECT * FROM business_jobs WHERE job_id = ?', (job_id,)
        ).fetchone()
        self._append_event(
            self._connection,
            retired,
            'legacy_duplicate_retired',
            detail_json=_canonical_json(
                {
                    'canonical_job_id': canonical_job_id,
                    'resource_key': resource_key,
                }
            ),
            now=now,
        )

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def __enter__(self) -> SQLiteJobQueue:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def enqueue(
        self,
        job_type: str,
        payload: dict[str, Any],
        *,
        idempotency_key: str | None = None,
        resource_key: str | None = None,
        quota_actor: str | None = None,
        max_attempts: int = 3,
        now: datetime | None = None,
        transaction_hook: Callable[[sqlite3.Connection], None] | None = None,
        request_identity_payload: dict[str, Any] | None = None,
        pre_insert_guard: Callable[[sqlite3.Connection, str], None] | None = None,
    ) -> Job:
        if not job_type or len(job_type) > 100:
            raise ValueError('job_type must contain 1 to 100 characters')
        if not isinstance(payload, dict):
            raise ValueError('payload must be a JSON object')
        if request_identity_payload is not None and not isinstance(request_identity_payload, dict):
            raise ValueError('request_identity_payload must be a JSON object')
        if pre_insert_guard is not None and not callable(pre_insert_guard):
            raise ValueError('pre_insert_guard must be callable')
        if quota_actor is not None and (
            not isinstance(quota_actor, str) or not 1 <= len(quota_actor) <= 200
        ):
            raise ValueError('quota_actor must contain 1 to 200 characters')
        if max_attempts < 1:
            raise ValueError('max_attempts must be at least 1')
        if idempotency_key is not None and (
            not idempotency_key or len(idempotency_key) > MAX_IDEMPOTENCY_KEY_LENGTH
        ):
            raise ValueError(
                f'idempotency_key must contain 1 to {MAX_IDEMPOTENCY_KEY_LENGTH} characters'
            )
        effective_resource_key = resource_key
        if effective_resource_key is None and job_type == GENERATION_JOB_TYPE:
            task_id = payload.get('task_id')
            if isinstance(task_id, str) and task_id:
                effective_resource_key = generation_resource_key(task_id)
        if effective_resource_key is not None and (
            not isinstance(effective_resource_key, str)
            or not effective_resource_key
            or len(effective_resource_key) > 200
        ):
            raise ValueError('resource_key must contain 1 to 200 characters')

        payload_json = _canonical_json(payload)
        request_identity_json = (
            _canonical_json(request_identity_payload)
            if request_identity_payload is not None
            else payload_json
        )
        request_hash = hashlib.sha256(f'{job_type}\n{request_identity_json}'.encode()).hexdigest()
        job_id = uuid4()

        with self._transaction() as connection:
            timestamp = _iso(now or _utc_now())
            # Exact idempotency and active-resource replays are resolved before admission
            # limits so a retried request never fails just because its own job is active.
            if idempotency_key is not None:
                existing = self._find_idempotent_job(
                    connection,
                    idempotency_key,
                    job_type=job_type,
                    actor_subject=quota_actor,
                )
                if existing is not None:
                    compatible = existing['request_hash'] == request_hash or (
                        self._matches_historical_request(
                            existing, job_type, request_identity_payload
                        )
                    )
                    if not compatible:
                        raise IdempotencyConflictError(
                            'idempotency key is already bound to a different job request'
                        )
                    if (
                        existing['actor_subject'] is None
                        and quota_actor is not None
                        and self._legacy_job_actor(existing) != quota_actor
                    ):
                        # An unattributed legacy row cannot be replayed to an
                        # authenticated caller unless its persisted payload
                        # itself binds the exact same actor. Matching request
                        # content alone does not prove account ownership.
                        raise IdempotencyConflictError(
                            'idempotency key is already bound to a different job request'
                        )
                    return self._job_from_row(existing)

            if effective_resource_key is not None:
                active_statuses = _active_status_values()
                active = connection.execute(
                    'SELECT * FROM business_jobs WHERE resource_key = ? '
                    'AND status IN (?, ?, ?) ORDER BY created_at, job_id LIMIT 1',
                    (effective_resource_key, *active_statuses),
                ).fetchone()
                if active is None:
                    # A migrated duplicate keeps its deterministic legacy key, so
                    # its recorded natural identity is the exact fallback when the
                    # canonical row has already gone terminal.
                    active = connection.execute(
                        'SELECT * FROM business_jobs WHERE resource_identity = ? '
                        'AND status IN (?, ?, ?) '
                        'ORDER BY (request_hash = ?) DESC, created_at, job_id LIMIT 1',
                        (effective_resource_key, *active_statuses, request_hash),
                    ).fetchone()
                if active is not None:
                    if active['request_hash'] != request_hash and not (
                        self._matches_historical_request(active, job_type, request_identity_payload)
                    ):
                        raise ActiveResourceConflictError(self._job_from_row(active))
                    # An active resource is owned by its exact actor namespace.
                    # A legacy row without an actor column value can only be
                    # replayed by an authenticated caller when its persisted
                    # request payload proves the same actor; it is never rebound
                    # or replayed across different actors.
                    same_legacy_actor = (
                        active['actor_subject'] is None
                        and quota_actor is not None
                        and self._legacy_job_actor(active) == quota_actor
                    )
                    if active['actor_subject'] != quota_actor and not same_legacy_actor:
                        raise ActiveResourceConflictError(self._job_from_row(active))
                    if idempotency_key is not None:
                        active = self._bind_idempotency_key(
                            connection, active, idempotency_key, now=timestamp
                        )
                    return self._job_from_row(active)

            self._check_admission_limits(connection, quota_actor)

            # Hooks share the write transaction so their state rolls back with a failed
            # enqueue, and they only run for work that will really be inserted.
            if transaction_hook is not None:
                transaction_hook(connection)
            if pre_insert_guard is not None:
                pre_insert_guard(connection, request_hash)

            connection.execute(
                'INSERT INTO business_jobs '
                '(job_id, job_type, payload, request_hash, status, attempt, max_attempts, '
                'progress, stage, error, result, domain_reconciled, idempotency_key, resource_key, '
                'actor_subject, lease_owner, lease_token, lease_expires_at, '
                'cancellation_requested, available_at, '
                'created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    str(job_id),
                    job_type,
                    payload_json,
                    request_hash,
                    JobStatus.QUEUED.value,
                    0,
                    max_attempts,
                    0,
                    None,
                    None,
                    None,
                    0,
                    idempotency_key,
                    effective_resource_key,
                    quota_actor,
                    None,
                    None,
                    None,
                    0,
                    timestamp,
                    timestamp,
                    timestamp,
                ),
            )
            row = connection.execute(
                'SELECT * FROM business_jobs WHERE job_id = ?', (str(job_id),)
            ).fetchone()
            self._append_event(connection, row, 'enqueued', now=timestamp)
            return self._job_from_row(row)

    @staticmethod
    def _find_idempotent_job(
        connection: sqlite3.Connection,
        idempotency_key: str,
        *,
        job_type: str,
        actor_subject: str | None = None,
    ) -> sqlite3.Row | None:
        """Return the job bound to an actor/operation/key namespace, if any.

        Primary rows, durable aliases and legacy unattributed rows are all
        partitioned by ``job_type``. An authenticated caller can still discover
        an unattributed legacy row for the same operation, but must separately
        prove the request is same-compatible and carries an exact actor binding
        before replaying it; another operation namespace stays independent.
        """
        row = connection.execute(
            'SELECT * FROM business_jobs '
            'WHERE idempotency_key = ? AND actor_subject IS ? AND job_type = ?',
            (idempotency_key, actor_subject, job_type),
        ).fetchone()
        if row is not None:
            return row
        alias_row = connection.execute(
            'SELECT jobs.* FROM business_job_idempotency_aliases AS aliases '
            'JOIN business_jobs AS jobs ON jobs.job_id = aliases.job_id '
            'WHERE aliases.idempotency_key = ? AND aliases.job_type = ? '
            'AND aliases.actor_subject IS ? AND jobs.actor_subject IS ? '
            'AND jobs.job_type = ?',
            (idempotency_key, job_type, actor_subject, actor_subject, job_type),
        ).fetchone()
        if alias_row is not None:
            return alias_row
        if actor_subject is None:
            return None
        legacy_row = connection.execute(
            'SELECT * FROM business_jobs '
            'WHERE idempotency_key = ? AND actor_subject IS NULL AND job_type = ?',
            (idempotency_key, job_type),
        ).fetchone()
        if legacy_row is not None:
            return legacy_row
        return connection.execute(
            'SELECT jobs.* FROM business_job_idempotency_aliases AS aliases '
            'JOIN business_jobs AS jobs ON jobs.job_id = aliases.job_id '
            'WHERE aliases.idempotency_key = ? AND aliases.job_type = ? '
            'AND aliases.actor_subject IS NULL AND jobs.actor_subject IS NULL '
            'AND jobs.job_type = ?',
            (idempotency_key, job_type, job_type),
        ).fetchone()

    @staticmethod
    def _legacy_job_actor(row: sqlite3.Row) -> str | None:
        """Return the exact persisted actor binding on a legacy job payload.

        Only the stable actor identity stored in the payload is trusted; a
        malformed payload or missing/blank value carries no owner proof.
        """
        try:
            payload = json.loads(row['payload'])
        except (TypeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        actor = payload.get('actor')
        return actor if isinstance(actor, str) and actor else None

    def _bind_idempotency_key(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        idempotency_key: str,
        *,
        now: str,
    ) -> sqlite3.Row:
        """Durably attach an explicit key to equivalent active work.

        An unbound active job accepts the key as its primary binding. A job that
        already has one keeps it and records bounded durable aliases, so every
        key that received a success replays after the job goes terminal. Once
        the alias bound is reached a new key is a fixed conflict instead of an
        unbound success; already accepted keys are never evicted.
        """
        bound_key = row['idempotency_key']
        if bound_key == idempotency_key:
            return row
        if bound_key is None:
            connection.execute(
                'UPDATE business_jobs SET idempotency_key = ?, updated_at = ? WHERE job_id = ?',
                (idempotency_key, now, row['job_id']),
            )
            return connection.execute(
                'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
            ).fetchone()
        alias_count = connection.execute(
            'SELECT COUNT(*) FROM business_job_idempotency_aliases WHERE job_id = ?',
            (row['job_id'],),
        ).fetchone()[0]
        if alias_count >= MAX_IDEMPOTENCY_ALIASES_PER_JOB:
            raise IdempotencyConflictError(
                'this job is already bound to the maximum number of idempotency keys'
            )
        connection.execute(
            'INSERT INTO business_job_idempotency_aliases '
            '(idempotency_key, actor_subject, job_type, job_id, created_at) '
            'VALUES (?, ?, ?, ?, ?)',
            (idempotency_key, row['actor_subject'], row['job_type'], row['job_id'], now),
        )
        return row

    @classmethod
    def _matches_historical_request(
        cls,
        existing: sqlite3.Row,
        job_type: str,
        request_identity_payload: dict[str, Any] | None,
    ) -> bool:
        return cls._matches_historical_page_request(
            existing, job_type, request_identity_payload
        ) or cls._matches_historical_document_ingest_request(
            existing, job_type, request_identity_payload
        )

    @staticmethod
    def _matches_historical_document_ingest_request(
        existing: sqlite3.Row,
        job_type: str,
        request_identity_payload: dict[str, Any] | None,
    ) -> bool:
        """Match a legacy document-ingest request with a recorded provider binding.

        The provider binding added base URL, model ID and fingerprint fields to
        the request identity of newly queued document-ingest jobs. Some legacy
        payloads durably recorded the effective base URL and model ID (without a
        fingerprint). Recompute the historical hash only after the stored payload
        and the incoming request agree on actor, document and graph/corpus scope,
        and only when the stored provider endpoint/model fingerprint validly
        matches the incoming provider configuration. Payloads that do not record
        both base URL and model ID are fully unbound: their original provider
        configuration cannot be proven from durable data, so they always remain
        a conflict even when the job is already completed. Stored hashes and
        payloads are never rewritten.
        """
        if job_type != DOCUMENT_INGEST_JOB_TYPE or existing['job_type'] != job_type:
            return False
        if request_identity_payload is None:
            return False
        try:
            stored_payload = json.loads(existing['payload'])
        except (TypeError, ValueError):
            return False
        if not isinstance(stored_payload, dict):
            return False
        stored_actor = stored_payload.get('actor')
        incoming_actor = request_identity_payload.get('actor')
        if not isinstance(stored_actor, str) or not isinstance(incoming_actor, str):
            return False
        if stored_actor != incoming_actor:
            return False
        for field_name in ('document_id', 'graph_scope', 'corpus_id'):
            stored_value = stored_payload.get(field_name)
            incoming_value = request_identity_payload.get(field_name)
            if not isinstance(stored_value, str) or stored_value != incoming_value:
                return False

        historical_identity = dict(request_identity_payload)
        if 'base_url' not in stored_payload or 'model_id' not in stored_payload:
            return False
        stored_model_id = stored_payload.get('model_id')
        incoming_model_id = request_identity_payload.get('model_id')
        if (
            not isinstance(stored_model_id, str)
            or not isinstance(incoming_model_id, str)
            or 'base_url' not in request_identity_payload
        ):
            return False
        try:
            stored_provider = provider_config_fingerprint(
                stored_payload.get('base_url'), stored_model_id
            )
            incoming_provider = provider_config_fingerprint(
                request_identity_payload.get('base_url'), incoming_model_id
            )
        except ValueError:
            return False
        if stored_provider != incoming_provider:
            return False
        if PROVIDER_CONFIG_FINGERPRINT_KEY in stored_payload:
            stored_fingerprint = stored_payload.get(PROVIDER_CONFIG_FINGERPRINT_KEY)
            if stored_fingerprint != stored_provider:
                return False
            historical_identity[PROVIDER_CONFIG_FINGERPRINT_KEY] = stored_fingerprint
        else:
            historical_identity.pop(PROVIDER_CONFIG_FINGERPRINT_KEY, None)
        historical_identity['base_url'] = stored_payload.get('base_url')
        historical_identity['model_id'] = stored_model_id

        historical_hash = hashlib.sha256(
            f'{job_type}\n{_canonical_json(historical_identity)}'.encode()
        ).hexdigest()
        return historical_hash == existing['request_hash']

    @staticmethod
    def _matches_historical_page_request(
        existing: sqlite3.Row,
        job_type: str,
        request_identity_payload: dict[str, Any] | None,
    ) -> bool:
        """Match an old accepted page-enrichment request after order normalization.

        Pre-upgrade requests hashed the client page order. The current validator
        normalizes that order, so a retry of an accepted keyed request would
        otherwise conflict with itself. Recompute the historical hash with the
        stored order only after the page set and every pinned field (document,
        graph/corpus scope, provider endpoint and model) verifiably match. The
        stored hash and payload are never rewritten.
        """
        if job_type != PAGE_ENRICHMENT_JOB_TYPE or existing['job_type'] != job_type:
            return False
        if request_identity_payload is None:
            # Without the caller's identity there is no way to verify that the
            # historical order is the only difference, so keep the fixed conflict.
            return False
        try:
            stored_payload = json.loads(existing['payload'])
        except (TypeError, ValueError):
            return False
        if not isinstance(stored_payload, dict):
            return False
        stored_pages = _page_number_set(stored_payload.get('page_numbers'))
        incoming_pages = _page_number_set(request_identity_payload.get('page_numbers'))
        if stored_pages is None or stored_pages != incoming_pages:
            return False
        for field_name in ('document_id', 'graph_scope', 'corpus_id'):
            if stored_payload.get(field_name) != request_identity_payload.get(field_name):
                return False
        if 'actor' in stored_payload and stored_payload.get(
            'actor'
        ) != request_identity_payload.get('actor'):
            return False
        stored_model_id = stored_payload.get('model_id')
        incoming_model_id = request_identity_payload.get('model_id')
        if not isinstance(stored_model_id, str) or not isinstance(incoming_model_id, str):
            return False
        try:
            stored_provider = provider_config_fingerprint(
                stored_payload.get('base_url'), stored_model_id
            )
            incoming_provider = provider_config_fingerprint(
                request_identity_payload.get('base_url'), incoming_model_id
            )
        except ValueError:
            return False
        if stored_provider != incoming_provider:
            return False
        historical_identity = dict(request_identity_payload)
        if 'actor' not in stored_payload:
            historical_identity.pop('actor', None)
        historical_identity['page_numbers'] = stored_payload['page_numbers']
        historical_hash = hashlib.sha256(
            f'{job_type}\n{_canonical_json(historical_identity)}'.encode()
        ).hexdigest()
        return historical_hash == existing['request_hash']

    def _check_admission_limits(
        self, connection: sqlite3.Connection, quota_actor: str | None
    ) -> None:
        """Enforce backlog bounds inside the caller's write transaction.

        Counting and insertion share one ``BEGIN IMMEDIATE`` transaction, so concurrent
        connections cannot both pass the check for the last slot. Rows without an
        attributed actor (pre-upgrade or internal work) count towards the global backlog
        but never towards another user's quota.
        """
        active_statuses = _active_status_values()
        if self.active_limit is not None:
            active_count = connection.execute(
                'SELECT COUNT(*) FROM business_jobs WHERE status IN (?, ?, ?)',
                active_statuses,
            ).fetchone()[0]
            if active_count >= self.active_limit:
                raise QueueCapacityExceededError(self.active_limit)
        if self.actor_active_limit is not None and quota_actor is not None:
            actor_count = connection.execute(
                'SELECT COUNT(*) FROM business_jobs '
                'WHERE actor_subject = ? AND status IN (?, ?, ?)',
                (quota_actor, *active_statuses),
            ).fetchone()[0]
            if actor_count >= self.actor_active_limit:
                raise ActorQuotaExceededError(self.actor_active_limit)

    def get(self, job_id: UUID | str) -> Job:
        with self._lock:
            row = self._connection.execute(
                'SELECT * FROM business_jobs WHERE job_id = ?', (str(job_id),)
            ).fetchone()
        if row is None:
            raise JobNotFoundError('job not found')
        return self._job_from_row(row)

    def list_generation_jobs(self, task_id: str) -> list[Job]:
        """Return generation jobs for one task via its resource key in enqueue order."""
        if not isinstance(task_id, str) or not task_id:
            return []
        with self._lock:
            rows = self._connection.execute(
                f'SELECT * FROM business_jobs WHERE {GENERATION_TASK_JOB_FILTER} '
                'ORDER BY created_at, job_id',
                (GENERATION_JOB_TYPE, generation_resource_key(task_id), task_id),
            ).fetchall()
        jobs: list[Job] = []
        for row in rows:
            try:
                jobs.append(self._job_from_row(row))
            except (AttributeError, TypeError, ValueError):
                continue
        return jobs

    def list_jobs(
        self,
        *,
        statuses: set[JobStatus] | None = None,
        job_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
        scope_visibility: bool = False,
        can_access_all_scopes: bool = True,
        graph_scopes: set[str] | None = None,
        corpus_ids: set[str] | None = None,
    ) -> list[Job]:
        """Return recent jobs for service-side recovery and operational views."""
        jobs, _ = self._list_jobs(
            statuses=statuses,
            job_type=job_type,
            limit=limit,
            offset=offset,
            scope_visibility=scope_visibility,
            can_access_all_scopes=can_access_all_scopes,
            graph_scopes=graph_scopes,
            corpus_ids=corpus_ids,
            count_total=False,
        )
        return jobs

    def list_jobs_page(
        self,
        *,
        statuses: set[JobStatus] | None = None,
        job_type: str | None = None,
        limit: int = 100,
        offset: int = 0,
        scope_visibility: bool = False,
        can_access_all_scopes: bool = True,
        graph_scopes: set[str] | None = None,
        corpus_ids: set[str] | None = None,
    ) -> JobListPage:
        """Return one visible page and the matching visible total.

        ``offset`` and ``total`` address only decodable rows matching the same
        filters and scope visibility, so hidden or malformed rows affect neither
        pagination nor totals.
        """
        jobs, total = self._list_jobs(
            statuses=statuses,
            job_type=job_type,
            limit=limit,
            offset=offset,
            scope_visibility=scope_visibility,
            can_access_all_scopes=can_access_all_scopes,
            graph_scopes=graph_scopes,
            corpus_ids=corpus_ids,
            count_total=True,
        )
        return JobListPage(jobs=jobs, total=total if total is not None else 0)

    def _list_jobs(
        self,
        *,
        statuses: set[JobStatus] | None,
        job_type: str | None,
        limit: int,
        offset: int,
        scope_visibility: bool,
        can_access_all_scopes: bool,
        graph_scopes: set[str] | None,
        corpus_ids: set[str] | None,
        count_total: bool,
    ) -> tuple[list[Job], int | None]:
        if not 1 <= limit <= 1000:
            raise ValueError('limit must be between 1 and 1000')
        if offset < 0:
            raise ValueError('offset must be non-negative')
        if job_type is not None and (not job_type or len(job_type) > 100):
            raise ValueError('job_type must contain 1 to 100 characters')

        clauses: list[str] = []
        parameters: list[Any] = []
        if statuses:
            ordered_statuses = sorted(statuses, key=lambda item: item.value)
            clauses.append(f'status IN ({",".join("?" for _ in ordered_statuses)})')
            parameters.extend(status.value for status in ordered_statuses)
        if job_type is not None:
            clauses.append('job_type = ?')
            parameters.append(job_type)
        if scope_visibility:
            if not can_access_all_scopes and not graph_scopes:
                return [], 0 if count_total else None
            visibility_clauses = ["json_type(payload, '$.graph_scope') = 'text'"]
            if not can_access_all_scopes:
                visibility_clauses.append(
                    "json_extract(payload, '$.graph_scope') IN (SELECT value FROM json_each(?))"
                )
                parameters.append(json.dumps(sorted(graph_scopes or set())))
                allowed_corpora = json.dumps(sorted(corpus_ids or set()))
                visibility_clauses.append(
                    """(
                    json_type(payload, '$.all_scopes') IS NOT 'true'
                    AND (
                        (
                            json_type(payload, '$.corpus_ids') = 'array'
                            AND NOT EXISTS (
                                SELECT 1
                                FROM json_each(payload, '$.corpus_ids') AS corpus_item
                                WHERE corpus_item.type != 'text'
                                   OR corpus_item.value NOT IN (
                                       SELECT value FROM json_each(?)
                                   )
                            )
                        )
                        OR (
                            (
                                json_type(payload, '$.corpus_ids') IS NULL
                                OR json_type(payload, '$.corpus_ids') = 'null'
                            )
                            AND json_type(payload, '$.corpus_id') = 'text'
                            AND json_extract(payload, '$.corpus_id') IN (
                                SELECT value FROM json_each(?)
                            )
                        )
                    )
                    )"""
                )
                parameters.append(allowed_corpora)
                parameters.append(allowed_corpora)
            clauses.append(
                'CASE WHEN json_valid(payload) THEN CASE WHEN '
                + ' AND '.join(f'({clause})' for clause in visibility_clauses)
                + ' THEN 1 ELSE 0 END ELSE 0 END = 1'
            )
        where = f' WHERE {" AND ".join(clauses)}' if clauses else ''
        filter_parameters = list(parameters)
        jobs: list[Job] = []
        total = 0 if count_total else None
        malformed_count = 0
        malformed_errors: dict[str, int] = {}
        first_malformed_rowid: int | None = None
        last_malformed_rowid: int | None = None
        skipped_valid = 0
        raw_offset = 0
        chunk_size = max(limit, 100)
        with self._lock:
            while True:
                if total is None and len(jobs) >= limit:
                    break
                rows = self._connection.execute(
                    'SELECT rowid AS list_rowid, * FROM business_jobs'
                    f'{where} ORDER BY updated_at DESC, job_id DESC LIMIT ? OFFSET ?',
                    (*filter_parameters, chunk_size, raw_offset),
                ).fetchall()
                if not rows:
                    break
                raw_offset += len(rows)
                for row in rows:
                    try:
                        job = self._job_from_row(row)
                    except (AttributeError, TypeError, ValueError) as error:
                        malformed_count += 1
                        error_name = type(error).__name__
                        malformed_errors[error_name] = malformed_errors.get(error_name, 0) + 1
                        rowid = row['list_rowid']
                        if first_malformed_rowid is None:
                            first_malformed_rowid = rowid
                        last_malformed_rowid = rowid
                        continue
                    if total is not None:
                        total += 1
                    if skipped_valid < offset:
                        skipped_valid += 1
                        continue
                    if len(jobs) >= limit:
                        if total is None:
                            break
                        continue
                    jobs.append(job)
                    if total is None and len(jobs) >= limit:
                        break
                if total is None and len(jobs) >= limit:
                    break
                if len(rows) < chunk_size:
                    break
        if malformed_count:
            self._log_malformed_list_summary(
                malformed_count,
                malformed_errors,
                first_malformed_rowid,
                last_malformed_rowid,
            )
        return jobs, total

    def queue_depth(self, *, now: datetime | None = None) -> QueueDepth:
        """Return aggregate active-work counters without user or scope identifiers.

        Active counters stay exact and only read active statuses. The three
        operator gauges are read by one SQL statement with one observed clock,
        so they describe one snapshot:

        - ``oldest_claimable_waiting_age_seconds`` is measured from
          ``available_at`` for queued/retry_wait rows that are already
          available at the clock, using the same inclusive ``<=`` boundary as
          :meth:`claim_next`. It is ``None`` when no waiting row is claimable.
        - ``expired_running_leases`` counts running rows whose lease is expired
          at the same boundary, i.e. work a live worker no longer owns.
        - ``unreconciled_terminal`` counts terminal rows with
          ``domain_reconciled = 0``. Stored payloads are never decoded, so
          malformed rows are included, and the partial unreconciled index keeps
          the read off reconciled history.
        """
        observed = now or _utc_now()
        current = _iso(observed)
        active_statuses = _active_status_values()
        terminal_statuses = (
            JobStatus.SUCCEEDED.value,
            JobStatus.FAILED.value,
            JobStatus.CANCELLED.value,
        )
        with self._lock:
            rows = self._connection.execute(
                'SELECT status, COUNT(*) AS total FROM business_jobs '
                'WHERE status IN (?, ?, ?) GROUP BY status',
                active_statuses,
            ).fetchall()
            counts = {row['status']: row['total'] for row in rows}
            signals = self._connection.execute(
                'SELECT '
                '(SELECT MIN(available_at) FROM business_jobs '
                ' WHERE status IN (?, ?) AND available_at <= ?) AS oldest_waiting_at, '
                '(SELECT COUNT(*) FROM business_jobs '
                ' WHERE status = ? AND lease_expires_at <= ?) AS expired_running_leases, '
                '(SELECT COUNT(*) FROM business_jobs '
                ' WHERE domain_reconciled = 0 AND status IN (?, ?, ?)) '
                'AS unreconciled_terminal',
                (
                    JobStatus.QUEUED.value,
                    JobStatus.RETRY_WAIT.value,
                    current,
                    JobStatus.RUNNING.value,
                    current,
                    *terminal_statuses,
                ),
            ).fetchone()
        queued = counts.get(JobStatus.QUEUED.value, 0)
        running = counts.get(JobStatus.RUNNING.value, 0)
        retry_wait = counts.get(JobStatus.RETRY_WAIT.value, 0)
        oldest_waiting_at = _parse_datetime(signals['oldest_waiting_at'])
        oldest_waiting_age = (
            max(0.0, (observed - oldest_waiting_at).total_seconds())
            if oldest_waiting_at is not None
            else None
        )
        return QueueDepth(
            active=queued + running + retry_wait,
            queued=queued,
            running=running,
            retry_wait=retry_wait,
            oldest_claimable_waiting_age_seconds=oldest_waiting_age,
            expired_running_leases=int(signals['expired_running_leases']),
            unreconciled_terminal=int(signals['unreconciled_terminal']),
        )

    def active_job_count(self, *, actor_subject: str | None = None) -> int:
        """Count active jobs, optionally limited to one authenticated actor."""
        active_statuses = _active_status_values()
        with self._lock:
            if actor_subject is None:
                row = self._connection.execute(
                    'SELECT COUNT(*) FROM business_jobs WHERE status IN (?, ?, ?)',
                    active_statuses,
                ).fetchone()
            else:
                row = self._connection.execute(
                    'SELECT COUNT(*) FROM business_jobs '
                    'WHERE actor_subject = ? AND status IN (?, ?, ?)',
                    (actor_subject, *active_statuses),
                ).fetchone()
        return int(row[0])

    @staticmethod
    def _stored_result_shape_error(value: Any) -> str | None:
        try:
            stored_result = json.loads(value)
        except (TypeError, ValueError):
            return 'stored generation result is invalid'
        if not isinstance(stored_result, dict):
            return 'stored generation result is invalid'
        return None

    def _generation_finalization_error(
        self, connection: sqlite3.Connection, row: sqlite3.Row
    ) -> str | None:
        try:
            payload = json.loads(row['payload'])
        except (TypeError, ValueError):
            return 'job payload is invalid'
        task_id = payload.get('task_id') if isinstance(payload, dict) else None
        if not isinstance(task_id, str) or not task_id:
            return 'job payload is missing task_id'
        shape_error = self._stored_result_shape_error(row['result'])
        if shape_error is not None:
            return shape_error
        stored_result = json.loads(row['result'])
        if stored_result.get('task_id') != task_id:
            return 'stored generation result task id does not match the job'
        result_sample_ids = stored_result.get('sample_ids')
        if not isinstance(result_sample_ids, list) or any(
            not isinstance(sample_id, str) for sample_id in result_sample_ids
        ):
            return 'stored generation result sample ids do not match persisted samples'
        sample_rows = connection.execute(
            'SELECT sample_id FROM dataset_samples WHERE task_id = ?',
            (task_id,),
        ).fetchall()
        persisted_sample_ids = [sample_row['sample_id'] for sample_row in sample_rows]
        if not persisted_sample_ids or sorted(result_sample_ids) != sorted(persisted_sample_ids):
            return 'stored generation result sample ids do not match persisted samples'
        return None

    def claim_next(
        self,
        worker_id: str,
        *,
        lease_seconds: float = 60,
        now: datetime | None = None,
    ) -> Job | None:
        if not worker_id or len(worker_id) > 200:
            raise ValueError('worker_id must contain 1 to 200 characters')
        if lease_seconds <= 0:
            raise ValueError('lease_seconds must be positive')
        with self._transaction() as connection:
            current_time = now or _utc_now()
            current = _iso(current_time)
            expiry = _iso(current_time + timedelta(seconds=lease_seconds))
            expired = connection.execute(
                'SELECT * FROM business_jobs WHERE status = ? AND lease_expires_at <= ?',
                (JobStatus.RUNNING.value, current),
            ).fetchall()
            for expired_row in expired:
                if expired_row['cancellation_requested']:
                    self._set_terminal(
                        connection, expired_row, JobStatus.CANCELLED, 'cancelled', now=current
                    )
                elif expired_row['attempt'] >= expired_row['max_attempts']:
                    failure_error: str | None = None
                    if (
                        expired_row['job_type'] == 'dataset_generation'
                        and expired_row['result'] is not None
                    ):
                        failure_error = self._generation_finalization_error(connection, expired_row)
                        if failure_error is None:
                            continue
                    if failure_error is None:
                        failure_error = 'worker lease expired after the final attempt'
                    self._set_terminal(
                        connection,
                        expired_row,
                        JobStatus.FAILED,
                        'failed',
                        error=failure_error,
                        now=current,
                    )
                elif (
                    expired_row['job_type'] == 'dataset_generation'
                    and expired_row['result'] is not None
                ):
                    shape_error = self._stored_result_shape_error(expired_row['result'])
                    if shape_error is not None:
                        self._set_terminal(
                            connection,
                            expired_row,
                            JobStatus.FAILED,
                            'failed',
                            error=shape_error,
                            now=current,
                        )

            quarantined_count = 0
            quarantined_errors: dict[str, int] = {}
            first_quarantined_rowid: int | None = None
            last_quarantined_rowid: int | None = None

            eligible_sql = (
                'cancellation_requested = 0 AND '
                '((status IN (?, ?) AND available_at <= ?) OR '
                '(status = ? AND lease_expires_at <= ? AND attempt < max_attempts) OR '
                '(status = ? AND lease_expires_at <= ? AND job_type = ? '
                'AND attempt >= max_attempts))'
            )
            eligible_params = (
                JobStatus.QUEUED.value,
                JobStatus.RETRY_WAIT.value,
                current,
                JobStatus.RUNNING.value,
                current,
                JobStatus.RUNNING.value,
                current,
                'dataset_generation',
            )
            actor_key_sql = (
                "CASE WHEN actor_subject IS NULL OR actor_subject = '' "
                "THEN 'unattributed' ELSE 'actor:' || actor_subject END"
            )
            actor_key_rows = connection.execute(
                f'SELECT DISTINCT {actor_key_sql} AS actor_key FROM business_jobs '
                f'WHERE {eligible_sql}',
                eligible_params,
            ).fetchall()
            actor_keys = sorted({row['actor_key'] for row in actor_key_rows})
            ordered_actor_keys = actor_keys
            if actor_keys:
                rotation = connection.execute(
                    'SELECT last_actor_key FROM business_job_queue_rotation WHERE singleton = 1'
                ).fetchone()
                last_actor_key = rotation['last_actor_key'] if rotation is not None else None
                if last_actor_key is not None:
                    ordered_actor_keys = [
                        actor_key for actor_key in actor_keys if actor_key > last_actor_key
                    ] + [actor_key for actor_key in actor_keys if actor_key <= last_actor_key]

            def next_valid_row(actor_key: str) -> sqlite3.Row | None:
                nonlocal quarantined_count
                nonlocal first_quarantined_rowid
                nonlocal last_quarantined_rowid
                while True:
                    candidate_row = connection.execute(
                        f'SELECT rowid AS queue_rowid, * FROM business_jobs '
                        f'WHERE {actor_key_sql} = ? AND {eligible_sql} '
                        'ORDER BY created_at, job_id LIMIT 1',
                        (actor_key, *eligible_params),
                    ).fetchone()
                    if candidate_row is None:
                        return None
                    try:
                        self._job_from_row(candidate_row)
                    except (AttributeError, TypeError, ValueError) as error:
                        quarantined_count += 1
                        error_name = type(error).__name__
                        quarantined_errors[error_name] = quarantined_errors.get(error_name, 0) + 1
                        rowid = candidate_row['queue_rowid']
                        if first_quarantined_rowid is None:
                            first_quarantined_rowid = rowid
                        last_quarantined_rowid = rowid
                        self._quarantine_malformed_row(
                            connection, candidate_row, error, now=current
                        )
                        continue
                    return candidate_row

            selected_row: sqlite3.Row | None = None
            chosen_actor_key: str | None = None
            for actor_key in ordered_actor_keys:
                candidate_row = next_valid_row(actor_key)
                if candidate_row is not None:
                    selected_row = candidate_row
                    chosen_actor_key = actor_key
                    break

            if quarantined_count:
                logger.warning(
                    'quarantined malformed queued job rows during claim: '
                    '%d row(s) transitioned to failed for operator repair '
                    '(error classes: %s; rowid span: %s-%s)',
                    quarantined_count,
                    ', '.join(
                        f'{name}={quarantined_errors[name]}' for name in sorted(quarantined_errors)
                    ),
                    first_quarantined_rowid,
                    last_quarantined_rowid,
                )

            if selected_row is None or chosen_actor_key is None:
                return None

            connection.execute(
                'INSERT INTO business_job_queue_rotation (singleton, last_actor_key) '
                'VALUES (1, ?) '
                'ON CONFLICT(singleton) DO UPDATE SET last_actor_key = excluded.last_actor_key',
                (chosen_actor_key,),
            )

            previous_status = JobStatus(selected_row['status'])
            final_recovery = (
                previous_status is JobStatus.RUNNING
                and selected_row['attempt'] >= selected_row['max_attempts']
            )
            lease_token = str(uuid4())
            next_attempt = (
                selected_row['attempt'] if final_recovery else selected_row['attempt'] + 1
            )
            connection.execute(
                'UPDATE business_jobs SET status = ?, attempt = ?, lease_owner = ?, '
                'lease_token = ?, lease_expires_at = ?, updated_at = ? WHERE job_id = ?',
                (
                    JobStatus.RUNNING.value,
                    next_attempt,
                    worker_id,
                    lease_token,
                    expiry,
                    current,
                    selected_row['job_id'],
                ),
            )
            claimed = connection.execute(
                'SELECT * FROM business_jobs WHERE job_id = ?', (selected_row['job_id'],)
            ).fetchone()
            event_type = 'lease_reclaimed' if previous_status is JobStatus.RUNNING else 'claimed'
            self._append_event(connection, claimed, event_type, now=current)
            return self._job_from_row(claimed)

    def renew_lease(
        self,
        job_id: UUID | str,
        lease_token: str,
        *,
        lease_seconds: float = 60,
        now: datetime | None = None,
    ) -> Job:
        if lease_seconds <= 0:
            raise ValueError('lease_seconds must be positive')
        with self._transaction() as connection:
            current_time = now or _utc_now()
            current = _iso(current_time)
            expiry = _iso(current_time + timedelta(seconds=lease_seconds))
            row = self._require_lease(connection, job_id, lease_token, current)
            if row['cancellation_requested'] and row['stage'] not in _FINAL_STAGES:
                self._set_terminal(connection, row, JobStatus.CANCELLED, 'cancelled', now=current)
                cancelled = True
            else:
                cancelled = False
                connection.execute(
                    'UPDATE business_jobs SET lease_expires_at = ?, updated_at = ? '
                    'WHERE job_id = ?',
                    (expiry, current, row['job_id']),
                )
        job = self.get(job_id)
        if cancelled:
            raise JobCancelledError('job cancellation requested')
        return job

    def update_progress(
        self,
        job_id: UUID | str,
        lease_token: str,
        *,
        stage: str,
        progress: int,
        detail: dict[str, Any] | None = None,
        input_artifacts: Iterable[StageArtifactRef | Mapping[str, Any]] | None = None,
        output_artifacts: Iterable[StageArtifactRef | Mapping[str, Any]] | None = None,
        now: datetime | None = None,
    ) -> Job:
        if not stage or len(stage) > 100:
            raise ValueError('stage must contain 1 to 100 characters')
        if not 0 <= progress <= 100:
            raise ValueError('progress must be between 0 and 100')
        input_refs = _normalize_stage_artifacts(input_artifacts, role='input')
        output_refs = _normalize_stage_artifacts(output_artifacts, role='output')
        detail_json = _canonical_json(detail) if detail is not None else None
        with self._transaction() as connection:
            current = _iso(now or _utc_now())
            row = self._require_lease(connection, job_id, lease_token, current)
            if row['cancellation_requested'] and stage not in _FINAL_STAGES:
                self._set_terminal(
                    connection,
                    row,
                    JobStatus.CANCELLED,
                    'cancelled',
                    now=current,
                    input_artifacts=input_refs,
                    output_artifacts=output_refs,
                )
                cancelled = True
            else:
                cancelled = False
                if progress < row['progress']:
                    raise ValueError('progress cannot move backwards')
                connection.execute(
                    'UPDATE business_jobs SET stage = ?, progress = ?, updated_at = ? '
                    'WHERE job_id = ?',
                    (stage, progress, current, row['job_id']),
                )
                updated = connection.execute(
                    'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                ).fetchone()
                self._append_event(
                    connection,
                    updated,
                    'progress',
                    detail_json=detail_json,
                    now=current,
                    input_artifacts=input_refs,
                    output_artifacts=output_refs,
                )
        if cancelled:
            raise JobCancelledError('job cancellation requested')
        return self.get(job_id)

    def check_cancelled(self, job_id: UUID | str, lease_token: str) -> None:
        with self._transaction() as connection:
            current = _iso(_utc_now())
            row = self._require_lease(connection, job_id, lease_token, current)
            if row['cancellation_requested'] and row['stage'] not in _FINAL_STAGES:
                self._set_terminal(connection, row, JobStatus.CANCELLED, 'cancelled', now=current)
                cancelled = True
            else:
                cancelled = False
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    def request_cancel_with_outcome(
        self, job_id: UUID | str, *, now: datetime | None = None
    ) -> CancellationOutcome:
        with self._transaction() as connection:
            current = _iso(now or _utc_now())
            row = self._get_row(connection, job_id)
            status = JobStatus(row['status'])
            if status is JobStatus.SUCCEEDED:
                effective = False
                reason = CANCELLATION_REASON_ALREADY_SUCCEEDED
                connection.execute(
                    'UPDATE business_jobs SET updated_at = ? WHERE job_id = ?',
                    (current, row['job_id']),
                )
                updated = connection.execute(
                    'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                ).fetchone()
                self._append_event(
                    connection,
                    updated,
                    'cancellation_ignored',
                    detail_json=_canonical_json({'reason': reason}),
                    now=current,
                )
                return CancellationOutcome(
                    job=self._job_from_row(updated), effective=effective, reason=reason
                )
            if status is JobStatus.FAILED:
                effective = False
                reason = CANCELLATION_REASON_ALREADY_FAILED
                connection.execute(
                    'UPDATE business_jobs SET updated_at = ? WHERE job_id = ?',
                    (current, row['job_id']),
                )
                updated = connection.execute(
                    'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                ).fetchone()
                self._append_event(
                    connection,
                    updated,
                    'cancellation_ignored',
                    detail_json=_canonical_json({'reason': reason}),
                    now=current,
                )
                return CancellationOutcome(
                    job=self._job_from_row(updated), effective=effective, reason=reason
                )
            if status is JobStatus.CANCELLED:
                return CancellationOutcome(
                    job=self._job_from_row(row),
                    effective=True,
                    reason=CANCELLATION_REASON_ALREADY_CANCELLED,
                )
            if status is JobStatus.RUNNING:
                if row['stage'] in _FINAL_STAGES:
                    effective = False
                    reason = CANCELLATION_REASON_FINAL_STAGE
                    connection.execute(
                        'UPDATE business_jobs SET updated_at = ? WHERE job_id = ?',
                        (current, row['job_id']),
                    )
                    updated = connection.execute(
                        'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                    ).fetchone()
                    self._append_event(
                        connection,
                        updated,
                        'cancellation_ignored',
                        detail_json=_canonical_json({'reason': reason}),
                        now=current,
                    )
                    return CancellationOutcome(
                        job=self._job_from_row(updated), effective=effective, reason=reason
                    )
                lease_expires_at = row['lease_expires_at']
                if lease_expires_at is None or lease_expires_at <= current:
                    self._set_terminal(
                        connection, row, JobStatus.CANCELLED, 'cancelled', now=current
                    )
                    updated = connection.execute(
                        'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                    ).fetchone()
                    return CancellationOutcome(
                        job=self._job_from_row(updated),
                        effective=True,
                        reason=CANCELLATION_REASON_CANCELLED,
                    )
                if not row['cancellation_requested']:
                    connection.execute(
                        'UPDATE business_jobs SET cancellation_requested = 1, updated_at = ? '
                        'WHERE job_id = ?',
                        (current, row['job_id']),
                    )
                    updated = connection.execute(
                        'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                    ).fetchone()
                    self._append_event(connection, updated, 'cancellation_requested', now=current)
                    return CancellationOutcome(
                        job=self._job_from_row(updated),
                        effective=True,
                        reason=CANCELLATION_REASON_REQUESTED,
                    )
                return CancellationOutcome(
                    job=self._job_from_row(row),
                    effective=True,
                    reason=CANCELLATION_REASON_ALREADY_REQUESTED,
                )
            # queued or retry_wait
            self._set_terminal(connection, row, JobStatus.CANCELLED, 'cancelled', now=current)
            updated = connection.execute(
                'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
            ).fetchone()
            return CancellationOutcome(
                job=self._job_from_row(updated),
                effective=True,
                reason=CANCELLATION_REASON_CANCELLED,
            )

    def request_cancel(self, job_id: UUID | str, *, now: datetime | None = None) -> Job:
        return self.request_cancel_with_outcome(job_id, now=now).job

    def cancel_revoked_authorization(
        self,
        job_id: UUID | str,
        lease_token: str,
        *,
        error: str,
        reason: str,
        now: datetime | None = None,
    ) -> Job:
        """Cancel one claimed job whose actor authorization no longer holds.

        The caller supplies fixed, sanitized text. The reason is a bounded
        machine code persisted in the job event, never an account name or a
        scope value. Existing payload, result and earlier events stay readable.
        """
        if not isinstance(error, str) or not error or len(error) > 1000:
            raise ValueError('error must contain 1 to 1000 characters')
        if not isinstance(reason, str) or not reason or len(reason) > 100:
            raise ValueError('reason must contain 1 to 100 characters')
        with self._transaction() as connection:
            current = _iso(now or _utc_now())
            row = self._require_lease(connection, job_id, lease_token, current)
            self._set_terminal(
                connection,
                row,
                JobStatus.CANCELLED,
                'authorization_revoked',
                error=error,
                detail_json=_canonical_json({'reason': reason}),
                now=current,
            )
        return self.get(job_id)

    def complete(
        self,
        job_id: UUID | str,
        lease_token: str,
        *,
        result: dict[str, Any] | None = None,
        input_artifacts: Iterable[StageArtifactRef | Mapping[str, Any]] | None = None,
        output_artifacts: Iterable[StageArtifactRef | Mapping[str, Any]] | None = None,
        now: datetime | None = None,
    ) -> Job:
        input_refs = _normalize_stage_artifacts(input_artifacts, role='input')
        output_refs = _normalize_stage_artifacts(output_artifacts, role='output')
        result_json = _canonical_json(result) if result is not None else None
        with self._transaction() as connection:
            current = _iso(now or _utc_now())
            row = self._require_lease(connection, job_id, lease_token, current)
            if row['cancellation_requested'] and row['stage'] not in _FINAL_STAGES:
                self._set_terminal(
                    connection,
                    row,
                    JobStatus.CANCELLED,
                    'cancelled',
                    now=current,
                    input_artifacts=input_refs,
                    output_artifacts=output_refs,
                )
            else:
                connection.execute(
                    'UPDATE business_jobs SET status = ?, progress = 100, error = NULL, '
                    'result = ?, domain_reconciled = 0, cancellation_requested = 0, '
                    'lease_owner = NULL, lease_token = NULL, lease_expires_at = NULL, '
                    'updated_at = ? WHERE job_id = ?',
                    (JobStatus.SUCCEEDED.value, result_json, current, row['job_id']),
                )
                completed = connection.execute(
                    'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                ).fetchone()
                self._append_event(
                    connection,
                    completed,
                    'succeeded',
                    now=current,
                    input_artifacts=input_refs,
                    output_artifacts=output_refs,
                )
        return self.get(job_id)

    def fail(
        self,
        job_id: UUID | str,
        lease_token: str,
        error: str,
        *,
        retryable: bool = True,
        retry_delay_seconds: float = 0,
        detail: dict[str, Any] | None = None,
        input_artifacts: Iterable[StageArtifactRef | Mapping[str, Any]] | None = None,
        output_artifacts: Iterable[StageArtifactRef | Mapping[str, Any]] | None = None,
        now: datetime | None = None,
    ) -> Job:
        if retry_delay_seconds < 0:
            raise ValueError('retry_delay_seconds must be non-negative')
        input_refs = _normalize_stage_artifacts(input_artifacts, role='input')
        output_refs = _normalize_stage_artifacts(output_artifacts, role='output')
        detail_json = _canonical_json(detail) if detail is not None else None
        with self._transaction() as connection:
            current_time = now or _utc_now()
            current = _iso(current_time)
            row = self._require_lease(connection, job_id, lease_token, current)
            if row['cancellation_requested']:
                self._set_terminal(
                    connection,
                    row,
                    JobStatus.CANCELLED,
                    'cancelled',
                    now=current,
                    input_artifacts=input_refs,
                    output_artifacts=output_refs,
                )
            elif retryable and row['attempt'] < row['max_attempts']:
                next_attempt_at = _iso(current_time + timedelta(seconds=retry_delay_seconds))
                connection.execute(
                    'UPDATE business_jobs SET status = ?, error = ?, available_at = ?, '
                    'lease_owner = NULL, lease_token = NULL, lease_expires_at = NULL, '
                    'updated_at = ? WHERE job_id = ?',
                    (
                        JobStatus.RETRY_WAIT.value,
                        error[:4000],
                        next_attempt_at,
                        current,
                        row['job_id'],
                    ),
                )
                retrying = connection.execute(
                    'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
                ).fetchone()
                self._append_event(
                    connection,
                    retrying,
                    'retry_scheduled',
                    detail_json=detail_json,
                    now=current,
                    input_artifacts=input_refs,
                    output_artifacts=output_refs,
                )
            else:
                self._set_terminal(
                    connection,
                    row,
                    JobStatus.FAILED,
                    'failed',
                    error=error,
                    detail_json=detail_json,
                    now=current,
                    input_artifacts=input_refs,
                    output_artifacts=output_refs,
                )
        return self.get(job_id)

    def verify_stage_reproducibility(self, job_id: UUID | str, event_id: int) -> bool:
        if not isinstance(event_id, int) or isinstance(event_id, bool) or event_id < 1:
            raise ValueError('event_id must be a positive integer')
        with self._lock:
            job_row = self._get_row(self._connection, job_id)
            event_row = self._connection.execute(
                'SELECT * FROM business_job_events WHERE event_id = ? AND job_id = ?',
                (event_id, str(job_id)),
            ).fetchone()
        if event_row is None:
            raise JobNotFoundError('job event not found')
        return self._verify_stage_reproducibility_row(job_row, event_row)

    @staticmethod
    def _verify_stage_reproducibility_row(job_row: sqlite3.Row, event_row: sqlite3.Row) -> bool:
        stored_repro = event_row['reproducibility_sha256']
        stored_input = event_row['input_snapshot_sha256']
        stored_output = event_row['output_snapshot_sha256']
        if not all(
            isinstance(value, str) and value
            for value in (stored_repro, stored_input, stored_output)
        ):
            return False
        try:
            input_refs = _parse_stage_artifacts_json(event_row['input_artifacts'], role='input')
            output_refs = _parse_stage_artifacts_json(event_row['output_artifacts'], role='output')
            input_hash = _stage_input_snapshot_sha256(
                job_type=job_row['job_type'],
                request_hash=job_row['request_hash'],
                input_artifacts=input_refs,
            )
            output_hash = _stage_output_snapshot_sha256(output_refs)
            repro = _stage_reproducibility_sha256(
                job_id=job_row['job_id'],
                job_type=job_row['job_type'],
                request_hash=job_row['request_hash'],
                event_type=event_row['event_type'],
                status=event_row['status'],
                stage=event_row['stage'],
                progress=event_row['progress'],
                attempt=event_row['attempt'],
                detail_json=event_row['detail'],
                input_snapshot_sha256=input_hash,
                output_snapshot_sha256=output_hash,
            )
        except (TypeError, ValueError):
            return False
        return (
            hmac.compare_digest(stored_input, input_hash)
            and hmac.compare_digest(stored_output, output_hash)
            and hmac.compare_digest(stored_repro, repro)
        )

    def list_events(self, job_id: UUID | str, *, limit: int = 1000) -> list[JobEvent]:
        return self.list_events_page(job_id, limit=limit).events

    def list_events_page(
        self,
        job_id: UUID | str,
        *,
        limit: int = 1000,
        before_event_id: int | None = None,
    ) -> JobEventPage:
        """Return one ascending event window with older-history continuation.

        With no cursor the window contains the latest ``limit`` events. Passing
        ``before_event_id`` continues with the ``limit`` events immediately
        older than that event ID, preserving ascending order and excluding
        already returned newer events.
        """
        if not 1 <= limit <= 1000:
            raise ValueError('limit must be between 1 and 1000')
        if before_event_id is not None and (
            not isinstance(before_event_id, int)
            or isinstance(before_event_id, bool)
            or before_event_id < 1
        ):
            raise ValueError('before_event_id must be a positive integer')
        with self._lock:
            self._get_row(self._connection, job_id)
            total = int(
                self._connection.execute(
                    'SELECT COUNT(*) FROM business_job_events WHERE job_id = ?',
                    (str(job_id),),
                ).fetchone()[0]
            )
            if before_event_id is None:
                rows = self._connection.execute(
                    'SELECT * FROM business_job_events WHERE job_id = ? '
                    'ORDER BY event_id DESC LIMIT ?',
                    (str(job_id), limit + 1),
                ).fetchall()
            else:
                rows = self._connection.execute(
                    'SELECT * FROM business_job_events '
                    'WHERE job_id = ? AND event_id < ? ORDER BY event_id DESC LIMIT ?',
                    (str(job_id), before_event_id, limit + 1),
                ).fetchall()
        has_more = len(rows) > limit
        events = [self._event_from_row(row) for row in reversed(rows[:limit])]
        next_before_event_id = events[0].event_id if has_more and events else None
        return JobEventPage(
            events=events,
            total=total,
            has_more=has_more,
            next_before_event_id=next_before_event_id,
        )

    def list_unreconciled_terminal_jobs(self, *, limit: int = 100) -> list[Job]:
        """Return decodable unreconciled terminal jobs, skipping malformed rows.

        Malformed stored rows stay unreconciled for operator repair. Raw pagination
        uses a stable total order over NULL-normalized keys and SQLite rowid so NULL
        job IDs cannot make the cursor skip healthy terminal jobs at the same
        timestamp. Valid jobs keep their updated_at, job_id chronology.
        """
        if not 1 <= limit <= 1000:
            raise ValueError('limit must be between 1 and 1000')
        terminal_statuses = (
            JobStatus.SUCCEEDED.value,
            JobStatus.FAILED.value,
            JobStatus.CANCELLED.value,
        )
        page_size = max(limit, 100)
        row_select = (
            'SELECT rowid AS reconciliation_rowid, '
            "COALESCE(updated_at, '') AS reconciliation_updated_at, "
            "COALESCE(job_id, '') AS reconciliation_job_id, * "
            'FROM business_jobs '
        )
        terminal_filter = 'WHERE domain_reconciled = 0 AND status IN (?, ?, ?) '
        order_by = "ORDER BY COALESCE(updated_at, ''), COALESCE(job_id, ''), rowid "
        jobs: list[Job] = []
        malformed_count = 0
        malformed_errors: dict[str, int] = {}
        first_malformed_rowid: int | None = None
        last_malformed_rowid: int | None = None
        with self._lock:
            cursor: tuple[str, str, int] | None = None
            while len(jobs) < limit:
                if cursor is None:
                    rows = self._connection.execute(
                        f'{row_select}{terminal_filter}{order_by}LIMIT ?',
                        (*terminal_statuses, page_size),
                    ).fetchall()
                else:
                    cursor_updated_at, cursor_job_id, cursor_rowid = cursor
                    rows = self._connection.execute(
                        f'{row_select}{terminal_filter}'
                        "AND (COALESCE(updated_at, '') > ? OR "
                        "(COALESCE(updated_at, '') = ? AND "
                        "(COALESCE(job_id, '') > ? OR "
                        "(COALESCE(job_id, '') = ? AND rowid > ?)))) "
                        f'{order_by}LIMIT ?',
                        (
                            *terminal_statuses,
                            cursor_updated_at,
                            cursor_updated_at,
                            cursor_job_id,
                            cursor_job_id,
                            cursor_rowid,
                            page_size,
                        ),
                    ).fetchall()
                if not rows:
                    break
                for row in rows:
                    try:
                        job = self._job_from_row(row)
                    except (AttributeError, TypeError, ValueError) as error:
                        malformed_count += 1
                        error_name = type(error).__name__
                        malformed_errors[error_name] = malformed_errors.get(error_name, 0) + 1
                        rowid = row['reconciliation_rowid']
                        if first_malformed_rowid is None:
                            first_malformed_rowid = rowid
                        last_malformed_rowid = rowid
                        continue
                    jobs.append(job)
                    if len(jobs) >= limit:
                        break
                if len(jobs) >= limit or len(rows) < page_size:
                    break
                last_row = rows[-1]
                cursor = (
                    last_row['reconciliation_updated_at'],
                    last_row['reconciliation_job_id'],
                    last_row['reconciliation_rowid'],
                )
        if malformed_count:
            self._log_malformed_reconciliation_summary(
                malformed_count,
                malformed_errors,
                first_malformed_rowid,
                last_malformed_rowid,
            )
        return jobs

    @staticmethod
    def _quarantine_malformed_row(
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        error: BaseException,
        *,
        now: str,
    ) -> None:
        """Transition one malformed queued row to an explicit terminal failure.

        The update and audit event are written in the caller's transaction. The
        rowid is used for the update so a missing or non-UUID job identifier
        cannot prevent the transition. No row content, payload, UUID, timestamp
        or secret material is copied into the error text or audit detail.
        """
        rowid = row['queue_rowid']
        connection.execute(
            'UPDATE business_jobs SET status = ?, error = ?, domain_reconciled = 0, '
            'lease_owner = NULL, lease_token = NULL, lease_expires_at = NULL, '
            'cancellation_requested = 0, updated_at = ? WHERE rowid = ?',
            (JobStatus.FAILED.value, MALFORMED_JOB_QUARANTINE_ERROR, now, rowid),
        )
        updated = connection.execute(
            'SELECT * FROM business_jobs WHERE rowid = ?', (rowid,)
        ).fetchone()
        if updated is None:
            return
        job_id = updated['job_id']
        if not isinstance(job_id, str) or not job_id:
            return
        stage = updated['stage'] if isinstance(updated['stage'], str) else None
        progress = updated['progress']
        if (
            not isinstance(progress, int)
            or isinstance(progress, bool)
            or progress < 0
            or progress > 100
        ):
            progress = 0
        attempt = updated['attempt']
        if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 0:
            attempt = 0
        detail_json = _canonical_json(
            {'reason': 'malformed_job_record', 'error_class': type(error).__name__}
        )
        connection.execute(
            'INSERT INTO business_job_events '
            '(job_id, event_type, status, stage, progress, attempt, detail, occurred_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (
                job_id,
                'quarantined',
                JobStatus.FAILED.value,
                stage,
                progress,
                attempt,
                detail_json,
                now,
            ),
        )

    def _log_malformed_list_summary(
        self,
        count: int,
        error_counts: dict[str, int],
        first_rowid: int | None,
        last_rowid: int | None,
    ) -> None:
        now = _monotonic()
        with self._lock:
            if (
                self._malformed_list_logged_at is not None
                and now - self._malformed_list_logged_at < _MALFORMED_LIST_LOG_INTERVAL_SECONDS
            ):
                return
            self._malformed_list_logged_at = now
        error_summary = ', '.join(f'{name}={error_counts[name]}' for name in sorted(error_counts))
        logger.warning(
            'skipping malformed job rows during list_jobs: '
            '%d row(s) omitted from results '
            '(error classes: %s; rowid span: %s-%s)',
            count,
            error_summary,
            first_rowid,
            last_rowid,
        )

    def _log_malformed_reconciliation_summary(
        self,
        count: int,
        error_counts: dict[str, int],
        first_rowid: int | None,
        last_rowid: int | None,
    ) -> None:
        now = _monotonic()
        with self._lock:
            if (
                self._malformed_reconciliation_logged_at is not None
                and now - self._malformed_reconciliation_logged_at
                < _MALFORMED_RECONCILIATION_LOG_INTERVAL_SECONDS
            ):
                return
            self._malformed_reconciliation_logged_at = now
        error_summary = ', '.join(f'{name}={error_counts[name]}' for name in sorted(error_counts))
        logger.warning(
            'skipping malformed unreconciled terminal job rows during reconciliation: '
            '%d row(s) left unreconciled for repair '
            '(error classes: %s; rowid span: %s-%s)',
            count,
            error_summary,
            first_rowid,
            last_rowid,
        )

    def mark_domain_reconciled(self, job_id: UUID | str) -> Job:
        with self._transaction() as connection:
            row = self._get_row(connection, job_id)
            if row['status'] not in {
                JobStatus.SUCCEEDED.value,
                JobStatus.FAILED.value,
                JobStatus.CANCELLED.value,
            }:
                raise ValueError('only terminal jobs can be reconciled')
            connection.execute(
                'UPDATE business_jobs SET domain_reconciled = 1, updated_at = ? WHERE job_id = ?',
                (_iso(_utc_now()), row['job_id']),
            )
        return self.get(job_id)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute('BEGIN IMMEDIATE')
            try:
                yield self._connection
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise

    @staticmethod
    def _get_row(connection: sqlite3.Connection, job_id: UUID | str) -> sqlite3.Row:
        row = connection.execute(
            'SELECT * FROM business_jobs WHERE job_id = ?', (str(job_id),)
        ).fetchone()
        if row is None:
            raise JobNotFoundError('job not found')
        return row

    @classmethod
    def _require_lease(
        cls,
        connection: sqlite3.Connection,
        job_id: UUID | str,
        lease_token: str,
        now: str,
    ) -> sqlite3.Row:
        row = cls._get_row(connection, job_id)
        if (
            row['status'] != JobStatus.RUNNING.value
            or row['lease_token'] != lease_token
            or row['lease_expires_at'] is None
            or row['lease_expires_at'] <= now
        ):
            raise LeaseLostError('job lease is no longer owned by this worker')
        return row

    @classmethod
    def _set_terminal(
        cls,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        status: JobStatus,
        event_type: str,
        *,
        error: str | None = None,
        now: str,
        detail_json: str | None = None,
        input_artifacts: tuple[StageArtifactRef, ...] = (),
        output_artifacts: tuple[StageArtifactRef, ...] = (),
    ) -> None:
        cancelled = status is JobStatus.CANCELLED
        connection.execute(
            'UPDATE business_jobs SET status = ?, error = ?, domain_reconciled = 0, '
            'lease_owner = ?, lease_token = ?, lease_expires_at = ?, '
            'cancellation_requested = ?, updated_at = ? WHERE job_id = ?',
            (
                status.value,
                error[:4000] if error else None,
                row['lease_owner'] if cancelled else None,
                row['lease_token'] if cancelled else None,
                row['lease_expires_at'] if cancelled else None,
                int(cancelled),
                now,
                row['job_id'],
            ),
        )
        updated = connection.execute(
            'SELECT * FROM business_jobs WHERE job_id = ?', (row['job_id'],)
        ).fetchone()
        cls._append_event(
            connection,
            updated,
            event_type,
            detail_json=detail_json,
            now=now,
            input_artifacts=input_artifacts,
            output_artifacts=output_artifacts,
        )

    @staticmethod
    def _append_event(
        connection: sqlite3.Connection,
        row: sqlite3.Row,
        event_type: str,
        *,
        detail_json: str | None = None,
        now: str,
        input_artifacts: tuple[StageArtifactRef, ...] = (),
        output_artifacts: tuple[StageArtifactRef, ...] = (),
    ) -> None:
        input_refs = tuple(input_artifacts)
        output_refs = tuple(output_artifacts)
        input_snapshot_sha256 = _stage_input_snapshot_sha256(
            job_type=row['job_type'],
            request_hash=row['request_hash'],
            input_artifacts=input_refs,
        )
        output_snapshot_sha256 = _stage_output_snapshot_sha256(output_refs)
        reproducibility_sha256 = _stage_reproducibility_sha256(
            job_id=row['job_id'],
            job_type=row['job_type'],
            request_hash=row['request_hash'],
            event_type=event_type,
            status=row['status'],
            stage=row['stage'],
            progress=row['progress'],
            attempt=row['attempt'],
            detail_json=detail_json,
            input_snapshot_sha256=input_snapshot_sha256,
            output_snapshot_sha256=output_snapshot_sha256,
        )
        input_json = _canonical_json(_stage_artifact_refs_payload(input_refs))
        output_json = _canonical_json(_stage_artifact_refs_payload(output_refs))
        placeholders = ', '.join('?' for _ in range(13))
        connection.execute(
            'INSERT INTO business_job_events '
            '(job_id, event_type, status, stage, progress, attempt, detail, '
            'input_artifacts, output_artifacts, input_snapshot_sha256, '
            'output_snapshot_sha256, reproducibility_sha256, occurred_at) '
            f'VALUES ({placeholders})',
            (
                row['job_id'],
                event_type,
                row['status'],
                row['stage'],
                row['progress'],
                row['attempt'],
                detail_json,
                input_json,
                output_json,
                input_snapshot_sha256,
                output_snapshot_sha256,
                reproducibility_sha256,
                now,
            ),
        )

    @staticmethod
    def _parse_stored_result(value: str | None) -> dict[str, Any] | None:
        if value is None:
            return None
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _job_from_row(row: sqlite3.Row) -> Job:
        return Job(
            job_id=UUID(row['job_id']),
            job_type=row['job_type'],
            payload=json.loads(row['payload']),
            request_hash=row['request_hash'],
            status=JobStatus(row['status']),
            attempt=row['attempt'],
            max_attempts=row['max_attempts'],
            progress=row['progress'],
            stage=row['stage'],
            error=row['error'],
            result=SQLiteJobQueue._parse_stored_result(row['result']),
            domain_reconciled=bool(row['domain_reconciled']),
            idempotency_key=row['idempotency_key'],
            resource_key=row['resource_key'],
            actor_subject=row['actor_subject'],
            lease_owner=row['lease_owner'],
            lease_token=row['lease_token'],
            lease_expires_at=_parse_datetime(row['lease_expires_at']),
            cancellation_requested=bool(row['cancellation_requested']),
            available_at=datetime.fromisoformat(row['available_at']),
            created_at=datetime.fromisoformat(row['created_at']),
            updated_at=datetime.fromisoformat(row['updated_at']),
        )

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> JobEvent:
        return JobEvent(
            event_id=row['event_id'],
            job_id=UUID(row['job_id']),
            event_type=row['event_type'],
            status=JobStatus(row['status']),
            stage=row['stage'],
            progress=row['progress'],
            attempt=row['attempt'],
            detail=json.loads(row['detail']) if row['detail'] else None,
            input_artifacts=_parse_stage_artifacts_json(row['input_artifacts'], role='input'),
            output_artifacts=_parse_stage_artifacts_json(row['output_artifacts'], role='output'),
            input_snapshot_sha256=row['input_snapshot_sha256'],
            output_snapshot_sha256=row['output_snapshot_sha256'],
            reproducibility_sha256=row['reproducibility_sha256'],
            occurred_at=datetime.fromisoformat(row['occurred_at']),
        )


def _normalize_stage_artifacts(
    value: Iterable[StageArtifactRef | Mapping[str, Any]] | None,
    *,
    role: str,
) -> tuple[StageArtifactRef, ...]:
    """Normalize optional stage artifact references and reject ambiguous duplicates."""
    if value is None:
        return ()
    if isinstance(value, str | bytes | Mapping | StageArtifactRef):
        raise ValueError(f'{role} artifacts must be a sequence of artifact references')
    try:
        items = list(value)
    except TypeError as error:
        raise ValueError(f'{role} artifacts must be a sequence of artifact references') from error
    if len(items) > MAX_STAGE_ARTIFACTS_PER_SIDE:
        raise ValueError(
            f'{role} artifacts must contain at most {MAX_STAGE_ARTIFACTS_PER_SIDE} references'
        )
    refs: list[StageArtifactRef] = []
    names: set[str] = set()
    for item in items:
        if isinstance(item, StageArtifactRef):
            ref = item
        elif isinstance(item, Mapping):
            ref = StageArtifactRef.model_validate(dict(item))
        else:
            raise ValueError(f'{role} artifact references must be objects or StageArtifactRef')
        if ref.name in names:
            raise ValueError(f'{role} artifacts must have unique names')
        names.add(ref.name)
        refs.append(ref)
    return tuple(refs)


def _parse_stage_artifacts_json(
    value: str | None,
    *,
    role: str,
) -> tuple[StageArtifactRef, ...]:
    if value is None:
        return ()
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'stored {role} artifacts are not valid JSON') from error
    if not isinstance(parsed, list):
        raise ValueError(f'stored {role} artifacts must be a JSON array')
    return _normalize_stage_artifacts(parsed, role=role)


def _stage_artifact_refs_payload(
    refs: tuple[StageArtifactRef, ...],
) -> list[dict[str, Any]]:
    return [ref.model_dump(mode='json') for ref in refs]


def _stage_input_snapshot_sha256(
    *,
    job_type: str,
    request_hash: str,
    input_artifacts: tuple[StageArtifactRef, ...],
) -> str:
    return _sha256_canonical_json(
        {
            'schema': STAGE_ARTIFACT_SCHEMA_VERSION,
            'kind': 'input_snapshot',
            'job_type': job_type,
            'request_hash': request_hash,
            'artifacts': _stage_artifact_refs_payload(input_artifacts),
        }
    )


def _stage_output_snapshot_sha256(
    output_artifacts: tuple[StageArtifactRef, ...],
) -> str:
    return _sha256_canonical_json(
        {
            'schema': STAGE_ARTIFACT_SCHEMA_VERSION,
            'kind': 'output_snapshot',
            'artifacts': _stage_artifact_refs_payload(output_artifacts),
        }
    )


def _stage_reproducibility_sha256(
    *,
    job_id: str,
    job_type: str,
    request_hash: str,
    event_type: str,
    status: str,
    stage: str | None,
    progress: int,
    attempt: int,
    detail_json: str | None,
    input_snapshot_sha256: str,
    output_snapshot_sha256: str,
) -> str:
    return _sha256_canonical_json(
        {
            'schema': STAGE_REPRODUCIBILITY_VERSION,
            'job_id': job_id,
            'job_type': job_type,
            'request_hash': request_hash,
            'event_type': event_type,
            'status': status,
            'stage': stage,
            'progress': progress,
            'attempt': attempt,
            'detail_json': detail_json,
            'input_snapshot_sha256': input_snapshot_sha256,
            'output_snapshot_sha256': output_snapshot_sha256,
        }
    )


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError('value must contain valid JSON data') from error


def _sha256_canonical_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode('utf-8', 'surrogatepass')).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _monotonic() -> float:
    return time.monotonic()


def _iso(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('timestamps must be timezone-aware')
    return value.astimezone(UTC).isoformat(timespec='microseconds')


def _parse_datetime(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None
