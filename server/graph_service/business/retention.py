"""Bounded retention, durable archival and restore for business operational data.

Retention windows
-----------------
Each run fixes one ``now`` and derives one explicit cutoff per kind
(``cutoff = now - retention``). A row is eligible only when its retention
timestamp is at or before the cutoff: a row exactly at the cutoff is eligible
and a row one second after it is not. Cutoffs are recorded in archive
manifests, maintenance audit events and reports, so an operator can reproduce a
run with ``--now``.

What is retained
----------------
* Sessions: only rows that are already unusable, meaning expired or revoked at
  or before the cutoff, are deleted. Active sessions, including sessions
  validated concurrently by another request, are never selected. Session rows
  are not archived: they contain bearer-token hashes, and keeping them on disk
  longer would weaken the credential contract.
* Job events: events are archived, then deleted, only when their job is
  terminal and domain reconciled. Queued, running, retry-wait and
  not-yet-reconciled jobs keep every event, and the newest event of every job is
  always kept so terminal readback still shows the final state.
* Terminal jobs: reconciled ``succeeded``/``failed``/``cancelled`` job rows at
  or before the cutoff are archived with their remaining events and idempotency
  aliases, then deleted together in the same ``BEGIN IMMEDIATE`` transaction.
  Queued, running, retry-wait and not-yet-reconciled rows are never selected,
  and the newest generation job for a task that still owns samples stays in
  place so sample return/regeneration ownership remains verifiable. The primary
  idempotency key and aliases of every retained job keep replaying exactly as
  before; once a job is archived and cleared at the end of its retention window
  its keys may be reused. Restore reinserts the job, its ownership columns, its
  archived events and its idempotency aliases idempotently.
* Export manifests: only already archived manifests (payload bytes already
  purged) at or before the cutoff are archived. Active exports are never
  selected. A compact replay tombstone keeps the export id, the request
  identity hash and the revocation state, so stable export-id replay,
  equivalent-request lookup and revoked replay blocking keep their existing
  answers. The full manifest stays in the verified archive file for restore.
* Audit events: never deleted by retention. ``audit_events`` is an append-only
  hash chain protected by triggers, and removing an event would break chain
  verification and authorization history. The table gets time and
  (action, object) indexes, and :meth:`BusinessRetention.archive_audit_events`
  copies a bounded prefix to a verified file for inspection or off-site backup
  without clearing it; each record keeps the full ``previous_hash`` and
  ``event_hash`` chain values, and ``after_event_id`` continues a previous
  bounded copy instead of re-reading its first prefix. The policy boundary is
  explicit: automatic retention never rotates or truncates audit history;
  operators must retain/back up the database or audit archives under their own
  audited policy. Backing up the whole SQLite database remains the supported
  retention path for the chain.

Bounded progression
-------------------
Each kind keeps a keyset cursor inside one run, so a batch that is full of
malformed or not-yet-eligible rows cannot pin the scan to the same head
forever: the next batch continues after the last row examined. Eligible rows
are counted at most once, ``skipped`` reports the examined but ineligible rows,
and ``has_more`` says whether the configured batch budget may have cut the scan
short. When the budget ends a scan, the report carries ``next_cursor``; the
``plan`` and ``run`` commands accept a previous report's cursors with
``--cursor`` (a JSON object keyed by kind) so repeated bounded invocations
finish the scan deterministically. A cursor embeds the cutoff it was produced
with and is only accepted by a run that derives the same cutoff (same kind,
``--now`` and retention settings); completing the scan before repairing row
timestamps keeps a cursor from skipping rows that become eligible behind it.
Cursors are opaque JSON values holding the last examined timestamp and
id/token, so their size is bounded by the stored key values.

The session scan uses two disjoint indexed queries: the expiry query handles
every row whose ``expires_at`` is inside the lexical prefilter (it already
checks both parsed instants), and the revocation query only rows outside that
prefilter. A session whose expiry and revocation are both old is therefore
counted once, in ``plan`` and ``run`` alike.

``plan`` runs the same scan on a read-only SQLite connection without creating
or migrating the database, so a missing path is an error instead of an empty
plan; it never writes a cursor or anything else.

Publication and rollback
------------------------
Archive files are streamed to ``<name>.partial`` created exclusively with
owner-only permissions, flushed, fsynced and renamed into place; the directory
entry is fsynced too and a failure there is a publication failure. A newly
created archive directory chain is made durable from its first existing
ancestor down before anything is committed. A sidecar manifest records the
SHA-256 and row count, and the published sidecar and data file are read back
and bound against the expected metadata before any row is cleared. Total
archive bytes, each record, the row count and read/restore memory are bounded:
a batch selects the largest prefix that fits using exact serialized record
sizes, so an over-large batch shrinks instead of failing on every retry. A
record that cannot fit even an empty archive is deferred and reported
(``deferred``, plus the event id for audit archives) without pinning later
rows; a fitting row that does not fit the current archive stops the batch
before the cursor advances past it. Clearing happens in one
``BEGIN IMMEDIATE`` transaction that also records the archive metadata, replay
tombstones and the maintenance audit event; a handled failure rolls the
database back and removes the files published by that attempt, while an
uncertain commit outcome keeps them for inspection. A crash before commit
therefore never loses a row. Restore verifies the same manifest, refuses an
archive superseded by a newer tombstone, preserves archived/non-downloadable
status and revocation, inserts only missing rows (existing rows always win)
and is idempotent.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from graph_service.business.audit_integrity import (
    AuditChainVerificationError,
    audit_record_errors,
    export_audit_database,
    verify_audit_database,
    verify_audit_export_file,
    write_audit_checkpoint,
)
from graph_service.business.exports import DatasetExportManifest, _export_request_sha256
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

RETENTION_ARCHIVE_FORMAT = 'graphiti-retention-archive.v1'
DEFAULT_ARCHIVE_DIRNAME = 'business-retention-archive'
DEFAULT_SESSION_RETENTION = timedelta(days=30)
DEFAULT_JOB_EVENT_RETENTION = timedelta(days=90)
DEFAULT_JOB_RETENTION = timedelta(days=90)
DEFAULT_EXPORT_MANIFEST_RETENTION = timedelta(days=365)
DEFAULT_BATCH_SIZE = 200
DEFAULT_MAX_BATCHES = 5
DEFAULT_AUDIT_ARCHIVE_LIMIT = 500
MAX_AUDIT_ARCHIVE_LIMIT = 5000
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_RECORD_BYTES = 8 * 1024 * 1024
MAX_ARCHIVE_ROWS = 100_000
MAX_ARCHIVE_MANIFEST_BYTES = 1024 * 1024
# ISO-8601 text ordering differs from instant ordering at most by the UTC
# offset range (-12:00..+14:00). Candidate prefilters therefore widen the
# cutoff by a day and every candidate is rechecked as a parsed instant.
TIMESTAMP_PREFILTER_SLACK = timedelta(days=1)
SESSION_CANDIDATE_FACTOR = 8
TERMINAL_JOB_STATUSES = ('succeeded', 'failed', 'cancelled')
RETENTION_KINDS = ('sessions', 'job_events', 'terminal_jobs', 'export_manifests')
RETENTION_KIND_TABLES: dict[str, tuple[str, ...]] = {
    'sessions': ('business_sessions',),
    'job_events': ('business_jobs', 'business_job_events'),
    'terminal_jobs': (
        'business_jobs',
        'business_job_events',
        'business_job_idempotency_aliases',
    ),
    'export_manifests': (
        'dataset_exports',
        'business_retention_archives',
        'dataset_export_manifest_tombstones',
    ),
}


@dataclass(frozen=True)
class RetentionPolicy:
    """Explicit windows and work bounds for one retention run."""

    session_retention: timedelta = DEFAULT_SESSION_RETENTION
    job_event_retention: timedelta = DEFAULT_JOB_EVENT_RETENTION
    export_manifest_retention: timedelta = DEFAULT_EXPORT_MANIFEST_RETENTION
    batch_size: int = DEFAULT_BATCH_SIZE
    max_batches: int = DEFAULT_MAX_BATCHES
    job_retention: timedelta = DEFAULT_JOB_RETENTION

    def __post_init__(self) -> None:
        for name, value in (
            ('session_retention', self.session_retention),
            ('job_event_retention', self.job_event_retention),
            ('export_manifest_retention', self.export_manifest_retention),
            ('job_retention', self.job_retention),
        ):
            if not isinstance(value, timedelta) or value <= timedelta(0):
                raise ValueError(f'{name} must be a positive timedelta')
        if self.batch_size < 1 or self.batch_size > 5000:
            raise ValueError('batch_size must be between 1 and 5000')
        if self.max_batches < 1 or self.max_batches > 100:
            raise ValueError('max_batches must be between 1 and 100')


@dataclass
class RetentionKindResult:
    kind: str
    cutoff: str
    dry_run: bool = False
    batches: int = 0
    archived: int = 0
    cleared: int = 0
    skipped: int = 0
    deferred: int = 0
    has_more: bool = False
    archive_ids: list[str] = field(default_factory=list)
    next_after_event_id: int | None = None
    deferred_event_ids: list[int] = field(default_factory=list)
    next_cursor: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _BatchOutcome:
    """Bounded progress of one archive-and-clear batch."""

    archived: int = 0
    cleared: int = 0
    skipped: int = 0
    deferred: int = 0
    has_more: bool = False
    archive_ids: list[str] = field(default_factory=list)
    cursor: Any = None


@dataclass
class _ArchiveBudget:
    """Exact serialized-byte budget for one archive publication.

    ``archive_id`` is chosen before selecting records so the header size is
    exact, and the same id is passed to the writer.
    """

    archive_id: str
    used: int
    rows: int = 0

    def classify(self, line: bytes) -> str:
        """Return ``fit``, ``defer`` (never fits) or ``stop`` (retry later)."""

        if len(line) > MAX_ARCHIVE_RECORD_BYTES:
            return 'defer'
        full = self.rows >= MAX_ARCHIVE_ROWS or self.used + len(line) + 1 > MAX_ARCHIVE_BYTES
        if not full:
            return 'fit'
        return 'stop' if self.rows else 'defer'

    def take(self, line: bytes) -> None:
        self.used += len(line) + 1
        self.rows += 1


@dataclass
class RetentionReport:
    now: str
    dry_run: bool
    results: dict[str, RetentionKindResult]

    def as_dict(self) -> dict[str, Any]:
        return {
            'now': self.now,
            'dry_run': self.dry_run,
            'results': {kind: result.as_dict() for kind, result in self.results.items()},
        }


@dataclass(frozen=True)
class ArchivePublication:
    archive_id: str
    kind: str
    cutoff: str
    created_at: str
    path: Path
    sha256: str
    row_count: int


@dataclass
class RestoreResult:
    archive_id: str
    kind: str
    path: str
    restored: int = 0
    skipped_existing: int = 0
    skipped_missing_parent: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def parse_timestamp(value: object) -> datetime | None:
    """Parse a stored timestamp as UTC, returning None for legacy garbage.

    Rows are never deleted on an unparseable timestamp: they are reported as
    skipped and stay for an operator.
    """

    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith(('Z', 'z')):
        text = f'{text[:-1]}+00:00'
    try:
        parsed = datetime.fromisoformat(text)
        return _as_utc(parsed)
    except (ValueError, OverflowError, OSError):
        # Out-of-range years and UTC conversions that underflow are legacy
        # garbage, reported as skipped like any other unparseable timestamp.
        return None


def _prefilter_text(cutoff: datetime) -> str:
    return (cutoff + TIMESTAMP_PREFILTER_SLACK).isoformat()


def _cutoff_text(cutoff: datetime) -> str:
    return cutoff.isoformat()


def _write_atomic(path: Path, data: bytes) -> None:
    """Write one small sidecar file atomically with owner-only permissions."""

    partial = path.with_name(f'{path.name}.partial')
    try:
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
        _fsync_directory(path.parent)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    """Flush a directory entry change; a failure invalidates publication."""

    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _ensure_directory(directory: Path) -> None:
    """Flush the archive directory chain, including entries left by a retry."""

    directory.mkdir(parents=True, exist_ok=True)
    # An existing directory can come from a previous mkdir followed by a
    # failed fsync. Recheck its parent entry before clearing any source rows.
    for parent in reversed(directory.parents):
        _fsync_directory(parent)
    _fsync_directory(directory)


def _remove_publication(publication: ArchivePublication) -> None:
    """Remove the files of one uncommitted publication, never unrelated ones."""

    for path in (publication.path, _archive_manifest_path(publication.path)):
        with contextlib.suppress(OSError):
            # Keep the original failure; an operator can inspect the orphan.
            path.unlink(missing_ok=True)


def _archive_header(kind: str, cutoff: datetime, now: datetime, archive_id: str) -> dict[str, Any]:
    return {
        'format': RETENTION_ARCHIVE_FORMAT,
        'archive_id': archive_id,
        'kind': kind,
        'cutoff': _cutoff_text(cutoff),
        'created_at': now.isoformat(),
    }


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode(
        'utf-8'
    )


def _archive_manifest_path(data_path: Path) -> Path:
    return data_path.with_name(f'{data_path.name}.manifest.json')


def _cursor_cutoff(cursor: dict[str, Any]) -> datetime:
    raw = cursor.get('cutoff')
    parsed = parse_timestamp(raw)
    if parsed is None:
        # A cursor is only meaningful with the cutoff that produced it; fixing
        # it prevents skipping rows that become eligible behind the cursor.
        raise ValueError('cursor cutoff is missing or not a valid timestamp')
    return parsed


def _cursor_pair(value: object, name: str) -> tuple[str, str] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f'{name} cursor must be a [timestamp, id] pair')
    timestamp, identifier = value
    if not isinstance(timestamp, str) or not isinstance(identifier, str):
        raise ValueError(f'{name} cursor must contain two strings')
    return timestamp, identifier


def _job_event_cursor(value: object) -> tuple[datetime | None, tuple[str, int] | None]:
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise ValueError('job_events cursor must be an object')
    cutoff = _cursor_cutoff(value)
    after = value.get('after')
    if after is None:
        return cutoff, None
    if (
        not isinstance(after, (list, tuple))
        or len(after) != 2
        or not isinstance(after[0], str)
        or not isinstance(after[1], int)
        or isinstance(after[1], bool)
    ):
        raise ValueError('job_events cursor after must be [timestamp, event_id]')
    return cutoff, (after[0], after[1])


def _export_manifest_cursor(value: object) -> tuple[datetime | None, tuple[str, str] | None]:
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise ValueError('export_manifests cursor must be an object')
    cutoff = _cursor_cutoff(value)
    after = _cursor_pair(value.get('after'), 'export_manifests')
    return cutoff, after


def _session_cursor(
    value: object,
) -> tuple[datetime | None, datetime | None, tuple[str, str] | None, tuple[str, str] | None]:
    if value is None:
        return None, None, None, None
    if not isinstance(value, dict):
        raise ValueError('sessions cursor must be an object')
    cutoff = _cursor_cutoff(value)
    requested_cutoff = (
        parse_timestamp(value['requested_cutoff']) if 'requested_cutoff' in value else cutoff
    )
    if requested_cutoff is None:
        raise ValueError('sessions cursor requested cutoff is not a valid timestamp')
    expires = _cursor_pair(value.get('expires'), 'sessions expires')
    revoked = _cursor_pair(value.get('revoked'), 'sessions revoked')
    return cutoff, requested_cutoff, expires, revoked


def _terminal_job_cursor(value: object) -> tuple[datetime | None, tuple[str, str] | None]:
    if value is None:
        return None, None
    if not isinstance(value, dict):
        raise ValueError('terminal_jobs cursor must be an object')
    cutoff = _cursor_cutoff(value)
    after = _cursor_pair(value.get('after'), 'terminal_jobs')
    return cutoff, after


def available_retention_kinds(repository: BusinessRepository) -> tuple[str, ...]:
    """Return retention kinds whose required tables exist in this database.

    The scheduled sweep starts before every lazy component (for example the
    queue or identity store) may have created its tables. Missing tables mean
    there is no data of that kind yet, not a retention failure; explicit CLI
    runs still select whatever kinds the operator asked for.
    """

    with repository._lock:
        existing = {
            str(row[0])
            for row in repository._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
    return tuple(
        kind
        for kind in RETENTION_KINDS
        if all(table in existing for table in RETENTION_KIND_TABLES[kind])
    )


class BusinessRetention:
    """Bounded maintenance over the business SQLite database.

    The instance shares ``BusinessRepository``'s connection and re-entrant
    lock, like the other business stores, so batches serialize with API writes
    in this process while ``BEGIN IMMEDIATE`` serializes them across processes.
    """

    def __init__(
        self,
        repository: BusinessRepository,
        *,
        archive_dir: str | Path | None = None,
        policy: RetentionPolicy | None = None,
    ) -> None:
        self.repository = repository
        self.connection = repository._connection
        self.policy = policy or RetentionPolicy()
        if archive_dir is None:
            database_path = repository.database_path
            if database_path == ':memory:':
                raise ValueError('archive_dir is required for an in-memory database')
            archive_dir = Path(database_path).parent / DEFAULT_ARCHIVE_DIRNAME
        self.archive_dir = Path(archive_dir).expanduser().resolve()

    # ------------------------------------------------------------------
    # Public operations
    # ------------------------------------------------------------------

    def run(
        self,
        *,
        now: datetime | None = None,
        kinds: Iterable[str] = RETENTION_KINDS,
        dry_run: bool = False,
        cursors: Mapping[str, Any] | None = None,
    ) -> RetentionReport:
        current = _as_utc(now) if now is not None else utc_now()
        selected = tuple(kinds)
        unknown = set(selected) - set(RETENTION_KINDS)
        if unknown:
            raise ValueError(f'unknown retention kinds: {sorted(unknown)}')
        if cursors is not None:
            unknown_cursors = set(cursors) - set(RETENTION_KINDS)
            if unknown_cursors:
                raise ValueError(f'unknown retention cursor kinds: {sorted(unknown_cursors)}')
            outside = set(cursors) - set(selected)
            if outside:
                raise ValueError(f'cursors for unselected retention kinds: {sorted(outside)}')
        cursor_map = cursors or {}
        results: dict[str, RetentionKindResult] = {}
        for kind in selected:
            cursor = cursor_map.get(kind)
            if kind == 'sessions':
                results[kind] = self._run_sessions(current, dry_run=dry_run, cursor=cursor)
            elif kind == 'job_events':
                results[kind] = self._run_job_events(current, dry_run=dry_run, cursor=cursor)
            elif kind == 'terminal_jobs':
                results[kind] = self._run_terminal_jobs(current, dry_run=dry_run, cursor=cursor)
            else:
                results[kind] = self._run_export_manifests(current, dry_run=dry_run, cursor=cursor)
        return RetentionReport(now=current.isoformat(), dry_run=dry_run, results=results)

    def archive_audit_events(
        self,
        *,
        before: datetime | None = None,
        limit: int = DEFAULT_AUDIT_ARCHIVE_LIMIT,
        after_event_id: int | None = None,
    ) -> RetentionKindResult:
        """Copy a bounded audit prefix to a verified archive without clearing it.

        The append-only chain stays intact; this is a backup/inspection
        operation, not retention. Nothing in ``audit_events`` is updated or
        deleted. ``after_event_id`` continues a previous bounded export instead
        of re-reading its first prefix, so repeated calls walk the whole chain.
        The published file is the largest prefix that fits the archive byte
        bound. ``next_after_event_id`` names the last archived or deferred event so the
        continuation never repeats a prefix, ``has_more`` says whether more
        events may remain, and an event too large for any archive is left in
        place and named in ``deferred_event_ids`` instead of being lost.
        """

        if not 1 <= limit <= MAX_AUDIT_ARCHIVE_LIMIT:
            raise ValueError(f'limit must be between 1 and {MAX_AUDIT_ARCHIVE_LIMIT}')
        if after_event_id is not None and after_event_id < 0:
            raise ValueError('after_event_id must be non-negative')
        now = utc_now()
        cutoff = _as_utc(before) if before is not None else now
        result = RetentionKindResult(kind='audit_events', cutoff=_cutoff_text(cutoff))
        with self.repository._lock:
            self.connection.execute('BEGIN IMMEDIATE')
            publication: ArchivePublication | None = None
            commit_attempted = False
            committed = False
            try:
                parameters: list[object] = [MAX_ARCHIVE_RECORD_BYTES, _cutoff_text(cutoff)]
                continuation = ''
                if after_event_id is not None:
                    continuation = ' AND event_id > ?'
                    parameters.append(after_event_id)
                parameters.append(limit)
                rows = self.connection.execute(
                    'SELECT event_id, actor, action, object_ref, '
                    'CASE WHEN LENGTH(CAST(details_json AS BLOB)) > ? THEN NULL '
                    'ELSE details_json END AS details_json, '
                    'LENGTH(CAST(details_json AS BLOB)) AS details_bytes, '
                    'method, status_code, created_at, previous_hash, event_hash '
                    'FROM audit_events WHERE created_at <= ?'
                    f'{continuation} ORDER BY event_id LIMIT ?',
                    parameters,
                )
                archive_id = uuid4().hex
                header = _json_bytes(_archive_header('audit_events', cutoff, now, archive_id))
                budget = _ArchiveBudget(archive_id=archive_id, used=len(header) + 1)
                records: list[dict[str, Any]] = []
                examined = 0
                last_event_id = after_event_id
                stopped = False
                try:
                    for row in rows:
                        examined += 1
                        event_id = int(row['event_id'])
                        if int(row['details_bytes']) > MAX_ARCHIVE_RECORD_BYTES:
                            # The oversized text never reaches Python; the row
                            # stays intact and is named in the report.
                            result.deferred += 1
                            result.deferred_event_ids.append(event_id)
                            last_event_id = event_id
                            continue
                        record = {
                            'event_id': event_id,
                            'actor': row['actor'],
                            'action': row['action'],
                            'object_ref': row['object_ref'],
                            'details_json': row['details_json'],
                            'method': row['method'],
                            'status_code': int(row['status_code']),
                            'created_at': row['created_at'],
                            'previous_hash': row['previous_hash'],
                            'event_hash': row['event_hash'],
                        }
                        record_issues = audit_record_errors(record)
                        if record_issues:
                            raise ValueError(
                                f'audit event {event_id} failed integrity validation: '
                                f'{record_issues[0]["code"]}'
                            )
                        line = _json_bytes({'record': record})
                        decision = budget.classify(line)
                        if decision == 'fit':
                            budget.take(line)
                            records.append(record)
                        elif decision == 'defer':
                            result.deferred += 1
                            result.deferred_event_ids.append(event_id)
                        else:
                            stopped = True
                            break
                        last_event_id = event_id
                finally:
                    rows.close()
                if records:
                    publication = self._publish_archive(
                        'audit_events', cutoff, records, now, archive_id=archive_id
                    )
                    self._insert_archive_record(publication)
                    result.archived = len(records)
                    result.archive_ids.append(publication.archive_id)
                    result.batches = 1
                result.has_more = stopped or examined >= limit
                result.next_after_event_id = last_event_id
                commit_attempted = True
                self.connection.commit()
                committed = True
            except BaseException:
                if self.connection.in_transaction:
                    self.connection.rollback()
                if (
                    publication is not None
                    and not committed
                    and not commit_attempted
                    and not self.connection.in_transaction
                ):
                    _remove_publication(publication)
                raise
        return result

    def verify_audit_chain(self, *, checkpoint: object | None = None) -> dict[str, Any]:
        return self.repository.verify_audit_chain(checkpoint=checkpoint)

    def create_audit_checkpoint(self, output_path: str | Path | None = None) -> dict[str, Any]:
        return self.repository.create_audit_checkpoint(output_path)

    def export_audit_chain(
        self, output_path: str | Path, *, checkpoint: object | None = None
    ) -> dict[str, Any]:
        return self.repository.export_audit_chain(output_path, checkpoint=checkpoint)

    def read_archive(self, archive_id: str) -> list[dict[str, Any]]:
        """Return the verified records of one archive without changing the database."""

        with self.repository._lock:
            row = self.connection.execute(
                'SELECT * FROM business_retention_archives WHERE archive_id = ?',
                (archive_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f'unknown retention archive: {archive_id}')
        return list(self._iter_archive_row(row))

    def restore(self, archive_id: str, *, actor: str = 'system') -> RestoreResult:
        """Restore an archived batch, inserting only rows that are missing.

        Existing rows always win and are counted as skipped; a same-key row with
        different content aborts the whole restore. Export tombstones are
        removed only for the restored archive.
        """

        with self.repository._lock:
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                row = self.connection.execute(
                    'SELECT * FROM business_retention_archives WHERE archive_id = ?',
                    (archive_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f'unknown retention archive: {archive_id}')
                kind = str(row['kind'])
                if kind == 'audit_events':
                    raise ValueError('audit archives are read-only; the chain is never restored')
                records = self._iter_archive_row(row)
                result = RestoreResult(archive_id=archive_id, kind=kind, path=str(row['path']))
                for record in records:
                    if kind == 'job_events':
                        self._restore_job_event(record, result)
                    elif kind == 'terminal_jobs':
                        self._restore_terminal_job(record, result)
                    elif kind == 'export_manifests':
                        self._restore_export_manifest(record, result, archive_id=archive_id)
                    else:
                        raise ValueError(f'unsupported retention archive kind: {kind}')
                now = utc_now()
                self.connection.execute(
                    'UPDATE business_retention_archives SET restored_at = ? '
                    'WHERE archive_id = ? AND restored_at IS NULL',
                    (now.isoformat(), archive_id),
                )
                self.repository.record_audit(
                    actor=actor,
                    action='business_retention_restored',
                    object_ref=archive_id,
                    method='SYSTEM',
                    status_code=200,
                    commit=False,
                    details={
                        'kind': kind,
                        'restored': result.restored,
                        'skipped_existing': result.skipped_existing,
                        'skipped_missing_parent': result.skipped_missing_parent,
                    },
                )
                self.connection.commit()
                return result
            except BaseException:
                if self.connection.in_transaction:
                    self.connection.rollback()
                raise

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def _run_sessions(
        self, now: datetime, *, dry_run: bool, cursor: object = None
    ) -> RetentionKindResult:
        requested_cutoff = now - self.policy.session_retention
        # A future --now must never retire a session that is still usable.
        cutoff = min(requested_cutoff, utc_now())
        cursor_cutoff, cursor_requested, expires_cursor, revoked_cursor = _session_cursor(cursor)
        if cursor_cutoff is not None:
            if cursor_requested != requested_cutoff or cursor_cutoff > cutoff:
                raise ValueError(
                    'sessions cursor cutoff does not match this run; repeat the original --now'
                )
            cutoff = cursor_cutoff
        result = RetentionKindResult(kind='sessions', cutoff=_cutoff_text(cutoff), dry_run=dry_run)
        for _ in range(self.policy.max_batches):
            cleared, skipped, has_more, expires_cursor, revoked_cursor = self._session_batch(
                cutoff,
                dry_run=dry_run,
                expires_cursor=expires_cursor,
                revoked_cursor=revoked_cursor,
            )
            result.batches += 1
            result.cleared += cleared
            result.skipped += skipped
            if not has_more:
                return result
        result.has_more = True
        result.next_cursor = {
            'cutoff': _cutoff_text(cutoff),
            'requested_cutoff': _cutoff_text(requested_cutoff),
            'expires': list(expires_cursor) if expires_cursor is not None else None,
            'revoked': list(revoked_cursor) if revoked_cursor is not None else None,
        }
        return result

    def _session_batch(
        self,
        cutoff: datetime,
        *,
        dry_run: bool,
        expires_cursor: tuple[str, str] | None,
        revoked_cursor: tuple[str, str] | None,
    ) -> tuple[int, int, bool, tuple[str, str] | None, tuple[str, str] | None]:
        prefilter = _prefilter_text(cutoff)
        candidate_limit = self.policy.batch_size * SESSION_CANDIDATE_FACTOR
        expires_sql = (
            'SELECT token_hash, expires_at, revoked_at FROM business_sessions WHERE expires_at <= ?'
        )
        expires_params: list[object] = [prefilter]
        if expires_cursor is not None:
            expires_sql += ' AND (expires_at, token_hash) > (?, ?)'
            expires_params.extend(expires_cursor)
        expires_sql += ' ORDER BY expires_at, token_hash LIMIT ?'
        expires_params.append(candidate_limit)
        revoked_sql = (
            'SELECT token_hash, expires_at, revoked_at FROM business_sessions '
            'WHERE revoked_at IS NOT NULL AND revoked_at <= ? AND NOT (expires_at <= ?)'
        )
        revoked_params: list[object] = [prefilter, prefilter]
        if revoked_cursor is not None:
            revoked_sql += ' AND (revoked_at, token_hash) > (?, ?)'
            revoked_params.extend(revoked_cursor)
        revoked_sql += ' ORDER BY revoked_at, token_hash LIMIT ?'
        revoked_params.append(candidate_limit)
        with self.repository._lock:
            if not dry_run:
                self.connection.execute('BEGIN IMMEDIATE')
            try:
                expires_rows = self.connection.execute(expires_sql, expires_params).fetchall()
                revoked_rows = self.connection.execute(revoked_sql, revoked_params).fetchall()
                eligible: list[str] = []
                skipped = 0
                seen: set[str] = set()
                stopped = False
                next_expires = expires_cursor
                for row in expires_rows:
                    next_expires = (str(row['expires_at']), str(row['token_hash']))
                    token_hash = str(row['token_hash'])
                    if token_hash in seen:
                        continue
                    seen.add(token_hash)
                    if _session_is_retirable(row, cutoff):
                        eligible.append(token_hash)
                        if len(eligible) >= self.policy.batch_size:
                            stopped = True
                            break
                    else:
                        skipped += 1
                next_revoked = revoked_cursor
                if not stopped:
                    for row in revoked_rows:
                        next_revoked = (str(row['revoked_at']), str(row['token_hash']))
                        token_hash = str(row['token_hash'])
                        if token_hash in seen:
                            continue
                        seen.add(token_hash)
                        if _session_is_retirable(row, cutoff):
                            eligible.append(token_hash)
                            if len(eligible) >= self.policy.batch_size:
                                stopped = True
                                break
                        else:
                            skipped += 1
                if eligible and not dry_run:
                    placeholders = ', '.join('?' for _ in eligible)
                    self.connection.execute(
                        'DELETE FROM business_sessions '
                        f'WHERE token_hash IN ({placeholders}) '
                        'AND (expires_at <= ? OR '
                        '(revoked_at IS NOT NULL AND revoked_at <= ?))',
                        (*eligible, prefilter, prefilter),
                    )
                if not dry_run:
                    self.connection.commit()
                has_more = (
                    stopped
                    or len(expires_rows) >= candidate_limit
                    or len(revoked_rows) >= candidate_limit
                )
                return len(eligible), skipped, has_more, next_expires, next_revoked
            except BaseException:
                if not dry_run and self.connection.in_transaction:
                    self.connection.rollback()
                raise

    # ------------------------------------------------------------------
    # Job events
    # ------------------------------------------------------------------

    def _run_job_events(
        self, now: datetime, *, dry_run: bool, cursor: object = None
    ) -> RetentionKindResult:
        cutoff = now - self.policy.job_event_retention
        result = RetentionKindResult(
            kind='job_events', cutoff=_cutoff_text(cutoff), dry_run=dry_run
        )
        cursor_cutoff, after = _job_event_cursor(cursor)
        if cursor_cutoff is not None and cursor_cutoff != cutoff:
            raise ValueError(
                'job_events cursor cutoff does not match this run; repeat the original --now'
            )
        for _ in range(self.policy.max_batches):
            outcome = self._job_event_batch(cutoff, now=now, dry_run=dry_run, cursor=after)
            result.batches += 1
            result.archived += outcome.archived
            result.cleared += outcome.cleared
            result.skipped += outcome.skipped
            result.deferred += outcome.deferred
            result.archive_ids.extend(outcome.archive_ids)
            after = outcome.cursor
            if not outcome.has_more:
                return result
        result.has_more = True
        result.next_cursor = {
            'cutoff': _cutoff_text(cutoff),
            'after': list(after) if after is not None else None,
        }
        return result

    def _job_event_batch(
        self,
        cutoff: datetime,
        *,
        now: datetime,
        dry_run: bool,
        cursor: tuple[str, int] | None,
    ) -> _BatchOutcome:
        prefilter = _prefilter_text(cutoff)
        terminal_placeholders = ', '.join('?' for _ in TERMINAL_JOB_STATUSES)
        where = (
            'e.occurred_at <= ? AND '
            f'j.status IN ({terminal_placeholders}) AND '
            'j.domain_reconciled = 1 AND '
            'e.event_id < ('
            '  SELECT MAX(latest.event_id) FROM business_job_events AS latest '
            '  WHERE latest.job_id = e.job_id'
            ')'
        )
        parameters: list[object] = [MAX_ARCHIVE_RECORD_BYTES, prefilter, *TERMINAL_JOB_STATUSES]
        if cursor is not None:
            where += ' AND (e.occurred_at, e.event_id) > (?, ?)'
            parameters.extend(cursor)
        parameters.append(self.policy.batch_size)
        outcome = _BatchOutcome(cursor=cursor)
        with self.repository._lock:
            if not dry_run:
                self.connection.execute('BEGIN IMMEDIATE')
            publication: ArchivePublication | None = None
            commit_attempted = False
            committed = False
            try:
                rows = self.connection.execute(
                    'SELECT e.event_id, e.job_id, e.event_type, e.status, e.stage, '
                    'e.progress, e.attempt, '
                    'CASE WHEN LENGTH(CAST(e.detail AS BLOB)) > ? THEN NULL '
                    'ELSE e.detail END AS detail, '
                    'COALESCE(LENGTH(CAST(e.detail AS BLOB)), 0) AS detail_bytes, '
                    'e.occurred_at '
                    'FROM business_job_events AS e '
                    'JOIN business_jobs AS j ON j.job_id = e.job_id '
                    f'WHERE {where} '
                    'ORDER BY e.occurred_at, e.event_id LIMIT ?',
                    parameters,
                )
                archive_id = uuid4().hex
                header = _json_bytes(_archive_header('job_events', cutoff, now, archive_id))
                budget = _ArchiveBudget(archive_id=archive_id, used=len(header) + 1)
                records: list[dict[str, Any]] = []
                event_ids: list[int] = []
                examined = 0
                stopped = False
                last_key: tuple[str, int] | None = cursor
                try:
                    for row in rows:
                        examined += 1
                        key = (str(row['occurred_at']), int(row['event_id']))
                        previous_key, last_key = last_key, key
                        occurred = parse_timestamp(row['occurred_at'])
                        if occurred is None or occurred > cutoff:
                            outcome.skipped += 1
                            continue
                        if int(row['detail_bytes']) > MAX_ARCHIVE_RECORD_BYTES:
                            # Never materialized: the oversized row stays and is
                            # reported instead of pinning the rest of the scan.
                            outcome.deferred += 1
                            continue
                        record = {
                            'event_id': int(row['event_id']),
                            'job_id': row['job_id'],
                            'event_type': row['event_type'],
                            'status': row['status'],
                            'stage': row['stage'],
                            'progress': int(row['progress']),
                            'attempt': int(row['attempt']),
                            'detail': row['detail'],
                            'occurred_at': row['occurred_at'],
                        }
                        line = _json_bytes({'record': record})
                        decision = budget.classify(line)
                        if decision == 'fit':
                            budget.take(line)
                            records.append(record)
                            event_ids.append(record['event_id'])
                        elif decision == 'defer':
                            outcome.deferred += 1
                        else:
                            last_key = previous_key
                            stopped = True
                            break
                finally:
                    rows.close()
                outcome.cursor = last_key
                outcome.has_more = stopped or examined >= self.policy.batch_size
                outcome.archived = outcome.cleared = len(records)
                if records and not dry_run:
                    publication = self._publish_archive(
                        'job_events', cutoff, records, now, archive_id=archive_id
                    )
                    self._insert_archive_record(publication)
                    outcome.archive_ids.append(publication.archive_id)
                    placeholders = ', '.join('?' for _ in event_ids)
                    self.connection.execute(
                        f'DELETE FROM business_job_events WHERE event_id IN ({placeholders}) '
                        'AND event_id < ('
                        '  SELECT MAX(latest.event_id) FROM business_job_events AS latest '
                        '  WHERE latest.job_id = business_job_events.job_id'
                        ') '
                        'AND EXISTS ('
                        '  SELECT 1 FROM business_jobs AS j '
                        '  WHERE j.job_id = business_job_events.job_id '
                        f'    AND j.status IN ({terminal_placeholders}) '
                        '    AND j.domain_reconciled = 1'
                        ')',
                        (*event_ids, *TERMINAL_JOB_STATUSES),
                    )
                    self._record_maintenance_audit(publication)
                if not dry_run:
                    commit_attempted = True
                    self.connection.commit()
                    committed = True
                return outcome
            except BaseException:
                if not dry_run and self.connection.in_transaction:
                    self.connection.rollback()
                if (
                    publication is not None
                    and not committed
                    and not commit_attempted
                    and not self.connection.in_transaction
                ):
                    _remove_publication(publication)
                raise

    # ------------------------------------------------------------------
    # Terminal jobs
    # ------------------------------------------------------------------

    def _run_terminal_jobs(
        self, now: datetime, *, dry_run: bool, cursor: object = None
    ) -> RetentionKindResult:
        cutoff = now - self.policy.job_retention
        result = RetentionKindResult(
            kind='terminal_jobs', cutoff=_cutoff_text(cutoff), dry_run=dry_run
        )
        cursor_cutoff, after = _terminal_job_cursor(cursor)
        if cursor_cutoff is not None and cursor_cutoff != cutoff:
            raise ValueError(
                'terminal_jobs cursor cutoff does not match this run; repeat the original --now'
            )
        for _ in range(self.policy.max_batches):
            outcome = self._terminal_job_batch(cutoff, now=now, dry_run=dry_run, cursor=after)
            result.batches += 1
            result.archived += outcome.archived
            result.cleared += outcome.cleared
            result.skipped += outcome.skipped
            result.deferred += outcome.deferred
            result.archive_ids.extend(outcome.archive_ids)
            after = outcome.cursor
            if not outcome.has_more:
                return result
        result.has_more = True
        result.next_cursor = {
            'cutoff': _cutoff_text(cutoff),
            'after': list(after) if after is not None else None,
        }
        return result

    def _generation_job_is_retained_owner(self, row: sqlite3.Row) -> bool:
        """Keep the newest generation job for a task that still owns samples.

        Sample return/regeneration re-derives ownership from that job's result
        and request identity, so archiving it while the task's samples remain
        would make the active domain record unverifiable. Superseded terminal
        generation jobs and task-less synthetic rows are still eligible.
        """

        if row['job_type'] != 'dataset_generation' or not isinstance(row['payload'], str):
            return False
        try:
            payload = json.loads(row['payload'])
        except (TypeError, ValueError):
            return False
        if not isinstance(payload, dict):
            return False
        task_id = payload.get('task_id')
        if not isinstance(task_id, str) or not task_id:
            return False
        protected = self.connection.execute(
            'SELECT 1 FROM dataset_tasks AS task '
            'WHERE task.task_id = ? '
            'AND EXISTS ('
            '  SELECT 1 FROM dataset_samples AS sample WHERE sample.task_id = task.task_id'
            ') '
            'AND ? = ('
            '  SELECT latest.job_id FROM business_jobs AS latest '
            '  WHERE latest.job_type = ? '
            '    AND CASE WHEN json_valid(latest.payload) THEN CASE WHEN '
            "      json_type(latest.payload, '$.task_id') = 'text' THEN "
            "      json_extract(latest.payload, '$.task_id') ELSE NULL END ELSE NULL END = ? "
            '  ORDER BY latest.created_at DESC, latest.job_id DESC LIMIT 1'
            ') LIMIT 1',
            (task_id, row['job_id'], row['job_type'], task_id),
        ).fetchone()
        return protected is not None

    def _terminal_job_batch(
        self,
        cutoff: datetime,
        *,
        now: datetime,
        dry_run: bool,
        cursor: tuple[str, str] | None,
    ) -> _BatchOutcome:
        prefilter = _prefilter_text(cutoff)
        terminal_placeholders = ', '.join('?' for _ in TERMINAL_JOB_STATUSES)
        where = (
            f'status IN ({terminal_placeholders}) AND domain_reconciled = 1 '
            'AND updated_at IS NOT NULL AND job_id IS NOT NULL AND updated_at <= ?'
        )
        parameters: list[object] = [*TERMINAL_JOB_STATUSES, prefilter]
        if cursor is not None:
            where += ' AND (updated_at, job_id) > (?, ?)'
            parameters.extend(cursor)
        parameters.append(self.policy.batch_size)
        outcome = _BatchOutcome(cursor=cursor)
        with self.repository._lock:
            if not dry_run:
                self.connection.execute('BEGIN IMMEDIATE')
            publication: ArchivePublication | None = None
            commit_attempted = False
            committed = False
            try:
                rows = self.connection.execute(
                    f'SELECT * FROM business_jobs WHERE {where} '
                    'ORDER BY updated_at, job_id LIMIT ?',
                    parameters,
                )
                archive_id = uuid4().hex
                header = _json_bytes(_archive_header('terminal_jobs', cutoff, now, archive_id))
                budget = _ArchiveBudget(archive_id=archive_id, used=len(header) + 1)
                records: list[dict[str, Any]] = []
                selected: list[tuple[str, str]] = []
                examined = 0
                stopped = False
                last_key: tuple[str, str] | None = cursor
                try:
                    for row in rows:
                        examined += 1
                        job_id = row['job_id']
                        updated_at = row['updated_at']
                        key = (str(updated_at), str(job_id))
                        previous_key, last_key = last_key, key
                        parsed_updated_at = parse_timestamp(updated_at)
                        if (
                            parsed_updated_at is None
                            or parsed_updated_at > cutoff
                            or not isinstance(job_id, str)
                            or not job_id
                        ):
                            outcome.skipped += 1
                            continue
                        if self._generation_job_is_retained_owner(row):
                            outcome.skipped += 1
                            continue
                        event_rows = self.connection.execute(
                            'SELECT event_id, job_id, event_type, status, stage, progress, '
                            'attempt, detail, occurred_at FROM business_job_events '
                            'WHERE job_id = ? ORDER BY event_id',
                            (job_id,),
                        ).fetchall()
                        alias_rows = self.connection.execute(
                            'SELECT idempotency_key, actor_subject, job_type, job_id, '
                            'created_at FROM business_job_idempotency_aliases '
                            'WHERE job_id = ? '
                            'ORDER BY actor_subject, job_type, idempotency_key',
                            (job_id,),
                        ).fetchall()
                        record = {
                            'job': dict(row),
                            'events': [dict(event) for event in event_rows],
                            'idempotency_aliases': [dict(alias) for alias in alias_rows],
                        }
                        line = _json_bytes({'record': record})
                        decision = budget.classify(line)
                        if decision == 'fit':
                            budget.take(line)
                            records.append(record)
                            selected.append((job_id, str(updated_at)))
                        elif decision == 'defer':
                            outcome.deferred += 1
                        else:
                            last_key = previous_key
                            stopped = True
                            break
                finally:
                    rows.close()
                outcome.cursor = last_key
                outcome.has_more = stopped or examined >= self.policy.batch_size
                outcome.archived = outcome.cleared = len(records)
                if records and not dry_run:
                    publication = self._publish_archive(
                        'terminal_jobs', cutoff, records, now, archive_id=archive_id
                    )
                    self._insert_archive_record(publication)
                    outcome.archive_ids.append(publication.archive_id)
                    for job_id, updated_at in selected:
                        self.connection.execute(
                            'DELETE FROM business_job_events WHERE job_id = ?',
                            (job_id,),
                        )
                        self.connection.execute(
                            'DELETE FROM business_job_idempotency_aliases WHERE job_id = ?',
                            (job_id,),
                        )
                        deleted = self.connection.execute(
                            'DELETE FROM business_jobs '
                            f'WHERE job_id = ? AND updated_at = ? '
                            f'AND status IN ({terminal_placeholders}) AND domain_reconciled = 1',
                            (job_id, updated_at, *TERMINAL_JOB_STATUSES),
                        )
                        if deleted.rowcount != 1:
                            raise RuntimeError(
                                f'terminal job {job_id} changed before retention clear'
                            )
                    self._record_maintenance_audit(publication)
                if not dry_run:
                    commit_attempted = True
                    self.connection.commit()
                    committed = True
                return outcome
            except BaseException:
                if not dry_run and self.connection.in_transaction:
                    self.connection.rollback()
                if (
                    publication is not None
                    and not committed
                    and not commit_attempted
                    and not self.connection.in_transaction
                ):
                    _remove_publication(publication)
                raise

    # ------------------------------------------------------------------
    # Export manifests
    # ------------------------------------------------------------------

    def _run_export_manifests(
        self, now: datetime, *, dry_run: bool, cursor: object = None
    ) -> RetentionKindResult:
        cutoff = now - self.policy.export_manifest_retention
        result = RetentionKindResult(
            kind='export_manifests', cutoff=_cutoff_text(cutoff), dry_run=dry_run
        )
        cursor_cutoff, after = _export_manifest_cursor(cursor)
        if cursor_cutoff is not None and cursor_cutoff != cutoff:
            raise ValueError(
                'export_manifests cursor cutoff does not match this run; repeat the original --now'
            )
        for _ in range(self.policy.max_batches):
            outcome = self._export_manifest_batch(cutoff, now=now, dry_run=dry_run, cursor=after)
            result.batches += 1
            result.archived += outcome.archived
            result.cleared += outcome.cleared
            result.skipped += outcome.skipped
            result.deferred += outcome.deferred
            result.archive_ids.extend(outcome.archive_ids)
            after = outcome.cursor
            if not outcome.has_more:
                return result
        result.has_more = True
        result.next_cursor = {
            'cutoff': _cutoff_text(cutoff),
            'after': list(after) if after is not None else None,
        }
        return result

    def _export_manifest_batch(
        self,
        cutoff: datetime,
        *,
        now: datetime,
        dry_run: bool,
        cursor: tuple[str, str] | None,
    ) -> _BatchOutcome:
        prefilter = _prefilter_text(cutoff)
        where = 'archived_at IS NOT NULL AND archived_at <= ? AND LENGTH(content) = 0'
        parameters: list[object] = [MAX_ARCHIVE_RECORD_BYTES, prefilter]
        if cursor is not None:
            where += ' AND (archived_at, export_id) > (?, ?)'
            parameters.extend(cursor)
        parameters.append(self.policy.batch_size)
        outcome = _BatchOutcome(cursor=cursor)
        with self.repository._lock:
            if not dry_run:
                self.connection.execute('BEGIN IMMEDIATE')
            publication: ArchivePublication | None = None
            commit_attempted = False
            committed = False
            try:
                rows = self.connection.execute(
                    'SELECT export_id, created_at, '
                    'CASE WHEN LENGTH(CAST(payload AS BLOB)) > ? THEN NULL '
                    'ELSE payload END AS payload, '
                    'LENGTH(CAST(payload AS BLOB)) AS payload_bytes, '
                    'archived_at '
                    'FROM dataset_exports '
                    f'WHERE {where} '
                    'ORDER BY archived_at, export_id LIMIT ?',
                    parameters,
                )
                archive_id = uuid4().hex
                header = _json_bytes(_archive_header('export_manifests', cutoff, now, archive_id))
                budget = _ArchiveBudget(archive_id=archive_id, used=len(header) + 1)
                records: list[dict[str, Any]] = []
                selected: list[tuple[sqlite3.Row, DatasetExportManifest]] = []
                examined = 0
                stopped = False
                last_key: tuple[str, str] | None = cursor
                try:
                    for row in rows:
                        examined += 1
                        key = (str(row['archived_at']), str(row['export_id']))
                        previous_key, last_key = last_key, key
                        archived_at = parse_timestamp(row['archived_at'])
                        if archived_at is None or archived_at > cutoff:
                            outcome.skipped += 1
                            continue
                        if int(row['payload_bytes']) > MAX_ARCHIVE_RECORD_BYTES:
                            # Never materialized: the oversized row stays and is
                            # reported instead of pinning the rest of the scan.
                            outcome.deferred += 1
                            continue
                        try:
                            manifest = DatasetExportManifest.model_validate_json(row['payload'])
                        except ValueError:
                            outcome.skipped += 1
                            continue
                        if manifest.revoked_at is None and manifest.expires_at > now:
                            # Inconsistent live row: never clear what a lifecycle may use.
                            outcome.skipped += 1
                            continue
                        tombstone = self.connection.execute(
                            'SELECT 1 FROM dataset_export_manifest_tombstones '
                            'WHERE export_id = ? LIMIT 1',
                            (str(row['export_id']),),
                        ).fetchone()
                        if tombstone is not None:
                            outcome.skipped += 1
                            continue
                        record = {
                            'export_id': str(row['export_id']),
                            'created_at': row['created_at'],
                            'payload': row['payload'],
                            'archived_at': row['archived_at'],
                            # Only already-purged rows are selected, so the
                            # source BLOB is empty and never loaded here.
                            'content_base64': '',
                        }
                        line = _json_bytes({'record': record})
                        decision = budget.classify(line)
                        if decision == 'fit':
                            budget.take(line)
                            records.append(record)
                            selected.append((row, manifest))
                        elif decision == 'defer':
                            outcome.deferred += 1
                        else:
                            last_key = previous_key
                            stopped = True
                            break
                finally:
                    rows.close()
                outcome.cursor = last_key
                outcome.has_more = stopped or examined >= self.policy.batch_size
                outcome.archived = outcome.cleared = len(records)
                if records and not dry_run:
                    publication = self._publish_archive(
                        'export_manifests', cutoff, records, now, archive_id=archive_id
                    )
                    self._insert_archive_record(publication)
                    outcome.archive_ids.append(publication.archive_id)
                    for row, manifest in selected:
                        self.connection.execute(
                            'INSERT INTO dataset_export_manifest_tombstones '
                            '(export_id, request_sha256, created_at, expires_at, '
                            'archived_at, revoked_at, revoked_by, revocation_reason, '
                            'archive_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                            (
                                str(row['export_id']),
                                _export_request_sha256(manifest),
                                manifest.created_at.isoformat(),
                                manifest.expires_at.isoformat(),
                                str(row['archived_at']),
                                manifest.revoked_at.isoformat()
                                if manifest.revoked_at is not None
                                else None,
                                manifest.revoked_by,
                                manifest.revocation_reason,
                                publication.archive_id,
                            ),
                        )
                        self.connection.execute(
                            'DELETE FROM dataset_exports '
                            'WHERE export_id = ? AND archived_at = ? AND payload = ?',
                            (str(row['export_id']), row['archived_at'], row['payload']),
                        )
                    self._record_maintenance_audit(publication)
                if not dry_run:
                    commit_attempted = True
                    self.connection.commit()
                    committed = True
                return outcome
            except BaseException:
                if not dry_run and self.connection.in_transaction:
                    self.connection.rollback()
                if (
                    publication is not None
                    and not committed
                    and not commit_attempted
                    and not self.connection.in_transaction
                ):
                    _remove_publication(publication)
                raise

    # ------------------------------------------------------------------
    # Archive files and metadata
    # ------------------------------------------------------------------

    def _publish_archive(
        self,
        kind: str,
        cutoff: datetime,
        records: Iterable[dict[str, Any]],
        now: datetime,
        *,
        archive_id: str | None = None,
    ) -> ArchivePublication:
        archive_id = archive_id or uuid4().hex
        created_at = now.isoformat()
        stamp = created_at.replace(':', '').replace('-', '').replace('+', 'Z').replace('.', '')
        data_path = self.archive_dir / f'{kind}-{stamp}-{archive_id}.jsonl'
        manifest_path = _archive_manifest_path(data_path)
        data_partial = data_path.with_name(f'{data_path.name}.partial')
        manifest_partial = manifest_path.with_name(f'{manifest_path.name}.partial')
        header = _archive_header(kind, cutoff, now, archive_id)
        try:
            # The directory chain is durable before anything inside it can be
            # committed: a crash must not lose the entries linking it.
            _ensure_directory(self.archive_dir)
            hasher = hashlib.sha256()
            row_count = 0
            total_bytes = 0
            with self._open_exclusive(data_partial) as handle:
                header_line = _json_bytes(header)
                if len(header_line) > MAX_ARCHIVE_RECORD_BYTES:
                    raise ValueError('retention archive header exceeds the size bound')
                hasher.update(header_line)
                hasher.update(b'\n')
                handle.write(header_line)
                handle.write(b'\n')
                total_bytes = len(header_line) + 1
                for record in records:
                    line = _json_bytes({'record': record})
                    if len(line) > MAX_ARCHIVE_RECORD_BYTES:
                        raise ValueError('retention archive record exceeds the size bound')
                    total_bytes += len(line) + 1
                    if total_bytes > MAX_ARCHIVE_BYTES:
                        raise ValueError('retention archive exceeds the size bound')
                    row_count += 1
                    if row_count > MAX_ARCHIVE_ROWS:
                        raise ValueError('retention archive exceeds the row bound')
                    hasher.update(line)
                    hasher.update(b'\n')
                    handle.write(line)
                    handle.write(b'\n')
                handle.flush()
                os.fsync(handle.fileno())
            manifest = {
                **header,
                'row_count': row_count,
                'data_file': data_path.name,
                'data_sha256': hasher.hexdigest(),
            }
            # The data file becomes visible before its sidecar; both renames are
            # flushed to the directory before anything is considered durable.
            os.replace(data_partial, data_path)
            _write_atomic(manifest_path, _json_bytes(manifest))
            # Bind the actual on-disk sidecar and data, not the in-memory copy.
            stored_manifest = self._read_archive_manifest(data_path)
            if stored_manifest != manifest:
                raise ValueError(f'retention archive manifest read-back mismatch: {data_path}')
            self._verify_archive_file(data_path, stored_manifest)
        except BaseException:
            for path in (data_partial, manifest_partial, data_path, manifest_path):
                path.unlink(missing_ok=True)
            raise
        return ArchivePublication(
            archive_id=archive_id,
            kind=kind,
            cutoff=_cutoff_text(cutoff),
            created_at=created_at,
            path=data_path,
            sha256=manifest['data_sha256'],
            row_count=row_count,
        )

    def _open_exclusive(self, path: Path) -> Any:
        """Create a staging file exclusively with owner-only permissions."""

        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        return os.fdopen(descriptor, 'wb')

    def _read_archive_manifest(self, data_path: Path) -> dict[str, Any]:
        manifest_path = _archive_manifest_path(data_path)
        try:
            with open(manifest_path, 'rb') as handle:
                raw = handle.read(MAX_ARCHIVE_MANIFEST_BYTES + 1)
        except OSError as error:
            raise ValueError(f'retention archive manifest is unreadable: {data_path}') from error
        if len(raw) > MAX_ARCHIVE_MANIFEST_BYTES:
            raise ValueError(f'retention archive manifest exceeds the size bound: {data_path}')
        try:
            manifest = json.loads(raw)
        except ValueError as error:
            raise ValueError(f'retention archive manifest is malformed: {data_path}') from error
        if not isinstance(manifest, dict):
            raise ValueError(f'retention archive manifest is malformed: {data_path}')
        return manifest

    def _iter_archive_records(
        self, data_path: Path, manifest: dict[str, Any]
    ) -> Iterator[dict[str, Any]]:
        """Stream one verified archive, bounding each line and total bytes."""

        expected_rows = manifest.get('row_count')
        if (
            not isinstance(expected_rows, int)
            or isinstance(expected_rows, bool)
            or not 0 <= expected_rows <= MAX_ARCHIVE_ROWS
        ):
            raise ValueError(f'retention archive row count is out of bounds: {data_path}')
        if manifest.get('data_file') != data_path.name:
            raise ValueError(f'retention archive data file mismatch: {data_path}')
        digest = hashlib.sha256()
        total_bytes = 0
        rows = 0
        header_seen = False
        last_audit_event_id: int | None = None
        last_audit_event_hash: str | None = None
        with open(data_path, 'rb') as handle:
            while True:
                line = handle.readline(MAX_ARCHIVE_RECORD_BYTES + 2)
                if not line:
                    break
                total_bytes += len(line)
                if total_bytes > MAX_ARCHIVE_BYTES:
                    raise ValueError(f'retention archive exceeds the size bound: {data_path}')
                if len(line) > MAX_ARCHIVE_RECORD_BYTES + 1 or not line.endswith(b'\n'):
                    raise ValueError(
                        f'retention archive record exceeds the size bound: {data_path}'
                    )
                digest.update(line)
                payload = line[:-1]
                try:
                    entry = json.loads(payload)
                except ValueError as error:
                    raise ValueError(f'malformed retention archive entry: {data_path}') from error
                if not header_seen:
                    if (
                        not isinstance(entry, dict)
                        or entry.get('format') != RETENTION_ARCHIVE_FORMAT
                        or entry.get('archive_id') != manifest.get('archive_id')
                        or entry.get('kind') != manifest.get('kind')
                        or entry.get('cutoff') != manifest.get('cutoff')
                        or entry.get('created_at') != manifest.get('created_at')
                    ):
                        raise ValueError(f'retention archive header mismatch: {data_path}')
                    header_seen = True
                    continue
                record = entry.get('record') if isinstance(entry, dict) else None
                if not isinstance(record, dict):
                    raise ValueError(f'malformed retention archive record: {data_path}')
                if manifest.get('kind') == 'audit_events':
                    record_issues = audit_record_errors(record)
                    if record_issues:
                        raise ValueError(
                            f'retention archive audit record failed integrity validation: '
                            f'{data_path}'
                        )
                    event_id = int(record['event_id'])
                    if last_audit_event_id is not None:
                        if event_id <= last_audit_event_id:
                            raise ValueError(
                                f'retention archive audit record ordering is invalid: {data_path}'
                            )
                        if (
                            event_id == last_audit_event_id + 1
                            and record['previous_hash'] != last_audit_event_hash
                        ):
                            raise ValueError(
                                f'retention archive audit chain link is invalid: {data_path}'
                            )
                    last_audit_event_id = event_id
                    last_audit_event_hash = str(record['event_hash'])
                rows += 1
                if rows > expected_rows:
                    raise ValueError(f'retention archive row count mismatch: {data_path}')
                yield record
        if not header_seen:
            raise ValueError(f'retention archive is empty: {data_path}')
        if digest.hexdigest() != manifest.get('data_sha256'):
            raise ValueError(f'retention archive checksum mismatch: {data_path}')
        if rows != expected_rows:
            raise ValueError(f'retention archive row count mismatch: {data_path}')

    def _verify_archive_file(self, data_path: Path, manifest: dict[str, Any]) -> int:
        return sum(1 for _ in self._iter_archive_records(data_path, manifest))

    def _iter_archive_row(self, row: sqlite3.Row) -> Iterator[dict[str, Any]]:
        data_path = Path(str(row['path']))
        manifest = self._read_archive_manifest(data_path)
        if (
            manifest.get('archive_id') != row['archive_id']
            or manifest.get('kind') != row['kind']
            or manifest.get('data_sha256') != row['sha256']
            or manifest.get('row_count') != row['row_count']
        ):
            raise ValueError(f'retention archive manifest does not match its record: {data_path}')
        yield from self._iter_archive_records(data_path, manifest)

    def _insert_archive_record(self, publication: ArchivePublication) -> None:
        self.connection.execute(
            'INSERT INTO business_retention_archives '
            '(archive_id, kind, cutoff, path, sha256, row_count, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?)',
            (
                publication.archive_id,
                publication.kind,
                publication.cutoff,
                str(publication.path),
                publication.sha256,
                publication.row_count,
                publication.created_at,
            ),
        )

    def _record_maintenance_audit(self, publication: ArchivePublication) -> None:
        self.repository.record_audit(
            actor='system',
            action='business_retention_archived',
            object_ref=publication.archive_id,
            method='SYSTEM',
            status_code=200,
            commit=False,
            details={
                'kind': publication.kind,
                'cutoff': publication.cutoff,
                'row_count': publication.row_count,
                'archive_sha256': publication.sha256,
            },
        )

    # ------------------------------------------------------------------
    # Restore helpers
    # ------------------------------------------------------------------

    def _restore_terminal_job(self, record: dict[str, Any], result: RestoreResult) -> None:
        job = record.get('job')
        if not isinstance(job, dict):
            raise ValueError('terminal job archive record is missing its job row')
        job_id = job.get('job_id')
        if not isinstance(job_id, str) or not job_id:
            raise ValueError('terminal job archive record has an invalid job_id')
        existing = self.connection.execute(
            'SELECT * FROM business_jobs WHERE job_id = ?', (job_id,)
        ).fetchone()
        if existing is not None:
            if dict(existing) != job:
                raise ValueError(f'terminal job {job_id} exists with different content')
            result.skipped_existing += 1
        else:
            table_columns = {
                row['name']
                for row in self.connection.execute('PRAGMA table_info(business_jobs)').fetchall()
            }
            columns = [column for column in job if column in table_columns]
            if not columns:
                raise ValueError('terminal job archive record has no restorable columns')
            placeholders = ', '.join('?' for _ in columns)
            try:
                self.connection.execute(
                    f'INSERT INTO business_jobs ({", ".join(columns)}) VALUES ({placeholders})',
                    tuple(job[column] for column in columns),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError(
                    f'terminal job {job_id} conflicts with an existing unique key'
                ) from error
            result.restored += 1

        events = record.get('events', [])
        if not isinstance(events, list):
            raise ValueError('terminal job archive record has invalid events')
        for event in events:
            if not isinstance(event, dict) or event.get('job_id') != job_id:
                raise ValueError('terminal job archive event does not match its job')
            event_id = event.get('event_id')
            existing_event = self.connection.execute(
                'SELECT * FROM business_job_events WHERE event_id = ?', (event_id,)
            ).fetchone()
            if existing_event is not None:
                if dict(existing_event) != event:
                    raise ValueError(f'job event {event_id} exists with different content')
                continue
            self.connection.execute(
                'INSERT INTO business_job_events '
                '(event_id, job_id, event_type, status, stage, progress, attempt, detail, '
                'occurred_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    int(event['event_id']),
                    job_id,
                    event['event_type'],
                    event['status'],
                    event['stage'],
                    int(event['progress']),
                    int(event['attempt']),
                    event['detail'],
                    event['occurred_at'],
                ),
            )

        aliases = record.get('idempotency_aliases', [])
        if not isinstance(aliases, list):
            raise ValueError('terminal job archive record has invalid idempotency aliases')
        for alias in aliases:
            if not isinstance(alias, dict) or alias.get('job_id') != job_id:
                raise ValueError('terminal job archive alias does not match its job')
            key = alias.get('idempotency_key')
            if not isinstance(key, str) or not key:
                raise ValueError('terminal job archive alias has an invalid key')
            actor_subject = alias.get('actor_subject', job.get('actor_subject'))
            job_type = alias.get('job_type', job.get('job_type'))
            if actor_subject is not None and not isinstance(actor_subject, str):
                raise ValueError('terminal job archive alias has an invalid actor_subject')
            if not isinstance(job_type, str) or not job_type:
                raise ValueError('terminal job archive alias has an invalid job_type')
            existing_alias = self.connection.execute(
                'SELECT * FROM business_job_idempotency_aliases '
                'WHERE idempotency_key = ? AND job_type = ? AND actor_subject IS ?',
                (key, job_type, actor_subject),
            ).fetchone()
            if existing_alias is not None:
                if existing_alias['job_id'] != job_id:
                    raise ValueError(
                        f'idempotency alias {key} is bound to a different terminal job'
                    )
                continue
            try:
                self.connection.execute(
                    'INSERT INTO business_job_idempotency_aliases '
                    '(idempotency_key, actor_subject, job_type, job_id, created_at) '
                    'VALUES (?, ?, ?, ?, ?)',
                    (key, actor_subject, job_type, job_id, alias['created_at']),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError(
                    f'idempotency alias {key} conflicts with an existing binding'
                ) from error

    def _restore_job_event(self, record: dict[str, Any], result: RestoreResult) -> None:
        job_id = str(record['job_id'])
        parent = self.connection.execute(
            'SELECT 1 FROM business_jobs WHERE job_id = ?', (job_id,)
        ).fetchone()
        if parent is None:
            result.skipped_missing_parent += 1
            return
        existing = self.connection.execute(
            'SELECT * FROM business_job_events WHERE event_id = ?',
            (int(record['event_id']),),
        ).fetchone()
        if existing is not None:
            if dict(existing) != record:
                raise ValueError(f'job event {record["event_id"]} exists with different content')
            result.skipped_existing += 1
            return
        self.connection.execute(
            'INSERT INTO business_job_events '
            '(event_id, job_id, event_type, status, stage, progress, attempt, detail, '
            'occurred_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                int(record['event_id']),
                job_id,
                record['event_type'],
                record['status'],
                record['stage'],
                int(record['progress']),
                int(record['attempt']),
                record['detail'],
                record['occurred_at'],
            ),
        )
        result.restored += 1

    def _restore_export_manifest(
        self, record: dict[str, Any], result: RestoreResult, *, archive_id: str
    ) -> None:
        export_id = str(record['export_id'])
        content = base64.b64decode(str(record.get('content_base64') or ''))
        existing = self.connection.execute(
            'SELECT * FROM dataset_exports WHERE export_id = ?', (export_id,)
        ).fetchone()
        if existing is not None:
            if bytes(existing['content']) != content:
                raise ValueError(f'export {export_id} exists with different content')
            if existing['payload'] != record['payload']:
                existing_manifest = DatasetExportManifest.model_validate_json(existing['payload'])
                archived_manifest = DatasetExportManifest.model_validate_json(record['payload'])
                # A previous restore may have merged newer revocation from the
                # tombstone: the same request with revocation preserved is an
                # idempotent repeat, not a conflict.
                same_request = _export_request_sha256(existing_manifest) == _export_request_sha256(
                    archived_manifest
                )
                keeps_revocation = (
                    archived_manifest.revoked_at is None or existing_manifest.revoked_at is not None
                )
                if not (same_request and keeps_revocation and existing['archived_at'] is not None):
                    raise ValueError(f'export {export_id} exists with different content')
            result.skipped_existing += 1
            return
        manifest = DatasetExportManifest.model_validate_json(record['payload'])
        archived_at = record.get('archived_at')
        if archived_at is None:
            # A restored manifest stays archived: history is readable but the
            # export is never downloadable again.
            raise ValueError(f'export {export_id} archive record is not archived')
        tombstone = self.connection.execute(
            'SELECT * FROM dataset_export_manifest_tombstones WHERE export_id = ?',
            (export_id,),
        ).fetchone()
        payload = record['payload']
        if tombstone is not None:
            if tombstone['request_sha256'] != _export_request_sha256(manifest):
                raise ValueError(f'export {export_id} tombstone does not match the archive')
            if tombstone['archive_id'] != archive_id:
                raise ValueError(f'export {export_id} was purged by a newer retention archive')
            tombstone_archived_at = parse_timestamp(tombstone['archived_at'])
            record_archived_at = parse_timestamp(archived_at)
            if tombstone_archived_at is not None and (
                record_archived_at is None or tombstone_archived_at > record_archived_at
            ):
                archived_at = tombstone_archived_at.isoformat()
            tombstone_revoked_at = parse_timestamp(tombstone['revoked_at'])
            manifest_revoked_at = (
                _as_utc(manifest.revoked_at) if manifest.revoked_at is not None else None
            )
            if tombstone_revoked_at is not None and (
                manifest_revoked_at is None or tombstone_revoked_at > manifest_revoked_at
            ):
                manifest = manifest.model_copy(
                    update={
                        'revoked_at': tombstone_revoked_at,
                        'revoked_by': tombstone['revoked_by'],
                        'revocation_reason': tombstone['revocation_reason'],
                    }
                )
                payload = manifest.model_dump_json()
        self.connection.execute(
            'INSERT INTO dataset_exports (export_id, created_at, payload, content, archived_at) '
            'VALUES (?, ?, ?, ?, ?)',
            (export_id, record['created_at'], payload, content, archived_at),
        )
        if tombstone is not None:
            self.connection.execute(
                'DELETE FROM dataset_export_manifest_tombstones '
                'WHERE archive_id = ? AND export_id = ?',
                (archive_id, export_id),
            )
        result.restored += 1


def _session_is_retirable(row: sqlite3.Row, cutoff: datetime) -> bool:
    expires_at = parse_timestamp(row['expires_at'])
    revoked_at = parse_timestamp(row['revoked_at']) if row['revoked_at'] else None
    return (expires_at is not None and expires_at <= cutoff) or (
        revoked_at is not None and revoked_at <= cutoff
    )


def policy_from_settings(settings: Any) -> RetentionPolicy:
    """Read retention windows from settings, keeping the documented defaults."""

    def _days(name: str, default: timedelta) -> timedelta:
        value = getattr(settings, name, None)
        return timedelta(days=int(value)) if value else default

    return RetentionPolicy(
        session_retention=_days('business_session_retention_days', DEFAULT_SESSION_RETENTION),
        job_event_retention=_days('business_job_event_retention_days', DEFAULT_JOB_EVENT_RETENTION),
        export_manifest_retention=_days(
            'business_export_manifest_retention_days', DEFAULT_EXPORT_MANIFEST_RETENTION
        ),
        batch_size=int(getattr(settings, 'business_retention_batch_size', DEFAULT_BATCH_SIZE)),
        max_batches=int(getattr(settings, 'business_retention_max_batches', DEFAULT_MAX_BATCHES)),
        job_retention=_days('business_job_retention_days', DEFAULT_JOB_RETENTION),
    )


def _parse_now(value: str | None) -> datetime | None:
    if value is None:
        return None
    parsed = parse_timestamp(value)
    if parsed is None:
        raise ValueError(f'invalid --now value: {value}')
    return parsed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m graph_service.business.retention',
        description=(
            'Bounded retention, verified archival and restore for business sessions, '
            'job events, terminal jobs and export manifests. Audit events are never '
            'deleted; archive-audit only copies verified records, and verify-audit / '
            'export-audit / checkpoint-audit check tamper evidence and anchors.'
        ),
    )
    location = argparse.ArgumentParser(add_help=False)
    location.add_argument('--database', help='business SQLite database path')
    location.add_argument('--archive-dir', help='directory for verified archive files')
    common = argparse.ArgumentParser(add_help=False, parents=[location])
    common.add_argument('--now', help='fixed ISO-8601 run time (default: current time)')
    common.add_argument('--batch-size', type=int, help='rows per batch')
    common.add_argument('--max-batches', type=int, help='maximum batches per kind')
    common.add_argument(
        '--cursor',
        help=(
            'JSON continuation cursors from a previous bounded report, keyed by kind; '
            'only valid with the same --now and retention settings'
        ),
    )
    common.add_argument('--json', action='store_true', help='print machine-readable output')

    subcommands = parser.add_subparsers(dest='command', required=True)
    plan = subcommands.add_parser(
        'plan', parents=[common], help='report eligible rows without writing or deleting'
    )
    plan.add_argument('--kind', action='append', choices=(*RETENTION_KINDS, 'all'), default=None)
    run = subcommands.add_parser(
        'run', parents=[common], help='archive and clear eligible rows in bounded batches'
    )
    run.add_argument('--kind', action='append', choices=(*RETENTION_KINDS, 'all'), default=None)
    archive_audit = subcommands.add_parser(
        'archive-audit',
        parents=[common],
        help='copy a bounded audit prefix to a verified file without clearing it',
    )
    archive_audit.add_argument('--limit', type=int, default=DEFAULT_AUDIT_ARCHIVE_LIMIT)
    archive_audit.add_argument(
        '--after-event-id', type=int, default=None, help='continue after this audit event id'
    )
    read = subcommands.add_parser('read', parents=[location], help='print one verified archive')
    read.add_argument('--archive-id', required=True)
    restore = subcommands.add_parser(
        'restore', parents=[location], help='restore one verified archive'
    )
    restore.add_argument('--archive-id', required=True)
    verify_audit = subcommands.add_parser(
        'verify-audit',
        parents=[location],
        help='verify the audit hash chain, append-only triggers and optional checkpoint',
    )
    verify_audit.add_argument('--checkpoint', help='audit checkpoint file to verify against')
    verify_audit.add_argument('--json', action='store_true', help='print machine-readable output')
    export_audit = subcommands.add_parser(
        'export-audit',
        parents=[location],
        help='export a verified, self-contained audit chain file',
    )
    export_audit.add_argument('--output', required=True, help='output audit export file')
    export_audit.add_argument('--checkpoint', help='audit checkpoint file to verify against')
    export_audit.add_argument('--json', action='store_true', help='print machine-readable output')
    checkpoint_audit = subcommands.add_parser(
        'checkpoint-audit',
        parents=[location],
        help='write a verified audit chain checkpoint file',
    )
    checkpoint_audit.add_argument('--output', required=True, help='output checkpoint file')
    checkpoint_audit.add_argument('--json', action='store_true', help='print machine-readable output')
    verify_audit_export = subcommands.add_parser(
        'verify-audit-export',
        parents=[location],
        help='verify an exported audit file without opening a database',
    )
    verify_audit_export.add_argument('--input', required=True, help='audit export file to verify')
    verify_audit_export.add_argument('--checkpoint', help='audit checkpoint file to verify against')
    verify_audit_export.add_argument(
        '--json', action='store_true', help='print machine-readable output'
    )
    return parser


def _kinds_from_args(values: list[str] | None) -> tuple[str, ...]:
    if not values or 'all' in values:
        return RETENTION_KINDS
    return tuple(dict.fromkeys(values))


def _cursors_from_args(parser: argparse.ArgumentParser, raw: str | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        parsed = json.loads(raw)
    except ValueError as error:
        parser.error(f'invalid --cursor JSON: {error}')
    if not isinstance(parsed, dict):
        parser.error('--cursor must be a JSON object keyed by retention kind')
    unknown = set(parsed) - set(RETENTION_KINDS)
    if unknown:
        parser.error(f'unknown kinds in --cursor: {sorted(unknown)}')
    return parsed


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == 'verify-audit-export':
        try:
            report = verify_audit_export_file(
                str(args.input), checkpoint=getattr(args, 'checkpoint', None)
            )
        except FileNotFoundError as error:
            parser.error(str(error))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report['valid'] else 1
    settings = None
    database_path = getattr(args, 'database', None)
    audit_command = args.command in {'verify-audit', 'export-audit', 'checkpoint-audit'}
    if not audit_command or not database_path:
        from graph_service.config import get_settings

        settings = get_settings()
        database_path = database_path or getattr(settings, 'business_database_path', 'business.db')
    if args.command == 'verify-audit':
        try:
            report = verify_audit_database(
                str(database_path), checkpoint=getattr(args, 'checkpoint', None)
            )
        except FileNotFoundError as error:
            parser.error(str(error))
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report['valid'] else 1
    if args.command in {'export-audit', 'checkpoint-audit'}:
        try:
            if args.command == 'export-audit':
                report = export_audit_database(
                    str(database_path),
                    str(args.output),
                    checkpoint=getattr(args, 'checkpoint', None),
                )
                print(json.dumps(report, indent=2, sort_keys=True))
                return 0 if report['valid'] else 1
            checkpoint = write_audit_checkpoint(str(database_path), str(args.output))
            print(json.dumps(checkpoint, indent=2, sort_keys=True))
            return 0
        except FileNotFoundError as error:
            parser.error(str(error))
        except AuditChainVerificationError as error:
            print(json.dumps(error.report, indent=2, sort_keys=True))
            return 1
        except (OSError, ValueError) as error:
            parser.error(str(error))
    assert settings is not None
    archive_dir = args.archive_dir or getattr(settings, 'business_retention_archive_path', None)
    if not archive_dir:
        archive_dir = str(Path(database_path).parent / DEFAULT_ARCHIVE_DIRNAME)
    policy = policy_from_settings(settings)
    if getattr(args, 'batch_size', None) or getattr(args, 'max_batches', None):
        policy = RetentionPolicy(
            session_retention=policy.session_retention,
            job_event_retention=policy.job_event_retention,
            export_manifest_retention=policy.export_manifest_retention,
            batch_size=getattr(args, 'batch_size', None) or policy.batch_size,
            max_batches=getattr(args, 'max_batches', None) or policy.max_batches,
            job_retention=policy.job_retention,
        )
    repository = None
    if args.command in {'plan', 'read'}:
        try:
            repository = BusinessRepository(database_path, read_only=True)
        except FileNotFoundError as error:
            parser.error(str(error))
    else:
        repository = BusinessRepository(database_path)
    assert repository is not None
    try:
        retention = BusinessRetention(repository, archive_dir=archive_dir, policy=policy)
        if args.command in {'plan', 'run'}:
            cursors = _cursors_from_args(parser, getattr(args, 'cursor', None))
            try:
                report = retention.run(
                    now=_parse_now(getattr(args, 'now', None)),
                    kinds=_kinds_from_args(getattr(args, 'kind', None)),
                    dry_run=args.command == 'plan',
                    cursors=cursors,
                )
            except ValueError as error:
                parser.error(str(error))
            print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        elif args.command == 'archive-audit':
            result = retention.archive_audit_events(
                before=_parse_now(getattr(args, 'now', None)),
                limit=int(getattr(args, 'limit', DEFAULT_AUDIT_ARCHIVE_LIMIT)),
                after_event_id=getattr(args, 'after_event_id', None),
            )
            print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
        elif args.command == 'read':
            records = retention.read_archive(str(args.archive_id))
            print(json.dumps(records, indent=2, sort_keys=True))
        elif args.command == 'restore':
            restored = retention.restore(str(args.archive_id))
            print(json.dumps(restored.as_dict(), indent=2, sort_keys=True))
    finally:
        repository.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
