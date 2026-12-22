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
  always kept so terminal readback still shows the final state. Job rows,
  payloads, results and idempotency aliases are never touched.
* Export manifests: only already archived manifests (payload bytes already
  purged) at or before the cutoff are archived. Active exports are never
  selected. A compact replay tombstone keeps the export id, the request
  identity hash and the revocation state, so stable export-id replay,
  equivalent-request lookup and revoked replay blocking keep their existing
  answers. The full manifest stays in the verified archive file for restore.
* Audit events: never deleted. ``audit_events`` is an append-only hash chain
  protected by triggers, and removing an event would break chain verification
  and authorization history. The table gets time and (action, object) indexes,
  and :meth:`BusinessRetention.archive_audit_events` copies a bounded prefix to
  a verified file for inspection or off-site backup without clearing it.
  Backing up the whole SQLite database remains the supported retention path for
  the chain.

Publication and rollback
------------------------
Archive files are written to ``<name>.partial``, flushed, fsynced and renamed
into place. A sidecar manifest records the SHA-256 and row count, and the
published file is read back and verified before any row is cleared. Clearing
happens in one ``BEGIN IMMEDIATE`` transaction that also records the archive
metadata, replay tombstones and the maintenance audit event; a failure rolls
the database back and leaves the verified file as an orphan that nothing
references and an operator may remove. A crash before commit therefore never
loses a row. Restore verifies the same manifest, inserts only missing rows
(existing rows always win) and is idempotent.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sqlite3
import sys
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from graph_service.business.exports import DatasetExportManifest, _export_request_sha256
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

RETENTION_ARCHIVE_FORMAT = 'graphiti-retention-archive.v1'
DEFAULT_ARCHIVE_DIRNAME = 'business-retention-archive'
DEFAULT_SESSION_RETENTION = timedelta(days=30)
DEFAULT_JOB_EVENT_RETENTION = timedelta(days=90)
DEFAULT_EXPORT_MANIFEST_RETENTION = timedelta(days=365)
DEFAULT_BATCH_SIZE = 200
DEFAULT_MAX_BATCHES = 5
DEFAULT_AUDIT_ARCHIVE_LIMIT = 500
MAX_AUDIT_ARCHIVE_LIMIT = 5000
# ISO-8601 text ordering differs from instant ordering at most by the UTC
# offset range (-12:00..+14:00). Candidate prefilters therefore widen the
# cutoff by a day and every candidate is rechecked as a parsed instant.
TIMESTAMP_PREFILTER_SLACK = timedelta(days=1)
SESSION_CANDIDATE_FACTOR = 8
TERMINAL_JOB_STATUSES = ('succeeded', 'failed', 'cancelled')
RETENTION_KINDS = ('sessions', 'job_events', 'export_manifests')


@dataclass(frozen=True)
class RetentionPolicy:
    """Explicit windows and work bounds for one retention run."""

    session_retention: timedelta = DEFAULT_SESSION_RETENTION
    job_event_retention: timedelta = DEFAULT_JOB_EVENT_RETENTION
    export_manifest_retention: timedelta = DEFAULT_EXPORT_MANIFEST_RETENTION
    batch_size: int = DEFAULT_BATCH_SIZE
    max_batches: int = DEFAULT_MAX_BATCHES

    def __post_init__(self) -> None:
        for name, value in (
            ('session_retention', self.session_retention),
            ('job_event_retention', self.job_event_retention),
            ('export_manifest_retention', self.export_manifest_retention),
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
    has_more: bool = False
    archive_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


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
    except ValueError:
        return None
    return _as_utc(parsed)


def _prefilter_text(cutoff: datetime) -> str:
    return (cutoff + TIMESTAMP_PREFILTER_SLACK).isoformat()


def _cutoff_text(cutoff: datetime) -> str:
    return cutoff.isoformat()


def _write_atomic(path: Path, data: bytes) -> None:
    partial = path.with_name(f'{path.name}.partial')
    try:
        with open(partial, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(partial, 0o600)
        os.replace(partial, path)
        _fsync_directory(path.parent)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _fsync_directory(directory: Path) -> None:
    try:
        descriptor = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode(
        'utf-8'
    )


def _archive_manifest_path(data_path: Path) -> Path:
    return data_path.with_name(f'{data_path.name}.manifest.json')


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
    ) -> RetentionReport:
        current = _as_utc(now) if now is not None else utc_now()
        selected = tuple(kinds)
        unknown = set(selected) - set(RETENTION_KINDS)
        if unknown:
            raise ValueError(f'unknown retention kinds: {sorted(unknown)}')
        results: dict[str, RetentionKindResult] = {}
        for kind in selected:
            if kind == 'sessions':
                results[kind] = self._run_sessions(current, dry_run=dry_run)
            elif kind == 'job_events':
                results[kind] = self._run_job_events(current, dry_run=dry_run)
            else:
                results[kind] = self._run_export_manifests(current, dry_run=dry_run)
        return RetentionReport(now=current.isoformat(), dry_run=dry_run, results=results)

    def archive_audit_events(
        self,
        *,
        before: datetime | None = None,
        limit: int = DEFAULT_AUDIT_ARCHIVE_LIMIT,
    ) -> RetentionKindResult:
        """Copy a bounded audit prefix to a verified archive without clearing it.

        The append-only chain stays intact; this is a backup/inspection
        operation, not retention. Nothing in ``audit_events`` is updated or
        deleted.
        """

        if not 1 <= limit <= MAX_AUDIT_ARCHIVE_LIMIT:
            raise ValueError(f'limit must be between 1 and {MAX_AUDIT_ARCHIVE_LIMIT}')
        now = utc_now()
        cutoff = _as_utc(before) if before is not None else now
        result = RetentionKindResult(kind='audit_events', cutoff=_cutoff_text(cutoff))
        with self.repository._lock:
            self.connection.execute('BEGIN IMMEDIATE')
            try:
                rows = self.connection.execute(
                    'SELECT * FROM audit_events WHERE created_at <= ? ORDER BY event_id LIMIT ?',
                    (_cutoff_text(cutoff), limit),
                ).fetchall()
                if rows:
                    records = [dict(row) for row in rows]
                    publication = self._publish_archive('audit_events', cutoff, records, now)
                    self._insert_archive_record(publication)
                    result.archived = len(records)
                    result.archive_ids.append(publication.archive_id)
                    result.has_more = len(rows) == limit
                    result.batches = 1
                self.connection.commit()
            except BaseException:
                if self.connection.in_transaction:
                    self.connection.rollback()
                raise
        return result

    def read_archive(self, archive_id: str) -> list[dict[str, Any]]:
        """Return the verified records of one archive without changing the database."""

        with self.repository._lock:
            row = self.connection.execute(
                'SELECT * FROM business_retention_archives WHERE archive_id = ?',
                (archive_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f'unknown retention archive: {archive_id}')
        return self._read_archive_row(row)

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
                records = self._read_archive_row(row)
                result = RestoreResult(archive_id=archive_id, kind=kind, path=str(row['path']))
                restored_export_ids: list[str] = []
                for record in records:
                    if kind == 'job_events':
                        self._restore_job_event(record, result)
                    elif kind == 'export_manifests':
                        self._restore_export_manifest(record, result)
                        restored_export_ids.append(str(record['export_id']))
                    else:
                        raise ValueError(f'unsupported retention archive kind: {kind}')
                if restored_export_ids:
                    placeholders = ', '.join('?' for _ in restored_export_ids)
                    self.connection.execute(
                        'DELETE FROM dataset_export_manifest_tombstones '
                        f'WHERE archive_id = ? AND export_id IN ({placeholders})',
                        (archive_id, *restored_export_ids),
                    )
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

    def _run_sessions(self, now: datetime, *, dry_run: bool) -> RetentionKindResult:
        cutoff = now - self.policy.session_retention
        result = RetentionKindResult(kind='sessions', cutoff=_cutoff_text(cutoff), dry_run=dry_run)
        for _ in range(self.policy.max_batches):
            cleared, skipped, full = self._session_batch(cutoff, dry_run=dry_run)
            result.batches += 1
            result.cleared += cleared
            result.skipped += skipped
            if not full:
                return result
        result.has_more = True
        return result

    def _session_batch(self, cutoff: datetime, *, dry_run: bool) -> tuple[int, int, bool]:
        prefilter = _prefilter_text(cutoff)
        candidate_limit = self.policy.batch_size * SESSION_CANDIDATE_FACTOR
        with self.repository._lock:
            if not dry_run:
                self.connection.execute('BEGIN IMMEDIATE')
            try:
                candidates = self.connection.execute(
                    'SELECT token_hash, expires_at, revoked_at FROM business_sessions '
                    'WHERE expires_at <= ? '
                    'ORDER BY expires_at, token_hash LIMIT ?',
                    (prefilter, candidate_limit),
                ).fetchall()
                revoked = self.connection.execute(
                    'SELECT token_hash, expires_at, revoked_at FROM business_sessions '
                    'WHERE revoked_at IS NOT NULL AND revoked_at <= ? '
                    'ORDER BY revoked_at, token_hash LIMIT ?',
                    (prefilter, candidate_limit),
                ).fetchall()
                eligible: list[str] = []
                skipped = 0
                seen: set[str] = set()
                for row in (*candidates, *revoked):
                    token_hash = str(row['token_hash'])
                    if token_hash in seen:
                        continue
                    seen.add(token_hash)
                    if _session_is_retirable(row, cutoff):
                        eligible.append(token_hash)
                    else:
                        skipped += 1
                eligible = eligible[: self.policy.batch_size]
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
                return len(eligible), skipped, len(eligible) >= self.policy.batch_size
            except BaseException:
                if not dry_run and self.connection.in_transaction:
                    self.connection.rollback()
                raise

    # ------------------------------------------------------------------
    # Job events
    # ------------------------------------------------------------------

    def _run_job_events(self, now: datetime, *, dry_run: bool) -> RetentionKindResult:
        cutoff = now - self.policy.job_event_retention
        result = RetentionKindResult(
            kind='job_events', cutoff=_cutoff_text(cutoff), dry_run=dry_run
        )
        for _ in range(self.policy.max_batches):
            archived, cleared, skipped, full, archive_ids = self._job_event_batch(
                cutoff, now=now, dry_run=dry_run
            )
            result.batches += 1
            result.archived += archived
            result.cleared += cleared
            result.skipped += skipped
            result.archive_ids.extend(archive_ids)
            if not full:
                return result
        result.has_more = True
        return result

    def _job_event_batch(
        self, cutoff: datetime, *, now: datetime, dry_run: bool
    ) -> tuple[int, int, int, bool, list[str]]:
        prefilter = _prefilter_text(cutoff)
        terminal_placeholders = ', '.join('?' for _ in TERMINAL_JOB_STATUSES)
        with self.repository._lock:
            if not dry_run:
                self.connection.execute('BEGIN IMMEDIATE')
            try:
                rows = self.connection.execute(
                    'SELECT e.event_id, e.job_id, e.event_type, e.status, e.stage, '
                    'e.progress, e.attempt, e.detail, e.occurred_at '
                    'FROM business_job_events AS e '
                    'JOIN business_jobs AS j ON j.job_id = e.job_id '
                    f'WHERE e.occurred_at <= ? AND j.status IN ({terminal_placeholders}) '
                    'AND j.domain_reconciled = 1 '
                    'AND e.event_id < ('
                    '  SELECT MAX(latest.event_id) FROM business_job_events AS latest '
                    '  WHERE latest.job_id = e.job_id'
                    ') '
                    'ORDER BY e.occurred_at, e.event_id LIMIT ?',
                    (prefilter, *TERMINAL_JOB_STATUSES, self.policy.batch_size),
                ).fetchall()
                eligible = [
                    row
                    for row in rows
                    if (occurred := parse_timestamp(row['occurred_at'])) is not None
                    and occurred <= cutoff
                ]
                skipped = len(rows) - len(eligible)
                archived = 0
                archive_ids: list[str] = []
                if eligible and not dry_run:
                    publication = self._publish_archive(
                        'job_events', cutoff, [dict(row) for row in eligible], now
                    )
                    self._insert_archive_record(publication)
                    archive_ids.append(publication.archive_id)
                    event_ids = [int(row['event_id']) for row in eligible]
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
                    archived = len(event_ids)
                if not dry_run:
                    self.connection.commit()
                return (
                    archived,
                    archived,
                    skipped,
                    len(rows) >= self.policy.batch_size,
                    archive_ids,
                )
            except BaseException:
                if not dry_run and self.connection.in_transaction:
                    self.connection.rollback()
                raise

    # ------------------------------------------------------------------
    # Export manifests
    # ------------------------------------------------------------------

    def _run_export_manifests(self, now: datetime, *, dry_run: bool) -> RetentionKindResult:
        cutoff = now - self.policy.export_manifest_retention
        result = RetentionKindResult(
            kind='export_manifests', cutoff=_cutoff_text(cutoff), dry_run=dry_run
        )
        for _ in range(self.policy.max_batches):
            archived, cleared, skipped, full, archive_ids = self._export_manifest_batch(
                cutoff, now=now, dry_run=dry_run
            )
            result.batches += 1
            result.archived += archived
            result.cleared += cleared
            result.skipped += skipped
            result.archive_ids.extend(archive_ids)
            if not full:
                return result
        result.has_more = True
        return result

    def _export_manifest_batch(
        self, cutoff: datetime, *, now: datetime, dry_run: bool
    ) -> tuple[int, int, int, bool, list[str]]:
        prefilter = _prefilter_text(cutoff)
        with self.repository._lock:
            if not dry_run:
                self.connection.execute('BEGIN IMMEDIATE')
            try:
                rows = self.connection.execute(
                    'SELECT export_id, created_at, payload, content, archived_at '
                    'FROM dataset_exports '
                    'WHERE archived_at IS NOT NULL AND archived_at <= ? '
                    'ORDER BY archived_at, export_id LIMIT ?',
                    (prefilter, self.policy.batch_size),
                ).fetchall()
                eligible: list[tuple[sqlite3.Row, DatasetExportManifest]] = []
                skipped = 0
                for row in rows:
                    archived_at = parse_timestamp(row['archived_at'])
                    if archived_at is None or archived_at > cutoff:
                        skipped += 1
                        continue
                    try:
                        manifest = DatasetExportManifest.model_validate_json(row['payload'])
                    except ValueError:
                        skipped += 1
                        continue
                    if manifest.revoked_at is None and manifest.expires_at > now:
                        # Inconsistent live row: never clear what a lifecycle may use.
                        skipped += 1
                        continue
                    tombstone = self.connection.execute(
                        'SELECT 1 FROM dataset_export_manifest_tombstones '
                        'WHERE export_id = ? LIMIT 1',
                        (str(row['export_id']),),
                    ).fetchone()
                    if tombstone is not None:
                        skipped += 1
                        continue
                    eligible.append((row, manifest))
                archived = 0
                archive_ids: list[str] = []
                if eligible and not dry_run:
                    records = [
                        {
                            'export_id': str(row['export_id']),
                            'created_at': row['created_at'],
                            'payload': row['payload'],
                            'archived_at': row['archived_at'],
                            'content_base64': base64.b64encode(bytes(row['content'])).decode(
                                'ascii'
                            ),
                        }
                        for row, _manifest in eligible
                    ]
                    publication = self._publish_archive('export_manifests', cutoff, records, now)
                    self._insert_archive_record(publication)
                    archive_ids.append(publication.archive_id)
                    for row, manifest in eligible:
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
                    archived = len(eligible)
                if not dry_run:
                    self.connection.commit()
                return (
                    archived,
                    archived,
                    skipped,
                    len(rows) >= self.policy.batch_size,
                    archive_ids,
                )
            except BaseException:
                if not dry_run and self.connection.in_transaction:
                    self.connection.rollback()
                raise

    # ------------------------------------------------------------------
    # Archive files and metadata
    # ------------------------------------------------------------------

    def _publish_archive(
        self,
        kind: str,
        cutoff: datetime,
        records: Sequence[dict[str, Any]],
        now: datetime,
    ) -> ArchivePublication:
        archive_id = uuid4().hex
        created_at = now.isoformat()
        stamp = created_at.replace(':', '').replace('-', '').replace('+', 'Z').replace('.', '')
        data_path = self.archive_dir / f'{kind}-{stamp}-{archive_id}.jsonl'
        header = {
            'format': RETENTION_ARCHIVE_FORMAT,
            'archive_id': archive_id,
            'kind': kind,
            'cutoff': _cutoff_text(cutoff),
            'created_at': created_at,
        }
        lines = [_json_bytes(header)]
        lines.extend(_json_bytes({'record': record}) for record in records)
        data = b'\n'.join(lines) + b'\n'
        sha256 = hashlib.sha256(data).hexdigest()
        manifest = {
            **header,
            'row_count': len(records),
            'data_file': data_path.name,
            'data_sha256': sha256,
        }
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(data_path, data)
        _write_atomic(_archive_manifest_path(data_path), _json_bytes(manifest))
        # Read the published bytes back before any caller clears source rows.
        self._verify_archive_file(data_path, manifest)
        return ArchivePublication(
            archive_id=archive_id,
            kind=kind,
            cutoff=_cutoff_text(cutoff),
            created_at=created_at,
            path=data_path,
            sha256=sha256,
            row_count=len(records),
        )

    def _verify_archive_file(
        self, data_path: Path, manifest: dict[str, Any]
    ) -> list[dict[str, Any]]:
        data = data_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest['data_sha256']:
            raise ValueError(f'retention archive checksum mismatch: {data_path}')
        lines = [line for line in data.split(b'\n') if line]
        if not lines:
            raise ValueError(f'retention archive is empty: {data_path}')
        header = json.loads(lines[0])
        if header.get('format') != RETENTION_ARCHIVE_FORMAT:
            raise ValueError(f'unsupported retention archive format: {data_path}')
        if (
            header.get('archive_id') != manifest['archive_id']
            or header.get('kind') != manifest['kind']
            or header.get('cutoff') != manifest['cutoff']
        ):
            raise ValueError(f'retention archive header mismatch: {data_path}')
        records: list[dict[str, Any]] = []
        for line in lines[1:]:
            entry = json.loads(line)
            record = entry.get('record') if isinstance(entry, dict) else None
            if not isinstance(record, dict):
                raise ValueError(f'malformed retention archive record: {data_path}')
            records.append(record)
        if len(records) != manifest['row_count']:
            raise ValueError(f'retention archive row count mismatch: {data_path}')
        return records

    def _read_archive_row(self, row: sqlite3.Row) -> list[dict[str, Any]]:
        data_path = Path(str(row['path']))
        manifest_path = _archive_manifest_path(data_path)
        try:
            manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError(f'retention archive manifest is unreadable: {data_path}') from error
        if not isinstance(manifest, dict):
            raise ValueError(f'retention archive manifest is malformed: {data_path}')
        if (
            manifest.get('archive_id') != row['archive_id']
            or manifest.get('kind') != row['kind']
            or manifest.get('data_sha256') != row['sha256']
            or manifest.get('row_count') != row['row_count']
        ):
            raise ValueError(f'retention archive manifest does not match its record: {data_path}')
        return self._verify_archive_file(data_path, manifest)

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

    def _restore_export_manifest(self, record: dict[str, Any], result: RestoreResult) -> None:
        export_id = str(record['export_id'])
        existing = self.connection.execute(
            'SELECT * FROM dataset_exports WHERE export_id = ?', (export_id,)
        ).fetchone()
        content = base64.b64decode(str(record.get('content_base64') or ''))
        if existing is not None:
            if existing['payload'] != record['payload'] or bytes(existing['content']) != content:
                raise ValueError(f'export {export_id} exists with different content')
            result.skipped_existing += 1
            return
        manifest = DatasetExportManifest.model_validate_json(record['payload'])
        tombstone = self.connection.execute(
            'SELECT request_sha256 FROM dataset_export_manifest_tombstones WHERE export_id = ?',
            (export_id,),
        ).fetchone()
        if tombstone is not None and tombstone['request_sha256'] != _export_request_sha256(
            manifest
        ):
            raise ValueError(f'export {export_id} tombstone does not match the archive')
        self.connection.execute(
            'INSERT INTO dataset_exports (export_id, created_at, payload, content, archived_at) '
            'VALUES (?, ?, ?, ?, ?)',
            (
                export_id,
                record['created_at'],
                record['payload'],
                content,
                record['archived_at'],
            ),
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
            'job events and export manifests.'
        ),
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--database', help='business SQLite database path')
    common.add_argument('--archive-dir', help='directory for verified archive files')
    common.add_argument('--now', help='fixed ISO-8601 run time (default: current time)')
    common.add_argument('--batch-size', type=int, help='rows per batch')
    common.add_argument('--max-batches', type=int, help='maximum batches per kind')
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
    read = subcommands.add_parser('read', help='print one verified archive')
    read.add_argument('--archive-id', required=True)
    restore = subcommands.add_parser('restore', help='restore one verified archive')
    restore.add_argument('--archive-id', required=True)
    return parser


def _kinds_from_args(values: list[str] | None) -> tuple[str, ...]:
    if not values or 'all' in values:
        return RETENTION_KINDS
    return tuple(dict.fromkeys(values))


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    from graph_service.config import get_settings

    settings = get_settings()
    database_path = args.database or getattr(settings, 'business_database_path', 'business.db')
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
        )
    repository = BusinessRepository(database_path)
    try:
        retention = BusinessRetention(repository, archive_dir=archive_dir, policy=policy)
        if args.command in {'plan', 'run'}:
            report = retention.run(
                now=_parse_now(getattr(args, 'now', None)),
                kinds=_kinds_from_args(getattr(args, 'kind', None)),
                dry_run=args.command == 'plan',
            )
            print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
        elif args.command == 'archive-audit':
            result = retention.archive_audit_events(
                before=_parse_now(getattr(args, 'now', None)),
                limit=int(getattr(args, 'limit', DEFAULT_AUDIT_ARCHIVE_LIMIT)),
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
