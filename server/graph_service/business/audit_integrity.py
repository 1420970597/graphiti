"""Independent verification, export and checkpoints for the business audit chain.

The business database stores ``audit_events`` as an append-only SHA-256 hash
chain protected by SQLite triggers. Those controls live in the same SQLite file
as the rows, so a privileged file-level operator can drop triggers or rewrite
rows. This module adds read-only chain verification, self-contained exports and
externally stored checkpoints that can detect such tampering without importing
the application runtime.

This module intentionally depends only on the Python standard library. An
auditor can copy this file and run it against a read-only database copy or an
export file without installing the service dependencies.

Limits: an unkeyed hash chain and an unsigned checkpoint are tamper-evident, not
non-repudiable against an attacker who can rewrite both the database and every
stored copy of the checkpoint. Keep published checkpoints on independent
write-once storage or anchor their head hash externally, and protect the
database against offline rewrites.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

AUDIT_EXPORT_FORMAT = 'graphiti-audit-export.v1'
AUDIT_CHECKPOINT_FORMAT = 'graphiti-audit-checkpoint.v1'
GENESIS_HASH = ''
AUDIT_RECORD_FIELDS = (
    'event_id',
    'actor',
    'action',
    'object_ref',
    'details_json',
    'method',
    'status_code',
    'created_at',
    'previous_hash',
    'event_hash',
)
AUDIT_CHECKPOINT_FIELDS = (
    'format',
    'event_count',
    'first_event_id',
    'last_event_id',
    'head_hash',
    'created_at',
)
AUDIT_SELECT_COLUMNS = (
    'event_id, actor, action, object_ref, details_json, method, status_code, '
    'created_at, previous_hash, event_hash'
)
MAX_AUDIT_CHECKPOINT_BYTES = 1024 * 1024
MAX_AUDIT_EXPORT_BYTES = 256 * 1024 * 1024
MAX_AUDIT_EXPORT_LINE_BYTES = 16 * 1024 * 1024
MAX_AUDIT_ERRORS = 1000
_HEX_HASH = re.compile(r'^[0-9a-f]{64}$')


class AuditChainVerificationError(ValueError):
    """Raised when an operation refuses to publish an invalid audit artifact."""

    def __init__(self, message: str, report: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.report: dict[str, Any] = dict(report)


def _issue(code: str, message: str, event_id: int | None = None) -> dict[str, Any]:
    return {'code': code, 'event_id': event_id, 'message': message}


def canonical_audit_event_hash(
    *,
    actor: str,
    action: str,
    object_ref: str,
    method: str,
    status_code: int,
    created_at: str,
    previous_hash: str,
    details: Mapping[str, Any],
) -> str:
    """Return the exact hash used by ``BusinessRepository.record_audit``."""

    event = {
        'actor': actor,
        'action': action,
        'object_ref': object_ref,
        'method': method,
        'status_code': status_code,
        'created_at': created_at,
        'previous_hash': previous_hash,
        'details': dict(details),
    }
    return hashlib.sha256(
        json.dumps(event, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest()


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode(
        'utf-8'
    )


def ensure_distinct_audit_output_path(database_path: str | Path, output_path: str | Path) -> None:
    """Refuse an output path that resolves to the SQLite source database.

    Compare fully resolved paths so relative segments and symlink aliases cannot
    make a checkpoint or export replace the database through ``os.replace``.
    """

    if str(database_path) == ':memory:':
        return
    database = Path(database_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if output == database:
        raise ValueError('audit output path must differ from the business database path')
    try:
        if output.exists() and database.exists() and os.path.samefile(database, output):
            raise ValueError('audit output path must differ from the business database path')
    except OSError:
        # Resolved paths above already reject lexical and symlink aliases; a
        # stat race or permission failure must not block a distinct output.
        pass


def _fsync_directory(directory: Path) -> None:
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_json_atomic(path: Path, value: object) -> None:
    directory = path.parent
    directory.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f'{path.name}.partial')
    try:
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, 'wb') as handle:
            handle.write(_json_bytes(value))
            handle.write(b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(partial, path)
        _fsync_directory(directory)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise


def _parse_audit_record(
    record: object,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    if not isinstance(record, Mapping):
        return None, [_issue('malformed_event_record', 'audit event record must be an object')]
    keys = set(record)
    expected = set[str](AUDIT_RECORD_FIELDS)
    raw_event_id = record.get('event_id')
    event_id = (
        raw_event_id
        if isinstance(raw_event_id, int) and not isinstance(raw_event_id, bool)
        else None
    )
    if keys != expected:
        return None, [
            _issue(
                'malformed_event_record',
                'audit event record has missing or unexpected fields',
                event_id,
            )
        ]
    issues: list[dict[str, Any]] = []
    if event_id is None or event_id < 1:
        issues.append(
            _issue('malformed_event_record', 'audit event_id must be a positive integer', event_id)
        )
    for field in (
        'actor',
        'action',
        'object_ref',
        'method',
        'created_at',
        'previous_hash',
        'event_hash',
        'details_json',
    ):
        if not isinstance(record.get(field), str):
            issues.append(
                _issue('malformed_event_record', f'audit {field} must be a string', event_id)
            )
    status_code = record.get('status_code')
    if not isinstance(status_code, int) or isinstance(status_code, bool):
        issues.append(
            _issue('malformed_event_record', 'audit status_code must be an integer', event_id)
        )
    details: dict[str, Any] | None = None
    raw_details = record.get('details_json')
    if isinstance(raw_details, str):
        try:
            decoded = json.loads(raw_details)
        except (TypeError, ValueError):
            issues.append(
                _issue('malformed_details_json', 'audit details_json is not valid JSON', event_id)
            )
        else:
            if isinstance(decoded, dict):
                details = decoded
            else:
                issues.append(
                    _issue(
                        'malformed_details_json',
                        'audit details_json must be a JSON object',
                        event_id,
                    )
                )
    if issues or event_id is None or details is None:
        return None, issues
    actor = cast(str, record['actor'])
    action = cast(str, record['action'])
    object_ref = cast(str, record['object_ref'])
    method = cast(str, record['method'])
    status = cast(int, record['status_code'])
    created_at = cast(str, record['created_at'])
    previous_hash = cast(str, record['previous_hash'])
    event_hash = cast(str, record['event_hash'])
    expected_hash = canonical_audit_event_hash(
        actor=actor,
        action=action,
        object_ref=object_ref,
        method=method,
        status_code=status,
        created_at=created_at,
        previous_hash=previous_hash,
        details=details,
    )
    if expected_hash != event_hash:
        issues.append(
            _issue(
                'event_hash_mismatch',
                f'audit event {event_id} hash does not match its contents',
                event_id,
            )
        )
    return (
        {
            'event_id': event_id,
            'actor': actor,
            'action': action,
            'object_ref': object_ref,
            'details_json': cast(str, record['details_json']),
            'method': method,
            'status_code': status,
            'created_at': created_at,
            'previous_hash': previous_hash,
            'event_hash': event_hash,
            'details': details,
        },
        issues,
    )


def audit_record_errors(record: object) -> list[dict[str, Any]]:
    """Validate one audit record's shape, details JSON and content hash."""

    return _parse_audit_record(record)[1]


def validate_audit_checkpoint(
    value: object,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    issues: list[dict[str, Any]] = []
    if not isinstance(value, Mapping):
        return None, [_issue('checkpoint_malformed', 'audit checkpoint must be an object')]
    if set(value) != set(AUDIT_CHECKPOINT_FIELDS):
        return None, [_issue('checkpoint_malformed', 'audit checkpoint fields are invalid')]
    if value.get('format') != AUDIT_CHECKPOINT_FORMAT:
        issues.append(_issue('checkpoint_malformed', 'audit checkpoint format is unsupported'))
    event_count = value.get('event_count')
    count_valid = isinstance(event_count, int) and not isinstance(event_count, bool)
    if not count_valid or cast(int, event_count) < 0:
        issues.append(_issue('checkpoint_malformed', 'audit checkpoint event_count is invalid'))
        event_count = None
    first_id = value.get('first_event_id')
    last_id = value.get('last_event_id')
    for name, raw in (('first_event_id', first_id), ('last_event_id', last_id)):
        if raw is not None and (
            not isinstance(raw, int) or isinstance(raw, bool) or cast(int, raw) < 1
        ):
            issues.append(_issue('checkpoint_malformed', f'audit checkpoint {name} is invalid'))
    head_hash = value.get('head_hash')
    if not isinstance(head_hash, str):
        issues.append(_issue('checkpoint_malformed', 'audit checkpoint head_hash is invalid'))
        head_hash = None
    created_at = value.get('created_at')
    if not isinstance(created_at, str) or not created_at:
        issues.append(_issue('checkpoint_malformed', 'audit checkpoint created_at is invalid'))
    if event_count == 0 and (first_id is not None or last_id is not None or head_hash != ''):
        issues.append(
            _issue('checkpoint_malformed', 'empty audit checkpoint must not have event anchors')
        )
    if isinstance(event_count, int) and event_count > 0:
        if not isinstance(first_id, int) or isinstance(first_id, bool):
            issues.append(
                _issue('checkpoint_malformed', 'audit checkpoint first_event_id is required')
            )
        if not isinstance(last_id, int) or isinstance(last_id, bool):
            issues.append(
                _issue('checkpoint_malformed', 'audit checkpoint last_event_id is required')
            )
        if (
            isinstance(first_id, int)
            and not isinstance(first_id, bool)
            and isinstance(last_id, int)
            and not isinstance(last_id, bool)
            and last_id < first_id
        ):
            issues.append(_issue('checkpoint_malformed', 'audit checkpoint event range is invalid'))
        if head_hash is not None and not _HEX_HASH.match(head_hash):
            issues.append(
                _issue(
                    'checkpoint_malformed',
                    'audit checkpoint head_hash is not a SHA-256 hex digest',
                )
            )
    if issues:
        return None, issues
    return dict(value), []


def load_audit_checkpoint(path: str | Path) -> dict[str, Any]:
    file_path = Path(path).expanduser()
    try:
        with file_path.open('rb') as handle:
            raw = handle.read(MAX_AUDIT_CHECKPOINT_BYTES + 1)
    except FileNotFoundError:
        raise
    except OSError as error:
        raise ValueError('audit checkpoint file is unreadable') from error
    if len(raw) > MAX_AUDIT_CHECKPOINT_BYTES:
        raise ValueError('audit checkpoint file exceeds the size bound')
    try:
        value = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError('audit checkpoint file is not valid JSON') from error
    checkpoint, issues = validate_audit_checkpoint(value)
    if issues or checkpoint is None:
        raise ValueError(issues[0]['message'] if issues else 'audit checkpoint is invalid')
    return checkpoint


def write_audit_checkpoint_file(path: str | Path, checkpoint: Mapping[str, Any]) -> None:
    validated, issues = validate_audit_checkpoint(checkpoint)
    if issues or validated is None:
        raise ValueError(issues[0]['message'] if issues else 'audit checkpoint is invalid')
    _write_json_atomic(Path(path).expanduser(), validated)


def _resolve_checkpoint_arg(value: object) -> tuple[dict[str, Any] | None, str | None]:
    if value is None:
        return None, None
    if isinstance(value, str | Path):
        try:
            return load_audit_checkpoint(value), None
        except FileNotFoundError:
            return None, 'audit checkpoint file does not exist'
        except (OSError, ValueError):
            return None, 'audit checkpoint file is invalid'
    checkpoint, issues = validate_audit_checkpoint(value)
    if issues or checkpoint is None:
        return None, issues[0]['message'] if issues else 'audit checkpoint is invalid'
    return checkpoint, None


def checkpoint_from_report(
    report: Mapping[str, Any], *, created_at: str | None = None
) -> dict[str, Any]:
    if not report.get('valid'):
        raise AuditChainVerificationError('audit chain verification failed', report)
    return {
        'format': AUDIT_CHECKPOINT_FORMAT,
        'event_count': int(report['event_count']),
        'first_event_id': report['first_event_id'],
        'last_event_id': report['last_event_id'],
        'head_hash': str(report['head_hash']),
        'created_at': created_at or datetime.now(UTC).isoformat(),
    }


class _IssueCollector:
    def __init__(self, max_errors: int = MAX_AUDIT_ERRORS) -> None:
        self.items: list[dict[str, Any]] = []
        self.truncated = False
        self._max_errors = max_errors

    def add(self, issue: dict[str, Any]) -> None:
        if len(self.items) >= self._max_errors:
            self.truncated = True
            return
        self.items.append(issue)


class AuditChainVerifier:
    """Streaming verifier for a contiguous or explicitly gapped audit chain."""

    def __init__(
        self,
        *,
        expected_first_event_id: int = 1,
        expected_previous_hash: str = GENESIS_HASH,
        checkpoint: object | None = None,
        allow_event_id_gaps: bool = False,
        max_errors: int = MAX_AUDIT_ERRORS,
    ) -> None:
        self._expected_first_event_id = expected_first_event_id
        self._expected_previous_hash = expected_previous_hash
        self._allow_event_id_gaps = allow_event_id_gaps
        self._issues = _IssueCollector(max_errors)
        self._records_seen = 0
        self._first_event_id: int | None = None
        self._last_event_id: int | None = None
        self._last_event_hash: str | None = None
        self._last_created_at: str | None = None
        self._append_only_triggers_valid: bool | None = None
        self._checkpoint_provided = checkpoint is not None
        self._checkpoint: dict[str, Any] | None = None
        self._checkpoint_observed_count: int | None = None
        self._checkpoint_observed_hash: str | None = None
        if checkpoint is not None:
            validated, issues = validate_audit_checkpoint(checkpoint)
            for issue in issues:
                self._issues.add(issue)
            self._checkpoint = validated

    def add_error(self, code: str, message: str, *, event_id: int | None = None) -> None:
        self._issues.add(_issue(code, message, event_id))

    def set_append_only_triggers_valid(self, valid: bool | None) -> None:
        self._append_only_triggers_valid = valid

    def observe(self, record: object) -> None:
        self._records_seen += 1
        parsed, issues = _parse_audit_record(record)
        for issue in issues:
            self._issues.add(issue)
        if parsed is None:
            return
        event_id = cast(int, parsed['event_id'])
        if self._first_event_id is None:
            self._first_event_id = event_id
            if event_id != self._expected_first_event_id:
                self._issues.add(
                    _issue(
                        'event_id_gap',
                        f'audit chain starts at event {event_id}, expected '
                        f'{self._expected_first_event_id}',
                        event_id,
                    )
                )
        else:
            previous_id = self._last_event_id
            if previous_id is not None:
                if event_id <= previous_id:
                    self._issues.add(
                        _issue(
                            'event_id_gap',
                            f'audit event {event_id} is not ordered after {previous_id}',
                            event_id,
                        )
                    )
                elif not self._allow_event_id_gaps and event_id != previous_id + 1:
                    self._issues.add(
                        _issue(
                            'event_id_gap',
                            f'audit event gap between {previous_id} and {event_id}',
                            event_id,
                        )
                    )
        previous_hash = cast(str, parsed['previous_hash'])
        if self._last_event_hash is None:
            if previous_hash != self._expected_previous_hash:
                self._issues.add(
                    _issue(
                        'previous_hash_mismatch',
                        f'audit event {event_id} does not link to the expected previous hash',
                        event_id,
                    )
                )
        else:
            adjacent = self._last_event_id is not None and event_id == self._last_event_id + 1
            if (
                not (self._allow_event_id_gaps and not adjacent)
                and previous_hash != self._last_event_hash
            ):
                self._issues.add(
                    _issue(
                        'previous_hash_mismatch',
                        f'audit event {event_id} previous_hash does not match the preceding event',
                        event_id,
                    )
                )
        self._last_event_id = event_id
        self._last_event_hash = cast(str, parsed['event_hash'])
        self._last_created_at = cast(str, parsed['created_at'])
        if (
            self._checkpoint is not None
            and cast(int, self._checkpoint['event_count']) > 0
            and event_id == self._checkpoint['last_event_id']
            and self._checkpoint_observed_count is None
        ):
            self._checkpoint_observed_count = self._records_seen
            self._checkpoint_observed_hash = cast(str, parsed['event_hash'])

    def finish(self) -> dict[str, Any]:
        checkpoint_summary: dict[str, Any] | None = None
        head = self._last_event_hash if self._last_event_hash is not None else GENESIS_HASH
        if self._checkpoint_provided:
            if self._checkpoint is None:
                checkpoint_summary = {
                    'provided': True,
                    'matched_prefix': False,
                    'matched_head': False,
                    'new_events_after_checkpoint': None,
                }
            else:
                checkpoint = self._checkpoint
                checkpoint_count = cast(int, checkpoint['event_count'])
                checkpoint_first = checkpoint['first_event_id']
                checkpoint_last = checkpoint['last_event_id']
                checkpoint_head = cast(str, checkpoint['head_hash'])
                matched = False
                new_events: int | None = None
                if checkpoint_count == 0:
                    matched = (
                        self._first_event_id is None
                        or self._first_event_id == self._expected_first_event_id
                    )
                    if matched:
                        new_events = self._records_seen
                    else:
                        self._issues.add(
                            _issue(
                                'checkpoint_mismatch',
                                'audit checkpoint does not match the chain start',
                            )
                        )
                elif self._checkpoint_observed_count is None:
                    self._issues.add(
                        _issue(
                            'checkpoint_truncated',
                            'audit checkpoint head event is missing from the chain',
                        )
                    )
                elif (
                    self._checkpoint_observed_count != checkpoint_count
                    or self._checkpoint_observed_hash != checkpoint_head
                    or self._first_event_id != checkpoint_first
                ):
                    self._issues.add(
                        _issue(
                            'checkpoint_mismatch',
                            'audit chain prefix does not match the checkpoint',
                        )
                    )
                else:
                    matched = True
                    new_events = self._records_seen - checkpoint_count
                checkpoint_summary = {
                    'provided': True,
                    'matched_prefix': matched,
                    'matched_head': bool(
                        matched
                        and self._records_seen == checkpoint_count
                        and self._last_event_id == checkpoint_last
                        and head == checkpoint_head
                    ),
                    'new_events_after_checkpoint': new_events,
                }
        return {
            'valid': not self._issues.items,
            'event_count': self._records_seen,
            'first_event_id': self._first_event_id,
            'last_event_id': self._last_event_id,
            'head_hash': head,
            'last_created_at': self._last_created_at,
            'errors': list(self._issues.items),
            'truncated_errors': self._issues.truncated,
            'append_only_triggers_valid': self._append_only_triggers_valid,
            'checkpoint': checkpoint_summary,
        }


def verify_audit_rows(
    records: Iterable[object],
    *,
    checkpoint: object | None = None,
    allow_event_id_gaps: bool = False,
    expected_first_event_id: int = 1,
    expected_previous_hash: str = GENESIS_HASH,
) -> dict[str, Any]:
    verifier = AuditChainVerifier(
        expected_first_event_id=expected_first_event_id,
        expected_previous_hash=expected_previous_hash,
        checkpoint=checkpoint,
        allow_event_id_gaps=allow_event_id_gaps,
    )
    for record in records:
        verifier.observe(record)
    return verifier.finish()


def _append_only_trigger_issues(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    for trigger_name, operation in (
        ('audit_events_no_update', 'update'),
        ('audit_events_no_delete', 'delete'),
    ):
        row = connection.execute(
            "SELECT sql, tbl_name FROM sqlite_master WHERE type = 'trigger' AND name = ?",
            (trigger_name,),
        ).fetchone()
        if row is None:
            issues.append(
                _issue(
                    'missing_append_only_trigger',
                    f'append-only trigger {trigger_name} is missing',
                )
            )
            continue
        normalized = ' '.join(str(row[0] or '').lower().split())
        table = str(row[1] or '')
        expected_sql = ' '.join(
            (
                f'create trigger {trigger_name} before {operation} on audit_events '
                "begin select raise(abort, 'audit events are append-only'); end"
            )
            .lower()
            .split()
        )
        if table != 'audit_events' or normalized != expected_sql:
            issues.append(
                _issue(
                    'invalid_append_only_trigger',
                    f'append-only trigger {trigger_name} was modified or disabled',
                )
            )
    return issues


def _has_audit_table(connection: sqlite3.Connection) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'audit_events'"
    ).fetchone()
    return row is not None


def _audit_schema_issues(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    columns = {
        str(row[1]) for row in connection.execute('PRAGMA table_info(audit_events)').fetchall()
    }
    missing = sorted(field for field in AUDIT_RECORD_FIELDS if field not in columns)
    if missing:
        return [
            _issue(
                'audit_schema_invalid',
                f'audit_events is missing columns: {", ".join(missing)}',
            )
        ]
    return []


def verify_audit_connection(
    connection: sqlite3.Connection,
    *,
    checkpoint: object | None = None,
    check_triggers: bool = True,
    expected_first_event_id: int = 1,
    expected_previous_hash: str = GENESIS_HASH,
    allow_event_id_gaps: bool = False,
) -> dict[str, Any]:
    checkpoint_value, checkpoint_error = _resolve_checkpoint_arg(checkpoint)
    verifier = AuditChainVerifier(
        expected_first_event_id=expected_first_event_id,
        expected_previous_hash=expected_previous_hash,
        checkpoint=checkpoint_value,
        allow_event_id_gaps=allow_event_id_gaps,
    )
    if checkpoint_error is not None:
        verifier.add_error('checkpoint_malformed', checkpoint_error)
    if check_triggers:
        trigger_issues = _append_only_trigger_issues(connection)
        for issue in trigger_issues:
            verifier.add_error(
                str(issue['code']),
                str(issue['message']),
                event_id=issue.get('event_id'),
            )
        verifier.set_append_only_triggers_valid(not trigger_issues)
    if not _has_audit_table(connection):
        verifier.add_error('audit_table_missing', 'audit_events table is missing')
        return verifier.finish()
    schema_issues = _audit_schema_issues(connection)
    if schema_issues:
        for issue in schema_issues:
            verifier.add_error(str(issue['code']), str(issue['message']))
        return verifier.finish()
    rows = connection.execute(f'SELECT {AUDIT_SELECT_COLUMNS} FROM audit_events ORDER BY event_id')
    try:
        for row in rows:
            verifier.observe({field: row[field] for field in AUDIT_RECORD_FIELDS})
    finally:
        rows.close()
    return verifier.finish()


def verify_audit_database(
    database_path: str | Path,
    *,
    checkpoint: object | None = None,
    check_triggers: bool = True,
) -> dict[str, Any]:
    path = Path(database_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'business database not found: {database_path}')
    connection = sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute('BEGIN')
        try:
            return verify_audit_connection(
                connection, checkpoint=checkpoint, check_triggers=check_triggers
            )
        finally:
            if connection.in_transaction:
                connection.rollback()
    finally:
        connection.close()


def write_audit_checkpoint(database_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    ensure_distinct_audit_output_path(database_path, output_path)
    report = verify_audit_database(database_path)
    if not report['valid']:
        raise AuditChainVerificationError('audit chain verification failed', report)
    checkpoint = checkpoint_from_report(report)
    write_audit_checkpoint_file(output_path, checkpoint)
    return checkpoint


def _create_export_partial(output: Path) -> tuple[Path, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f'{output.name}.partial')
    descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return partial, os.fdopen(descriptor, 'wb')


def _connection_main_database_path(connection: sqlite3.Connection) -> str | None:
    for row in connection.execute('PRAGMA database_list').fetchall():
        if str(row[1]) == 'main':
            file_path = str(row[2] or '')
            return file_path or None
    return None


def export_audit_connection(
    connection: sqlite3.Connection,
    output_path: str | Path,
    *,
    checkpoint: object | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    source_path = _connection_main_database_path(connection)
    if source_path is not None:
        ensure_distinct_audit_output_path(source_path, output_path)
    output = Path(output_path).expanduser()
    checkpoint_value, checkpoint_error = _resolve_checkpoint_arg(checkpoint)
    verifier = AuditChainVerifier(checkpoint=checkpoint_value)
    if checkpoint_error is not None:
        verifier.add_error('checkpoint_malformed', checkpoint_error)
    trigger_issues = _append_only_trigger_issues(connection)
    for issue in trigger_issues:
        verifier.add_error(
            str(issue['code']),
            str(issue['message']),
            event_id=issue.get('event_id'),
        )
    verifier.set_append_only_triggers_valid(not trigger_issues)
    now_text = created_at or datetime.now(UTC).isoformat()
    partial, handle = _create_export_partial(output)
    replaced = False
    try:
        header = {
            'format': AUDIT_EXPORT_FORMAT,
            'type': 'header',
            'exported_at': now_text,
        }
        header_line = _json_bytes(header)
        if len(header_line) > MAX_AUDIT_EXPORT_LINE_BYTES:
            raise ValueError('audit export header exceeds the size bound')
        handle.write(header_line)
        handle.write(b'\n')
        total_bytes = len(header_line) + 1
        records_digest = hashlib.sha256()
        if not _has_audit_table(connection):
            verifier.add_error('audit_table_missing', 'audit_events table is missing')
        else:
            schema_issues = _audit_schema_issues(connection)
            if schema_issues:
                for issue in schema_issues:
                    verifier.add_error(str(issue['code']), str(issue['message']))
            else:
                rows = connection.execute(
                    f'SELECT {AUDIT_SELECT_COLUMNS} FROM audit_events ORDER BY event_id'
                )
                try:
                    for row in rows:
                        record = {field: row[field] for field in AUDIT_RECORD_FIELDS}
                        verifier.observe(record)
                        line = _json_bytes({'record': record})
                        if len(line) > MAX_AUDIT_EXPORT_LINE_BYTES:
                            raise ValueError('audit export record exceeds the size bound')
                        total_bytes += len(line) + 1
                        if total_bytes > MAX_AUDIT_EXPORT_BYTES:
                            raise ValueError('audit export exceeds the size bound')
                        handle.write(line)
                        handle.write(b'\n')
                        records_digest.update(line)
                        records_digest.update(b'\n')
                finally:
                    rows.close()
        report = verifier.finish()
        if not report['valid']:
            raise AuditChainVerificationError('audit chain verification failed', report)
        export_checkpoint = checkpoint_from_report(report, created_at=now_text)
        trailer = {
            'type': 'checkpoint',
            'checkpoint': export_checkpoint,
            'records_sha256': records_digest.hexdigest(),
            'record_count': report['event_count'],
        }
        trailer_line = _json_bytes(trailer)
        total_bytes += len(trailer_line) + 1
        if len(trailer_line) > MAX_AUDIT_EXPORT_LINE_BYTES or total_bytes > MAX_AUDIT_EXPORT_BYTES:
            raise ValueError('audit export exceeds the size bound')
        handle.write(trailer_line)
        handle.write(b'\n')
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(partial, output)
        replaced = True
        _fsync_directory(output.parent)
        result = dict(report)
        result['exported_to'] = str(output)
        result['export_format'] = AUDIT_EXPORT_FORMAT
        result['export_checkpoint'] = export_checkpoint
        return result
    finally:
        if not handle.closed:
            with contextlib.suppress(OSError):
                handle.close()
        if not replaced:
            partial.unlink(missing_ok=True)


def export_audit_database(
    database_path: str | Path,
    output_path: str | Path,
    *,
    checkpoint: object | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    path = Path(database_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'business database not found: {database_path}')
    ensure_distinct_audit_output_path(path, output_path)
    connection = sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute('BEGIN')
        try:
            return export_audit_connection(
                connection,
                output_path,
                checkpoint=checkpoint,
                created_at=created_at,
            )
        finally:
            if connection.in_transaction:
                connection.rollback()
    finally:
        connection.close()


def _checkpoint_matches_head(checkpoint: Mapping[str, Any], report: Mapping[str, Any]) -> bool:
    return (
        checkpoint.get('event_count') == report.get('event_count')
        and checkpoint.get('first_event_id') == report.get('first_event_id')
        and checkpoint.get('last_event_id') == report.get('last_event_id')
        and checkpoint.get('head_hash') == report.get('head_hash')
    )


def _append_report_error(report: dict[str, Any], code: str, message: str) -> None:
    errors = cast(list[dict[str, Any]], report['errors'])
    if len(errors) >= MAX_AUDIT_ERRORS:
        report['truncated_errors'] = True
    else:
        errors.append(_issue(code, message))
    report['valid'] = False


def verify_audit_export_file(
    input_path: str | Path,
    *,
    checkpoint: object | None = None,
    max_bytes: int = MAX_AUDIT_EXPORT_BYTES,
) -> dict[str, Any]:
    path = Path(input_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'audit export not found: {input_path}')
    checkpoint_value, checkpoint_error = _resolve_checkpoint_arg(checkpoint)
    verifier = AuditChainVerifier(checkpoint=checkpoint_value)
    if checkpoint_error is not None:
        verifier.add_error('checkpoint_malformed', checkpoint_error)
    records_digest = hashlib.sha256()
    file_digest = hashlib.sha256()
    header: dict[str, Any] | None = None
    trailer: dict[str, Any] | None = None
    record_count = 0
    total_bytes = 0
    line_number = 0
    with path.open('rb') as handle:
        while True:
            line = handle.readline(MAX_AUDIT_EXPORT_LINE_BYTES + 2)
            if not line:
                break
            line_number += 1
            total_bytes += len(line)
            file_digest.update(line)
            if total_bytes > max_bytes:
                verifier.add_error('export_malformed', 'audit export exceeds the size bound')
                break
            if len(line) > MAX_AUDIT_EXPORT_LINE_BYTES + 1 or not line.endswith(b'\n'):
                verifier.add_error(
                    'export_malformed',
                    f'audit export line {line_number} is oversized or truncated',
                )
                break
            if trailer is not None:
                verifier.add_error(
                    'export_malformed', 'audit export has trailing data after its checkpoint'
                )
                break
            try:
                value = json.loads(line[:-1].decode('utf-8'))
            except (UnicodeDecodeError, ValueError):
                verifier.add_error(
                    'export_malformed', f'audit export line {line_number} is not valid JSON'
                )
                break
            if header is None:
                if (
                    not isinstance(value, dict)
                    or set(value) != {'format', 'type', 'exported_at'}
                    or value.get('format') != AUDIT_EXPORT_FORMAT
                    or value.get('type') != 'header'
                    or not isinstance(value.get('exported_at'), str)
                    or not value.get('exported_at')
                ):
                    verifier.add_error('export_malformed', 'audit export header is invalid')
                    break
                header = value
                continue
            if isinstance(value, dict) and value.get('type') == 'checkpoint':
                if (
                    set(value) != {'type', 'checkpoint', 'records_sha256', 'record_count'}
                    or not isinstance(value.get('checkpoint'), Mapping)
                    or not isinstance(value.get('records_sha256'), str)
                    or not _HEX_HASH.match(cast(str, value.get('records_sha256')))
                    or not isinstance(value.get('record_count'), int)
                    or isinstance(value.get('record_count'), bool)
                ):
                    verifier.add_error(
                        'export_malformed', 'audit export checkpoint trailer is invalid'
                    )
                    break
                trailer = value
                continue
            if (
                not isinstance(value, dict)
                or set(value) != {'record'}
                or not isinstance(value.get('record'), Mapping)
            ):
                verifier.add_error(
                    'export_malformed', f'audit export line {line_number} is not a record'
                )
                break
            record = value['record']
            verifier.observe(dict(record) if isinstance(record, Mapping) else record)
            record_count += 1
            records_digest.update(line)
    if header is None:
        verifier.add_error('export_malformed', 'audit export header is missing')
    if trailer is None:
        verifier.add_error('export_malformed', 'audit export checkpoint trailer is missing')
    report = verifier.finish()
    embedded_matches: bool | None = None
    embedded_checkpoint: dict[str, Any] | None = None
    if trailer is not None:
        if trailer['record_count'] != record_count:
            _append_report_error(
                report,
                'export_checksum_mismatch',
                'audit export record count does not match its trailer',
            )
        if trailer['records_sha256'] != records_digest.hexdigest():
            _append_report_error(
                report,
                'export_checksum_mismatch',
                'audit export record checksum does not match its trailer',
            )
        embedded, embedded_issues = validate_audit_checkpoint(trailer['checkpoint'])
        if embedded_issues or embedded is None:
            for issue in embedded_issues:
                _append_report_error(report, 'export_checkpoint_mismatch', str(issue['message']))
        else:
            embedded_checkpoint = embedded
            embedded_matches = _checkpoint_matches_head(embedded, report)
            if not embedded_matches:
                _append_report_error(
                    report,
                    'export_checkpoint_mismatch',
                    'audit export checkpoint does not match its record chain',
                )
            if header is not None and embedded.get('created_at') != header.get('exported_at'):
                embedded_matches = False
                _append_report_error(
                    report,
                    'export_checkpoint_mismatch',
                    'audit export checkpoint timestamp does not match its header',
                )
    result = report
    result['export_format'] = AUDIT_EXPORT_FORMAT
    result['exported_at'] = header.get('exported_at') if header is not None else None
    result['records_sha256'] = records_digest.hexdigest()
    result['file_sha256'] = file_digest.hexdigest()
    result['embedded_checkpoint_matches_head'] = embedded_matches
    if embedded_checkpoint is not None:
        result['export_checkpoint'] = embedded_checkpoint
    return result


def verify_audit_checkpoint_file(path: str | Path) -> dict[str, Any]:
    file_path = Path(path).expanduser()
    if not file_path.is_file():
        raise FileNotFoundError(f'audit checkpoint not found: {path}')
    try:
        checkpoint = load_audit_checkpoint(file_path)
    except (OSError, ValueError):
        return {
            'valid': False,
            'checkpoint': None,
            'errors': [_issue('checkpoint_malformed', 'audit checkpoint file is invalid')],
        }
    return {'valid': True, 'checkpoint': checkpoint, 'errors': []}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m graph_service.business.audit_integrity',
        description=(
            'Verify the business audit hash chain, write checkpoints and export or '
            'independently verify audit files.'
        ),
    )
    subcommands = parser.add_subparsers(dest='command', required=True)
    verify = subcommands.add_parser('verify', help='verify a database read-only')
    verify.add_argument('--database', required=True)
    verify.add_argument('--checkpoint')
    verify.add_argument('--json', action='store_true', help='print JSON output')
    export = subcommands.add_parser('export', help='export a verified database chain')
    export.add_argument('--database', required=True)
    export.add_argument('--output', required=True)
    export.add_argument('--checkpoint')
    export.add_argument('--json', action='store_true', help='print JSON output')
    checkpoint = subcommands.add_parser('checkpoint', help='write a verified chain checkpoint')
    checkpoint.add_argument('--database', required=True)
    checkpoint.add_argument('--output', required=True)
    checkpoint.add_argument('--json', action='store_true', help='print JSON output')
    verify_export = subcommands.add_parser(
        'verify-export', help='verify an export file without a database'
    )
    verify_export.add_argument('--input', required=True)
    verify_export.add_argument('--checkpoint')
    verify_export.add_argument('--json', action='store_true', help='print JSON output')
    verify_checkpoint = subcommands.add_parser(
        'verify-checkpoint', help='validate a checkpoint file'
    )
    verify_checkpoint.add_argument('--input', required=True)
    verify_checkpoint.add_argument('--json', action='store_true', help='print JSON output')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'verify':
            report = verify_audit_database(args.database, checkpoint=args.checkpoint)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report['valid'] else 1
        if args.command == 'export':
            try:
                report = export_audit_database(
                    args.database, args.output, checkpoint=args.checkpoint
                )
            except AuditChainVerificationError as error:
                print(json.dumps(error.report, indent=2, sort_keys=True))
                return 1
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report['valid'] else 1
        if args.command == 'checkpoint':
            try:
                checkpoint = write_audit_checkpoint(args.database, args.output)
            except AuditChainVerificationError as error:
                print(json.dumps(error.report, indent=2, sort_keys=True))
                return 1
            print(json.dumps(checkpoint, indent=2, sort_keys=True))
            return 0
        if args.command == 'verify-export':
            report = verify_audit_export_file(args.input, checkpoint=args.checkpoint)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report['valid'] else 1
        if args.command == 'verify-checkpoint':
            report = verify_audit_checkpoint_file(args.input)
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report['valid'] else 1
    except FileNotFoundError as error:
        parser.error(str(error))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    return 2


if __name__ == '__main__':
    sys.exit(main())
