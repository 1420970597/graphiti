"""Tamper-evident verification, export and checkpoint tests for audit_events."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path

import pytest

from graph_service.business import audit_integrity as audit_module
from graph_service.business import retention as retention_module
from graph_service.business.audit_integrity import (
    AUDIT_CHECKPOINT_FORMAT,
    AUDIT_EXPORT_FORMAT,
    AuditChainVerificationError,
    canonical_audit_event_hash,
    export_audit_database,
    verify_audit_checkpoint_file,
    verify_audit_database,
    verify_audit_export_file,
    write_audit_checkpoint,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.retention import BusinessRetention


def _record(
    repository: BusinessRepository,
    index: int,
    *,
    details: dict[str, object] | None = None,
) -> None:
    repository.record_audit(
        actor='synthetic-auditor',
        action='synthetic_read',
        object_ref=f'/api/v1/objects/{index}',
        method='GET',
        status_code=200,
        details=details or {'index': index},
    )


def _drop_audit_triggers(connection: sqlite3.Connection) -> None:
    connection.execute('DROP TRIGGER IF EXISTS audit_events_no_update')
    connection.execute('DROP TRIGGER IF EXISTS audit_events_no_delete')


def _tamper_event_details(
    repository: BusinessRepository, event_id: int, tampered: dict[str, object]
) -> None:
    connection = repository._connection
    connection.execute('BEGIN IMMEDIATE')
    _drop_audit_triggers(connection)
    connection.execute(
        'UPDATE audit_events SET details_json = ? WHERE event_id = ?',
        (json.dumps(tampered, sort_keys=True, separators=(',', ':')), event_id),
    )
    connection.commit()
    # Recreate the expected triggers so trigger loss does not mask chain checks.
    repository.initialize()


def _rewrite_entire_chain(repository: BusinessRepository, *, mutate_event_id: int = 1) -> None:
    connection = repository._connection
    connection.execute('BEGIN IMMEDIATE')
    _drop_audit_triggers(connection)
    rows = connection.execute('SELECT * FROM audit_events ORDER BY event_id').fetchall()
    previous_hash = ''
    for row in rows:
        details = json.loads(row['details_json'])
        if int(row['event_id']) == mutate_event_id:
            details['tampered'] = True
        details_json = json.dumps(details, sort_keys=True, separators=(',', ':'))
        event_hash = canonical_audit_event_hash(
            actor=row['actor'],
            action=row['action'],
            object_ref=row['object_ref'],
            method=row['method'],
            status_code=int(row['status_code']),
            created_at=row['created_at'],
            previous_hash=previous_hash,
            details=details,
        )
        connection.execute(
            'UPDATE audit_events SET details_json = ?, previous_hash = ?, event_hash = ? '
            'WHERE event_id = ?',
            (details_json, previous_hash, event_hash, int(row['event_id'])),
        )
        previous_hash = event_hash
    connection.commit()
    repository.initialize()


def _error_codes(report: dict[str, object]) -> set[str]:
    errors = report['errors']
    assert isinstance(errors, list)
    return {str(error['code']) for error in errors}


def test_verify_audit_chain_accepts_valid_chain_and_preserves_triggers(tmp_path) -> None:
    database_path = str(tmp_path / 'audit-valid.db')
    repository = BusinessRepository(database_path)
    try:
        empty = verify_audit_database(database_path)
        assert empty['valid'] is True
        assert empty['event_count'] == 0
        assert empty['first_event_id'] is None
        assert empty['last_event_id'] is None
        assert empty['head_hash'] == ''
        assert empty['append_only_triggers_valid'] is True
        assert empty['checkpoint'] is None

        for index in range(3):
            _record(repository, index, details={'index': index, 'text': '中文-émoji-😀'})
        rows = repository._connection.execute(
            'SELECT * FROM audit_events ORDER BY event_id'
        ).fetchall()
        report = repository.verify_audit_chain()
        assert report == verify_audit_database(database_path)
        assert report['valid'] is True
        assert report['event_count'] == 3
        assert report['first_event_id'] == 1
        assert report['last_event_id'] == 3
        assert report['head_hash'] == rows[-1]['event_hash']
        assert report['last_created_at'] == rows[-1]['created_at']
        assert report['errors'] == []
        assert report['append_only_triggers_valid'] is True

        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            repository._connection.execute(
                'UPDATE audit_events SET actor = ? WHERE event_id = 1', ('tampered',)
            )
        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            repository._connection.execute('DELETE FROM audit_events WHERE event_id = 1')
    finally:
        repository.close()


def test_verify_audit_chain_detects_content_json_and_deletion_tampering(tmp_path) -> None:
    content_repository = BusinessRepository(str(tmp_path / 'audit-content.db'))
    try:
        for index in range(3):
            _record(content_repository, index)
        _tamper_event_details(content_repository, 2, {'tampered': True})
        report = content_repository.verify_audit_chain()
        assert report['valid'] is False
        assert report['append_only_triggers_valid'] is True
        assert {'event_hash_mismatch'} <= _error_codes(report)
        assert any(
            error['event_id'] == 2 and error['code'] == 'event_hash_mismatch'
            for error in report['errors']
        )
    finally:
        content_repository.close()

    malformed_repository = BusinessRepository(str(tmp_path / 'audit-json.db'))
    try:
        for index in range(2):
            _record(malformed_repository, index)
        connection = malformed_repository._connection
        connection.execute('BEGIN IMMEDIATE')
        _drop_audit_triggers(connection)
        connection.execute("UPDATE audit_events SET details_json = 'not-json' WHERE event_id = 1")
        connection.commit()
        malformed_repository.initialize()
        report = malformed_repository.verify_audit_chain()
        assert report['valid'] is False
        assert 'malformed_details_json' in _error_codes(report)
    finally:
        malformed_repository.close()

    deletion_repository = BusinessRepository(str(tmp_path / 'audit-delete.db'))
    try:
        for index in range(4):
            _record(deletion_repository, index)
        connection = deletion_repository._connection
        connection.execute('BEGIN IMMEDIATE')
        _drop_audit_triggers(connection)
        connection.execute('DELETE FROM audit_events WHERE event_id = 2')
        connection.commit()
        deletion_repository.initialize()
        report = deletion_repository.verify_audit_chain()
        assert report['valid'] is False
        assert {'event_id_gap', 'previous_hash_mismatch'} <= _error_codes(report)
    finally:
        deletion_repository.close()


def test_verify_audit_chain_detects_dropped_or_altered_triggers(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit-triggers.db'))
    try:
        for index in range(2):
            _record(repository, index)
        repository._connection.execute('DROP TRIGGER audit_events_no_delete')
        report = repository.verify_audit_chain()
        assert report['valid'] is False
        assert report['append_only_triggers_valid'] is False
        assert 'missing_append_only_trigger' in _error_codes(report)
        assert report['event_count'] == 2
        assert {'event_hash_mismatch', 'previous_hash_mismatch'}.isdisjoint(_error_codes(report))

        repository.initialize()
        repository._connection.execute('DROP TRIGGER audit_events_no_update')
        repository._connection.execute(
            """
            CREATE TRIGGER audit_events_no_update
            BEFORE UPDATE ON audit_events BEGIN
                SELECT 1;
            END
            """
        )
        report = repository.verify_audit_chain()
        assert report['valid'] is False
        assert report['append_only_triggers_valid'] is False
        assert 'invalid_append_only_trigger' in _error_codes(report)
    finally:
        repository.close()


@pytest.mark.parametrize(
    ('trigger_name', 'operation'),
    [('audit_events_no_update', 'UPDATE'), ('audit_events_no_delete', 'DELETE')],
)
def test_verify_audit_chain_rejects_weakened_when_zero_triggers(
    tmp_path, trigger_name: str, operation: str
) -> None:
    repository = BusinessRepository(str(tmp_path / f'audit-{operation.lower()}-when-zero.db'))
    try:
        _record(repository, 0)
        repository._connection.execute(f'DROP TRIGGER {trigger_name}')
        repository._connection.execute(
            f"""
            CREATE TRIGGER {trigger_name}
            BEFORE {operation} ON audit_events
            WHEN 0
            BEGIN
                SELECT RAISE(ABORT, 'audit events are append-only');
            END
            """
        )
        report = repository.verify_audit_chain()
        assert report['valid'] is False
        assert report['append_only_triggers_valid'] is False
        assert report['event_count'] == 1
        assert _error_codes(report) == {'invalid_append_only_trigger'}
    finally:
        repository.close()


def test_checkpoint_detects_truncation_and_chain_rewrite(tmp_path) -> None:
    database_path = str(tmp_path / 'audit-checkpoint.db')
    repository = BusinessRepository(database_path)
    try:
        for index in range(4):
            _record(repository, index)
        checkpoint_path = tmp_path / 'audit-checkpoint.json'
        checkpoint = write_audit_checkpoint(database_path, checkpoint_path)
        assert checkpoint['format'] == AUDIT_CHECKPOINT_FORMAT
        assert checkpoint['event_count'] == 4
        assert checkpoint['first_event_id'] == 1
        assert checkpoint['last_event_id'] == 4
        assert os.stat(checkpoint_path).st_mode & 0o777 == 0o600
        assert verify_audit_checkpoint_file(checkpoint_path)['valid'] is True

        verified = verify_audit_database(database_path, checkpoint=checkpoint_path)
        assert verified['valid'] is True
        assert verified['checkpoint'] == {
            'provided': True,
            'matched_prefix': True,
            'matched_head': True,
            'new_events_after_checkpoint': 0,
        }

        _record(repository, 4)
        appended = verify_audit_database(database_path, checkpoint=checkpoint_path)
        assert appended['valid'] is True
        assert appended['checkpoint'] == {
            'provided': True,
            'matched_prefix': True,
            'matched_head': False,
            'new_events_after_checkpoint': 1,
        }
        latest_checkpoint = repository.create_audit_checkpoint()
        assert latest_checkpoint['event_count'] == 5

        connection = repository._connection
        connection.execute('BEGIN IMMEDIATE')
        _drop_audit_triggers(connection)
        connection.execute('DELETE FROM audit_events WHERE event_id >= 4')
        connection.commit()
        repository.initialize()
        truncated = repository.verify_audit_chain(checkpoint=latest_checkpoint)
        assert truncated['valid'] is False
        assert 'checkpoint_truncated' in _error_codes(truncated)
        assert truncated['checkpoint']['matched_prefix'] is False

        # A full recomputation of the chain is still detectable by the
        # externally stored checkpoint.
        rewritten = BusinessRepository(str(tmp_path / 'audit-rewritten.db'))
        try:
            for index in range(3):
                _record(rewritten, index)
            anchored = rewritten.create_audit_checkpoint()
            _rewrite_entire_chain(rewritten)
            assert rewritten.verify_audit_chain()['valid'] is True
            mismatch = rewritten.verify_audit_chain(checkpoint=anchored)
            assert mismatch['valid'] is False
            assert 'checkpoint_mismatch' in _error_codes(mismatch)
            assert mismatch['checkpoint']['matched_prefix'] is False
        finally:
            rewritten.close()
    finally:
        repository.close()


def test_checkpoint_file_tampering_is_detected(tmp_path) -> None:
    database_path = str(tmp_path / 'audit-checkpoint-tamper.db')
    repository = BusinessRepository(database_path)
    try:
        _record(repository, 0)
        checkpoint = repository.create_audit_checkpoint()
        checkpoint_file = tmp_path / 'checkpoint.json'
        checkpoint_file.write_text(
            json.dumps({**checkpoint, 'head_hash': '0' * 64}, sort_keys=True),
            encoding='utf-8',
        )
        report = verify_audit_database(database_path, checkpoint=checkpoint_file)
        assert report['valid'] is False
        assert 'checkpoint_mismatch' in _error_codes(report)

        checkpoint_file.write_text(
            json.dumps({**checkpoint, 'format': 'unsupported'}), encoding='utf-8'
        )
        report = verify_audit_database(database_path, checkpoint=checkpoint_file)
        assert report['valid'] is False
        assert 'checkpoint_malformed' in _error_codes(report)
        assert verify_audit_checkpoint_file(checkpoint_file)['valid'] is False
    finally:
        repository.close()


def test_audit_export_is_independently_verifiable_and_tamper_evident(tmp_path) -> None:
    database_path = str(tmp_path / 'audit-export.db')
    repository = BusinessRepository(database_path)
    try:
        for index in range(3):
            _record(repository, index, details={'index': index, 'text': '中文-émoji-😀'})
        checkpoint = repository.create_audit_checkpoint()
        export_path = tmp_path / 'audit-export.jsonl'
        exported = export_audit_database(database_path, export_path)
        assert exported['valid'] is True
        assert exported['event_count'] == 3
        assert exported['exported_to'] == str(export_path)
        assert os.stat(export_path).st_mode & 0o777 == 0o600
        lines = export_path.read_text(encoding='utf-8').splitlines()
        assert len(lines) == 5
        assert json.loads(lines[0])['format'] == AUDIT_EXPORT_FORMAT
        assert json.loads(lines[-1])['type'] == 'checkpoint'

        verified = verify_audit_export_file(export_path)
        assert verified['valid'] is True
        assert verified['event_count'] == 3
        assert verified['first_event_id'] == 1
        assert verified['last_event_id'] == 3
        assert verified['export_format'] == AUDIT_EXPORT_FORMAT
        assert verified['embedded_checkpoint_matches_head'] is True
        assert verified['checkpoint'] is None
        anchored = verify_audit_export_file(export_path, checkpoint=checkpoint)
        assert anchored['valid'] is True
        assert anchored['checkpoint']['matched_head'] is True

        # Modify a record while leaving the hash, chain and trailer untouched.
        tampered_records = dict(json.loads(lines[1]))
        tampered_records['record']['details_json'] = '{"index":99}'
        lines[1] = json.dumps(tampered_records, sort_keys=True, separators=(',', ':'))
        tampered_path = tmp_path / 'audit-export-tampered-record.jsonl'
        tampered_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        tampered = verify_audit_export_file(tampered_path)
        assert tampered['valid'] is False
        assert {'event_hash_mismatch', 'export_checksum_mismatch'} <= _error_codes(tampered)

        # Modify the trailer checkpoint head hash.
        trailer = json.loads(lines[-1])
        trailer['checkpoint']['head_hash'] = '1' * 64
        lines[-1] = json.dumps(trailer, sort_keys=True, separators=(',', ':'))
        tampered_checkpoint_path = tmp_path / 'audit-export-tampered-checkpoint.jsonl'
        tampered_checkpoint_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        checkpoint_tampered = verify_audit_export_file(tampered_checkpoint_path)
        assert checkpoint_tampered['valid'] is False
        assert 'export_checkpoint_mismatch' in _error_codes(checkpoint_tampered)

        # Truncation or trailing data is rejected.
        truncated_path = tmp_path / 'audit-export-truncated.jsonl'
        truncated_path.write_text('\n'.join(lines[:2]) + '\n', encoding='utf-8')
        truncated = verify_audit_export_file(truncated_path)
        assert truncated['valid'] is False
        assert 'export_malformed' in _error_codes(truncated)
        trailing_path = tmp_path / 'audit-export-trailing.jsonl'
        original_lines = export_path.read_text(encoding='utf-8').splitlines()
        trailing_path.write_text(
            '\n'.join([*original_lines, '{"extra":true}']) + '\n', encoding='utf-8'
        )
        trailing = verify_audit_export_file(trailing_path)
        assert trailing['valid'] is False
        assert 'export_malformed' in _error_codes(trailing)
    finally:
        repository.close()


def test_export_and_checkpoint_refuse_tampered_chain_without_partial_output(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit-refuse.db'))
    try:
        _record(repository, 0)
        _record(repository, 1)
        _tamper_event_details(repository, 1, {'tampered': True})
        existing = tmp_path / 'existing-export.jsonl'
        existing.write_bytes(b'previous-valid-export')
        with pytest.raises(AuditChainVerificationError) as export_error:
            repository.export_audit_chain(existing)
        assert 'event_hash_mismatch' in _error_codes(export_error.value.report)
        assert existing.read_bytes() == b'previous-valid-export'
        assert not (tmp_path / 'existing-export.jsonl.partial').exists()

        checkpoint_path = tmp_path / 'refused-checkpoint.json'
        with pytest.raises(AuditChainVerificationError):
            repository.create_audit_checkpoint(checkpoint_path)
        assert not checkpoint_path.exists()
        assert not (tmp_path / 'refused-checkpoint.json.partial').exists()
    finally:
        repository.close()


def test_export_verification_with_external_checkpoint_detects_rewritten_chain(tmp_path) -> None:
    database_path = str(tmp_path / 'audit-rewrite-export.db')
    repository = BusinessRepository(database_path)
    try:
        _record(repository, 0)
        _record(repository, 1)
        checkpoint = repository.create_audit_checkpoint()
        _rewrite_entire_chain(repository)
        with pytest.raises(AuditChainVerificationError) as error:
            repository.export_audit_chain(tmp_path / 'anchored.jsonl', checkpoint=checkpoint)
        assert 'checkpoint_mismatch' in _error_codes(error.value.report)
        assert not (tmp_path / 'anchored.jsonl').exists()

        unanchored_path = tmp_path / 'unanchored.jsonl'
        report = repository.export_audit_chain(unanchored_path)
        assert report['valid'] is True
        verified = verify_audit_export_file(unanchored_path, checkpoint=checkpoint)
        assert verified['valid'] is False
        assert 'checkpoint_mismatch' in _error_codes(verified)
    finally:
        repository.close()


def test_retention_audit_archive_rejects_tampered_source_and_archived_record(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'audit-archive-source.db'))
    try:
        _record(repository, 0)
        _record(repository, 1)
        _tamper_event_details(repository, 1, {'tampered': True})
        archive_dir = tmp_path / 'archive-tampered-source'
        retention = BusinessRetention(repository, archive_dir=archive_dir)
        with pytest.raises(ValueError, match='integrity validation'):
            retention.archive_audit_events(limit=5)
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 2
        )
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM business_retention_archives'
            ).fetchone()[0]
            == 0
        )
        assert not archive_dir.exists() or not list(archive_dir.glob('*'))
    finally:
        repository.close()

    archive_repository = BusinessRepository(str(tmp_path / 'audit-archive-file.db'))
    try:
        for index in range(3):
            _record(archive_repository, index)
        retention = BusinessRetention(archive_repository, archive_dir=tmp_path / 'archive')
        result = retention.archive_audit_events(limit=5)
        archive_id = result.archive_ids[0]
        assert [record['event_id'] for record in retention.read_archive(archive_id)] == [1, 2, 3]
        data_path = next((tmp_path / 'archive').glob('audit_events-*.jsonl'))
        manifest_path = Path(f'{data_path}.manifest.json')
        lines = data_path.read_text(encoding='utf-8').splitlines()
        record_line = json.loads(lines[1])
        record_line['record']['actor'] = 'tampered-actor'
        lines[1] = json.dumps(record_line, sort_keys=True, separators=(',', ':'))
        tampered_bytes = ('\n'.join(lines) + '\n').encode('utf-8')
        data_path.write_bytes(tampered_bytes)
        digest = hashlib.sha256(tampered_bytes).hexdigest()
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        manifest['data_sha256'] = digest
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(',', ':')),
            encoding='utf-8',
        )
        archive_repository._connection.execute(
            'UPDATE business_retention_archives SET sha256 = ? WHERE archive_id = ?',
            (digest, archive_id),
        )
        archive_repository._connection.commit()
        with pytest.raises(ValueError, match='integrity validation'):
            retention.read_archive(archive_id)
    finally:
        archive_repository.close()


@pytest.mark.parametrize('wrapper', [export_audit_database, write_audit_checkpoint])
@pytest.mark.parametrize(
    'alias_kind', ['direct', 'relative', 'dotdot', 'symlink', 'symlink_dir', 'hardlink']
)
def test_audit_database_wrappers_refuse_source_path_aliases(
    tmp_path,
    alias_kind: str,
    wrapper: Callable[[str | Path, str | Path], object],
) -> None:
    database_path = tmp_path / 'audit-alias.db'
    repository = BusinessRepository(str(database_path))
    try:
        _record(repository, 0)
    finally:
        repository.close()
    original_bytes = database_path.read_bytes()

    output_path: str | Path
    if alias_kind == 'direct':
        output_path = database_path
    elif alias_kind == 'relative':
        output_path = os.path.relpath(database_path, Path.cwd())
    elif alias_kind == 'dotdot':
        subdir = tmp_path / 'subdir'
        subdir.mkdir()
        output_path = subdir / '..' / database_path.name
    elif alias_kind == 'symlink':
        symlink_path = tmp_path / 'audit-alias-link.sqlite'
        symlink_path.symlink_to(database_path.name)
        output_path = symlink_path
    elif alias_kind == 'symlink_dir':
        linked_dir = tmp_path / 'linked-dir'
        linked_dir.symlink_to(tmp_path, target_is_directory=True)
        output_path = linked_dir / database_path.name
    else:
        hardlink_path = tmp_path / 'audit-alias-hardlink.sqlite'
        os.link(database_path, hardlink_path)
        output_path = hardlink_path

    with pytest.raises(ValueError, match='must differ from the business database path'):
        wrapper(database_path, output_path)
    assert database_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob('*.partial'))


def test_export_audit_connection_refuses_database_path_aliases(tmp_path) -> None:
    database_path = tmp_path / 'connection-alias.db'
    repository = BusinessRepository(str(database_path))
    try:
        _record(repository, 0)
    finally:
        repository.close()
    original_bytes = database_path.read_bytes()
    symlink_path = tmp_path / 'connection-alias-link.sqlite'
    symlink_path.symlink_to(database_path.name)
    connection = sqlite3.connect(database_path)
    try:
        for output_path in (database_path, symlink_path):
            with pytest.raises(ValueError, match='must differ from the business database path'):
                audit_module.export_audit_connection(connection, output_path)
            assert database_path.read_bytes() == original_bytes
        assert not list(tmp_path.glob('*.partial'))
    finally:
        connection.close()


def test_export_audit_connection_allows_in_memory_database(tmp_path) -> None:
    repository = BusinessRepository(':memory:')
    try:
        _record(repository, 0)
        output_path = tmp_path / 'in-memory-export.jsonl'
        report = audit_module.export_audit_connection(repository._connection, output_path)
        assert report['valid'] is True
        assert verify_audit_export_file(output_path)['valid'] is True
    finally:
        repository.close()


def test_repository_audit_outputs_refuse_database_path_aliases(tmp_path) -> None:
    database_path = tmp_path / 'repository-alias.db'
    repository = BusinessRepository(str(database_path))
    try:
        _record(repository, 0)
        original_bytes = database_path.read_bytes()
        alias_path = tmp_path / 'repository-alias-link.sqlite'
        alias_path.symlink_to(database_path.name)
        for output_path in (database_path, alias_path):
            with pytest.raises(ValueError, match='must differ from the business database path'):
                repository.export_audit_chain(output_path)
            with pytest.raises(ValueError, match='must differ from the business database path'):
                repository.create_audit_checkpoint(output_path)
            assert database_path.read_bytes() == original_bytes
        assert not list(tmp_path.glob('*.partial'))
    finally:
        repository.close()


def test_audit_cli_refuses_output_aliasing_database(tmp_path) -> None:
    database_path = tmp_path / 'audit-cli-alias.db'
    repository = BusinessRepository(str(database_path))
    try:
        _record(repository, 0)
    finally:
        repository.close()
    original_bytes = database_path.read_bytes()
    symlink_path = tmp_path / 'audit-cli-alias-link.sqlite'
    symlink_path.symlink_to(database_path.name)
    for argv in (
        ['export', '--database', str(database_path), '--output', str(symlink_path)],
        ['checkpoint', '--database', str(database_path), '--output', str(symlink_path)],
    ):
        with pytest.raises(SystemExit) as error:
            audit_module.main(argv)
        assert error.value.code == 2
    for command in ('export-audit', 'checkpoint-audit'):
        with pytest.raises(SystemExit) as error:
            retention_module.main(
                [command, '--database', str(database_path), '--output', str(database_path)]
            )
        assert error.value.code == 2
    assert database_path.read_bytes() == original_bytes
    assert not list(tmp_path.glob('*.partial'))


def test_audit_integrity_cli_reports_valid_and_invalid_chains(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    database_path = str(tmp_path / 'audit-cli.db')
    repository = BusinessRepository(database_path)
    try:
        _record(repository, 0)
        _record(repository, 1)
        checkpoint_path = tmp_path / 'cli-checkpoint.json'
        export_path = tmp_path / 'cli-export.jsonl'

        assert audit_module.main(['verify', '--database', database_path]) == 0
        assert json.loads(capsys.readouterr().out)['valid'] is True
        assert (
            audit_module.main(
                ['checkpoint', '--database', database_path, '--output', str(checkpoint_path)]
            )
            == 0
        )
        checkpoint = json.loads(capsys.readouterr().out)
        assert checkpoint['format'] == AUDIT_CHECKPOINT_FORMAT
        assert audit_module.main(['verify-checkpoint', '--input', str(checkpoint_path)]) == 0
        assert json.loads(capsys.readouterr().out)['valid'] is True
        assert (
            audit_module.main(
                [
                    'export',
                    '--database',
                    database_path,
                    '--output',
                    str(export_path),
                    '--checkpoint',
                    str(checkpoint_path),
                ]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)['valid'] is True
        assert (
            audit_module.main(
                ['verify-export', '--input', str(export_path), '--checkpoint', str(checkpoint_path)]
            )
            == 0
        )
        assert json.loads(capsys.readouterr().out)['valid'] is True

        # The retention CLI exposes the same read-only verification entrypoint
        # without requiring application settings when --database is explicit.
        assert retention_module.main(['verify-audit', '--database', database_path]) == 0
        assert json.loads(capsys.readouterr().out)['valid'] is True

        _tamper_event_details(repository, 1, {'tampered': True})
        assert audit_module.main(['verify', '--database', database_path]) == 1
        invalid = json.loads(capsys.readouterr().out)
        assert invalid['valid'] is False
        assert 'event_hash_mismatch' in _error_codes(invalid)
        assert retention_module.main(['verify-audit', '--database', database_path]) == 1
        assert json.loads(capsys.readouterr().out)['valid'] is False
    finally:
        repository.close()
