"""End-to-end checks for the isolated business recovery and queue replay drill."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sqlite3
import subprocess
import sys
import tarfile
from pathlib import Path
from types import ModuleType

import pytest

DRILL_SCRIPT = Path(__file__).resolve().parents[2] / 'scripts' / 'business_recovery_drill.py'


def _run_drill(
    work_root: Path, *extra: str
) -> tuple[subprocess.CompletedProcess[str], dict[str, object]]:
    evidence_path = work_root.parent / f'{work_root.name}-evidence.json'
    completed = subprocess.run(
        [
            sys.executable,
            str(DRILL_SCRIPT),
            '--work-root',
            str(work_root),
            '--json-out',
            str(evidence_path),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    evidence = json.loads(evidence_path.read_text()) if evidence_path.is_file() else {}
    return completed, evidence


def _load_drill_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location('business_recovery_drill', DRILL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_archive(path: Path, members: list[tuple[tarfile.TarInfo, bytes | None]]) -> None:
    with tarfile.open(path, 'w:gz') as archive:
        for info, data in members:
            archive.addfile(info, io.BytesIO(data) if data is not None else None)


def _file_info(name: str) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = 0
    return info


def _regular_file(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


def test_recovery_drill_passes_repeatedly_on_isolated_generated_data(tmp_path: Path) -> None:
    for run in ('first', 'second'):
        work_root = tmp_path / run
        work_root.mkdir()
        completed, evidence = _run_drill(work_root)

        assert completed.returncode == 0, completed.stderr
        assert evidence['status'] == 'passed'
        assert evidence['snapshot_verified'] is True
        assert evidence['source_unchanged'] is True
        assert evidence['work_root'] is None
        recovery = evidence['recovery']
        assert isinstance(recovery, dict)
        assert recovery['fresh_process'] is True
        assert recovery['workspace_verified'] is True
        assert recovery['lease_was_expired'] is True
        assert recovery['network_forbidden'] is True
        assert recovery['model_services_forbidden'] is True
        assert len(recovery['fixture_id']) == 32
        assert recovery['live_authorization']['synthetic_fixture'] is False
        assert (
            recovery['live_authorization']['actor_user_id']
            == recovery['live_authorization']['principal_user_id']
        )
        lease_replay = recovery['lease_replay']
        assert lease_replay['status'] == 'succeeded'
        assert lease_replay['attempt'] == 1
        assert lease_replay['stage'] == 'review'
        assert lease_replay['lease_reclaimed_events'] == 1
        assert lease_replay['sample_ids'] == ['lease-sample-0', 'lease-sample-1']
        assert recovery['terminal_reconcile']['domain_reconciled'] is True
        assert recovery['terminal_reconcile']['status'] == 'succeeded'
        assert recovery['fail_closed'] == {
            'revoked_principal': 'account_inactive',
            'missing_actor': 'missing_actor_identity',
        }
        assert recovery['duplicate_claim'] is False
        assert recovery['second_run_processed'] is False
        assert recovery['document_original_matches'] is True
        assert recovery['ingestion_witness_matches'] is True
        assert recovery['retention_archive']['records'] == 2


def test_recovery_drill_rejects_tampered_restore(tmp_path: Path) -> None:
    work_root = tmp_path / 'kept'
    work_root.mkdir()
    completed, evidence = _run_drill(work_root, '--keep')
    assert completed.returncode == 0, completed.stderr

    drill = _load_drill_module()
    drill_work = evidence['work_root']
    assert isinstance(drill_work, str)
    source = Path(drill_work) / 'source'
    restore = Path(drill_work) / 'restore'
    source_manifest = drill._tree_manifest(source)
    document = restore / 'documents' / 'drill-document-1.pdf'
    document.write_bytes(document.read_bytes() + b'tampered')

    with pytest.raises(drill.DrillError, match='does not match the source snapshot'):
        drill.verify_restored_tree(source, restore)
    # Rejection is read-only: the source tree keeps every original file.
    assert drill._tree_manifest(source) == source_manifest


def test_recovery_rejects_invalid_workspace_before_writing(tmp_path: Path) -> None:
    drill = _load_drill_module()
    workspace = tmp_path / 'not-a-drill-workspace'
    restore = workspace / 'restore'
    restore.mkdir(parents=True)
    database = restore / 'business.db'
    connection = sqlite3.connect(database)
    try:
        connection.execute('CREATE TABLE marker (value TEXT)')
        connection.execute("INSERT INTO marker VALUES ('original')")
        connection.commit()
    finally:
        connection.close()
    original = database.read_bytes()
    facts = workspace / 'facts.json'
    facts.write_text('{}\n')
    evidence = workspace / 'recovery-evidence.json'

    with pytest.raises(drill.DrillError, match='not a drill workspace'):
        drill._recover(restore, facts, evidence)
    assert database.read_bytes() == original
    assert not evidence.exists()

    # Even inside a drill-prefixed workspace, the facts file must be the fixed
    # child; an arbitrary facts path is rejected before touching the database.
    drill_workspace = tmp_path / f'{drill.DRILL_WORK_PREFIX}layout'
    drill_restore = drill_workspace / 'restore'
    drill_restore.mkdir(parents=True)
    drill_database = drill_restore / 'business.db'
    drill_database.write_bytes(original)
    with pytest.raises(drill.DrillError, match='facts must be'):
        drill._recover(
            drill_restore,
            tmp_path / 'facts.json',
            drill_workspace / 'recovery-evidence.json',
        )
    assert drill_database.read_bytes() == original


def test_recovery_manifest_rejects_files_shared_with_another_tree(tmp_path: Path) -> None:
    drill = _load_drill_module()
    original = tmp_path / 'outside.db'
    original.write_bytes(b'fixture bytes')
    tree = tmp_path / 'restore'
    tree.mkdir()
    (tree / 'business.db').hardlink_to(original)

    with pytest.raises(drill.DrillError, match='must not contain hard links'):
        drill._tree_manifest(tree)


@pytest.mark.parametrize(
    ('member', 'expected'),
    [
        (('escape', '../escape.txt'), 'escapes the destination'),
        (('link', 'symlink'), 'links are not accepted'),
        (('device', 'char'), 'unsupported archive member type'),
    ],
)
def test_restore_rejects_invalid_archive_members(
    tmp_path: Path, member: tuple[str, str], expected: str
) -> None:
    drill = _load_drill_module()
    archive_path = tmp_path / 'snapshot.tgz'
    kind, name = member
    if kind == 'escape':
        _write_archive(archive_path, [_regular_file(name, b'escape')])
    elif kind == 'link':
        info = _file_info(name)
        info.type = tarfile.SYMTYPE
        info.linkname = '/etc/passwd'
        _write_archive(archive_path, [(info, None)])
    else:
        info = _file_info(name)
        info.type = tarfile.CHRTYPE
        info.devmajor = 1
        info.devminor = 3
        _write_archive(archive_path, [(info, None)])

    destination = tmp_path / 'restore'
    with pytest.raises(drill.DrillError, match=expected):
        drill.restore_snapshot(archive_path, destination)
    assert not (tmp_path / 'escape.txt').exists()
    assert not destination.exists() or not any(destination.iterdir())


def test_restore_rejects_invalid_destination(tmp_path: Path) -> None:
    drill = _load_drill_module()
    archive_path = tmp_path / 'snapshot.tgz'
    _write_archive(archive_path, [_regular_file('data.txt', b'data')])

    nonempty = tmp_path / 'nonempty'
    nonempty.mkdir()
    existing = nonempty / 'existing.txt'
    existing.write_bytes(b'keep me')
    with pytest.raises(drill.DrillError, match='not empty'):
        drill.restore_snapshot(archive_path, nonempty)
    assert existing.read_bytes() == b'keep me'

    real = tmp_path / 'real'
    real.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(real)
    with pytest.raises(drill.DrillError, match='must not be a symlink'):
        drill.restore_snapshot(archive_path, link)
    assert not any(real.iterdir())

    file_destination = tmp_path / 'plain-file'
    file_destination.write_bytes(b'not a directory')
    with pytest.raises(drill.DrillError, match='not a directory'):
        drill.restore_snapshot(archive_path, file_destination)


def test_restore_rejects_tampered_archive_before_writing(tmp_path: Path) -> None:
    drill = _load_drill_module()
    original = b'verified drill content'
    expected_manifest = {
        'data.txt': {
            'sha256': hashlib.sha256(original).hexdigest(),
            'size': len(original),
        }
    }
    archive_path = tmp_path / 'snapshot.tgz'
    _write_archive(archive_path, [_regular_file('data.txt', b'tampered drill content')])
    archive_bytes = archive_path.read_bytes()

    destination = tmp_path / 'restore'
    with pytest.raises(drill.DrillError, match='does not match the source manifest'):
        drill.restore_snapshot(archive_path, destination, expected_manifest=expected_manifest)
    assert not destination.exists() or not any(destination.iterdir())
    assert archive_path.read_bytes() == archive_bytes
