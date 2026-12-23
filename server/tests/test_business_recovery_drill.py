"""End-to-end checks for the isolated business recovery and queue replay drill."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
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
        assert recovery['lease_was_expired'] is True
        assert recovery['network_forbidden'] is True
        assert recovery['model_services_forbidden'] is True
        lease_replay = recovery['lease_replay']
        assert lease_replay['status'] == 'succeeded'
        assert lease_replay['attempt'] == 1
        assert lease_replay['stage'] == 'review'
        assert lease_replay['lease_reclaimed_events'] == 1
        assert lease_replay['sample_ids'] == ['lease-sample-0', 'lease-sample-1']
        assert recovery['terminal_reconcile']['domain_reconciled'] is True
        assert recovery['terminal_reconcile']['status'] == 'succeeded'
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
    document = restore / 'documents' / 'drill-document-1.pdf'
    document.write_bytes(document.read_bytes() + b'tampered')

    with pytest.raises(drill.DrillError, match='does not match the source snapshot'):
        drill.verify_restored_tree(source, restore)
