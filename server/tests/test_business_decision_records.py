from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'check_business_decision_records.py'
SPEC = importlib.util.spec_from_file_location('business_decision_records', SCRIPT)
assert SPEC and SPEC.loader
decisions = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(decisions)


def _make_repo(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    files = {
        'spec/business_decisions.md': (
            '# decisions\n\nDEC-0.2-DEPLOYMENT DEC-0.3-STORAGE DEC-0.4-SCOPE\n'
            'DEC-0.5-DOCUMENTS DEC-0.2-IDENTITY DEC-0.6-LLM DEC-0.7-OPENUI\n'
            'DEC-0.8-TRAINING DEC-0.9-COVERAGE DEC-0.10-RETENTION DEC-0.11-MODULES\n'
        ),
        'spec/business_requirements_traceability.json': json.dumps(
            {
                'schema_version': '1.0',
                'source': 'spec/business_decisions.md',
                'requirements': [
                    {'id': 'FR-01'},
                    {'id': 'AC-01'},
                ],
            }
        ),
        'spec/deployment.md': '# deployment\n',
        'src/app.py': '',
        'tests/test_app.py': '',
        'frontend/tests/app.test.js': '',
    }
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')
    return root


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'id': 'DEC-0.3-STORAGE',
        'todo_id': '0.3',
        'category': 'storage',
        'title': 'storage baseline',
        'status': 'decided_pending_signoff',
        'owner_roles': ['architecture_owner'],
        'decision': 'Use SQLite and local persistent volumes for first release.',
        'acceptance_criteria': ['Recovery drill passes.'],
        'deferred': ['Object storage is deferred.'],
        'evidence': ['spec/deployment.md'],
        'tests': ['tests/test_app.py'],
        'requirement_refs': ['FR-01'],
    }
    entry.update(overrides)
    return entry


def _payload(records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        'schema_version': '1.0',
        'source': 'spec/business_decisions.md',
        'matrix': 'spec/business_requirements_traceability.json',
        'decision_scope': 'TODO 0.2-0.11',
        'signoff_policy': 'Implementation baseline only; sign-off pending.',
        'records': records if records is not None else [_entry()],
    }


def test_repository_decision_records_are_consistent_and_pending_signoff() -> None:
    payload = decisions.load_records(ROOT / 'spec' / 'business_decision_records.json')

    assert decisions.validate_records(payload, ROOT) == []
    assert len(payload['records']) == 11
    assert all(record['status'] == 'decided_pending_signoff' for record in payload['records'])
    assert {record['category'] for record in payload['records']} >= (decisions.REQUIRED_CATEGORIES)
    assert {record['todo_id'] for record in payload['records']} == decisions.TODO_IDS


def test_decision_records_reject_duplicate_and_missing_coverage(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    errors = decisions.validate_records(
        _payload([_entry(), _entry(id='DEC-0.3-STORAGE', title='other')]), root
    )

    assert 'duplicate decision record id DEC-0.3-STORAGE' in errors
    assert 'duplicate decision category storage' in errors
    assert 'missing required decision category: deployment' in errors
    assert 'missing decision record for TODO 0.2' in errors


def test_decision_records_reject_invalid_fields_and_unknown_references(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    payload = _payload(
        [
            _entry(
                id='DEC-0.3-STORAGE-EXTRA',
                category='unknown_category',
                todo_id='0.99',
                status='approved',
                decision='   ',
                acceptance_criteria=[],
                deferred=[],
                owner_roles='architecture_owner',
                evidence=['missing.md'],
                tests=['spec/deployment.md'],
                requirement_refs=['FR-99'],
            )
        ]
    )
    errors = decisions.validate_records(payload, root)

    assert any('must match DEC-<todo>-<CATEGORY>' in error for error in errors)
    for expected in (
        'DEC-0.3-STORAGE-EXTRA.todo_id must be one of',
        'DEC-0.3-STORAGE-EXTRA.category must be one of',
        'DEC-0.3-STORAGE-EXTRA.status must be one of',
        'DEC-0.3-STORAGE-EXTRA.decision must be a non-empty string',
        'DEC-0.3-STORAGE-EXTRA.acceptance_criteria must contain one or more strings',
        'DEC-0.3-STORAGE-EXTRA.deferred must contain one or more strings',
        'DEC-0.3-STORAGE-EXTRA.owner_roles must be a list of non-empty strings',
        'DEC-0.3-STORAGE-EXTRA: referenced path does not exist: missing.md',
        'DEC-0.3-STORAGE-EXTRA.tests must reference a recognized test file: spec/deployment.md',
        'DEC-0.3-STORAGE-EXTRA.requirement_refs references unknown requirement: FR-99',
    ):
        assert any(expected in error for error in errors), (expected, errors)


def test_decision_records_require_source_and_matrix_references(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    errors = decisions.validate_records(
        _payload([_entry(id='DEC-0.4-OTHER')]),
        root,
    )
    assert 'DEC-0.4-OTHER is not referenced by spec/business_decisions.md' in errors
    assert 'DEC-0.4-OTHER.id must start with DEC-0.3-' in errors

    missing_source = {**_payload(), 'source': 'spec/missing.md'}
    assert any(
        'referenced path does not exist' in error
        for error in decisions.validate_records(missing_source, root)
    )
    wrong_scope = {**_payload(), 'decision_scope': 'TODO 0.1'}
    assert "decision records.decision_scope must be 'TODO 0.2-0.11'" in (
        decisions.validate_records(wrong_scope, root)
    )


def test_signed_off_requires_explicit_signer_date_and_evidence(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    pending_with_signoff = _entry(signoff={'signed_by': 'x', 'signed_at': '2026-01-01'})
    errors = decisions.validate_records(_payload([pending_with_signoff]), root)
    assert 'DEC-0.3-STORAGE has unknown field signoff' in errors

    signed = _entry(
        status='signed_off',
        signoff={
            'signed_by': 'architecture owner',
            'signed_at': '2026-12-29',
            'evidence': 'spec/deployment.md',
        },
    )
    signed_errors = decisions.validate_records(_payload([signed]), root)
    assert not any('signoff' in error for error in signed_errors)

    invalid = _entry(status='signed_off', signoff={'signed_at': '29-12-2026'})
    invalid_errors = decisions.validate_records(_payload([invalid]), root)
    assert 'DEC-0.3-STORAGE.signoff missing evidence' in invalid_errors
    assert 'DEC-0.3-STORAGE.signoff missing signed_by' in invalid_errors
    assert 'DEC-0.3-STORAGE.signoff.signed_at must be YYYY-MM-DD' in invalid_errors


@pytest.mark.parametrize(
    'mutate, expected',
    [
        (lambda payload: payload.pop('records'), 'must contain a records list'),
        (lambda payload: payload.update(records=[]), 'must not be empty'),
        (lambda payload: payload.update(extra=True), 'has unknown field extra'),
        (lambda payload: payload.update(schema_version='2.0'), 'schema_version must be'),
        (lambda payload: payload.update(signoff_policy=''), 'signoff_policy must be'),
    ],
)
def test_decision_records_reject_malformed_payloads(
    tmp_path: Path, mutate: Any, expected: str
) -> None:
    root = _make_repo(tmp_path)
    payload = _payload()
    mutate(payload)

    errors = decisions.validate_records(payload, root)
    assert any(expected in error for error in errors), errors
