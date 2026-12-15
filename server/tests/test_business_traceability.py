from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'check_business_traceability.py'
SPEC = importlib.util.spec_from_file_location('business_traceability', SCRIPT)
assert SPEC and SPEC.loader
traceability = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(traceability)


def test_traceability_matrix_has_unique_existing_references() -> None:
    matrix = traceability.load_matrix(ROOT / 'spec/business_requirements_traceability.json')

    assert traceability.validate_matrix(matrix, ROOT) == []
    assert len(matrix['requirements']) == 29
    report = traceability.render_markdown(matrix)
    assert '| ID | 类型 | 需求 | 状态 | API | 页面 | 数据契约/模型 | 测试 | 差距 |' in report


def test_traceability_matrix_rejects_duplicate_ids() -> None:
    matrix = {
        'requirements': [
            {
                'id': 'FR-01',
                'type': 'functional',
                'title': 'one',
                'status': 'partial',
                'implementation': ['README.md'],
                'tests': ['README.md'],
                'gaps': 'pending',
            },
            {
                'id': 'FR-01',
                'type': 'functional',
                'title': 'two',
                'status': 'partial',
                'implementation': ['README.md'],
                'tests': ['README.md'],
                'gaps': 'pending',
            },
        ]
    }

    errors = traceability.validate_matrix(matrix, ROOT)

    assert any('duplicate requirement id FR-01' in error for error in errors)


def test_traceability_matrix_rejects_missing_references() -> None:
    matrix = {
        'requirements': [
            {
                'id': 'FR-X',
                'type': 'functional',
                'title': 'missing',
                'status': 'planned',
                'implementation': ['does/not/exist.py'],
                'tests': ['also/missing.py'],
                'gaps': 'pending',
            }
        ]
    }

    errors = traceability.validate_matrix(matrix, ROOT)

    assert 'FR-X: referenced path does not exist: does/not/exist.py' in errors
    assert 'FR-X: referenced path does not exist: also/missing.py' in errors


def test_done_requirement_cannot_have_unresolved_gaps() -> None:
    matrix = {
        'requirements': [
            {
                'id': 'AC-99',
                'type': 'acceptance',
                'title': 'inconsistent status',
                'status': 'done',
                'implementation': ['README.md'],
                'tests': ['README.md'],
                'gaps': 'still pending',
            }
        ]
    }

    errors = traceability.validate_matrix(matrix, ROOT)

    assert 'requirements[0].done requirements cannot have unresolved gaps' in errors
