from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'check_business_traceability.py'
SPEC = importlib.util.spec_from_file_location('business_traceability', SCRIPT)
assert SPEC and SPEC.loader
traceability = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(traceability)


def _make_repo(tmp_path: Path) -> Path:
    root = tmp_path / 'repo'
    files = {
        'README.md': '# repo\n',
        'spec/requirements.md': '# requirements\n',
        'src/app.py': '',
        'src/helper.py': '',
        'tests/test_app.py': '',
        'tests/helpers.py': '',
        'tests/test_app.txt': '',
        'tests/business_core/test_nested.py': '',
        'server/tests/test_server.py': '',
        'server/tests/test_server_int.py': '',
        'server/tests/helpers.py': '',
        'docs/test_fake.py': '',
        'frontend/package.json': '{"scripts": {"test": "node --test"}}\n',
        'frontend/tests/app.test.js': '',
        'frontend/tests/helpers.js': '',
        'frontend/src/app.test.js': '',
    }
    for relative, content in files.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8')
    return root


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        'id': 'FR-01',
        'type': 'functional',
        'title': 'sample',
        'status': 'partial',
        'implementation': ['src/app.py'],
        'tests': ['tests/test_app.py'],
        'gaps': 'pending',
    }
    entry.update(overrides)
    return entry


def _matrix(*entries: dict[str, Any]) -> dict[str, Any]:
    return {
        'schema_version': '1.0',
        'source': 'spec/requirements.md',
        'requirements': list(entries) or [_entry()],
    }


def test_traceability_matrix_has_unique_existing_references() -> None:
    matrix = traceability.load_matrix(ROOT / 'spec/business_requirements_traceability.json')

    assert traceability.validate_matrix(matrix, ROOT) == []
    assert len(matrix['requirements']) == 29
    report = traceability.render_markdown(matrix)
    assert '| ID | 类型 | 需求 | 状态 | API | 页面 | 数据契约/模型 | 测试 | 差距 |' in report
    assert report == (ROOT / 'spec/business_requirements_traceability.md').read_text(
        encoding='utf-8'
    )


def test_traceability_matrix_rejects_duplicate_ids(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    matrix = _matrix(
        _entry(id='FR-01', title='one', implementation=['src/app.py']),
        _entry(id='FR-01', title='two', implementation=['src/helper.py']),
    )

    errors = traceability.validate_matrix(matrix, root)

    assert any('duplicate requirement id FR-01' in error for error in errors)


def test_traceability_matrix_rejects_missing_references(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    matrix = _matrix(
        _entry(
            id='FR-X',
            implementation=['does/not/exist.py'],
            tests=['also/missing.py'],
        )
    )

    errors = traceability.validate_matrix(matrix, root)

    assert 'FR-X: referenced path does not exist: does/not/exist.py' in errors
    assert 'FR-X: referenced path does not exist: also/missing.py' in errors


def test_done_requirement_cannot_have_unresolved_gaps(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    matrix = _matrix(
        _entry(
            id='AC-99',
            type='acceptance',
            status='done',
            implementation=['src/app.py'],
            tests=['tests/test_app.py'],
            gaps='still pending',
        )
    )

    errors = traceability.validate_matrix(matrix, root)

    assert 'requirements[0].done requirements cannot have unresolved gaps' in errors


def test_traceability_rejects_empty_and_non_list_requirements(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    for invalid in ([], {}, None, 'FR-01'):
        matrix = {'source': 'spec/requirements.md', 'requirements': invalid}
        assert traceability.validate_matrix(matrix, root), invalid
    assert traceability.validate_matrix([], root) == ['matrix must be a JSON object']

    payloads = [
        [],
        {'source': 'spec/requirements.md', 'requirements': []},
        {'source': 'spec/requirements.md', 'requirements': {}},
        {'source': 'spec/requirements.md'},
    ]
    for payload in payloads:
        path = tmp_path / 'matrix.json'
        path.write_text(json.dumps(payload), encoding='utf-8')
        with pytest.raises(ValueError):
            traceability.load_matrix(path)


def test_traceability_rejects_malformed_fields_without_crashing(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    errors = traceability.validate_matrix(
        {'source': 'spec/requirements.md', 'requirements': ['not-an-object']}, root
    )
    assert 'requirements[0] must be an object' in errors

    missing = traceability.validate_matrix(
        {'source': 'spec/requirements.md', 'requirements': [{'id': 'FR-01'}]}, root
    )
    assert 'requirements[0] missing status' in missing
    assert 'requirements[0] missing implementation' in missing
    assert 'requirements[0] missing tests' in missing

    cases: list[tuple[dict[str, Any], str]] = [
        (_entry(status=['done']), 'requirements[0].status must be one of'),
        (_entry(status={'done': True}), 'requirements[0].status must be one of'),
        (_entry(status='unknown'), 'requirements[0].status must be one of'),
        (_entry(status=None), 'requirements[0].status must be one of'),
        (_entry(id=[]), 'requirements[0].id must be a non-empty string'),
        (_entry(id='   '), 'requirements[0].id must be a non-empty string'),
        (_entry(type=[]), 'requirements[0].type must be a non-empty string'),
        (_entry(title=''), 'requirements[0].title must be a non-empty string'),
        (
            _entry(implementation='src/app.py'),
            'implementation must be a list of repository paths',
        ),
        (_entry(implementation=[]), 'implementation must contain one or more paths'),
        (_entry(implementation=[123]), 'implementation must be a list of repository paths'),
        (_entry(tests='tests/test_app.py'), 'tests must be a list of repository paths'),
        (
            _entry(status='done', gaps='', tests=[]),
            'tests must contain one or more paths',
        ),
        (_entry(tests=['']), 'tests must be a list of repository paths'),
        (_entry(gaps=['pending']), 'requirements[0].gaps must be a string'),
    ]
    for entry, expected in cases:
        errors = traceability.validate_matrix(_matrix(entry), root)
        assert any(expected in error for error in errors), (entry, errors)


def test_traceability_rejects_missing_or_invalid_source(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    base = _matrix()
    for source in (None, '', '   ', ['spec/requirements.md']):
        errors = traceability.validate_matrix({**base, 'source': source}, root)
        assert any('source' in error for error in errors), (source, errors)

    missing = dict(base)
    del missing['source']
    assert any('source' in error for error in traceability.validate_matrix(missing, root))

    for source, expected in (
        ('../outside.md', 'must stay within repository'),
        ('spec/missing.md', 'referenced path does not exist'),
        (str(root / 'spec' / 'requirements.md'), 'must stay within repository'),
    ):
        errors = traceability.validate_matrix({**base, 'source': source}, root)
        assert any(expected in error for error in errors), (source, errors)


def test_traceability_rejects_missing_non_regular_and_escaping_paths(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    outside_dir = tmp_path / 'outside'
    outside_dir.mkdir()
    outside_file = outside_dir / 'outside.py'
    outside_file.write_text('', encoding='utf-8')
    (root / 'src' / 'link_out.py').symlink_to(outside_file)
    (root / 'src' / 'link_in.py').symlink_to(root / 'src' / 'app.py')
    (root / 'src' / 'broken.py').symlink_to(root / 'src' / 'missing.py')
    (root / 'src' / 'link_dir').symlink_to(outside_dir)
    invalid_cases = [
        ('../outside.py', 'must stay within repository'),
        ('src/../src/app.py', 'must stay within repository'),
        (str(root / 'src' / 'app.py'), 'must stay within repository'),
        ('src/link_out.py', 'must stay within repository'),
        ('src/link_dir', 'must stay within repository'),
        ('src/link_dir/outside.py', 'must stay within repository'),
        ('src/broken.py', 'does not exist'),
        ('src/missing.py', 'does not exist'),
        ('src', 'must be a regular file'),
        ('src/app.py\0', 'does not exist'),
    ]
    for index, (reference, expected) in enumerate(invalid_cases):
        matrix = _matrix(_entry(id=f'FR-{index}', implementation=[reference]))
        errors = traceability.validate_matrix(matrix, root)
        assert any(expected in error for error in errors), (reference, errors)

    valid = _matrix(_entry(implementation=['src/app.py', 'src/link_in.py']))
    assert traceability.validate_matrix(valid, root) == []


def test_traceability_rejects_unrecognized_test_evidence(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    (root / 'tests' / 'test_link.py').symlink_to(root / 'tests' / 'helpers.py')
    invalid = [
        'README.md',
        'src/app.py',
        'tests/helpers.py',
        'tests/test_app.txt',
        'docs/test_fake.py',
        'server/tests/helpers.py',
        'frontend/tests/helpers.js',
        'frontend/src/app.test.js',
        'tests/test_link.py',
    ]
    for index, reference in enumerate(invalid):
        matrix = _matrix(_entry(id=f'FR-BAD-{index}', tests=[reference]))
        errors = traceability.validate_matrix(matrix, root)
        assert any(
            'test reference must be a recognized repository test file' in error for error in errors
        ), (reference, errors)


def test_traceability_accepts_repository_test_path_conventions(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    matrix = _matrix(
        _entry(
            implementation=['src/app.py', 'src/helper.py'],
            tests=[
                'tests/test_app.py',
                'tests/business_core/test_nested.py',
                'server/tests/test_server.py',
                'server/tests/test_server_int.py',
                'frontend/tests/app.test.js',
                'frontend/package.json',
            ],
        )
    )

    assert traceability.validate_matrix(matrix, root) == []


def test_traceability_requires_test_file_beside_runner_manifest(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    matrix = _matrix(_entry(status='done', gaps='', tests=['frontend/package.json']))

    assert traceability.validate_matrix(matrix, root) == [
        'FR-01: tests must include at least one repository test file'
    ]


def test_traceability_rejects_documentation_as_implementation(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)
    invalid = ['README.md', 'frontend/package.json', 'tests/test_app.py']
    for index, reference in enumerate(invalid):
        matrix = _matrix(_entry(id=f'FR-DOC-{index}', implementation=[reference]))
        errors = traceability.validate_matrix(matrix, root)
        assert any(
            'implementation reference must be a repository source file' in error for error in errors
        ), (reference, errors)


def test_traceability_requires_evidence_by_status(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)

    done_errors = traceability.validate_matrix(
        _matrix(
            _entry(
                id='AC-1', type='acceptance', status='done', gaps='', implementation=[], tests=[]
            )
        ),
        root,
    )
    assert 'requirements[0].implementation must contain one or more paths' in done_errors
    assert 'requirements[0].tests must contain one or more paths' in done_errors

    for status in ('planned', 'future'):
        matrix = _matrix(
            _entry(id=f'FR-{status}', status=status, implementation=[], tests=[], gaps='queued')
        )
        assert traceability.validate_matrix(matrix, root) == [], status

    partial_errors = traceability.validate_matrix(
        _matrix(_entry(id='FR-P', status='partial', implementation=[], gaps='pending')), root
    )
    assert 'requirements[0].implementation must contain one or more paths' in partial_errors

    partial_without_tests = _matrix(_entry(id='FR-P2', status='partial', tests=[], gaps='pending'))
    assert traceability.validate_matrix(partial_without_tests, root) == []


def test_traceability_rejects_duplicate_paths_and_unknown_fields(tmp_path: Path) -> None:
    root = _make_repo(tmp_path)

    duplicate_implementation = traceability.validate_matrix(
        _matrix(_entry(implementation=['src/app.py', 'src/app.py'])), root
    )
    assert (
        'requirements[0].implementation contains duplicate path: src/app.py'
        in duplicate_implementation
    )

    duplicate_tests = traceability.validate_matrix(
        _matrix(_entry(tests=['tests/test_app.py', 'tests/test_app.py'])), root
    )
    assert 'requirements[0].tests contains duplicate path: tests/test_app.py' in duplicate_tests

    unknown_field = traceability.validate_matrix(_matrix(_entry(owner='someone')), root)
    assert 'requirements[0] has unknown field owner' in unknown_field

    unknown_matrix_field = traceability.validate_matrix({**_matrix(), 'extra': True}, root)
    assert 'matrix has unknown field extra' in unknown_matrix_field


def test_traceability_markdown_escapes_html_and_backticks() -> None:
    matrix = {
        'source': 'spec/requirements.md',
        'requirements': [
            {
                'id': 'FR-`1',
                'type': 'functional',
                'title': '<script>alert(1)</script> & `unmatched',
                'status': 'partial',
                'implementation': ['src/app.py'],
                'tests': ['tests/test_app.py'],
                'gaps': 'see <b>bold</b> and `code`',
            },
            {
                'id': 'FR-2',
                'type': 'functional',
                'title': 'backtick path',
                'status': 'partial',
                'implementation': ['frontend/src/weird`.jsx'],
                'tests': ['tests/test_`odd`.py'],
                'gaps': '',
            },
        ],
    }

    report = traceability.render_markdown(matrix)

    assert '<script>' not in report
    assert '<b>' not in report
    assert '&lt;script&gt;alert(1)&lt;/script&gt; &amp; \\`unmatched' in report
    # Balanced backticks are intentional Markdown and stay as inline code.
    assert 'see &lt;b&gt;bold&lt;/b&gt; and `code`' in report
    assert '``frontend/src/weird`.jsx``' in report
    assert '``tests/test_`odd`.py``' in report


def test_traceability_markdown_escapes_table_control_characters() -> None:
    matrix = {
        'source': 'spec|requirements\n.md',
        'requirements': [
            {
                'id': 'FR-|1',
                'type': 'functional|type',
                'title': 'pipe | title\nline two\r\nline three\ttab\x00nul\\path',
                'status': 'partial',
                'implementation': [
                    'server/graph_service/business/a|b_router.py',
                    'frontend/src/line\npage.jsx',
                    'server/graph_service/business|x/models.py',
                ],
                'tests': ['tests/test_|x.py'],
                'gaps': 'gap | text\nnext line\u2028separator',
            }
        ],
    }
    report = traceability.render_markdown(matrix)

    assert report.endswith('\n')
    assert '| ID | 类型 | 需求 | 状态 | API | 页面 | 数据契约/模型 | 测试 | 差距 |' in report
    for control in ('\r', '\t', '\x00', '\u2028', '\u2029'):
        assert control not in report
    assert len(report.split('\n')) == 15
    assert '`FR-\\|1`' in report
    assert 'functional\\|type' in report
    assert 'pipe \\| title<br>line two<br>line three&#x9;tab&#x0;nul\\\\path' in report
    assert '`server/graph_service/business/a\\|b_router.py`' in report
    assert '`frontend/src/line<br>page.jsx`' in report
    assert '`server/graph_service/business\\|x/models.py`' in report
    assert '`tests/test_\\|x.py`' in report
    assert 'gap \\| text<br>next line<br>separator' in report
    assert '来源规格：`spec\\|requirements<br>.md`。' in report
