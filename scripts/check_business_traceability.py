#!/usr/bin/env python3
"""Validate and render the business requirements traceability matrix."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_STATUSES = {'done', 'partial', 'planned', 'future'}
REQUIRED_FIELDS = {'id', 'type', 'title', 'status', 'implementation', 'tests', 'gaps'}
MATRIX_FIELDS = {'schema_version', 'source', 'requirements'}
# A requirement only needs evidence that matches its status: finished work must
# point at implementation and tests, partially built work must point at the code
# it already has, and planned or deferred work may legitimately have no
# implementation or tests yet.
STATUS_REQUIRED_EVIDENCE = {
    'done': ('implementation', 'tests'),
    'partial': ('implementation',),
    'planned': (),
    'future': (),
}
TEST_MANIFEST = 'frontend/package.json'
# Implementation references must name shippable source, never documentation,
# data or test files. The suffixes cover the business application and the graph
# core it depends on.
IMPLEMENTATION_SUFFIXES = {
    '.css',
    '.js',
    '.jsx',
    '.py',
    '.sh',
    '.sql',
    '.ts',
    '.tsx',
    '.yaml',
    '.yml',
}
NON_SOURCE_DIRECTORY_NAMES = {'__tests__', 'test', 'tests', 'testing'}
TEST_FILE_SUFFIXES = ('.test.js', '.test.jsx', '.test.ts', '.test.tsx')
BACKTICK_RUN = re.compile(r'`+')


def load_matrix(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        matrix = json.load(handle)
    if not isinstance(matrix, dict):
        raise ValueError('matrix must be a JSON object')
    requirements = matrix.get('requirements')
    if not isinstance(requirements, list):
        raise ValueError('matrix must contain a requirements list')
    if not requirements:
        raise ValueError('matrix requirements must not be empty')
    return matrix


def _is_recognized_implementation_path(path: str) -> bool:
    parts = Path(path).parts
    if not parts:
        return False
    name = parts[-1]
    if any(part in NON_SOURCE_DIRECTORY_NAMES for part in parts[:-1]):
        return False
    if name.startswith('test_') or name.endswith(TEST_FILE_SUFFIXES):
        return False
    return Path(name).suffix in IMPLEMENTATION_SUFFIXES


def _is_recognized_test_path(path: str) -> bool:
    name = path.rsplit('/', maxsplit=1)[-1]
    if path.startswith(('tests/', 'server/tests/')):
        return name.startswith('test_') and name.endswith('.py')
    if path.startswith('frontend/tests/'):
        return name.endswith('.test.js')
    return False


def _resolve_reference(value: str, root: Path, owner: str) -> tuple[Path | None, list[str]]:
    referenced_path = Path(value)
    if referenced_path.is_absolute() or '..' in referenced_path.parts:
        return None, [f'{owner}: reference must stay within repository: {value}']
    try:
        resolved = (root / referenced_path).resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None, [f'{owner}: referenced path does not exist: {value}']
    if not resolved.is_relative_to(root):
        return None, [f'{owner}: reference must stay within repository: {value}']
    try:
        is_file = resolved.is_file()
    except OSError:
        is_file = False
    if not is_file:
        return None, [f'{owner}: referenced path must be a regular file: {value}']
    return resolved, []


def validate_matrix(matrix: Any, root: Path) -> list[str]:
    if not isinstance(matrix, dict):
        return ['matrix must be a JSON object']
    requirements = matrix.get('requirements')
    if not isinstance(requirements, list):
        return ['matrix must contain a requirements list']
    if not requirements:
        return ['matrix requirements must not be empty']

    errors: list[str] = []
    root = root.resolve()
    errors.extend(
        f'matrix has unknown field {field}' for field in sorted(set(matrix) - MATRIX_FIELDS)
    )
    source = matrix.get('source')
    if not isinstance(source, str) or not source.strip():
        errors.append('matrix.source must be a non-empty string')
    else:
        _, source_errors = _resolve_reference(source, root, 'matrix.source')
        errors.extend(source_errors)

    seen: set[str] = set()
    for index, item in enumerate(requirements):
        prefix = f'requirements[{index}]'
        if not isinstance(item, dict):
            errors.append(f'{prefix} must be an object')
            continue
        errors.extend(
            f'{prefix} has unknown field {field}' for field in sorted(set(item) - REQUIRED_FIELDS)
        )
        missing = REQUIRED_FIELDS - item.keys()
        errors.extend(f'{prefix} missing {field}' for field in sorted(missing))
        identifier = item.get('id')
        if not isinstance(identifier, str) or not identifier.strip():
            errors.append(f'{prefix}.id must be a non-empty string')
            reference_owner = prefix
        elif identifier in seen:
            errors.append(f'duplicate requirement id {identifier}')
            reference_owner = identifier
        else:
            seen.add(identifier)
            reference_owner = identifier
        for field in ('type', 'title'):
            value = item.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f'{prefix}.{field} must be a non-empty string')
        status = item.get('status')
        required_evidence: tuple[str, ...] = ()
        if not isinstance(status, str) or status not in ALLOWED_STATUSES:
            errors.append(f'{prefix}.status must be one of {sorted(ALLOWED_STATUSES)}')
        else:
            required_evidence = STATUS_REQUIRED_EVIDENCE[status]
            if status == 'done' and item.get('gaps'):
                errors.append(f'{prefix}.done requirements cannot have unresolved gaps')
        for field in ('implementation', 'tests'):
            values = item.get(field)
            if not isinstance(values, list) or not all(
                isinstance(value, str) and value.strip() for value in values
            ):
                errors.append(f'{prefix}.{field} must be a list of repository paths')
                continue
            if field in required_evidence and not values:
                errors.append(f'{prefix}.{field} must contain one or more paths')
                continue
            seen_values: set[str] = set()
            has_test_file = False
            for value in values:
                if value in seen_values:
                    errors.append(f'{prefix}.{field} contains duplicate path: {value}')
                    continue
                seen_values.add(value)
                resolved, reference_errors = _resolve_reference(value, root, reference_owner)
                errors.extend(reference_errors)
                if resolved is None:
                    continue
                lexical_path = Path(value).as_posix()
                resolved_path = resolved.relative_to(root).as_posix()
                if field == 'implementation':
                    if not (
                        _is_recognized_implementation_path(lexical_path)
                        and _is_recognized_implementation_path(resolved_path)
                    ):
                        errors.append(
                            f'{reference_owner}: implementation reference must be a '
                            f'repository source file: {value}'
                        )
                    continue
                if _is_recognized_test_path(lexical_path) and _is_recognized_test_path(
                    resolved_path
                ):
                    has_test_file = True
                elif lexical_path != TEST_MANIFEST or resolved_path != TEST_MANIFEST:
                    errors.append(
                        f'{reference_owner}: test reference must be a recognized '
                        f'repository test file: {value}'
                    )
            if field == 'tests' and values and not has_test_file:
                errors.append(
                    f'{reference_owner}: tests must include at least one repository test file'
                )
        if not isinstance(item.get('gaps'), str):
            errors.append(f'{prefix}.gaps must be a string')
    return errors


def _escape_cell_content(value: str) -> str:
    escaped: list[str] = []
    index = 0
    while index < len(value):
        char = value[index]
        if char == '\r':
            if index + 1 < len(value) and value[index + 1] == '\n':
                index += 2
            else:
                index += 1
            escaped.append('<br>')
            continue
        if char in {'\n', '\u2028', '\u2029'}:
            escaped.append('<br>')
        elif char == '|':
            escaped.append('\\|')
        elif char == '\\':
            escaped.append('\\\\')
        elif char == '&':
            escaped.append('&amp;')
        elif char == '<':
            escaped.append('&lt;')
        elif char == '>':
            escaped.append('&gt;')
        elif ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F:
            escaped.append(f'&#x{ord(char):X};')
        else:
            escaped.append(char)
        index += 1
    return ''.join(escaped)


def _escape_markdown_cell(value: str) -> str:
    escaped = _escape_cell_content(value)
    run_counts = Counter(len(run) for run in BACKTICK_RUN.findall(escaped))
    if all(count % 2 == 0 for count in run_counts.values()):
        # Balanced runs are intentional inline code written by the matrix
        # author; leave them so the checked-in report stays readable.
        return escaped

    def replace(match: re.Match[str]) -> str:
        run = match.group(0)
        if run_counts[len(run)] % 2 == 0:
            return run
        return ''.join('\\`' for _ in run)

    return BACKTICK_RUN.sub(replace, escaped)


def _code_span(value: str) -> str:
    escaped = _escape_cell_content(value)
    longest_run = max((len(run) for run in BACKTICK_RUN.findall(escaped)), default=0)
    fence = '`' * (longest_run + 1)
    padding = ' ' if escaped.startswith(('`', ' ')) or escaped.endswith(('`', ' ')) else ''
    return f'{fence}{padding}{escaped}{padding}{fence}'


def render_markdown(matrix: dict[str, Any]) -> str:
    source = _code_span(str(matrix.get('source', '')))
    lines = [
        '# 业务需求追踪矩阵',
        '',
        f'来源规格：{source}。',
        '',
        '| ID | 类型 | 需求 | 状态 | API | 页面 | 数据契约/模型 | 测试 | 差距 |',
        '| --- | --- | --- | --- | --- | --- | --- | --- | --- |',
    ]
    for item in matrix['requirements']:
        implementation = item['implementation']
        api = [
            value
            for value in implementation
            if value.startswith('server/')
            and value.endswith(('router.py', 'documents_router.py', 'graph_router.py'))
        ]
        pages = [value for value in implementation if value.startswith('frontend/')]
        data_models = [
            value
            for value in implementation
            if value.startswith('server/')
            and value.rsplit('/', maxsplit=1)[-1]
            in {
                'models.py',
                'scenario_schema.py',
                'repository.py',
                'chain_rubrics.py',
                'jobs.py',
                'generation.py',
                'exports.py',
                'audit_integrity.py',
                'document_store.py',
                'page_enrichment.py',
                'provenance.py',
                'governance.py',
            }
        ]
        api_text = '<br>'.join(_code_span(value) for value in api) or '无'
        page_text = '<br>'.join(_code_span(value) for value in pages) or '无'
        model_text = '<br>'.join(_code_span(value) for value in data_models) or '无'
        test_text = '<br>'.join(_code_span(value) for value in item['tests'])
        gap = _escape_markdown_cell(item['gaps']) or '无'
        identifier = _code_span(item['id'])
        requirement_type = _escape_markdown_cell(item['type'])
        title = _escape_markdown_cell(item['title'])
        status = _escape_markdown_cell(item['status'])
        lines.append(
            f'| {identifier} | {requirement_type} | {title} | {status} | '
            f'{api_text} | {page_text} | {model_text} | {test_text} | {gap} |'
        )
    lines.extend(
        [
            '',
            '状态含义：`done` 已有实现和测试证据，`partial` 已有部分实现但仍有差距，',
            '`planned` 已规划但尚无实现证据，`future` 属于延期能力。',
            '',
            'API、页面和数据契约/模型列按实现路径分类；`无` 表示尚无对应实现路径。',
            '',
            '该矩阵由 `scripts/check_business_traceability.py` 校验。',
        ]
    )
    return '\n'.join(lines) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--matrix',
        type=Path,
        default=Path('spec/business_requirements_traceability.json'),
    )
    parser.add_argument('--root', type=Path, default=Path('.'))
    parser.add_argument('--write', type=Path, help='write the generated Markdown report')
    args = parser.parse_args()

    try:
        matrix = load_matrix(args.matrix)
        errors = validate_matrix(matrix, args.root.resolve())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f'traceability check failed: {error}', file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(f'error: {error}', file=sys.stderr)
        return 1
    if args.write:
        args.write.write_text(render_markdown(matrix), encoding='utf-8')
    print(f'validated {len(matrix["requirements"])} requirements')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
