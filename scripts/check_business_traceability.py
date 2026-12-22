#!/usr/bin/env python3
"""Validate and render the business requirements traceability matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ALLOWED_STATUSES = {'done', 'partial', 'planned', 'future'}
REQUIRED_FIELDS = {'id', 'type', 'title', 'status', 'implementation', 'tests', 'gaps'}
TEST_MANIFEST = 'frontend/package.json'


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
        if not isinstance(status, str) or status not in ALLOWED_STATUSES:
            errors.append(f'{prefix}.status must be one of {sorted(ALLOWED_STATUSES)}')
        elif status == 'done' and item.get('gaps'):
            errors.append(f'{prefix}.done requirements cannot have unresolved gaps')
        for field in ('implementation', 'tests'):
            values = item.get(field)
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(value, str) and value.strip() for value in values)
            ):
                errors.append(f'{prefix}.{field} must contain one or more paths')
                continue
            has_test_file = False
            for value in values:
                resolved, reference_errors = _resolve_reference(value, root, reference_owner)
                errors.extend(reference_errors)
                if resolved is None or field != 'tests':
                    continue
                lexical_path = Path(value).as_posix()
                resolved_path = resolved.relative_to(root).as_posix()
                if _is_recognized_test_path(lexical_path) and _is_recognized_test_path(
                    resolved_path
                ):
                    has_test_file = True
                elif lexical_path != TEST_MANIFEST or resolved_path != TEST_MANIFEST:
                    errors.append(
                        f'{reference_owner}: test reference must be a recognized '
                        f'repository test file: {value}'
                    )
            if field == 'tests' and not has_test_file:
                errors.append(
                    f'{reference_owner}: tests must include at least one repository test file'
                )
        if not isinstance(item.get('gaps'), str):
            errors.append(f'{prefix}.gaps must be a string')
    return errors


def _escape_markdown_cell(value: str) -> str:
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
        elif ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F:
            escaped.append(f'&#x{ord(char):X};')
        else:
            escaped.append(char)
        index += 1
    return ''.join(escaped)


def render_markdown(matrix: dict[str, Any]) -> str:
    source = _escape_markdown_cell(f'`{matrix.get("source", "")}`')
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
                'repository.py',
                'jobs.py',
                'generation.py',
                'exports.py',
                'document_store.py',
                'page_enrichment.py',
                'provenance.py',
            }
        ]
        api_text = '<br>'.join(_escape_markdown_cell(f'`{value}`') for value in api) or '无'
        page_text = '<br>'.join(_escape_markdown_cell(f'`{value}`') for value in pages) or '无'
        model_text = (
            '<br>'.join(_escape_markdown_cell(f'`{value}`') for value in data_models) or '无'
        )
        test_text = '<br>'.join(_escape_markdown_cell(f'`{value}`') for value in item['tests'])
        gap = _escape_markdown_cell(item['gaps']) or '无'
        identifier = _escape_markdown_cell(f'`{item["id"]}`')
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
