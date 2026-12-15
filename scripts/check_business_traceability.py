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


def load_matrix(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        matrix = json.load(handle)
    if not isinstance(matrix, dict) or not isinstance(matrix.get('requirements'), list):
        raise ValueError('matrix must contain a requirements list')
    return matrix


def validate_matrix(matrix: dict[str, Any], root: Path) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(matrix['requirements']):
        prefix = f'requirements[{index}]'
        if not isinstance(item, dict):
            errors.append(f'{prefix} must be an object')
            continue
        missing = REQUIRED_FIELDS - item.keys()
        errors.extend(f'{prefix} missing {field}' for field in sorted(missing))
        identifier = item.get('id')
        if not isinstance(identifier, str) or not identifier:
            errors.append(f'{prefix}.id must be a non-empty string')
        elif identifier in seen:
            errors.append(f'duplicate requirement id {identifier}')
        else:
            seen.add(identifier)
        status = item.get('status')
        if status not in ALLOWED_STATUSES:
            errors.append(f'{prefix}.status must be one of {sorted(ALLOWED_STATUSES)}')
        if status == 'done' and item.get('gaps'):
            errors.append(f'{prefix}.done requirements cannot have unresolved gaps')
        for field in ('implementation', 'tests'):
            values = item.get(field)
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(value, str) and value for value in values)
            ):
                errors.append(f'{prefix}.{field} must contain one or more paths')
                continue
            for value in values:
                referenced_path = Path(value)
                if referenced_path.is_absolute() or '..' in referenced_path.parts:
                    errors.append(f'{identifier}: reference must stay within repository: {value}')
                elif not (root / referenced_path).exists():
                    errors.append(f'{identifier}: referenced path does not exist: {value}')
        if not isinstance(item.get('gaps'), str):
            errors.append(f'{prefix}.gaps must be a string')
    return errors


def render_markdown(matrix: dict[str, Any]) -> str:
    lines = [
        '# 业务需求追踪矩阵',
        '',
        f'来源规格：`{matrix.get("source", "")}`。',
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
        api_text = '<br>'.join(f'`{value}`' for value in api) or '无'
        page_text = '<br>'.join(f'`{value}`' for value in pages) or '无'
        model_text = '<br>'.join(f'`{value}`' for value in data_models) or '无'
        tests = '<br>'.join(f'`{value}`' for value in item['tests'])
        gap = item['gaps'] or '无'
        lines.append(
            f'| `{item["id"]}` | {item["type"]} | {item["title"]} | {item["status"]} | '
            f'{api_text} | {page_text} | {model_text} | {tests} | {gap} |'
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
