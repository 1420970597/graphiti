#!/usr/bin/env python3
"""Validate the machine-readable phase 0 decision records for TODO 0.2-0.11."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = '1.0'
DECISION_SCOPE = 'TODO 0.2-0.11'
REQUIRED_TOP_LEVEL_FIELDS = {
    'schema_version',
    'source',
    'matrix',
    'decision_scope',
    'signoff_policy',
    'records',
}
REQUIRED_RECORD_FIELDS = {
    'id',
    'todo_id',
    'category',
    'title',
    'status',
    'owner_roles',
    'decision',
    'acceptance_criteria',
    'deferred',
    'evidence',
    'tests',
    'requirement_refs',
}
REQUIRED_CATEGORIES = {
    'deployment',
    'storage',
    'identity',
    'llm_routing',
    'openui',
    'training_framework',
    'coverage',
    'retention',
    'module_boundary',
}
OPTIONAL_CATEGORIES = {'corpus_graph_scope', 'document_scope'}
ALLOWED_CATEGORIES = REQUIRED_CATEGORIES | OPTIONAL_CATEGORIES
TODO_IDS = {f'0.{number}' for number in range(2, 12)}
ALLOWED_STATUSES = {'decided_pending_signoff', 'signed_off'}
ID_PATTERN = re.compile(r'^DEC-0\.\d+-[A-Z][A-Z0-9_]*$')
DATE_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2}$')


def load_records(path: Path) -> dict[str, Any]:
    with path.open(encoding='utf-8') as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError('decision record file must be a JSON object')
    records = payload.get('records')
    if not isinstance(records, list):
        raise ValueError('decision record file must contain a records list')
    if not records:
        raise ValueError('decision records must not be empty')
    return payload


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


def _is_recognized_test_path(path: str) -> bool:
    name = path.rsplit('/', maxsplit=1)[-1]
    if path.startswith(('tests/', 'server/tests/')):
        return name.startswith('test_') and name.endswith('.py')
    if path.startswith('frontend/tests/'):
        return name.endswith('.test.js')
    return False


def _validate_string_list(
    value: Any, owner: str, field: str, *, allow_empty: bool = False
) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        return [f'{owner}.{field} must be a list of non-empty strings']
    if not allow_empty and not value:
        return [f'{owner}.{field} must contain one or more strings']
    errors = []
    if len(set(value)) != len(value):
        errors.append(f'{owner}.{field} contains duplicate values')
    return errors


def validate_records(payload: Any, root: Path) -> list[str]:
    if not isinstance(payload, dict):
        return ['decision records must be a JSON object']
    records = payload.get('records')
    if not isinstance(records, list):
        return ['decision record file must contain a records list']
    if not records:
        return ['decision records must not be empty']

    errors: list[str] = []
    root = root.resolve()
    errors.extend(
        f'decision records has unknown field {field}'
        for field in sorted(set(payload) - REQUIRED_TOP_LEVEL_FIELDS)
    )
    missing_top_level = REQUIRED_TOP_LEVEL_FIELDS - payload.keys()
    errors.extend(f'decision records missing {field}' for field in sorted(missing_top_level))

    if payload.get('schema_version') != SCHEMA_VERSION:
        errors.append(f'decision records.schema_version must be {SCHEMA_VERSION!r}')
    if payload.get('decision_scope') != DECISION_SCOPE:
        errors.append(f'decision records.decision_scope must be {DECISION_SCOPE!r}')
    if (
        not isinstance(payload.get('signoff_policy'), str)
        or not payload.get('signoff_policy').strip()
    ):
        errors.append('decision records.signoff_policy must be a non-empty string')

    source_text = ''
    for field in ('source', 'matrix'):
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(f'decision records.{field} must be a non-empty string')
            continue
        resolved, reference_errors = _resolve_reference(value, root, f'decision records.{field}')
        errors.extend(reference_errors)
        if field == 'source' and resolved is not None:
            try:
                source_text = resolved.read_text(encoding='utf-8')
            except OSError:
                errors.append(f'decision records.source could not be read: {value}')

    matrix_ids: set[str] = set()
    matrix_path = payload.get('matrix')
    if isinstance(matrix_path, str) and matrix_path.strip():
        resolved_matrix, reference_errors = _resolve_reference(
            matrix_path, root, 'decision records.matrix'
        )
        if resolved_matrix is not None and not reference_errors:
            try:
                matrix = json.loads(resolved_matrix.read_text(encoding='utf-8'))
                matrix_requirements = matrix.get('requirements')
                if not isinstance(matrix_requirements, list):
                    raise ValueError('requirements must be a list')
                for item in matrix_requirements:
                    if isinstance(item, dict) and isinstance(item.get('id'), str):
                        matrix_ids.add(item['id'])
            except (OSError, ValueError, json.JSONDecodeError) as error:
                errors.append(f'decision records.matrix could not be validated: {error}')

    seen_ids: set[str] = set()
    seen_categories: set[str] = set()
    covered_todos: set[str] = set()
    for index, item in enumerate(records):
        prefix = f'records[{index}]'
        if not isinstance(item, dict):
            errors.append(f'{prefix} must be an object')
            continue
        identifier = item.get('id')
        owner = identifier if isinstance(identifier, str) and identifier.strip() else prefix
        status = item.get('status')
        allowed_fields = set(REQUIRED_RECORD_FIELDS)
        if status == 'signed_off':
            allowed_fields.add('signoff')
        errors.extend(
            f'{owner} has unknown field {field}' for field in sorted(set(item) - allowed_fields)
        )
        missing_fields = REQUIRED_RECORD_FIELDS - item.keys()
        errors.extend(f'{owner} missing {field}' for field in sorted(missing_fields))

        if not isinstance(identifier, str) or not ID_PATTERN.match(identifier):
            errors.append(f'{prefix}.id must match DEC-<todo>-<CATEGORY>: {identifier!r}')
        elif identifier in seen_ids:
            errors.append(f'duplicate decision record id {identifier}')
        else:
            seen_ids.add(identifier)
            if source_text and identifier not in source_text:
                errors.append(f'{identifier} is not referenced by spec/business_decisions.md')

        todo_id = item.get('todo_id')
        if not isinstance(todo_id, str) or todo_id not in TODO_IDS:
            errors.append(f'{owner}.todo_id must be one of {sorted(TODO_IDS)}')
        else:
            covered_todos.add(todo_id)
            if isinstance(identifier, str) and not identifier.startswith(f'DEC-{todo_id}-'):
                errors.append(f'{owner}.id must start with DEC-{todo_id}-')

        category = item.get('category')
        if not isinstance(category, str) or category not in ALLOWED_CATEGORIES:
            errors.append(f'{owner}.category must be one of {sorted(ALLOWED_CATEGORIES)}')
        elif category in seen_categories:
            errors.append(f'duplicate decision category {category}')
        else:
            seen_categories.add(category)

        if not isinstance(item.get('title'), str) or not item['title'].strip():
            errors.append(f'{owner}.title must be a non-empty string')
        if not isinstance(status, str) or status not in ALLOWED_STATUSES:
            errors.append(f'{owner}.status must be one of {sorted(ALLOWED_STATUSES)}')
        elif status == 'signed_off':
            signoff = item.get('signoff')
            if not isinstance(signoff, dict):
                errors.append(f'{owner}.signoff must be an object for signed_off records')
            else:
                allowed_signoff = {'signed_by', 'signed_at', 'evidence'}
                errors.extend(
                    f'{owner}.signoff has unknown field {field}'
                    for field in sorted(set(signoff) - allowed_signoff)
                )
                errors.extend(
                    f'{owner}.signoff missing {field}'
                    for field in sorted(allowed_signoff - signoff.keys())
                )
                if (
                    not isinstance(signoff.get('signed_by'), str)
                    or not signoff['signed_by'].strip()
                ):
                    errors.append(f'{owner}.signoff.signed_by must be a non-empty string')
                signed_at = signoff.get('signed_at')
                if not isinstance(signed_at, str) or not DATE_PATTERN.match(signed_at):
                    errors.append(f'{owner}.signoff.signed_at must be YYYY-MM-DD')
                evidence = signoff.get('evidence')
                if not isinstance(evidence, str) or not evidence.strip():
                    errors.append(f'{owner}.signoff.evidence must be a repository path')
                else:
                    _, reference_errors = _resolve_reference(
                        evidence, root, f'{owner}.signoff.evidence'
                    )
                    errors.extend(reference_errors)

        errors.extend(_validate_string_list(item.get('owner_roles'), owner, 'owner_roles'))
        if not isinstance(item.get('decision'), str) or not item['decision'].strip():
            errors.append(f'{owner}.decision must be a non-empty string')
        errors.extend(
            _validate_string_list(item.get('acceptance_criteria'), owner, 'acceptance_criteria')
        )
        errors.extend(_validate_string_list(item.get('deferred'), owner, 'deferred'))

        for field in ('evidence', 'tests', 'requirement_refs'):
            values = item.get(field)
            list_errors = _validate_string_list(values, owner, field)
            errors.extend(list_errors)
            if list_errors:
                continue
            assert isinstance(values, list)
            for value in values:
                if field == 'requirement_refs':
                    if matrix_ids and value not in matrix_ids:
                        errors.append(
                            f'{owner}.requirement_refs references unknown requirement: {value}'
                        )
                    continue
                _, reference_errors = _resolve_reference(value, root, owner)
                errors.extend(reference_errors)
                if field == 'tests' and not _is_recognized_test_path(value):
                    errors.append(f'{owner}.tests must reference a recognized test file: {value}')

    missing_categories = REQUIRED_CATEGORIES - seen_categories
    errors.extend(
        f'missing required decision category: {category}' for category in sorted(missing_categories)
    )
    missing_todos = TODO_IDS - covered_todos
    errors.extend(
        f'missing decision record for TODO {todo_id}' for todo_id in sorted(missing_todos)
    )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--records',
        type=Path,
        default=Path('spec/business_decision_records.json'),
    )
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()

    try:
        payload = load_records(args.records)
        errors = validate_records(payload, args.root.resolve())
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f'decision-record check failed: {error}', file=sys.stderr)
        return 1
    if errors:
        for error in errors:
            print(f'error: {error}', file=sys.stderr)
        return 1
    pending = sum(
        1 for record in payload['records'] if record.get('status') == 'decided_pending_signoff'
    )
    print(
        f'validated {len(payload["records"])} decision records for {DECISION_SCOPE}; '
        f'{pending} pending sign-off'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
