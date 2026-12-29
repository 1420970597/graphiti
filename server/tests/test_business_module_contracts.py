from __future__ import annotations

import ast
import sqlite3
from collections.abc import AsyncIterator, Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import get_business_user_store
from graph_service.business.document_store import DocumentStore
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import Job, JobCancelledError, SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.public_errors import JOB_PUBLIC_UNVERIFIED_ERROR
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.storage import get_document_store
from graph_service.business_app import app

ROOT = Path(__file__).resolve().parents[2]
SERVER_ROOT = ROOT / 'server'
BUSINESS_DIR = SERVER_ROOT / 'graph_service' / 'business'

PURE_BUSINESS_MODULES = (
    'jobs',
    'audit_integrity',
    'chain_rubrics',
    'document_store',
    'document_integrity',
    'repository',
    'models',
    'request_limits',
    'scenario_schema',
    'identity',
    'authorization',
    'job_authorization',
    'credential_validation',
    'exports',
    'export_limits',
    'generation',
    'generation_diagnostics',
    'evidence_packages',
    'graph_corrections',
    'graph_extraction_profiles',
    'graph_ingestion',
    'ingestion_diagnostics',
    'ingestion_work',
    'graph_resolution',
    'graph_review',
    'provenance',
    'retrieval',
    'embedding',
    'page_enrichment',
    'page_enrichment_work',
    'owned_work',
    'provider_config',
    'secret_provider',
    'model_admission',
    'retention',
    'source_deletion',
    'governance',
    'source_policy',
    'sample_returns',
    'sample_revision',
    'sample_regeneration',
    'public_errors',
    'job_contracts',
    'decision_chains',
    'storage',
    'health',
    'health_probe',
    'graph_search_filters',
    'upload_admission',
)
HTTP_ROUTER_MODULES = (
    'graph_service.business.auth_router',
    'graph_service.business.documents_router',
    'graph_service.business.chain_rubric_router',
    'graph_service.business.generation_router',
    'graph_service.business.graph_router',
    'graph_service.business.jobs_router',
    'graph_service.business.request_body_limit',
    'graph_service.business.router',
    'graph_service.business.source_policy_router',
    'graph_service.business.source_deletion_router',
    'graph_service.business.governance_router',
    'graph_service.business.system_settings_router',
)

JOB_RESPONSE_FIELDS = {
    'job_id',
    'job_type',
    'task_id',
    'document_id',
    'status',
    'progress',
    'stage',
    'error',
    'result',
    'cancellation_requested',
    'cancellation_effective',
    'cancellation_reason',
    'page_numbers',
    'updated_at',
}
JOB_EVENT_FIELDS = {
    'event_id',
    'job_id',
    'event_type',
    'status',
    'stage',
    'progress',
    'attempt',
    'detail',
    'occurred_at',
}
INTERNAL_JOB_RESPONSE_FIELDS = {
    'payload',
    'request_hash',
    'attempt',
    'max_attempts',
    'domain_reconciled',
    'idempotency_key',
    'resource_key',
    'lease_owner',
    'lease_token',
    'lease_expires_at',
    'available_at',
    'created_at',
}
INTERNAL_JOB_EVENT_FIELDS = INTERNAL_JOB_RESPONSE_FIELDS - {'attempt'}
USER_PASSWORD = 'contract-test-password-123'
PRIVATE_PAYLOAD = 'PRIVATE-JOB-PAYLOAD-MARKER'
PRIVATE_ACTOR = 'PRIVATE-JOB-ACTOR-MARKER'
PRIVATE_IDEMPOTENCY = 'PRIVATE-IDEMPOTENCY-MARKER'
PRIVATE_RESOURCE = 'PRIVATE-RESOURCE-MARKER'
PRIVATE_LEASE_OWNER = 'PRIVATE-LEASE-OWNER-MARKER'


@dataclass(frozen=True)
class ImportReference:
    module: str
    line: int
    source: Path


def _module_name_parts(path: Path, module_root: Path) -> tuple[list[str], bool]:
    relative = path.resolve().relative_to(module_root.resolve()).with_suffix('')
    parts = list(relative.parts)
    is_package = parts[-1] == '__init__'
    if is_package:
        parts = parts[:-1]
    return parts, is_package


def _resolve_relative_import(
    module_name: str,
    is_package: bool,
    level: int,
    target: str | None,
) -> str:
    package = module_name.split('.') if is_package else module_name.split('.')[:-1]
    ascend = level - 1
    if ascend > len(package):
        return f'<invalid-relative-import:{level}:{target or ""}>'
    base = package[: len(package) - ascend]
    if target:
        base.extend(part for part in target.split('.') if part)
    return '.'.join(base)


def _iter_imports(path: Path, module_root: Path) -> Iterator[ImportReference]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    parts, is_package = _module_name_parts(path, module_root)
    module_name = '.'.join(parts)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield ImportReference(module=alias.name, line=node.lineno, source=path)
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0:
                base = node.module or ''
            else:
                base = _resolve_relative_import(module_name, is_package, node.level, node.module)
            if not base:
                continue
            yield ImportReference(module=base, line=node.lineno, source=path)
            for alias in node.names:
                if alias.name != '*':
                    yield ImportReference(
                        module=f'{base}.{alias.name}', line=node.lineno, source=path
                    )


def _canonical_module_name(module: str) -> str:
    return module.removeprefix('server.')


def _find_forbidden_imports(
    paths: Iterable[Path],
    module_root: Path,
    *,
    forbidden_roots: Iterable[str] = (),
    forbidden_modules: Iterable[str] = (),
) -> list[ImportReference]:
    roots = set(forbidden_roots)
    modules = tuple(_canonical_module_name(module) for module in forbidden_modules)
    violations: list[ImportReference] = []
    for path in sorted(paths):
        for reference in _iter_imports(path, module_root):
            canonical = _canonical_module_name(reference.module)
            if (
                reference.module.split('.', 1)[0] in roots
                or canonical.split('.', 1)[0] in roots
                or any(
                    canonical == module or canonical.startswith(f'{module}.') for module in modules
                )
            ):
                violations.append(reference)
    return violations


def _module_python_files(root: Path) -> list[Path]:
    assert root.is_dir(), f'missing module directory: {root}'
    files = sorted(root.rglob('*.py'))
    assert files, f'no Python files under: {root}'
    return files


def _format_violations(violations: list[ImportReference]) -> str:
    lines = []
    for reference in violations:
        try:
            display = reference.source.resolve().relative_to(ROOT)
        except ValueError:
            display = reference.source
        lines.append(f'{display}:{reference.line}: forbidden import {reference.module}')
    return '\n'.join(lines)


IMPORT_GRAPH_ROOTS = (
    (SERVER_ROOT / 'graph_service', SERVER_ROOT),
    (ROOT / 'business_core', ROOT),
)


def _module_python_files_by_name(root: Path, import_root: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in _module_python_files(root):
        parts, _ = _module_name_parts(path, import_root)
        files['.'.join(parts)] = path
    return files


def _module_import_graph() -> dict[str, set[str]]:
    graph: dict[str, set[str]] = {}
    for package_root, import_root in IMPORT_GRAPH_ROOTS:
        for path in _module_python_files(package_root):
            parts, _ = _module_name_parts(path, import_root)
            name = '.'.join(parts)
            graph.setdefault(name, set()).update(
                _canonical_module_name(reference.module)
                for reference in _iter_imports(path, import_root)
            )
    return graph


def _transitive_imports(graph: dict[str, set[str]], start: str) -> set[str]:
    reachable = {start}
    pending = [start]
    while pending:
        module = pending.pop()
        for imported in graph.get(module, ()):
            target = imported
            # Import entries can name a symbol (``module.Class``); follow the
            # longest prefix that is an actual module in the scanned tree.
            while target and target not in graph:
                target = target.rpartition('.')[0]
            if target and target not in reachable:
                reachable.add(target)
                pending.append(target)
    return reachable


def test_dependency_scans_require_existing_nonempty_module_trees(tmp_path: Path) -> None:
    missing = tmp_path / 'missing'
    with pytest.raises(AssertionError, match='missing module directory'):
        _module_python_files(missing)

    empty = tmp_path / 'empty'
    empty.mkdir()
    with pytest.raises(AssertionError, match='no Python files'):
        _module_python_files(empty)


def test_business_core_does_not_depend_on_server_http_or_graphiti() -> None:
    violations = _find_forbidden_imports(
        _module_python_files(ROOT / 'business_core'),
        ROOT,
        forbidden_roots={'server', 'graph_service', 'graphiti_core', 'fastapi'},
    )

    assert not violations, _format_violations(violations)


def test_graphiti_core_does_not_reference_business_or_server_modules() -> None:
    violations = _find_forbidden_imports(
        _module_python_files(ROOT / 'graphiti_core'),
        ROOT,
        forbidden_roots={'business_core', 'graph_service', 'server'},
    )

    assert not violations, _format_violations(violations)


def test_domain_storage_and_queue_modules_do_not_import_http_router_layer() -> None:
    paths = [BUSINESS_DIR / f'{name}.py' for name in PURE_BUSINESS_MODULES]
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
    assert not missing, f'missing business modules: {missing}'

    violations = _find_forbidden_imports(
        paths,
        SERVER_ROOT,
        forbidden_roots={'fastapi', 'starlette'},
        forbidden_modules=set(HTTP_ROUTER_MODULES),
    )

    assert not violations, _format_violations(violations)


@pytest.mark.parametrize(
    'module',
    ['graph_service.business.ingestion_work', 'graph_service.business.worker'],
)
def test_worker_and_ingestion_work_do_not_transitively_import_http_routers(module: str) -> None:
    graph = _module_import_graph()
    files = _module_python_files_by_name(SERVER_ROOT / 'graph_service', SERVER_ROOT)
    reachable = _transitive_imports(graph, module)
    reachable_paths = [files[name] for name in sorted(reachable) if name in files]
    violations = _find_forbidden_imports(
        reachable_paths,
        SERVER_ROOT,
        forbidden_modules=set(HTTP_ROUTER_MODULES),
    )
    violations.extend(
        _find_forbidden_imports(
            [files[module]],
            SERVER_ROOT,
            forbidden_roots={'fastapi', 'starlette'},
            forbidden_modules=set(HTTP_ROUTER_MODULES),
        )
    )

    assert not violations, _format_violations(violations)


def _find_private_repository_accesses(paths: Iterable[Path]) -> list[str]:
    private_attributes = {'_connection', '_lock'}
    repository_receivers = {
        'repository',
        'business_repository',
        'audit_repository',
        'self.repository',
        'self.business_repository',
    }
    violations: list[tuple[str, int, str]] = []
    for path in sorted(paths):
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or node.attr not in private_attributes:
                continue
            current: ast.expr = node.value
            parts: list[str] = []
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                parts.append(current.id)
            receiver = '.'.join(reversed(parts))
            if receiver in repository_receivers:
                try:
                    display = str(path.resolve().relative_to(ROOT))
                except ValueError:
                    display = str(path)
                violations.append((display, node.lineno, node.attr))
    return [
        f'{display}:{line}: private {attribute}'
        for display, line, attribute in sorted(violations)
    ]


def test_business_modules_do_not_access_private_repository_connection_or_lock() -> None:
    paths = [path for path in _module_python_files(BUSINESS_DIR) if path.name != 'repository.py']
    violations = _find_private_repository_accesses(paths)
    assert not violations, '\n'.join(violations)


def test_private_repository_access_scanner_catches_violations_and_allows_local_state(
    tmp_path: Path,
) -> None:
    source = tmp_path / 'module.py'
    source.write_text(
        'def probe(repository, business_repository, audit_repository, other):\n'
        '    repository._connection.execute("SELECT 1")\n'
        '    business_repository._lock\n'
        '    audit_repository._connection\n'
        '    other._connection\n',
        encoding='utf-8',
    )
    violations = _find_private_repository_accesses([source])
    assert len(violations) == 3
    assert violations[0].endswith(':2: private _connection')
    assert violations[1].endswith(':3: private _lock')
    assert violations[2].endswith(':4: private _connection')


def test_http_routers_do_not_import_each_other() -> None:
    paths = [
        BUSINESS_DIR / f'{module.rsplit(".", 1)[-1]}.py' for module in HTTP_ROUTER_MODULES
    ]
    missing = [str(path.relative_to(ROOT)) for path in paths if not path.is_file()]
    assert not missing, f'missing business routers: {missing}'

    violations = _find_forbidden_imports(
        paths,
        SERVER_ROOT,
        forbidden_modules=set(HTTP_ROUTER_MODULES),
    )

    assert not violations, _format_violations(violations)


def test_transitive_import_scan_follows_intermediate_and_symbol_imports() -> None:
    graph = {
        'app.entry': {'app.worker.run_once', 'external.package'},
        'app.worker': {'app.storage'},
        'app.storage': {'app.router.DocumentStoreDep'},
        'app.router': set(),
    }

    assert _transitive_imports(graph, 'app.entry') >= {
        'app.worker',
        'app.storage',
        'app.router',
    }


def test_repository_transaction_boundary_commits_and_rolls_back(tmp_path: Path) -> None:
    repository = BusinessRepository(str(tmp_path / 'transactions.db'))
    try:
        with repository.write_transaction() as connection:
            connection.execute('CREATE TABLE transaction_probe (value TEXT NOT NULL)')
            connection.execute('INSERT INTO transaction_probe VALUES (?)', ('committed',))
        with repository.locked_connection() as connection:
            assert [
                row['value'] for row in connection.execute('SELECT value FROM transaction_probe')
            ] == ['committed']
        with pytest.raises(RuntimeError, match='rollback'):
            with repository.write_transaction() as connection:
                connection.execute('INSERT INTO transaction_probe VALUES (?)', ('rolled-back',))
                raise RuntimeError('rollback')
        with repository.locked_connection() as connection:
            assert [
                row['value'] for row in connection.execute('SELECT value FROM transaction_probe')
            ] == ['committed']
    finally:
        repository.close()


def test_repository_write_transaction_rolls_back_when_commit_fails(tmp_path: Path) -> None:
    repository = BusinessRepository(str(tmp_path / 'commit-failure.db'))
    try:
        with repository.write_transaction() as connection:
            connection.execute('CREATE TABLE transaction_parent (id TEXT PRIMARY KEY)')
            connection.execute(
                'CREATE TABLE transaction_child ('
                'id TEXT PRIMARY KEY, '
                'parent_id TEXT NOT NULL REFERENCES transaction_parent(id) '
                'DEFERRABLE INITIALLY DEFERRED)'
            )
        with pytest.raises(sqlite3.IntegrityError):
            with repository.write_transaction() as connection:
                connection.execute(
                    'INSERT INTO transaction_child (id, parent_id) VALUES (?, ?)',
                    ('child-1', 'missing-parent'),
                )
        with repository.locked_connection() as connection:
            assert connection.in_transaction is False
            assert (
                connection.execute('SELECT COUNT(*) FROM transaction_child').fetchone()[0] == 0
            )
    finally:
        repository.close()


def test_worker_router_and_http_adapter_boundary_contract() -> None:
    from graph_service.business import documents_router, ingestion_work, storage, worker
    from graph_service.business.ingestion_diagnostics import (
        INGEST_DOCUMENT_NOT_FOUND,
        INGEST_MODEL_RATE_LIMITED,
        make_ingestion_diagnostic,
    )

    assert worker.ingest_document_work is ingestion_work.ingest_document_work
    assert worker.get_document_store is storage.get_document_store
    assert documents_router.ingest_document_work is ingestion_work.ingest_document_work
    assert not hasattr(worker, 'HTTPException')

    retryable = ingestion_work.IngestionWorkError(
        make_ingestion_diagnostic(INGEST_MODEL_RATE_LIMITED, document_id='doc-boundary'),
        retry_after_headers={'Retry-After': '17'},
    )
    assert all(not base.__module__.startswith(('fastapi', 'starlette')) for base in type(retryable).__mro__)
    mapped = documents_router.ingestion_http_exception(retryable)
    assert mapped.status_code == 429
    assert mapped.detail == retryable.detail
    assert mapped.headers == {'Retry-After': '17'}
    assert worker._is_retryable(retryable) is True
    assert worker._retry_delay_seconds(retryable, attempt=1) == 17.0

    permanent = ingestion_work.IngestionWorkError(
        make_ingestion_diagnostic(INGEST_DOCUMENT_NOT_FOUND, document_id='doc-missing')
    )
    assert worker._is_retryable(permanent) is False
    assert permanent.status_code == 404


def test_source_policy_domain_and_router_boundary_contract() -> None:
    from graph_service.business import (
        documents_router,
        request_body_limit,
        source_policy,
        source_policy_router,
        upload_admission,
    )

    assert not hasattr(source_policy, 'router')
    assert not hasattr(request_body_limit, 'documents_router')
    assert documents_router._registration_semaphore is upload_admission.registration_semaphore
    assert request_body_limit.registration_semaphore is upload_admission.registration_semaphore
    assert source_policy_router.SourceExportPolicy is source_policy.SourceExportPolicy

    path = '/api/v1/documents/{document_id}/export-policy'
    methods: dict[str, Any] = {}
    for route in source_policy_router.router.routes:
        if getattr(route, 'path', None) == path:
            methods.update({method: route for method in route.methods})
    assert set(methods) == {'GET', 'PUT'}

    schema = app.openapi()
    operation = schema['paths'][path]
    assert set(operation) == {'get', 'put'}
    for method in ('get', 'put'):
        assert _parameter(operation[method], 'document_id', 'path')['schema']['type'] == 'string'
        assert (
            operation[method]['responses']['200']['content']['application/json']['schema']
            == {'$ref': '#/components/schemas/SourceExportPolicy'}
        )


def test_import_scanner_catches_relative_and_function_local_violations(tmp_path: Path) -> None:
    package = tmp_path / 'pkg'
    package.mkdir()
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'router.py').write_text('', encoding='utf-8')
    (package / 'domain.py').write_text(
        'def load():\n    from . import router\n    return router\n\nfrom fastapi import Depends\n',
        encoding='utf-8',
    )

    violations = _find_forbidden_imports(
        [package / 'domain.py'],
        tmp_path,
        forbidden_roots={'fastapi'},
        forbidden_modules={'pkg.router'},
    )
    located = {(reference.line, reference.module) for reference in violations}

    assert (2, 'pkg.router') in located
    assert (5, 'fastapi') in located
    assert any(reference.source == package / 'domain.py' for reference in violations)


def test_import_scanner_catches_fully_qualified_server_router_imports(tmp_path: Path) -> None:
    source = tmp_path / 'domain.py'
    source.write_text(
        'from server.graph_service.business import jobs_router\n'
        'from server.graph_service.business.jobs_router import JobQueueDep\n',
        encoding='utf-8',
    )

    violations = _find_forbidden_imports(
        [source],
        tmp_path,
        forbidden_modules={'graph_service.business.jobs_router'},
    )
    located = {(reference.line, reference.module) for reference in violations}

    assert (1, 'server.graph_service.business.jobs_router') in located
    assert (2, 'server.graph_service.business.jobs_router') in located


@dataclass
class JobsApiHarness:
    client: AsyncClient
    queue: SQLiteJobQueue
    auth: dict[str, dict[str, str]]


@pytest_asyncio.fixture
async def jobs_api(tmp_path: Path) -> AsyncIterator[JobsApiHarness]:
    database_path = str(tmp_path / 'business-module-contracts.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(database_path, audit_repository=repository)
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database_path)
    accounts = {
        'admin': (['data_admin'], None, None),
        'preparer': (['data_preparer'], {'corpus-a'}, {'graph-a'}),
        'reader': (['read_only'], {'corpus-a'}, {'graph-a'}),
    }
    auth: dict[str, dict[str, str]] = {}
    try:
        for username, (roles, corpus_ids, graph_scopes) in accounts.items():
            users.create_user(
                username=username,
                password=USER_PASSWORD,
                roles=roles,
                corpus_ids=corpus_ids,
                graph_scopes=graph_scopes,
            )
            session = users.create_session(username, USER_PASSWORD)
            assert session is not None
            auth[username] = {'Authorization': f'Bearer {session[0]}'}
    except BaseException:
        queue.close()
        documents.close()
        users.close()
        repository.close()
        raise

    overrides = {
        get_business_user_store: lambda: users,
        get_business_repository: lambda: repository,
        get_document_store: lambda: documents,
        _get_document_store: lambda: documents,
        get_job_queue: lambda: queue,
    }
    previous = {
        key: app.dependency_overrides[key] for key in overrides if key in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://module-contracts.test'
        ) as client:
            yield JobsApiHarness(client, queue, auth)
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        queue.close()
        documents.close()
        users.close()
        repository.close()


def _token(job: Job) -> str:
    assert job.lease_token is not None
    return job.lease_token


def _job_payload(
    *,
    graph_scope: str = 'graph-a',
    corpus_id: str = 'corpus-a',
    document_id: str | None = None,
    task_id: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'graph_scope': graph_scope,
        'corpus_id': corpus_id,
        'private_payload_marker': PRIVATE_PAYLOAD,
    }
    if document_id is not None:
        payload['document_id'] = document_id
    if task_id is not None:
        payload['task_id'] = task_id
    if extra:
        payload.update(extra)
    return payload


def _parameter(operation: dict[str, Any], name: str, location: str) -> dict[str, Any]:
    for parameter in operation['parameters']:
        if parameter['name'] == name and parameter['in'] == location:
            return parameter
    raise AssertionError(f'missing {location} parameter {name}')


def _assert_absent(text: str, markers: Iterable[str]) -> None:
    for marker in markers:
        assert marker not in text


def _nullable(property_schema: dict[str, Any], branch: dict[str, Any]) -> bool:
    options = property_schema.get('anyOf', [])
    return branch in options and {'type': 'null'} in options


def _assert_json_error_response(
    operation: dict[str, Any],
    status_code: int,
    schemas: dict[str, Any],
) -> None:
    response = operation['responses'][str(status_code)]
    assert response.get('description')
    content_schema = response['content']['application/json']['schema']
    assert set(content_schema) == {'$ref'}
    model = schemas[content_schema['$ref'].rsplit('/', 1)[-1]]
    assert model['type'] == 'object'
    assert set(model['properties']) == {'detail'}
    assert model['properties']['detail']['type'] == 'string'
    assert set(model.get('required', [])) == {'detail'}
    if status_code == 401:
        header = response['headers']['WWW-Authenticate']
        assert header['schema']['type'] == 'string'


def test_jobs_openapi_v1_schema_and_validation_contract() -> None:
    assert (app.docs_url, app.redoc_url, app.openapi_url) == (None, None, None)
    schema = app.openapi()
    paths = schema['paths']
    assert {
        '/api/v1/jobs',
        '/api/v1/jobs/{job_id}',
        '/api/v1/jobs/{job_id}/events',
        '/api/v1/jobs/{job_id}/cancel',
    } <= set(paths)
    list_operation = paths['/api/v1/jobs']['get']
    get_operation = paths['/api/v1/jobs/{job_id}']['get']
    events_operation = paths['/api/v1/jobs/{job_id}/events']['get']
    cancel_operation = paths['/api/v1/jobs/{job_id}/cancel']['post']

    schemas = schema['components']['schemas']
    error_expectations = (
        (list_operation, {401}),
        (get_operation, {401, 404}),
        (events_operation, {401, 404}),
        (cancel_operation, {401, 403, 404}),
    )
    for operation, expected_errors in error_expectations:
        assert {'HTTPBearer': []} in operation['security']
        assert {'200', '422'} <= set(operation['responses'])
        declared_errors = set(operation['responses']) & {'401', '403', '404'}
        assert declared_errors == {str(status) for status in expected_errors}
        for status_code in expected_errors:
            _assert_json_error_response(operation, status_code, schemas)

    job_response = schemas['JobResponse']
    job_event = schemas['JobEvent']
    job_status = schemas['JobStatus']
    assert set(job_response['properties']) == JOB_RESPONSE_FIELDS
    assert set(job_response['required']) == {'job_id', 'job_type', 'status', 'progress'}
    assert set(job_event['properties']) == JOB_EVENT_FIELDS
    assert set(job_event['required']) == {
        'event_id',
        'job_id',
        'event_type',
        'status',
        'progress',
        'attempt',
        'occurred_at',
    }
    assert job_event['additionalProperties'] is False
    assert job_status['type'] == 'string'
    assert len(job_status['enum']) == len(set(job_status['enum']))
    assert set(job_status['enum']) == {
        'queued',
        'running',
        'retry_wait',
        'succeeded',
        'failed',
        'cancelled',
    }
    assert JOB_RESPONSE_FIELDS.isdisjoint(INTERNAL_JOB_RESPONSE_FIELDS)
    assert JOB_EVENT_FIELDS.isdisjoint(INTERNAL_JOB_EVENT_FIELDS)

    response_properties = job_response['properties']
    assert response_properties['job_id']['format'] == 'uuid'
    assert response_properties['progress']['type'] == 'integer'
    assert response_properties['cancellation_requested']['type'] == 'boolean'
    assert response_properties['cancellation_requested']['default'] is False
    for field in ('task_id', 'document_id', 'stage', 'error'):
        assert _nullable(response_properties[field], {'type': 'string'})
    assert _nullable(
        response_properties['result'], {'type': 'object', 'additionalProperties': True}
    )
    assert _nullable(
        response_properties['page_numbers'],
        {'type': 'array', 'items': {'type': 'integer'}},
    )
    # The record version is public so clients can order responses by the
    # server state they observed, not by their own request order.
    assert _nullable(response_properties['updated_at'], {'type': 'string', 'format': 'date-time'})

    event_properties = job_event['properties']
    assert event_properties['event_id']['type'] == 'integer'
    assert event_properties['job_id']['format'] == 'uuid'
    assert event_properties['status'] == {'$ref': '#/components/schemas/JobStatus'}
    assert event_properties['progress']['minimum'] == 0
    assert event_properties['progress']['maximum'] == 100
    assert event_properties['attempt']['minimum'] == 0
    assert event_properties['occurred_at']['format'] == 'date-time'
    assert _nullable(event_properties['detail'], {'type': 'object', 'additionalProperties': True})

    list_status = _parameter(list_operation, 'status', 'query')['schema']
    status_array = next(option for option in list_status['anyOf'] if option.get('type') == 'array')
    assert status_array['items'] == {'$ref': '#/components/schemas/JobStatus'}
    assert {'type': 'null'} in list_status['anyOf']
    job_type_schema = next(
        option
        for option in _parameter(list_operation, 'job_type', 'query')['schema']['anyOf']
        if option.get('type') == 'string'
    )
    assert (job_type_schema['minLength'], job_type_schema['maxLength']) == (1, 100)
    for operation, name in (
        (list_operation, 'limit'),
        (events_operation, 'limit'),
    ):
        limit_schema = _parameter(operation, name, 'query')['schema']
        assert limit_schema['type'] == 'integer'
        assert (limit_schema['minimum'], limit_schema['maximum']) == (1, 1000)
        assert limit_schema['default'] == 100
    offset_schema = _parameter(list_operation, 'offset', 'query')['schema']
    assert offset_schema['type'] == 'integer'
    assert offset_schema['minimum'] == 0
    assert offset_schema['default'] == 0
    before_event_schema = _parameter(events_operation, 'before_event_id', 'query')['schema']
    before_event_integer = next(
        option
        for option in before_event_schema['anyOf']
        if option.get('type') == 'integer'
    )
    assert before_event_integer['minimum'] == 1
    assert before_event_schema.get('default') is None
    for operation in (get_operation, events_operation, cancel_operation):
        job_id_parameter = _parameter(operation, 'job_id', 'path')
        assert job_id_parameter['required'] is True
        assert job_id_parameter['schema']['format'] == 'uuid'
    list_schema = list_operation['responses']['200']['content']['application/json']['schema']
    assert (list_schema['type'], list_schema['items']) == (
        'array',
        {'$ref': '#/components/schemas/JobResponse'},
    )
    events_schema = events_operation['responses']['200']['content']['application/json']['schema']
    assert (events_schema['type'], events_schema['items']) == (
        'array',
        {'$ref': '#/components/schemas/JobEvent'},
    )
    list_headers = list_operation['responses']['200']['headers']
    assert set(list_headers) == {
        'X-Total-Count',
        'X-Limit',
        'X-Offset',
        'X-Next-Offset',
    }
    assert list_headers['X-Total-Count']['schema'] == {'type': 'integer', 'minimum': 0}
    assert list_headers['X-Limit']['schema']['minimum'] == 1
    assert list_headers['X-Limit']['schema']['maximum'] == 1000
    assert list_headers['X-Offset']['schema']['minimum'] == 0
    assert list_headers['X-Next-Offset']['schema']['minimum'] == 0
    event_headers = events_operation['responses']['200']['headers']
    assert set(event_headers) == {
        'X-Total-Count',
        'X-Limit',
        'X-Has-More',
        'X-Next-Before-Event-Id',
    }
    assert event_headers['X-Total-Count']['schema'] == {'type': 'integer', 'minimum': 0}
    assert event_headers['X-Has-More']['schema']['enum'] == ['true', 'false']
    assert event_headers['X-Next-Before-Event-Id']['schema']['minimum'] == 1


def test_business_openapi_v1_module_surface_and_public_schema_boundaries() -> None:
    schema = app.openapi()
    paths = schema['paths']
    assert paths
    assert {path for path in paths if not path.startswith('/api/v1/')} <= {
        '/healthcheck',
        '/readyz',
    }
    assert {
        '/api/v1/auth/login',
        '/api/v1/documents',
        '/api/v1/graph/search',
        '/api/v1/scenarios/templates',
        '/api/v1/tasks',
        '/api/v1/samples',
        '/api/v1/datasets/export',
        '/api/v1/jobs',
        '/api/v1/system-settings',
    } <= set(paths)

    schemas = schema['components']['schemas']
    error_response = schemas['ErrorResponse']
    assert error_response['type'] == 'object'
    assert set(error_response['properties']) == {'detail'}
    assert error_response['properties']['detail']['type'] == 'string'
    assert error_response['required'] == ['detail']

    # Public module DTOs stay bounded and do not expose storage or credential internals.
    document = schemas['DocumentSummary']
    assert {
        'document_id',
        'corpus_id',
        'group_id',
        'file_sha256',
        'parse_status',
        'ingest_status',
        'integrity_report',
    } <= set(document['properties'])
    assert not {
        'storage_key',
        'storage_path',
        'ingest_job_id',
        'ingest_lease_token',
        'payload',
    } & set(document['properties'])

    document_detail = schemas['DocumentResponse']
    assert not {'storage_key', 'storage_path', 'ingest_lease_token', 'payload'} & set(
        document_detail['properties']
    )

    export_policy = schemas['SourceExportPolicy']
    assert set(export_policy['properties']) == {
        'document_id',
        'export_enabled',
        'reason',
        'updated_by',
        'updated_at',
    }

    login = schemas['LoginResponse']
    assert {'access_token', 'token_type', 'expires_at', 'csrf_token'} <= set(
        login['properties']
    )
    assert 'password' not in login['properties']
    session = schemas['SessionSummary']
    assert set(session['properties']) == {'session_id', 'created_at', 'expires_at', 'current'}

    scenario = schemas['ScenarioTemplate']
    assert {'template_id', 'version', 'status', 'name'} <= set(scenario['properties'])
    task = schemas['DatasetTask']
    assert {'task_id', 'task_type', 'status', 'scenario_id'} <= set(task['properties'])

    # Document deletion intake responses use the fixed detail envelope, never a raw dump.
    deletion_create = schemas['DocumentDeletionRequestCreate']
    assert set(deletion_create['properties']) == {'source_snapshot_sha256', 'reason'}


def test_document_registration_openapi_documents_multipart_and_legacy_query_metadata() -> None:
    schema = app.openapi()
    operation = schema['paths']['/api/v1/documents']['post']
    multipart = operation['requestBody']['content']['multipart/form-data']['schema']
    assert multipart == {'$ref': '#/components/schemas/DocumentRegistrationForm'}

    form = schema['components']['schemas']['DocumentRegistrationForm']
    properties = form['properties']
    assert properties['file'] == {
        'type': 'string',
        'format': 'binary',
        'contentMediaType': 'application/octet-stream',
        'title': 'File',
    }
    assert form['required'] == ['file']

    metadata_fields = (
        'corpus_id',
        'group_id',
        'authorization_note',
        'usage_note',
        'title',
        'author',
        'source_url',
        'chunk_min_characters',
        'chunk_max_characters',
        'chunk_overlap_characters',
        'chunking_strategy_version',
    )
    for name in metadata_fields:
        parameter = _parameter(operation, name, 'query')
        assert parameter['required'] is False, name
        assert name in properties, name
        query_option = next(
            option for option in parameter['schema']['anyOf'] if option.get('type') != 'null'
        )
        form_option = next(
            option for option in properties[name]['anyOf'] if option.get('type') != 'null'
        )
        assert form_option == query_option, name


def test_document_formats_openapi_exposes_the_upload_limit() -> None:
    schema = app.openapi()
    response = schema['paths']['/api/v1/documents/formats']['get']['responses']['200']
    assert response['content']['application/json']['schema'] == {
        '$ref': '#/components/schemas/DocumentFormatsResponse'
    }
    formats = schema['components']['schemas']['DocumentFormatsResponse']
    assert set(formats['properties']) == {'extensions', 'max_file_bytes'}
    assert formats['properties']['extensions']['type'] == 'array'
    assert formats['properties']['max_file_bytes']['type'] == 'integer'
    assert set(formats['required']) == {'extensions', 'max_file_bytes'}


def test_document_openapi_preserves_source_locator_contract() -> None:
    schemas = app.openapi()['components']['schemas']
    locator = schemas['SourceLocator']
    properties = locator['properties']

    assert locator['type'] == 'object'
    assert locator.get('required') == ['kind']
    assert set(properties) == {
        'kind',
        'block_start',
        'block_end',
        'char_start',
        'char_end',
        'page_start',
        'page_end',
        'section_path',
        'table_index',
        'row_index',
        'enrichment_model_ids',
        'part_path',
        'part_role',
    }
    assert properties['kind']['type'] == 'string'
    assert properties['kind']['enum'] == [
        'pdf_page',
        'paragraph',
        'heading',
        'list_item',
        'table_row',
        'code_block',
        'text_block',
    ]
    for field, minimum in (
        ('block_start', 0),
        ('block_end', 0),
        ('char_start', 0),
        ('char_end', 0),
        ('table_index', 0),
        ('row_index', 0),
        ('page_start', 1),
        ('page_end', 1),
    ):
        options = properties[field]['anyOf']
        assert {'type': 'null'} in options
        integer_option = next(option for option in options if option.get('type') == 'integer')
        assert integer_option['minimum'] == minimum
    for field in ('section_path', 'enrichment_model_ids'):
        assert properties[field]['type'] == 'array'
        assert properties[field]['items'] == {'type': 'string'}
        assert properties[field]['default'] == []
    part_path_options = properties['part_path']['anyOf']
    assert {'type': 'null'} in part_path_options
    part_path_string = next(
        option for option in part_path_options if option.get('type') == 'string'
    )
    assert part_path_string['minLength'] == 1
    assert part_path_string['maxLength'] == 200
    part_role_options = properties['part_role']['anyOf']
    assert {'type': 'null'} in part_role_options
    part_role_string = next(
        option for option in part_role_options if option.get('type') == 'string'
    )
    assert part_role_string['enum'] == ['header', 'footer', 'footnote', 'endnote', 'comment']

    assert schemas['DocumentSourceBlock']['properties']['locator'] == {
        '$ref': '#/components/schemas/SourceLocator'
    }
    assert schemas['DocumentChunk']['properties']['source_locators']['items'] == {
        '$ref': '#/components/schemas/SourceLocator'
    }


@pytest.mark.asyncio
async def test_cross_module_api_error_envelope_and_identity_contract(
    jobs_api: JobsApiHarness,
) -> None:
    preparer = jobs_api.auth['preparer']
    missing_auth = await jobs_api.client.get('/api/v1/documents/missing')
    assert missing_auth.status_code == 401
    assert missing_auth.json() == {'detail': 'business login required'}
    assert missing_auth.headers['www-authenticate'] == 'Bearer'

    for path, expected_detail in (
        ('/api/v1/documents/missing', 'document not found'),
        ('/api/v1/documents/missing/export-policy', 'document not found'),
        ('/api/v1/documents/missing/deletion-request', 'document not found'),
        (f'/api/v1/scenarios/templates/{uuid4()}', 'scenario template not found'),
        (f'/api/v1/tasks/{uuid4()}', 'dataset task not found'),
    ):
        response = await jobs_api.client.get(path, headers=preparer)
        assert response.status_code == 404, (path, response.text)
        assert response.json() == {'detail': expected_detail}

    denied_settings = await jobs_api.client.get('/api/v1/system-settings', headers=preparer)
    assert denied_settings.status_code == 403
    assert denied_settings.json() == {'detail': 'insufficient business role'}

    identity = await jobs_api.client.get('/api/v1/me', headers=preparer)
    assert identity.status_code == 200
    body = identity.json()
    assert set(body) == {'user_id', 'subject', 'roles', 'corpus_ids', 'graph_scopes'}
    assert isinstance(body['user_id'], str) and body['user_id']
    assert body['subject'] == 'preparer'
    assert body['roles'] == ['data_preparer']
    assert body['corpus_ids'] == ['corpus-a']
    assert body['graph_scopes'] == ['graph-a']


@pytest.mark.asyncio
async def test_jobs_events_progress_terminal_and_response_boundary(
    jobs_api: JobsApiHarness,
) -> None:
    queue = jobs_api.queue
    payload = _job_payload(
        task_id='task-contract',
        extra={
            'corpus_ids': ['corpus-a'],
            'all_scopes': False,
            'actor': PRIVATE_ACTOR,
            'request': {'secret': 'PRIVATE-REQUEST-MARKER'},
        },
    )
    job = queue.enqueue(
        'dataset_generation',
        payload,
        idempotency_key=PRIVATE_IDEMPOTENCY,
        resource_key=PRIVATE_RESOURCE,
    )
    claimed = queue.claim_next(PRIVATE_LEASE_OWNER)
    assert claimed is not None and claimed.job_id == job.job_id
    queue.update_progress(
        claimed.job_id,
        _token(claimed),
        stage='generating_questions',
        progress=40,
        detail={'completed_goals': 1},
    )
    queue.fail(
        claimed.job_id,
        _token(claimed),
        'temporary provider failure',
        retryable=True,
        retry_delay_seconds=0,
    )
    retried = queue.claim_next(f'{PRIVATE_LEASE_OWNER}-2')
    assert retried is not None
    queue.update_progress(
        retried.job_id,
        _token(retried),
        stage='review',
        progress=95,
        detail={'completed_samples': 1},
    )
    queue.complete(
        retried.job_id,
        _token(retried),
        result={'task_id': 'task-contract', 'sample_ids': ['sample-1']},
    )

    headers = jobs_api.auth['preparer']
    response = await jobs_api.client.get(f'/api/v1/jobs/{job.job_id}', headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    final_record = queue.get(job.job_id)
    updated_at = body.pop('updated_at')
    assert datetime.fromisoformat(updated_at.replace('Z', '+00:00')) == final_record.updated_at
    assert body == {
        'job_id': str(job.job_id),
        'job_type': 'dataset_generation',
        'task_id': 'task-contract',
        'document_id': None,
        'status': 'succeeded',
        'progress': 100,
        'stage': 'review',
        'error': None,
        'result': {'task_id': 'task-contract', 'sample_ids': ['sample-1']},
        'cancellation_requested': False,
        'cancellation_effective': False,
        'cancellation_reason': None,
        'page_numbers': None,
    }
    markers = (
        PRIVATE_PAYLOAD,
        PRIVATE_ACTOR,
        PRIVATE_IDEMPOTENCY,
        PRIVATE_RESOURCE,
        PRIVATE_LEASE_OWNER,
        _token(retried),
        'PRIVATE-REQUEST-MARKER',
    )
    _assert_absent(response.text, markers)

    events_response = await jobs_api.client.get(
        f'/api/v1/jobs/{job.job_id}/events', headers=headers
    )
    assert events_response.status_code == 200, events_response.text
    events = events_response.json()
    assert [
        (event['event_type'], event['status'], event['attempt'], event['progress'], event['stage'])
        for event in events
    ] == [
        ('enqueued', 'queued', 0, 0, None),
        ('claimed', 'running', 1, 0, None),
        ('progress', 'running', 1, 40, 'generating_questions'),
        ('retry_scheduled', 'retry_wait', 1, 40, 'generating_questions'),
        ('claimed', 'running', 2, 40, 'generating_questions'),
        ('progress', 'running', 2, 95, 'review'),
        ('succeeded', 'succeeded', 2, 100, 'review'),
    ]
    assert events[2]['detail'] == {'completed_goals': 1}
    assert events[5]['detail'] == {'completed_samples': 1}
    assert [event['event_id'] for event in events] == sorted(event['event_id'] for event in events)
    assert events_response.headers['x-total-count'] == '7'
    assert events_response.headers['x-limit'] == '100'
    assert events_response.headers['x-has-more'] == 'false'
    assert 'x-next-before-event-id' not in events_response.headers
    for event in events:
        assert set(event) == JOB_EVENT_FIELDS
    _assert_absent(events_response.text, markers)

    bounded = await jobs_api.client.get(
        f'/api/v1/jobs/{job.job_id}/events?limit=2', headers=headers
    )
    assert bounded.status_code == 200
    assert [event['event_type'] for event in bounded.json()] == ['progress', 'succeeded']
    assert bounded.headers['x-total-count'] == '7'
    assert bounded.headers['x-limit'] == '2'
    assert bounded.headers['x-has-more'] == 'true'
    assert bounded.headers['x-next-before-event-id'] == str(bounded.json()[0]['event_id'])
    older_events = await jobs_api.client.get(
        f'/api/v1/jobs/{job.job_id}/events?limit=2&before_event_id='
        f'{bounded.headers["x-next-before-event-id"]}',
        headers=headers,
    )
    assert older_events.status_code == 200
    assert [event['event_type'] for event in older_events.json()] == [
        'retry_scheduled',
        'claimed',
    ]
    assert older_events.headers['x-total-count'] == '7'
    assert older_events.headers['x-has-more'] == 'true'
    event_pages = [bounded.json(), older_events.json()]
    cursor = older_events.headers.get('x-next-before-event-id')
    while cursor is not None:
        page_response = await jobs_api.client.get(
            f'/api/v1/jobs/{job.job_id}/events?limit=2&before_event_id={cursor}',
            headers=headers,
        )
        assert page_response.status_code == 200
        assert page_response.headers['x-total-count'] == '7'
        event_pages.append(page_response.json())
        cursor = page_response.headers.get('x-next-before-event-id')
    collected_event_ids = {
        event['event_id'] for page in event_pages for event in page
    }
    assert collected_event_ids == {event['event_id'] for event in events}
    assert all(
        [event['event_id'] for event in page] == sorted(event['event_id'] for event in page)
        for page in event_pages
    )
    invalid_events_limit = await jobs_api.client.get(
        f'/api/v1/jobs/{job.job_id}/events?limit=0', headers=headers
    )
    assert invalid_events_limit.status_code == 422

    listed = await jobs_api.client.get(
        '/api/v1/jobs?status=succeeded&job_type=dataset_generation', headers=headers
    )
    assert listed.status_code == 200, listed.text
    assert [item['job_id'] for item in listed.json()] == [str(job.job_id)]
    assert listed.headers['x-total-count'] == '1'
    assert listed.headers['x-limit'] == '100'
    assert listed.headers['x-offset'] == '0'
    assert 'x-next-offset' not in listed.headers
    assert set(listed.json()[0]) == JOB_RESPONSE_FIELDS
    assert PRIVATE_PAYLOAD not in listed.text
    empty_jobs = await jobs_api.client.get('/api/v1/jobs?status=queued', headers=headers)
    assert empty_jobs.json() == []
    assert empty_jobs.headers['x-total-count'] == '0'
    assert 'x-next-offset' not in empty_jobs.headers
    for query in ('limit=0', 'limit=1001', 'offset=-1', 'offset=abc', 'status=unknown', 'job_type='):
        assert (
            await jobs_api.client.get(f'/api/v1/jobs?{query}', headers=headers)
        ).status_code == 422
    for query in ('limit=0', 'limit=1001', 'before_event_id=0', 'before_event_id=-1', 'before_event_id=abc'):
        assert (
            await jobs_api.client.get(
                f'/api/v1/jobs/{job.job_id}/events?{query}', headers=headers
            )
        ).status_code == 422

    await jobs_api.client.get(f'/api/v1/jobs/{job.job_id}/events', headers=headers)
    terminal_cancel = await jobs_api.client.post(
        f'/api/v1/jobs/{job.job_id}/cancel', headers=headers
    )
    assert terminal_cancel.status_code == 200
    assert terminal_cancel.json()['status'] == 'succeeded'
    assert terminal_cancel.json()['cancellation_requested'] is False
    assert terminal_cancel.json()['cancellation_effective'] is False
    assert terminal_cancel.json()['cancellation_reason'] == 'already_succeeded'
    # The cancel projection exposes an audit event for the ignored request.
    assert terminal_cancel.json()['updated_at'] != updated_at
    events_after = await jobs_api.client.get(f'/api/v1/jobs/{job.job_id}/events', headers=headers)
    assert events_after.json()[-1]['event_type'] == 'cancellation_ignored'
    assert events_after.json()[-1]['detail'] == {'reason': 'already_succeeded'}


@pytest.mark.asyncio
async def test_jobs_cancel_states_and_final_stage_protection(jobs_api: JobsApiHarness) -> None:
    queue = jobs_api.queue
    headers = jobs_api.auth['preparer']
    queued = queue.enqueue(
        'page_enrichment',
        _job_payload(document_id='doc-queued', extra={'page_numbers': [2, 3]}),
    )
    visible = await jobs_api.client.get(f'/api/v1/jobs/{queued.job_id}', headers=headers)
    assert visible.status_code == 200
    assert visible.json()['page_numbers'] == [2, 3]
    assert visible.json()['status'] == 'queued'
    cancelled = await jobs_api.client.post(f'/api/v1/jobs/{queued.job_id}/cancel', headers=headers)
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert cancelled.json()['cancellation_requested'] is True
    assert cancelled.json()['cancellation_effective'] is True
    assert cancelled.json()['cancellation_reason'] == 'cancelled'
    queued_events = await jobs_api.client.get(
        f'/api/v1/jobs/{queued.job_id}/events', headers=headers
    )
    assert [event['event_type'] for event in queued_events.json()] == ['enqueued', 'cancelled']
    repeated = await jobs_api.client.post(f'/api/v1/jobs/{queued.job_id}/cancel', headers=headers)
    assert repeated.status_code == 200
    assert repeated.json()['status'] == 'cancelled'
    assert repeated.json()['cancellation_effective'] is True
    assert repeated.json()['cancellation_reason'] == 'already_cancelled'
    repeated_events = await jobs_api.client.get(
        f'/api/v1/jobs/{queued.job_id}/events', headers=headers
    )
    assert repeated_events.json() == queued_events.json()

    running = queue.enqueue(
        'page_enrichment',
        _job_payload(document_id='doc-running', extra={'page_numbers': [1]}),
    )
    claimed = queue.claim_next('worker-running')
    assert claimed is not None and claimed.job_id == running.job_id
    queue.update_progress(
        claimed.job_id,
        _token(claimed),
        stage='page_enrichment',
        progress=25,
        detail={'page_number': 1},
    )
    requested = await jobs_api.client.post(f'/api/v1/jobs/{running.job_id}/cancel', headers=headers)
    assert requested.status_code == 200
    assert requested.json()['status'] == 'running'
    assert requested.json()['cancellation_requested'] is True
    assert requested.json()['cancellation_effective'] is True
    assert requested.json()['cancellation_reason'] == 'cancellation_requested'
    requested_events = await jobs_api.client.get(
        f'/api/v1/jobs/{running.job_id}/events', headers=headers
    )
    assert requested_events.json()[-1]['event_type'] == 'cancellation_requested'
    assert requested_events.json()[-1]['status'] == 'running'
    with pytest.raises(JobCancelledError):
        queue.check_cancelled(claimed.job_id, _token(claimed))
    stopped = await jobs_api.client.get(f'/api/v1/jobs/{running.job_id}', headers=headers)
    assert stopped.json()['status'] == 'cancelled'
    assert stopped.json()['progress'] == 25
    assert stopped.json()['cancellation_requested'] is True
    stopped_events = await jobs_api.client.get(
        f'/api/v1/jobs/{running.job_id}/events', headers=headers
    )
    assert [event['event_type'] for event in stopped_events.json()] == [
        'enqueued',
        'claimed',
        'progress',
        'cancellation_requested',
        'cancelled',
    ]

    finalizing = queue.enqueue('dataset_generation', _job_payload(task_id='task-finalizing'))
    final_claim = queue.claim_next('worker-finalizing')
    assert final_claim is not None and final_claim.job_id == finalizing.job_id
    queue.update_progress(final_claim.job_id, _token(final_claim), stage='review', progress=95)
    ignored = await jobs_api.client.post(
        f'/api/v1/jobs/{finalizing.job_id}/cancel', headers=headers
    )
    assert ignored.status_code == 200
    assert ignored.json()['status'] == 'running'
    assert ignored.json()['cancellation_requested'] is False
    assert ignored.json()['cancellation_effective'] is False
    assert ignored.json()['cancellation_reason'] == 'final_stage'
    completed = queue.complete(
        final_claim.job_id,
        _token(final_claim),
        result={'task_id': 'task-finalizing', 'sample_ids': ['sample-1']},
    )
    assert completed.status.value == 'succeeded'
    final_events = await jobs_api.client.get(
        f'/api/v1/jobs/{finalizing.job_id}/events', headers=headers
    )
    event_types = [event['event_type'] for event in final_events.json()]
    assert event_types[-1] == 'succeeded'
    assert 'cancellation_requested' not in event_types
    assert 'cancelled' not in event_types

    failed = queue.enqueue('document_ingest', _job_payload(document_id='doc-failed'))
    failed_claim = queue.claim_next('worker-failed')
    assert failed_claim is not None and failed_claim.job_id == failed.job_id
    queue.fail(failed_claim.job_id, _token(failed_claim), 'invalid source', retryable=False)
    failed_response = await jobs_api.client.get(f'/api/v1/jobs/{failed.job_id}', headers=headers)
    assert failed_response.json()['status'] == 'failed'
    # Uncatalogued stored text is never published; the row itself is unchanged.
    assert failed_response.json()['error'] == JOB_PUBLIC_UNVERIFIED_ERROR
    assert queue.get(failed.job_id).error == 'invalid source'
    failed_cancel = await jobs_api.client.post(
        f'/api/v1/jobs/{failed.job_id}/cancel', headers=headers
    )
    assert failed_cancel.json()['status'] == 'failed'
    assert failed_cancel.json()['cancellation_requested'] is False
    assert failed_cancel.json()['cancellation_effective'] is False
    assert failed_cancel.json()['cancellation_reason'] == 'already_failed'


@pytest.mark.asyncio
async def test_jobs_http_auth_roles_scope_isolation_and_errors(jobs_api: JobsApiHarness) -> None:
    queue = jobs_api.queue
    visible = queue.enqueue(
        'page_enrichment',
        _job_payload(document_id='doc-visible', extra={'page_numbers': [1]}),
    )
    other_graph = queue.enqueue(
        'document_ingest',
        _job_payload(document_id='doc-graph-b', graph_scope='graph-b', corpus_id='corpus-b'),
    )
    other_corpus = queue.enqueue(
        'document_ingest',
        _job_payload(document_id='doc-corpus-b', graph_scope='graph-a', corpus_id='corpus-b'),
    )
    all_scopes = queue.enqueue(
        'dataset_generation',
        _job_payload(
            task_id='task-all',
            extra={'corpus_ids': ['corpus-a'], 'all_scopes': True},
        ),
    )
    missing_graph = queue.enqueue(
        'dataset_generation',
        {
            'task_id': 'task-no-graph',
            'corpus_id': 'corpus-a',
            'private_payload_marker': PRIVATE_PAYLOAD,
        },
    )
    private_markers = (
        PRIVATE_PAYLOAD,
        'doc-graph-b',
        'doc-corpus-b',
        'task-all',
        'task-no-graph',
    )

    missing_auth = await jobs_api.client.get('/api/v1/jobs')
    assert missing_auth.status_code == 401
    assert missing_auth.json() == {'detail': 'business login required'}
    assert missing_auth.headers['www-authenticate'] == 'Bearer'
    invalid_auth = await jobs_api.client.get(
        '/api/v1/jobs', headers={'Authorization': 'Bearer invalid-token'}
    )
    assert invalid_auth.status_code == 401
    assert invalid_auth.json() == {'detail': 'business session is invalid or expired'}
    assert invalid_auth.headers['www-authenticate'] == 'Bearer'

    preparer = jobs_api.auth['preparer']
    listed = await jobs_api.client.get('/api/v1/jobs', headers=preparer)
    assert listed.status_code == 200, listed.text
    assert [item['job_id'] for item in listed.json()] == [str(visible.job_id)]
    assert listed.headers['x-total-count'] == '1'
    assert listed.headers['x-offset'] == '0'
    assert 'x-next-offset' not in listed.headers
    _assert_absent(listed.text, private_markers)
    hidden_only_page = await jobs_api.client.get('/api/v1/jobs?offset=1', headers=preparer)
    assert hidden_only_page.json() == []
    assert hidden_only_page.headers['x-total-count'] == '1'
    assert hidden_only_page.headers['x-offset'] == '1'
    assert 'x-next-offset' not in hidden_only_page.headers

    visible_response = await jobs_api.client.get(f'/api/v1/jobs/{visible.job_id}', headers=preparer)
    assert visible_response.status_code == 200
    assert set(visible_response.json()) == JOB_RESPONSE_FIELDS
    _assert_absent(visible_response.text, private_markers)

    for hidden_job in (other_graph, other_corpus, all_scopes, missing_graph):
        detail = await jobs_api.client.get(f'/api/v1/jobs/{hidden_job.job_id}', headers=preparer)
        assert detail.status_code == 404
        assert detail.json() == {'detail': 'job not found'}
        events = await jobs_api.client.get(
            f'/api/v1/jobs/{hidden_job.job_id}/events', headers=preparer
        )
        assert events.status_code == 404
        _assert_absent(detail.text, private_markers)
        _assert_absent(events.text, private_markers)

    denied_cancel = await jobs_api.client.post(
        f'/api/v1/jobs/{other_graph.job_id}/cancel', headers=preparer
    )
    assert denied_cancel.status_code == 404
    assert denied_cancel.json() == {'detail': 'job not found'}
    assert queue.get(other_graph.job_id).status.value == 'queued'
    assert queue.list_events(other_graph.job_id)[-1].event_type == 'enqueued'
    assert queue.get(all_scopes.job_id).status.value == 'queued'

    reader = jobs_api.auth['reader']
    reader_detail = await jobs_api.client.get(f'/api/v1/jobs/{visible.job_id}', headers=reader)
    assert reader_detail.status_code == 200
    role_denied = await jobs_api.client.post(
        f'/api/v1/jobs/{visible.job_id}/cancel', headers=reader
    )
    assert role_denied.status_code == 403
    assert role_denied.json() == {'detail': 'insufficient business role'}
    assert queue.get(visible.job_id).status.value == 'queued'
    role_before_lookup = await jobs_api.client.post(
        f'/api/v1/jobs/{uuid4()}/cancel', headers=reader
    )
    assert role_before_lookup.status_code == 403

    admin = jobs_api.auth['admin']
    admin_list = await jobs_api.client.get('/api/v1/jobs', headers=admin)
    assert admin_list.status_code == 200
    assert admin_list.headers['x-total-count'] == '4'
    assert {item['job_id'] for item in admin_list.json()} == {
        str(visible.job_id),
        str(other_graph.job_id),
        str(other_corpus.job_id),
        str(all_scopes.job_id),
    }
    admin_first = await jobs_api.client.get('/api/v1/jobs?limit=2&offset=0', headers=admin)
    admin_second = await jobs_api.client.get('/api/v1/jobs?limit=2&offset=2', headers=admin)
    admin_beyond = await jobs_api.client.get('/api/v1/jobs?limit=2&offset=4', headers=admin)
    assert admin_first.headers['x-total-count'] == '4'
    assert admin_first.headers['x-next-offset'] == '2'
    assert admin_second.headers['x-total-count'] == '4'
    assert 'x-next-offset' not in admin_second.headers
    assert admin_beyond.json() == []
    assert admin_beyond.headers['x-total-count'] == '4'
    assert admin_beyond.headers['x-offset'] == '4'
    assert 'x-next-offset' not in admin_beyond.headers
    assert [item['job_id'] for item in admin_first.json()] + [
        item['job_id'] for item in admin_second.json()
    ] == [item['job_id'] for item in admin_list.json()]
    _assert_absent(admin_first.text, ('task-no-graph', 'missing-graph'))
    assert (
        await jobs_api.client.get(f'/api/v1/jobs/{all_scopes.job_id}', headers=admin)
    ).status_code == 200
    missing_graph_detail = await jobs_api.client.get(
        f'/api/v1/jobs/{missing_graph.job_id}', headers=admin
    )
    assert missing_graph_detail.status_code == 404

    cancelled = await jobs_api.client.post(
        f'/api/v1/jobs/{visible.job_id}/cancel', headers=preparer
    )
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert cancelled.json()['cancellation_requested'] is True
    assert cancelled.json()['cancellation_effective'] is True
    assert cancelled.json()['cancellation_reason'] == 'cancelled'
    assert queue.get(visible.job_id).status.value == 'cancelled'

    invalid_uuid = await jobs_api.client.get('/api/v1/jobs/not-a-uuid', headers=preparer)
    assert invalid_uuid.status_code == 422
    missing_uuid = await jobs_api.client.get(f'/api/v1/jobs/{uuid4()}', headers=preparer)
    assert missing_uuid.status_code == 404
    assert missing_uuid.json() == {'detail': 'job not found'}
    missing_cancel = await jobs_api.client.post(f'/api/v1/jobs/{uuid4()}/cancel', headers=preparer)
    assert missing_cancel.status_code == 404
    assert missing_cancel.json() == {'detail': 'job not found'}
