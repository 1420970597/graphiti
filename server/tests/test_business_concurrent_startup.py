from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import textwrap
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from business_core.documents import (
    DOCUMENT_INTEGRITY_REPORT_VERSION,
    CorpusScope,
    DocumentManifest,
    PageContent,
    chunk_pages,
)

from graph_service.business.document_store import StoredDocument

BARRIER_TIMEOUT_SECONDS = 60.0
PROCESS_TIMEOUT_SECONDS = 60.0
READY_POLL_SECONDS = 0.005

_STARTUP_SCRIPT = textwrap.dedent(
    """
    import os
    import time
    from pathlib import Path


    def wait_for_go() -> None:
        barrier_dir = Path(os.environ['TEST_BUSINESS_STARTUP_BARRIER_DIR'])
        role = os.environ['TEST_BUSINESS_STARTUP_ROLE']
        (barrier_dir / f'{role}.ready').write_text('ready')
        deadline = time.monotonic() + float(os.environ['TEST_BUSINESS_STARTUP_TIMEOUT'])
        go_file = barrier_dir / 'go'
        while not go_file.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError('startup synchronization barrier timed out')
            time.sleep(0.002)


    def main() -> None:
        role = os.environ['TEST_BUSINESS_STARTUP_ROLE']
        from graph_service.config import get_settings

        settings = get_settings()
        if role == 'api':
            from graph_service.business.auth import get_business_user_store
            from graph_service.business.documents_router import get_document_store
            from graph_service.business.exports import DatasetExportRepository
            from graph_service.business.router import get_business_repository
            from graph_service.business.source_policy import ensure_source_policy_schema
        elif role == 'worker':
            from graph_service.business.documents_router import get_document_store
            from graph_service.business.jobs import SQLiteJobQueue
            from graph_service.business.repository import BusinessRepository
            from graph_service.business.worker import BusinessJobWorker
        else:
            raise ValueError(f'unknown startup role: {role}')

        wait_for_go()
        if role == 'api':
            user_store = get_business_user_store()
            if not user_store.has_users():
                raise RuntimeError(
                    'business user database is empty; configure bootstrap admin credentials '
                    'for first start'
                )
            get_document_store()
            repository = get_business_repository()
            ensure_source_policy_schema(repository)
            DatasetExportRepository(repository).purge_expired()
        else:
            queue = SQLiteJobQueue(settings.business_database_path)
            repository = BusinessRepository(settings.business_database_path)
            document_store = get_document_store()
            BusinessJobWorker(
                queue=queue,
                business_repository=repository,
                document_store=document_store,
                settings=settings,
            )


    if __name__ == '__main__':
        main()
    """
)


@dataclass(frozen=True)
class StartupResult:
    role: str
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool


@dataclass(frozen=True)
class LegacyExportSeed:
    export_id: str
    legacy_export_manifest: dict[str, Any]
    export_content: bytes


def _seed_legacy_database(database_path: Path) -> LegacyExportSeed:
    page = PageContent(
        document_id='legacy-document',
        page_number=1,
        text='Legacy source text for startup migration.',
    )
    scope = CorpusScope(
        corpus_id='legacy-corpus',
        group_id='legacy-graph',
        display_name='Legacy corpus',
    )
    manifest = DocumentManifest(
        document_id='legacy-document',
        file_name='legacy-document.pdf',
        file_sha256='a' * 64,
        parser_version='legacy-parser-v1',
        page_count=1,
        status='parsed',
    )
    legacy_document = StoredDocument(
        **manifest.model_dump(),
        corpus_id=scope.corpus_id,
        group_id=scope.group_id,
        storage_key='legacy-document.pdf',
        pages=[page],
        chunks=chunk_pages([page], scope=scope, parser_version=manifest.parser_version),
    )
    legacy_document_payload = json.dumps(
        legacy_document.model_dump(mode='json', exclude={'integrity_report'}),
        sort_keys=True,
    )
    legacy_profile_payload = json.dumps({'name': 'legacy-extraction-profile'}, sort_keys=True)
    legacy_task_payload = json.dumps(
        {
            'task_id': 'legacy-task',
            'scenario_id': '20000000-0000-4000-8000-000000000001',
            'scenario_snapshot_version': 1,
            'graph_scope': 'legacy-scope',
        },
        sort_keys=True,
    )
    timestamp = '2026-01-01T00:00:00+00:00'
    scenario_id = '20000000-0000-4000-8000-000000000002'
    template_id = '20000000-0000-4000-8000-000000000003'
    task_id = '20000000-0000-4000-8000-000000000004'
    job_id = '20000000-0000-4000-8000-000000000005'
    user_id = '20000000-0000-4000-8000-000000000006'
    export_id = '20000000-0000-4000-8000-000000000007'
    session_hash = 'a' * 64
    export_content = b'legacy-export-content'
    legacy_export_manifest = {
        'export_id': export_id,
        'actor': 'legacy-admin',
        'format': 'alpaca',
        'schema_version': 'alpaca.v1',
        'sample_count': 1,
        'sample_ids': ['legacy-sample'],
        'filters': {},
        'graph_scopes': ['legacy-scope'],
        'corpus_ids': ['legacy-corpus'],
        'source_document_ids': ['legacy-document'],
        'source_document_versions': [{'document_id': 'legacy-document', 'version': 'v1'}],
        'scenario_snapshot_versions': ['legacy-scenario:1'],
        'scenario_snapshot_hashes': [],
        'template_versions': ['legacy-template:v1'],
        'code_version': 'legacy-code-v1',
        'validation': {'valid': True},
        'file_sha256': hashlib.sha256(export_content).hexdigest(),
        'file_name': 'legacy-export.jsonl',
        'media_type': 'application/jsonl',
        'created_at': timestamp,
        'expires_at': '2099-01-01T00:00:00+00:00',
    }
    legacy_export_payload = json.dumps(legacy_export_manifest, sort_keys=True)

    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE scenario_templates (
                template_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                published_at TEXT,
                PRIMARY KEY (template_id, version)
            );
            CREATE TABLE scenario_snapshots (
                scenario_id TEXT NOT NULL,
                snapshot_version INTEGER NOT NULL,
                template_id TEXT NOT NULL,
                template_version INTEGER NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (scenario_id, snapshot_version),
                FOREIGN KEY (template_id, template_version)
                    REFERENCES scenario_templates (template_id, version)
            );
            CREATE TABLE dataset_tasks (
                task_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                scenario_id TEXT NOT NULL,
                scenario_snapshot_version INTEGER NOT NULL,
                graph_scope TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL,
                error TEXT,
                idempotency_key TEXT UNIQUE,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE dataset_samples (
                sample_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE dataset_exports (
                export_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL,
                content BLOB NOT NULL
            );
            CREATE TABLE graph_relation_reviews (
                graph_scope TEXT NOT NULL,
                edge_uuid TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN (
                    'supported', 'partially_supported', 'unsupported'
                )),
                reviewer TEXT NOT NULL,
                note TEXT NOT NULL,
                evidence_sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (graph_scope, edge_uuid)
            );
            CREATE TABLE audit_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                object_ref TEXT NOT NULL,
                method TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                previous_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL UNIQUE
            );
            CREATE TABLE business_jobs (
                job_id TEXT PRIMARY KEY,
                job_type TEXT NOT NULL,
                payload TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                max_attempts INTEGER NOT NULL,
                progress INTEGER NOT NULL,
                stage TEXT,
                error TEXT,
                idempotency_key TEXT UNIQUE,
                lease_owner TEXT,
                lease_token TEXT,
                lease_expires_at TEXT,
                cancellation_requested INTEGER NOT NULL,
                available_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE business_job_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL REFERENCES business_jobs(job_id),
                event_type TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT,
                progress INTEGER NOT NULL,
                attempt INTEGER NOT NULL,
                detail TEXT,
                occurred_at TEXT NOT NULL
            );
            CREATE TABLE business_documents (
                document_id TEXT PRIMARY KEY,
                corpus_id TEXT NOT NULL,
                group_id TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(corpus_id, file_sha256)
            );
            CREATE TABLE business_graph_embedding_profiles (
                group_id TEXT PRIMARY KEY,
                profile_id TEXT NOT NULL,
                model_id TEXT NOT NULL,
                dimension INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE business_graph_extraction_profiles (
                group_id TEXT NOT NULL,
                version INTEGER NOT NULL,
                profile_hash TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(group_id, version),
                UNIQUE(group_id, profile_hash)
            );
            CREATE TABLE business_users (
                user_id TEXT PRIMARY KEY,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                roles_json TEXT NOT NULL,
                corpus_ids_json TEXT,
                graph_scopes_json TEXT,
                is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE business_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES business_users(user_id),
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT
            );
            CREATE TABLE business_login_attempts (
                bucket_hash TEXT PRIMARY KEY,
                window_started_at TEXT NOT NULL,
                attempts INTEGER NOT NULL CHECK (attempts > 0)
            );
            CREATE INDEX business_login_attempts_window
                ON business_login_attempts(window_started_at);
            """
        )
        connection.execute(
            'INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?)',
            (timestamp,),
        )
        connection.execute(
            'INSERT INTO scenario_templates '
            '(template_id, version, status, payload, created_at, updated_at, published_at) '
            'VALUES (?, 1, ?, ?, ?, ?, ?)',
            (
                template_id,
                'published',
                json.dumps({'name': 'Legacy template'}, sort_keys=True),
                timestamp,
                timestamp,
                timestamp,
            ),
        )
        connection.execute(
            'INSERT INTO scenario_snapshots '
            '(scenario_id, snapshot_version, template_id, template_version, payload, created_at) '
            'VALUES (?, 1, ?, 1, ?, ?)',
            (
                scenario_id,
                template_id,
                json.dumps({'data': {'legacy': True}}, sort_keys=True),
                timestamp,
            ),
        )
        connection.execute(
            'INSERT INTO dataset_tasks '
            '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
            'status, progress, error, idempotency_key, created_at, updated_at) '
            'VALUES (?, ?, ?, 1, ?, ?, 0, NULL, NULL, ?, ?)',
            (task_id, 'generation', scenario_id, 'legacy-scope', 'queued', timestamp, timestamp),
        )
        connection.execute(
            'INSERT INTO dataset_samples VALUES (?, ?, ?, ?, ?, ?)',
            ('legacy-sample', task_id, 'approved', '{}', timestamp, timestamp),
        )
        connection.execute(
            'INSERT INTO dataset_exports VALUES (?, ?, ?, ?)',
            (export_id, timestamp, legacy_export_payload, export_content),
        )
        connection.execute(
            'INSERT INTO audit_events '
            '(event_id, actor, action, object_ref, method, status_code, created_at, '
            'previous_hash, event_hash) VALUES (1, ?, ?, ?, ?, 200, ?, ?, ?)',
            ('legacy-actor', 'GET', '/api/v1/legacy', 'GET', timestamp, '', 'legacy-event-hash'),
        )
        connection.execute(
            'INSERT INTO business_jobs VALUES '
            '(?, ?, ?, ?, ?, 0, 3, 0, NULL, NULL, NULL, NULL, NULL, NULL, 0, ?, ?, ?)',
            (
                job_id,
                'dataset_generation',
                legacy_task_payload,
                'legacy-request-hash',
                'queued',
                timestamp,
                timestamp,
                timestamp,
            ),
        )
        connection.execute(
            'INSERT INTO business_job_events '
            '(job_id, event_type, status, stage, progress, attempt, detail, occurred_at) '
            'VALUES (?, ?, ?, NULL, 0, 0, NULL, ?)',
            (job_id, 'enqueued', 'queued', timestamp),
        )
        connection.execute(
            'INSERT INTO business_documents VALUES (?, ?, ?, ?, ?, ?)',
            (
                'legacy-document',
                scope.corpus_id,
                scope.group_id,
                manifest.file_sha256,
                legacy_document_payload,
                timestamp,
            ),
        )
        connection.execute(
            'INSERT INTO business_graph_embedding_profiles VALUES (?, ?, ?, ?, ?)',
            (scope.group_id, 'legacy-embedding-profile', 'legacy-model', 4096, timestamp),
        )
        connection.execute(
            'INSERT INTO business_graph_extraction_profiles VALUES (?, 1, ?, ?, ?)',
            (scope.group_id, 'legacy-profile-hash', legacy_profile_payload, timestamp),
        )
        connection.execute(
            'INSERT INTO business_users VALUES (?, ?, ?, ?, NULL, NULL, 1, ?, ?)',
            (
                user_id,
                'legacy-admin',
                'legacy-password-hash',
                json.dumps(['system_admin']),
                timestamp,
                timestamp,
            ),
        )
        connection.execute(
            'INSERT INTO business_sessions VALUES (?, ?, ?, ?, NULL)',
            (
                session_hash,
                user_id,
                timestamp,
                '2099-01-01T00:00:00+00:00',
            ),
        )
        connection.execute(
            'INSERT INTO business_login_attempts VALUES (?, ?, ?)',
            ('legacy-bucket', timestamp, 10),
        )
        connection.commit()
    finally:
        connection.close()
    return LegacyExportSeed(
        export_id=export_id,
        legacy_export_manifest=legacy_export_manifest,
        export_content=export_content,
    )


def _run_concurrent_startup(tmp_path: Path) -> dict[str, StartupResult]:
    server_root = Path(__file__).resolve().parents[1]
    workspace_root = server_root.parent
    database_path = tmp_path / 'business.db'
    storage_path = tmp_path / 'documents'
    barrier_dir = tmp_path / 'barrier'
    barrier_dir.mkdir()

    environment = os.environ.copy()
    environment.update(
        {
            'BUSINESS_DATABASE_PATH': str(database_path),
            'BUSINESS_STORAGE_PATH': str(storage_path),
            'BUSINESS_AUTH_BOOTSTRAP_USERNAME': 'startup-admin',
            'BUSINESS_AUTH_BOOTSTRAP_PASSWORD': 'startup-admin-password',
            'GRAPHITI_TELEMETRY_ENABLED': 'false',
            'LLM_API_KEY': 'test-only-llm-key',
            'OPENAI_API_KEY': 'test-only-llm-key',
            'TEST_BUSINESS_STARTUP_BARRIER_DIR': str(barrier_dir),
            'TEST_BUSINESS_STARTUP_TIMEOUT': str(BARRIER_TIMEOUT_SECONDS),
        }
    )
    python_path = [entry for entry in environment.get('PYTHONPATH', '').split(os.pathsep) if entry]
    for candidate in (str(workspace_root), str(server_root)):
        if candidate not in python_path:
            python_path.append(candidate)
    environment['PYTHONPATH'] = os.pathsep.join(python_path)

    processes: dict[str, subprocess.Popen[str]] = {}
    for role in ('api', 'worker'):
        role_environment = environment.copy()
        role_environment['TEST_BUSINESS_STARTUP_ROLE'] = role
        processes[role] = subprocess.Popen(
            [sys.executable, '-c', _STARTUP_SCRIPT],
            cwd=server_root,
            env=role_environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    results: dict[str, StartupResult] = {}
    timed_out_roles: set[str] = set()
    try:
        ready_deadline = time.monotonic() + BARRIER_TIMEOUT_SECONDS
        while not all((barrier_dir / f'{role}.ready').exists() for role in ('api', 'worker')):
            if any(process.poll() is not None for process in processes.values()):
                break
            if time.monotonic() >= ready_deadline:
                break
            time.sleep(READY_POLL_SECONDS)
        else:
            (barrier_dir / 'go').write_text('go')

        for role, process in processes.items():
            try:
                stdout, stderr = process.communicate(timeout=PROCESS_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                timed_out_roles.add(role)
                process.kill()
                stdout, stderr = process.communicate()
            results[role] = StartupResult(
                role=role,
                returncode=process.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=role in timed_out_roles,
            )
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.kill()
                process.communicate()
    return results


def _assert_startup_succeeded(results: dict[str, StartupResult]) -> None:
    failures = []
    for role in ('api', 'worker'):
        result = results.get(role)
        if result is None:
            failures.append(f'{role}: no startup result')
            continue
        if result.timed_out:
            failures.append(
                f'{role}: timed out\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}'
            )
        elif result.returncode != 0:
            failures.append(
                f'{role}: exit {result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}'
            )
    if failures:
        raise AssertionError('concurrent startup failed:\n' + '\n'.join(failures))


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }


def _columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info('{table}')")}


def _indexes(connection: sqlite3.Connection, table: str) -> dict[str, tuple[bool, str, bool]]:
    return {
        row[1]: (bool(row[2]), row[3], bool(row[4]))
        for row in connection.execute(f"PRAGMA index_list('{table}')")
    }


def _triggers(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")
    }


def _assert_expected_schema(connection: sqlite3.Connection) -> None:
    required_tables = {
        'schema_migrations',
        'scenario_templates',
        'scenario_snapshots',
        'generation_templates',
        'dataset_tasks',
        'dataset_samples',
        'dataset_sample_returns',
        'dataset_sample_return_children',
        'dataset_exports',
        'graph_relation_reviews',
        'graph_fact_retirements',
        'audit_events',
        'business_jobs',
        'business_job_events',
        'business_job_queue_migrations',
        'business_job_queue_rotation',
        'business_job_idempotency_aliases',
        'business_model_call_admissions',
        'business_model_call_attempts',
        'business_documents',
        'business_graph_embedding_profiles',
        'business_graph_extraction_profiles',
        'business_graph_extraction_profile_pins',
        'business_users',
        'business_sessions',
        'business_login_attempts',
        'source_export_policies',
        'system_settings',
    }
    tables = _table_names(connection)
    assert required_tables <= tables
    assert not any(table.endswith('_legacy') for table in tables)

    expected_columns = {
        'scenario_templates': {
            'template_id',
            'version',
            'status',
            'payload',
            'created_at',
            'updated_at',
            'published_at',
            'submitted_at',
            'reviewed_at',
            'reviewed_by',
            'review_note',
        },
        'scenario_snapshots': {
            'scenario_id',
            'snapshot_version',
            'template_id',
            'template_version',
            'graph_scope',
            'payload',
            'input_parameters',
            'overrides',
            'instantiation_diff',
            'created_at',
        },
        'generation_templates': {
            'template_id',
            'version',
            'template_kind',
            'status',
            'payload',
            'created_at',
            'updated_at',
            'submitted_at',
            'submitted_by_user_id',
            'reviewed_at',
            'reviewed_by',
            'review_note',
            'published_at',
        },
        'dataset_exports': {'export_id', 'created_at', 'payload', 'content', 'archived_at'},
        'graph_fact_retirements': {
            'graph_scope',
            'fact_kind',
            'fact_uuid',
            'revision',
            'record_version',
            'action',
            'replacement_fact_kind',
            'replacement_fact_uuid',
            'actor',
            'reason',
            'created_at',
        },
        'audit_events': {
            'event_id',
            'actor',
            'action',
            'object_ref',
            'details_json',
            'method',
            'status_code',
            'created_at',
            'previous_hash',
            'event_hash',
        },
        'business_jobs': {
            'job_id',
            'job_type',
            'payload',
            'request_hash',
            'status',
            'attempt',
            'max_attempts',
            'progress',
            'stage',
            'error',
            'result',
            'domain_reconciled',
            'idempotency_key',
            'resource_key',
            'actor_subject',
            'resource_identity',
            'lease_owner',
            'lease_token',
            'lease_expires_at',
            'cancellation_requested',
            'available_at',
            'created_at',
            'updated_at',
        },
        'business_job_events': {
            'event_id',
            'job_id',
            'event_type',
            'status',
            'stage',
            'progress',
            'attempt',
            'detail',
            'occurred_at',
        },
        'business_documents': {
            'document_id',
            'corpus_id',
            'group_id',
            'file_sha256',
            'payload',
            'created_at',
        },
        'business_graph_embedding_profiles': {
            'group_id',
            'profile_id',
            'model_id',
            'dimension',
            'created_at',
        },
        'business_graph_extraction_profiles': {
            'group_id',
            'version',
            'profile_hash',
            'payload',
            'created_at',
        },
        'business_graph_extraction_profile_pins': {
            'group_id',
            'version',
            'profile_hash',
            'created_at',
        },
        'business_users': {
            'user_id',
            'username',
            'password_hash',
            'roles_json',
            'corpus_ids_json',
            'graph_scopes_json',
            'is_active',
            'created_at',
            'updated_at',
        },
        'business_sessions': {
            'token_hash',
            'user_id',
            'created_at',
            'expires_at',
            'revoked_at',
        },
        'business_login_attempts': {
            'bucket_hash',
            'window_started_at',
            'failed_attempts',
            'pending_attempts',
        },
        'source_export_policies': {
            'document_id',
            'export_enabled',
            'reason',
            'updated_by',
            'updated_at',
        },
    }
    for table, columns in expected_columns.items():
        assert columns <= _columns(connection, table), table

    assert 'attempts' not in _columns(connection, 'business_login_attempts')
    profile_indexes = _indexes(connection, 'business_graph_extraction_profiles')
    assert not any(unique and origin == 'u' for unique, origin, _ in profile_indexes.values())
    document_unique_columns = {
        tuple(row[2] for row in connection.execute(f"PRAGMA index_info('{index_name}')"))
        for index_name, (unique, _origin, _partial) in _indexes(
            connection, 'business_documents'
        ).items()
        if unique
    }
    assert ('corpus_id', 'group_id', 'file_sha256') in document_unique_columns
    assert ('corpus_id', 'file_sha256') not in document_unique_columns

    expected_indexes = {
        'dataset_samples_task_status': ('dataset_samples', False, False),
        'dataset_tasks_idempotency_actor_scope': ('dataset_tasks', True, True),
        'dataset_exports_created_at': ('dataset_exports', False, False),
        'generation_templates_kind_status': ('generation_templates', False, False),
        'business_jobs_ready': ('business_jobs', False, False),
        'business_jobs_expired_lease': ('business_jobs', False, False),
        'business_jobs_active_resource': ('business_jobs', True, True),
        'business_jobs_resource': ('business_jobs', False, False),
        'business_jobs_resource_identity': ('business_jobs', False, True),
        'business_jobs_actor_active': ('business_jobs', False, True),
        'business_jobs_idempotency_actor_scope': ('business_jobs', True, True),
        'business_jobs_unreconciled': ('business_jobs', False, True),
        'business_job_idempotency_aliases_job': (
            'business_job_idempotency_aliases',
            False,
            False,
        ),
        'business_job_idempotency_aliases_actor_scope': (
            'business_job_idempotency_aliases',
            True,
            True,
        ),
        'business_job_events_job': ('business_job_events', False, False),
        'business_model_call_admissions_running': (
            'business_model_call_admissions',
            False,
            False,
        ),
        'business_model_call_admissions_actor': (
            'business_model_call_admissions',
            False,
            False,
        ),
        'business_model_call_admissions_updated': (
            'business_model_call_admissions',
            False,
            False,
        ),
        'business_model_call_admissions_actor_key_scope': (
            'business_model_call_admissions',
            True,
            True,
        ),
        'business_model_call_attempts_actor_window': (
            'business_model_call_attempts',
            False,
            False,
        ),
        'business_sessions_user_id': ('business_sessions', False, False),
        'business_login_attempts_window': ('business_login_attempts', False, False),
    }
    for index_name, (table, expected_unique, expected_partial) in expected_indexes.items():
        indexes = _indexes(connection, table)
        assert index_name in indexes, (table, index_name)
        unique, _origin, partial = indexes[index_name]
        assert unique is expected_unique, index_name
        assert partial is expected_partial, index_name

    assert {
        'audit_events_no_update',
        'audit_events_no_delete',
        'immutable_scenario_snapshots_update',
        'immutable_scenario_snapshots_delete',
        'immutable_graph_extraction_profiles_update',
        'immutable_graph_extraction_profiles_delete',
        'immutable_generation_templates_update',
        'immutable_generation_templates_delete',
        'immutable_graph_fact_retirements_update',
        'immutable_graph_fact_retirements_delete',
    } <= _triggers(connection)


def test_concurrent_api_and_worker_startup_on_fresh_database(tmp_path):
    results = _run_concurrent_startup(tmp_path)
    _assert_startup_succeeded(results)

    database_path = tmp_path / 'business.db'
    with closing(sqlite3.connect(database_path)) as connection:
        _assert_expected_schema(connection)
        assert connection.execute(
            'SELECT version FROM schema_migrations ORDER BY version'
        ).fetchall() == [(version,) for version in [*range(1, 9), 12, 13, 14]]
        users = connection.execute(
            'SELECT username, roles_json, corpus_ids_json, graph_scopes_json FROM business_users'
        ).fetchall()
        assert users == [('startup-admin', '["system_admin"]', None, None)]


def test_concurrent_api_and_worker_startup_migrates_legacy_database(tmp_path):
    database_path = tmp_path / 'business.db'
    seeded_export = _seed_legacy_database(database_path)

    results = _run_concurrent_startup(tmp_path)
    _assert_startup_succeeded(results)

    with closing(sqlite3.connect(database_path)) as connection:
        connection.row_factory = sqlite3.Row
        _assert_expected_schema(connection)
        migrations = connection.execute(
            'SELECT version, applied_at FROM schema_migrations ORDER BY version'
        ).fetchall()
        assert [row['version'] for row in migrations] == [*range(1, 9), 12, 13, 14]
        assert migrations[0]['applied_at'] == '2026-01-01T00:00:00+00:00'

        template = connection.execute(
            'SELECT payload, submitted_at, reviewed_at, reviewed_by, review_note '
            "FROM scenario_templates WHERE template_id = '20000000-0000-4000-8000-000000000003'"
        ).fetchone()
        assert template is not None
        assert json.loads(template['payload']) == {'name': 'Legacy template'}
        assert {
            template['submitted_at'],
            template['reviewed_at'],
            template['reviewed_by'],
            template['review_note'],
        } == {None}

        snapshot = connection.execute(
            'SELECT graph_scope, payload, input_parameters, overrides, instantiation_diff '
            "FROM scenario_snapshots WHERE scenario_id = '20000000-0000-4000-8000-000000000002'"
        ).fetchone()
        assert snapshot is not None
        assert snapshot['graph_scope'] == 'legacy-scope'
        assert json.loads(snapshot['payload']) == {'data': {'legacy': True}}
        assert (
            snapshot['input_parameters'],
            snapshot['overrides'],
            snapshot['instantiation_diff'],
        ) == (None, None, None)

        task = connection.execute(
            'SELECT task_id, graph_scope, status FROM dataset_tasks'
        ).fetchone()
        assert task is not None
        assert tuple(task) == (
            '20000000-0000-4000-8000-000000000004',
            'legacy-scope',
            'queued',
        )

        export = connection.execute(
            'SELECT export_id, payload, content, archived_at FROM dataset_exports'
        ).fetchone()
        assert export is not None
        assert export['export_id'] == seeded_export.export_id
        assert json.loads(export['payload']) == seeded_export.legacy_export_manifest
        assert bytes(export['content']) == seeded_export.export_content
        assert export['archived_at'] is None

        audit = connection.execute(
            'SELECT event_id, actor, action, object_ref, details_json, method, status_code, '
            'created_at, previous_hash, event_hash FROM audit_events'
        ).fetchone()
        assert audit is not None
        assert tuple(audit) == (
            1,
            'legacy-actor',
            'GET',
            '/api/v1/legacy',
            '{}',
            'GET',
            200,
            '2026-01-01T00:00:00+00:00',
            '',
            'legacy-event-hash',
        )

        job = connection.execute(
            'SELECT job_id, job_type, status, result, domain_reconciled, resource_key, payload '
            'FROM business_jobs'
        ).fetchone()
        assert job is not None
        assert job['job_id'] == '20000000-0000-4000-8000-000000000005'
        assert job['job_type'] == 'dataset_generation'
        assert job['status'] == 'queued'
        assert job['result'] is None
        assert job['domain_reconciled'] == 0
        assert job['resource_key'] == 'dataset-generation:legacy-task'
        assert json.loads(job['payload']) == {
            'task_id': 'legacy-task',
            'scenario_id': '20000000-0000-4000-8000-000000000001',
            'scenario_snapshot_version': 1,
            'graph_scope': 'legacy-scope',
        }
        event = connection.execute(
            'SELECT job_id, event_type, status, progress, attempt FROM business_job_events'
        ).fetchone()
        assert event is not None
        assert tuple(event) == (job['job_id'], 'enqueued', 'queued', 0, 0)

        document = connection.execute(
            'SELECT document_id, corpus_id, group_id, file_sha256, payload FROM business_documents'
        ).fetchone()
        assert document is not None
        assert document['document_id'] == 'legacy-document'
        assert document['corpus_id'] == 'legacy-corpus'
        assert document['group_id'] == 'legacy-graph'
        assert document['file_sha256'] == 'a' * 64
        document_payload = json.loads(document['payload'])
        assert document_payload['document_id'] == 'legacy-document'
        report = document_payload['integrity_report']
        assert report['algorithm_version'] == DOCUMENT_INTEGRITY_REPORT_VERSION
        assert report['declared_page_count'] == 1
        assert report['declared_page_count_verified'] is False
        assert report['structure_complete'] is True

        embedding_profile = connection.execute(
            'SELECT group_id, profile_id, model_id, dimension FROM business_graph_embedding_profiles'
        ).fetchone()
        assert embedding_profile is not None
        assert tuple(embedding_profile) == (
            'legacy-graph',
            'legacy-embedding-profile',
            'legacy-model',
            4096,
        )

        extraction_profile = connection.execute(
            'SELECT group_id, version, profile_hash, payload '
            'FROM business_graph_extraction_profiles'
        ).fetchone()
        assert extraction_profile is not None
        assert extraction_profile['group_id'] == 'legacy-graph'
        assert extraction_profile['version'] == 1
        assert extraction_profile['profile_hash'] == 'legacy-profile-hash'
        assert json.loads(extraction_profile['payload']) == {'name': 'legacy-extraction-profile'}

        user = connection.execute(
            'SELECT user_id, username, password_hash, roles_json, is_active FROM business_users'
        ).fetchone()
        assert user is not None
        assert tuple(user) == (
            '20000000-0000-4000-8000-000000000006',
            'legacy-admin',
            'legacy-password-hash',
            '["system_admin"]',
            1,
        )
        session = connection.execute(
            'SELECT token_hash, user_id, created_at, expires_at, revoked_at FROM business_sessions'
        ).fetchone()
        assert session is not None
        assert tuple(session) == (
            'a' * 64,
            '20000000-0000-4000-8000-000000000006',
            '2026-01-01T00:00:00+00:00',
            '2099-01-01T00:00:00+00:00',
            None,
        )
        login_attempt = connection.execute(
            'SELECT bucket_hash, window_started_at, failed_attempts, pending_attempts '
            'FROM business_login_attempts'
        ).fetchone()
        assert login_attempt is not None
        assert tuple(login_attempt) == (
            'legacy-bucket',
            '2026-01-01T00:00:00+00:00',
            10,
            0,
        )
