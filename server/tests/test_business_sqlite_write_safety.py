from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.models import (
    DatasetTask,
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import (
    BusinessRepository,
    IdempotencyConflictError,
    TemplateConflictError,
)
from graph_service.business.router import get_business_repository
from graph_service.business_app import app

TEMPLATE_CONFLICT_DETAIL = 'scenario template already exists'
TASK_IDEMPOTENCY_CONFLICT_DETAIL = 'idempotency key has already been used with different task input'


@pytest.fixture
def repository():
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository):
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='synthetic-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_business_principal, None)


def _published_snapshot(
    repository: BusinessRepository, *, graph_scope: str = 'synthetic-scope'
) -> ScenarioSnapshot:
    template = repository.create_template(
        ScenarioTemplateCreate(name='Synthetic scenario template')
    )
    repository.submit_template_for_review(
        template.template_id, template.version, actor='synthetic-admin'
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-reviewer',
    )
    repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='synthetic-admin',
    )
    return repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope=graph_scope,
        )
    )


def _task_request(
    snapshot: ScenarioSnapshot,
    *,
    idempotency_key: str | None = None,
    task_type: str = 'synthetic_generation',
) -> TaskCreate:
    return TaskCreate(
        task_type=task_type,
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        graph_scope=snapshot.graph_scope or 'synthetic-scope',
        idempotency_key=idempotency_key,
    )


@pytest.mark.asyncio
async def test_duplicate_template_id_returns_fixed_409_and_connection_stays_usable(
    client, repository
):
    template_id = uuid4()
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'template_id': str(template_id),
            'name': 'Synthetic original template',
        },
    )
    assert created.status_code == 201, created.text
    secret = 'PRIVATE-DUPLICATE-TEMPLATE-MARKER'
    duplicate = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'template_id': str(template_id),
            'name': secret,
            'description': f'{secret}-description',
        },
    )

    assert duplicate.status_code == 409, duplicate.text
    assert duplicate.json() == {'detail': TEMPLATE_CONFLICT_DETAIL}
    assert secret not in duplicate.text
    assert repository._connection.in_transaction is False

    with pytest.raises(TemplateConflictError, match='already exists'):
        repository.create_template(
            ScenarioTemplateCreate(template_id=template_id, name=f'{secret}-repository')
        )
    assert repository._connection.in_transaction is False

    follow_up = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Synthetic follow-up template'},
    )
    assert follow_up.status_code == 201, follow_up.text
    stored = repository.get_template(template_id)
    assert stored is not None
    assert stored.name == 'Synthetic original template'


def test_unexpected_template_write_failure_rolls_back_without_conflict_mapping(repository):
    template_id = UUID('aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa')
    repository._connection.execute(
        f"""
        CREATE TRIGGER reject_synthetic_template_write
        BEFORE INSERT ON scenario_templates
        WHEN NEW.template_id = '{template_id}'
        BEGIN
            SELECT RAISE(ABORT, 'synthetic template insert failure');
        END
        """
    )
    repository._connection.commit()

    with pytest.raises(sqlite3.IntegrityError, match='synthetic template insert failure') as error:
        repository.create_template(
            ScenarioTemplateCreate(template_id=template_id, name='Synthetic failure template')
        )

    assert not isinstance(error.value, TemplateConflictError)
    assert repository._connection.in_transaction is False
    assert repository.get_template(template_id) is None
    follow_up = repository.create_template(ScenarioTemplateCreate(name='Synthetic follow-up'))
    assert follow_up.name == 'Synthetic follow-up'


def test_concurrent_duplicate_template_ids_produce_one_conflict(tmp_path):
    database_path = str(tmp_path / 'synthetic-concurrent-templates.db')
    template_id = uuid4()

    worker_count = 4
    repositories = [BusinessRepository(database_path) for _ in range(worker_count)]
    try:
        barrier = threading.Barrier(worker_count)

        def create_template(index: int, repository: BusinessRepository) -> object:
            barrier.wait(timeout=15)
            try:
                return repository.create_template(
                    ScenarioTemplateCreate(
                        template_id=template_id,
                        name=f'Synthetic duplicate {index}',
                    )
                )
            except Exception as error:
                return error

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(create_template, index, repositories[index])
                for index in range(worker_count)
            ]
            outcomes = [future.result(timeout=30) for future in futures]

        unexpected = [
            outcome
            for outcome in outcomes
            if isinstance(outcome, Exception) and not isinstance(outcome, TemplateConflictError)
        ]
        conflicts = [outcome for outcome in outcomes if isinstance(outcome, TemplateConflictError)]
        assert unexpected == []
        assert len(conflicts) == worker_count - 1
        assert all(repository._connection.in_transaction is False for repository in repositories)
        rows = (
            repositories[0]
            ._connection.execute(
                'SELECT template_id FROM scenario_templates WHERE template_id = ?',
                (str(template_id),),
            )
            .fetchall()
        )
        assert len(rows) == 1
        for index, repository in enumerate(repositories):
            follow_up = repository.create_template(
                ScenarioTemplateCreate(name=f'Synthetic template follow-up {index}')
            )
            assert follow_up.name == f'Synthetic template follow-up {index}'
    finally:
        for repository in repositories:
            repository.close()


@pytest.mark.asyncio
async def test_task_idempotency_validation_preserves_semantics_and_historical_reads(
    client, repository
):
    snapshot = _published_snapshot(repository)
    base_payload: dict[str, Any] = {
        'task_type': 'synthetic_generation',
        'scenario_id': str(snapshot.scenario_id),
        'scenario_snapshot_version': snapshot.snapshot_version,
        'graph_scope': snapshot.graph_scope,
    }

    for blank_key in ('', '   ', '\t\n'):
        response = await client.post(
            '/api/v1/tasks', json={**base_payload, 'idempotency_key': blank_key}
        )
        assert response.status_code == 422, response.text
        assert 'idempotency_key' in response.text
        with pytest.raises(ValidationError):
            TaskCreate(**base_payload, idempotency_key=blank_key)
    assert repository.list_tasks() == []

    overlong = await client.post(
        '/api/v1/tasks', json={**base_payload, 'idempotency_key': 'k' * 201}
    )
    assert overlong.status_code == 422, overlong.text
    assert repository._connection.in_transaction is False

    bypassed_blank = _task_request(snapshot).model_copy(update={'idempotency_key': '   '})
    with pytest.raises(ValueError, match='idempotency_key'):
        repository.create_task(bypassed_blank)
    assert repository._connection.in_transaction is False
    assert repository.list_tasks() == []

    absent_one = await client.post('/api/v1/tasks', json=base_payload)
    absent_two = await client.post('/api/v1/tasks', json={**base_payload, 'idempotency_key': None})
    assert absent_one.status_code == 201, absent_one.text
    assert absent_two.status_code == 201, absent_two.text
    assert absent_one.json()['idempotency_key'] is None
    assert absent_two.json()['idempotency_key'] is None
    assert absent_one.json()['task_id'] != absent_two.json()['task_id']

    boundary_key = 'k' * 200
    first = await client.post(
        '/api/v1/tasks', json={**base_payload, 'idempotency_key': boundary_key}
    )
    replay = await client.post(
        '/api/v1/tasks', json={**base_payload, 'idempotency_key': boundary_key}
    )
    assert first.status_code == 201, first.text
    assert replay.status_code == 201, replay.text
    assert replay.json()['task_id'] == first.json()['task_id']
    assert first.json()['idempotency_key'] == boundary_key

    spaced_key = '  synthetic-spaced-key  '
    spaced = await client.post(
        '/api/v1/tasks', json={**base_payload, 'idempotency_key': spaced_key}
    )
    assert spaced.status_code == 201, spaced.text
    assert spaced.json()['idempotency_key'] == spaced_key

    other_operation = await client.post(
        '/api/v1/tasks',
        json={**base_payload, 'idempotency_key': boundary_key, 'task_type': 'answer_generation'},
    )
    assert other_operation.status_code == 201, other_operation.text
    assert other_operation.json()['task_id'] != first.json()['task_id']
    assert other_operation.json()['idempotency_key'] == boundary_key
    replay_other_operation = await client.post(
        '/api/v1/tasks',
        json={**base_payload, 'idempotency_key': boundary_key, 'task_type': 'answer_generation'},
    )
    assert replay_other_operation.status_code == 201, replay_other_operation.text
    assert replay_other_operation.json()['task_id'] == other_operation.json()['task_id']

    marker = 'PRIVATE-TASK-INPUT-MARKER'
    marker_snapshot = _published_snapshot(repository, graph_scope=marker)
    conflict = await client.post(
        '/api/v1/tasks',
        json={
            **base_payload,
            'scenario_id': str(marker_snapshot.scenario_id),
            'scenario_snapshot_version': marker_snapshot.snapshot_version,
            'graph_scope': marker,
            'idempotency_key': boundary_key,
        },
    )
    assert conflict.status_code == 409, conflict.text
    assert conflict.json() == {'detail': TASK_IDEMPOTENCY_CONFLICT_DETAIL}
    assert marker not in conflict.text
    assert repository._connection.in_transaction is False

    follow_up = await client.post(
        '/api/v1/tasks', json={**base_payload, 'idempotency_key': 'synthetic-follow-up'}
    )
    assert follow_up.status_code == 201, follow_up.text
    assert follow_up.json()['idempotency_key'] == 'synthetic-follow-up'

    timestamp = snapshot.created_at.isoformat()
    historical_ids = [uuid4(), uuid4()]
    for historical_id, historical_key in zip(historical_ids, ('', '   '), strict=True):
        repository._connection.execute(
            'INSERT INTO dataset_tasks '
            '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
            'status, progress, error, idempotency_key, idempotency_actor, '
            'created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                str(historical_id),
                'synthetic_historical',
                str(snapshot.scenario_id),
                snapshot.snapshot_version,
                snapshot.graph_scope,
                TaskStatus.QUEUED.value,
                0,
                None,
                historical_key,
                None,
                timestamp,
                timestamp,
            ),
        )
    repository._connection.commit()

    for historical_id, historical_key in zip(historical_ids, ('', '   '), strict=True):
        read = await client.get(f'/api/v1/tasks/{historical_id}')
        assert read.status_code == 200, read.text
        assert read.json()['idempotency_key'] == historical_key
        stored = repository.get_task(historical_id)
        assert stored is not None
        assert stored.idempotency_key == historical_key
    listed = await client.get('/api/v1/tasks')
    assert listed.status_code == 200, listed.text
    listed_keys = {item['task_id']: item['idempotency_key'] for item in listed.json()}
    assert listed_keys[str(historical_ids[0])] == ''
    assert listed_keys[str(historical_ids[1])] == '   '


def test_task_snapshot_and_scope_guard_failures_roll_back_transaction(repository):
    snapshot = _published_snapshot(repository, graph_scope='scope-a')
    mismatched = TaskCreate(
        task_type='synthetic_generation',
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        graph_scope='scope-b',
    )
    with pytest.raises(ValueError, match='does not match'):
        repository.create_task(mismatched)
    assert repository._connection.in_transaction is False

    missing = TaskCreate(
        task_type='synthetic_generation',
        scenario_id=uuid4(),
        scenario_snapshot_version=1,
        graph_scope='scope-a',
    )
    with pytest.raises(ValueError, match='snapshot not found'):
        repository.create_task(missing)
    assert repository._connection.in_transaction is False

    valid = repository.create_task(mismatched.model_copy(update={'graph_scope': 'scope-a'}))
    assert valid.graph_scope == 'scope-a'
    assert repository._connection.in_transaction is False


def test_unexpected_task_write_failure_rolls_back_without_conflict_mapping(repository):
    snapshot = _published_snapshot(repository)
    failure_key = 'synthetic-task-trigger-failure'
    repository._connection.execute(
        f"""
        CREATE TRIGGER reject_synthetic_task_write
        BEFORE INSERT ON dataset_tasks
        WHEN NEW.idempotency_key = '{failure_key}'
        BEGIN
            SELECT RAISE(ABORT, 'synthetic task insert failure');
        END
        """
    )
    repository._connection.commit()

    request = _task_request(snapshot, idempotency_key=failure_key)
    with pytest.raises(sqlite3.IntegrityError, match='synthetic task insert failure') as error:
        repository.create_task(request)

    assert not isinstance(error.value, IdempotencyConflictError)
    assert repository._connection.in_transaction is False
    assert repository.list_tasks() == []
    follow_up = repository.create_task(
        request.model_copy(update={'idempotency_key': 'synthetic-task-follow-up'})
    )
    assert follow_up.idempotency_key == 'synthetic-task-follow-up'


def test_concurrent_same_and_different_task_replays_are_atomic(tmp_path):
    database_path = str(tmp_path / 'synthetic-concurrent-tasks.db')
    setup = BusinessRepository(database_path)
    try:
        snapshot = _published_snapshot(setup, graph_scope='scope-race')
        conflicting_snapshot = _published_snapshot(setup, graph_scope='scope-race')
    finally:
        setup.close()

    worker_count = 4
    repositories = [BusinessRepository(database_path) for _ in range(worker_count)]
    try:
        barrier = threading.Barrier(worker_count)
        shared = _task_request(snapshot, idempotency_key='synthetic-race-key')
        conflicting = shared.model_copy(
            update={
                'scenario_id': conflicting_snapshot.scenario_id,
                'scenario_snapshot_version': conflicting_snapshot.snapshot_version,
            }
        )

        def create_task(index: int, repository: BusinessRepository) -> DatasetTask | Exception:
            barrier.wait(timeout=15)
            try:
                request = shared if index % 2 == 0 else conflicting
                return repository.create_task(request)
            except Exception as error:
                return error

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [
                executor.submit(create_task, index, repositories[index])
                for index in range(worker_count)
            ]
            outcomes = [future.result(timeout=30) for future in futures]

        unexpected = [
            outcome
            for outcome in outcomes
            if isinstance(outcome, Exception) and not isinstance(outcome, IdempotencyConflictError)
        ]
        successes = [outcome for outcome in outcomes if isinstance(outcome, DatasetTask)]
        conflicts = [
            outcome for outcome in outcomes if isinstance(outcome, IdempotencyConflictError)
        ]
        assert unexpected == []
        assert len(successes) == 2
        assert len(conflicts) == 2
        assert len({task.task_id for task in successes}) == 1
        assert len({task.task_type for task in successes}) == 1
        assert all(repository._connection.in_transaction is False for repository in repositories)
        rows = (
            repositories[0]
            ._connection.execute(
                'SELECT task_id FROM dataset_tasks WHERE idempotency_key = ?',
                ('synthetic-race-key',),
            )
            .fetchall()
        )
        assert len(rows) == 1
        for index, repository in enumerate(repositories):
            follow_up = repository.create_task(
                shared.model_copy(update={'idempotency_key': f'synthetic-follow-up-{index}'})
            )
            assert follow_up.idempotency_key == f'synthetic-follow-up-{index}'
    finally:
        for repository in repositories:
            repository.close()


def test_legacy_dataset_task_schema_migrates(tmp_path):
    import sqlite3

    database_path = str(tmp_path / 'legacy-tasks.db')
    with sqlite3.connect(database_path) as legacy:
        legacy.executescript(
            """
            CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
            INSERT INTO schema_migrations VALUES (8, '2026-01-01T00:00:00');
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
            INSERT INTO dataset_tasks VALUES
                ('task-legacy', 'dataset_generation', 'scenario-1', 1, 'scope-1',
                 'queued', 0, NULL, 'legacy-task-key', '2026-01-01T00:00:00', '2026-01-01T00:00:00');
            """
        )
        legacy.commit()

    repository = BusinessRepository(database_path)
    try:
        assert repository._connection.execute(
            'SELECT 1 FROM schema_migrations WHERE version = 13'
        ).fetchone() is not None
        row = repository._connection.execute(
            "SELECT task_id FROM dataset_tasks WHERE task_id='task-legacy'"
        ).fetchone()
        assert row is not None
        # Global unique gone: same key by another actor or operation inserts.
        repository._connection.execute(
            'INSERT INTO dataset_tasks '
            '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
            'status, progress, error, idempotency_key, idempotency_actor, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ('task-new', 'dataset_generation', 'scenario-1', 1, 'scope-1',
             'queued', 0, None, 'legacy-task-key', 'bob',
             '2026-01-01T00:00:00', '2026-01-01T00:00:00'),
        )
        repository._connection.execute(
            'INSERT INTO dataset_tasks '
            '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
            'status, progress, error, idempotency_key, idempotency_actor, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            ('task-operation', 'answer_generation', 'scenario-1', 1, 'scope-1',
             'queued', 0, None, 'legacy-task-key', 'bob',
             '2026-01-01T00:00:00', '2026-01-01T00:00:00'),
        )
        repository._connection.commit()
        index_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' "
            "AND name = 'dataset_tasks_idempotency_actor_scope'"
        ).fetchone()['sql']
        assert 'task_type' in index_sql.lower()
    finally:
        repository.close()


def test_existing_task_actor_key_index_is_expanded_to_operation_scope(tmp_path):
    database_path = str(tmp_path / 'existing-task-index.db')
    setup = BusinessRepository(database_path)
    try:
        snapshot = _published_snapshot(setup)
    finally:
        setup.close()
    with sqlite3.connect(database_path) as legacy:
        legacy.execute('DROP INDEX dataset_tasks_idempotency_actor_scope')
        legacy.execute(
            'CREATE UNIQUE INDEX dataset_tasks_idempotency_actor_scope '
            "ON dataset_tasks(COALESCE(idempotency_actor, ''), idempotency_key) "
            'WHERE idempotency_key IS NOT NULL'
        )
        legacy.commit()

    repository = BusinessRepository(database_path)
    try:
        index_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' "
            "AND name = 'dataset_tasks_idempotency_actor_scope'"
        ).fetchone()['sql']
        assert 'task_type' in index_sql.lower()
        first = repository.create_task(
            _task_request(snapshot, idempotency_key='shared-operation-key'),
            actor_subject='alice',
        )
        second = repository.create_task(
            _task_request(
                snapshot,
                idempotency_key='shared-operation-key',
                task_type='answer_generation',
            ),
            actor_subject='alice',
        )
        assert first.task_id != second.task_id
        assert (
            repository.create_task(
                _task_request(snapshot, idempotency_key='shared-operation-key'),
                actor_subject='alice',
            ).task_id
            == first.task_id
        )
        assert (
            repository.create_task(
                _task_request(
                    snapshot,
                    idempotency_key='shared-operation-key',
                    task_type='answer_generation',
                ),
                actor_subject='alice',
            ).task_id
            == second.task_id
        )
    finally:
        repository.close()


def test_shared_migration_versions_9_to_11_do_not_skip_actor_operation_rebuilds(tmp_path):
    import sqlite3

    database_path = str(tmp_path / 'shared-version-migrations.db')
    timestamp = '2026-01-01T00:00:00'
    with sqlite3.connect(database_path) as legacy:
        legacy.executescript(
            f"""
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL
            );
            INSERT INTO schema_migrations VALUES
                (9, '{timestamp}'), (10, '{timestamp}'), (11, '{timestamp}');
            CREATE TABLE business_model_call_admissions (
                admission_id TEXT PRIMARY KEY,
                idempotency_key TEXT UNIQUE,
                actor_subject TEXT NOT NULL,
                operation TEXT NOT NULL,
                request_hash TEXT NOT NULL,
                resource_ref TEXT NOT NULL,
                status TEXT NOT NULL,
                outcome TEXT,
                lease_token TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT NOT NULL
            );
            INSERT INTO business_model_call_admissions VALUES
                ('adm-legacy', 'legacy-key', 'legacy-actor',
                 'document_page_enrichment', '{"a" * 64}', 'document:legacy:page:1',
                 'completed', 'outcome', 'token', '{timestamp}', '{timestamp}',
                 '2026-01-02T00:00:00');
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
            INSERT INTO dataset_tasks VALUES
                ('task-legacy', 'dataset_generation', 'scenario-1', 1, 'scope-1',
                 'queued', 0, NULL, 'legacy-key', '{timestamp}', '{timestamp}');
            """
        )
        legacy.commit()

    repository = BusinessRepository(database_path)
    try:
        versions = [
            row['version']
            for row in repository._connection.execute(
                'SELECT version FROM schema_migrations ORDER BY version'
            )
        ]
        assert {9, 10, 11, 12, 13} <= set(versions)
        assert (
            repository._connection.execute(
                "SELECT COUNT(*) FROM business_model_call_admissions "
                "WHERE admission_id = 'adm-legacy'"
            ).fetchone()[0]
            == 1
        )
        assert (
            repository._connection.execute(
                "SELECT COUNT(*) FROM dataset_tasks WHERE task_id = 'task-legacy'"
            ).fetchone()[0]
            == 1
        )
        admission_index_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' "
            "AND name = 'business_model_call_admissions_actor_key_scope'"
        ).fetchone()['sql']
        assert 'operation' in admission_index_sql.lower()
        task_index_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' "
            "AND name = 'dataset_tasks_idempotency_actor_scope'"
        ).fetchone()['sql']
        assert 'task_type' in task_index_sql.lower()

        for admission_id, operation, resource_ref in (
            ('adm-op-1', 'document_page_enrichment', 'document:doc-1:page:1'),
            ('adm-op-2', 'teacher_scoring', 'sample:sample-1'),
        ):
            repository._connection.execute(
                'INSERT INTO business_model_call_admissions '
                '(admission_id, idempotency_key, actor_subject, operation, request_hash, '
                'resource_ref, status, outcome, lease_token, created_at, updated_at, expires_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    admission_id,
                    'shared-key',
                    'alice',
                    operation,
                    'b' * 64,
                    resource_ref,
                    'completed',
                    'outcome',
                    'token',
                    timestamp,
                    timestamp,
                    timestamp,
                ),
            )
        for task_id, task_type in (
            ('task-op-1', 'dataset_generation'),
            ('task-op-2', 'answer_generation'),
        ):
            repository._connection.execute(
                'INSERT INTO dataset_tasks '
                '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
                'status, progress, error, idempotency_key, idempotency_actor, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    task_id,
                    task_type,
                    'scenario-1',
                    1,
                    'scope-1',
                    'queued',
                    0,
                    None,
                    'shared-task-key',
                    'alice',
                    timestamp,
                    timestamp,
                ),
            )
        repository._connection.commit()
    finally:
        repository.close()


def test_task_migration_preserves_existing_idempotency_actor_on_rebuild(tmp_path):
    import sqlite3

    database_path = str(tmp_path / 'v10-actor-attributed-tasks.db')
    timestamp = '2026-01-01T00:00:00'
    with sqlite3.connect(database_path) as legacy:
        legacy.executescript(
            f"""
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL
            );
            INSERT INTO schema_migrations VALUES
                (8, '{timestamp}'), (10, '{timestamp}');
            CREATE TABLE dataset_tasks (
                task_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                scenario_id TEXT NOT NULL,
                scenario_snapshot_version INTEGER NOT NULL,
                graph_scope TEXT NOT NULL,
                status TEXT NOT NULL,
                progress INTEGER NOT NULL,
                error TEXT,
                idempotency_key TEXT,
                idempotency_actor TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE UNIQUE INDEX dataset_tasks_idempotency_actor_scope
                ON dataset_tasks(COALESCE(idempotency_actor, ''), idempotency_key)
                WHERE idempotency_key IS NOT NULL;
            INSERT INTO dataset_tasks VALUES
                ('task-alice', 'dataset_generation', 'scenario-1', 1, 'scope-1',
                 'queued', 0, NULL, 'shared-key', 'alice', '{timestamp}', '{timestamp}'),
                ('task-bob', 'dataset_generation', 'scenario-1', 1, 'scope-1',
                 'queued', 0, NULL, 'shared-key', 'bob', '{timestamp}', '{timestamp}');
            """
        )
        legacy.commit()

    repository = BusinessRepository(database_path)
    try:
        assert repository._connection.execute(
            'SELECT 1 FROM schema_migrations WHERE version = 13'
        ).fetchone() is not None
        rows = repository._connection.execute(
            'SELECT task_id, idempotency_key, idempotency_actor FROM dataset_tasks '
            'ORDER BY task_id'
        ).fetchall()
        assert [tuple(row) for row in rows] == [
            ('task-alice', 'shared-key', 'alice'),
            ('task-bob', 'shared-key', 'bob'),
        ]
        index_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' "
            "AND name = 'dataset_tasks_idempotency_actor_scope'"
        ).fetchone()['sql']
        assert 'task_type' in index_sql.lower()
    finally:
        repository.close()


def test_task_idempotency_key_is_scoped_by_actor(repository):
    snapshot = _published_snapshot(repository)
    first = repository.create_task(
        _task_request(snapshot, idempotency_key='shared-task-key'),
        actor_subject='alice',
    )
    second = repository.create_task(
        _task_request(snapshot, idempotency_key='shared-task-key'),
        actor_subject='bob',
    )
    assert first.task_id != second.task_id

    replay = repository.create_task(
        _task_request(snapshot, idempotency_key='shared-task-key'),
        actor_subject='alice',
    )
    assert replay.task_id == first.task_id


def test_task_idempotency_namespace_is_actor_plus_operation_and_key(repository):
    snapshot = _published_snapshot(repository)
    other_snapshot = _published_snapshot(repository)
    first = repository.create_task(
        _task_request(snapshot, idempotency_key='shared-operation-key'),
        actor_subject='alice',
    )
    second = repository.create_task(
        _task_request(
            snapshot,
            idempotency_key='shared-operation-key',
            task_type='answer_generation',
        ),
        actor_subject='alice',
    )
    assert first.task_id != second.task_id

    assert (
        repository.create_task(
            _task_request(snapshot, idempotency_key='shared-operation-key'),
            actor_subject='alice',
        ).task_id
        == first.task_id
    )
    assert (
        repository.create_task(
            _task_request(
                snapshot,
                idempotency_key='shared-operation-key',
                task_type='answer_generation',
            ),
            actor_subject='alice',
        ).task_id
        == second.task_id
    )
    with pytest.raises(IdempotencyConflictError):
        repository.create_task(
            _task_request(other_snapshot, idempotency_key='shared-operation-key'),
            actor_subject='alice',
        )
    bob_task = repository.create_task(
        _task_request(snapshot, idempotency_key='shared-operation-key'),
        actor_subject='bob',
    )
    assert bob_task.task_id not in {first.task_id, second.task_id}


def test_task_legacy_idempotency_key_fails_closed_for_authenticated_actors(repository):
    snapshot = _published_snapshot(repository)
    other_snapshot = _published_snapshot(repository)
    legacy_task_id = uuid4()
    repository._connection.execute(
        'INSERT INTO dataset_tasks '
        '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
        'status, progress, error, idempotency_key, idempotency_actor, created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            str(legacy_task_id),
            'synthetic_generation',
            str(snapshot.scenario_id),
            snapshot.snapshot_version,
            snapshot.graph_scope or 'synthetic-scope',
            'queued',
            0,
            None,
            'legacy-task-shared-key',
            None,
            '2026-01-01T00:00:00',
            '2026-01-01T00:00:00',
        ),
    )
    repository._connection.commit()

    # Unscoped internal callers retain historical compatibility.
    internal_replay = repository.create_task(
        _task_request(snapshot, idempotency_key='legacy-task-shared-key')
    )
    assert internal_replay.task_id == legacy_task_id

    # Unattributed legacy rows have no verifiable owner, so authenticated
    # actors fail closed even for identical keys and identical task inputs.
    for actor_subject in ('carol', 'dave'):
        with pytest.raises(IdempotencyConflictError):
            repository.create_task(
                _task_request(snapshot, idempotency_key='legacy-task-shared-key'),
                actor_subject=actor_subject,
            )
    legacy_row = repository._connection.execute(
        'SELECT idempotency_actor FROM dataset_tasks WHERE task_id = ?',
        (str(legacy_task_id),),
    ).fetchone()
    assert legacy_row['idempotency_actor'] is None

    # A different operation is an independent actor namespace even when the
    # legacy row uses the same key.
    other_operation = repository.create_task(
        _task_request(
            snapshot,
            idempotency_key='legacy-task-shared-key',
            task_type='answer_generation',
        ),
        actor_subject='carol',
    )
    assert other_operation.task_id != legacy_task_id
    assert other_operation.task_type == 'answer_generation'
    assert (
        repository.create_task(
            _task_request(
                snapshot,
                idempotency_key='legacy-task-shared-key',
                task_type='answer_generation',
            ),
            actor_subject='carol',
        ).task_id
        == other_operation.task_id
    )
    with pytest.raises(IdempotencyConflictError):
        repository.create_task(
            _task_request(other_snapshot, idempotency_key='legacy-task-shared-key'),
            actor_subject='dave',
        )
    assert repository._connection.execute(
        'SELECT COUNT(*) FROM dataset_tasks WHERE task_id = ?', (str(legacy_task_id),)
    ).fetchone()[0] == 1
