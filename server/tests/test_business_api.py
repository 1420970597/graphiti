import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient, Response

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import (
    BusinessRepository,
    IdempotencyConflictError,
    TemplateVersionConflictError,
)
from graph_service.business.router import get_business_repository
from graph_service.business_app import app


@pytest.fixture
def repository():
    value = BusinessRepository(':memory:')
    yield value
    value.close()


def publish_template(
    repository: BusinessRepository, template: ScenarioTemplate
) -> ScenarioTemplate:
    repository.submit_template_for_review(
        template.template_id, template.version, actor='test-admin'
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='test-reviewer',
    )
    return repository.set_template_status(
        template.template_id, template.version, TemplateStatus.PUBLISHED, actor='test-admin'
    )


async def publish_template_api(client: AsyncClient, template_id: str, version: int = 1) -> Response:
    base = f'/api/v1/scenarios/templates/{template_id}/versions/{version}'
    submitted = await client.post(f'{base}/submit')
    reviewed = await client.post(f'{base}/review', json={'approved': True})
    published = await client.post(f'{base}/publish')
    assert submitted.status_code == 200
    assert reviewed.status_code == 200
    return published


def use_role(role: BusinessRole, *, graph_scopes: set[str] | None = None) -> None:
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject=f'test-{role.value}', roles={role}, graph_scopes=graph_scopes
    )


@pytest_asyncio.fixture
async def client(repository):
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_business_principal, None)


def test_legacy_scenario_marker_is_discarded_and_not_in_public_schema():
    unmarked = ScenarioTemplateCreate.model_validate({'name': 'Unmarked data'})
    legacy_marked = ScenarioTemplateCreate.model_validate(
        {'name': 'Legacy data', 'simulated': True}
    )
    legacy_unmarked = ScenarioTemplateCreate.model_validate(
        {'name': 'Legacy data', 'simulated': False}
    )

    assert 'simulated' not in unmarked.model_dump()
    assert 'simulated' not in legacy_marked.model_dump()
    assert 'simulated' not in legacy_unmarked.model_dump()
    assert 'simulated' not in ScenarioTemplateCreate.model_json_schema()['properties']
    assert 'simulated' not in ScenarioSnapshot.model_json_schema()['properties']


def test_template_versions_and_snapshots_are_immutable(repository):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Training scenario', initial_situation={'area': 'north'})
    )
    with pytest.raises(ValueError, match='published'):
        repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=1,
                graph_scope='public-books',
            )
        )

    published = publish_template(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id,
            template_version=published.version,
            graph_scope='public-books',
            overrides={'initial_situation': {'area': 'west'}},
        )
    )
    assert 'simulated' not in snapshot.model_dump()
    assert 'simulated' not in snapshot.data
    persisted_snapshot = repository.get_snapshot(snapshot.scenario_id, snapshot.snapshot_version)
    assert persisted_snapshot is not None
    assert 'simulated' not in persisted_snapshot.model_dump()
    next_version = repository.create_template_version(
        template.template_id,
        ScenarioTemplateCreate(name='Updated scenario', initial_situation={'area': 'south'}),
    )

    assert next_version.version == 2
    assert repository.get_template(template.template_id, 1).initial_situation == {'area': 'north'}
    assert repository.get_snapshot(snapshot.scenario_id, snapshot.snapshot_version).data[
        'initial_situation'
    ] == {'area': 'west'}


def test_legacy_invalid_scenario_data_is_readable_but_cannot_be_snapshotted(repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Legacy scenario'))
    publish_template(repository, template)
    persisted_payload = repository._connection.execute(
        'SELECT payload FROM scenario_templates WHERE template_id = ? AND version = 1',
        (str(template.template_id),),
    ).fetchone()['payload']
    legacy_payload = json.loads(persisted_payload)
    legacy_payload['initial_situation'] = {'time': 'simulated period'}
    repository._connection.execute(
        'UPDATE scenario_templates SET payload = ? WHERE template_id = ? AND version = 1',
        (json.dumps(legacy_payload), str(template.template_id)),
    )
    repository._connection.commit()

    listed = repository.list_templates()
    persisted = repository.get_template(template.template_id, 1)

    assert listed[0].initial_situation == {'time': 'simulated period'}
    assert persisted is not None
    assert persisted.initial_situation == {'time': 'simulated period'}
    with pytest.raises(ValueError, match='ISO-8601 timestamp'):
        repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=1,
                graph_scope='public-books',
            )
        )


def test_legacy_false_marker_does_not_block_snapshot_creation(repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Legacy unmarked scenario'))
    publish_template(repository, template)
    persisted_payload = repository._connection.execute(
        'SELECT payload FROM scenario_templates WHERE template_id = ? AND version = 1',
        (str(template.template_id),),
    ).fetchone()['payload']
    legacy_payload = json.loads(persisted_payload)
    legacy_payload['simulated'] = False
    repository._connection.execute(
        'UPDATE scenario_templates SET payload = ? WHERE template_id = ? AND version = 1',
        (json.dumps(legacy_payload), str(template.template_id)),
    )
    repository._connection.commit()

    persisted = repository.get_template(template.template_id, 1)

    assert persisted is not None
    assert 'simulated' not in persisted.model_dump()
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
        )
    )
    assert 'simulated' not in snapshot.data


def test_template_status_change_rolls_back_when_audit_write_fails(repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Atomic review'))
    repository._connection.execute(
        """CREATE TRIGGER fail_template_status_audit
           BEFORE INSERT ON audit_events
           WHEN NEW.action = 'scenario_template_status_changed'
           BEGIN SELECT RAISE(ABORT, 'audit unavailable'); END"""
    )

    with pytest.raises(sqlite3.IntegrityError, match='audit unavailable'):
        repository.submit_template_for_review(
            template.template_id, template.version, actor='test-admin'
        )

    assert repository.get_template(template.template_id, template.version).status is (
        TemplateStatus.DRAFT
    )


def test_inactive_template_stops_new_instances_but_preserves_existing_snapshot(repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Replayable scenario'))
    publish_template(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
            overrides={'initial_situation': {'phase': 'simulated-phase-1'}},
        )
    )

    repository.set_template_status(
        template.template_id, 1, TemplateStatus.INACTIVE, actor='test-admin'
    )

    with pytest.raises(ValueError, match='published'):
        repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=1,
                graph_scope='public-books',
            )
        )
    replayed = repository.get_snapshot(snapshot.scenario_id, snapshot.snapshot_version)
    assert replayed is not None
    assert replayed.data['initial_situation'] == {'phase': 'simulated-phase-1'}
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='public-books',
        )
    )
    assert task.scenario_id == snapshot.scenario_id


def test_concurrent_template_edits_with_stale_version_conflict(tmp_path):
    database_path = str(tmp_path / 'scenario.db')
    first_repository = BusinessRepository(database_path)
    template = first_repository.create_template(ScenarioTemplateCreate(name='Concurrent scenario'))
    second_repository = BusinessRepository(database_path)

    def create_version(repository, name):
        return repository.create_template_version(
            template.template_id,
            ScenarioTemplateCreate(name=name),
            expected_version=1,
        )

    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(create_version, first_repository, 'Edit A'),
                executor.submit(create_version, second_repository, 'Edit B'),
            ]
            outcomes = []
            for future in futures:
                try:
                    outcomes.append(future.result())
                except TemplateVersionConflictError as error:
                    outcomes.append(error)

        created = [value for value in outcomes if not isinstance(value, Exception)]
        conflicts = [value for value in outcomes if isinstance(value, TemplateVersionConflictError)]
        assert len(created) == 1
        assert created[0].version == 2
        assert len(conflicts) == 1
        current = first_repository.get_template(template.template_id)
        assert current is not None
        assert current.version == 2
    finally:
        second_repository.close()
        first_repository.close()


def test_concurrent_repository_initialization_serializes_schema_migrations(tmp_path, monkeypatch):
    database_path = str(tmp_path / 'concurrent-scenario-migrations.db')
    with sqlite3.connect(database_path) as legacy_database:
        legacy_database.executescript(
            """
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
                PRIMARY KEY (scenario_id, snapshot_version)
            );
            """
        )
    barrier = threading.Barrier(2)
    real_connect = sqlite3.connect

    class BarrierConnection:
        def __init__(self, connection):
            object.__setattr__(self, '_connection', connection)

        def __getattr__(self, name):
            return getattr(self._connection, name)

        def __setattr__(self, name, value):
            setattr(self._connection, name, value)

        def execute(self, sql, parameters=(), /):
            cursor = self._connection.execute(sql, parameters)
            if sql.strip().startswith('PRAGMA table_info(scenario_snapshots)'):
                rows = cursor.fetchall()
                try:
                    barrier.wait(timeout=0.2)
                except threading.BrokenBarrierError:
                    barrier.reset()
                return rows
            return cursor

    def barrier_connect(*args, **kwargs):
        return BarrierConnection(real_connect(*args, **kwargs))

    monkeypatch.setattr(sqlite3, 'connect', barrier_connect)

    def open_repository():
        return BusinessRepository(database_path)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(open_repository) for _ in range(2)]
        repositories = [future.result() for future in futures]
    try:
        template_columns = [
            row['name']
            for row in repositories[0]._connection.execute('PRAGMA table_info(scenario_templates)')
        ]
        snapshot_columns = [
            row['name']
            for row in repositories[1]._connection.execute('PRAGMA table_info(scenario_snapshots)')
        ]
        assert len(template_columns) == len(set(template_columns))
        assert len(snapshot_columns) == len(set(snapshot_columns))
        assert {'submitted_at', 'reviewed_at', 'reviewed_by', 'review_note'} <= set(
            template_columns
        )
        assert {'graph_scope', 'input_parameters', 'overrides', 'instantiation_diff'} <= set(
            snapshot_columns
        )
    finally:
        for repository in repositories:
            repository.close()


def test_repository_initialization_rolls_back_partial_schema_migrations(tmp_path):
    database_path = str(tmp_path / 'failed-migration.db')
    with sqlite3.connect(database_path) as legacy_database:
        legacy_database.executescript(
            """
            CREATE TABLE scenario_snapshots (
                scenario_id TEXT NOT NULL,
                snapshot_version INTEGER NOT NULL,
                template_id TEXT NOT NULL,
                template_version INTEGER NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (scenario_id, snapshot_version)
            );
            CREATE TABLE dataset_tasks (task_id TEXT PRIMARY KEY);
            """
        )

    with pytest.raises(sqlite3.OperationalError, match='graph_scope'):
        BusinessRepository(database_path)

    with sqlite3.connect(database_path) as legacy_database:
        snapshot_columns = {
            row[1] for row in legacy_database.execute('PRAGMA table_info(scenario_snapshots)')
        }
        tables = {
            row[0]
            for row in legacy_database.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert {'graph_scope', 'input_parameters', 'overrides', 'instantiation_diff'}.isdisjoint(
        snapshot_columns
    )
    assert 'schema_migrations' not in tables


def test_snapshot_rejects_overriding_legacy_marker(repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Training scenario'))
    publish_template(repository, template)
    with pytest.raises(ValueError, match='non-editable'):
        repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=1,
                graph_scope='public-books',
                overrides={'simulated': False},
            )
        )


def test_task_creation_is_idempotent_and_terminal_status_is_final(repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Training scenario'))
    publish_template(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='public-books'
        )
    )
    other_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='public-books'
        )
    )
    request = TaskCreate(
        task_type='dataset_generation',
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        graph_scope='public-books',
        idempotency_key='job-1',
    )

    first = repository.create_task(request)
    duplicate = repository.create_task(request)
    other_operation = repository.create_task(
        request.model_copy(update={'task_type': 'different'})
    )
    assert other_operation.task_id != first.task_id
    assert other_operation.task_type == 'different'
    with pytest.raises(IdempotencyConflictError, match='different task input'):
        repository.create_task(request.model_copy(update={'scenario_id': other_snapshot.scenario_id}))
    completed = repository.update_task(first.task_id, TaskStatus.COMPLETED, 100)

    assert duplicate.task_id == first.task_id
    assert completed.status is TaskStatus.COMPLETED
    with pytest.raises(ValueError, match='terminal'):
        repository.update_task(first.task_id, TaskStatus.FAILED, 100)


def test_audit_log_is_append_only_and_hash_linked(repository):
    repository.record_audit(
        actor='operator', action='POST', object_ref='/api/v1/tasks', method='POST', status_code=201
    )
    repository.record_audit(
        actor='operator', action='GET', object_ref='/api/v1/tasks/1', method='GET', status_code=200
    )
    rows = repository._connection.execute('SELECT * FROM audit_events ORDER BY event_id').fetchall()

    assert len(rows) == 2
    assert rows[1]['previous_hash'] == rows[0]['event_hash']
    with pytest.raises(Exception, match='append-only'):
        repository._connection.execute('DELETE FROM audit_events')


def test_audit_details_migration_preserves_legacy_events(tmp_path):
    database_path = tmp_path / 'legacy-business.db'
    connection = sqlite3.connect(database_path)
    connection.execute(
        'CREATE TABLE audit_events ('
        'event_id INTEGER PRIMARY KEY AUTOINCREMENT, actor TEXT NOT NULL, action TEXT NOT NULL, '
        'object_ref TEXT NOT NULL, method TEXT NOT NULL, status_code INTEGER NOT NULL, '
        'created_at TEXT NOT NULL, previous_hash TEXT NOT NULL, event_hash TEXT NOT NULL UNIQUE)'
    )
    connection.execute(
        "INSERT INTO audit_events VALUES (1, 'old-actor', 'old-action', 'sample-1', 'PATCH', "
        "200, '2026-01-01T00:00:00+00:00', '', 'legacy-hash')"
    )
    connection.commit()
    connection.close()

    repository = BusinessRepository(str(database_path))
    try:
        (legacy,) = repository._connection.execute(
            'SELECT details_json FROM audit_events WHERE event_id = 1'
        ).fetchone()
        repository.record_audit(
            actor='reviewer',
            action='review',
            object_ref='sample-1',
            method='PATCH',
            status_code=200,
            details={'status': 'rejected', 'reason': 'source missing'},
        )
        current = repository._connection.execute(
            'SELECT details_json, previous_hash FROM audit_events WHERE event_id = 2'
        ).fetchone()

        assert legacy == '{}'
        assert current['details_json'] == '{"reason":"source missing","status":"rejected"}'
        assert current['previous_hash'] == 'legacy-hash'
    finally:
        repository.close()


def test_scenario_template_and_snapshot_survive_repository_restart(tmp_path):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    template = repository.create_template(ScenarioTemplateCreate(name='Persistent scenario'))
    publish_template(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='public-books'
        )
    )
    repository.close()

    reopened_repository = BusinessRepository(str(database_path))
    try:
        persisted_template = reopened_repository.get_template(template.template_id, 1)
        persisted_snapshot = reopened_repository.get_snapshot(
            snapshot.scenario_id, snapshot.snapshot_version
        )
        assert persisted_template is not None
        assert persisted_template.status is TemplateStatus.PUBLISHED
        assert persisted_snapshot is not None
        assert persisted_snapshot.template_version == 1
        assert persisted_snapshot.graph_scope == 'public-books'
    finally:
        reopened_repository.close()


def test_template_review_columns_migrate_from_existing_database(tmp_path):
    database_path = str(tmp_path / 'template-review-migration.db')
    legacy_connection = sqlite3.connect(database_path)
    legacy_connection.execute(
        """CREATE TABLE scenario_templates (
            template_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            status TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            published_at TEXT,
            PRIMARY KEY (template_id, version)
        )"""
    )
    legacy_connection.execute(
        'INSERT INTO scenario_templates VALUES (?, ?, ?, ?, ?, ?, ?)',
        (
            '10000000-0000-4000-8000-000000000001',
            1,
            'published',
            json.dumps(
                {
                    'name': 'Existing template',
                    'description': '',
                    'initial_situation': {},
                    'forces': [],
                    'objectives': [],
                    'constraints': [],
                    'parameters': {},
                    'source_reference': '',
                    'simulated': True,
                }
            ),
            '2026-01-01T00:00:00+00:00',
            '2026-01-02T00:00:00+00:00',
            '2026-01-02T00:00:00+00:00',
        ),
    )
    legacy_connection.commit()
    legacy_connection.close()

    migrated = BusinessRepository(database_path)
    try:
        template = migrated.get_template(UUID('10000000-0000-4000-8000-000000000001'), 1)
        columns = {
            row['name']
            for row in migrated._connection.execute('PRAGMA table_info(scenario_templates)')
        }
        assert template is not None
        assert template.status is TemplateStatus.PUBLISHED
        assert template.reviewed_at is None
        assert template.reviewed_by is None
        assert {'submitted_at', 'reviewed_at', 'reviewed_by', 'review_note'} <= columns
    finally:
        migrated.close()


def test_legacy_snapshot_scope_migration_backfills_only_unique_task_scope(tmp_path):
    database_path = tmp_path / 'legacy-business.db'
    repository = BusinessRepository(str(database_path))
    template = repository.create_template(ScenarioTemplateCreate(name='Legacy migration'))
    publish_template(repository, template)
    uniquely_scoped = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='scope-one'
        )
    )
    without_tasks = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='scope-two'
        )
    )
    mixed_scopes = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='scope-three'
        )
    )
    repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=uniquely_scoped.scenario_id,
            scenario_snapshot_version=uniquely_scoped.snapshot_version,
            graph_scope='scope-one',
        )
    )
    timestamp = uniquely_scoped.created_at.isoformat()
    for graph_scope in ('scope-three-a', 'scope-three-b'):
        repository._connection.execute(
            'INSERT INTO dataset_tasks '
            '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
            'status, progress, error, idempotency_key, idempotency_actor, '
            'created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                str(uuid4()),
                'generation',
                str(mixed_scopes.scenario_id),
                mixed_scopes.snapshot_version,
                graph_scope,
                TaskStatus.QUEUED.value,
                0,
                None,
                None,
                None,
                timestamp,
                timestamp,
            ),
        )
    repository._connection.commit()
    repository.close()

    with sqlite3.connect(database_path) as legacy_database:
        legacy_database.execute('ALTER TABLE scenario_snapshots DROP COLUMN graph_scope')
        legacy_database.execute('DELETE FROM schema_migrations WHERE version = 2')

    migrated_repository = BusinessRepository(str(database_path))
    try:
        uniquely_scoped_snapshot = migrated_repository.get_snapshot(
            uniquely_scoped.scenario_id, uniquely_scoped.snapshot_version
        )
        no_task_snapshot = migrated_repository.get_snapshot(
            without_tasks.scenario_id, without_tasks.snapshot_version
        )
        mixed_scope_snapshot = migrated_repository.get_snapshot(
            mixed_scopes.scenario_id, mixed_scopes.snapshot_version
        )
        assert uniquely_scoped_snapshot is not None
        assert no_task_snapshot is not None
        assert mixed_scope_snapshot is not None
        assert uniquely_scoped_snapshot.graph_scope == 'scope-one'
        assert no_task_snapshot.graph_scope is None
        assert mixed_scope_snapshot.graph_scope is None
        assert migrated_repository._connection.execute(
            'SELECT 1 FROM schema_migrations WHERE version = 2'
        ).fetchone()
        with pytest.raises(ValueError, match='does not match'):
            migrated_repository.create_task(
                TaskCreate(
                    task_type='generation',
                    scenario_id=uniquely_scoped.scenario_id,
                    scenario_snapshot_version=uniquely_scoped.snapshot_version,
                    graph_scope='scope-two',
                )
            )
        with pytest.raises(ValueError, match='no graph scope'):
            migrated_repository.create_task(
                TaskCreate(
                    task_type='generation',
                    scenario_id=without_tasks.scenario_id,
                    scenario_snapshot_version=without_tasks.snapshot_version,
                    graph_scope='scope-two',
                )
            )
    finally:
        migrated_repository.close()


@pytest.mark.asyncio
async def test_scenario_api_accepts_unmarked_template_and_rejects_unpublished_instance(client):
    unmarked = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Unmarked'},
    )
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Draft', 'initial_situation': {'area': 'north'}, 'simulated': True},
    )
    template_id = created.json()['template_id']
    unpublished = await client.post(
        '/api/v1/scenarios/instances',
        json={'template_id': template_id, 'template_version': 1, 'graph_scope': 'public-books'},
    )

    assert unmarked.status_code == 201
    assert 'simulated' not in unmarked.json()
    assert created.status_code == 201
    assert unpublished.status_code == 422


@pytest.mark.asyncio
async def test_scenario_template_list_pages_with_stable_total_and_order(client):
    for index in range(3):
        created = await client.post(
            '/api/v1/scenarios/templates', json={'name': f'Paged template {index}'}
        )
        assert created.status_code == 201
    full = await client.get('/api/v1/scenarios/templates')
    assert full.status_code == 200
    total = full.json()['total']
    full_ids = [item['template_id'] for item in full.json()['items']]
    assert total == len(full_ids)
    assert total >= 3

    first = await client.get('/api/v1/scenarios/templates', params={'limit': 1})
    second = await client.get('/api/v1/scenarios/templates', params={'limit': 1, 'offset': 1})
    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()['total'] == total
    assert second.json()['total'] == total
    assert [item['template_id'] for item in first.json()['items']] == full_ids[:1]
    assert [item['template_id'] for item in second.json()['items']] == full_ids[1:2]
    beyond = await client.get('/api/v1/scenarios/templates', params={'limit': 5, 'offset': total})
    assert beyond.status_code == 200
    assert beyond.json() == {'items': [], 'total': total}


@pytest.mark.asyncio
async def test_scenario_api_validates_structured_time_and_force_fields(client):
    invalid_time = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Invalid time',
            'initial_situation': {
                'start_time': '2026-01-02T00:00:00Z',
                'end_time': '2026-01-01T00:00:00Z',
            },
            'simulated': True,
        },
    )
    invalid_force = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Invalid force',
            'forces': [{'id': 'blue', 'units': [{'unit_id': 'u-1', 'quantity': -1}]}],
            'simulated': True,
        },
    )
    duplicate_force = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Duplicate force',
            'forces': [{'id': 'blue'}, {'id': 'blue'}],
            'simulated': True,
        },
    )
    qualitative_strength = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Qualitative force strength',
            'forces': [{'id': 'blue', 'strength': 'simulated'}],
            'simulated': True,
        },
    )
    negative_strength = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Negative force strength',
            'forces': [{'id': 'blue', 'strength': -1}],
            'simulated': True,
        },
    )

    assert invalid_time.status_code == 422
    assert 'start time must not be after end time' in invalid_time.text
    assert invalid_force.status_code == 422
    assert 'non-negative number' in invalid_force.text
    assert duplicate_force.status_code == 422
    assert 'duplicate force id' in duplicate_force.text
    assert qualitative_strength.status_code == 201
    assert negative_strength.status_code == 422


@pytest.mark.asyncio
async def test_scenario_api_checks_each_complete_time_pair_independently(client):
    masked_start_end = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Masked start end inversion',
            'initial_situation': {
                'start_time': '2031-06-02T00:00:00Z',
                'end_time': '2031-06-01T00:00:00Z',
                'valid_from': '2031-05-01T00:00:00Z',
                'valid_to': '2031-07-01T00:00:00Z',
            },
        },
    )
    masked_validity = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Masked validity inversion',
            'parameters': {
                'start_time': '2031-05-01T00:00:00Z',
                'end_time': '2031-07-01T00:00:00Z',
                'valid_from': '2031-06-02T00:00:00Z',
                'valid_to': '2031-06-01T00:00:00Z',
            },
        },
    )
    equal_instants = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Equivalent timezones',
            'initial_situation': {
                'start_time': '2031-05-06T12:00:00+02:00',
                'end_time': '2031-05-06T10:00:00Z',
            },
        },
    )
    disjoint_pairs = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Disjoint valid pairs',
            'parameters': {
                'start_time': '2031-05-06T00:00:00Z',
                'end_time': '2031-05-07T00:00:00Z',
                'valid_from': '2031-07-01T00:00:00',
                'valid_to': '2031-08-01T00:00:00+00:00',
            },
        },
    )
    mixed_aliases = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Mixed aliases',
            'initial_situation': {
                'start_time': '2031-05-08T00:00:00Z',
                'valid_to': '2031-05-07T00:00:00Z',
            },
        },
    )

    assert masked_start_end.status_code == 422
    assert 'start_time is after end_time' in masked_start_end.text
    assert masked_validity.status_code == 422
    assert 'valid_from is after valid_to' in masked_validity.text
    assert equal_instants.status_code == 201
    assert disjoint_pairs.status_code == 201
    assert mixed_aliases.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize('timestamp', [1e20, -1e20, 253402300800.0, -62135596801.0])
async def test_scenario_api_rejects_out_of_range_finite_epoch(client, timestamp):
    response = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Out of range epoch', 'initial_situation': {'timestamp': timestamp}},
    )

    assert response.status_code == 422
    assert 'outside the supported timestamp range' in response.text


@pytest.mark.asyncio
async def test_scenario_api_rejects_nested_epoch_too_large_for_float(client):
    before = await client.get('/api/v1/scenarios/templates')
    assert before.status_code == 200
    response = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Observatory', 'forces': [{'units': [{'timestamp': 10**400}]}]},
    )

    assert response.status_code == 422
    assert 'forces[0].units[0].timestamp is outside the supported timestamp range' in response.text
    after = await client.get('/api/v1/scenarios/templates')
    assert after.status_code == 200
    assert after.json() == before.json()


@pytest.mark.asyncio
async def test_scenario_template_version_rejects_masked_time_inversion(client):
    created = await client.post('/api/v1/scenarios/templates', json={'name': 'Version guard'})
    assert created.status_code == 201
    response = await client.post(
        f'/api/v1/scenarios/templates/{created.json()["template_id"]}/versions',
        params={'expected_version': 1},
        json={
            'name': 'Version guard',
            'parameters': {
                'start_time': '2031-05-01T00:00:00Z',
                'end_time': '2031-07-01T00:00:00Z',
                'valid_from': '2031-06-02T00:00:00Z',
                'valid_to': '2031-06-01T00:00:00Z',
            },
        },
    )

    assert response.status_code == 422
    assert 'valid_from is after valid_to' in response.text


@pytest.mark.asyncio
async def test_scenario_instance_rejects_invalid_merged_parameters_without_new_snapshot(client):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Merged time guard',
            'parameters': {
                'start_time': '2031-05-01T00:00:00Z',
                'end_time': '2031-07-01T00:00:00Z',
                'valid_from': '2031-05-02T00:00:00Z',
                'valid_to': '2031-05-03T00:00:00Z',
            },
        },
    )
    assert created.status_code == 201
    template_id = created.json()['template_id']
    assert (await publish_template_api(client, template_id)).status_code == 200
    scenario_id = str(uuid4())
    first = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'scenario_id': scenario_id,
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
            'input_parameters': {'phase': 'first'},
        },
    )
    assert first.status_code == 201
    first_snapshot = first.json()

    rejected = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'scenario_id': scenario_id,
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
            'input_parameters': {'start_time': '2031-08-02T00:00:00Z'},
        },
    )

    assert rejected.status_code == 422
    assert 'start_time is after end_time' in rejected.text
    unchanged = await client.get(f'/api/v1/scenarios/instances/{scenario_id}/snapshots/1')
    missing = await client.get(f'/api/v1/scenarios/instances/{scenario_id}/snapshots/2')
    assert unchanged.status_code == 200
    assert unchanged.json() == first_snapshot
    assert missing.status_code == 404


@pytest.mark.asyncio
async def test_scenario_api_validates_force_unit_references(client):
    valid = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Referenced forces',
            'forces': [
                {
                    'id': 'blue',
                    'extension_force': {'retained': True},
                    'units': [
                        {'unit_id': 'u-1', 'extension_unit': 'alpha'},
                        {'id': 'u-2'},
                    ],
                    'unit_ids': ['u-1', 'u-2'],
                },
                {'id': 'red', 'units': [{'unit_id': 'u-3'}], 'unit_ids': []},
            ],
        },
    )
    unknown_unit = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Unknown unit reference',
            'forces': [{'id': 'blue', 'units': [{'unit_id': 'u-1'}], 'unit_ids': ['missing-unit']}],
        },
    )
    cross_force_unit = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Cross-force unit reference',
            'forces': [
                {'id': 'blue', 'unit_ids': ['u-1']},
                {'id': 'red', 'units': [{'unit_id': 'u-1'}]},
            ],
        },
    )
    duplicate_reference = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Duplicate unit reference',
            'forces': [
                {
                    'id': 'blue',
                    'units': [{'unit_id': 'u-1'}],
                    'unit_ids': ['u-1', 'u-1'],
                }
            ],
        },
    )
    malformed_reference = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Malformed unit reference',
            'forces': [
                {
                    'id': 'blue',
                    'units': [{'unit_id': 'u-1'}],
                    'unit_ids': ['u-1', ''],
                }
            ],
        },
    )
    non_list_reference = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Non-list unit reference',
            'forces': [{'id': 'blue', 'units': [{'unit_id': 'u-1'}], 'unit_ids': 'u-1'}],
        },
    )

    assert valid.status_code == 201
    valid_body = valid.json()
    assert valid_body['forces'][0]['unit_ids'] == ['u-1', 'u-2']
    assert valid_body['forces'][0]['extension_force'] == {'retained': True}
    assert valid_body['forces'][0]['units'][0]['extension_unit'] == 'alpha'
    assert unknown_unit.status_code == 422
    assert 'forces[0].unit_ids references unknown unit ids: missing-unit' in unknown_unit.text
    assert cross_force_unit.status_code == 422
    assert 'forces[0].unit_ids references unknown unit ids: u-1' in cross_force_unit.text
    assert duplicate_reference.status_code == 422
    assert 'forces[0].unit_ids[1] duplicates unit id reference: u-1' in duplicate_reference.text
    assert malformed_reference.status_code == 422
    assert 'forces[0].unit_ids[1] must be a non-empty string' in malformed_reference.text
    assert non_list_reference.status_code == 422
    assert 'forces[0].unit_ids must be an array of non-empty strings' in non_list_reference.text


def test_scenario_reference_lists_reject_duplicates_and_malformed_values():
    with pytest.raises(ValueError) as duplicate_error:
        ScenarioTemplateCreate.model_validate(
            {
                'name': 'Duplicate force reference',
                'initial_situation': {'force_ids': ['blue', 'blue']},
                'forces': [{'id': 'blue'}],
            }
        )
    assert 'initial_situation.force_ids[1] duplicates force id reference: blue' in str(
        duplicate_error.value
    )

    with pytest.raises(ValueError) as malformed_error:
        ScenarioTemplateCreate.model_validate(
            {
                'name': 'Malformed active force reference',
                'initial_situation': {'active_force_ids': ['']},
                'forces': [{'id': 'blue'}],
            }
        )
    assert 'initial_situation.active_force_ids[0] must be a non-empty string' in str(
        malformed_error.value
    )


@pytest.mark.asyncio
async def test_scenario_snapshot_revalidates_overrides_and_force_references(client):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Structured scenario',
            'initial_situation': {'force_ids': ['blue']},
            'forces': [{'id': 'blue', 'units': [{'unit_id': 'u-1', 'quantity': 2}]}],
            'simulated': True,
        },
    )
    assert created.status_code == 201
    template_id = created.json()['template_id']
    published = await publish_template_api(client, template_id)
    assert published.status_code == 200

    invalid_override = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
            'overrides': {'initial_situation': {'force_ids': ['missing-force']}},
        },
    )
    valid_override = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
            'overrides': {'initial_situation': {'force_ids': ['blue']}},
        },
    )

    assert invalid_override.status_code == 422
    assert 'unknown force ids' in invalid_override.text
    assert valid_override.status_code == 201


@pytest.mark.asyncio
async def test_scenario_instance_api_persists_inputs_overrides_and_structured_diff(client):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Instantiation base',
            'description': 'Base description',
            'initial_situation': {'area': 'north'},
            'objectives': ['Base objective'],
            'parameters': {'sea_state': 1, 'visibility': 'clear'},
        },
    )
    assert created.status_code == 201
    template_id = created.json()['template_id']
    assert (await publish_template_api(client, template_id)).status_code == 200
    request = {
        'template_id': template_id,
        'template_version': 1,
        'graph_scope': 'public-books',
        'input_parameters': {'sea_state': 3},
        'overrides': {'description': 'Instance copy', 'objectives': ['Hold north']},
    }

    response = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/1/instantiate', json=request
    )

    assert response.status_code == 201
    body = response.json()
    assert body['template_id'] == template_id
    assert body['template_version'] == 1
    assert body['snapshot_version'] == 1
    assert body['graph_scope'] == 'public-books'
    assert body['input_parameters'] == {'sea_state': 3}
    assert body['overrides'] == request['overrides']
    assert body['snapshot']['data'] == {
        'schema_version': 'scenario.template.v1',
        'name': 'Instantiation base',
        'description': 'Instance copy',
        'scenario_type': '',
        'initial_situation': {'area': 'north'},
        'forces': [],
        'objectives': ['Hold north'],
        'constraints': [],
        'stages': [],
        'parameters': {'sea_state': 3, 'visibility': 'clear'},
        'units': {},
        'unit_system': '',
        'source': {},
        'source_reference': '',
    }
    assert body['diff'] == [
        {
            'path': '/description',
            'before': 'Base description',
            'after': 'Instance copy',
            'before_present': True,
            'after_present': True,
        },
        {
            'path': '/objectives',
            'before': ['Base objective'],
            'after': ['Hold north'],
            'before_present': True,
            'after_present': True,
        },
        {
            'path': '/parameters/sea_state',
            'before': 1,
            'after': 3,
            'before_present': True,
            'after_present': True,
        },
    ]

    retrieved = await client.get(
        f'/api/v1/scenarios/instances/{body["scenario_id"]}'
        f'/snapshots/{body["snapshot_version"]}/instantiation'
    )
    snapshot = await client.get(f'/api/v1/scenarios/instances/{body["scenario_id"]}/snapshots/1')

    assert retrieved.status_code == 200
    assert retrieved.json() == body
    assert snapshot.status_code == 200
    assert snapshot.json() == body['snapshot']


@pytest.mark.asyncio
async def test_scenario_instance_api_rejects_forbidden_override(client):
    created = await client.post('/api/v1/scenarios/templates', json={'name': 'Locked provenance'})
    template_id = created.json()['template_id']
    assert (await publish_template_api(client, template_id)).status_code == 200

    response = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/1/instantiate',
        json={
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
            'overrides': {'source_reference': 'replacement source'},
        },
    )

    assert response.status_code == 422
    assert 'non-editable' in response.text


@pytest.mark.asyncio
async def test_scenario_instance_api_rejects_invalid_override_structure(client):
    created = await client.post('/api/v1/scenarios/templates', json={'name': 'Strict structure'})
    template_id = created.json()['template_id']
    assert (await publish_template_api(client, template_id)).status_code == 200

    response = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/1/instantiate',
        json={
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
            'overrides': {'initial_situation': ['not-an-object']},
        },
    )

    assert response.status_code == 422
    assert 'initial_situation' in response.text


@pytest.mark.asyncio
async def test_scenario_instance_api_pins_the_requested_template_version(client):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Version one', 'description': 'original', 'parameters': {'attempts': 1}},
    )
    template_id = created.json()['template_id']
    assert (await publish_template_api(client, template_id)).status_code == 200
    first = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/1/instantiate',
        json={'template_id': template_id, 'template_version': 1, 'graph_scope': 'public-books'},
    )
    assert first.status_code == 201

    second_version = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions',
        params={'expected_version': 1},
        json={'name': 'Version two', 'description': 'replacement', 'parameters': {'attempts': 9}},
    )
    assert second_version.status_code == 201
    assert (await publish_template_api(client, template_id, version=2)).status_code == 200
    pinned_again = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/1/instantiate',
        json={'template_id': template_id, 'template_version': 1, 'graph_scope': 'public-books'},
    )

    assert pinned_again.status_code == 201
    assert pinned_again.json()['template_version'] == 1
    assert pinned_again.json()['snapshot']['data']['description'] == 'original'
    assert pinned_again.json()['snapshot']['data']['parameters'] == {'attempts': 1}


def test_scenario_instance_repository_preserves_immutable_replay(repository):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Replay base', description='template', parameters={'round': 0})
    )
    publish_template(repository, template)
    scenario_id = uuid4()
    first = repository.create_instance(
        ScenarioInstanceCreate(
            scenario_id=scenario_id,
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
            input_parameters={'round': 1},
            overrides={'description': 'first instance'},
        )
    )
    second = repository.create_instance(
        ScenarioInstanceCreate(
            scenario_id=scenario_id,
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
            input_parameters={'round': 2},
            overrides={'description': 'second instance'},
        )
    )

    replayed = repository.get_instance(first.scenario_id, first.snapshot_version)
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=first.scenario_id,
            scenario_snapshot_version=first.snapshot_version,
            graph_scope='public-books',
        )
    )

    assert second.snapshot_version == 2
    assert replayed == first
    assert replayed.snapshot.data['description'] == 'first instance'
    assert replayed.snapshot.data['parameters'] == {'round': 1}
    assert task.scenario_snapshot_version == first.snapshot_version
    with pytest.raises(sqlite3.IntegrityError, match='scenario snapshots are immutable'):
        repository._connection.execute(
            'UPDATE scenario_snapshots SET payload = ? WHERE scenario_id = ? AND snapshot_version = ?',
            ('{}', str(first.scenario_id), first.snapshot_version),
        )
    with pytest.raises(sqlite3.IntegrityError, match='scenario snapshots are immutable'):
        repository._connection.execute(
            'DELETE FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
            (str(first.scenario_id), first.snapshot_version),
        )


def test_scenario_instance_rejects_rebinding_existing_scenario(repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Original template'))
    other_template = repository.create_template(ScenarioTemplateCreate(name='Other template'))
    publish_template(repository, template)
    publish_template(repository, other_template)
    second_version = repository.create_template_version(
        template.template_id,
        ScenarioTemplateCreate(name='Original template v2'),
        expected_version=1,
    )
    publish_template(repository, second_version)
    first = repository.create_instance(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
        )
    )

    def reuse(**updates):
        values = {
            'scenario_id': first.scenario_id,
            'template_id': template.template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
        }
        values.update(updates)
        return ScenarioInstanceCreate(**values)

    with pytest.raises(ValueError, match='same graph scope'):
        repository.create_instance(reuse(graph_scope='private-books'))
    with pytest.raises(ValueError, match='same template version'):
        repository.create_instance(reuse(template_id=other_template.template_id))
    with pytest.raises(ValueError, match='same template version'):
        repository.create_instance(reuse(template_version=2))

    remaining = repository._connection.execute(
        'SELECT COUNT(*) AS count FROM scenario_snapshots WHERE scenario_id = ?',
        (str(first.scenario_id),),
    ).fetchone()
    assert remaining['count'] == 1


def test_scenario_instance_diff_distinguishes_json_booleans_from_numbers(repository):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Typed JSON diff', parameters={'enabled': True, 'disabled': False}
        )
    )
    publish_template(repository, template)

    instance = repository.create_instance(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
            overrides={'parameters': {'enabled': 1, 'disabled': 0}},
        )
    )

    assert [change.model_dump() for change in instance.diff] == [
        {
            'path': '/parameters/disabled',
            'before': False,
            'after': 0,
            'before_present': True,
            'after_present': True,
        },
        {
            'path': '/parameters/enabled',
            'before': True,
            'after': 1,
            'before_present': True,
            'after_present': True,
        },
    ]


@pytest.mark.asyncio
async def test_template_version_requires_expected_base_version(client, repository):
    created = await client.post('/api/v1/scenarios/templates', json={'name': 'Optimistic base'})
    template_id = created.json()['template_id']

    response = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions', json={'name': 'Unsafe edit'}
    )

    assert response.status_code == 422
    assert repository.get_template(UUID(template_id)).version == 1


@pytest.mark.asyncio
async def test_scenario_version_api_reports_optimistic_conflicts(client):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Versioned scenario', 'simulated': True},
    )
    template_id = created.json()['template_id']
    request = {'name': 'Edited scenario', 'simulated': True}

    first = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions',
        params={'expected_version': 1},
        json=request,
    )
    stale = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions',
        params={'expected_version': 1},
        json={**request, 'name': 'Stale edit'},
    )

    assert first.status_code == 201
    assert first.json()['version'] == 2
    assert stale.status_code == 409
    assert 'changed from version 1 to version 2' in stale.json()['detail']


@pytest.mark.asyncio
async def test_template_review_gate_and_version_diff_are_audited(client, repository):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Coastal exercise',
            'initial_situation': {'area': 'exercise-area', 'weather': 'clear'},
            'simulated': True,
        },
    )
    template_id = created.json()['template_id']
    edited = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions',
        params={'expected_version': 1},
        json={
            'name': 'Coastal exercise v2',
            'initial_situation': {'area': 'exercise-area', 'phase': 'simulated'},
            'simulated': True,
        },
    )
    draft_diff = await client.get(
        f'/api/v1/scenarios/templates/{template_id}/versions/diff',
        params={'from_version': 1, 'to_version': 2},
    )
    submitted = await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/2/submit')
    premature_publish = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/2/publish'
    )

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='scenario-reviewer', roles={BusinessRole.REVIEWER}
    )
    reviewed = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/2/review',
        json={'approved': True, 'note': 'Validated simulated force references.'},
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    published = await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/2/publish')

    assert edited.status_code == 201
    assert draft_diff.status_code == 200
    changes = {item['path']: item for item in draft_diff.json()['changes']}
    assert changes['/name']['before'] == 'Coastal exercise'
    assert changes['/initial_situation/phase']['before_present'] is False
    assert changes['/initial_situation/phase']['after'] == 'simulated'
    assert submitted.status_code == 200
    assert submitted.json()['status'] == 'in_review'
    assert submitted.json()['submitted_at']
    assert premature_publish.status_code == 409
    assert reviewed.status_code == 200
    assert reviewed.json()['status'] == 'approved'
    assert reviewed.json()['reviewed_by'] == 'scenario-reviewer'
    assert reviewed.json()['review_note'] == 'Validated simulated force references.'
    assert published.status_code == 200
    assert published.json()['status'] == 'published'

    audit_rows = repository._connection.execute(
        'SELECT actor, details_json FROM audit_events '
        "WHERE action = 'scenario_template_status_changed' ORDER BY event_id"
    ).fetchall()
    assert len(audit_rows) == 3
    assert audit_rows[0]['actor'] == 'test-admin'
    assert 'in_review' in audit_rows[0]['details_json']
    assert audit_rows[1]['actor'] == 'scenario-reviewer'
    assert 'Validated simulated force references.' in audit_rows[1]['details_json']


@pytest.mark.asyncio
async def test_template_rejection_requires_reviewer_and_reason(client):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Needs revision', 'simulated': True},
    )
    template_id = created.json()['template_id']
    submitted = await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/1/submit')
    assert submitted.status_code == 200

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='scenario-reviewer', roles={BusinessRole.REVIEWER}
    )
    missing_reason = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
        json={'approved': False},
    )
    rejected = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions/1/review',
        json={'approved': False, 'note': 'Force units need a source reference.'},
    )

    assert missing_reason.status_code == 422
    assert rejected.status_code == 200
    assert rejected.json()['status'] == 'rejected'
    assert rejected.json()['review_note'] == 'Force units need a source reference.'

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    resubmitted = await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/1/submit')
    assert resubmitted.status_code == 200
    assert resubmitted.json()['status'] == 'in_review'
    assert resubmitted.json()['reviewed_at'] is None
    assert resubmitted.json()['reviewed_by'] is None
    assert resubmitted.json()['review_note'] is None


@pytest.mark.asyncio
async def test_preparer_cannot_create_or_publish_scenario_templates(client):
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-preparer', roles={BusinessRole.DATA_PREPARER}
    )

    response = await client.post(
        '/api/v1/scenarios/templates', json={'name': 'Restricted', 'simulated': True}
    )

    assert response.status_code == 403


@pytest.mark.asyncio
async def test_scoped_preparer_scenario_access_is_limited_to_published_templates_and_tasks(
    client, repository
):
    draft = repository.create_template(ScenarioTemplateCreate(name='Private draft'))
    published = repository.create_template(ScenarioTemplateCreate(name='Shared published'))
    publish_template(repository, published)
    visible_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id, template_version=1, graph_scope='books-a'
        )
    )
    restricted_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id, template_version=1, graph_scope='books-b'
        )
    )
    repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=visible_snapshot.scenario_id,
            scenario_snapshot_version=visible_snapshot.snapshot_version,
            graph_scope='books-a',
        )
    )
    repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=restricted_snapshot.scenario_id,
            scenario_snapshot_version=restricted_snapshot.snapshot_version,
            graph_scope='books-b',
        )
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='books-a-preparer',
        roles={BusinessRole.DATA_PREPARER},
        corpus_ids={'books-a'},
        graph_scopes={'books-a'},
    )

    template_list = await client.get('/api/v1/scenarios/templates')
    draft_detail = await client.get(
        f'/api/v1/scenarios/templates/{draft.template_id}', params={'version': 1}
    )
    published_detail = await client.get(
        f'/api/v1/scenarios/templates/{published.template_id}',
        params={'version': 1, 'graph_scope': 'books-a'},
    )
    wrong_scope_template_list = await client.get('/api/v1/scenarios/templates')
    wrong_scope_instance = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'template_id': str(published.template_id),
            'template_version': 1,
            'graph_scope': 'books-b',
        },
    )
    inferred_scope_instance = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'template_id': str(published.template_id),
            'template_version': 1,
            'graph_scope': 'books-a',
        },
    )
    allowed_snapshot = await client.get(
        f'/api/v1/scenarios/instances/{visible_snapshot.scenario_id}/snapshots/1'
    )
    hidden_snapshot = await client.get(
        f'/api/v1/scenarios/instances/{restricted_snapshot.scenario_id}/snapshots/1'
    )

    assert template_list.status_code == 200
    assert template_list.json()['total'] == 1
    assert template_list.json()['items'][0]['template_id'] == str(published.template_id)
    assert draft_detail.status_code == 404
    assert published_detail.status_code == 200
    assert wrong_scope_template_list.status_code == 200
    assert wrong_scope_instance.status_code == 403
    assert inferred_scope_instance.status_code == 201
    assert allowed_snapshot.status_code == 200
    assert hidden_snapshot.status_code == 404


@pytest.mark.asyncio
async def test_scenario_instance_requires_explicit_scope_for_multi_scope_preparer(
    client, repository
):
    template = repository.create_template(ScenarioTemplateCreate(name='Published template'))
    publish_template(repository, template)
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='multi-scope-preparer',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={'books-a', 'books-b'},
    )
    request = {'template_id': str(template.template_id), 'template_version': 1}

    ambiguous = await client.post('/api/v1/scenarios/instances', json=request)
    selected = await client.post(
        '/api/v1/scenarios/instances', json={**request, 'graph_scope': 'books-b'}
    )
    denied = await client.post(
        '/api/v1/scenarios/instances', json={**request, 'graph_scope': 'books-c'}
    )

    assert ambiguous.status_code == 422
    assert selected.status_code == 201
    assert denied.status_code == 403


@pytest.mark.asyncio
async def test_reviewer_can_read_only_pending_templates_and_cannot_instantiate(client, repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Published template'))
    publish_template(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='books-a'
        )
    )
    pending = repository.create_template(ScenarioTemplateCreate(name='Pending template'))
    repository.create_template_version(
        pending.template_id,
        ScenarioTemplateCreate(
            name='Pending template v2',
            initial_situation={'phase': 'awaiting-review'},
        ),
        expected_version=1,
    )
    repository.submit_template_for_review(pending.template_id, 2, actor='test-admin')
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='reviewer',
        roles={BusinessRole.REVIEWER},
        graph_scopes={'books-a'},
    )

    listed = await client.get('/api/v1/scenarios/templates')
    published_detail = await client.get(
        f'/api/v1/scenarios/templates/{template.template_id}', params={'version': 1}
    )
    pending_detail = await client.get(
        f'/api/v1/scenarios/templates/{pending.template_id}', params={'version': 2}
    )
    pending_diff = await client.get(
        f'/api/v1/scenarios/templates/{pending.template_id}/versions/diff',
        params={'from_version': 1, 'to_version': 2},
    )
    snapshot_read = await client.get(
        f'/api/v1/scenarios/instances/{snapshot.scenario_id}/snapshots/1'
    )
    instantiated = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'template_id': str(template.template_id),
            'template_version': 1,
            'graph_scope': 'books-a',
        },
    )

    assert listed.status_code == 200
    assert [item['template_id'] for item in listed.json()['items']] == [str(pending.template_id)]
    assert published_detail.status_code == 404
    assert pending_detail.status_code == 200
    assert pending_detail.json()['status'] == 'in_review'
    assert pending_diff.status_code == 200
    assert pending_diff.json()['changes'][0]['path'] == '/initial_situation/phase'
    assert snapshot_read.status_code == 403
    assert instantiated.status_code == 403


@pytest.mark.parametrize(
    ('operation', 'role', 'expected_status'),
    [
        ('create', BusinessRole.DATA_ADMIN, 201),
        ('create', BusinessRole.READ_ONLY, 403),
        ('edit', BusinessRole.DATA_ADMIN, 201),
        ('edit', BusinessRole.REVIEWER, 403),
        ('submit', BusinessRole.DATA_ADMIN, 200),
        ('submit', BusinessRole.DATA_PREPARER, 403),
        ('review', BusinessRole.REVIEWER, 200),
        ('review', BusinessRole.SYSTEM_ADMIN, 200),
        ('review', BusinessRole.DATA_ADMIN, 403),
        ('publish', BusinessRole.DATA_ADMIN, 200),
        ('publish', BusinessRole.REVIEWER, 403),
        ('deactivate', BusinessRole.DATA_ADMIN, 200),
        ('deactivate', BusinessRole.DATA_PREPARER, 403),
        ('read', BusinessRole.DATA_ADMIN, 200),
        ('read', BusinessRole.READ_ONLY, 403),
    ],
)
@pytest.mark.asyncio
async def test_scenario_template_operation_role_matrix(
    client, repository, operation, role, expected_status
):
    template = repository.create_template(ScenarioTemplateCreate(name='Role matrix'))
    template_id = template.template_id
    base = f'/api/v1/scenarios/templates/{template_id}/versions/1'
    if operation == 'review':
        repository.submit_template_for_review(template_id, 1, actor='test-admin')
    elif operation == 'publish':
        repository.submit_template_for_review(template_id, 1, actor='test-admin')
        repository.review_template(template_id, 1, approved=True, actor='test-reviewer')
    elif operation == 'deactivate':
        publish_template(repository, template)
    use_role(role, graph_scopes={'books-a'})

    if operation == 'create':
        response = await client.post(
            '/api/v1/scenarios/templates', json={'name': 'Role matrix create'}
        )
    elif operation == 'edit':
        response = await client.post(
            f'/api/v1/scenarios/templates/{template_id}/versions',
            params={'expected_version': 1},
            json={'name': 'Role matrix edit'},
        )
    elif operation == 'submit':
        response = await client.post(f'{base}/submit')
    elif operation == 'review':
        response = await client.post(f'{base}/review', json={'approved': True})
    elif operation == 'publish':
        response = await client.post(f'{base}/publish')
    elif operation == 'deactivate':
        response = await client.post(f'{base}/deactivate')
    elif operation == 'read':
        response = await client.get(
            f'/api/v1/scenarios/templates/{template_id}', params={'version': 1}
        )
    else:
        raise AssertionError(f'unhandled operation: {operation}')

    assert response.status_code == expected_status, response.text


@pytest.mark.parametrize(
    ('operation', 'role', 'expected_status'),
    [
        ('create', BusinessRole.DATA_PREPARER, 201),
        ('create', BusinessRole.READ_ONLY, 403),
        ('create_from_template', BusinessRole.DATA_ADMIN, 201),
        ('create_from_template', BusinessRole.REVIEWER, 403),
        ('snapshot_read', BusinessRole.DATA_PREPARER, 200),
        ('snapshot_read', BusinessRole.READ_ONLY, 403),
        ('instance_read', BusinessRole.DATA_ADMIN, 200),
        ('instance_read', BusinessRole.REVIEWER, 403),
    ],
)
@pytest.mark.asyncio
async def test_scenario_instance_operation_role_matrix(
    client, repository, operation, role, expected_status
):
    template = repository.create_template(ScenarioTemplateCreate(name='Instance role matrix'))
    publish_template(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='books-a',
        )
    )
    use_role(role, graph_scopes={'books-a'})
    payload = {
        'template_id': str(template.template_id),
        'template_version': 1,
        'graph_scope': 'books-a',
    }

    if operation == 'create':
        response = await client.post('/api/v1/scenarios/instances', json=payload)
    elif operation == 'create_from_template':
        response = await client.post(
            f'/api/v1/scenarios/templates/{template.template_id}/versions/1/instantiate',
            json=payload,
        )
    elif operation == 'snapshot_read':
        response = await client.get(
            f'/api/v1/scenarios/instances/{snapshot.scenario_id}/snapshots/1'
        )
    elif operation == 'instance_read':
        response = await client.get(
            f'/api/v1/scenarios/instances/{snapshot.scenario_id}/snapshots/1/instantiation'
        )
    else:
        raise AssertionError(f'unhandled operation: {operation}')

    assert response.status_code == expected_status, response.text


@pytest.mark.asyncio
async def test_task_api_freezes_scenario_reference(client):
    created = await client.post(
        '/api/v1/scenarios/templates', json={'name': 'Draft', 'simulated': True}
    )
    template_id = created.json()['template_id']
    published = await publish_template_api(client, template_id)
    assert published.status_code == 200
    snapshot_response = await client.post(
        '/api/v1/scenarios/instances',
        json={'template_id': template_id, 'template_version': 1, 'graph_scope': 'corpus-1'},
    )
    snapshot = snapshot_response.json()
    other_snapshot_response = await client.post(
        '/api/v1/scenarios/instances',
        json={'template_id': template_id, 'template_version': 1, 'graph_scope': 'corpus-1'},
    )
    other_snapshot = other_snapshot_response.json()
    task_payload = {
        'task_type': 'question_generation',
        'scenario_id': snapshot['scenario_id'],
        'scenario_snapshot_version': snapshot['snapshot_version'],
        'graph_scope': 'corpus-1',
        'idempotency_key': str(uuid4()),
    }
    task_response = await client.post('/api/v1/tasks', json=task_payload)
    conflicting_response = await client.post(
        '/api/v1/tasks', json={**task_payload, 'scenario_id': other_snapshot['scenario_id']}
    )
    mismatched_scope_response = await client.post(
        '/api/v1/tasks', json={**task_payload, 'graph_scope': 'another-corpus'}
    )

    assert task_response.status_code == 201
    assert task_response.json()['status'] == TaskStatus.QUEUED.value
    assert task_response.json()['scenario_snapshot_version'] == 1
    assert conflicting_response.status_code == 409
    assert mismatched_scope_response.status_code == 422


@pytest.mark.asyncio
async def test_legacy_unscoped_snapshot_is_hidden_and_cannot_create_tasks(client, repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Legacy unscoped snapshot'))
    publish_template(repository, template)
    source_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='books-a'
        )
    )
    source_row = repository._connection.execute(
        'SELECT payload, input_parameters, overrides, instantiation_diff, created_at '
        'FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
        (str(source_snapshot.scenario_id), source_snapshot.snapshot_version),
    ).fetchone()
    legacy_scenario_id = uuid4()
    repository._connection.execute(
        'INSERT INTO scenario_snapshots '
        '(scenario_id, snapshot_version, template_id, template_version, graph_scope, payload, '
        'input_parameters, overrides, instantiation_diff, created_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            str(legacy_scenario_id),
            1,
            str(template.template_id),
            1,
            None,
            source_row['payload'],
            source_row['input_parameters'],
            source_row['overrides'],
            source_row['instantiation_diff'],
            source_row['created_at'],
        ),
    )
    repository._connection.commit()
    snapshot_url = f'/api/v1/scenarios/instances/{legacy_scenario_id}/snapshots/1'
    task_payload = {
        'task_type': 'generation',
        'scenario_id': str(legacy_scenario_id),
        'scenario_snapshot_version': 1,
        'graph_scope': 'books-a',
    }

    admin_read = await client.get(snapshot_url)
    admin_task = await client.post('/api/v1/tasks', json=task_payload)
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='scoped-preparer',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={'books-a'},
    )
    preparer_read = await client.get(snapshot_url)
    preparer_task = await client.post('/api/v1/tasks', json=task_payload)

    assert admin_read.status_code == 200
    assert admin_read.json()['graph_scope'] is None
    assert admin_task.status_code == 422
    assert preparer_read.status_code == 404
    assert preparer_task.status_code == 404


@pytest.mark.asyncio
async def test_task_api_enforces_assigned_graph_scopes(client, repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Scoped scenario'))
    publish_template(repository, template)
    assigned_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='books-a'
        )
    )
    restricted_snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='books-b'
        )
    )
    assigned_task = repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=assigned_snapshot.scenario_id,
            scenario_snapshot_version=assigned_snapshot.snapshot_version,
            graph_scope='books-a',
        )
    )
    restricted_task = repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=restricted_snapshot.scenario_id,
            scenario_snapshot_version=restricted_snapshot.snapshot_version,
            graph_scope='books-b',
        )
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='scoped-preparer',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={'books-a'},
    )

    task_list = await client.get('/api/v1/tasks')
    allowed_task = await client.get(f'/api/v1/tasks/{assigned_task.task_id}')
    denied_task = await client.get(f'/api/v1/tasks/{restricted_task.task_id}')
    denied_filter = await client.get('/api/v1/tasks', params={'graph_scope': 'books-b'})
    denied_create = await client.post(
        '/api/v1/tasks',
        json={
            'task_type': 'generation',
            'scenario_id': str(assigned_snapshot.scenario_id),
            'scenario_snapshot_version': assigned_snapshot.snapshot_version,
            'graph_scope': 'books-b',
        },
    )
    allowed_create = await client.post(
        '/api/v1/tasks',
        json={
            'task_type': 'generation',
            'scenario_id': str(assigned_snapshot.scenario_id),
            'scenario_snapshot_version': assigned_snapshot.snapshot_version,
            'graph_scope': 'books-a',
        },
    )

    assert task_list.status_code == 200
    assert [task['task_id'] for task in task_list.json()] == [str(assigned_task.task_id)]
    assert allowed_task.status_code == 200
    assert denied_task.status_code == 403
    assert denied_filter.status_code == 403
    assert denied_create.status_code == 403
    assert allowed_create.status_code == 201

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='books-b-preparer',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={'books-b'},
    )
    cross_scope_snapshot_create = await client.post(
        '/api/v1/tasks',
        json={
            'task_type': 'generation',
            'scenario_id': str(assigned_snapshot.scenario_id),
            'scenario_snapshot_version': assigned_snapshot.snapshot_version,
            'graph_scope': 'books-b',
        },
    )
    assert cross_scope_snapshot_create.status_code == 404


@pytest.mark.asyncio
async def test_task_status_is_not_publicly_writable(client, repository):
    template = repository.create_template(ScenarioTemplateCreate(name='Status ownership'))
    published = publish_template(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id,
            template_version=published.version,
            graph_scope='books-a',
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='books-a',
        )
    )
    forged_payload = {'status': 'completed', 'progress': 100, 'error': 'forged by preparer'}

    admin_forged = await client.patch(f'/api/v1/tasks/{task.task_id}', json=forged_payload)
    missing_task_forged = await client.patch(f'/api/v1/tasks/{uuid4()}', json=forged_payload)
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='scoped-preparer',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={'books-a'},
        corpus_ids={'corpus-a'},
    )
    scoped_forged = await client.patch(
        f'/api/v1/tasks/{task.task_id}',
        json={'status': 'failed', 'progress': 5, 'error': 'x' * 4000},
    )
    readable = await client.get(f'/api/v1/tasks/{task.task_id}')
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='other-scope-preparer',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={'books-b'},
        corpus_ids={'corpus-a'},
    )
    cross_scope_read = await client.get(f'/api/v1/tasks/{task.task_id}')
    cross_scope_forged = await client.patch(f'/api/v1/tasks/{task.task_id}', json=forged_payload)
    task_operations = app.openapi()['paths']['/api/v1/tasks/{task_id}']

    assert admin_forged.status_code == 405
    assert missing_task_forged.status_code == 405
    assert scoped_forged.status_code == 405
    assert cross_scope_forged.status_code == 405
    assert set(task_operations) == {'get'}
    stored = repository.get_task(task.task_id)
    assert stored is not None
    assert (stored.status, stored.progress, stored.error) == (TaskStatus.QUEUED, 0, None)
    assert readable.status_code == 200
    assert readable.json()['status'] == 'queued'
    assert cross_scope_read.status_code == 403


@pytest.mark.asyncio
async def test_job_cancel_remains_the_task_status_owner_after_patch_removal(tmp_path):
    database_path = str(tmp_path / 'task-status-ownership.db')
    repository = BusinessRepository(database_path)
    queue = SQLiteJobQueue(database_path)
    document_store = DocumentStore(database_path, str(tmp_path / 'documents'))
    overrides = {
        get_business_repository: lambda: repository,
        get_business_principal: lambda: BusinessPrincipal(
            subject='scoped-preparer',
            roles={BusinessRole.DATA_PREPARER},
            graph_scopes={'books-a'},
            corpus_ids={'corpus-a'},
        ),
        get_job_queue: lambda: queue,
        _get_document_store: lambda: document_store,
    }
    app.dependency_overrides.update(overrides)
    try:
        template = repository.create_template(ScenarioTemplateCreate(name='Queue ownership'))
        published = publish_template(repository, template)
        snapshot = repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=published.template_id,
                template_version=published.version,
                graph_scope='books-a',
            )
        )
        task = repository.create_task(
            TaskCreate(
                task_type='generation',
                scenario_id=snapshot.scenario_id,
                scenario_snapshot_version=snapshot.snapshot_version,
                graph_scope='books-a',
                idempotency_key='queue-owned-task',
            )
        )
        job = queue.enqueue(
            'dataset_generation',
            {
                'task_id': str(task.task_id),
                'graph_scope': 'books-a',
                'corpus_ids': ['corpus-a'],
            },
        )

        async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as client:
            cancelled = await client.post(f'/api/v1/jobs/{job.job_id}/cancel')
            forged = await client.patch(
                f'/api/v1/tasks/{task.task_id}',
                json={'status': 'completed', 'progress': 100},
            )
            readable = await client.get(f'/api/v1/tasks/{task.task_id}')

        stored = repository.get_task(task.task_id)
        assert cancelled.status_code == 200
        assert cancelled.json()['status'] == 'cancelled'
        assert forged.status_code == 405
        assert stored is not None
        assert stored.status is TaskStatus.CANCELLED
        assert stored.progress == 0
        assert stored.error == 'Cancelled by user'
        assert readable.status_code == 200
        assert readable.json()['status'] == 'cancelled'
    finally:
        for dependency in overrides:
            app.dependency_overrides.pop(dependency, None)
        document_store.close()
        queue.close()
        repository.close()


@pytest.mark.asyncio
async def test_scenario_snapshot_api_reports_explicit_instantiation_availability(client):
    created = await client.post(
        '/api/v1/scenarios/templates',
        json={'name': 'Availability flag', 'description': 'Base'},
    )
    template_id = created.json()['template_id']
    assert (await publish_template_api(client, template_id)).status_code == 200

    response = await client.post(
        '/api/v1/scenarios/instances',
        json={
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'public-books',
            'overrides': {'description': 'Instance copy'},
        },
    )
    assert response.status_code == 201
    body = response.json()
    assert body['has_instantiation'] is True
    assert 'has_instantiation' not in body['data']

    snapshot = await client.get(f'/api/v1/scenarios/instances/{body["scenario_id"]}/snapshots/1')
    assert snapshot.status_code == 200
    assert snapshot.json() == body

    instantiation = await client.get(
        f'/api/v1/scenarios/instances/{body["scenario_id"]}/snapshots/1/instantiation'
    )
    assert instantiation.status_code == 200
    assert instantiation.json()['snapshot']['has_instantiation'] is True


@pytest.mark.asyncio
async def test_legacy_snapshot_missing_instantiation_metadata_reports_unavailable(
    client, repository
):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Legacy availability', description='Template copy')
    )
    publish_template(repository, template)
    source = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
            input_parameters={'round': 1},
            overrides={'description': 'Legacy instance copy'},
        )
    )
    source_row = repository._connection.execute(
        'SELECT template_id, template_version, graph_scope, payload, created_at, '
        'input_parameters, overrides, instantiation_diff '
        'FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
        (str(source.scenario_id), source.snapshot_version),
    ).fetchone()
    original_payload = source_row['payload']
    legacy_ids: list[tuple[UUID, str]] = []
    for missing_column in ('input_parameters', 'overrides', 'instantiation_diff'):
        legacy_id = uuid4()
        values = {
            'input_parameters': source_row['input_parameters'],
            'overrides': source_row['overrides'],
            'instantiation_diff': source_row['instantiation_diff'],
        }
        values[missing_column] = None
        repository._connection.execute(
            'INSERT INTO scenario_snapshots '
            '(scenario_id, snapshot_version, template_id, template_version, graph_scope, '
            'payload, input_parameters, overrides, instantiation_diff, created_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                str(legacy_id),
                1,
                source_row['template_id'],
                source_row['template_version'],
                source_row['graph_scope'],
                original_payload,
                values['input_parameters'],
                values['overrides'],
                values['instantiation_diff'],
                source_row['created_at'],
            ),
        )
        legacy_ids.append((legacy_id, missing_column))
    repository._connection.commit()

    for legacy_id, missing_column in legacy_ids:
        snapshot = await client.get(f'/api/v1/scenarios/instances/{legacy_id}/snapshots/1')
        assert snapshot.status_code == 200, missing_column
        body = snapshot.json()
        assert body['has_instantiation'] is False, missing_column
        assert body['data'] == json.loads(original_payload)
        assert 'has_instantiation' not in body['data']
        assert repository.get_instance(legacy_id, 1) is None
        missing_instance = await client.get(
            f'/api/v1/scenarios/instances/{legacy_id}/snapshots/1/instantiation'
        )
        assert missing_instance.status_code == 404
        assert missing_instance.json()['detail'] == 'scenario instance not found'

    persisted_payload = repository._connection.execute(
        'SELECT payload FROM scenario_snapshots WHERE scenario_id = ? AND snapshot_version = ?',
        (str(source.scenario_id), source.snapshot_version),
    ).fetchone()['payload']
    assert persisted_payload == original_payload
    assert (
        await client.get(f'/api/v1/scenarios/instances/{uuid4()}/snapshots/1')
    ).status_code == 404
