import sqlite3
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.models import (
    ScenarioInstanceCreate,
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


def test_scenario_requires_explicit_simulated_marker():
    with pytest.raises(ValueError):
        ScenarioTemplateCreate(name='Real data', simulated=False)
    with pytest.raises(ValueError):
        ScenarioTemplateCreate.model_validate({'name': 'Unmarked data'})


def test_template_versions_and_snapshots_are_immutable(repository):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Training scenario', initial_situation={'area': 'north'}, simulated=True
        )
    )
    with pytest.raises(ValueError, match='published'):
        repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=1,
                graph_scope='public-books',
            )
        )

    published = repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id,
            template_version=published.version,
            graph_scope='public-books',
            overrides={'initial_situation': {'area': 'west'}},
        )
    )
    assert snapshot.simulated is True
    persisted_snapshot = repository.get_snapshot(snapshot.scenario_id, snapshot.snapshot_version)
    assert persisted_snapshot is not None
    assert persisted_snapshot.simulated is True
    next_version = repository.create_template_version(
        template.template_id,
        ScenarioTemplateCreate(
            name='Updated scenario', initial_situation={'area': 'south'}, simulated=True
        ),
    )

    assert next_version.version == 2
    assert repository.get_template(template.template_id, 1).initial_situation == {'area': 'north'}
    assert repository.get_snapshot(snapshot.scenario_id, snapshot.snapshot_version).data[
        'initial_situation'
    ] == {'area': 'west'}


def test_inactive_template_stops_new_instances_but_preserves_existing_snapshot(repository):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Replayable scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='public-books',
            overrides={'initial_situation': {'phase': 'simulated-phase-1'}},
        )
    )

    repository.set_template_status(template.template_id, 1, TemplateStatus.INACTIVE)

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
    template = first_repository.create_template(
        ScenarioTemplateCreate(name='Concurrent scenario', simulated=True)
    )
    second_repository = BusinessRepository(database_path)

    def create_version(repository, name):
        return repository.create_template_version(
            template.template_id,
            ScenarioTemplateCreate(name=name, simulated=True),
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


def test_snapshot_rejects_overriding_simulation_metadata(repository):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Training scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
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
    template = repository.create_template(
        ScenarioTemplateCreate(name='Training scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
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
    with pytest.raises(IdempotencyConflictError, match='different task input'):
        repository.create_task(request.model_copy(update={'task_type': 'different'}))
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
    template = repository.create_template(
        ScenarioTemplateCreate(name='Persistent scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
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


def test_legacy_snapshot_scope_migration_backfills_only_unique_task_scope(tmp_path):
    database_path = tmp_path / 'legacy-business.db'
    repository = BusinessRepository(str(database_path))
    template = repository.create_template(
        ScenarioTemplateCreate(name='Legacy migration', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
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
            'INSERT INTO dataset_tasks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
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
async def test_scenario_api_rejects_unmarked_and_unpublished_data(client):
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

    assert unmarked.status_code == 422
    assert created.status_code == 201
    assert unpublished.status_code == 422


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

    assert invalid_time.status_code == 422
    assert 'start time must not be after end time' in invalid_time.text
    assert invalid_force.status_code == 422
    assert 'non-negative number' in invalid_force.text
    assert duplicate_force.status_code == 422
    assert 'duplicate force id' in duplicate_force.text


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
    published = await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/1/publish')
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
    draft = repository.create_template(ScenarioTemplateCreate(name='Private draft', simulated=True))
    published = repository.create_template(
        ScenarioTemplateCreate(name='Shared published', simulated=True)
    )
    repository.set_template_status(published.template_id, 1, TemplateStatus.PUBLISHED)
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
    template = repository.create_template(
        ScenarioTemplateCreate(name='Published template', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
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
async def test_reviewer_cannot_enumerate_or_read_scenario_resources(client, repository):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Published template', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='books-a'
        )
    )
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='reviewer',
        roles={BusinessRole.REVIEWER},
        graph_scopes={'books-a'},
    )

    listed = await client.get('/api/v1/scenarios/templates')
    detailed = await client.get(f'/api/v1/scenarios/templates/{template.template_id}')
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

    assert listed.status_code == 403
    assert detailed.status_code == 403
    assert snapshot_read.status_code == 403
    assert instantiated.status_code == 403


@pytest.mark.asyncio
async def test_task_api_freezes_scenario_reference(client):
    created = await client.post(
        '/api/v1/scenarios/templates', json={'name': 'Draft', 'simulated': True}
    )
    template_id = created.json()['template_id']
    await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/1/publish')
    snapshot_response = await client.post(
        '/api/v1/scenarios/instances',
        json={'template_id': template_id, 'template_version': 1, 'graph_scope': 'corpus-1'},
    )
    snapshot = snapshot_response.json()
    task_payload = {
        'task_type': 'question_generation',
        'scenario_id': snapshot['scenario_id'],
        'scenario_snapshot_version': snapshot['snapshot_version'],
        'graph_scope': 'corpus-1',
        'idempotency_key': str(uuid4()),
    }
    task_response = await client.post('/api/v1/tasks', json=task_payload)
    conflicting_response = await client.post(
        '/api/v1/tasks', json={**task_payload, 'task_type': 'answer_generation'}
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
    template = repository.create_template(
        ScenarioTemplateCreate(name='Legacy unscoped snapshot', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id, template_version=1, graph_scope='books-a'
        )
    )
    repository._connection.execute(
        'UPDATE scenario_snapshots SET graph_scope = NULL WHERE scenario_id = ?',
        (str(snapshot.scenario_id),),
    )
    repository._connection.commit()
    snapshot_url = f'/api/v1/scenarios/instances/{snapshot.scenario_id}/snapshots/1'
    task_payload = {
        'task_type': 'generation',
        'scenario_id': str(snapshot.scenario_id),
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
    template = repository.create_template(
        ScenarioTemplateCreate(name='Scoped scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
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
