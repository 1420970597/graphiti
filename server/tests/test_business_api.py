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
from graph_service.business.repository import BusinessRepository, IdempotencyConflictError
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
            ScenarioInstanceCreate(template_id=template.template_id, template_version=1)
        )

    published = repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id,
            template_version=published.version,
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
                overrides={'simulated': False},
            )
        )


def test_task_creation_is_idempotent_and_terminal_status_is_final(repository):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Training scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(template_id=template.template_id, template_version=1)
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


def test_scenario_template_and_snapshot_survive_repository_restart(tmp_path):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    template = repository.create_template(
        ScenarioTemplateCreate(name='Persistent scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(template_id=template.template_id, template_version=1)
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
    finally:
        reopened_repository.close()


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
        json={'template_id': template_id, 'template_version': 1},
    )

    assert unmarked.status_code == 422
    assert created.status_code == 201
    assert unpublished.status_code == 422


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
async def test_task_api_freezes_scenario_reference(client):
    created = await client.post(
        '/api/v1/scenarios/templates', json={'name': 'Draft', 'simulated': True}
    )
    template_id = created.json()['template_id']
    await client.post(f'/api/v1/scenarios/templates/{template_id}/versions/1/publish')
    snapshot_response = await client.post(
        '/api/v1/scenarios/instances',
        json={'template_id': template_id, 'template_version': 1},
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

    assert task_response.status_code == 201
    assert task_response.json()['status'] == TaskStatus.QUEUED.value
    assert task_response.json()['scenario_snapshot_version'] == 1
    assert conflicting_response.status_code == 409


@pytest.mark.asyncio
async def test_task_api_enforces_assigned_graph_scopes(client, repository):
    template = repository.create_template(
        ScenarioTemplateCreate(name='Scoped scenario', simulated=True)
    )
    repository.set_template_status(template.template_id, 1, TemplateStatus.PUBLISHED)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(template_id=template.template_id, template_version=1)
    )
    assigned_task = repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='books-a',
        )
    )
    restricted_task = repository.create_task(
        TaskCreate(
            task_type='generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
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
            'scenario_id': str(snapshot.scenario_id),
            'scenario_snapshot_version': snapshot.snapshot_version,
            'graph_scope': 'books-b',
        },
    )
    allowed_create = await client.post(
        '/api/v1/tasks',
        json={
            'task_type': 'generation',
            'scenario_id': str(snapshot.scenario_id),
            'scenario_snapshot_version': snapshot.snapshot_version,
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
