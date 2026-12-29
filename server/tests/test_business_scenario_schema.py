from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter, ValidationError

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.models import (
    BoundedScenarioTemplateCreate,
    ScenarioInstanceCreate,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.request_limits import (
    BUSINESS_REQUEST_LIMIT_ERROR_TYPE,
    MAX_SCENARIO_FORCE_COUNT,
    MAX_SCENARIO_JSON_BYTES,
    MAX_SCENARIO_STAGE_COUNT,
    MAX_SCENARIO_UNIT_COUNT,
)
from graph_service.business.router import get_business_repository
from graph_service.business.scenario_schema import _validate_parent_links
from graph_service.business_app import app


@pytest.fixture
def repository() -> Iterator[BusinessRepository]:
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='schema-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    app.dependency_overrides.pop(get_business_repository, None)
    app.dependency_overrides.pop(get_business_principal, None)


def _publish(repository: BusinessRepository, template: ScenarioTemplate) -> ScenarioTemplate:
    repository.submit_template_for_review(
        template.template_id, template.version, actor='synthetic-admin'
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='synthetic-reviewer',
    )
    return repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='synthetic-admin',
    )


def _full_valid_payload() -> dict[str, Any]:
    return {
        'schema_version': 'scenario.template.v1',
        'name': 'Synthetic joint exercise',
        'description': 'Structured scenario used for schema validation tests.',
        'initial_situation': {
            'start_time': '2031-05-01T08:00:00Z',
            'end_time': '2031-05-03T18:00:00Z',
            'force_ids': ['blue', 'red'],
            'active_force_ids': ['blue'],
            'unit_ids': ['u-1', 'u-2', 'u-3'],
            'active_unit_ids': ['u-1'],
            'opposing_force_ids': ['red'],
            'unit_system': 'metric',
            'weather': {'summary': 'clear', 'visibility_km': 12},
            'extension_situation': {'keep': True},
        },
        'forces': [
            {
                'id': 'blue',
                'name': 'Blue force',
                'count': 2,
                'min_count': 1,
                'max_count': 3,
                'strength': 5,
                'min_strength': 1,
                'max_strength': 10,
                'unit': 'km',
                'unit_system': 'metric',
                'version': 'v1',
                'source': 'Synthetic order of battle',
                'source_reference': 'synthetic-source-blue',
                'extension_force': {'retained': True},
                'units': [
                    {
                        'unit_id': 'u-1',
                        'name': 'Reconnaissance element',
                        'quantity': 1,
                        'unit': 'km',
                        'extension_unit': 'kept',
                    },
                    {
                        'id': 'u-2',
                        'name': 'Support element',
                        'count': 2,
                        'parent_id': 'u-1',
                    },
                ],
                'unit_ids': ['u-1', 'u-2'],
                'active_unit_ids': ['u-1'],
            },
            {
                'force_id': 'red',
                'name': 'Red force',
                'parent_force_id': 'blue',
                'units': [
                    {
                        'id': 'u-3',
                        'name': 'Opposing element',
                        'parent_force_id': 'blue',
                    }
                ],
            },
        ],
        'objectives': ['Hold the northern corridor'],
        'constraints': ['Avoid civilian infrastructure damage'],
        'stages': [
            {
                'id': 's1',
                'name': 'Prepare',
                'order': 0,
                'start_time': '2031-05-01T08:00:00Z',
                'end_time': '2031-05-01T18:00:00Z',
                'force_ids': ['blue'],
                'active_force_ids': ['blue'],
                'unit_ids': ['u-1'],
                'active_unit_ids': ['u-1'],
                'description': 'Preparation phase',
                'source': {'reference': 'synthetic-plan-1'},
            },
            {
                'stage_id': 's2',
                'title': 'Execute',
                'sequence': 1,
                'start_time': '2031-05-02T08:00:00Z',
                'end_time': '2031-05-03T18:00:00Z',
                'force_ids': ['red'],
                'unit_ids': ['u-3'],
                'previous_stage_id': 's1',
                'depends_on': ['s1'],
            },
        ],
        'parameters': {'visibility': 'clear', 'extension_parameter': {'kept': True}},
        'units': {
            'distance': {
                'symbol': 'km',
                'name': 'kilometre',
                'system': 'metric',
                'dimension': 'length',
                'scale': 1000,
            },
            'speed': 'km/h',
        },
        'unit_system': 'metric',
        'source': {
            'reference': 'Synthetic exercise order',
            'title': 'Synthetic scenario source',
            'version': 1,
            'start_time': '2031-05-01T08:00:00Z',
            'end_time': '2031-05-03T18:00:00Z',
            'applicable_scenarios': ['training'],
            'field_descriptions': {
                'initial_situation.weather.visibility_km': {
                    'description': 'Visibility distance',
                    'unit': 'km',
                },
                'objectives': 'Declared training objectives',
            },
        },
        'source_reference': 'Synthetic reference text',
    }


def _assert_invalid(fragment: str, **values: Any) -> None:
    values.setdefault('name', 'Synthetic scenario')
    with pytest.raises(ValidationError) as error:
        ScenarioTemplateCreate.model_validate(values)
    assert fragment in str(error.value)


def test_scenario_schema_exposes_documented_domain_fields() -> None:
    properties = ScenarioTemplateCreate.model_json_schema()['properties']
    for field_name in (
        'schema_version',
        'name',
        'description',
        'scenario_type',
        'initial_situation',
        'forces',
        'objectives',
        'constraints',
        'stages',
        'parameters',
        'units',
        'unit_system',
        'source',
        'source_reference',
    ):
        assert field_name in properties
    assert 'simulated' not in properties

    template = ScenarioTemplateCreate.model_validate(_full_valid_payload())
    dumped = template.model_dump()
    assert dumped['schema_version'] == 'scenario.template.v1'
    assert dumped['stages'][1]['title'] == 'Execute'
    assert dumped['units']['distance']['symbol'] == 'km'
    assert dumped['unit_system'] == 'metric'
    assert dumped['source']['field_descriptions']['objectives']
    assert dumped['forces'][0]['extension_force'] == {'retained': True}
    assert dumped['forces'][0]['units'][0]['extension_unit'] == 'kept'
    assert dumped['stages'][0]['active_force_ids'] == ['blue']
    assert dumped['stages'][0]['active_unit_ids'] == ['u-1']


def test_full_scenario_schema_round_trips_through_immutable_snapshot(
    repository: BusinessRepository,
) -> None:
    template = repository.create_template(
        ScenarioTemplateCreate.model_validate(_full_valid_payload())
    )
    published = _publish(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id,
            template_version=published.version,
            graph_scope='synthetic-scope',
        )
    )

    assert snapshot.data['schema_version'] == 'scenario.template.v1'
    assert snapshot.data['stages'] == _full_valid_payload()['stages']
    assert snapshot.data['units'] == _full_valid_payload()['units']
    assert snapshot.data['source'] == _full_valid_payload()['source']

    changed = _full_valid_payload()
    changed['stages'] = [changed['stages'][0]]
    next_version = repository.create_template_version(
        template.template_id,
        ScenarioTemplateCreate.model_validate(changed),
        expected_version=1,
    )
    stored_v1 = repository.get_template(template.template_id, 1)
    replayed = repository.get_snapshot(snapshot.scenario_id, snapshot.snapshot_version)
    assert next_version.version == 2
    assert stored_v1 is not None
    assert stored_v1.stages == _full_valid_payload()['stages']
    assert replayed is not None
    assert replayed.data == snapshot.data


def test_legacy_templates_without_new_schema_fields_remain_readable_and_snapshottable(
    repository: BusinessRepository,
) -> None:
    template = repository.create_template(ScenarioTemplateCreate(name='Legacy template'))
    published = _publish(repository, template)
    legacy_payload = {
        'name': 'Legacy template',
        'description': '',
        'initial_situation': {},
        'forces': [],
        'objectives': [],
        'constraints': [],
        'parameters': {},
        'source_reference': '',
    }
    repository._connection.execute(
        'UPDATE scenario_templates SET payload = ? WHERE template_id = ? AND version = 1',
        (json.dumps(legacy_payload), str(template.template_id)),
    )
    repository._connection.commit()

    persisted = repository.get_template(template.template_id, 1)
    assert persisted is not None
    assert persisted.schema_version == 'scenario.template.v1'
    assert persisted.stages == []
    assert persisted.units == {}
    assert persisted.source == {}
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=published.template_id,
            template_version=published.version,
            graph_scope='synthetic-scope',
        )
    )
    assert snapshot.data['stages'] == []
    assert snapshot.data['schema_version'] == 'scenario.template.v1'


def test_legacy_invalid_new_schema_field_is_readable_but_blocks_snapshot(
    repository: BusinessRepository,
) -> None:
    template = repository.create_template(ScenarioTemplateCreate(name='Legacy invalid stage'))
    published = _publish(repository, template)
    payload = {
        'name': 'Legacy invalid stage',
        'stages': [
            {
                'id': 's1',
                'name': 'Invalid',
                'start_time': '2031-05-02T00:00:00Z',
                'end_time': '2031-05-01T00:00:00Z',
            }
        ],
    }
    repository._connection.execute(
        'UPDATE scenario_templates SET payload = ? WHERE template_id = ? AND version = 1',
        (json.dumps(payload), str(template.template_id)),
    )
    repository._connection.commit()

    assert repository.get_template(template.template_id, 1).stages[0]['id'] == 's1'
    with pytest.raises(ValueError, match='start_time is after end_time'):
        repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=published.template_id,
                template_version=published.version,
                graph_scope='synthetic-scope',
            )
        )


@pytest.mark.parametrize(
    ('fragment', 'values'),
    [
        ('name must contain non-empty text', {'name': '   '}),
        ('schema_version must be scenario.template.v1', {'schema_version': 'scenario.template.v2'}),
        (
            'stages[0] must include a non-empty id or stage_id',
            {'stages': [{'name': 'Prepare'}]},
        ),
        (
            'stages[0] must include a non-empty name, title or label',
            {'stages': [{'id': 's1'}]},
        ),
        (
            'stages[0].name must be a non-empty string',
            {'stages': [{'id': 's1', 'name': 7}]},
        ),
        (
            'stages[0] must include a non-negative order',
            {'stages': [{'id': 's1', 'name': 'A'}]},
        ),
        (
            'duplicate stage id: s1',
            {
                'stages': [
                    {'id': 's1', 'name': 'A', 'order': 0},
                    {'stage_id': 's1', 'title': 'B', 'order': 1},
                ]
            },
        ),
        (
            'stages[0].order must be a non-negative integer',
            {'stages': [{'id': 's1', 'name': 'A', 'order': True}]},
        ),
        (
            'stages[0] order aliases must match',
            {'stages': [{'id': 's1', 'name': 'A', 'order': 0, 'sequence': 1}]},
        ),
        (
            'duplicate stage order: 0',
            {
                'stages': [
                    {'id': 's1', 'name': 'A', 'order': 0},
                    {'id': 's2', 'name': 'B', 'order': 0},
                ]
            },
        ),
        (
            'stages[0].force_ids references unknown force ids: missing',
            {
                'forces': [],
                'stages': [{'id': 's1', 'name': 'A', 'order': 0, 'force_ids': ['missing']}],
            },
        ),
        (
            'stages[0].active_force_ids references unknown force ids: missing',
            {
                'forces': [],
                'stages': [{'id': 's1', 'name': 'A', 'order': 0, 'active_force_ids': ['missing']}],
            },
        ),
        (
            'stages[0].unit_ids references unknown unit ids: missing',
            {
                'forces': [],
                'stages': [{'id': 's1', 'name': 'A', 'order': 0, 'unit_ids': ['missing']}],
            },
        ),
        (
            'stages[0].active_unit_ids references unknown unit ids: missing',
            {
                'forces': [],
                'stages': [{'id': 's1', 'name': 'A', 'order': 0, 'active_unit_ids': ['missing']}],
            },
        ),
        (
            'stages[0].active_force_ids must be a subset of stages[0].force_ids: red',
            {
                'forces': [{'id': 'blue'}, {'id': 'red'}],
                'stages': [
                    {
                        'id': 's1',
                        'name': 'A',
                        'order': 0,
                        'force_ids': ['blue'],
                        'active_force_ids': ['red'],
                    }
                ],
            },
        ),
        (
            'stages[0].active_unit_ids must be a subset of stages[0].unit_ids: u-2',
            {
                'forces': [{'id': 'blue', 'units': [{'id': 'u-1'}, {'id': 'u-2'}]}],
                'stages': [
                    {
                        'id': 's1',
                        'name': 'A',
                        'order': 0,
                        'unit_ids': ['u-1'],
                        'active_unit_ids': ['u-2'],
                    }
                ],
            },
        ),
        (
            'stages[0].previous_stage_id references unknown stage id: missing',
            {
                'stages': [
                    {'id': 's1', 'name': 'A', 'order': 0, 'previous_stage_id': 'missing'}
                ]
            },
        ),
        (
            'stages[0].depends_on must not reference itself: s1',
            {'stages': [{'id': 's1', 'name': 'A', 'order': 0, 'depends_on': ['s1']}]},
        ),
        (
            'start time must not be before initial_situation start time',
            {
                'initial_situation': {
                    'start_time': '2031-05-02T00:00:00Z',
                    'end_time': '2031-05-03T00:00:00Z',
                },
                'stages': [
                    {
                        'id': 's1',
                        'name': 'A',
                        'order': 0,
                        'start_time': '2031-05-01T00:00:00Z',
                        'end_time': '2031-05-01T12:00:00Z',
                    }
                ],
            },
        ),
        (
            'end time must not be after initial_situation end time',
            {
                'initial_situation': {
                    'start_time': '2031-05-02T00:00:00Z',
                    'end_time': '2031-05-03T00:00:00Z',
                },
                'stages': [
                    {
                        'id': 's1',
                        'name': 'A',
                        'order': 0,
                        'start_time': '2031-05-02T00:00:00Z',
                        'end_time': '2031-05-04T00:00:00Z',
                    }
                ],
            },
        ),
        (
            'stage order conflicts with start times',
            {
                'stages': [
                    {
                        'id': 's1',
                        'name': 'A',
                        'order': 0,
                        'start_time': '2031-05-03T00:00:00Z',
                    },
                    {
                        'id': 's2',
                        'name': 'B',
                        'order': 1,
                        'start_time': '2031-05-02T00:00:00Z',
                    },
                ]
            },
        ),
    ],
)
def test_stage_required_fields_types_references_and_cross_field_checks(
    fragment: str, values: dict[str, Any]
) -> None:
    _assert_invalid(fragment, **values)


@pytest.mark.parametrize(
    ('fragment', 'values'),
    [
        (
            'units.distance must be a non-empty string',
            {'units': {'distance': '  '}},
        ),
        (
            'units.distance must be a unit symbol string or an object',
            {'units': {'distance': ['km']}},
        ),
        (
            'units.distance must include a non-empty symbol, name, label, id or unit',
            {'units': {'distance': {'description': 'Distance'}}},
        ),
        (
            'units.distance.scale must be a positive number',
            {'units': {'distance': {'symbol': 'km', 'scale': 0}}},
        ),
        (
            'units unit system must match unit_system: imperial',
            {'unit_system': 'metric', 'units': {'system': 'imperial', 'distance': 'mi'}},
        ),
        (
            'units definitions must use a single unit system',
            {
                'units': {
                    'distance': {'symbol': 'km', 'system': 'metric'},
                    'range': {'symbol': 'mi', 'system': 'imperial'},
                }
            },
        ),
        (
            'forces[0].unit references unknown unit: miles',
            {'units': {'distance': 'km'}, 'forces': [{'id': 'blue', 'unit': 'miles'}]},
        ),
        (
            'forces[0].unit_system must match metric',
            {'unit_system': 'metric', 'forces': [{'id': 'blue', 'unit_system': 'imperial'}]},
        ),
        (
            'parameters.unit references unknown unit: miles',
            {'units': {'distance': 'km'}, 'parameters': {'unit': 'miles'}},
        ),
    ],
)
def test_unit_system_and_measurement_reference_validation(
    fragment: str, values: dict[str, Any]
) -> None:
    _assert_invalid(fragment, **values)


@pytest.mark.parametrize(
    ('fragment', 'values'),
    [
        (
            'forces[0].name must be a non-empty string',
            {'forces': [{'id': 'blue', 'name': 7}]},
        ),
        (
            'forces[0].id aliases must match',
            {'forces': [{'id': 'blue', 'force_id': 'red'}]},
        ),
        (
            'forces[0].count minimum must not exceed maximum',
            {'forces': [{'id': 'blue', 'min_count': 5, 'max_count': 3}]},
        ),
        (
            'forces[0].count is below its minimum',
            {'forces': [{'id': 'blue', 'count': 2, 'min_count': 3}]},
        ),
        (
            'forces[0].count is above its maximum',
            {'forces': [{'id': 'blue', 'count': 5, 'max_count': 3}]},
        ),
        (
            'forces[0].strength bounds require a numeric value',
            {'forces': [{'id': 'blue', 'strength': 'high', 'max_strength': 5}]},
        ),
        (
            'forces[0].min_count must be a non-negative number',
            {'forces': [{'id': 'blue', 'min_count': -1}]},
        ),
        (
            'forces[0].parent_force_id references unknown force id: missing',
            {'forces': [{'id': 'blue', 'parent_force_id': 'missing'}]},
        ),
        (
            'force hierarchy contains a cycle',
            {
                'forces': [
                    {'id': 'blue', 'parent_force_id': 'red'},
                    {'id': 'red', 'parent_force_id': 'blue'},
                ]
            },
        ),
        (
            'forces[0].units[0].parent_unit_id references unknown unit id: missing',
            {
                'forces': [
                    {'id': 'blue', 'units': [{'id': 'u-1', 'parent_unit_id': 'missing'}]}
                ]
            },
        ),
        (
            'forces[0].units hierarchy contains a cycle',
            {
                'forces': [
                    {
                        'id': 'blue',
                        'units': [
                            {'id': 'u-1', 'parent_unit_id': 'u-2'},
                            {'id': 'u-2', 'parent_unit_id': 'u-1'},
                        ],
                    }
                ]
            },
        ),
        (
            'forces[0].units[0].parent_force_id references unknown force id: missing',
            {
                'forces': [
                    {
                        'id': 'blue',
                        'units': [{'id': 'u-1', 'parent_force_id': 'missing'}],
                    }
                ]
            },
        ),
        (
            'forces[0].version must be non-empty text or a non-negative integer',
            {'forces': [{'id': 'blue', 'version': -1}]},
        ),
        (
            'forces[0].source must be non-empty text or an object',
            {'forces': [{'id': 'blue', 'source': 7}]},
        ),
        (
            'forces[0].source_reference must be a non-empty string',
            {'forces': [{'id': 'blue', 'source_reference': '  '}]},
        ),
        (
            'initial_situation.active_force_ids must be a subset of initial_situation.force_ids',
            {
                'initial_situation': {
                    'force_ids': ['blue'],
                    'active_force_ids': ['red'],
                },
                'forces': [{'id': 'blue'}, {'id': 'red'}],
            },
        ),
        (
            'initial_situation.opposing_force_ids references unknown force ids: missing',
            {'initial_situation': {'opposing_force_ids': ['missing']}},
        ),
        (
            'initial_situation.active_unit_ids references unknown unit ids: missing',
            {'initial_situation': {'active_unit_ids': ['missing']}},
        ),
        (
            'initial_situation.active_unit_ids must be a subset of initial_situation.unit_ids',
            {
                'initial_situation': {
                    'unit_ids': ['u-1'],
                    'active_unit_ids': ['u-2'],
                },
                'forces': [
                    {
                        'id': 'blue',
                        'units': [{'id': 'u-1'}, {'id': 'u-2'}],
                    }
                ],
            },
        ),
        (
            'forces[0].active_unit_ids must be a subset of forces[0].unit_ids',
            {
                'forces': [
                    {
                        'id': 'blue',
                        'units': [{'id': 'u-1'}, {'id': 'u-2'}],
                        'unit_ids': ['u-1'],
                        'active_unit_ids': ['u-2'],
                    }
                ]
            },
        ),
    ],
)
def test_force_unit_constraint_and_reference_validation(
    fragment: str, values: dict[str, Any]
) -> None:
    _assert_invalid(fragment, **values)


@pytest.mark.parametrize(
    ('fragment', 'values'),
    [
        (
            'source start time must not be after end time',
            {
                'source': {
                    'start_time': '2031-05-02T00:00:00Z',
                    'end_time': '2031-05-01T00:00:00Z',
                }
            },
        ),
        (
            'parameters.time_range start time must not be after end time',
            {
                'parameters': {
                    'time_range': {
                        'start_time': '2031-05-02T00:00:00Z',
                        'end_time': '2031-05-01T00:00:00Z',
                    }
                }
            },
        ),
        (
            'source.applicable_scenarios must be an array of non-empty strings',
            {'source': {'applicable_scenarios': 'training'}},
        ),
        (
            'source.field_descriptions.weather must include a non-empty description or unit',
            {'source': {'field_descriptions': {'weather': {}}}},
        ),
        (
            'source.field_descriptions.weather must be a non-empty string',
            {'source': {'field_descriptions': {'weather': '  '}}},
        ),
        (
            'source.unit references unknown unit: miles',
            {'units': {'distance': 'km'}, 'source': {'unit': 'miles'}},
        ),
        (
            'initial_situation.unit_system must match metric',
            {'unit_system': 'metric', 'initial_situation': {'unit_system': 'imperial'}},
        ),
    ],
)
def test_source_provenance_and_measurement_validation(
    fragment: str, values: dict[str, Any]
) -> None:
    _assert_invalid(fragment, **values)


def test_scenario_schema_request_bounds_cover_stages_units_and_source() -> None:
    adapter = TypeAdapter(BoundedScenarioTemplateCreate)
    valid_stages = [
        {'id': f's{index}', 'name': f'Stage {index}', 'order': index}
        for index in range(MAX_SCENARIO_STAGE_COUNT)
    ]
    adapter.validate_python({'name': 'Bounded stages', 'stages': valid_stages})
    with pytest.raises(ValidationError, match='stages must contain at most'):
        adapter.validate_python(
            {
                'name': 'Too many stages',
                'stages': valid_stages + [{'id': 's-extra', 'name': 'Extra', 'order': 100}],
            }
        )
    with pytest.raises(ValidationError, match='stages\\[0\\] must serialize to at most'):
        adapter.validate_python(
            {
                'name': 'Large stage',
                'stages': [
                    {
                        'id': 's1',
                        'name': 'Large',
                        'extension': 'x' * MAX_SCENARIO_JSON_BYTES,
                    }
                ],
            }
        )
    with pytest.raises(ValidationError, match='units must serialize to at most'):
        adapter.validate_python({'name': 'Large units', 'units': {'text': 'x' * 300_000}})
    with pytest.raises(ValidationError, match='source must serialize to at most'):
        adapter.validate_python({'name': 'Large source', 'source': {'text': 'x' * 300_000}})


@pytest.mark.asyncio
async def test_scenario_schema_validation_api_reports_422_without_persisting(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    before = await client.get('/api/v1/scenarios/templates')
    assert before.status_code == 200
    response = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Invalid API scenario',
            'units': {'distance': 'km'},
            'forces': [{'id': 'blue', 'unit': 'miles'}],
        },
    )

    assert response.status_code == 422
    assert 'forces[0].unit references unknown unit: miles' in response.text
    after = await client.get('/api/v1/scenarios/templates')
    assert after.status_code == 200
    assert after.json() == before.json()


@pytest.mark.asyncio
async def test_scenario_schema_validation_api_validates_versions_and_instances(
    client: AsyncClient,
) -> None:
    created = await client.post('/api/v1/scenarios/templates', json=_full_valid_payload())
    assert created.status_code == 201, created.text
    body = created.json()
    assert body['schema_version'] == 'scenario.template.v1'
    assert body['stages'][1]['stage_id'] == 's2'
    assert body['units']['distance']['symbol'] == 'km'
    assert body['source']['version'] == 1

    template_id = body['template_id']
    base = f'/api/v1/scenarios/templates/{template_id}/versions/1'
    assert (await client.post(f'{base}/submit')).status_code == 200
    assert (await client.post(f'{base}/review', json={'approved': True})).status_code == 200
    assert (await client.post(f'{base}/publish')).status_code == 200

    invalid_version = await client.post(
        f'/api/v1/scenarios/templates/{template_id}/versions',
        params={'expected_version': 1},
        json={'name': 'Broken v2', 'stages': [{'id': 's1'}]},
    )
    assert invalid_version.status_code == 422
    assert 'must include a non-empty name, title or label' in invalid_version.text

    invalid_instance = await client.post(
        f'{base}/instantiate',
        json={
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'synthetic-scope',
            'input_parameters': {
                'start_time': '2031-05-04T00:00:00Z',
                'end_time': '2031-05-03T00:00:00Z',
            },
        },
    )
    assert invalid_instance.status_code == 422
    assert 'start_time is after end_time' in invalid_instance.text

    snapshot = await client.post(
        f'{base}/instantiate',
        json={
            'template_id': template_id,
            'template_version': 1,
            'graph_scope': 'synthetic-scope',
        },
    )
    assert snapshot.status_code == 201, snapshot.text
    snapshot_body = snapshot.json()
    assert snapshot_body['template_id'] == template_id
    assert snapshot_body['snapshot']['data']['stages'] == _full_valid_payload()['stages']
    assert snapshot_body['snapshot']['data']['units'] == _full_valid_payload()['units']
    assert snapshot_body['snapshot']['data']['source'] == _full_valid_payload()['source']


@pytest.mark.asyncio
async def test_scenario_schema_request_limit_api_keeps_bounded_error(
    client: AsyncClient,
) -> None:
    oversized = 'x' * (MAX_SCENARIO_JSON_BYTES + 1)
    response = await client.post(
        '/api/v1/scenarios/templates',
        json={
            'name': 'Oversized stage',
            'stages': [{'id': 's1', 'name': 'Large', 'extension': oversized}],
        },
    )

    assert response.status_code == 422
    error = response.json()['detail'][0]
    assert error['type'] == BUSINESS_REQUEST_LIMIT_ERROR_TYPE
    assert error['loc'] == ['body']
    assert 'stages[0] must serialize to at most' in error['msg']
    assert 'input' not in error
    assert oversized not in response.text


def test_unknown_extension_keys_are_preserved_while_invalid_known_fields_are_rejected() -> None:
    template = ScenarioTemplateCreate.model_validate(
        {
            'name': 'Extensions preserved',
            'initial_situation': {
                'custom': {'nested': [1, True, None]},
                'extension_force_ids': ['not-a-force'],
                'extension_unit_ids': {'not': 'a-list'},
            },
            'forces': [
                {
                    'id': 'blue',
                    'extension_force': {'anything': 'kept'},
                    'extension_unit_ids': ['not-a-unit'],
                }
            ],
            'objectives': ['Keep extension'],
            'constraints': ['Keep extension'],
            'stages': [
                {
                    'id': 's1',
                    'name': 'Stage',
                    'order': 0,
                    'extension_stage': {'kept': True},
                    'custom_force_ids': ['not-a-force'],
                    'custom_unit_ids': {'not': 'a-list'},
                }
            ],
            'parameters': {'custom': 'value'},
            'units': {'custom_quantity': 'custom-unit'},
            'source': {'custom_provenance': {'kept': True}},
        }
    )
    dumped = template.model_dump()
    assert dumped['initial_situation']['custom'] == {'nested': [1, True, None]}
    assert dumped['initial_situation']['extension_force_ids'] == ['not-a-force']
    assert dumped['initial_situation']['extension_unit_ids'] == {'not': 'a-list'}
    assert dumped['forces'][0]['extension_force'] == {'anything': 'kept'}
    assert dumped['forces'][0]['extension_unit_ids'] == ['not-a-unit']
    assert dumped['stages'][0]['extension_stage'] == {'kept': True}
    assert dumped['stages'][0]['custom_force_ids'] == ['not-a-force']
    assert dumped['stages'][0]['custom_unit_ids'] == {'not': 'a-list'}
    assert dumped['source']['custom_provenance'] == {'kept': True}
    _assert_invalid(
        'forces[0].units must be an array',
        forces=[{'id': 'blue', 'units': {'id': 'u-1'}}],
    )
    _assert_invalid(
        'forces[0].count must be a non-negative number',
        forces=[{'id': 'blue', 'count': 'two'}],
    )
    _assert_invalid(
        'objectives[0] must be a non-empty string',
        objectives=['  '],
    )
    _assert_invalid(
        'constraints[0] must be a non-empty string',
        constraints=[''],
    )


class _CountingLinks(dict[str, str]):
    def __init__(self, values: dict[str, str]) -> None:
        super().__init__(values)
        self.lookups = 0

    def __contains__(self, key: object) -> bool:
        self.lookups += 1
        return super().__contains__(key)

    def __getitem__(self, key: str) -> str:
        self.lookups += 1
        return super().__getitem__(key)


def test_parent_link_validation_is_linear_in_chain_length() -> None:
    chain_size = 500
    links = _CountingLinks(
        {f'u-{index:04d}': f'u-{index - 1:04d}' for index in range(1, chain_size)}
    )

    _validate_parent_links(links, context='synthetic hierarchy')

    assert links.lookups <= chain_size * 4


def _unit_chain(count: int) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = [{'id': 'u-0'}]
    units.extend(
        {'id': f'u-{index}', 'parent_unit_id': f'u-{index - 1}'}
        for index in range(1, count)
    )
    return units


def test_bounded_unit_chain_at_limit_validates_without_quadratic_work() -> None:
    template = TypeAdapter(BoundedScenarioTemplateCreate).validate_python(
        {
            'name': 'Bounded chain at limit',
            'forces': [{'id': 'blue', 'units': _unit_chain(MAX_SCENARIO_UNIT_COUNT)}],
        }
    )

    assert len(template.forces[0]['units']) == MAX_SCENARIO_UNIT_COUNT


def test_large_unit_chain_cycle_is_detected() -> None:
    units = _unit_chain(MAX_SCENARIO_UNIT_COUNT)
    units[0]['parent_unit_id'] = units[-1]['id']

    with pytest.raises(ValidationError, match='units hierarchy contains a cycle'):
        ScenarioTemplateCreate.model_validate(
            {'name': 'Large cycle', 'forces': [{'id': 'blue', 'units': units}]}
        )


@pytest.mark.parametrize(
    ('values', 'fragment'),
    [
        (
            {
                'name': 'Too many forces',
                'forces': [
                    {'id': f'force-{index}'} for index in range(MAX_SCENARIO_FORCE_COUNT + 1)
                ],
            },
            'forces must contain at most',
        ),
        (
            {
                'name': 'Too many stages',
                'stages': [
                    {'id': f's{index}', 'name': 'Stage', 'order': index}
                    for index in range(MAX_SCENARIO_STAGE_COUNT + 1)
                ],
            },
            'stages must contain at most',
        ),
        (
            {
                'name': 'Too many units',
                'forces': [
                    {
                        'id': 'blue',
                        'units': _unit_chain(MAX_SCENARIO_UNIT_COUNT + 1),
                    }
                ],
            },
            'units must contain at most',
        ),
        (
            {
                'name': 'Large stage',
                'stages': [
                    {
                        'id': 's1',
                        'name': 'Large',
                        'order': 0,
                        'extension': 'x' * (MAX_SCENARIO_JSON_BYTES + 1),
                    }
                ],
            },
            r'stages\[0\] must serialize to at most',
        ),
    ],
)
def test_scenario_request_bounds_precede_domain_validation(
    monkeypatch: pytest.MonkeyPatch,
    values: dict[str, Any],
    fragment: str,
) -> None:
    def fail_domain_validation(**kwargs: Any) -> None:
        raise AssertionError('domain validation must not run after request bound rejection')

    monkeypatch.setattr(
        'graph_service.business.models.validate_scenario_payload',
        fail_domain_validation,
    )

    with pytest.raises(ValidationError, match=fragment) as error:
        TypeAdapter(BoundedScenarioTemplateCreate).validate_python(values)
    assert error.value.errors()[0]['type'] == BUSINESS_REQUEST_LIMIT_ERROR_TYPE
