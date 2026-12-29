from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from test_business_graph_correction_api import (
    CORPUS_ID,
    GRAPH_SCOPE,
    OTHER_SCOPE,
    configure_api,
    make_source_fixture,
    set_principal,
)
from test_business_scenario_chain_question_generation import (
    VALID_QUESTION,
    _make_accepted_chain,
    _make_draft_chain,
    _make_snapshot,
)

import graph_service.business.scenario_chain_question_generation_router as question_generation_router
from graph_service.business.auth import BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture
def repository() -> BusinessRepository:
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (
        get_business_repository,
        get_business_principal,
        get_document_store,
        get_graphiti,
        get_settings,
    ):
        app.dependency_overrides.pop(dependency, None)


def _settings(**overrides):
    values = {
        'model_name': 'api-model',
        'openai_api_key': 'test-key',
        'openai_base_url': 'https://llm.example/v1',
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _install_generator(monkeypatch, responder=None):
    state: dict[str, object] = {'calls': 0, 'prompts': [], 'kwargs': []}

    class FakeGenerator:
        def __init__(self, **kwargs):
            state['kwargs'].append(kwargs)

        async def __call__(self, prompt: str) -> str:
            state['calls'] = int(state['calls']) + 1
            state['prompts'].append(prompt)
            if responder is not None:
                return responder(prompt)
            return VALID_QUESTION

    monkeypatch.setattr(question_generation_router, 'OpenAICompatibleGenerator', FakeGenerator)
    return state


def _plan_body(
    chains, snapshots, graph_scope: str = GRAPH_SCOPE, budget: int | None = None
) -> dict:
    body = {
        'graph_scope': graph_scope,
        'chains': [{'chain_id': str(chain.chain_id), 'version': chain.version} for chain in chains],
        'scenarios': [
            {
                'scenario_id': str(snapshot.scenario_id),
                'snapshot_version': snapshot.snapshot_version,
            }
            for snapshot in snapshots
        ],
    }
    if budget is not None:
        body['budget'] = budget
    return body


async def _create_plan(client: AsyncClient, body: dict) -> dict:
    response = await client.post(
        '/api/v1/combination-plans', json=body, params={'graph_scope': body['graph_scope']}
    )
    assert response.status_code == 200, response.text
    return response.json()


def _setup_api(
    *,
    roles: set[BusinessRole] | None = None,
    settings: SimpleNamespace | None = None,
) -> None:
    document, _ = make_source_fixture('doc-1', f'{CORPUS_ID}:doc-1:0', 'text')
    configure_api(
        edges=[], episodes=[], documents=[document], roles=roles or {BusinessRole.DATA_ADMIN}
    )
    app.dependency_overrides[get_settings] = lambda: settings or _settings()


@pytest.mark.asyncio
async def test_question_generation_api_uses_configured_provider_and_reports(
    client: AsyncClient, repository: BusinessRepository, monkeypatch
) -> None:
    _setup_api()
    state = _install_generator(monkeypatch)
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    plan = await _create_plan(client, _plan_body([chain], [snapshot]))
    plan_id = plan['plan_id']

    response = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan_id, 'graph_scope': GRAPH_SCOPE},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report['plan_id'] == plan_id
    assert report['graph_scope'] == GRAPH_SCOPE
    assert report['total_combinations'] == 1
    assert report['schedulable_count'] == 1
    assert report['eligible_count'] == 1
    assert report['succeeded_count'] == 1
    assert report['failed_count'] == 0
    assert report['coverage_exhaustive'] is False
    assert report['non_exhaustive'] is True
    assert len(report['results']) == 1
    assert len(report['pair_outcomes']) == 1
    result = report['results'][0]
    assert result['status'] == 'succeeded'
    assert result['question'] == VALID_QUESTION
    assert result['review_status'] == 'needs_review'
    assert result['export_eligible'] is False
    assert result['model_id'] == 'api-model'
    assert result['provider_base_url'] == 'https://llm.example/v1'
    assert result['provider_config_fingerprint']
    assert result['prompt_template_id'] == 'chain-scenario-question'
    assert result['prompt_template_version'] == 'v1'
    assert result['prompt_template_sha256']
    assert result['prompt_sha256']
    assert result['chain_snapshot']['steps']
    assert result['scenario_snapshot']['template_version'] == snapshot.template_version
    assert state['calls'] == 1
    assert state['kwargs'] == [
        {
            'api_key': 'test-key',
            'base_url': 'https://llm.example/v1',
            'model_id': 'api-model',
        }
    ]
    prompt = state['prompts'][0]
    assert 'Assess situation' in prompt
    assert 'prerequisite' in prompt
    assert 'chunk-2' in prompt
    assert 'Secure the pass' in prompt

    generation_id = result['generation_id']
    get_response = await client.get(
        f'/api/v1/question-generations/{generation_id}',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert get_response.status_code == 200, get_response.text
    assert get_response.json()['generation_id'] == generation_id

    list_response = await client.get(
        '/api/v1/question-generations', params={'graph_scope': GRAPH_SCOPE}
    )
    assert list_response.status_code == 200, list_response.text
    assert [item['generation_id'] for item in list_response.json()] == [generation_id]

    pair_response = await client.get(
        f'/api/v1/scenario-chain-pairs/{plan["entries"][0]["pair_id"]}/question-generation',
        params={'graph_scope': GRAPH_SCOPE, 'plan_id': plan_id},
    )
    assert pair_response.status_code == 200, pair_response.text
    assert pair_response.json()['generation_id'] == generation_id
    pair_without_plan = await client.get(
        f'/api/v1/scenario-chain-pairs/{plan["entries"][0]["pair_id"]}/question-generation',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert pair_without_plan.status_code == 200, pair_without_plan.text
    assert pair_without_plan.json()['generation_id'] == generation_id

    replay = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan_id, 'graph_scope': GRAPH_SCOPE},
    )
    assert replay.status_code == 200, replay.text
    replay_report = replay.json()
    assert replay_report['results'][0]['generation_id'] == generation_id
    assert state['calls'] == 1


@pytest.mark.asyncio
async def test_question_generation_api_scope_and_corpus_visibility(
    client: AsyncClient, repository: BusinessRepository, monkeypatch
) -> None:
    _setup_api()
    state = _install_generator(monkeypatch)
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    plan = await _create_plan(client, _plan_body([chain], [snapshot]))
    plan_id = plan['plan_id']
    pair_id = plan['entries'][0]['pair_id']

    generated = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan_id, 'graph_scope': GRAPH_SCOPE},
    )
    assert generated.status_code == 200, generated.text
    generation_id = generated.json()['results'][0]['generation_id']
    assert state['calls'] == 1

    set_principal(
        {BusinessRole.DATA_PREPARER},
        subject='limited',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=set(),
    )
    assert (
        await client.post(
            '/api/v1/question-generations',
            params={'plan_id': plan_id, 'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404
    assert (
        await client.post(
            '/api/v1/question-generations',
            params={'pair_id': pair_id, 'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404
    assert (
        await client.get(
            f'/api/v1/question-generations/{generation_id}',
            params={'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404
    assert (
        await client.get('/api/v1/question-generations', params={'graph_scope': GRAPH_SCOPE})
    ).json() == []
    assert (await client.get('/api/v1/question-generations')).json() == []
    assert (
        await client.get(
            f'/api/v1/scenario-chain-pairs/{pair_id}/question-generation',
            params={'graph_scope': GRAPH_SCOPE, 'plan_id': plan_id},
        )
    ).status_code == 404
    assert (
        await client.get('/api/v1/question-generations', params={'graph_scope': OTHER_SCOPE})
    ).status_code == 403
    assert state['calls'] == 1

    for role in (BusinessRole.REVIEWER, BusinessRole.READ_ONLY):
        set_principal(
            {role},
            subject=role.value,
            graph_scopes={GRAPH_SCOPE},
            corpus_ids={CORPUS_ID},
        )
        denied = await client.post(
            '/api/v1/question-generations',
            params={'plan_id': plan_id, 'graph_scope': GRAPH_SCOPE},
        )
        assert denied.status_code == 403
    assert state['calls'] == 1

    set_principal(
        {BusinessRole.DATA_ADMIN},
        subject='admin',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    assert (
        await client.get(
            f'/api/v1/question-generations/{generation_id}',
            params={'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 200
    for invalid_scope in ('   ', ' graph-a ', 'bad\nscope'):
        malformed = await client.get(
            '/api/v1/question-generations', params={'graph_scope': invalid_scope}
        )
        assert malformed.status_code == 422

    set_principal(
        {BusinessRole.REVIEWER},
        subject='admin',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids=set(),
    )
    assert (
        await client.get(
            f'/api/v1/question-generations/{generation_id}',
            params={'graph_scope': GRAPH_SCOPE},
        )
    ).status_code == 404
    assert (
        await client.get('/api/v1/question-generations', params={'graph_scope': GRAPH_SCOPE})
    ).json() == []


@pytest.mark.asyncio
async def test_question_generation_api_reports_ineligible_and_budget_truncated(
    client: AsyncClient, repository: BusinessRepository, monkeypatch
) -> None:
    _setup_api()
    state = _install_generator(monkeypatch)
    chain_ok = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    chain_bad = _make_draft_chain(repository, graph_scope=GRAPH_SCOPE)
    snap1 = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    snap2 = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    plan = await _create_plan(client, _plan_body([chain_ok, chain_bad], [snap1, snap2], budget=1))
    response = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan['plan_id'], 'graph_scope': GRAPH_SCOPE},
    )
    assert response.status_code == 200, response.text
    report = response.json()
    assert report['total_combinations'] == 4
    assert report['schedulable_count'] == 1
    assert report['eligible_count'] == 1
    assert report['succeeded_count'] == 1
    assert report['failed_count'] == 3
    assert report['ineligible_count'] == 2
    assert report['budget_truncated_count'] == 1
    assert len(report['results']) == 4
    assert len(report['pair_outcomes']) == 4
    assert report['failure_reasons']
    assert state['calls'] == 1
    failed_results = [item for item in report['results'] if item['status'] == 'failed']
    assert len(failed_results) == 3
    assert all(item['question'] is None for item in failed_results)
    assert all(item['review_status'] == 'not_generatable' for item in failed_results)
    assert all(item['reason'] for item in failed_results)


@pytest.mark.asyncio
async def test_question_generation_review_api_gates_export_and_roles(
    client: AsyncClient, repository: BusinessRepository, monkeypatch
) -> None:
    _setup_api()
    _install_generator(monkeypatch)
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    plan = await _create_plan(client, _plan_body([chain], [snapshot]))
    generated = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan['plan_id'], 'graph_scope': GRAPH_SCOPE},
    )
    assert generated.status_code == 200, generated.text
    result = generated.json()['results'][0]
    assert result['review_status'] == 'needs_review'
    assert result['export_eligible'] is False
    generation_id = result['generation_id']

    set_principal(
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    approved = await client.post(
        f'/api/v1/question-generations/{generation_id}/review',
        json={
            'decision': 'approved',
            'reason': 'looks good',
            'expected_revision': result['revision'],
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert approved.status_code == 200, approved.text
    approved_body = approved.json()
    assert approved_body['review_status'] == 'approved'
    assert approved_body['export_eligible'] is True
    assert approved_body['reviewed_by'] == 'reviewer-1'
    assert len(approved_body['review_history']) == 1

    stale = await client.post(
        f'/api/v1/question-generations/{generation_id}/review',
        json={'decision': 'approved', 'expected_revision': result['revision']},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert stale.status_code == 409

    edited_question = '如何在该山地场景和补给限制下完成既定目标？'
    edited = await client.post(
        f'/api/v1/question-generations/{generation_id}/review',
        json={
            'decision': 'approved',
            'question': edited_question,
            'reason': 'clarified wording',
            'expected_revision': approved_body['revision'],
        },
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert edited.status_code == 200, edited.text
    edited_body = edited.json()
    assert edited_body['question'] == edited_question
    assert edited_body['original_question'] == VALID_QUESTION
    assert edited_body['review_status'] == 'approved'
    assert edited_body['export_eligible'] is True
    assert edited_body['review_history'][-1]['previous_question'] == VALID_QUESTION
    assert edited_body['review_history'][-1]['new_question'] == edited_question

    set_principal(
        {BusinessRole.READ_ONLY},
        subject='reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    forbidden = await client.post(
        f'/api/v1/question-generations/{generation_id}/review',
        json={'decision': 'rejected', 'reason': 'nope'},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert forbidden.status_code == 403
    readable = await client.get(
        f'/api/v1/question-generations/{generation_id}',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert readable.status_code == 200, readable.text


@pytest.mark.asyncio
async def test_question_generation_api_rejects_plan_and_pair_together_without_mutation(
    client: AsyncClient, repository: BusinessRepository, monkeypatch
) -> None:
    _setup_api()
    state = _install_generator(monkeypatch)
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    plan = await _create_plan(client, _plan_body([chain], [snapshot]))
    plan_id = plan['plan_id']
    pair_id = plan['entries'][0]['pair_id']
    before_plan = await client.get(
        f'/api/v1/combination-plans/{plan_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert before_plan.status_code == 200, before_plan.text
    audit_before = repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0]

    response = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan_id, 'pair_id': pair_id, 'graph_scope': GRAPH_SCOPE},
    )

    assert response.status_code == 400
    detail = response.json()['detail']
    assert 'plan_id' in detail
    assert 'pair_id' in detail
    assert state['calls'] == 0
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM chain_scenario_question_generations'
        ).fetchone()[0]
        == 0
    )
    assert (
        repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0]
        == audit_before
    )
    after_plan = await client.get(
        f'/api/v1/combination-plans/{plan_id}', params={'graph_scope': GRAPH_SCOPE}
    )
    assert after_plan.status_code == 200, after_plan.text
    assert after_plan.json() == before_plan.json()


@pytest.mark.asyncio
async def test_question_generation_api_excludes_internal_lease_fields_from_responses(
    client: AsyncClient, repository: BusinessRepository, monkeypatch
) -> None:
    _setup_api()
    state = _install_generator(monkeypatch)
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    plan = await _create_plan(client, _plan_body([chain], [snapshot]))
    plan_id = plan['plan_id']
    pair_id = plan['entries'][0]['pair_id']

    def assert_no_internal_fields(payload: dict) -> None:
        assert 'attempt_token' not in payload
        assert 'lease_owner' not in payload

    generated = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan_id, 'graph_scope': GRAPH_SCOPE},
    )
    assert generated.status_code == 200, generated.text
    report = generated.json()
    assert_no_internal_fields(report)
    assert len(report['results']) == 1
    result = report['results'][0]
    assert_no_internal_fields(result)
    generation_id = result['generation_id']
    persisted_row = repository._connection.execute(
        'SELECT payload FROM chain_scenario_question_generations WHERE generation_id = ?',
        (generation_id,),
    ).fetchone()
    persisted = json.loads(persisted_row['payload'])
    assert persisted['attempt_token']
    assert 'lease_owner' in persisted

    by_pair = await client.post(
        '/api/v1/question-generations',
        params={'pair_id': pair_id, 'graph_scope': GRAPH_SCOPE},
    )
    assert by_pair.status_code == 200, by_pair.text
    assert_no_internal_fields(by_pair.json())
    assert state['calls'] == 1

    fetched = await client.get(
        f'/api/v1/question-generations/{generation_id}',
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert fetched.status_code == 200, fetched.text
    assert_no_internal_fields(fetched.json())

    listed = await client.get(
        '/api/v1/question-generations', params={'graph_scope': GRAPH_SCOPE}
    )
    assert listed.status_code == 200, listed.text
    listed_items = listed.json()
    assert [item['generation_id'] for item in listed_items] == [generation_id]
    for item in listed_items:
        assert_no_internal_fields(item)

    for params in (
        {'graph_scope': GRAPH_SCOPE, 'plan_id': plan_id},
        {'graph_scope': GRAPH_SCOPE},
    ):
        pair_response = await client.get(
            f'/api/v1/scenario-chain-pairs/{pair_id}/question-generation',
            params=params,
        )
        assert pair_response.status_code == 200, pair_response.text
        pair_body = pair_response.json()
        assert pair_body['generation_id'] == generation_id
        assert_no_internal_fields(pair_body)

    reviewed = await client.post(
        f'/api/v1/question-generations/{generation_id}/review',
        json={'decision': 'approved', 'reason': 'looks good', 'expected_revision': result['revision']},
        params={'graph_scope': GRAPH_SCOPE},
    )
    assert reviewed.status_code == 200, reviewed.text
    reviewed_body = reviewed.json()
    assert reviewed_body['review_status'] == 'approved'
    assert_no_internal_fields(reviewed_body)
    persisted_row = repository._connection.execute(
        'SELECT payload FROM chain_scenario_question_generations WHERE generation_id = ?',
        (generation_id,),
    ).fetchone()
    persisted_after_review = json.loads(persisted_row['payload'])
    assert persisted_after_review['attempt_token'] == persisted['attempt_token']
    assert 'lease_owner' in persisted_after_review


@pytest.mark.asyncio
async def test_question_generation_api_requires_configured_provider(
    client: AsyncClient, repository: BusinessRepository, monkeypatch
) -> None:
    _setup_api(settings=_settings(model_name=None))
    state = _install_generator(monkeypatch)
    chain = _make_accepted_chain(repository, graph_scope=GRAPH_SCOPE)
    snapshot = _make_snapshot(repository, graph_scope=GRAPH_SCOPE)
    plan = await _create_plan(client, _plan_body([chain], [snapshot]))
    response = await client.post(
        '/api/v1/question-generations',
        params={'plan_id': plan['plan_id'], 'graph_scope': GRAPH_SCOPE},
    )
    assert response.status_code == 503
    assert 'LLM_MODEL_ID' in response.json()['detail']
    assert state['calls'] == 0
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM chain_scenario_question_generations'
        ).fetchone()[0]
        == 0
    )
