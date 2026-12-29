from __future__ import annotations

import asyncio

import pytest

from business_core.documents import EvidenceRef, SourceLocator

from graph_service.business.decision_chains import (
    DecisionChainCorrectionDependency,
    DecisionChainCreate,
    DecisionChainStatus,
    accept_decision_chain,
    create_decision_chain,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.scenario_chain_pairs import (
    CombinationPlanCreate,
    CombinationStatus,
    create_combination_plan,
    get_scenario_chain_pair,
)
from graph_service.business.scenario_chain_question_generation import (
    QuestionGenerationStatus,
    generate_question_for_pair,
    generate_questions_for_plan,
    get_question_generation_by_pair,
)

SCOPE = 'graph-a'
OTHER_SCOPE = 'graph-b'


def _locator() -> SourceLocator:
    return SourceLocator(kind='paragraph', block_start=0, block_end=1, char_start=0, char_end=10)


def _evidence() -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id='chunk-1',
        document_id='doc-1',
        page_start=1,
        page_end=1,
        source_locators=(_locator(),),
    )


def _eligible_chain_create(**overrides) -> DecisionChainCreate:
    values = {
        'graph_scope': SCOPE,
        'title': 'Chain title',
        'description': 'Chain description',
        'status': DecisionChainStatus.DRAFT,
        'steps': [
            {
                'step_id': 's1',
                'order_index': 0,
                'title': 'step',
                'evidence': [_evidence()],
            }
        ],
        'entity_uuids': ['entity-1'],
        'edge_uuids': ['edge-1'],
        'evidence': [_evidence()],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }
    gs = values.get('graph_scope', SCOPE)
    values['correction_dependencies'] = [
        DecisionChainCorrectionDependency(
            graph_scope=gs,
            edge_uuid='edge-1',
            revision=2,
        )
    ]
    values.update(overrides)
    if 'graph_scope' in overrides:
        values['correction_dependencies'] = [
            DecisionChainCorrectionDependency(
                graph_scope=overrides['graph_scope'],
                edge_uuid='edge-1',
                revision=2,
            )
        ]
    return DecisionChainCreate.model_validate(values)


def _make_accepted_chain(repository, graph_scope=SCOPE):
    base = create_decision_chain(
        repository, _eligible_chain_create(graph_scope=graph_scope), actor='tester'
    )
    reviewed = accept_decision_chain(
        repository,
        base,
        reviewer='reviewer-1',
        note='ok',
        actor='tester',
        expected_version=base.version,
    )
    return reviewed


def _publish_template(repository, graph_scope=SCOPE):
    from graph_service.business.models import ScenarioTemplateCreate, TemplateStatus

    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Template',
            description='',
            initial_situation={},
            forces=[],
            objectives=[],
            constraints=[],
            parameters={},
        )
    )
    repository.submit_template_for_review(template.template_id, template.version, actor='tester')
    repository.review_template(
        template.template_id, template.version, approved=True, actor='tester', note='ok'
    )
    repository.set_template_status(
        template.template_id, template.version, TemplateStatus.PUBLISHED, actor='tester'
    )
    return template


def _make_snapshot(repository, graph_scope=SCOPE) -> ScenarioSnapshot:
    from graph_service.business.models import ScenarioInstanceCreate

    template = _publish_template(repository, graph_scope=graph_scope)
    request = ScenarioInstanceCreate(
        template_id=template.template_id,
        template_version=template.version,
        graph_scope=graph_scope,
        input_parameters={},
        overrides={},
    )
    instance = repository.create_instance(request)
    return instance.snapshot


def test_one_question_per_eligible_pair(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return 'What is the operational requirement for this scenario?'

        results = asyncio.run(
            generate_questions_for_plan(
                repository,
                plan.plan_id,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert len(results) == 1
        assert results[0].status == QuestionGenerationStatus.SUCCEEDED
        assert results[0].question == 'What is the operational requirement for this scenario?'
        assert results[0].pair_id == pair.pair_id
    finally:
        repository.close()


def test_idempotency_retry(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        pair = plan.entries[0]

        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return 'Q'

        r1 = asyncio.run(
            generate_question_for_pair(
                repository, pair, graph_scope=SCOPE, llm_call=llm_call, model_id='m', actor='tester'
            )
        )
        r2 = asyncio.run(
            generate_question_for_pair(
                repository, pair, graph_scope=SCOPE, llm_call=llm_call, model_id='m', actor='tester'
            )
        )
        assert r1.status == QuestionGenerationStatus.SUCCEEDED
        assert r2.status == QuestionGenerationStatus.SUCCEEDED
        # idempotent: only one LLM call
        assert calls['n'] == 1
        assert get_question_generation_by_pair(repository, pair.pair_id, graph_scope=SCOPE) is not None
    finally:
        repository.close()


def test_no_evidence_rejected(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        # draft chain (no accepted review) -> ineligible
        base = create_decision_chain(repository, _eligible_chain_create(), actor='tester')
        # strip evidence by creating version with no evidence? Instead use a chain with empty evidence
        from graph_service.business.decision_chains import DecisionChainCreate

        empty = _eligible_chain_create()
        empty.evidence = []
        empty.steps[0].evidence = []
        chain = create_decision_chain(repository, empty, actor='tester')
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        pair = plan.entries[0]
        assert pair.status == CombinationStatus.INELIGIBLE

        async def llm_call(prompt: str) -> str:
            return 'Q'

        result = asyncio.run(
            generate_question_for_pair(
                repository, pair, graph_scope=SCOPE, llm_call=llm_call, model_id='m', actor='tester'
            )
        )
        assert result.status == QuestionGenerationStatus.FAILED
    finally:
        repository.close()


def test_scope_denial(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return 'Q'

        # Request under a different scope should fail validation
        result = asyncio.run(
            generate_question_for_pair(
                repository,
                pair,
                graph_scope=OTHER_SCOPE,
                llm_call=llm_call,
                model_id='m',
                actor='tester',
            )
        )
        assert result.status == QuestionGenerationStatus.FAILED
    finally:
        repository.close()


def test_snapshot_drift(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[{'chain_id': chain.chain_id, 'version': chain.version}],
            scenarios=[
                {'scenario_id': snapshot.scenario_id, 'snapshot_version': snapshot.snapshot_version}
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')
        pair = plan.entries[0]

        # mutate scenario snapshot by creating a new instance version? Instead, corrupt pair's hash by tampering not possible (immutable). 
        # Test passes a mismatched scenario via direct pair copy with wrong hash.
        from graph_service.business.scenario_chain_pairs import ScenarioChainPair

        drifted = pair.model_copy(update={'scenario_content_hash': 'b' * 64})

        async def llm_call(prompt: str) -> str:
            return 'Q'

        result = asyncio.run(
            generate_question_for_pair(
                repository, drifted, graph_scope=SCOPE, llm_call=llm_call, model_id='m', actor='tester'
            )
        )
        assert result.status == QuestionGenerationStatus.FAILED
    finally:
        repository.close()


def test_mixed_pair_outcomes(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain_ok = _make_accepted_chain(repository)
        # ineligible chain
        chain_bad = create_decision_chain(repository, _eligible_chain_create(), actor='tester')
        snap1 = _make_snapshot(repository)
        snap2 = _make_snapshot(repository)
        request = CombinationPlanCreate(
            graph_scope=SCOPE,
            chains=[
                {'chain_id': chain_ok.chain_id, 'version': chain_ok.version},
                {'chain_id': chain_bad.chain_id, 'version': chain_bad.version},
            ],
            scenarios=[
                {'scenario_id': snap1.scenario_id, 'snapshot_version': snap1.snapshot_version},
                {'scenario_id': snap2.scenario_id, 'snapshot_version': snap2.snapshot_version},
            ],
        )
        plan = create_combination_plan(repository, request, actor='tester')

        async def llm_call(prompt: str) -> str:
            return 'Q'

        results = asyncio.run(
            generate_questions_for_plan(
                repository,
                plan.plan_id,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='m',
                actor='tester',
            )
        )
        # only eligible pairs generated (2 from the accepted chain)
        assert len(results) == 2
        assert all(r.status == QuestionGenerationStatus.SUCCEEDED for r in results)
    finally:
        repository.close()
