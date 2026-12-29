from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest
from business_core.documents import EvidenceRef, SourceLocator
from fastapi import HTTPException

import graph_service.business.scenario_chain_question_generation as question_generation_module
from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.decision_chains import (
    DecisionChainCorrectionDependency,
    DecisionChainCreate,
    DecisionChainStatus,
    accept_decision_chain,
    create_decision_chain,
)
from graph_service.business.generation import (
    scenario_field_evidence,
    scenario_field_source_id,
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
)
from graph_service.business.scenario_chain_question_generation import (
    QUESTION_PROMPT_TEMPLATE,
    QuestionGenerationConflictError,
    QuestionGenerationNotFoundError,
    QuestionGenerationStatus,
    QuestionReviewStatus,
    generate_question_for_pair,
    generate_question_plan_report,
    generate_questions_for_plan,
    get_question_generation,
    get_question_generation_by_pair,
    list_question_generations,
    question_prompt_template_sha256,
    review_question_generation,
    stable_question_generation_id,
    validate_generated_question,
)

SCOPE = 'graph-a'
OTHER_SCOPE = 'graph-b'
CORPUS_ID = 'corpus-a'
DOC_ID = 'doc-1'
VALID_QUESTION = '根据当前场景与证据，应如何确定下一步行动？'


class FakeDocumentStore:
    def __init__(self, documents: list[SimpleNamespace]) -> None:
        self.documents = {document.document_id: document for document in documents}
        self.get_calls: list[str] = []

    def get(self, document_id: str) -> SimpleNamespace | None:
        self.get_calls.append(document_id)
        return self.documents.get(document_id)


def _document(
    document_id: str = DOC_ID,
    *,
    graph_scope: str = SCOPE,
    corpus_id: str = CORPUS_ID,
    ingest_status: str = 'completed',
) -> SimpleNamespace:
    return SimpleNamespace(
        document_id=document_id,
        group_id=graph_scope,
        corpus_id=corpus_id,
        ingest_status=ingest_status,
    )


def _document_store(**kwargs) -> FakeDocumentStore:
    return FakeDocumentStore([_document(**kwargs)])


def _locator() -> SourceLocator:
    return SourceLocator(kind='paragraph', block_start=0, block_end=1, char_start=0, char_end=10)


def _evidence(
    *,
    source_id: str = 'chunk-1',
    document_id: str = DOC_ID,
    page: int = 1,
) -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id=source_id,
        document_id=document_id,
        page_start=page,
        page_end=page,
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
                'title': 'Assess situation',
                'description': 'Assess the current situation',
                'step_type': 'assessment',
                'entity_uuids': ['entity-1'],
                'edge_uuids': ['edge-1'],
                'evidence': [_evidence(source_id='chunk-1', page=1)],
            },
            {
                'step_id': 's2',
                'order_index': 1,
                'title': 'Issue order',
                'description': 'Issue the operational order',
                'step_type': 'action',
                'prerequisite_step_ids': ['s1'],
                'entity_uuids': ['entity-2'],
                'edge_uuids': ['edge-1'],
                'evidence': [_evidence(source_id='chunk-2', page=2)],
            },
        ],
        'step_relations': [
            {
                'source_step_id': 's1',
                'target_step_id': 's2',
                'relation_type': 'prerequisite',
                'required': True,
            }
        ],
        'entity_uuids': ['entity-1', 'entity-2'],
        'edge_uuids': ['edge-1'],
        'evidence': [_evidence(source_id='chunk-1', page=1)],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }
    gs = overrides.get('graph_scope', SCOPE)
    values['correction_dependencies'] = [
        DecisionChainCorrectionDependency(
            graph_scope=gs,
            edge_uuid='edge-1',
            revision=0,
        )
    ]
    values.update(overrides)
    return DecisionChainCreate.model_validate(values)


def _make_accepted_chain(repository, graph_scope: str = SCOPE):
    base = create_decision_chain(
        repository, _eligible_chain_create(graph_scope=graph_scope), actor='tester'
    )
    return accept_decision_chain(
        repository,
        base,
        reviewer='reviewer-1',
        note='ok',
        actor='tester',
        expected_version=base.version,
    )


def _make_accepted_chain_with_evidence(
    repository, evidence_refs: list[EvidenceRef], *, graph_scope: str = SCOPE
):
    dumped_refs = [reference.model_dump(mode='json') for reference in evidence_refs]
    values = _eligible_chain_create(graph_scope=graph_scope).model_dump(mode='json')
    values['steps'][0]['evidence'] = dumped_refs
    values['steps'][1]['evidence'] = dumped_refs
    values['evidence'] = dumped_refs
    base = create_decision_chain(
        repository, DecisionChainCreate.model_validate(values), actor='tester'
    )
    return accept_decision_chain(
        repository,
        base,
        reviewer='reviewer-1',
        note='ok',
        actor='tester',
        expected_version=base.version,
    )


def _make_draft_chain(repository, graph_scope: str = SCOPE):
    return create_decision_chain(
        repository, _eligible_chain_create(graph_scope=graph_scope), actor='tester'
    )


def _publish_template(repository, graph_scope: str = SCOPE):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Mountain operations template',
            description='Template description',
            initial_situation={'terrain': 'mountain'},
            forces=[{'name': 'unit-a', 'strength': 2}],
            objectives=['Secure the pass'],
            constraints=['Stay within supply limits'],
            parameters={'weather': 'clear'},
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


def _make_snapshot(repository, graph_scope: str = SCOPE) -> ScenarioSnapshot:
    template = _publish_template(repository, graph_scope=graph_scope)
    request = ScenarioInstanceCreate(
        template_id=template.template_id,
        template_version=template.version,
        graph_scope=graph_scope,
        input_parameters={'weather': 'storm'},
        overrides={},
    )
    instance = repository.create_instance(request)
    return instance.snapshot


def _plan(
    repository,
    chains,
    snapshots,
    *,
    graph_scope: str = SCOPE,
    budget: int | None = None,
    principal: BusinessPrincipal | None = None,
    document_store=None,
):
    request = CombinationPlanCreate(
        graph_scope=graph_scope,
        chains=[{'chain_id': chain.chain_id, 'version': chain.version} for chain in chains],
        scenarios=[
            {
                'scenario_id': snapshot.scenario_id,
                'snapshot_version': snapshot.snapshot_version,
            }
            for snapshot in snapshots
        ],
        budget=budget,
    )
    return create_combination_plan(
        repository,
        request,
        actor='tester',
        principal=principal,
        document_store=document_store,
    )


def _generate_pair(repository, pair, **kwargs):
    kwargs.setdefault('document_store', _document_store())
    return generate_question_for_pair(repository, pair, **kwargs)


def _generate_plan(repository, plan_id, **kwargs):
    kwargs.setdefault('document_store', _document_store())
    return generate_questions_for_plan(repository, plan_id, **kwargs)


def _plan_report(repository, plan_id, **kwargs):
    kwargs.setdefault('document_store', _document_store())
    return generate_question_plan_report(repository, plan_id, **kwargs)


def _principal(
    *,
    subject: str = 'broad',
    roles: set[BusinessRole] | None = None,
    graph_scopes: set[str] | None = None,
    corpus_ids: set[str] | None = None,
) -> BusinessPrincipal:
    return BusinessPrincipal(
        subject=subject,
        roles=roles or {BusinessRole.REVIEWER},
        graph_scopes={SCOPE} if graph_scopes is None else graph_scopes,
        corpus_ids={CORPUS_ID} if corpus_ids is None else corpus_ids,
    )


def test_prompt_provenance_snapshots_and_validation_metadata(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
        prompts: list[str] = []

        async def llm_call(prompt: str) -> str:
            prompts.append(prompt)
            return VALID_QUESTION

        result = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                document_store=_document_store(),
                llm_call=llm_call,
                model_id='test-model',
                provider_base_url='https://llm.example/v1',
                provider_config_fingerprint='f' * 64,
                generation_parameters={'temperature': 0.2},
                actor='tester',
            )
        )
        assert result.status is QuestionGenerationStatus.SUCCEEDED
        assert result.question == VALID_QUESTION
        assert result.original_question == VALID_QUESTION
        assert result.review_status is QuestionReviewStatus.NEEDS_REVIEW
        assert result.export_eligible is False
        assert result.validated is True
        assert result.validation_errors == []
        assert result.model_id == 'test-model'
        assert result.provider_base_url == 'https://llm.example/v1'
        assert result.provider_config_fingerprint == 'f' * 64
        assert result.generation_parameters == {'temperature': 0.2}
        assert result.prompt_template_id == 'chain-scenario-question'
        assert result.prompt_template_version == 'v1'
        assert result.prompt_template_sha256 == question_prompt_template_sha256()
        assert result.prompt_template_snapshot == QUESTION_PROMPT_TEMPLATE
        assert result.prompt_sha256 == hashlib.sha256(prompts[0].encode()).hexdigest()
        assert result.generation_id == stable_question_generation_id(
            graph_scope=SCOPE,
            plan_id=plan.plan_id,
            pair_id=pair.pair_id,
            chain_id=chain.chain_id,
            chain_version=chain.version,
            chain_evidence_fingerprint=pair.chain_evidence_fingerprint,
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            scenario_content_hash=pair.scenario_content_hash,
        )

        prompt = prompts[0]
        assert 'Assess situation' in prompt
        assert 'Issue order' in prompt
        assert 'prerequisite' in prompt
        assert 's1' in prompt
        assert 'chunk-1' in prompt
        assert 'chunk-2' in prompt
        assert 'Secure the pass' in prompt
        assert 'storm' in prompt

        assert result.chain_snapshot is not None
        assert len(result.chain_snapshot['steps']) == 2
        assert result.chain_snapshot['steps'][1]['prerequisite_step_ids'] == ['s1']
        assert result.chain_snapshot['steps'][1]['evidence'][0]['source_id'] == 'chunk-2'
        assert result.chain_snapshot['step_relations'][0]['relation_type'] == 'prerequisite'
        assert result.chain_snapshot_sha256 is not None
        assert len(result.chain_snapshot_sha256) == 64
        assert result.scenario_snapshot is not None
        assert result.scenario_snapshot['template_version'] == snapshot.template_version
        assert result.scenario_snapshot['data']['initial_situation'] == {'terrain': 'mountain'}
        assert result.scenario_snapshot['template']['name'] == 'Mountain operations template'
        assert result.scenario_snapshot_sha256 is not None
        assert result.scenario_template_id == snapshot.template_id
        assert result.scenario_template_version == snapshot.template_version
        assert result.scenario_template_sha256 == result.template_snapshot_sha256
        assert result.template_snapshot is not None
        assert result.template_snapshot['name'] == 'Mountain operations template'
        assert result.template_snapshot_sha256 is not None
        assert 'step:s1' in result.coverage_units
        assert 'step:s2' in result.coverage_units
        assert {item['source_id'] for item in result.evidence} == {'chunk-1', 'chunk-2'}

        reloaded = get_question_generation(
            repository,
            result.generation_id,
            graph_scope=SCOPE,
            document_store=_document_store(),
        )
        assert reloaded is not None
        assert reloaded.chain_snapshot == result.chain_snapshot
        assert reloaded.review_status is QuestionReviewStatus.NEEDS_REVIEW
        assert reloaded.export_eligible is False
    finally:
        repository.close()


def test_idempotent_retry_and_concurrent_calls(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snap1 = _make_snapshot(repository)
        snap2 = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snap1, snap2])
        pair1, pair2 = plan.entries
        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        first = asyncio.run(
            _generate_pair(
                repository,
                pair1,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        second = asyncio.run(
            _generate_pair(
                repository,
                pair1,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert first.status is QuestionGenerationStatus.SUCCEEDED
        assert second.status is QuestionGenerationStatus.SUCCEEDED
        assert first.generation_id == second.generation_id
        assert calls['n'] == 1

        async_calls = {'n': 0}

        async def concurrent_llm(prompt: str) -> str:
            async_calls['n'] += 1
            await asyncio.sleep(0.05)
            return '如何在不超出补给限制的前提下完成下一步行动？'

        async def run_concurrent():
            return await asyncio.gather(
                _generate_pair(
                    repository,
                    pair2,
                    graph_scope=SCOPE,
                    llm_call=concurrent_llm,
                    model_id='test-model',
                    actor='tester',
                ),
                _generate_pair(
                    repository,
                    pair2,
                    graph_scope=SCOPE,
                    llm_call=concurrent_llm,
                    model_id='test-model',
                    actor='tester',
                ),
            )

        results = asyncio.run(run_concurrent())
        assert async_calls['n'] == 1
        assert all(result.status is QuestionGenerationStatus.SUCCEEDED for result in results)
        assert results[0].generation_id == results[1].generation_id
        rows = repository._connection.execute(
            'SELECT COUNT(*) FROM chain_scenario_question_generations '
            'WHERE plan_id = ? AND pair_id = ?',
            (str(plan.plan_id), str(pair2.pair_id)),
        ).fetchone()[0]
        assert rows == 1

        # A transient provider failure can be retried idempotently, while a
        # forced regeneration keeps the original question and bumps revision.
        async def failing_llm(prompt: str) -> str:
            raise RuntimeError('provider down')

        failed = asyncio.run(
            _generate_pair(
                repository,
                pair1,
                graph_scope=SCOPE,
                llm_call=failing_llm,
                model_id='test-model',
                actor='tester',
                force=True,
            )
        )
        assert failed.status is QuestionGenerationStatus.FAILED
        retry_calls = {'n': 0}

        async def retry_llm(prompt: str) -> str:
            retry_calls['n'] += 1
            return '应采取哪些措施以维持既定目标？'

        retried = asyncio.run(
            _generate_pair(
                repository,
                pair1,
                graph_scope=SCOPE,
                llm_call=retry_llm,
                model_id='test-model',
                actor='tester',
            )
        )
        assert retried.status is QuestionGenerationStatus.SUCCEEDED
        assert retried.question == '应采取哪些措施以维持既定目标？'
        assert retried.original_question == VALID_QUESTION
        assert retried.generation_id == first.generation_id
        assert retry_calls['n'] == 1
    finally:
        repository.close()


def test_cancelled_generation_releases_running_row_for_retry(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]

        async def scenario() -> None:
            started = asyncio.Event()
            blocker = asyncio.Event()

            async def hanging_llm(prompt: str) -> str:
                started.set()
                await blocker.wait()
                return VALID_QUESTION

            task = asyncio.create_task(
                _generate_pair(
                    repository,
                    pair,
                    graph_scope=SCOPE,
                    llm_call=hanging_llm,
                    model_id='test-model',
                    actor='tester',
                )
            )
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(scenario())
        stored = repository._connection.execute(
            'SELECT payload, status FROM chain_scenario_question_generations '
            'WHERE plan_id = ? AND pair_id = ?',
            (str(plan.plan_id), str(pair.pair_id)),
        ).fetchone()
        assert stored is not None
        assert stored['status'] == 'failed'
        cancelled = json.loads(stored['payload'])
        assert cancelled['status'] == 'failed'
        assert cancelled['reason'] == 'question generation cancelled'
        assert cancelled['review_status'] == 'not_generatable'
        assert cancelled['export_eligible'] is False
        assert cancelled['lease_expires_at'] is None
        assert cancelled['attempt'] == 1
        assert cancelled['attempt_token']

        retry_calls = {'n': 0}

        async def retry_llm(prompt: str) -> str:
            retry_calls['n'] += 1
            return '应如何调整当前行动以应对取消后的重试？'

        retried = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                llm_call=retry_llm,
                model_id='test-model',
                actor='tester',
            )
        )
        assert retry_calls['n'] == 1
        assert retried.status is QuestionGenerationStatus.SUCCEEDED
        assert retried.attempt == 2
        assert retried.question == '应如何调整当前行动以应对取消后的重试？'
    finally:
        repository.close()


@pytest.mark.parametrize('force', [False, True])
def test_abandoned_running_generation_is_recovered_and_stale_attempt_cannot_overwrite(
    tmp_path, monkeypatch, force
) -> None:
    monkeypatch.setattr(question_generation_module, 'QUESTION_GENERATION_LEASE_SECONDS', 0.05)
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]

        async def scenario():
            started = asyncio.Event()
            release_stale = asyncio.Event()

            async def stale_llm(prompt: str) -> str:
                started.set()
                await release_stale.wait()
                return '旧尝试的问题是什么？'

            stale_task = asyncio.create_task(
                _generate_pair(
                    repository,
                    pair,
                    graph_scope=SCOPE,
                    llm_call=stale_llm,
                    model_id='test-model',
                    actor='stale-owner',
                )
            )
            await started.wait()
            stale_row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations '
                'WHERE plan_id = ? AND pair_id = ?',
                (str(plan.plan_id), str(pair.pair_id)),
            ).fetchone()
            stale_payload = json.loads(stale_row['payload'])
            assert stale_payload['status'] == 'running'
            assert stale_payload['attempt_token']
            assert stale_payload['lease_expires_at']
            stale_token = stale_payload['attempt_token']
            await asyncio.sleep(0.1)

            async def recovery_llm(prompt: str) -> str:
                return '应如何在恢复后确定下一步行动？'

            recovered = await _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                llm_call=recovery_llm,
                model_id='test-model',
                actor='recovery-owner',
                force=force,
            )
            assert recovered.status is QuestionGenerationStatus.SUCCEEDED
            assert recovered.attempt == 2
            assert recovered.attempt_token != stale_token
            assert recovered.question == '应如何在恢复后确定下一步行动？'

            release_stale.set()
            stale_result = await stale_task
            assert stale_result.status is QuestionGenerationStatus.SUCCEEDED
            assert stale_result.attempt_token == recovered.attempt_token
            assert stale_result.question == recovered.question
            return recovered

        recovered = asyncio.run(scenario())
        stored = repository._connection.execute(
            'SELECT payload, status FROM chain_scenario_question_generations '
            'WHERE plan_id = ? AND pair_id = ?',
            (str(plan.plan_id), str(pair.pair_id)),
        ).fetchone()
        assert stored['status'] == 'succeeded'
        final = json.loads(stored['payload'])
        assert final['question'] == '应如何在恢复后确定下一步行动？'
        assert final['attempt'] == 2
        assert final['attempt_token'] == recovered.attempt_token
        assert final['lease_expires_at'] is None
        assert (
            repository._connection.execute(
                "SELECT COUNT(*) FROM audit_events WHERE action = 'chain_scenario_question_generation' "
                'AND details_json LIKE \'%"recovered_abandoned":true%\''
            ).fetchone()[0]
            == 1
        )
    finally:
        repository.close()


def test_scope_and_corpus_visibility_enforced_on_reads_and_generation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        doc_store = _document_store()
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        broad = _principal(subject='broad', corpus_ids={CORPUS_ID})
        narrow = _principal(subject='narrow', corpus_ids=set())
        other_scope = _principal(
            subject='other', graph_scopes={OTHER_SCOPE}, corpus_ids={CORPUS_ID}
        )
        plan = _plan(repository, [chain], [snapshot], principal=broad, document_store=doc_store)
        pair = plan.entries[0]
        assert pair.status is CombinationStatus.ELIGIBLE

        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        with pytest.raises(QuestionGenerationNotFoundError):
            asyncio.run(
                _generate_pair(
                    repository,
                    pair,
                    graph_scope=SCOPE,
                    principal=narrow,
                    document_store=doc_store,
                    llm_call=llm_call,
                    model_id='test-model',
                    actor='narrow',
                )
            )
        assert calls['n'] == 0
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM chain_scenario_question_generations'
            ).fetchone()[0]
            == 0
        )
        with pytest.raises(HTTPException) as scope_error:
            asyncio.run(
                _generate_pair(
                    repository,
                    pair,
                    graph_scope=SCOPE,
                    principal=other_scope,
                    document_store=doc_store,
                    llm_call=llm_call,
                    model_id='test-model',
                    actor='other',
                )
            )
        assert scope_error.value.status_code == 403

        result = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=llm_call,
                model_id='test-model',
                actor='broad',
            )
        )
        assert result.status is QuestionGenerationStatus.SUCCEEDED
        assert calls['n'] == 1

        assert (
            get_question_generation(
                repository,
                result.generation_id,
                graph_scope=SCOPE,
                principal=narrow,
                document_store=doc_store,
            )
            is None
        )
        assert (
            get_question_generation_by_pair(
                repository,
                pair.pair_id,
                plan_id=plan.plan_id,
                graph_scope=SCOPE,
                principal=narrow,
                document_store=doc_store,
            )
            is None
        )
        assert (
            list_question_generations(
                repository,
                graph_scope=SCOPE,
                principal=narrow,
                document_store=doc_store,
            )
            == []
        )
        # Omitting graph_scope derives the principal's allowed scopes instead
        # of returning every scope in the ledger.
        assert (
            list_question_generations(
                repository,
                principal=narrow,
                document_store=doc_store,
            )
            == []
        )
        assert (
            get_question_generation(
                repository,
                result.generation_id,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
            )
            is not None
        )
        assert (
            len(
                list_question_generations(
                    repository,
                    graph_scope=SCOPE,
                    principal=broad,
                    document_store=doc_store,
                )
            )
            == 1
        )

        # The cached succeeded result must not be returned once corpus access
        # is revoked, and generation must not call the provider again.
        with pytest.raises(QuestionGenerationNotFoundError):
            asyncio.run(
                _generate_pair(
                    repository,
                    pair,
                    graph_scope=SCOPE,
                    principal=narrow,
                    document_store=doc_store,
                    llm_call=llm_call,
                    model_id='test-model',
                    actor='narrow',
                )
            )
        assert calls['n'] == 1
    finally:
        repository.close()


def test_plan_report_reports_ineligible_and_budget_truncated_pairs(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain_ok = _make_accepted_chain(repository)
        chain_bad = _make_draft_chain(repository)
        snap1 = _make_snapshot(repository)
        snap2 = _make_snapshot(repository)
        plan = _plan(repository, [chain_ok, chain_bad], [snap1, snap2], budget=1)
        assert plan.total_combinations == 4
        assert plan.schedulable_count == 1
        statuses = [entry.status for entry in plan.entries]
        assert statuses.count(CombinationStatus.ELIGIBLE) == 1
        assert statuses.count(CombinationStatus.INELIGIBLE) == 2
        assert statuses.count(CombinationStatus.BUDGET_TRUNCATED) == 1

        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        report = asyncio.run(
            _plan_report(
                repository,
                plan.plan_id,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert calls['n'] == 1
        assert report.total_combinations == 4
        assert report.schedulable_count == 1
        assert report.eligible_count == 1
        assert report.succeeded_count == 1
        assert report.failed_count == 3
        assert report.ineligible_count == 2
        assert report.budget_truncated_count == 1
        assert report.coverage_exhaustive is False
        assert report.non_exhaustive is True
        assert len(report.results) == 4
        assert len(report.pair_outcomes) == 4
        assert len(report.failed_pair_ids) == 3
        assert len(report.uncovered_pair_ids) == 3
        assert report.failure_reasons
        assert any('not accepted for generation' in reason for reason in report.failure_reasons)
        assert any('budget' in reason for reason in report.failure_reasons)
        failed = [
            result for result in report.results if result.status is QuestionGenerationStatus.FAILED
        ]
        assert len(failed) == 3
        for result in failed:
            assert result.question is None
            assert result.reason
            assert result.review_status is QuestionReviewStatus.NOT_GENERATABLE
            assert result.export_eligible is False
        outcomes_by_pair = {outcome.pair_id: outcome for outcome in report.pair_outcomes}
        for entry in plan.entries:
            outcome = outcomes_by_pair[entry.pair_id]
            assert outcome.combination_status is entry.status
            if entry.status is not CombinationStatus.ELIGIBLE:
                assert outcome.reason

        listed = asyncio.run(
            _generate_plan(
                repository,
                plan.plan_id,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert len(listed) == 4
        assert calls['n'] == 1
    finally:
        repository.close()


def test_generated_question_validation_rejects_invalid_and_duplicate(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snap1 = _make_snapshot(repository)
        snap2 = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snap1, snap2])
        pair1, pair2 = plan.entries
        responses = iter(
            [
                '答案：这是分析过程',
                VALID_QUESTION,
            ]
        )

        async def llm_call(prompt: str) -> str:
            return next(responses)

        invalid = asyncio.run(
            _generate_pair(
                repository,
                pair1,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert invalid.status is QuestionGenerationStatus.FAILED
        assert invalid.question is None
        assert invalid.validated is False
        assert invalid.validation_errors
        assert invalid.review_status is QuestionReviewStatus.NOT_GENERATABLE
        assert invalid.export_eligible is False
        assert invalid.reason is not None
        assert 'generated question validation failed' in invalid.reason

        succeeded = asyncio.run(
            _generate_pair(
                repository,
                pair1,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert succeeded.status is QuestionGenerationStatus.SUCCEEDED
        assert succeeded.question == VALID_QUESTION

        async def duplicate_llm(prompt: str) -> str:
            return VALID_QUESTION

        duplicate = asyncio.run(
            _generate_pair(
                repository,
                pair2,
                graph_scope=SCOPE,
                llm_call=duplicate_llm,
                model_id='test-model',
                actor='tester',
            )
        )
        assert duplicate.status is QuestionGenerationStatus.FAILED
        assert any('duplicate' in error for error in duplicate.validation_errors)
        assert duplicate.review_status is QuestionReviewStatus.NOT_GENERATABLE
        assert duplicate.export_eligible is False

        assert validate_generated_question(VALID_QUESTION) == []
        assert validate_generated_question('') == ['question must not be empty']
        assert any(
            'phrased as a question' in error
            for error in validate_generated_question('不是问题的陈述。')
        )
    finally:
        repository.close()


def test_review_gating_edit_and_export_eligibility(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        doc_store = _document_store()
        broad = _principal(subject='broad', corpus_ids={CORPUS_ID})
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot], principal=broad, document_store=doc_store)
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return VALID_QUESTION

        generated = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=llm_call,
                model_id='test-model',
                actor='broad',
            )
        )
        assert generated.status is QuestionGenerationStatus.SUCCEEDED
        assert generated.export_eligible is False

        approved = review_question_generation(
            repository,
            generated.generation_id,
            decision='approved',
            actor='reviewer-1',
            reason='looks good',
            expected_revision=generated.revision,
            graph_scope=SCOPE,
            principal=broad,
            document_store=doc_store,
        )
        assert approved.review_status is QuestionReviewStatus.APPROVED
        assert approved.export_eligible is True
        assert approved.reviewed_by == 'reviewer-1'
        assert approved.reviewed_at is not None
        assert len(approved.review_history) == 1

        with pytest.raises(QuestionGenerationConflictError):
            review_question_generation(
                repository,
                generated.generation_id,
                decision='approved',
                actor='reviewer-1',
                expected_revision=generated.revision,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
            )

        edited_question = '如何在该山地场景和补给限制下完成既定目标？'
        edited = review_question_generation(
            repository,
            generated.generation_id,
            decision='approved',
            actor='reviewer-2',
            question=edited_question,
            reason='clarified wording',
            expected_revision=approved.revision,
            graph_scope=SCOPE,
            principal=broad,
            document_store=doc_store,
        )
        assert edited.question == edited_question
        assert edited.original_question == VALID_QUESTION
        assert edited.review_status is QuestionReviewStatus.APPROVED
        assert edited.export_eligible is True
        assert edited.revision == approved.revision + 1
        assert edited.review_history[-1].previous_question == VALID_QUESTION
        assert edited.review_history[-1].new_question == edited_question

        rejected = review_question_generation(
            repository,
            generated.generation_id,
            decision='rejected',
            actor='reviewer-2',
            reason='evidence does not support wording',
            expected_revision=edited.revision,
            graph_scope=SCOPE,
            principal=broad,
            document_store=doc_store,
        )
        assert rejected.review_status is QuestionReviewStatus.REJECTED
        assert rejected.export_eligible is False
        assert rejected.review_reason == 'evidence does not support wording'

        with pytest.raises(ValueError, match='reason'):
            review_question_generation(
                repository,
                generated.generation_id,
                decision='rejected',
                actor='reviewer-2',
                expected_revision=rejected.revision,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
            )
    finally:
        repository.close()


def test_blocked_validation_preserves_approved_successful_generation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        doc_store = _document_store()
        broad = _principal(subject='broad', corpus_ids={CORPUS_ID})
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot], principal=broad, document_store=doc_store)
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return VALID_QUESTION

        generated = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=llm_call,
                model_id='test-model',
                actor='broad',
            )
        )
        approved = review_question_generation(
            repository,
            generated.generation_id,
            decision='approved',
            actor='reviewer-1',
            reason='looks good',
            expected_revision=generated.revision,
            graph_scope=SCOPE,
            principal=broad,
            document_store=doc_store,
        )
        assert approved.review_status is QuestionReviewStatus.APPROVED
        assert approved.export_eligible is True
        before = repository._connection.execute(
            'SELECT payload, updated_at, status, review_status '
            'FROM chain_scenario_question_generations '
            'WHERE plan_id = ? AND pair_id = ?',
            (str(plan.plan_id), str(pair.pair_id)),
        ).fetchone()
        assert before is not None

        # Taking the template version out of service blocks new generation
        # validation without deleting the historical approved success.
        repository.set_template_status(
            snapshot.template_id,
            snapshot.template_version,
            TemplateStatus.INACTIVE,
            actor='tester',
        )
        calls = {'n': 0}

        async def blocked_llm(prompt: str) -> str:
            calls['n'] += 1
            return '不应被调用的生成问题？'

        preserved = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=blocked_llm,
                model_id='test-model',
                actor='broad',
            )
        )
        assert calls['n'] == 0
        assert preserved.generation_id == approved.generation_id
        assert preserved.status is QuestionGenerationStatus.SUCCEEDED
        assert preserved.question == VALID_QUESTION
        assert preserved.review_status is QuestionReviewStatus.APPROVED
        assert preserved.review_history == approved.review_history

        after = repository._connection.execute(
            'SELECT payload, updated_at, status, review_status '
            'FROM chain_scenario_question_generations '
            'WHERE plan_id = ? AND pair_id = ?',
            (str(plan.plan_id), str(pair.pair_id)),
        ).fetchone()
        assert after['payload'] == before['payload']
        assert after['updated_at'] == before['updated_at']
        assert after['status'] == 'succeeded'
        assert after['review_status'] == 'approved'

        # If current authorization cannot return the historical payload, return
        # only an unpersisted safe diagnostic and leave the row untouched.
        narrow = _principal(subject='narrow', corpus_ids=set())
        safe_blocked = question_generation_module._failed_skeleton(
            pair=pair,
            scope=SCOPE,
            reason='scenario template version is not published',
        )
        hidden_diagnostic = question_generation_module._store_failed_atomic(
            repository,
            safe_blocked,
            actor='narrow',
            force=False,
            principal=narrow,
            document_store=doc_store,
        )
        assert hidden_diagnostic.status is QuestionGenerationStatus.FAILED
        assert hidden_diagnostic.question is None
        assert hidden_diagnostic.review_status is QuestionReviewStatus.NOT_GENERATABLE
        assert hidden_diagnostic.export_eligible is False
        assert hidden_diagnostic.evidence == []
        assert hidden_diagnostic.chain_snapshot is None
        still_before = repository._connection.execute(
            'SELECT payload, status FROM chain_scenario_question_generations '
            'WHERE plan_id = ? AND pair_id = ?',
            (str(plan.plan_id), str(pair.pair_id)),
        ).fetchone()
        assert still_before['payload'] == before['payload']
        assert still_before['status'] == 'succeeded'

        forced = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=blocked_llm,
                model_id='test-model',
                actor='broad',
                force=True,
            )
        )
        assert calls['n'] == 0
        assert forced.status is QuestionGenerationStatus.FAILED
        assert forced.question is None
        assert forced.original_question == VALID_QUESTION
        assert forced.review_history == approved.review_history
        assert forced.review_status is QuestionReviewStatus.NOT_GENERATABLE
    finally:
        repository.close()


def test_provider_error_reason_is_redacted_before_persist_and_return(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
        secret = 'sk-live-SECRET-TOKEN-abc123'
        sensitive_text = 'CONFIDENTIAL_SOURCE_DOCUMENT_SENTENCE_XYZ'

        async def failing_llm(prompt: str) -> str:
            raise RuntimeError(
                f'provider failure Authorization: Bearer {secret}; request_source={sensitive_text}'
            )

        result = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                llm_call=failing_llm,
                model_id='test-model',
                actor='tester',
            )
        )
        assert result.status is QuestionGenerationStatus.FAILED
        assert result.reason is not None
        assert result.reason.startswith(
            'Graphiti generation failed [GEN_QUESTION_GENERATION_FAILED]'
        )
        result_json = result.model_dump_json()
        assert secret not in result_json
        assert sensitive_text not in result_json

        stored_row = repository._connection.execute(
            'SELECT payload FROM chain_scenario_question_generations '
            'WHERE plan_id = ? AND pair_id = ?',
            (str(plan.plan_id), str(pair.pair_id)),
        ).fetchone()
        assert stored_row is not None
        assert secret not in stored_row['payload']
        assert sensitive_text not in stored_row['payload']
        audit_rows = repository._connection.execute(
            'SELECT details_json FROM audit_events'
        ).fetchall()
        audit_text = '\n'.join(row['details_json'] for row in audit_rows)
        assert secret not in audit_text
        assert sensitive_text not in audit_text

        reloaded = get_question_generation(
            repository,
            result.generation_id,
            graph_scope=SCOPE,
            document_store=_document_store(),
        )
        assert reloaded is not None
        assert secret not in reloaded.model_dump_json()
        assert sensitive_text not in reloaded.model_dump_json()
        assert reloaded.reason == result.reason
    finally:
        repository.close()


def test_review_rejects_failed_generation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _make_draft_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return VALID_QUESTION

        failed = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert failed.status is QuestionGenerationStatus.FAILED
        with pytest.raises(QuestionGenerationConflictError):
            review_question_generation(
                repository,
                failed.generation_id,
                decision='approved',
                actor='reviewer-1',
                graph_scope=SCOPE,
            )
    finally:
        repository.close()


def test_stale_pair_only_generation_schema_migrates_to_composite_key(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    repository = BusinessRepository(database_path)
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
    finally:
        repository.close()

    old_payload = {
        'generation_id': str(uuid4()),
        'pair_id': str(pair.pair_id),
        'plan_id': str(plan.plan_id),
        'graph_scope': SCOPE,
        'chain_id': str(pair.chain_id),
        'chain_version': pair.chain_version,
        'chain_evidence_fingerprint': pair.chain_evidence_fingerprint,
        'scenario_id': str(pair.scenario_id),
        'scenario_snapshot_version': pair.scenario_snapshot_version,
        'scenario_content_hash': pair.scenario_content_hash,
        'status': 'failed',
        'reason': 'legacy failed row',
        'created_at': pair.created_at.isoformat(),
        'updated_at': pair.created_at.isoformat(),
    }
    connection = sqlite3.connect(database_path)
    try:
        connection.execute('DROP TABLE chain_scenario_question_generations')
        connection.execute(
            """
            CREATE TABLE chain_scenario_question_generations (
                generation_id TEXT NOT NULL PRIMARY KEY,
                pair_id TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                graph_scope TEXT NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (pair_id) REFERENCES scenario_chain_pairs (pair_id)
            )
            """
        )
        connection.execute('PRAGMA foreign_keys = OFF')
        connection.execute(
            'INSERT INTO chain_scenario_question_generations '
            '(generation_id, pair_id, plan_id, graph_scope, payload, status, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (
                old_payload['generation_id'],
                old_payload['pair_id'],
                old_payload['plan_id'],
                old_payload['graph_scope'],
                json.dumps(old_payload),
                old_payload['status'],
                old_payload['created_at'],
                old_payload['updated_at'],
            ),
        )
        connection.commit()
    finally:
        connection.close()

    migrated = BusinessRepository(database_path)
    try:
        fk_rows = [
            row
            for row in migrated._connection.execute(
                'PRAGMA foreign_key_list(chain_scenario_question_generations)'
            ).fetchall()
            if row['table'] == 'scenario_chain_pairs'
        ]
        fk_rows.sort(key=lambda row: row['seq'])
        assert [row['from'] for row in fk_rows] == ['plan_id', 'pair_id']
        assert [row['to'] for row in fk_rows] == ['plan_id', 'pair_id']
        unique_indexes = []
        for index_row in migrated._connection.execute(
            'PRAGMA index_list(chain_scenario_question_generations)'
        ).fetchall():
            if not index_row['unique']:
                continue
            index_name = index_row['name']
            unique_indexes.append(
                [
                    column['name']
                    for column in sorted(
                        migrated._connection.execute(
                            f'PRAGMA index_info({index_name!r})'
                        ).fetchall(),
                        key=lambda column: column['seqno'],
                    )
                ]
            )
        assert ['plan_id', 'pair_id'] in unique_indexes
        row = migrated._connection.execute(
            'SELECT generation_id, review_status FROM chain_scenario_question_generations'
        ).fetchone()
        assert row['generation_id'] == old_payload['generation_id']
        assert row['review_status'] == 'needs_review'
        with pytest.raises(sqlite3.IntegrityError):
            migrated._connection.execute(
                'INSERT INTO chain_scenario_question_generations '
                '(generation_id, plan_id, pair_id, graph_scope, payload, status, review_status, '
                'created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    str(uuid4()),
                    str(pair.plan_id),
                    str(pair.pair_id),
                    SCOPE,
                    json.dumps(old_payload),
                    'failed',
                    'needs_review',
                    pair.created_at.isoformat(),
                    pair.created_at.isoformat(),
                ),
            )
        with pytest.raises(sqlite3.IntegrityError):
            migrated._connection.execute(
                'INSERT INTO chain_scenario_question_generations '
                '(generation_id, plan_id, pair_id, graph_scope, payload, status, review_status, '
                'created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    str(uuid4()),
                    str(pair.plan_id),
                    str(uuid4()),
                    SCOPE,
                    json.dumps(old_payload),
                    'failed',
                    'needs_review',
                    pair.created_at.isoformat(),
                    pair.created_at.isoformat(),
                ),
            )
    finally:
        migrated.close()


def test_question_generation_migration_uses_version_15_with_reserved_ledger(tmp_path) -> None:
    reserved = {
        12: '2026-01-01T00:00:12+00:00',
        13: '2026-01-01T00:00:13+00:00',
        14: '2026-01-01T00:00:14+00:00',
    }
    other_migrations_first = str(tmp_path / 'other-first.db')
    connection = sqlite3.connect(other_migrations_first)
    try:
        connection.execute(
            'CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)'
        )
        connection.executemany(
            'INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)',
            [(version, applied_at) for version, applied_at in reserved.items()],
        )
        connection.commit()
    finally:
        connection.close()

    repository = BusinessRepository(other_migrations_first)
    try:
        migrations = repository._connection.execute(
            'SELECT version, applied_at FROM schema_migrations ORDER BY version'
        ).fetchall()
        assert [row['version'] for row in migrations] == list(range(1, 16))
        applied = {row['version']: row['applied_at'] for row in migrations}
        for version, applied_at in reserved.items():
            assert applied[version] == applied_at
        assert repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'chain_scenario_question_generations'"
        ).fetchone()
    finally:
        repository.close()

    question_generation_first = str(tmp_path / 'question-generation-first.db')
    repository = BusinessRepository(question_generation_first)
    try:
        versions = [
            row['version']
            for row in repository._connection.execute(
                'SELECT version FROM schema_migrations ORDER BY version'
            ).fetchall()
        ]
        assert versions == [*range(1, 12), 15]
        assert 12 not in versions
        assert 13 not in versions
        assert 14 not in versions
        applied_15 = repository._connection.execute(
            'SELECT applied_at FROM schema_migrations WHERE version = 15'
        ).fetchone()['applied_at']
        repository._connection.executemany(
            'INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)',
            [(version, applied_at) for version, applied_at in reserved.items()],
        )
        repository._connection.commit()
    finally:
        repository.close()

    reopened = BusinessRepository(question_generation_first)
    try:
        migrations = reopened._connection.execute(
            'SELECT version, applied_at FROM schema_migrations ORDER BY version'
        ).fetchall()
        assert [row['version'] for row in migrations] == list(range(1, 16))
        applied = {row['version']: row['applied_at'] for row in migrations}
        assert applied[15] == applied_15
        for version, applied_at in reserved.items():
            assert applied[version] == applied_at
    finally:
        reopened.close()


def test_stacked_ledger_with_actor_migrations_12_13_and_question_generation_15(
    tmp_path,
) -> None:
    database_path = str(tmp_path / 'stacked.db')
    stacked = {
        9: '2026-01-01T00:00:09+00:00',
        10: '2026-01-01T00:00:10+00:00',
        11: '2026-01-01T00:00:11+00:00',
        12: '2026-01-01T00:00:12+00:00',
        13: '2026-01-01T00:00:13+00:00',
    }
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            'CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)'
        )
        connection.executemany(
            'INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)',
            [(version, applied_at) for version, applied_at in stacked.items()],
        )
        # #515 migrations 12-13 rebuild these tables to replace the legacy
        # inline global idempotency_key UNIQUE with actor-scoped uniqueness.
        connection.execute(
            """
            CREATE TABLE business_model_call_admissions (
                admission_id TEXT PRIMARY KEY,
                idempotency_key TEXT,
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
            )
            """
        )
        connection.execute(
            'CREATE UNIQUE INDEX business_model_call_admissions_actor_key_scope '
            'ON business_model_call_admissions(actor_subject, operation, idempotency_key) '
            'WHERE idempotency_key IS NOT NULL'
        )
        connection.execute(
            """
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
            )
            """
        )
        connection.execute(
            'CREATE UNIQUE INDEX dataset_tasks_idempotency_actor_scope '
            "ON dataset_tasks(COALESCE(idempotency_actor, ''), task_type, idempotency_key) "
            'WHERE idempotency_key IS NOT NULL'
        )
        connection.execute(
            'INSERT INTO business_model_call_admissions '
            '(admission_id, idempotency_key, actor_subject, operation, request_hash, '
            'resource_ref, status, outcome, lease_token, created_at, updated_at, expires_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                'old-admission',
                'shared-key',
                'actor-a',
                'question_generation',
                'a' * 64,
                'resource',
                'completed',
                '{}',
                'token',
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00',
                '2026-01-02T00:00:00+00:00',
            ),
        )
        connection.commit()
    finally:
        connection.close()

    repository = BusinessRepository(database_path)
    try:
        migrations = repository._connection.execute(
            'SELECT version, applied_at FROM schema_migrations ORDER BY version'
        ).fetchall()
        assert [row['version'] for row in migrations] == [*range(1, 14), 15]
        applied = {row['version']: row['applied_at'] for row in migrations}
        for version, applied_at in stacked.items():
            assert applied[version] == applied_at
        assert 14 not in applied
        assert 15 in applied

        admissions_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' "
            "AND name = 'business_model_call_admissions'"
        ).fetchone()['sql']
        assert 'idempotency_key TEXT UNIQUE' not in admissions_sql
        assert (
            repository._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'business_model_call_admissions_actor_key_scope'"
            ).fetchone()
            is not None
        )
        tasks_sql = repository._connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'dataset_tasks'"
        ).fetchone()['sql']
        assert 'idempotency_key TEXT UNIQUE' not in tasks_sql
        assert (
            repository._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'dataset_tasks_idempotency_actor_scope'"
            ).fetchone()
            is not None
        )
        repository._connection.execute(
            'INSERT INTO business_model_call_admissions '
            '(admission_id, idempotency_key, actor_subject, operation, request_hash, '
            'resource_ref, status, outcome, lease_token, created_at, updated_at, expires_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
            (
                'new-admission',
                'shared-key',
                'actor-b',
                'question_generation',
                'b' * 64,
                'resource',
                'completed',
                '{}',
                'token',
                '2026-01-01T00:00:00+00:00',
                '2026-01-01T00:00:00+00:00',
                '2026-01-02T00:00:00+00:00',
            ),
        )
        repository._connection.commit()
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM business_model_call_admissions'
            ).fetchone()[0]
            == 2
        )
        assert repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'chain_scenario_question_generations'"
        ).fetchone()
    finally:
        repository.close()


def test_legacy_pair_and_generation_tables_migrate_together(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    repository = BusinessRepository(database_path)
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
    finally:
        repository.close()

    legacy_generation_id = str(uuid4())
    legacy_payload = {
        'generation_id': legacy_generation_id,
        'pair_id': str(pair.pair_id),
        'plan_id': str(plan.plan_id),
        'graph_scope': SCOPE,
        'chain_id': str(pair.chain_id),
        'chain_version': pair.chain_version,
        'chain_evidence_fingerprint': pair.chain_evidence_fingerprint,
        'scenario_id': str(pair.scenario_id),
        'scenario_snapshot_version': pair.scenario_snapshot_version,
        'scenario_content_hash': pair.scenario_content_hash,
        'status': 'failed',
        'reason': 'legacy failed row',
        'created_at': pair.created_at.isoformat(),
        'updated_at': pair.created_at.isoformat(),
    }
    connection = sqlite3.connect(database_path)
    try:
        connection.execute('PRAGMA foreign_keys = OFF')
        for trigger in (
            'immutable_scenario_chain_pairs_update',
            'immutable_scenario_chain_pairs_delete',
            'immutable_question_generation_identity_update',
        ):
            connection.execute(f'DROP TRIGGER IF EXISTS {trigger}')
        connection.execute('DROP TABLE chain_scenario_question_generations')
        connection.execute(
            'ALTER TABLE scenario_chain_pairs RENAME TO scenario_chain_pairs_current'
        )
        connection.execute(
            """
            CREATE TABLE scenario_chain_pairs (
                pair_id TEXT NOT NULL PRIMARY KEY,
                plan_id TEXT NOT NULL,
                graph_scope TEXT NOT NULL,
                chain_id TEXT NOT NULL,
                chain_version INTEGER NOT NULL,
                scenario_id TEXT NOT NULL,
                scenario_snapshot_version INTEGER NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (plan_id) REFERENCES combination_plans (plan_id)
            )
            """
        )
        connection.execute(
            'INSERT INTO scenario_chain_pairs '
            '(pair_id, plan_id, graph_scope, chain_id, chain_version, scenario_id, '
            'scenario_snapshot_version, payload, created_at) '
            'SELECT pair_id, plan_id, graph_scope, chain_id, chain_version, scenario_id, '
            'scenario_snapshot_version, payload, created_at FROM scenario_chain_pairs_current'
        )
        connection.execute('DROP TABLE scenario_chain_pairs_current')
        connection.execute(
            """
            CREATE TABLE chain_scenario_question_generations (
                generation_id TEXT NOT NULL PRIMARY KEY,
                pair_id TEXT NOT NULL,
                plan_id TEXT NOT NULL,
                graph_scope TEXT NOT NULL,
                payload TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (pair_id) REFERENCES scenario_chain_pairs (pair_id)
            )
            """
        )
        connection.execute(
            'INSERT INTO chain_scenario_question_generations '
            '(generation_id, pair_id, plan_id, graph_scope, payload, status, created_at, updated_at) '
            'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
            (
                legacy_generation_id,
                str(pair.pair_id),
                str(plan.plan_id),
                SCOPE,
                json.dumps(legacy_payload),
                'failed',
                pair.created_at.isoformat(),
                pair.created_at.isoformat(),
            ),
        )
        connection.commit()
    finally:
        connection.close()

    migrated = BusinessRepository(database_path)
    try:
        pair_pk = [
            row['name']
            for row in sorted(
                (
                    row
                    for row in migrated._connection.execute(
                        'PRAGMA table_info(scenario_chain_pairs)'
                    )
                    if row['pk']
                ),
                key=lambda row: row['pk'],
            )
        ]
        assert pair_pk == ['plan_id', 'pair_id']
        fk_rows = [
            row
            for row in migrated._connection.execute(
                'PRAGMA foreign_key_list(chain_scenario_question_generations)'
            ).fetchall()
            if row['table'] == 'scenario_chain_pairs'
        ]
        fk_rows.sort(key=lambda row: row['seq'])
        assert [row['from'] for row in fk_rows] == ['plan_id', 'pair_id']
        assert [row['to'] for row in fk_rows] == ['plan_id', 'pair_id']
        row = migrated._connection.execute(
            'SELECT generation_id, review_status FROM chain_scenario_question_generations'
        ).fetchone()
        assert row['generation_id'] == legacy_generation_id
        assert row['review_status'] == 'needs_review'
        legacy_table = migrated._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'legacy_chain_scenario_question_generations'"
        ).fetchone()
        assert legacy_table is None
    finally:
        migrated.close()


def test_duplicate_detection_scopes_existing_questions_by_visible_corpus(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        corpus_a = 'corpus-a'
        corpus_b = 'corpus-b'
        doc_store = FakeDocumentStore(
            [
                _document('doc-a', corpus_id=corpus_a),
                _document('doc-b', corpus_id=corpus_b),
            ]
        )
        broad = _principal(subject='broad', corpus_ids={corpus_a, corpus_b})
        narrow = _principal(subject='narrow', corpus_ids={corpus_a})
        chain_b = _make_accepted_chain_with_evidence(
            repository, [_evidence(source_id='chunk-b', document_id='doc-b')]
        )
        snapshot_b = _make_snapshot(repository)
        plan_b = _plan(
            repository,
            [chain_b],
            [snapshot_b],
            principal=broad,
            document_store=doc_store,
        )
        pair_b = plan_b.entries[0]

        async def broad_llm(prompt: str) -> str:
            return VALID_QUESTION

        broad_result = asyncio.run(
            _generate_pair(
                repository,
                pair_b,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=broad_llm,
                model_id='test-model',
                actor='broad',
            )
        )
        assert broad_result.status is QuestionGenerationStatus.SUCCEEDED

        chain_a = _make_accepted_chain_with_evidence(
            repository, [_evidence(source_id='chunk-a', document_id='doc-a')]
        )
        snapshot_a1 = _make_snapshot(repository)
        snapshot_a2 = _make_snapshot(repository)
        plan_a = _plan(
            repository,
            [chain_a],
            [snapshot_a1, snapshot_a2],
            principal=narrow,
            document_store=doc_store,
        )
        pair_a1, pair_a2 = plan_a.entries
        calls = {'n': 0}

        async def narrow_llm(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        visible_result = asyncio.run(
            _generate_pair(
                repository,
                pair_a1,
                graph_scope=SCOPE,
                principal=narrow,
                document_store=doc_store,
                llm_call=narrow_llm,
                model_id='test-model',
                actor='narrow',
            )
        )
        assert visible_result.status is QuestionGenerationStatus.SUCCEEDED
        assert calls['n'] == 1

        duplicate_result = asyncio.run(
            _generate_pair(
                repository,
                pair_a2,
                graph_scope=SCOPE,
                principal=narrow,
                document_store=doc_store,
                llm_call=narrow_llm,
                model_id='test-model',
                actor='narrow',
            )
        )
        assert duplicate_result.status is QuestionGenerationStatus.FAILED
        assert duplicate_result.reason is not None
        assert 'duplicates an existing question' in duplicate_result.reason
    finally:
        repository.close()


def test_restricted_reads_apply_principal_and_explicit_allowed_corpora(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        corpus_a = 'corpus-a'
        corpus_b = 'corpus-b'
        doc_store = FakeDocumentStore([_document('doc-b', corpus_id=corpus_b)])
        admin = _principal(
            subject='admin',
            roles={BusinessRole.DATA_ADMIN},
            corpus_ids={corpus_b},
        )
        chain = _make_accepted_chain_with_evidence(
            repository, [_evidence(source_id='chunk-b', document_id='doc-b')]
        )
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot], principal=admin, document_store=doc_store)
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return VALID_QUESTION

        result = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=admin,
                document_store=doc_store,
                llm_call=llm_call,
                model_id='test-model',
                actor='admin',
            )
        )
        assert result.status is QuestionGenerationStatus.SUCCEEDED

        assert (
            get_question_generation(
                repository,
                result.generation_id,
                graph_scope=SCOPE,
                principal=admin,
                document_store=doc_store,
                allowed_corpus_ids={corpus_a},
            )
            is None
        )
        assert (
            get_question_generation_by_pair(
                repository,
                pair.pair_id,
                plan_id=plan.plan_id,
                graph_scope=SCOPE,
                principal=admin,
                document_store=doc_store,
                allowed_corpus_ids={corpus_a},
            )
            is None
        )
        assert (
            list_question_generations(
                repository,
                graph_scope=SCOPE,
                principal=admin,
                document_store=doc_store,
                allowed_corpus_ids={corpus_a},
            )
            == []
        )
        assert (
            get_question_generation(
                repository,
                result.generation_id,
                graph_scope=SCOPE,
                principal=admin,
                document_store=doc_store,
                allowed_corpus_ids={corpus_b},
            )
            is not None
        )
        assert (
            len(
                list_question_generations(
                    repository,
                    graph_scope=SCOPE,
                    principal=admin,
                    document_store=doc_store,
                    allowed_corpus_ids={corpus_b},
                )
            )
            == 1
        )

        restricted = _principal(subject='restricted', corpus_ids={corpus_a})
        assert (
            get_question_generation(
                repository,
                result.generation_id,
                graph_scope=SCOPE,
                principal=restricted,
                document_store=doc_store,
            )
            is None
        )
        assert (
            list_question_generations(
                repository,
                graph_scope=SCOPE,
                principal=restricted,
                document_store=doc_store,
            )
            == []
        )
        explicit_narrow = _principal(subject='narrowed', corpus_ids={corpus_a, corpus_b})
        assert (
            get_question_generation(
                repository,
                result.generation_id,
                graph_scope=SCOPE,
                principal=explicit_narrow,
                document_store=doc_store,
                allowed_corpus_ids={corpus_a},
            )
            is None
        )
        assert (
            get_question_generation_by_pair(
                repository,
                pair.pair_id,
                plan_id=plan.plan_id,
                graph_scope=SCOPE,
                principal=explicit_narrow,
                document_store=doc_store,
                allowed_corpus_ids={corpus_a},
            )
            is None
        )
        assert (
            list_question_generations(
                repository,
                graph_scope=SCOPE,
                principal=explicit_narrow,
                document_store=doc_store,
                allowed_corpus_ids={corpus_a},
            )
            == []
        )
    finally:
        repository.close()


def test_evidence_validation_fails_closed_and_rejects_forged_refs(tmp_path) -> None:
    # A document-backed chain cannot be verified without a document store.
    repository = BusinessRepository(str(tmp_path / 'no-store.db'))
    try:
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        result = asyncio.run(
            generate_question_for_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert result.status is QuestionGenerationStatus.FAILED
        assert result.reason is not None
        assert 'cannot be verified without a document store' in result.reason
        assert calls['n'] == 0
    finally:
        repository.close()

    # Non-scenario evidence without document_id is rejected.
    repository = BusinessRepository(str(tmp_path / 'no-document-id.db'))
    try:
        evidence = EvidenceRef(
            kind='graph_edge',
            source_id='edge-without-document',
            excerpt='relation fact',
        )
        chain = _make_accepted_chain_with_evidence(repository, [evidence])
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        result = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                document_store=_document_store(),
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert result.status is QuestionGenerationStatus.FAILED
        assert result.reason is not None
        assert 'verifiable document_id' in result.reason
        assert calls['n'] == 0
    finally:
        repository.close()

    # A missing document reference is rejected.
    repository = BusinessRepository(str(tmp_path / 'missing-document.db'))
    try:
        evidence = _evidence(document_id='missing-doc', source_id='chunk-missing')
        chain = _make_accepted_chain_with_evidence(repository, [evidence])
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        result = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                document_store=_document_store(),
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert result.status is QuestionGenerationStatus.FAILED
        assert result.reason is not None
        assert 'not visible' in result.reason or 'not retrievable' in result.reason
        assert calls['n'] == 0
        direct_errors = question_generation_module._validate_evidence_visibility(
            [evidence],
            graph_scope=SCOPE,
            scenario=snapshot,
            document_store=_document_store(),
            allowed_corpus_ids=None,
        )
        assert 'evidence document is not retrievable' in direct_errors
    finally:
        repository.close()

    # Scenario-field references must match exact frozen paths/excerpts.
    repository = BusinessRepository(str(tmp_path / 'scenario-field.db'))
    try:
        snapshot = _make_snapshot(repository)
        valid_reference = scenario_field_evidence(snapshot)[0]
        forged_excerpt = EvidenceRef(
            kind='scenario_field',
            source_id=valid_reference.source_id,
            field_path=valid_reference.field_path,
            excerpt='forged excerpt',
        )
        forged_path = EvidenceRef(
            kind='scenario_field',
            source_id=scenario_field_source_id(snapshot, '/forged'),
            field_path='/forged',
            excerpt=valid_reference.excerpt,
        )
        errors = question_generation_module._validate_evidence_visibility(
            [forged_excerpt, forged_path],
            graph_scope=SCOPE,
            scenario=snapshot,
            document_store=None,
            allowed_corpus_ids=None,
        )
        assert (
            errors.count('scenario_field evidence does not match the frozen scenario snapshot') == 2
        )
        assert question_generation_module._validate_evidence_visibility(
            [{'kind': 'bogus'}],
            graph_scope=SCOPE,
            scenario=snapshot,
            document_store=None,
            allowed_corpus_ids=None,
        ) == ['evidence reference is invalid']
        chain = _make_accepted_chain_with_evidence(repository, [forged_excerpt])
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]
        calls = {'n': 0}

        async def llm_call(prompt: str) -> str:
            calls['n'] += 1
            return VALID_QUESTION

        result = asyncio.run(
            generate_question_for_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert result.status is QuestionGenerationStatus.FAILED
        assert result.reason is not None
        assert 'scenario_field evidence does not match' in result.reason
        assert calls['n'] == 0
    finally:
        repository.close()

    # Valid scenario-field-only evidence is verifiable without a document store.
    repository = BusinessRepository(str(tmp_path / 'valid-scenario-field.db'))
    try:
        snapshot = _make_snapshot(repository)
        valid_reference = scenario_field_evidence(snapshot)[0]
        chain = _make_accepted_chain_with_evidence(repository, [valid_reference])
        plan = _plan(repository, [chain], [snapshot])
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return VALID_QUESTION

        result = asyncio.run(
            generate_question_for_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                llm_call=llm_call,
                model_id='test-model',
                actor='tester',
            )
        )
        assert result.status is QuestionGenerationStatus.SUCCEEDED
        assert result.question == VALID_QUESTION
    finally:
        repository.close()


def test_review_cannot_overwrite_failed_status_and_transitions_bump_revision(
    tmp_path, monkeypatch
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        doc_store = _document_store()
        broad = _principal(subject='broad', corpus_ids={CORPUS_ID})
        chain = _make_accepted_chain(repository)
        snapshot = _make_snapshot(repository)
        plan = _plan(repository, [chain], [snapshot], principal=broad, document_store=doc_store)
        pair = plan.entries[0]

        async def llm_call(prompt: str) -> str:
            return VALID_QUESTION

        generated = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=llm_call,
                model_id='test-model',
                actor='broad',
            )
        )
        assert generated.status is QuestionGenerationStatus.SUCCEEDED
        initial_revision = generated.revision

        repository.set_template_status(
            snapshot.template_id,
            snapshot.template_version,
            TemplateStatus.INACTIVE,
            actor='tester',
        )
        blocked = asyncio.run(
            generate_question_for_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=llm_call,
                model_id='test-model',
                actor='broad',
                force=True,
            )
        )
        assert blocked.status is QuestionGenerationStatus.FAILED
        assert blocked.revision > initial_revision

        with pytest.raises(QuestionGenerationConflictError):
            review_question_generation(
                repository,
                generated.generation_id,
                decision='approved',
                actor='reviewer-1',
                reason='stale approval',
                expected_revision=initial_revision,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
            )

        # Even if the caller had a stale succeeded pre-read and omitted
        # expected_revision, the transaction must not overwrite FAILED status.
        monkeypatch.setattr(
            question_generation_module,
            'get_question_generation',
            lambda *args, **kwargs: generated,
        )
        with pytest.raises(QuestionGenerationConflictError):
            review_question_generation(
                repository,
                generated.generation_id,
                decision='approved',
                actor='reviewer-1',
                reason='stale approval',
                expected_revision=None,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
            )
        monkeypatch.undo()
        stored_row = repository._connection.execute(
            'SELECT payload FROM chain_scenario_question_generations WHERE generation_id = ?',
            (str(generated.generation_id),),
        ).fetchone()
        stored = json.loads(stored_row['payload'])
        assert stored['status'] == 'failed'
        assert stored['question'] is None
        assert stored['review_history'] == generated.review_history
        assert stored['revision'] == blocked.revision

        repository.set_template_status(
            snapshot.template_id,
            snapshot.template_version,
            TemplateStatus.PUBLISHED,
            actor='tester',
        )

        async def retry_llm(prompt: str) -> str:
            return '如何在该山地场景和补给限制下完成既定目标？'

        retried = asyncio.run(
            _generate_pair(
                repository,
                pair,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=retry_llm,
                model_id='test-model',
                actor='broad',
            )
        )
        assert retried.status is QuestionGenerationStatus.SUCCEEDED
        assert retried.revision > blocked.revision
    finally:
        repository.close()


def test_concurrent_reviews_cannot_both_commit_duplicate_text(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    setup = BusinessRepository(database_path)
    try:
        doc_store = _document_store()
        broad = _principal(subject='broad', corpus_ids={CORPUS_ID})
        chain = _make_accepted_chain(setup)
        snapshot1 = _make_snapshot(setup)
        snapshot2 = _make_snapshot(setup)
        plan = _plan(
            setup,
            [chain],
            [snapshot1, snapshot2],
            principal=broad,
            document_store=doc_store,
        )
        pair1, pair2 = plan.entries
        question1 = '应如何确定第一阶段行动方案？'
        question2 = '应如何组织第二阶段后勤保障？'

        async def llm1(prompt: str) -> str:
            return question1

        async def llm2(prompt: str) -> str:
            return question2

        generated1 = asyncio.run(
            _generate_pair(
                setup,
                pair1,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=llm1,
                model_id='test-model',
                actor='broad',
            )
        )
        generated2 = asyncio.run(
            _generate_pair(
                setup,
                pair2,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
                llm_call=llm2,
                model_id='test-model',
                actor='broad',
            )
        )
        assert generated1.status is QuestionGenerationStatus.SUCCEEDED
        assert generated2.status is QuestionGenerationStatus.SUCCEEDED
    finally:
        setup.close()

    shared_question = '如何在同一场景下统一行动方案与后勤保障？'
    barrier = threading.Barrier(2)
    successes: list[object] = []
    failures: list[BaseException] = []

    def review_worker(generation) -> None:
        repository = BusinessRepository(database_path)
        try:
            doc_store = _document_store()
            barrier.wait(timeout=5)
            result = review_question_generation(
                repository,
                generation.generation_id,
                decision='approved',
                actor='reviewer-1',
                question=shared_question,
                reason='merge wording',
                expected_revision=generation.revision,
                graph_scope=SCOPE,
                principal=broad,
                document_store=doc_store,
            )
            successes.append(result)
        except BaseException as exc:
            failures.append(exc)
        finally:
            repository.close()

    threads = [
        threading.Thread(target=review_worker, args=(generated1,)),
        threading.Thread(target=review_worker, args=(generated2,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
    assert len(successes) == 1
    assert len(failures) == 1
    assert isinstance(failures[0], ValueError)
    assert 'duplicates an existing question' in str(failures[0])

    verify_repo = BusinessRepository(database_path)
    try:
        rows = verify_repo._connection.execute(
            'SELECT payload FROM chain_scenario_question_generations '
            'WHERE plan_id = ? ORDER BY pair_id',
            (str(plan.plan_id),),
        ).fetchall()
        payloads = [json.loads(row['payload']) for row in rows]
        assert {payload['question'] for payload in payloads} == {shared_question, question1} or {
            payload['question'] for payload in payloads
        } == {shared_question, question2}
        assert sum(1 for payload in payloads if payload['review_status'] == 'approved') == 1
    finally:
        verify_repo.close()
