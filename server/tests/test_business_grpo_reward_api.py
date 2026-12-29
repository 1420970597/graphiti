from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator, Iterator
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
import pytest_asyncio
from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GenerationStageProvenance,
)
from business_core.documents import CHUNKING_STRATEGY_VERSION, EvidenceRef, SourceLocator
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from graph_service.business import grpo_reward_router
from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.chain_rubrics import (
    accept_chain_rubric,
    create_chain_rubric,
    derive_chain_rubric,
)
from graph_service.business.decision_chains import (
    DecisionChainCreate,
    accept_decision_chain,
    create_decision_chain,
)
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import (
    DatasetSampleRepository,
    scenario_field_evidence,
)
from graph_service.business.generation_router import get_dataset_sample_repository
from graph_service.business.grpo_rewards import (
    sample_evidence_sha256,
    sample_prompt_sha256,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti

SCOPE = 'books-graph'
OTHER_SCOPE = 'other-graph'
CORPUS = 'books'
OTHER_CORPUS = 'other-books'


class FakeSettings:
    model_name = 'test-teacher'
    openai_api_key = 'test-key'
    openai_base_url = 'https://llm.example/v1'
    business_model_call_concurrency = 4
    business_model_call_actor_concurrency = 1
    business_model_call_actor_window_limit = 100
    business_model_call_actor_window_seconds = 60


CHUNK_ID = 'books:book-1:0'
EPISODE_ID = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
FILE_HASH = 'c' * 64
CHUNK_TEXT = '公开书籍第 8 页记载了该关系。'
CHUNK_HASH = hashlib.sha256(CHUNK_TEXT.encode()).hexdigest()


class FakeDocumentStore:
    def __init__(self) -> None:
        self.documents = {
            document_id: SimpleNamespace(
                document_id=document_id,
                group_id=SCOPE,
                corpus_id=CORPUS,
                ingest_status='completed',
            )
            for document_id in ('doc-1', 'doc-2')
        }
        locator = SourceLocator(
            kind='pdf_page',
            block_start=0,
            block_end=0,
            page_start=8,
            page_end=8,
        )
        chunk = SimpleNamespace(
            chunk_id=CHUNK_ID,
            document_id='book-1',
            corpus_id=CORPUS,
            group_id=SCOPE,
            text=CHUNK_TEXT,
            text_sha256=CHUNK_HASH,
            page_start=8,
            page_end=8,
            source_locators=(locator,),
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            enrichment_model_ids=(),
        )
        self.documents['book-1'] = SimpleNamespace(
            document_id='book-1',
            group_id=SCOPE,
            corpus_id=CORPUS,
            title='Public book',
            file_name='public-book.pdf',
            file_sha256=FILE_HASH,
            source_format='pdf',
            page_count=8,
            ingest_status='completed',
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            chunks=[chunk],
        )

    def get(self, document_id: str) -> Any:
        return self.documents.get(document_id)


class FakeTeacher:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = iter(responses)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def _valid_response(rubric, score: float, *, reason_prefix: str = '理由') -> str:
    return json.dumps(
        {
            'status': 'valid',
            'dimensions': {
                dimension.name: {
                    'score': score,
                    'reason': f'{reason_prefix}-{dimension.name}',
                }
                for dimension in rubric.dimensions
            },
            'rationale': '教师说明',
        },
        ensure_ascii=False,
    )


def _create_snapshot_and_task(repository: BusinessRepository):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Reward scenario',
            initial_situation={'area': 'training-area'},
            forces=[{'unit': 'training-unit'}],
        )
    )
    repository.submit_template_for_review(template.template_id, template.version, actor='admin')
    repository.review_template(
        template.template_id, template.version, approved=True, actor='reviewer', note='ok'
    )
    repository.set_template_status(
        template.template_id,
        template.version,
        TemplateStatus.PUBLISHED,
        actor='admin',
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope=SCOPE,
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope=SCOPE,
        )
    )
    return snapshot, task


def _document_evidence(document_id: str, source_id: str) -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id=source_id,
        document_id=document_id,
        page_start=1,
        page_end=1,
        source_locators=(
            SourceLocator(kind='paragraph', block_start=0, block_end=1, char_start=0, char_end=5),
        ),
    )


def _create_chain_and_rubric(repository: BusinessRepository):
    one = _document_evidence('doc-1', 'chunk-1')
    two = _document_evidence('doc-2', 'chunk-2')
    chain = create_decision_chain(
        repository,
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Reward chain',
                'steps': [
                    {
                        'step_id': 's1',
                        'order_index': 0,
                        'title': 'Step one',
                        'description': 'Establish facts.',
                        'evidence': [one],
                    },
                    {
                        'step_id': 's2',
                        'order_index': 1,
                        'title': 'Step two',
                        'description': 'Derive decision.',
                        'prerequisite_step_ids': ['s1'],
                        'evidence': [two],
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
                'evidence': [one, two],
                'extraction_profile_version': 1,
                'extraction_profile_hash': 'a' * 64,
            }
        ),
        actor='preparer-1',
    )
    chain = accept_decision_chain(
        repository, chain, reviewer='reviewer-1', note='ok', actor='reviewer-1'
    )
    derived = derive_chain_rubric(
        chain,
        corpus_scope=[CORPUS],
        task_goals=['给出结论'],
        created_by='preparer-1',
    )
    stored = create_chain_rubric(repository, derived, actor='preparer-1')
    accepted = accept_chain_rubric(
        repository,
        stored,
        reviewer='reviewer-1',
        note='ok',
        actor='reviewer-1',
    )
    return chain, accepted


def _sample(
    snapshot,
    task,
    *,
    sample_id: str | None = None,
    status: DatasetStatus = DatasetStatus.NEEDS_REVIEW,
) -> DatasetSample:
    evidence = [
        EvidenceRef(
            kind='episode',
            source_id=EPISODE_ID,
            document_id='book-1',
            source_title='Public book',
            page_start=8,
            page_end=8,
            excerpt=CHUNK_TEXT,
            file_sha256=FILE_HASH,
            chunk_id=CHUNK_ID,
            chunk_sha256=CHUNK_HASH,
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            enrichment_model_ids=(),
        ),
        *scenario_field_evidence(snapshot),
    ]
    return DatasetSample(
        sample_id=sample_id or str(uuid4()),
        task_id=str(task.task_id),
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        question='依据场景和证据给出结论？',
        think='核对证据。',
        answer='候选答案。',
        instruction='按模板回答。',
        scenario_context=json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True),
        evidence=evidence,
        status=status,
        provenance=GenerationProvenance(
            graph_version=f'evidence-sha256:{sample_evidence_sha256(evidence)}',
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            model_id='generator',
            prompt_version='q.v1;a.v1',
            generator_version='g.v1',
            schema_version='dataset.sample.v2',
            generation_stages={
                'question': GenerationStageProvenance(model_id='generator', prompt_version='q.v1'),
                'answer': GenerationStageProvenance(model_id='generator', prompt_version='a.v1'),
            },
        ),
        metadata={
            'graph_scope': SCOPE,
            'scenario_evidence_version': 'snapshot-fields.v2',
        },
    )


def _body(
    state: SimpleNamespace,
    *,
    rubric=None,
    sample: DatasetSample | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    target = sample or state.sample
    selected_rubric = rubric or state.rubric
    return {
        'rubric_id': str(selected_rubric.rubric_id),
        'rubric_version': selected_rubric.version,
        'expected_prompt_sha256': sample_prompt_sha256(target.question),
        'expected_scenario_snapshot_id': (
            f'{state.snapshot.scenario_id}:{state.snapshot.snapshot_version}'
        ),
        'expected_evidence_sha256': sample_evidence_sha256(target.evidence),
        'candidates': candidates
        or [
            {'completion_id': 'candidate-a', 'answer': '候选答案甲'},
            {'completion_id': 'candidate-b', 'answer': '候选答案乙', 'think': '乙的推理'},
        ],
    }


def _set_principal(
    state: SimpleNamespace,
    roles: set[BusinessRole],
    *,
    subject: str,
    graph_scopes: set[str] | None = None,
    corpus_ids: set[str] | None = None,
) -> None:
    state.principal_state['principal'] = BusinessPrincipal(
        subject=subject,
        roles=roles,
        graph_scopes=graph_scopes or {SCOPE},
        corpus_ids=corpus_ids or {CORPUS},
    )


@pytest.fixture
def api_state(tmp_path) -> Iterator[SimpleNamespace]:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = _create_snapshot_and_task(repository)
    chain, rubric = _create_chain_and_rubric(repository)
    samples = DatasetSampleRepository(repository)
    sample = _sample(snapshot, task)
    samples.create_many([sample])
    document_store = FakeDocumentStore()
    principal_state = {
        'principal': BusinessPrincipal(
            subject='preparer-1',
            roles={BusinessRole.DATA_PREPARER},
            graph_scopes={SCOPE},
            corpus_ids={CORPUS},
        )
    }
    api = FastAPI()
    api.include_router(grpo_reward_router.router)
    api.dependency_overrides[get_business_principal] = lambda: principal_state['principal']
    api.dependency_overrides[get_business_repository] = lambda: repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: samples
    api.dependency_overrides[get_document_store] = lambda: document_store
    api.dependency_overrides[get_settings] = lambda: FakeSettings()
    api.dependency_overrides[get_graphiti] = lambda: SimpleNamespace()
    state = SimpleNamespace(
        api=api,
        repository=repository,
        samples=samples,
        sample=sample,
        snapshot=snapshot,
        task=task,
        chain=chain,
        rubric=rubric,
        document_store=document_store,
        principal_state=principal_state,
    )
    try:
        yield state
    finally:
        repository.close()


@pytest_asyncio.fixture
async def client(api_state: SimpleNamespace) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=api_state.api), base_url='http://test'
    ) as value:
        yield value


def _install_teacher(monkeypatch, state: SimpleNamespace, teacher: FakeTeacher) -> None:
    monkeypatch.setattr(
        grpo_reward_router,
        'OpenAICompatibleGenerator',
        lambda **_: teacher,
    )


@pytest.mark.asyncio
async def test_grpo_reward_api_evaluate_persist_scope_review_and_audit(
    client: AsyncClient, api_state: SimpleNamespace, monkeypatch
) -> None:
    teacher = FakeTeacher(
        [
            _valid_response(api_state.rubric, 0.9, reason_prefix='甲'),
            _valid_response(api_state.rubric, 0.5, reason_prefix='乙'),
        ]
    )
    _install_teacher(monkeypatch, api_state, teacher)
    response = await client.post(
        f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
        params={'graph_scope': SCOPE},
        json=_body(api_state),
    )
    assert response.status_code == 200, response.text
    artifact = response.json()
    assert artifact['schema_version'] == 'grpo.reward.v1'
    assert artifact['version'] == 1
    assert artifact['status'] == 'valid'
    assert artifact['review_status'] == 'needs_review'
    assert artifact['reviewer'] is None
    assert artifact['sample_id'] == api_state.sample.sample_id
    assert artifact['task_id'] == api_state.sample.task_id
    assert artifact['scenario_snapshot_id'] == (
        f'{api_state.snapshot.scenario_id}:{api_state.snapshot.snapshot_version}'
    )
    assert artifact['graph_scope'] == SCOPE
    assert artifact['question'] == api_state.sample.question
    assert artifact['teacher_model_id'] == 'test-teacher'
    assert artifact['teacher_prompt_version'] == 'grpo-teacher-score.v1'
    assert artifact['actor'] == 'preparer-1'
    assert artifact['rubric']['rubric_id'] == str(api_state.rubric.rubric_id)
    assert artifact['rubric']['version'] == api_state.rubric.version
    assert artifact['rubric']['content_sha256']
    assert artifact['rubric']['decision_chain_id'] == str(api_state.chain.chain_id)
    assert artifact['policy']['training_signal_only'] is True
    assert artifact['policy']['human_review_required'] is True
    assert artifact['policy']['objective_ground_truth_claimed'] is False
    assert artifact['policy']['calibration_status'] == 'deferred_to_dataset_quality_evaluation'
    candidate_a, candidate_b = artifact['completions']
    assert candidate_a['completion_id'] == 'candidate-a'
    assert candidate_a['status'] == 'valid'
    assert candidate_a['reward']['total'] == pytest.approx(0.9)
    assert candidate_a['reward']['meets_minimum'] is True
    assert all(
        dimension['reason'].startswith('甲-') for dimension in candidate_a['reward']['dimensions']
    )
    assert candidate_b['status'] == 'valid'
    assert candidate_b['reward']['total'] == pytest.approx(0.5)
    assert candidate_b['reward']['meets_minimum'] is False
    assert candidate_b['reward']['dimensions'][0]['reason'].startswith('乙-')
    assert candidate_a['pairing_sha256'] != candidate_b['pairing_sha256']
    assert len(teacher.prompts) == 2
    assert all('Candidate answer' in prompt for prompt in teacher.prompts)

    stored_sample = api_state.samples.get(api_state.sample.sample_id)
    assert stored_sample is not None
    assert stored_sample.status is DatasetStatus.NEEDS_REVIEW
    assert stored_sample.completions == []
    assert stored_sample.rubric is None

    audit = api_state.repository._connection.execute(
        'SELECT actor, action FROM audit_events WHERE object_ref = ?',
        (f'grpo-reward:{artifact["reward_id"]}:v1',),
    ).fetchone()
    assert audit is not None
    assert (audit['actor'], audit['action']) == (
        'preparer-1',
        'dataset_grpo_reward_scored',
    )

    loaded = await client.get(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}',
        params={'graph_scope': SCOPE},
    )
    assert loaded.status_code == 200, loaded.text
    assert loaded.json() == artifact
    listed = await client.get(
        f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
        params={'graph_scope': SCOPE},
    )
    assert listed.status_code == 200, listed.text
    assert listed.json() == [artifact]
    versions = await client.get(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}/versions',
        params={'graph_scope': SCOPE},
    )
    assert versions.status_code == 200
    assert versions.json() == [artifact]

    _set_principal(
        api_state,
        {BusinessRole.DATA_PREPARER},
        subject='preparer-1',
        graph_scopes={SCOPE, OTHER_SCOPE},
        corpus_ids={CORPUS},
    )
    wrong_scope_get = await client.get(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}',
        params={'graph_scope': OTHER_SCOPE},
    )
    assert wrong_scope_get.status_code == 404
    wrong_scope_list = await client.get(
        f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
        params={'graph_scope': OTHER_SCOPE},
    )
    assert wrong_scope_list.status_code == 409

    _set_principal(
        api_state,
        {BusinessRole.REVIEWER},
        subject='reviewer-with-other-corpus',
        graph_scopes={SCOPE},
        corpus_ids={OTHER_CORPUS},
    )
    hidden = await client.get(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}',
        params={'graph_scope': SCOPE},
    )
    assert hidden.status_code == 404
    hidden_list = await client.get(
        f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
        params={'graph_scope': SCOPE},
    )
    assert hidden_list.status_code == 403

    _set_principal(
        api_state,
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
        graph_scopes={SCOPE},
        corpus_ids={CORPUS},
    )
    denied_score = await client.post(
        f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
        params={'graph_scope': SCOPE},
        json=_body(api_state),
    )
    assert denied_score.status_code == 403

    accepted = await client.post(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}/review',
        params={'graph_scope': SCOPE},
        json={
            'action': 'accept',
            'note': '核对通过',
            'expected_version': 1,
        },
    )
    assert accepted.status_code == 200, accepted.text
    accepted_body = accepted.json()
    assert accepted_body['version'] == 2
    assert accepted_body['review_status'] == 'accepted'
    assert accepted_body['reviewer'] == 'reviewer-1'
    assert accepted_body['reviewed_content_sha256'] == artifact['artifact_fingerprint']
    assert accepted_body['artifact_fingerprint'] == artifact['artifact_fingerprint']
    stored_sample = api_state.samples.get(api_state.sample.sample_id)
    assert stored_sample is not None
    assert stored_sample.status is DatasetStatus.NEEDS_REVIEW
    conflict = await client.post(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}/review',
        params={'graph_scope': SCOPE},
        json={
            'action': 'reject',
            'note': 'stale review',
            'expected_version': 1,
        },
    )
    assert conflict.status_code == 409
    missing_reject_note = await client.post(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}/review',
        params={'graph_scope': SCOPE},
        json={'action': 'reject', 'expected_version': 2},
    )
    assert missing_reject_note.status_code == 422
    all_versions = await client.get(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}/versions',
        params={'graph_scope': SCOPE},
    )
    assert all_versions.status_code == 200
    assert [item['version'] for item in all_versions.json()] == [1, 2]
    assert all_versions.json()[0]['review_status'] == 'needs_review'


@pytest.mark.asyncio
async def test_grpo_reward_api_rejects_mismatches_and_approval_gates(
    client: AsyncClient, api_state: SimpleNamespace, monkeypatch
) -> None:
    teacher = FakeTeacher([])
    _install_teacher(monkeypatch, api_state, teacher)
    base_body = _body(api_state)

    for field, value in (
        ('expected_prompt_sha256', '0' * 64),
        ('expected_scenario_snapshot_id', f'{api_state.snapshot.scenario_id}:99'),
        ('expected_evidence_sha256', '0' * 64),
        ('rubric_version', 1),
        ('rubric_id', str(uuid4())),
    ):
        body = {**base_body, field: value}
        response = await client.post(
            f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
            params={'graph_scope': SCOPE},
            json=body,
        )
        assert response.status_code in {404, 409, 422}, (field, response.text)
    assert teacher.prompts == []

    _set_principal(
        api_state,
        {BusinessRole.DATA_PREPARER},
        subject='preparer-1',
        graph_scopes={SCOPE, OTHER_SCOPE},
        corpus_ids={CORPUS},
    )
    wrong_scope = await client.post(
        f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
        params={'graph_scope': OTHER_SCOPE},
        json=base_body,
    )
    assert wrong_scope.status_code == 409
    assert teacher.prompts == []

    approved_sample = _sample(api_state.snapshot, api_state.task, status=DatasetStatus.APPROVED)
    api_state.samples.create_many([approved_sample])
    approved_score = await client.post(
        f'/api/v1/samples/{approved_sample.sample_id}/grpo-rewards',
        params={'graph_scope': SCOPE},
        json=_body(api_state, sample=approved_sample),
    )
    assert approved_score.status_code == 409
    assert teacher.prompts == []


@pytest.mark.asyncio
async def test_grpo_reward_api_persists_invalid_or_insufficient_evaluation_without_zero_reward(
    client: AsyncClient, api_state: SimpleNamespace, monkeypatch
) -> None:
    teacher = FakeTeacher(
        [
            'not json',
            '{"status":"insufficient_evidence","reason":"证据不足"}',
        ]
    )
    _install_teacher(monkeypatch, api_state, teacher)
    response = await client.post(
        f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards',
        params={'graph_scope': SCOPE},
        json=_body(api_state),
    )
    assert response.status_code == 200, response.text
    artifact = response.json()
    assert artifact['status'] == 'invalid'
    candidate_a, candidate_b = artifact['completions']
    assert candidate_a['status'] == 'invalid'
    assert candidate_a['reward'] is None
    assert candidate_a['error_code'] == 'malformed_json'
    assert candidate_b['status'] == 'insufficient_evidence'
    assert candidate_b['reward'] is None
    assert candidate_b['error_code'] == 'evidence_insufficient'
    assert all(completion.get('reward') is None for completion in artifact['completions'])

    _set_principal(
        api_state,
        {BusinessRole.REVIEWER},
        subject='reviewer-1',
    )
    denied_accept = await client.post(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}/review',
        params={'graph_scope': SCOPE},
        json={
            'action': 'accept',
            'note': 'invalid cannot be accepted',
            'expected_version': 1,
        },
    )
    assert denied_accept.status_code == 422
    rejected = await client.post(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}/review',
        params={'graph_scope': SCOPE},
        json={
            'action': 'reject',
            'note': '证据评分无效',
            'expected_version': 1,
        },
    )
    assert rejected.status_code == 200, rejected.text
    assert rejected.json()['review_status'] == 'rejected'
    assert rejected.json()['version'] == 2
    stored_sample = api_state.samples.get(api_state.sample.sample_id)
    assert stored_sample is not None
    assert stored_sample.status is DatasetStatus.NEEDS_REVIEW

    loaded = await client.get(
        f'/api/v1/grpo-rewards/{artifact["reward_id"]}',
        params={'graph_scope': SCOPE},
    )
    assert loaded.status_code == 200
    assert loaded.json()['review_status'] == 'rejected'
    assert loaded.json()['completions'][0]['reward'] is None


@pytest.mark.asyncio
async def test_grpo_reward_api_idempotent_replay_and_stale_resource_conflict(
    client: AsyncClient, api_state: SimpleNamespace, monkeypatch
) -> None:
    teacher = FakeTeacher(
        [
            _valid_response(api_state.rubric, 0.9),
            _valid_response(api_state.rubric, 0.5),
        ]
    )
    _install_teacher(monkeypatch, api_state, teacher)
    url = f'/api/v1/samples/{api_state.sample.sample_id}/grpo-rewards'
    headers = {'Idempotency-Key': 'grpo-reward-1'}
    first = await client.post(
        url,
        params={'graph_scope': SCOPE},
        json=_body(api_state),
        headers=headers,
    )
    assert first.status_code == 200, first.text
    assert len(teacher.prompts) == 2
    replay = await client.post(
        url,
        params={'graph_scope': SCOPE},
        json=_body(api_state),
        headers=headers,
    )
    assert replay.status_code == 200, replay.text
    assert replay.json() == first.json()
    assert len(teacher.prompts) == 2

    api_state.repository._connection.execute(
        'UPDATE dataset_samples SET updated_at = ? WHERE sample_id = ?',
        ('future-updated-at', api_state.sample.sample_id),
    )
    api_state.repository._connection.commit()
    stale = await client.post(
        url,
        params={'graph_scope': SCOPE},
        json=_body(api_state),
        headers=headers,
    )
    assert stale.status_code == 409
    assert len(teacher.prompts) == 2
