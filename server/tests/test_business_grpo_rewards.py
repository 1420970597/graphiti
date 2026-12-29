from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GenerationStageProvenance,
)
from business_core.documents import EvidenceRef, SourceLocator

from graph_service.business.chain_rubrics import (
    ChainRubricStatus,
    accept_chain_rubric,
    chain_rubric_fingerprint,
    create_chain_rubric,
    derive_chain_rubric,
    reject_chain_rubric,
)
from graph_service.business.decision_chains import (
    DecisionChainCreate,
    accept_decision_chain,
    create_decision_chain,
)
from graph_service.business.generation import DatasetSampleRepository, scenario_field_evidence
from graph_service.business.grpo_rewards import (
    GRPO_TEACHER_PROMPT_VERSION,
    GrpoRewardCandidateStatus,
    GrpoRewardConflictError,
    GrpoRewardEvaluationStatus,
    GrpoRewardNotFoundError,
    GrpoRewardRequest,
    GrpoRewardReviewStatus,
    GrpoRewardValidationError,
    GrpoRewardVersionConflictError,
    candidate_pairing_sha256,
    evaluate_grpo_candidates,
    get_grpo_reward_artifact,
    get_grpo_reward_versions,
    grpo_reward_artifact_fingerprint,
    list_grpo_rewards_for_sample,
    load_accepted_reward_rubric,
    persist_grpo_reward_artifact,
    review_grpo_reward_artifact,
    rubric_snapshot_from_chain_rubric,
    sample_evidence_sha256,
    sample_prompt_sha256,
    validate_grpo_reward_artifact,
)
from graph_service.business.models import ScenarioSnapshot
from graph_service.business.repository import BusinessRepository

SCOPE = 'graph-a'
OTHER_SCOPE = 'graph-b'
CORPUS = 'corpus-a'
OTHER_CORPUS = 'corpus-b'


def _locator() -> SourceLocator:
    return SourceLocator(kind='paragraph', block_start=0, block_end=1, char_start=0, char_end=10)


def _evidence(document_id: str = 'doc-1', source_id: str = 'chunk-1') -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id=source_id,
        document_id=document_id,
        page_start=1,
        page_end=1,
        source_locators=(_locator(),),
    )


def _chain_create(graph_scope: str = SCOPE) -> DecisionChainCreate:
    evidence_one = _evidence('doc-1', 'chunk-1')
    evidence_two = _evidence('doc-2', 'chunk-2')
    return DecisionChainCreate.model_validate(
        {
            'graph_scope': graph_scope,
            'title': f'Chain {graph_scope}',
            'steps': [
                {
                    'step_id': 's1',
                    'order_index': 0,
                    'title': 'Establish facts',
                    'description': 'Collect verified facts for the scenario.',
                    'step_type': 'analysis',
                    'evidence': [evidence_one],
                },
                {
                    'step_id': 's2',
                    'order_index': 1,
                    'title': 'Derive decision',
                    'description': 'Derive the recommendation from the facts.',
                    'step_type': 'decision',
                    'prerequisite_step_ids': ['s1'],
                    'evidence': [evidence_two],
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
            'evidence': [evidence_one, evidence_two],
            'extraction_profile_version': 2,
            'extraction_profile_hash': 'a' * 64,
        }
    )


def _accepted_rubric(repository: BusinessRepository, *, graph_scope: str = SCOPE):
    chain = create_decision_chain(repository, _chain_create(graph_scope), actor='tester')
    chain = accept_decision_chain(
        repository, chain, reviewer='reviewer-1', note='ok', actor='tester'
    )
    derived = derive_chain_rubric(
        chain,
        corpus_scope=[CORPUS],
        task_goals=['保持引用并给出结论'],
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


def _snapshot(graph_scope: str = SCOPE) -> ScenarioSnapshot:
    return ScenarioSnapshot(
        scenario_id=uuid4(),
        template_id=uuid4(),
        template_version=1,
        snapshot_version=1,
        graph_scope=graph_scope,
        data={'area': 'training-area', 'forces': [{'unit': 'unit-a'}]},
        has_instantiation=False,
        created_at=datetime.now(UTC),
    )


def _sample(snapshot: ScenarioSnapshot) -> DatasetSample:
    evidence = scenario_field_evidence(snapshot)
    return DatasetSample(
        sample_id=str(uuid4()),
        task_id=str(uuid4()),
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        question='依据场景与证据给出结论？',
        think='先核对证据。',
        answer='候选答案。',
        instruction='按模板回答。',
        scenario_context=json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True),
        evidence=evidence,
        status=DatasetStatus.NEEDS_REVIEW,
        provenance=GenerationProvenance(
            graph_version=f'evidence-sha256:{sample_evidence_sha256(evidence)}',
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            model_id='generator-model',
            prompt_version='question.v1;answer.v1',
            generator_version='generator.v1',
            schema_version='dataset.sample.v2',
            generation_stages={
                'question': GenerationStageProvenance(
                    model_id='generator-model', prompt_version='question.v1'
                ),
                'answer': GenerationStageProvenance(
                    model_id='generator-model', prompt_version='answer.v1'
                ),
            },
        ),
        metadata={
            'graph_scope': snapshot.graph_scope,
            'scenario_evidence_version': 'snapshot-fields.v2',
        },
    )


def _request(sample: DatasetSample, snapshot: ScenarioSnapshot, rubric) -> GrpoRewardRequest:
    return GrpoRewardRequest(
        rubric_id=rubric.rubric_id,
        rubric_version=rubric.version,
        expected_prompt_sha256=sample_prompt_sha256(sample.question),
        expected_scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
        expected_evidence_sha256=sample_evidence_sha256(sample.evidence),
        candidates=[
            {'completion_id': 'candidate-a', 'answer': '候选答案甲'},
            {'completion_id': 'candidate-b', 'answer': '候选答案乙', 'think': '乙的推理'},
        ],
    )


def _valid_response(rubric, scores: dict[str, float], *, reason_prefix: str = '理由') -> str:
    dimensions = {
        dimension.name: {
            'score': scores[dimension.name],
            'reason': f'{reason_prefix}-{dimension.name}',
        }
        for dimension in rubric.dimensions
    }
    return json.dumps(
        {
            'status': 'valid',
            'dimensions': dimensions,
            'rationale': '教师总体说明',
        },
        ensure_ascii=False,
    )


class FakeLLM:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = iter(responses)
        self.prompts: list[str] = []

    async def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def _stored_sample(repository: BusinessRepository, sample: DatasetSample):
    samples = DatasetSampleRepository(repository)
    samples.create_many([sample])
    stored = samples.get_with_updated_at(sample.sample_id)
    assert stored is not None
    return stored


@pytest.mark.asyncio
async def test_evaluate_persist_reload_review_and_audit(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain, rubric = _accepted_rubric(repository)
        snapshot = _snapshot()
        stored_sample, updated_at = _stored_sample(repository, _sample(snapshot))
        request = _request(stored_sample, snapshot, rubric)
        rubric_snapshot = rubric_snapshot_from_chain_rubric(rubric)
        scores_a = {dimension.name: 0.9 for dimension in rubric.dimensions}
        scores_b = {dimension.name: 0.5 for dimension in rubric.dimensions}
        llm = FakeLLM(
            [
                _valid_response(rubric_snapshot, scores_a, reason_prefix='甲'),
                _valid_response(rubric_snapshot, scores_b, reason_prefix='乙'),
            ]
        )
        scored_at = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)
        artifact = await evaluate_grpo_candidates(
            sample=stored_sample,
            snapshot=snapshot,
            rubric=rubric,
            chain=chain,
            request=request,
            graph_scope=SCOPE,
            llm_call=llm,
            teacher_model_id='teacher-v1',
            teacher_prompt_version=GRPO_TEACHER_PROMPT_VERSION,
            actor='preparer-1',
            scored_at=scored_at,
            sample_updated_at=updated_at,
            sample_corpus_ids=set(),
            provider_fingerprint='b' * 64,
        )

        assert len(llm.prompts) == 2
        assert 'insufficient_evidence' in llm.prompts[0]
        assert artifact.status is GrpoRewardEvaluationStatus.VALID
        assert artifact.review_status is GrpoRewardReviewStatus.NEEDS_REVIEW
        assert artifact.sample_id == stored_sample.sample_id
        assert artifact.task_id == stored_sample.task_id
        assert artifact.scenario_id == stored_sample.scenario_id
        assert artifact.scenario_version == stored_sample.scenario_version
        assert artifact.scenario_snapshot_id == stored_sample.provenance.scenario_snapshot_id
        assert artifact.graph_scope == SCOPE
        assert artifact.question == stored_sample.question
        assert artifact.prompt_sha256 == sample_prompt_sha256(stored_sample.question)
        assert artifact.evidence_sha256 == sample_evidence_sha256(stored_sample.evidence)
        assert artifact.teacher_model_id == 'teacher-v1'
        assert artifact.teacher_prompt_version == GRPO_TEACHER_PROMPT_VERSION
        assert artifact.provider_fingerprint == 'b' * 64
        assert artifact.actor == 'preparer-1'
        assert artifact.policy.training_signal_only is True
        assert artifact.policy.objective_ground_truth_claimed is False
        assert artifact.policy.human_review_required is True
        assert artifact.policy.calibration_status == 'deferred_to_dataset_quality_evaluation'
        assert artifact.rubric.rubric_id == rubric.rubric_id
        assert artifact.rubric.version == rubric.version
        assert artifact.rubric.content_sha256 == chain_rubric_fingerprint(rubric)
        assert artifact.rubric.decision_chain_id == chain.chain_id
        assert artifact.rubric.decision_chain_version == chain.version
        assert artifact.rubric.decision_chain_evidence_sha256 == (
            rubric.decision_chain_evidence_sha256
        )
        assert artifact.rubric.corpus_scope == [CORPUS]
        assert [dimension.name for dimension in artifact.rubric.dimensions] == [
            dimension.name for dimension in rubric.dimensions
        ]
        assert artifact.artifact_fingerprint == grpo_reward_artifact_fingerprint(artifact)
        assert validate_grpo_reward_artifact(artifact) == artifact

        completion_a, completion_b = artifact.completions
        assert [completion.completion_id for completion in artifact.completions] == [
            'candidate-a',
            'candidate-b',
        ]
        assert completion_a.status is GrpoRewardCandidateStatus.VALID
        assert completion_b.status is GrpoRewardCandidateStatus.VALID
        assert completion_a.sample_id == stored_sample.sample_id
        assert completion_a.scenario_snapshot_id == artifact.scenario_snapshot_id
        assert completion_a.graph_scope == SCOPE
        assert completion_a.rubric_id == rubric.rubric_id
        assert completion_a.rubric_version == rubric.version
        assert completion_a.rubric_fingerprint == artifact.rubric.content_sha256
        assert completion_a.evidence_sha256 == artifact.evidence_sha256
        assert completion_a.prompt_sha256 == artifact.prompt_sha256
        assert completion_a.teacher_model_id == 'teacher-v1'
        assert completion_a.teacher_prompt_version == GRPO_TEACHER_PROMPT_VERSION
        assert completion_a.reward is not None and completion_b.reward is not None
        assert completion_a.reward.total == pytest.approx(0.9)
        assert completion_b.reward.total == pytest.approx(0.5)
        assert completion_a.reward.dimensions[0].reason.startswith('甲-')
        assert completion_b.reward.dimensions[0].reason.startswith('乙-')
        assert completion_a.reward.meets_minimum is True
        assert completion_b.reward.meets_minimum is False
        assert completion_a.pairing_sha256 == candidate_pairing_sha256(
            prompt_sha256=artifact.prompt_sha256,
            evidence_sha256=artifact.evidence_sha256,
            rubric_fingerprint=artifact.rubric.content_sha256,
            completion_id='candidate-a',
            answer='候选答案甲',
            think=None,
        )

        persisted = persist_grpo_reward_artifact(repository, artifact, actor='preparer-1')
        assert persisted == artifact
        reloaded = get_grpo_reward_artifact(repository, artifact.reward_id, graph_scope=SCOPE)
        assert reloaded == artifact
        assert (
            get_grpo_reward_artifact(repository, artifact.reward_id, graph_scope=OTHER_SCOPE)
            is None
        )
        assert (
            get_grpo_reward_artifact(
                repository,
                artifact.reward_id,
                graph_scope=SCOPE,
                allowed_corpus_ids={OTHER_CORPUS},
            )
            is None
        )
        assert (
            get_grpo_reward_artifact(
                repository, artifact.reward_id, graph_scope=SCOPE, allowed_corpus_ids={CORPUS}
            )
            == artifact
        )
        assert get_grpo_reward_versions(repository, artifact.reward_id, graph_scope=SCOPE) == [
            artifact
        ]
        assert list_grpo_rewards_for_sample(repository, artifact.sample_id, graph_scope=SCOPE) == [
            artifact
        ]
        assert (
            list_grpo_rewards_for_sample(repository, artifact.sample_id, graph_scope=OTHER_SCOPE)
            == []
        )
        assert (
            list_grpo_rewards_for_sample(
                repository,
                artifact.sample_id,
                graph_scope=SCOPE,
                allowed_corpus_ids={OTHER_CORPUS},
            )
            == []
        )

        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'UPDATE grpo_reward_artifacts SET payload = ? WHERE reward_id = ? AND version = 1',
                ('{}', str(artifact.reward_id)),
            )
        repository._connection.rollback()
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'DELETE FROM grpo_reward_artifacts WHERE reward_id = ? AND version = 1',
                (str(artifact.reward_id),),
            )
        repository._connection.rollback()

        audit = repository._connection.execute(
            'SELECT actor, action, details_json FROM audit_events '
            'WHERE object_ref = ? ORDER BY event_id',
            (f'grpo-reward:{artifact.reward_id}:v1',),
        ).fetchone()
        assert audit is not None
        assert audit['actor'] == 'preparer-1'
        assert audit['action'] == 'dataset_grpo_reward_scored'
        details = json.loads(audit['details_json'])
        assert details['rubric_id'] == str(rubric.rubric_id)
        assert details['rubric_version'] == rubric.version
        assert details['status'] == 'valid'
        assert details['candidate_statuses'] == {
            'candidate-a': 'valid',
            'candidate-b': 'valid',
        }

        accepted = review_grpo_reward_artifact(
            repository,
            artifact,
            action='accept',
            reviewer='reviewer-1',
            note='核对通过',
            actor='reviewer-1',
            expected_version=1,
        )
        assert accepted.version == 2
        assert accepted.reward_id == artifact.reward_id
        assert accepted.review_status is GrpoRewardReviewStatus.ACCEPTED
        assert accepted.reviewer == 'reviewer-1'
        assert accepted.reviewed_at is not None
        assert accepted.reviewed_content_sha256 == artifact.artifact_fingerprint
        assert accepted.artifact_fingerprint == artifact.artifact_fingerprint
        assert accepted.created_at == accepted.updated_at
        assert accepted.rubric == artifact.rubric
        assert [completion.status for completion in accepted.completions] == [
            GrpoRewardCandidateStatus.VALID,
            GrpoRewardCandidateStatus.VALID,
        ]
        original = get_grpo_reward_artifact(repository, artifact.reward_id, 1, graph_scope=SCOPE)
        assert original is not None
        assert original.review_status is GrpoRewardReviewStatus.NEEDS_REVIEW
        assert original.reviewer is None
        assert get_grpo_reward_versions(repository, artifact.reward_id, graph_scope=SCOPE) == [
            original,
            accepted,
        ]
        assert (
            get_grpo_reward_artifact(repository, artifact.reward_id, graph_scope=SCOPE) == accepted
        )
        review_audit = repository._connection.execute(
            'SELECT actor, action FROM audit_events WHERE object_ref = ?',
            (f'grpo-reward:{artifact.reward_id}:v2',),
        ).fetchone()
        assert review_audit is not None
        assert (review_audit['actor'], review_audit['action']) == (
            'reviewer-1',
            'dataset_grpo_reward_reviewed',
        )

        with pytest.raises(GrpoRewardVersionConflictError):
            review_grpo_reward_artifact(
                repository,
                original,
                action='reject',
                reviewer='reviewer-2',
                note='stale review',
                actor='reviewer-2',
                expected_version=1,
            )
        with pytest.raises(GrpoRewardValidationError):
            review_grpo_reward_artifact(
                repository,
                accepted,
                action='reject',
                reviewer='reviewer-2',
                note='   ',
                actor='reviewer-2',
                expected_version=2,
            )
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_evaluate_rejects_mismatched_bindings_and_scope(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain, rubric = _accepted_rubric(repository)
        snapshot = _snapshot()
        sample, updated_at = _stored_sample(repository, _sample(snapshot))
        request = _request(sample, snapshot, rubric)
        rubric_snapshot = rubric_snapshot_from_chain_rubric(rubric)

        async def call_with(**overrides):
            llm = FakeLLM([])
            arguments: dict[str, Any] = {
                'sample': sample,
                'snapshot': snapshot,
                'rubric': rubric,
                'chain': chain,
                'request': request,
                'graph_scope': SCOPE,
                'llm_call': llm,
                'teacher_model_id': 'teacher-v1',
                'teacher_prompt_version': GRPO_TEACHER_PROMPT_VERSION,
                'actor': 'preparer-1',
                'sample_updated_at': updated_at,
            }
            arguments.update(overrides)
            with pytest.raises((GrpoRewardValidationError, GrpoRewardConflictError, ValueError)):
                await evaluate_grpo_candidates(**arguments)
            assert llm.prompts == []

        await call_with(request=request.model_copy(update={'expected_prompt_sha256': '0' * 64}))
        await call_with(
            request=request.model_copy(
                update={'expected_scenario_snapshot_id': f'{snapshot.scenario_id}:99'}
            )
        )
        await call_with(request=request.model_copy(update={'expected_evidence_sha256': '0' * 64}))
        await call_with(graph_scope=OTHER_SCOPE)
        await call_with(
            sample=sample.model_copy(
                update={
                    'scenario_context': json.dumps(
                        {'area': 'different'}, ensure_ascii=False, sort_keys=True
                    )
                }
            )
        )
        await call_with(
            sample=sample.model_copy(
                update={
                    'provenance': sample.provenance.model_copy(
                        update={'scenario_snapshot_id': f'{snapshot.scenario_id}:2'}
                    )
                }
            )
        )
        await call_with(sample_corpus_ids={OTHER_CORPUS})

        pending = derive_chain_rubric(chain, corpus_scope=[CORPUS], created_by='preparer-1')
        pending_stored = create_chain_rubric(repository, pending, actor='preparer-1')
        rejected = reject_chain_rubric(
            repository,
            pending_stored,
            reviewer='reviewer-1',
            note='no',
            actor='reviewer-1',
        )
        for bad_rubric in (pending_stored, rejected):
            await call_with(
                rubric=bad_rubric,
                request=request.model_copy(
                    update={
                        'rubric_id': bad_rubric.rubric_id,
                        'rubric_version': bad_rubric.version,
                    }
                ),
            )
        with pytest.raises(GrpoRewardNotFoundError):
            load_accepted_reward_rubric(
                repository,
                rubric_id=rubric.rubric_id,
                rubric_version=rubric.version,
                graph_scope=OTHER_SCOPE,
            )
        with pytest.raises(GrpoRewardConflictError):
            load_accepted_reward_rubric(
                repository,
                rubric_id=pending_stored.rubric_id,
                rubric_version=pending_stored.version,
                graph_scope=SCOPE,
            )
        loaded, loaded_chain = load_accepted_reward_rubric(
            repository,
            rubric_id=rubric.rubric_id,
            rubric_version=rubric.version,
            graph_scope=SCOPE,
            allowed_corpus_ids={CORPUS},
        )
        assert loaded == rubric
        assert loaded_chain == chain
        assert loaded.status is ChainRubricStatus.ACCEPTED
        assert rubric_snapshot.content_sha256 == chain_rubric_fingerprint(rubric)
    finally:
        repository.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('response', 'expected_status'),
    [
        ('', GrpoRewardCandidateStatus.MISSING),
        ('not json', GrpoRewardCandidateStatus.INVALID),
        ('[]', GrpoRewardCandidateStatus.INVALID),
        ('{"status":"mystery","dimensions":{}}', GrpoRewardCandidateStatus.INVALID),
        (
            '{"status":"insufficient_evidence","reason":"提供的证据不足"}',
            GrpoRewardCandidateStatus.INSUFFICIENT_EVIDENCE,
        ),
        (
            '{"status":"invalid","reason":"无法形成有效评分"}',
            GrpoRewardCandidateStatus.INVALID,
        ),
        (
            '{"status":"failed","reason":"模型执行失败"}',
            GrpoRewardCandidateStatus.FAILED,
        ),
        (RuntimeError('provider failed'), GrpoRewardCandidateStatus.FAILED),
    ],
)
async def test_nonvalid_or_missing_evaluations_never_become_valid_zero_reward(
    tmp_path, response, expected_status
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain, rubric = _accepted_rubric(repository)
        snapshot = _snapshot()
        sample, updated_at = _stored_sample(repository, _sample(snapshot))
        request = _request(sample, snapshot, rubric)
        rubric_snapshot = rubric_snapshot_from_chain_rubric(rubric)
        valid = _valid_response(
            rubric_snapshot,
            {dimension.name: 0.8 for dimension in rubric.dimensions},
        )
        artifact = await evaluate_grpo_candidates(
            sample=sample,
            snapshot=snapshot,
            rubric=rubric,
            chain=chain,
            request=request,
            graph_scope=SCOPE,
            llm_call=FakeLLM([response, valid]),
            teacher_model_id='teacher-v1',
            actor='preparer-1',
            sample_updated_at=updated_at,
        )
        assert artifact.status is GrpoRewardEvaluationStatus.INVALID
        invalid, valid_result = artifact.completions
        assert invalid.status is expected_status
        assert invalid.reward is None
        assert invalid.error_code
        assert invalid.error_reason
        assert valid_result.status is GrpoRewardCandidateStatus.VALID
        assert valid_result.reward is not None
        assert valid_result.reward.total == pytest.approx(0.8)
        assert validate_grpo_reward_artifact(artifact) == artifact
        persist_grpo_reward_artifact(repository, artifact, actor='preparer-1')
        assert (
            get_grpo_reward_artifact(repository, artifact.reward_id, graph_scope=SCOPE) == artifact
        )
        with pytest.raises(GrpoRewardValidationError):
            review_grpo_reward_artifact(
                repository,
                artifact,
                action='accept',
                reviewer='reviewer-1',
                note='try accept',
                actor='reviewer-1',
            )
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_out_of_range_and_malformed_dimension_scores_are_rejected(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain, rubric = _accepted_rubric(repository)
        snapshot = _snapshot()
        sample, updated_at = _stored_sample(repository, _sample(snapshot))
        request = _request(sample, snapshot, rubric)
        rubric_snapshot = rubric_snapshot_from_chain_rubric(rubric)
        names = [dimension.name for dimension in rubric.dimensions]
        base_dimensions = {name: {'score': 0.8, 'reason': '理由'} for name in names}

        def response_with(dimensions: Any, status: str = 'valid') -> str:
            return json.dumps(
                {'status': status, 'dimensions': dimensions, 'rationale': '说明'},
                ensure_ascii=False,
            )

        missing_dimension = dict(base_dimensions)
        missing_dimension.pop(names[0])
        extra_dimension = {**base_dimensions, 'extra-dimension': {'score': 0.5, 'reason': 'x'}}
        bool_score = {**base_dimensions, names[0]: {'score': True, 'reason': '理由'}}
        text_score = {**base_dimensions, names[0]: {'score': '0.8', 'reason': '理由'}}
        out_of_range = {**base_dimensions, names[0]: {'score': 1.5, 'reason': '理由'}}
        nan_score = {**base_dimensions, names[0]: {'score': float('nan'), 'reason': '理由'}}
        missing_reason = {**base_dimensions, names[0]: {'score': 0.8}}
        blank_reason = {**base_dimensions, names[0]: {'score': 0.8, 'reason': '  '}}
        bad_responses = [
            response_with(missing_dimension),
            response_with(extra_dimension),
            response_with(bool_score),
            response_with(text_score),
            response_with(out_of_range),
            response_with(nan_score),
            response_with(missing_reason),
            response_with(blank_reason),
        ]
        for bad_response in bad_responses:
            artifact = await evaluate_grpo_candidates(
                sample=sample,
                snapshot=snapshot,
                rubric=rubric,
                chain=chain,
                request=request,
                graph_scope=SCOPE,
                llm_call=FakeLLM([bad_response, bad_response]),
                teacher_model_id='teacher-v1',
                actor='preparer-1',
                sample_updated_at=updated_at,
            )
            assert artifact.status is GrpoRewardEvaluationStatus.INVALID
            for completion in artifact.completions:
                assert completion.status is GrpoRewardCandidateStatus.INVALID
                assert completion.reward is None
                assert completion.error_code in {
                    'dimension_mismatch',
                    'malformed_dimension_score',
                    'dimension_score_out_of_range',
                    'malformed_dimension_reason',
                }
        assert rubric_snapshot.dimensions
    finally:
        repository.close()


@pytest.mark.asyncio
async def test_persistence_concurrency_and_duplicate_versions(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain, rubric = _accepted_rubric(repository)
        snapshot = _snapshot()
        sample, updated_at = _stored_sample(repository, _sample(snapshot))
        request = _request(sample, snapshot, rubric)
        rubric_snapshot = rubric_snapshot_from_chain_rubric(rubric)
        valid = _valid_response(
            rubric_snapshot,
            {dimension.name: 0.8 for dimension in rubric.dimensions},
        )

        async def evaluate(sample_updated_at: str, sample_value: DatasetSample | None = None):
            return await evaluate_grpo_candidates(
                sample=sample_value or sample,
                snapshot=snapshot,
                rubric=rubric,
                chain=chain,
                request=request,
                graph_scope=SCOPE,
                llm_call=FakeLLM([valid, valid]),
                teacher_model_id='teacher-v1',
                actor='preparer-1',
                sample_updated_at=sample_updated_at,
            )

        stale_artifact = await evaluate('stale-updated-at')
        with pytest.raises(GrpoRewardConflictError):
            persist_grpo_reward_artifact(repository, stale_artifact, actor='preparer-1')

        artifact = await evaluate(updated_at)
        persist_grpo_reward_artifact(repository, artifact, actor='preparer-1')
        with pytest.raises(GrpoRewardVersionConflictError):
            persist_grpo_reward_artifact(repository, artifact, actor='preparer-1')

        approved = sample.model_copy(update={'status': DatasetStatus.APPROVED})
        approved_samples = DatasetSampleRepository(repository)
        with pytest.raises(GrpoRewardConflictError):
            await evaluate(updated_at, approved)
        assert approved_samples.get(sample.sample_id).status is DatasetStatus.NEEDS_REVIEW

        latest = review_grpo_reward_artifact(
            repository,
            artifact,
            action='reject',
            reviewer='reviewer-1',
            note='需要重新评分',
            actor='reviewer-1',
            expected_version=1,
        )
        assert latest.version == 2
        assert latest.review_status is GrpoRewardReviewStatus.REJECTED
        assert latest.review_note == '需要重新评分'
        with pytest.raises(GrpoRewardVersionConflictError):
            review_grpo_reward_artifact(
                repository,
                artifact,
                action='accept',
                reviewer='reviewer-2',
                note='stale',
                actor='reviewer-2',
                expected_version=1,
            )
    finally:
        repository.close()
