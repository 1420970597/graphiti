from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from business_core.datasets import Rubric, grpo_rubric_hash
from business_core.documents import EvidenceRef, SourceLocator
from pydantic import ValidationError

from graph_service.business.chain_rubrics import (
    CHAIN_RUBRIC_CONFIG_VERSION_V1,
    ChainRubricCreate,
    ChainRubricDimensionKind,
    ChainRubricPolicyStatus,
    ChainRubricSourceInputs,
    ChainRubricStatus,
    ChainRubricValidationError,
    ChainRubricVersionConflictError,
    GenerationTemplateSource,
    ScenarioSnapshotSource,
    accept_chain_rubric,
    chain_rubric_eligible_for_scoring,
    chain_rubric_evidence_sha256,
    chain_rubric_fingerprint,
    chain_rubric_review_is_valid,
    chain_rubric_validation_errors,
    create_chain_rubric,
    create_chain_rubric_version,
    derive_chain_rubric,
    get_chain_rubric,
    get_chain_rubric_versions,
    invalidate_chain_rubric_review,
    list_chain_rubrics,
    reject_chain_rubric,
    validate_chain_rubric,
)
from graph_service.business.decision_chains import (
    DecisionChainCreate,
    DecisionChainStatus,
    create_decision_chain,
    create_decision_chain_version,
    decision_chain_evidence_fingerprint,
    invalidate_decision_chain_review,
)
from graph_service.business.graph_corrections import save_correction
from graph_service.business.models import GenerationTemplateKind
from graph_service.business.repository import BusinessRepository

SCOPE = 'graph-a'
OTHER_SCOPE = 'graph-b'
CORPUS_A = 'corpus-a'
CORPUS_B = 'corpus-b'
SCENARIO_ID = uuid4()
SCENARIO_TEMPLATE_ID = uuid4()
ANSWER_TEMPLATE_ID = uuid4()
THINK_TEMPLATE_ID = uuid4()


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


def _chain_payload(*, graph_scope: str = SCOPE, title: str = 'Chain', **overrides) -> dict:
    evidence_one = _evidence('doc-1', 'chunk-1')
    evidence_two = _evidence('doc-2', 'chunk-2')
    payload = {
        'graph_scope': graph_scope,
        'title': title,
        'description': 'Decision chain description',
        'steps': [
            {
                'step_id': 's1',
                'order_index': 0,
                'title': 'Establish facts',
                'description': 'Collect verified facts for the scenario.',
                'step_type': 'analysis',
                'entity_uuids': ['entity-1'],
                'edge_uuids': ['edge-1'],
                'evidence': [evidence_one],
            },
            {
                'step_id': 's2',
                'order_index': 1,
                'title': 'Derive decision',
                'description': 'Derive the recommended action from the facts.',
                'step_type': 'decision',
                'entity_uuids': ['entity-2'],
                'edge_uuids': ['edge-2'],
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
            },
            {
                'source_step_id': 's1',
                'target_step_id': 's2',
                'relation_type': 'supports',
                'required': False,
            },
        ],
        'entity_uuids': ['entity-1', 'entity-2'],
        'edge_uuids': ['edge-1', 'edge-2'],
        'evidence': [evidence_one, evidence_two],
        'extraction_profile_version': 2,
        'extraction_profile_hash': 'a' * 64,
    }
    payload.update(overrides)
    return payload


def _accepted_chain(
    repository: BusinessRepository,
    *,
    graph_scope: str = SCOPE,
    title: str = 'Chain',
    **overrides,
):
    payload = _chain_payload(graph_scope=graph_scope, title=title, **overrides)
    draft = create_decision_chain(
        repository,
        DecisionChainCreate.model_validate(payload),
        actor='tester',
    )
    fingerprint = decision_chain_evidence_fingerprint(draft)
    return create_decision_chain_version(
        repository,
        draft.chain_id,
        DecisionChainCreate.model_validate(
            {
                **payload,
                'status': DecisionChainStatus.ACCEPTED.value,
                'reviewer': 'reviewer-1',
                'reviewed_at': datetime.now(UTC).isoformat(),
                'reviewed_evidence_sha256': fingerprint,
            }
        ),
        expected_version=draft.version,
        actor='reviewer-1',
    )


def _source_inputs() -> tuple[
    ScenarioSnapshotSource, GenerationTemplateSource, GenerationTemplateSource
]:
    scenario = ScenarioSnapshotSource(
        scenario_id=SCENARIO_ID,
        snapshot_version=3,
        template_id=SCENARIO_TEMPLATE_ID,
        template_version=2,
        graph_scope=SCOPE,
    )
    answer = GenerationTemplateSource(
        template_id=ANSWER_TEMPLATE_ID,
        version=4,
        template_kind=GenerationTemplateKind.ANSWER,
        content_sha256='b' * 64,
    )
    think = GenerationTemplateSource(
        template_id=THINK_TEMPLATE_ID,
        version=5,
        template_kind=GenerationTemplateKind.THINK,
        content_sha256='c' * 64,
    )
    return scenario, answer, think


def test_derive_maps_steps_dependencies_and_fr18_criteria() -> None:
    repository = BusinessRepository(':memory:')
    try:
        chain = _accepted_chain(repository)
        scenario, answer, think = _source_inputs()
        derived = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_B, CORPUS_A],
            task_goals=['保持引用完整并给出结论'],
            created_by='preparer-1',
            scenario_snapshot=scenario,
            answer_template=answer,
            think_template=think,
        )
    finally:
        repository.close()

    assert derived.graph_scope == SCOPE
    assert derived.corpus_scope == [CORPUS_A, CORPUS_B]
    assert derived.decision_chain_id == chain.chain_id
    assert derived.decision_chain_version == chain.version
    assert derived.decision_chain_evidence_sha256 == chain.reviewed_evidence_sha256
    assert derived.provenance.decision_chain_evidence_sha256 == (
        decision_chain_evidence_fingerprint(chain)
    )
    assert derived.status == ChainRubricStatus.NEEDS_REVIEW
    assert derived.provenance.extraction_profile_version == 2
    assert derived.provenance.extraction_profile_hash == 'a' * 64
    assert derived.provenance.config_version == CHAIN_RUBRIC_CONFIG_VERSION_V1
    assert derived.provenance.generator_version == 'chain-rubric-generator.v1'
    assert derived.provenance.policy_status is ChainRubricPolicyStatus.PROVISIONAL_DEFAULT
    assert '不是已签收评分政策' in derived.provenance.policy_note
    assert derived.provenance.task_goals == ['保持引用完整并给出结论']
    assert derived.provenance.evidence_sha256 == chain_rubric_evidence_sha256(derived.dimensions)
    assert derived.provenance.source_inputs.scenario_snapshot == scenario
    assert derived.provenance.source_inputs.answer_template == answer
    assert derived.provenance.source_inputs.think_template == think
    assert derived.provenance.source_inputs.model_dump(mode='json') == {
        'scenario_snapshot': scenario.model_dump(mode='json'),
        'answer_template': answer.model_dump(mode='json'),
        'think_template': think.model_dump(mode='json'),
    }
    assert derived.minimum_score == 0.7
    assert (derived.scale_min, derived.scale_max) == (0.0, 1.0)

    by_name = {dimension.name: dimension for dimension in derived.dimensions}
    assert {
        'evidence_support',
        'scenario_constraint_consistency',
        'answer_completeness',
        'template_adherence',
    }.issubset(by_name)
    assert by_name['evidence_support'].kind is ChainRubricDimensionKind.EVIDENCE_SUPPORT
    assert by_name['scenario_constraint_consistency'].kind is (
        ChainRubricDimensionKind.SCENARIO_CONSTRAINT_CONSISTENCY
    )
    assert by_name['answer_completeness'].kind is ChainRubricDimensionKind.ANSWER_COMPLETENESS
    assert by_name['template_adherence'].kind is ChainRubricDimensionKind.TEMPLATE_ADHERENCE
    assert by_name['template_adherence'].chain_step_ids == ['s1', 's2']

    step_one = by_name['step:s1']
    assert step_one.kind is ChainRubricDimensionKind.DECISION_STEP
    assert step_one.step_id == 's1'
    assert step_one.order_index == 0
    assert step_one.chain_step_ids == ['s1']
    assert step_one.prerequisite_step_ids == []
    assert step_one.evidence == list(chain.steps[0].evidence)
    assert step_one.version_source == CHAIN_RUBRIC_CONFIG_VERSION_V1
    assert 'step_id=s1' in step_one.description
    assert 'Establish facts' in step_one.description
    assert '未满足' in step_one.description

    step_two = by_name['step:s2']
    assert step_two.step_id == 's2'
    assert step_two.prerequisite_step_ids == ['s1']
    assert step_two.chain_step_ids == ['s1', 's2']
    assert step_two.evidence == list(chain.steps[1].evidence)

    dependency_by_key = {
        (dimension.source_step_id, dimension.target_step_id, dimension.relation_type): dimension
        for dimension in derived.dimensions
        if dimension.kind is ChainRubricDimensionKind.STEP_DEPENDENCY
    }
    assert {dimension.name for dimension in dependency_by_key.values()} == {
        'dependency:1',
        'dependency:2',
    }
    prerequisite = dependency_by_key[('s1', 's2', 'prerequisite')]
    assert prerequisite.name == 'dependency:1'
    assert prerequisite.required is True
    assert prerequisite.chain_step_ids == ['s1', 's2']
    assert prerequisite.evidence
    assert 'step_id=s1' in prerequisite.description
    assert 'step_id=s2' in prerequisite.description
    assert '回答必须体现必需链路依赖' in prerequisite.description
    supports = dependency_by_key[('s1', 's2', 'supports')]
    assert supports.name == 'dependency:2'
    assert supports.required is False
    assert '要求级别=可选' in supports.description
    assert '不要求必须提及该可选依赖' in supports.description

    goal = by_name['task_goal:1']
    assert goal.kind is ChainRubricDimensionKind.TASK_GOAL
    assert goal.task_goal == '保持引用完整并给出结论'
    assert goal.chain_step_ids == ['s1', 's2']
    assert goal.evidence

    for dimension in derived.dimensions:
        assert dimension.evidence
        assert dimension.chain_step_ids
        assert dimension.weight == 1.0
        assert dimension.minimum_score == 0.7
        assert (dimension.scale_min, dimension.scale_max) == (0.0, 1.0)
        assert dimension.version_source == CHAIN_RUBRIC_CONFIG_VERSION_V1
        assert dimension.description.strip()
        assert len(dimension.description.strip()) >= 10

    validate_chain_rubric(derived, chain)
    assert chain_rubric_validation_errors(derived, chain) == []


def test_derivation_requires_review_valid_and_eligible_chain(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        payload = _chain_payload()
        draft = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(payload),
            actor='tester',
        )
        with pytest.raises(ValueError, match='accepted'):
            derive_chain_rubric(draft, corpus_scope=[CORPUS_A])

        accepted = _accepted_chain(repository)
        with pytest.raises(ValueError, match='unsupported chain rubric config_version'):
            derive_chain_rubric(
                accepted,
                corpus_scope=[CORPUS_A],
                config_version='chain-rubric.v999',
            )
        with pytest.raises(ValueError, match='unique'):
            derive_chain_rubric(
                accepted,
                corpus_scope=[CORPUS_A],
                task_goals=['same goal', 'same goal'],
            )

        tampered = accepted.model_copy(update={'title': 'Tampered after review'})
        with pytest.raises(ValueError, match='invalid or stale'):
            derive_chain_rubric(tampered, corpus_scope=[CORPUS_A])

        invalidated = invalidate_decision_chain_review(
            repository, accepted, reason='changed', actor='tester'
        )
        with pytest.raises(ValueError, match='accepted'):
            derive_chain_rubric(invalidated, corpus_scope=[CORPUS_A])

        source_payload = _chain_payload(steps=[], step_relations=[], title='No steps')
        no_steps_draft = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(source_payload),
            actor='tester',
        )
        no_steps_accepted = create_decision_chain_version(
            repository,
            no_steps_draft.chain_id,
            DecisionChainCreate.model_validate(
                {
                    **source_payload,
                    'status': DecisionChainStatus.ACCEPTED.value,
                    'reviewer': 'reviewer-1',
                    'reviewed_at': datetime.now(UTC).isoformat(),
                    'reviewed_evidence_sha256': decision_chain_evidence_fingerprint(no_steps_draft),
                }
            ),
            expected_version=no_steps_draft.version,
            actor='reviewer-1',
        )
        with pytest.raises(ValueError, match='not eligible'):
            derive_chain_rubric(no_steps_accepted, corpus_scope=[CORPUS_A])

        no_step_evidence_payload = _chain_payload(title='Missing step evidence')
        no_step_evidence_payload['steps'][0]['evidence'] = []
        missing_draft = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(no_step_evidence_payload),
            actor='tester',
        )
        missing_accepted = create_decision_chain_version(
            repository,
            missing_draft.chain_id,
            DecisionChainCreate.model_validate(
                {
                    **no_step_evidence_payload,
                    'status': DecisionChainStatus.ACCEPTED.value,
                    'reviewer': 'reviewer-1',
                    'reviewed_at': datetime.now(UTC).isoformat(),
                    'reviewed_evidence_sha256': decision_chain_evidence_fingerprint(missing_draft),
                }
            ),
            expected_version=missing_draft.version,
            actor='reviewer-1',
        )
        with pytest.raises(ValueError, match='not eligible'):
            derive_chain_rubric(missing_accepted, corpus_scope=[CORPUS_A])

        rejected_payload = _chain_payload(title='Rejected chain')
        rejected_draft = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(rejected_payload),
            actor='tester',
        )
        rejected = create_decision_chain_version(
            repository,
            rejected_draft.chain_id,
            DecisionChainCreate.model_validate(
                {
                    **rejected_payload,
                    'status': DecisionChainStatus.REJECTED.value,
                    'reviewer': 'reviewer-1',
                    'reviewed_at': datetime.now(UTC).isoformat(),
                    'reviewed_evidence_sha256': decision_chain_evidence_fingerprint(rejected_draft),
                }
            ),
            expected_version=rejected_draft.version,
            actor='reviewer-1',
        )
        with pytest.raises(ValueError, match='accepted'):
            derive_chain_rubric(rejected, corpus_scope=[CORPUS_A])
    finally:
        repository.close()


def test_fingerprint_is_deterministic_and_legacy_rubric_compatibility() -> None:
    repository = BusinessRepository(':memory:')
    try:
        chain = _accepted_chain(repository)
        scenario, answer, think = _source_inputs()
        first = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_B, CORPUS_A],
            scenario_snapshot=scenario,
            answer_template=answer,
            think_template=think,
        )
        second = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_A, CORPUS_B],
            scenario_snapshot=scenario,
            answer_template=answer,
            think_template=think,
        )
        legacy_derived = derive_chain_rubric(chain, corpus_scope=[CORPUS_A])

        first_fingerprint = chain_rubric_fingerprint(first)
        assert chain_rubric_fingerprint(second) == first_fingerprint
        reordered = first.model_copy(update={'dimensions': list(reversed(first.dimensions))})
        assert chain_rubric_fingerprint(reordered) == first_fingerprint
        assert (
            chain_rubric_fingerprint(first.model_copy(update={'metadata': {'context': 'test'}}))
            != first_fingerprint
        )
        changed_source = first.model_copy(
            update={
                'provenance': first.provenance.model_copy(
                    update={
                        'source_inputs': ChainRubricSourceInputs(
                            scenario_snapshot=scenario,
                            answer_template=answer.model_copy(update={'version': 9}),
                            think_template=think,
                        )
                    }
                )
            }
        )
        assert chain_rubric_fingerprint(changed_source) != first_fingerprint
        edited_dimensions = [
            dimension.model_copy(update={'description': dimension.description + ' 补充条件。'})
            if dimension.name == 'step:s1'
            else dimension
            for dimension in first.dimensions
        ]
        assert (
            chain_rubric_fingerprint(first.model_copy(update={'dimensions': edited_dimensions}))
            != first_fingerprint
        )

        stored = create_chain_rubric(repository, legacy_derived, actor='preparer-1')
        legacy = stored.to_scoring_rubric()
        assert isinstance(legacy, Rubric)
        assert legacy.version == f'chain-rubric.v1:chain-v{chain.version}:rubric-v1'
        assert legacy.rubric_id == str(stored.rubric_id)
        assert set(legacy.dimensions) == {dimension.name for dimension in stored.dimensions}
        assert legacy.weights == {
            dimension.name: dimension.weight for dimension in stored.dimensions
        }
        assert legacy.minimum_score == 0.7
        validated = Rubric.model_validate(legacy.model_dump(mode='json'))
        assert grpo_rubric_hash(validated.model_dump(mode='json')) == grpo_rubric_hash(
            legacy.model_dump(mode='json')
        )
    finally:
        repository.close()


def test_persistence_versions_review_invalidation_scope_and_immutability(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    repository = BusinessRepository(database_path)
    try:
        chain = _accepted_chain(repository)
        derived = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_A],
            created_by='preparer-1',
        )
        stored = create_chain_rubric(repository, derived, actor='preparer-1')
        assert stored.version == 1
        assert stored.status == ChainRubricStatus.NEEDS_REVIEW
        assert stored.reviewed_at is None
        assert stored.reviewed_content_sha256 is None

        loaded = get_chain_rubric(repository, stored.rubric_id, graph_scope=SCOPE)
        assert loaded is not None
        assert loaded == stored
        assert get_chain_rubric(repository, stored.rubric_id, graph_scope=OTHER_SCOPE) is None
        assert (
            get_chain_rubric(
                repository,
                stored.rubric_id,
                graph_scope=SCOPE,
                allowed_corpus_ids={CORPUS_B},
            )
            is None
        )
        assert (
            get_chain_rubric(
                repository,
                stored.rubric_id,
                graph_scope=SCOPE,
                allowed_corpus_ids={CORPUS_A},
            )
            is not None
        )
        with pytest.raises(ValueError, match='graph_scope is required'):
            get_chain_rubric(repository, stored.rubric_id)
        with pytest.raises(ValueError, match='graph_scope is required'):
            list_chain_rubrics(repository)
        assert (
            list_chain_rubrics(
                repository,
                decision_chain_id=chain.chain_id,
                graph_scope=SCOPE,
                allowed_corpus_ids={CORPUS_B},
            )
            == []
        )
        assert (
            len(
                list_chain_rubrics(
                    repository,
                    decision_chain_id=chain.chain_id,
                    graph_scope=SCOPE,
                    allowed_corpus_ids={CORPUS_A},
                )
            )
            == 1
        )

        with pytest.raises(ValueError, match='graph scope cannot change'):
            create_chain_rubric_version(
                repository,
                stored.rubric_id,
                derive_chain_rubric(chain, corpus_scope=[CORPUS_A]).model_copy(
                    update={'graph_scope': OTHER_SCOPE}
                ),
                expected_version=1,
                actor='preparer-1',
            )
        other_chain = _accepted_chain(repository, graph_scope=OTHER_SCOPE, title='Other chain')
        with pytest.raises(ValueError, match='decision chain cannot change'):
            create_chain_rubric_version(
                repository,
                stored.rubric_id,
                derive_chain_rubric(other_chain).model_copy(update={'graph_scope': SCOPE}),
                expected_version=1,
                actor='preparer-1',
            )

        accepted = accept_chain_rubric(
            repository,
            stored,
            reviewer='reviewer-1',
            note='ok',
            expected_version=1,
            actor='reviewer-1',
        )
        assert accepted.version == 2
        assert accepted.status == ChainRubricStatus.ACCEPTED
        assert accepted.reviewed_content_sha256 == chain_rubric_fingerprint(accepted)
        assert chain_rubric_review_is_valid(accepted, chain=chain)
        assert chain_rubric_eligible_for_scoring(accepted, chain=chain)
        stored_v1 = get_chain_rubric(repository, stored.rubric_id, 1, graph_scope=SCOPE)
        assert stored_v1 is not None
        assert stored_v1.status == ChainRubricStatus.NEEDS_REVIEW
        assert stored_v1.reviewed_content_sha256 is None

        with pytest.raises(ChainRubricVersionConflictError):
            create_chain_rubric_version(
                repository,
                stored.rubric_id,
                derived,
                expected_version=1,
                actor='preparer-1',
            )

        rejected = reject_chain_rubric(
            repository,
            accepted,
            reviewer='reviewer-1',
            note='not aligned',
            actor='reviewer-1',
        )
        assert rejected.version == 3
        assert rejected.status == ChainRubricStatus.REJECTED
        assert chain_rubric_review_is_valid(rejected, chain=chain)
        assert chain_rubric_eligible_for_scoring(rejected, chain=chain) is False
        with pytest.raises(ValueError, match='review note is required'):
            reject_chain_rubric(
                repository, rejected, reviewer='reviewer-1', note='', actor='reviewer-1'
            )

        invalidated = invalidate_chain_rubric_review(
            repository,
            rejected,
            reason='chain evidence changed',
            actor='admin-1',
            expected_version=3,
        )
        assert invalidated.version == 4
        assert invalidated.status == ChainRubricStatus.NEEDS_REVIEW
        assert invalidated.reviewer is None
        assert invalidated.reviewed_at is None
        assert invalidated.reviewed_content_sha256 is None
        assert invalidated.review_note == 'chain evidence changed'
        assert chain_rubric_review_is_valid(invalidated, chain=chain) is False
        with pytest.raises(ValueError, match='nonblank'):
            invalidate_chain_rubric_review(
                repository, invalidated, reason='   ', actor='admin-1', expected_version=4
            )

        revised = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_A],
            task_goals=['新增目标'],
            created_by='preparer-2',
        )
        version_five = create_chain_rubric_version(
            repository,
            stored.rubric_id,
            revised,
            expected_version=4,
            actor='preparer-2',
        )
        assert version_five.version == 5
        assert version_five.status == ChainRubricStatus.NEEDS_REVIEW
        assert [
            item.version
            for item in get_chain_rubric_versions(repository, stored.rubric_id, graph_scope=SCOPE)
        ] == [1, 2, 3, 4, 5]

        assert (
            chain_rubric_review_is_valid(accepted, current_decision_chain_evidence_sha256='0' * 64)
            is False
        )
        invalidated_chain = invalidate_decision_chain_review(
            repository, chain, reason='changed', actor='admin-1'
        )
        assert chain_rubric_review_is_valid(accepted, chain=invalidated_chain) is False
        assert chain_rubric_eligible_for_scoring(accepted, chain=invalidated_chain) is False
        errors = chain_rubric_validation_errors(accepted, invalidated_chain)
        assert any('accepted, review-valid and eligible' in error for error in errors)

        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'UPDATE decision_chain_rubrics SET payload = ? WHERE rubric_id = ? AND version = ?',
                ('{}', str(stored.rubric_id), 1),
            )
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'DELETE FROM decision_chain_rubrics WHERE rubric_id = ? AND version = ?',
                (str(stored.rubric_id), 1),
            )

        migration = repository._connection.execute(
            'SELECT 1 FROM schema_migrations WHERE version = 15'
        ).fetchone()
        assert migration is not None
        triggers = {
            row['name']
            for row in repository._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            )
        }
        assert {
            'immutable_decision_chain_rubrics_update',
            'immutable_decision_chain_rubrics_delete',
        } <= triggers
    finally:
        repository.close()


def test_rejects_malformed_rubrics_and_forged_review_state(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _accepted_chain(repository)
        derived = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_A],
            task_goals=['目标一'],
            scenario_snapshot=_source_inputs()[0],
        )

        def payload() -> dict:
            return derived.model_dump(mode='python')

        generic = payload()
        for dimension in generic['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['description'] = '质量好'
        with pytest.raises(ValidationError, match='determinable'):
            ChainRubricCreate.model_validate(generic)

        short = payload()
        for dimension in short['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['description'] = '太短'
        with pytest.raises(ValidationError, match='determinable'):
            ChainRubricCreate.model_validate(short)

        no_evidence = payload()
        for dimension in no_evidence['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['evidence'] = []
        with pytest.raises(ValidationError, match='applicable evidence'):
            ChainRubricCreate.model_validate(no_evidence)

        no_step_refs = payload()
        for dimension in no_step_refs['dimensions']:
            if dimension['name'] == 'evidence_support':
                dimension['chain_step_ids'] = []
        with pytest.raises(ValidationError, match='chain_step_ids'):
            ChainRubricCreate.model_validate(no_step_refs)

        duplicate = payload()
        for dimension in duplicate['dimensions']:
            if dimension['name'] == 'step:s2':
                dimension['name'] = 'step:s1'
        with pytest.raises(ValidationError, match='unique'):
            ChainRubricCreate.model_validate(duplicate)

        missing_baseline = payload()
        missing_baseline['dimensions'] = [
            dimension
            for dimension in missing_baseline['dimensions']
            if dimension['name'] != 'template_adherence'
        ]
        with pytest.raises(ValidationError, match='missing required baseline dimension'):
            ChainRubricCreate.model_validate(missing_baseline)

        unknown_config = payload()
        unknown_config['provenance']['config_version'] = 'chain-rubric.v999'
        with pytest.raises(ValidationError, match='unsupported chain rubric config_version'):
            ChainRubricCreate.model_validate(unknown_config)

        wrong_weight = payload()
        for dimension in wrong_weight['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['weight'] = 3.0
        with pytest.raises(ValidationError, match='versioned config'):
            ChainRubricCreate.model_validate(wrong_weight)

        wrong_version_source = payload()
        for dimension in wrong_version_source['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['version_source'] = 'other-config'
        with pytest.raises(ValidationError, match='version_source'):
            ChainRubricCreate.model_validate(wrong_version_source)

        negative_weight = payload()
        for dimension in negative_weight['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['weight'] = -1.0
        with pytest.raises(ValidationError, match='non-negative'):
            ChainRubricCreate.model_validate(negative_weight)

        bool_weight = payload()
        for dimension in bool_weight['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['weight'] = True
        with pytest.raises(ValidationError, match='finite number'):
            ChainRubricCreate.model_validate(bool_weight)

        bad_scale = payload()
        bad_scale['scale_min'] = 0.9
        bad_scale['scale_max'] = 0.1
        with pytest.raises(ValidationError, match='scale'):
            ChainRubricCreate.model_validate(bad_scale)

        bad_threshold = payload()
        bad_threshold['minimum_score'] = 1.5
        with pytest.raises(ValidationError, match='minimum_score'):
            ChainRubricCreate.model_validate(bad_threshold)

        wrong_policy = payload()
        wrong_policy['provenance']['policy_status'] = 'approved'
        with pytest.raises(ValidationError):
            ChainRubricCreate.model_validate(wrong_policy)

        bad_scenario_scope = payload()
        bad_scenario_scope['provenance']['source_inputs']['scenario_snapshot']['graph_scope'] = (
            OTHER_SCOPE
        )
        with pytest.raises(ValidationError, match='graph_scope'):
            ChainRubricCreate.model_validate(bad_scenario_scope)

        missing_scenario_scope = payload()
        missing_scenario_scope['provenance']['source_inputs']['scenario_snapshot'][
            'graph_scope'
        ] = None
        with pytest.raises(ValidationError, match='graph_scope'):
            ChainRubricCreate.model_validate(missing_scenario_scope)

        bad_template_kind = payload()
        bad_template_kind['provenance']['source_inputs']['answer_template'] = {
            'template_id': str(uuid4()),
            'version': 1,
            'template_kind': 'think',
        }
        with pytest.raises(ValidationError, match='answer template'):
            ChainRubricCreate.model_validate(bad_template_kind)

        bad_fingerprint = payload()
        bad_fingerprint['status'] = 'accepted'
        bad_fingerprint['reviewer'] = 'reviewer-1'
        bad_fingerprint['reviewed_at'] = datetime.now(UTC).isoformat()
        bad_fingerprint['reviewed_content_sha256'] = '0' * 64
        with pytest.raises(ValidationError, match='fingerprint'):
            ChainRubricCreate.model_validate(bad_fingerprint)

        forged_payload = payload()
        forged_payload['status'] = 'accepted'
        forged_payload['reviewer'] = 'reviewer-1'
        forged_payload['reviewed_at'] = datetime.now(UTC).isoformat()
        forged_payload['reviewed_content_sha256'] = chain_rubric_fingerprint(derived)
        forged = ChainRubricCreate.model_validate(forged_payload)
        with pytest.raises(ValueError, match='cannot be created directly'):
            create_chain_rubric(repository, forged, actor='attacker')
        count = repository._connection.execute(
            'SELECT COUNT(*) FROM decision_chain_rubrics'
        ).fetchone()[0]
        assert count == 0

        missing_dependency = derived.model_copy(
            update={
                'dimensions': [
                    dimension
                    for dimension in derived.dimensions
                    if dimension.kind is not ChainRubricDimensionKind.STEP_DEPENDENCY
                ]
            }
        )
        errors = chain_rubric_validation_errors(missing_dependency, chain)
        assert any('dependency' in error for error in errors)
        with pytest.raises(ValueError, match='dependency'):
            validate_chain_rubric(missing_dependency, chain)

        foreign_evidence = derived.model_copy(
            update={
                'dimensions': [
                    dimension.model_copy(update={'evidence': [_evidence('foreign-doc', 'foreign')]})
                    if dimension.name == 'step:s1'
                    else dimension
                    for dimension in derived.dimensions
                ]
            }
        )
        assert any(
            'evidence must come from the decision chain' in error
            for error in chain_rubric_validation_errors(foreign_evidence, chain)
        )

        unknown_step_ref = derived.model_copy(
            update={
                'dimensions': [
                    dimension.model_copy(update={'chain_step_ids': ['unknown-step']})
                    if dimension.name == 'step:s1'
                    else dimension
                    for dimension in derived.dimensions
                ]
            }
        )
        assert any(
            'unknown decision chain steps' in error
            for error in chain_rubric_validation_errors(unknown_step_ref, chain)
        )
    finally:
        repository.close()


def _rubric_persistence_state(
    repository: BusinessRepository,
) -> tuple[int, int, list[tuple[int, str]]]:
    rubric_count = repository._connection.execute(
        'SELECT COUNT(*) FROM decision_chain_rubrics'
    ).fetchone()[0]
    audit_count = repository._connection.execute(
        "SELECT COUNT(*) FROM audit_events WHERE action = 'decision_chain_rubric_version_created'"
    ).fetchone()[0]
    versions = [
        (row[0], row[1])
        for row in repository._connection.execute(
            'SELECT version, status FROM decision_chain_rubrics ORDER BY rubric_id, version'
        ).fetchall()
    ]
    return rubric_count, audit_count, versions


def test_persistence_and_review_validate_pinned_chain_provenance(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _accepted_chain(repository)
        derived = derive_chain_rubric(chain, corpus_scope=[CORPUS_A])
        foreign_evidence = _evidence('foreign-doc', 'foreign-chunk')
        bad_dimensions = [
            dimension.model_copy(update={'evidence': [foreign_evidence]})
            if dimension.name == 'step:s1'
            else dimension
            for dimension in derived.dimensions
        ]
        bad_request = derived.model_copy(
            update={
                'dimensions': bad_dimensions,
                'provenance': derived.provenance.model_copy(
                    update={'evidence_sha256': chain_rubric_evidence_sha256(bad_dimensions)}
                ),
            }
        )
        with pytest.raises(ChainRubricValidationError, match='evidence must come from'):
            create_chain_rubric(repository, bad_request, actor='preparer-1')
        assert _rubric_persistence_state(repository) == (0, 0, [])

        stored = create_chain_rubric(repository, derived, actor='preparer-1')
        before = _rubric_persistence_state(repository)
        with pytest.raises(ChainRubricValidationError, match='evidence must come from'):
            create_chain_rubric_version(
                repository,
                stored.rubric_id,
                bad_request,
                expected_version=1,
                actor='preparer-1',
            )
        assert _rubric_persistence_state(repository) == before

        forged_provenance = stored.provenance.model_copy(
            update={'decision_chain_evidence_sha256': '0' * 64}
        )
        forged_fingerprint = stored.model_copy(
            update={
                'decision_chain_evidence_sha256': '0' * 64,
                'provenance': forged_provenance,
            }
        )
        with pytest.raises(ChainRubricValidationError, match='fingerprint must match'):
            accept_chain_rubric(
                repository,
                forged_fingerprint,
                reviewer='reviewer-1',
                expected_version=1,
                actor='reviewer-1',
            )
        assert _rubric_persistence_state(repository) == before

        edited_dimensions = [
            dimension.model_copy(update={'description': dimension.description + ' 补充核对条件。'})
            if dimension.name == 'step:s1'
            else dimension
            for dimension in stored.dimensions
        ]
        forged_content = stored.model_copy(update={'dimensions': edited_dimensions})
        with pytest.raises(ChainRubricVersionConflictError, match='content must match'):
            accept_chain_rubric(
                repository,
                forged_content,
                reviewer='reviewer-1',
                expected_version=1,
                actor='reviewer-1',
            )
        assert _rubric_persistence_state(repository) == before

        forged_version = stored.model_copy(
            update={
                'decision_chain_version': 99,
                'provenance': stored.provenance.model_copy(update={'decision_chain_version': 99}),
            }
        )
        with pytest.raises(ChainRubricValidationError, match='pinned decision chain version'):
            accept_chain_rubric(
                repository,
                forged_version,
                reviewer='reviewer-1',
                expected_version=1,
                actor='reviewer-1',
            )
        assert _rubric_persistence_state(repository) == before
    finally:
        repository.close()


def test_stale_correction_revision_rejected_at_persistence(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        save_correction(
            repository,
            graph_scope=SCOPE,
            edge_uuid='edge-1',
            expected_revision=0,
            raw_evidence_sha256='b' * 64,
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            action='merge',
            endpoint='source',
            target_uuid='entity-1-merged',
            merge_document_ids=('doc-1',),
            actor='admin-1',
            reason='first correction',
        )
        chain = _accepted_chain(
            repository,
            title='Correction dependency chain',
            correction_dependencies=[{'graph_scope': SCOPE, 'edge_uuid': 'edge-1', 'revision': 1}],
        )
        derived = derive_chain_rubric(chain, corpus_scope=[CORPUS_A])
        stored = create_chain_rubric(repository, derived, actor='preparer-1')
        before = _rubric_persistence_state(repository)
        save_correction(
            repository,
            graph_scope=SCOPE,
            edge_uuid='edge-1',
            expected_revision=1,
            raw_evidence_sha256='b' * 64,
            source_node_uuid='entity-1',
            target_node_uuid='entity-2',
            action='split',
            endpoint='target',
            target_uuid=None,
            actor='admin-1',
            reason='second correction',
        )
        fresh = derive_chain_rubric(chain, corpus_scope=[CORPUS_A])
        with pytest.raises(ChainRubricValidationError, match='stale or inconsistent'):
            create_chain_rubric(repository, fresh, actor='preparer-1')
        errors = chain_rubric_validation_errors(fresh, chain, repository=repository)
        assert any('stale or inconsistent' in error for error in errors)
        with pytest.raises(ChainRubricValidationError, match='stale or inconsistent'):
            accept_chain_rubric(
                repository,
                stored,
                reviewer='reviewer-1',
                expected_version=1,
                actor='reviewer-1',
            )
        assert _rubric_persistence_state(repository) == before
        assert get_chain_rubric(repository, stored.rubric_id, graph_scope=SCOPE) is not None
    finally:
        repository.close()


def test_derivation_never_truncates_evidence_above_dimension_limit() -> None:
    repository = BusinessRepository(':memory:')
    try:
        step_one = [_evidence('doc-1', f'step-one-{index}') for index in range(256)]
        step_two = [_evidence('doc-1', f'step-two-{index}') for index in range(256)]
        boundary_payload = _chain_payload(title='Boundary evidence')
        boundary_payload['steps'][0]['evidence'] = step_one
        boundary_payload['steps'][1]['evidence'] = step_two
        boundary_payload['evidence'] = []
        boundary_chain = _accepted_chain(
            repository,
            title='Boundary evidence',
            steps=boundary_payload['steps'],
            evidence=[],
        )
        derived = derive_chain_rubric(boundary_chain, corpus_scope=[CORPUS_A])
        by_name = {dimension.name: dimension for dimension in derived.dimensions}
        assert len(by_name['evidence_support'].evidence) == 512
        assert len(by_name['dependency:1'].evidence) == 512
        assert len(by_name['step:s1'].evidence) == 256
        assert len(by_name['step:s2'].evidence) == 256

        extra_ref = _evidence('doc-1', 'overflow-extra')
        overflow_payload = _chain_payload(title='Overflow evidence')
        overflow_payload['steps'][0]['evidence'] = step_one
        overflow_payload['steps'][1]['evidence'] = step_two
        overflow_payload['evidence'] = [extra_ref]
        overflow_chain = _accepted_chain(
            repository,
            title='Overflow evidence',
            steps=overflow_payload['steps'],
            evidence=[extra_ref],
        )
        with pytest.raises(ChainRubricValidationError, match='exceeds the 512-reference limit'):
            derive_chain_rubric(overflow_chain, corpus_scope=[CORPUS_A])
        assert _rubric_persistence_state(repository) == (0, 0, [])
    finally:
        repository.close()


def test_migration_from_legacy_database_creates_rubric_schema(tmp_path) -> None:
    database_path = tmp_path / 'legacy.db'
    connection = sqlite3.connect(database_path)
    try:
        connection.execute(
            'CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)'
        )
        connection.execute(
            "INSERT INTO schema_migrations (version, applied_at) VALUES (1, '2020-01-01T00:00:00+00:00')"
        )
        connection.commit()
    finally:
        connection.close()

    repository = BusinessRepository(str(database_path))
    try:
        assert (
            repository._connection.execute(
                'SELECT 1 FROM schema_migrations WHERE version = 15'
            ).fetchone()
            is not None
        )
        assert (
            repository._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decision_chain_rubrics'"
            ).fetchone()
            is not None
        )
        assert (
            repository._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'decision_chain_rubrics_chain'"
            ).fetchone()
            is not None
        )
        chain = _accepted_chain(repository)
        stored = create_chain_rubric(
            repository,
            derive_chain_rubric(chain, corpus_scope=[CORPUS_A]),
            actor='preparer-1',
        )
        assert stored.version == 1
    finally:
        repository.close()
