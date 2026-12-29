from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest
from business_core.documents import EvidenceRef, SourceLocator
from pydantic import ValidationError

import graph_service.business.chain_rubrics as chain_rubrics_module
from graph_service.business.chain_rubrics import (
    ChainRubricCreate,
    ChainRubricDimensionKind,
    ChainRubricStatus,
    ChainRubricValidationError,
    ChainRubricVersionConflictError,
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
    accept_decision_chain,
    create_decision_chain,
    invalidate_decision_chain_review,
)
from graph_service.business.repository import BusinessRepository

SCOPE = 'graph-a'
OTHER_SCOPE = 'graph-b'
CORPUS_A = 'corpus-a'
CORPUS_B = 'corpus-b'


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


def _chain_payload(*, graph_scope: str = SCOPE, title: str = 'Chain') -> dict:
    evidence_one = _evidence('doc-1', 'chunk-1')
    evidence_two = _evidence('doc-2', 'chunk-2')
    return {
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


def _accepted_chain(repository: BusinessRepository, *, graph_scope: str = SCOPE):
    chain = create_decision_chain(
        repository,
        DecisionChainCreate.model_validate(
            _chain_payload(graph_scope=graph_scope, title=f'Chain {graph_scope}')
        ),
        actor='tester',
    )
    return accept_decision_chain(
        repository, chain, reviewer='reviewer-1', note='ok', actor='tester'
    )


def test_derive_maps_steps_and_dependencies_to_determinable_dimensions() -> None:
    repository = BusinessRepository(':memory:')
    try:
        chain = _accepted_chain(repository)
        derived = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_B, CORPUS_A],
            task_goals=['保持引用完整并给出结论'],
            created_by='preparer-1',
        )
    finally:
        repository.close()

    assert derived.graph_scope == SCOPE
    assert derived.corpus_scope == [CORPUS_A, CORPUS_B]
    assert derived.decision_chain_id == chain.chain_id
    assert derived.decision_chain_version == chain.version
    assert derived.decision_chain_evidence_sha256 == chain.reviewed_evidence_sha256
    assert derived.status == ChainRubricStatus.NEEDS_REVIEW
    assert derived.provenance.extraction_profile_version == 2
    assert derived.provenance.extraction_profile_hash == 'a' * 64
    assert derived.provenance.config_version == 'chain-rubric.v1'
    assert derived.provenance.generator_version == 'chain-rubric-generator.v1'
    assert derived.provenance.task_goals == ['保持引用完整并给出结论']
    assert derived.provenance.evidence_sha256 == chain_rubric_evidence_sha256(derived.dimensions)
    assert derived.minimum_score == 0.7
    assert (derived.scale_min, derived.scale_max) == (0.0, 1.0)

    by_name = {dimension.name: dimension for dimension in derived.dimensions}
    assert {
        'evidence_support',
        'scenario_constraint_consistency',
        'answer_completeness',
        'template_adherence',
    }.issubset(by_name)
    assert by_name['step:s1'].kind == ChainRubricDimensionKind.DECISION_STEP
    assert by_name['step:s1'].step_id == 's1'
    assert by_name['step:s1'].order_index == 0
    assert by_name['step:s2'].step_id == 's2'
    assert by_name['step:s2'].prerequisite_step_ids == ['s1']
    assert 'step_id=s1' in by_name['step:s1'].description
    assert 'Establish facts' in by_name['step:s1'].description
    assert '未满足' in by_name['step:s1'].description
    assert by_name['step:s1'].evidence == list(chain.steps[0].evidence)
    assert by_name['step:s2'].evidence == list(chain.steps[1].evidence)

    dependency_by_key = {
        (dimension.source_step_id, dimension.target_step_id, dimension.relation_type): dimension
        for dimension in derived.dimensions
        if dimension.kind == ChainRubricDimensionKind.STEP_DEPENDENCY
    }
    assert {dimension.name for dimension in dependency_by_key.values()} == {
        'dependency:1',
        'dependency:2',
    }
    prerequisite = dependency_by_key[('s1', 's2', 'prerequisite')]
    assert prerequisite.name == 'dependency:1'
    assert prerequisite.kind == ChainRubricDimensionKind.STEP_DEPENDENCY
    assert prerequisite.source_step_id == 's1'
    assert prerequisite.target_step_id == 's2'
    assert prerequisite.relation_type == 'prerequisite'
    assert prerequisite.required is True
    assert prerequisite.evidence
    assert 'step_id=s1' in prerequisite.description
    assert 'step_id=s2' in prerequisite.description
    assert '回答必须体现必需链路依赖' in prerequisite.description
    assert '遗漏前置步骤或未给出对应证据支持，本维度判为未满足' in prerequisite.description
    supports = dependency_by_key[('s1', 's2', 'supports')]
    assert supports.name == 'dependency:2'
    assert supports.relation_type == 'supports'
    assert supports.required is False
    assert '要求级别=可选' in supports.description
    assert '不要求必须提及该可选依赖' in supports.description
    assert '遗漏该可选依赖或未单独引用其证据不视为未满足' in supports.description
    assert '回答必须体现' not in supports.description
    assert '遗漏前置步骤或未给出对应证据支持，本维度判为未满足' not in supports.description
    assert by_name['task_goal:1'].kind == ChainRubricDimensionKind.TASK_GOAL
    assert by_name['task_goal:1'].task_goal == '保持引用完整并给出结论'
    for dimension in derived.dimensions:
        assert dimension.evidence
        assert dimension.weight == 1.0
        assert dimension.minimum_score == 0.7
        assert dimension.description.strip()
        assert len(dimension.description.strip()) >= 10
    validate_chain_rubric(derived, chain)
    assert chain_rubric_validation_errors(derived, chain) == []


def test_derivation_requires_accepted_eligible_chain_and_known_config(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(_chain_payload()),
            actor='tester',
        )
        with pytest.raises(ValueError, match='accepted'):
            derive_chain_rubric(chain, corpus_scope=[CORPUS_A])
        accepted = accept_decision_chain(
            repository, chain, reviewer='reviewer-1', note='ok', actor='tester'
        )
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
        invalidated = invalidate_decision_chain_review(
            repository, accepted, reason='changed', actor='tester'
        )
        with pytest.raises(ValueError, match='accepted'):
            derive_chain_rubric(invalidated, corpus_scope=[CORPUS_A])
    finally:
        repository.close()


def test_fingerprint_is_stable_to_input_order_and_tracks_content() -> None:
    repository = BusinessRepository(':memory:')
    try:
        chain = _accepted_chain(repository)
        first = derive_chain_rubric(chain, corpus_scope=[CORPUS_B, CORPUS_A])
        second = derive_chain_rubric(chain, corpus_scope=[CORPUS_A, CORPUS_B])
    finally:
        repository.close()

    first_fingerprint = chain_rubric_fingerprint(first)
    assert chain_rubric_fingerprint(second) == first_fingerprint
    reordered = first.model_copy(update={'dimensions': list(reversed(first.dimensions))})
    assert chain_rubric_fingerprint(reordered) == first_fingerprint
    assert chain_rubric_fingerprint(first.model_copy(update={'metadata': {'context': 'test'}})) != (
        first_fingerprint
    )
    edited_dimensions = [
        dimension.model_copy(update={'description': dimension.description + ' 补充条件。'})
        if dimension.name == 'step:s1'
        else dimension
        for dimension in first.dimensions
    ]
    assert chain_rubric_fingerprint(first.model_copy(update={'dimensions': edited_dimensions})) != (
        first_fingerprint
    )


def test_persistence_version_scope_isolation_review_and_immutability(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _accepted_chain(repository)
        derived = derive_chain_rubric(chain, corpus_scope=[CORPUS_A], created_by='preparer-1')
        stored = create_chain_rubric(repository, derived, actor='preparer-1')
        assert stored.version == 1
        assert stored.status == ChainRubricStatus.NEEDS_REVIEW
        assert (
            stored.to_scoring_rubric().version
            == f'chain-rubric.v1:chain-v{chain.version}:rubric-v1'
        )
        assert set(stored.to_scoring_rubric().dimensions) == {
            dimension.name for dimension in stored.dimensions
        }

        loaded = get_chain_rubric(repository, stored.rubric_id, graph_scope=SCOPE)
        assert loaded is not None
        assert loaded.to_scoring_rubric().dimensions == stored.to_scoring_rubric().dimensions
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

        with pytest.raises(ChainRubricVersionConflictError):
            create_chain_rubric_version(
                repository,
                stored.rubric_id,
                derived,
                expected_version=1,
                actor='preparer-1',
            )
        with pytest.raises(ValueError, match='graph scope cannot change'):
            create_chain_rubric_version(
                repository,
                stored.rubric_id,
                derive_chain_rubric(chain, corpus_scope=[CORPUS_A]).model_copy(
                    update={'graph_scope': OTHER_SCOPE}
                ),
                expected_version=2,
                actor='preparer-1',
            )

        revised = derive_chain_rubric(
            chain,
            corpus_scope=[CORPUS_A],
            task_goals=['新增目标'],
            created_by='preparer-2',
        )
        version_three = create_chain_rubric_version(
            repository,
            stored.rubric_id,
            revised,
            expected_version=2,
            actor='preparer-2',
        )
        assert version_three.version == 3
        assert version_three.status == ChainRubricStatus.NEEDS_REVIEW
        assert len(get_chain_rubric_versions(repository, stored.rubric_id, graph_scope=SCOPE)) == 3
        assert (
            len(
                list_chain_rubrics(
                    repository,
                    decision_chain_id=chain.chain_id,
                    graph_scope=SCOPE,
                    allowed_corpus_ids={CORPUS_A},
                )
            )
            == 3
        )
        assert (
            list_chain_rubrics(
                repository,
                decision_chain_id=chain.chain_id,
                graph_scope=SCOPE,
                allowed_corpus_ids={CORPUS_B},
            )
            == []
        )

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
        versions = [
            row[0]
            for row in repository._connection.execute(
                'SELECT version FROM schema_migrations ORDER BY version'
            ).fetchall()
        ]
        assert versions == [*range(1, 9), 14]
        assert 9 not in versions
    finally:
        repository.close()


def test_invalidation_and_rejected_review(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _accepted_chain(repository)
        stored = create_chain_rubric(
            repository,
            derive_chain_rubric(chain, corpus_scope=[CORPUS_A]),
            actor='preparer-1',
        )
        accepted = accept_chain_rubric(
            repository, stored, reviewer='reviewer-1', note='ok', actor='reviewer-1'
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

        assert (
            chain_rubric_review_is_valid(accepted, current_decision_chain_evidence_sha256='0' * 64)
            is False
        )
        invalidated_chain = invalidate_decision_chain_review(
            repository, chain, reason='changed', actor='admin-1'
        )
        assert chain_rubric_review_is_valid(accepted, chain=invalidated_chain) is False
    finally:
        repository.close()


def test_rejects_malformed_rubrics_and_forged_review_state(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = _accepted_chain(repository)
        derived = derive_chain_rubric(chain, corpus_scope=[CORPUS_A])

        def payload() -> dict:
            return derived.model_dump(mode='python')

        generic = payload()
        for dimension in generic['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['description'] = '质量好'
        with pytest.raises(ValidationError, match='determinable'):
            ChainRubricCreate.model_validate(generic)

        no_evidence = payload()
        for dimension in no_evidence['dimensions']:
            if dimension['name'] == 'step:s1':
                dimension['evidence'] = []
        with pytest.raises(ValidationError, match='applicable evidence'):
            ChainRubricCreate.model_validate(no_evidence)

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
            if dimension['name'] != 'evidence_support'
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
                    if dimension.kind != ChainRubricDimensionKind.STEP_DEPENDENCY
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
    finally:
        repository.close()


def _large_chain_payload(*, refs_per_step: int = 140, extra_top_level: int = 0) -> dict:
    evidence_one = [_evidence('doc-1', f'step-one-ref-{index}') for index in range(refs_per_step)]
    evidence_two = [_evidence('doc-1', f'step-two-ref-{index}') for index in range(refs_per_step)]
    top_level = [
        *evidence_one,
        *evidence_two,
        *[_evidence('doc-1', f'extra-top-ref-{index}') for index in range(extra_top_level)],
    ]
    return {
        'graph_scope': SCOPE,
        'title': 'Large chain',
        'steps': [
            {
                'step_id': 's1',
                'order_index': 0,
                'title': 'Step one',
                'evidence': evidence_one,
            },
            {
                'step_id': 's2',
                'order_index': 1,
                'title': 'Step two',
                'prerequisite_step_ids': ['s1'],
                'evidence': evidence_two,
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
        'evidence': top_level,
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
    }


def test_derivation_bounds_large_evidence_without_losing_chain_provenance() -> None:
    repository = BusinessRepository(':memory:')
    try:
        chain = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(
                _large_chain_payload(refs_per_step=256, extra_top_level=1)
            ),
            actor='tester',
        )
        accepted = accept_decision_chain(
            repository, chain, reviewer='reviewer-1', note='ok', actor='tester'
        )
        derived = derive_chain_rubric(accepted, corpus_scope=[CORPUS_A])
    finally:
        repository.close()

    by_name = {dimension.name: dimension for dimension in derived.dimensions}
    assert len(by_name['step:s1'].evidence) == 256
    assert len(by_name['step:s2'].evidence) == 256
    assert len(by_name['dependency:1'].evidence) == 512
    assert len(by_name['evidence_support'].evidence) == 512
    assert derived.decision_chain_evidence_sha256 == accepted.reviewed_evidence_sha256
    assert derived.provenance.evidence_sha256 == chain_rubric_evidence_sha256(derived.dimensions)
    validate_chain_rubric(derived, accepted)


def test_derivation_reports_contract_overflow_as_domain_validation(monkeypatch) -> None:
    repository = BusinessRepository(':memory:')
    try:
        chain = _accepted_chain(repository)
        monkeypatch.setattr(chain_rubrics_module, 'MAX_CHAIN_RUBRIC_CORPUS_SCOPE', 0)
        with pytest.raises(ChainRubricValidationError, match='corpus scope'):
            derive_chain_rubric(chain, corpus_scope=[CORPUS_A])
        monkeypatch.setattr(chain_rubrics_module, 'MAX_CHAIN_RUBRIC_CORPUS_SCOPE', 4096)
        monkeypatch.setattr(chain_rubrics_module, 'MAX_CHAIN_RUBRIC_DIMENSIONS', 4)
        dependency_spec_calls = 0
        original_dependency_specs = chain_rubrics_module._dependency_specs

        def counted_dependency_specs(value):
            nonlocal dependency_spec_calls
            dependency_spec_calls += 1
            return original_dependency_specs(value)

        def reject_dimension_construction(*args, **kwargs):
            raise AssertionError(
                'dimension construction must not run when the projected count overflows'
            )

        monkeypatch.setattr(chain_rubrics_module, '_dependency_specs', counted_dependency_specs)
        monkeypatch.setattr(
            chain_rubrics_module, 'DerivedRubricDimension', reject_dimension_construction
        )
        with pytest.raises(ChainRubricValidationError, match='dimension limit'):
            derive_chain_rubric(chain, corpus_scope=[CORPUS_A])
        assert dependency_spec_calls == 1
    finally:
        repository.close()


def test_dependency_dimension_names_are_unambiguous_with_separator_collisions() -> None:
    repository = BusinessRepository(':memory:')
    try:
        evidence = _evidence()
        payload = {
            'graph_scope': SCOPE,
            'title': 'Separator collision chain',
            'steps': [
                {'step_id': 'a', 'order_index': 0, 'title': 'A', 'evidence': [evidence]},
                {
                    'step_id': 'a->b',
                    'order_index': 1,
                    'title': 'A to B',
                    'prerequisite_step_ids': ['a'],
                    'evidence': [evidence],
                },
                {'step_id': 'b', 'order_index': 2, 'title': 'B', 'evidence': [evidence]},
                {
                    'step_id': 'b->c',
                    'order_index': 3,
                    'title': 'B to C',
                    'prerequisite_step_ids': ['a'],
                    'evidence': [evidence],
                },
                {
                    'step_id': 'c',
                    'order_index': 4,
                    'title': 'C',
                    'prerequisite_step_ids': ['a->b'],
                    'evidence': [evidence],
                },
                {
                    'step_id': 'b:c->d',
                    'order_index': 5,
                    'title': 'Colon arrow target',
                    'prerequisite_step_ids': ['a'],
                    'evidence': [evidence],
                },
            ],
            'step_relations': [
                {
                    'source_step_id': 'a',
                    'target_step_id': 'b',
                    'relation_type': 'c->d',
                    'required': False,
                }
            ],
            'evidence': [evidence],
            'extraction_profile_version': 1,
            'extraction_profile_hash': 'a' * 64,
        }
        chain = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(payload),
            actor='tester',
        )
        accepted = accept_decision_chain(
            repository, chain, reviewer='reviewer-1', note='ok', actor='tester'
        )
        derived = derive_chain_rubric(accepted, corpus_scope=[CORPUS_A])
    finally:
        repository.close()

    dependency_dimensions = [
        dimension
        for dimension in derived.dimensions
        if dimension.kind == ChainRubricDimensionKind.STEP_DEPENDENCY
    ]
    assert len(dependency_dimensions) == 5
    assert {dimension.name for dimension in dependency_dimensions} == {
        f'dependency:{index}' for index in range(1, 6)
    }
    assert len({dimension.name for dimension in derived.dimensions}) == len(derived.dimensions)
    mapping = {
        (dimension.source_step_id, dimension.target_step_id, dimension.relation_type): (
            dimension.name
        )
        for dimension in dependency_dimensions
    }
    assert mapping[('a', 'b->c', 'prerequisite')] != mapping[('a->b', 'c', 'prerequisite')]
    assert mapping[('a', 'b', 'c->d')] != mapping[('a', 'b:c->d', 'prerequisite')]
    validate_chain_rubric(derived, accepted)


def _apply_shared_combination_and_actor_migrations(database_path: str) -> None:
    """Apply representative shared 9-11 and actor-idempotency 12-13 migrations.

    Versions 9-11 come from shared combination-planning schema changes and
    versions 12-13 rebuild the model-call admission and task idempotency
    tables. Each block is gated only on its own allocated version, matching
    the respective initializers.
    """
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute('BEGIN IMMEDIATE')
        if (
            connection.execute('SELECT 1 FROM schema_migrations WHERE version = 9').fetchone()
            is None
        ):
            connection.execute(
                'CREATE TABLE IF NOT EXISTS combination_plans ('
                'plan_id TEXT NOT NULL PRIMARY KEY, graph_scope TEXT NOT NULL, '
                'payload TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)'
            )
            connection.execute(
                'CREATE TABLE IF NOT EXISTS scenario_chain_pairs ('
                'pair_id TEXT NOT NULL, plan_id TEXT NOT NULL, graph_scope TEXT NOT NULL, '
                'chain_id TEXT NOT NULL, chain_version INTEGER NOT NULL, '
                'scenario_id TEXT NOT NULL, scenario_snapshot_version INTEGER NOT NULL, '
                'payload TEXT NOT NULL, created_at TEXT NOT NULL, '
                'PRIMARY KEY (plan_id, pair_id))'
            )
            for version in (9, 10, 11):
                connection.execute(
                    'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)',
                    (version, '2026-01-01T00:00:00+00:00'),
                )
        if (
            connection.execute('SELECT 1 FROM schema_migrations WHERE version = 12').fetchone()
            is None
        ):
            connection.execute(
                'ALTER TABLE business_model_call_admissions RENAME TO '
                'business_model_call_admissions_legacy_scope'
            )
            connection.execute(
                """CREATE TABLE business_model_call_admissions (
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
                )"""
            )
            columns = [
                'admission_id',
                'idempotency_key',
                'actor_subject',
                'operation',
                'request_hash',
                'resource_ref',
                'status',
                'outcome',
                'lease_token',
                'created_at',
                'updated_at',
                'expires_at',
            ]
            connection.execute(
                'INSERT INTO business_model_call_admissions (' + ', '.join(columns) + ') '
                'SELECT ' + ', '.join(columns) + ' '
                'FROM business_model_call_admissions_legacy_scope'
            )
            connection.execute('DROP TABLE business_model_call_admissions_legacy_scope')
            connection.execute('PRAGMA legacy_alter_table = OFF')
            connection.execute(
                'CREATE UNIQUE INDEX IF NOT EXISTS '
                'business_model_call_admissions_actor_key_scope '
                'ON business_model_call_admissions(actor_subject, operation, idempotency_key) '
                'WHERE idempotency_key IS NOT NULL'
            )
            connection.execute(
                'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (12, ?)',
                ('2026-01-01T00:00:00+00:00',),
            )
        if (
            connection.execute('SELECT 1 FROM schema_migrations WHERE version = 13').fetchone()
            is None
        ):
            task_columns = {
                row['name'] for row in connection.execute('PRAGMA table_info(dataset_tasks)')
            }
            has_idempotency_actor = 'idempotency_actor' in task_columns
            if not has_idempotency_actor:
                connection.execute('ALTER TABLE dataset_tasks ADD COLUMN idempotency_actor TEXT')
            connection.execute('PRAGMA legacy_alter_table = ON')
            connection.execute('ALTER TABLE dataset_tasks RENAME TO dataset_tasks_legacy_scope')
            connection.execute(
                """CREATE TABLE dataset_tasks (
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
                )"""
            )
            actor_select = 'idempotency_actor' if has_idempotency_actor else 'NULL'
            connection.execute(
                'INSERT INTO dataset_tasks '
                '(task_id, task_type, scenario_id, scenario_snapshot_version, graph_scope, '
                'status, progress, error, idempotency_key, idempotency_actor, updated_at, '
                'created_at) '
                'SELECT task_id, task_type, scenario_id, scenario_snapshot_version, '
                'graph_scope, status, progress, error, idempotency_key, '
                f'{actor_select}, updated_at, created_at '
                'FROM dataset_tasks_legacy_scope'
            )
            connection.execute('DROP TABLE dataset_tasks_legacy_scope')
            connection.execute('PRAGMA legacy_alter_table = OFF')
            connection.execute(
                'CREATE UNIQUE INDEX IF NOT EXISTS dataset_tasks_idempotency_actor_scope '
                "ON dataset_tasks(COALESCE(idempotency_actor, ''), task_type, idempotency_key) "
                'WHERE idempotency_key IS NOT NULL'
            )
            connection.execute(
                'INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (13, ?)',
                ('2026-01-01T00:00:00+00:00',),
            )
        connection.execute(
            'CREATE INDEX IF NOT EXISTS business_model_call_admissions_running '
            'ON business_model_call_admissions(status, expires_at)'
        )
        connection.execute(
            'CREATE INDEX IF NOT EXISTS business_model_call_admissions_actor '
            'ON business_model_call_admissions(actor_subject, status)'
        )
        connection.execute(
            'CREATE INDEX IF NOT EXISTS business_model_call_admissions_updated '
            'ON business_model_call_admissions(updated_at)'
        )
        connection.execute(
            'CREATE UNIQUE INDEX IF NOT EXISTS '
            'business_model_call_admissions_actor_key_scope '
            'ON business_model_call_admissions(actor_subject, operation, idempotency_key) '
            'WHERE idempotency_key IS NOT NULL'
        )
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def _migration_versions(database_path: str) -> list[int]:
    with sqlite3.connect(database_path) as connection:
        return [
            row[0]
            for row in connection.execute(
                'SELECT version FROM schema_migrations ORDER BY version'
            ).fetchall()
        ]


def test_rubric_and_shared_migrations_apply_in_both_initialization_orders(
    tmp_path,
) -> None:
    rubric_first = str(tmp_path / 'rubric-first.db')
    repository = BusinessRepository(rubric_first)
    try:
        assert _migration_versions(rubric_first) == [*range(1, 9), 14]
        assert (
            repository._connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'decision_chain_rubrics'"
            ).fetchone()
            is not None
        )
    finally:
        repository.close()
    _apply_shared_combination_and_actor_migrations(rubric_first)
    repository = BusinessRepository(rubric_first)
    try:
        assert _migration_versions(rubric_first) == list(range(1, 15))
        indexes = {
            row['name']
            for row in repository._connection.execute(
                'PRAGMA index_list(business_model_call_admissions)'
            )
        }
        assert 'business_model_call_admissions_actor_key_scope' in indexes
        task_columns = {
            row['name']
            for row in repository._connection.execute('PRAGMA table_info(dataset_tasks)')
        }
        assert 'idempotency_actor' in task_columns
        assert repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'combination_plans'"
        ).fetchone()
        assert repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decision_chain_rubrics'"
        ).fetchone()
    finally:
        repository.close()

    other_migrations_first = str(tmp_path / 'other-first.db')
    repository = BusinessRepository(other_migrations_first)
    try:
        # Recreate a base database initialized before the rubric migration was
        # introduced, then let the shared migrations run before rubric 14.
        repository._connection.execute(
            'DROP TRIGGER IF EXISTS immutable_decision_chain_rubrics_update'
        )
        repository._connection.execute(
            'DROP TRIGGER IF EXISTS immutable_decision_chain_rubrics_delete'
        )
        repository._connection.execute('DROP TABLE decision_chain_rubrics')
        repository._connection.execute('DELETE FROM schema_migrations WHERE version = 14')
        repository._connection.commit()
    finally:
        repository.close()
    _apply_shared_combination_and_actor_migrations(other_migrations_first)
    assert _migration_versions(other_migrations_first) == list(range(1, 14))
    repository = BusinessRepository(other_migrations_first)
    try:
        assert _migration_versions(other_migrations_first) == list(range(1, 15))
        assert repository._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'decision_chain_rubrics'"
        ).fetchone()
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
        task_columns = {
            row['name']
            for row in repository._connection.execute('PRAGMA table_info(dataset_tasks)')
        }
        assert 'idempotency_actor' in task_columns
    finally:
        repository.close()
