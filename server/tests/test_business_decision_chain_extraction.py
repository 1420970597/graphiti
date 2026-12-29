from __future__ import annotations

from datetime import UTC, datetime

import pytest
from business_core.documents import EvidenceRef, SourceLocator
from pydantic import ValidationError

from graph_service.business.decision_chain_extraction import (
    DecisionChainCandidateReviewState,
    DecisionChainCandidateStepStatus,
    DecisionChainExtractionCandidate,
    RelationEvidenceReview,
    VerifiedGraphRelation,
    decision_chain_candidate_eligible_for_generation,
    extract_decision_chain_candidate,
)
from graph_service.business.decision_chains import (
    DecisionChainStatus,
    decision_chain_evidence_fingerprint,
)
from graph_service.business.graph_review import relation_evidence_hash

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
        chunk_id='chunk-1',
        chunk_sha256='b' * 64,
        file_sha256='a' * 64,
    )


def _relation(**overrides) -> VerifiedGraphRelation:
    values = {
        'graph_scope': SCOPE,
        'edge_uuid': 'edge-1',
        'name': 'supports',
        'fact': 'fact',
        'source_node_uuid': 'entity-1',
        'target_node_uuid': 'entity-2',
        'evidence': [_evidence()],
        'evidence_review': None,
    }
    values.update(overrides)
    if 'evidence_review' not in overrides:
        values['evidence_review'] = RelationEvidenceReview(
            status='supported',
            reviewer='reviewer-1',
            updated_at=datetime.now(UTC),
            evidence_sha256=relation_evidence_hash(
                values['fact'],
                values['evidence'],
                graph_scope=values['graph_scope'],
                edge_uuid=values['edge_uuid'],
                edge_name=values['name'],
                source_node_uuid=values['source_node_uuid'],
                target_node_uuid=values['target_node_uuid'],
            ),
        )
    return VerifiedGraphRelation.model_validate(values)


def _reviewed_candidate(
    candidate: DecisionChainExtractionCandidate,
    *,
    status: DecisionChainStatus = DecisionChainStatus.ACCEPTED,
    review_state: DecisionChainCandidateReviewState = (
        DecisionChainCandidateReviewState.ACCEPTED
    ),
) -> DecisionChainExtractionCandidate:
    reviewed_at = datetime.now(UTC)
    pre_review = candidate.model_copy(
        update={
            'status': status,
            'review_state': review_state,
            'reviewer': 'reviewer-1',
            'reviewed_at': reviewed_at,
            'reviewed_evidence_sha256': None,
        }
    )
    return DecisionChainExtractionCandidate.model_validate(
        {
            **candidate.model_dump(mode='python'),
            'status': status,
            'review_state': review_state,
            'reviewer': 'reviewer-1',
            'reviewed_at': reviewed_at,
            'reviewed_evidence_sha256': decision_chain_evidence_fingerprint(pre_review),
        }
    )


def _accepted_candidate(
    candidate: DecisionChainExtractionCandidate,
) -> DecisionChainExtractionCandidate:
    return _reviewed_candidate(candidate)


def test_scope_isolation_rejects_mixed_scopes() -> None:
    rel_a = _relation(edge_uuid='edge-1', graph_scope=SCOPE)
    rel_b = _relation(edge_uuid='edge-2', graph_scope=OTHER_SCOPE)
    with pytest.raises(ValueError, match='same graph_scope'):
        extract_decision_chain_candidate(
            graph_scope=SCOPE,
            title='Chain',
            relations=[rel_a, rel_b],
            extraction_profile_version=1,
            extraction_profile_hash='a' * 64,
        )


def test_provenance_and_source_order_preserved() -> None:
    rel1 = _relation(edge_uuid='edge-1', name='first', source_node_uuid='e1', target_node_uuid='e2')
    rel2 = _relation(edge_uuid='edge-2', name='second', source_node_uuid='e3', target_node_uuid='e4')
    candidate = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[rel1, rel2],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert isinstance(candidate, DecisionChainExtractionCandidate)
    assert candidate.graph_scope == SCOPE
    assert candidate.edge_uuids == ['edge-1', 'edge-2']
    assert [step.title for step in candidate.steps] == ['first', 'second']
    assert [step.order_index for step in candidate.steps] == [0, 1]
    assert candidate.steps[0].edge_uuids == ['edge-1']
    assert candidate.steps[0].entity_uuids == ['e1', 'e2']
    assert candidate.steps[0].evidence[0].source_locators == _evidence().source_locators
    assert candidate.steps[1].status == DecisionChainCandidateStepStatus.EXPLICIT


def test_long_accepted_edge_id_uses_bounded_step_id() -> None:
    long_edge_uuid = 'edge-' + 'x' * 495
    other_long_edge_uuid = 'edge-' + 'x' * 494 + 'y'
    assert len(long_edge_uuid) == 500
    assert len(other_long_edge_uuid) == 500
    relations = [
        _relation(edge_uuid=long_edge_uuid),
        _relation(edge_uuid=other_long_edge_uuid),
    ]
    candidate = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=relations,
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    step_ids: list[str] = []
    for step, edge_uuid in zip(
        candidate.steps, (long_edge_uuid, other_long_edge_uuid), strict=True
    ):
        assert step.status == DecisionChainCandidateStepStatus.EXPLICIT
        assert len(step.step_id) <= 64
        assert edge_uuid not in step.step_id
        prefix, digest = step.step_id.rsplit('-', 1)
        assert prefix.startswith('step-')
        assert len(digest) == 32
        int(digest, 16)
        assert step.edge_uuids == [edge_uuid]
        assert step.source_edge_uuids == [edge_uuid]
        assert step.correction_dependencies[0].edge_uuid == edge_uuid
        step_ids.append(step.step_id)
    assert len(set(step_ids)) == 2
    assert candidate.edge_uuids == [long_edge_uuid, other_long_edge_uuid]
    assert candidate.source_relation_edge_uuids == [long_edge_uuid, other_long_edge_uuid]

    repeat = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=relations,
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert [step.step_id for step in repeat.steps] == step_ids


def test_explicit_inferred_missing_conflict_statuses() -> None:
    # explicit
    rel_explicit = _relation(edge_uuid='edge-explicit')
    # inferred (partially supported)
    rel_inferred = _relation(edge_uuid='edge-inferred', evidence_review=RelationEvidenceReview(status='partially_supported'))
    # missing dependency
    rel_missing = _relation(
        edge_uuid='edge-missing',
        prerequisite_edge_uuids=['does-not-exist'],
    )
    # conflict (unsupported evidence)
    rel_conflict = _relation(edge_uuid='edge-conflict', evidence_review=RelationEvidenceReview(status='unsupported'))
    candidate = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[rel_explicit, rel_inferred, rel_missing, rel_conflict],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    statuses = [step.status for step in candidate.steps]
    assert statuses == [
        DecisionChainCandidateStepStatus.EXPLICIT,
        DecisionChainCandidateStepStatus.INFERRED,
        DecisionChainCandidateStepStatus.MISSING,
        DecisionChainCandidateStepStatus.CONFLICT,
    ]
    assert candidate.steps[2].missing_dependencies == ['does-not-exist']
    assert 'unsupported_evidence' in candidate.steps[3].conflict_reasons


def test_rejects_unverified_evidence() -> None:
    rel = _relation(edge_uuid='edge-1', evidence=[])
    with pytest.raises(ValueError, match='verified evidence'):
        extract_decision_chain_candidate(
            graph_scope=SCOPE,
            title='Chain',
            relations=[rel],
            extraction_profile_version=1,
            extraction_profile_hash='a' * 64,
        )


def test_rejects_scope_inconsistent_evidence_kind() -> None:
    bad = EvidenceRef(kind='episode', source_id='episode-1')
    rel = _relation(edge_uuid='edge-1', evidence=[bad])
    with pytest.raises(ValueError, match='verified evidence'):
        extract_decision_chain_candidate(
            graph_scope=SCOPE,
            title='Chain',
            relations=[rel],
            extraction_profile_version=1,
            extraction_profile_hash='a' * 64,
        )


@pytest.mark.parametrize('field', ['document_id', 'chunk_id'])
def test_rejects_blank_evidence_document_or_chunk_id(field: str) -> None:
    bad = _evidence().model_copy(update={field: '   '})
    rel = _relation(edge_uuid='edge-1', evidence=[bad])
    with pytest.raises(ValueError, match='verified evidence'):
        extract_decision_chain_candidate(
            graph_scope=SCOPE,
            title='Chain',
            relations=[rel],
            extraction_profile_version=1,
            extraction_profile_hash='a' * 64,
        )


def test_rejects_self_loop_relation_with_stable_diagnostic() -> None:
    with pytest.raises(ValueError, match='self-loop relations are not supported'):
        _relation(
            edge_uuid='edge-self',
            source_node_uuid='entity-1',
            target_node_uuid='entity-1',
        )

    relation = _relation(edge_uuid='edge-self')
    bypassed = relation.model_copy(update={'target_node_uuid': relation.source_node_uuid})
    with pytest.raises(ValueError, match='relation edge-self is a self-loop'):
        extract_decision_chain_candidate(
            graph_scope=SCOPE,
            title='Chain',
            relations=[bypassed],
            extraction_profile_version=1,
            extraction_profile_hash='a' * 64,
        )


def test_long_fact_is_truncated_for_step_description() -> None:
    boundary_fact = 'a' * 4000
    max_fact = 'b' * 10000
    candidate = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[
            _relation(edge_uuid='edge-boundary', fact=boundary_fact),
            _relation(edge_uuid='edge-long', fact=max_fact),
        ],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert candidate.steps[0].description == boundary_fact
    assert candidate.steps[1].description == 'b' * 4000
    assert candidate.steps[0].evidence == [_evidence()]
    assert candidate.steps[1].evidence == [_evidence()]
    assert candidate.steps[1].status == DecisionChainCandidateStepStatus.EXPLICIT


def test_deterministic_ordering() -> None:
    rels = [
        _relation(edge_uuid=f'edge-{i}', name=f'r{i}') for i in range(5)
    ]
    c1 = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=rels,
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    c2 = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=list(rels),
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert [s.step_id for s in c1.steps] == [s.step_id for s in c2.steps]
    assert c1.model_dump(mode='json') == c2.model_dump(mode='json')


def test_out_of_order_dependency_is_marked_as_conflict() -> None:
    candidate = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[
            _relation(edge_uuid='edge-1', prerequisite_edge_uuids=['edge-2']),
            _relation(edge_uuid='edge-2', prerequisite_edge_uuids=['edge-1']),
        ],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert candidate.steps[0].status == DecisionChainCandidateStepStatus.CONFLICT
    assert candidate.steps[0].conflict_reasons == ['prerequisite_order_conflict:edge-2']
    assert decision_chain_candidate_eligible_for_generation(
        _accepted_candidate(candidate)
    ) is False


def test_generation_eligibility_gate() -> None:
    rel_ok = _relation(edge_uuid='edge-ok')
    candidate_ok = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[rel_ok],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert decision_chain_candidate_eligible_for_generation(candidate_ok) is False
    accepted = _accepted_candidate(candidate_ok)
    assert decision_chain_candidate_eligible_for_generation(accepted) is True
    edited = accepted.model_copy(update={'metadata': {'source': 'edited'}})
    assert decision_chain_candidate_eligible_for_generation(edited) is False

    rel_unreviewed = _relation(
        edge_uuid='edge-unreviewed',
        evidence_review=RelationEvidenceReview(status='supported'),
    )
    candidate_unreviewed = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[rel_unreviewed],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert candidate_unreviewed.steps[0].status == DecisionChainCandidateStepStatus.INFERRED
    assert decision_chain_candidate_eligible_for_generation(
        _accepted_candidate(candidate_unreviewed)
    ) is False

    rel_missing = _relation(
        edge_uuid='edge-missing',
        prerequisite_edge_uuids=['nope'],
    )
    candidate_bad = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[rel_missing],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert decision_chain_candidate_eligible_for_generation(candidate_bad) is False

    # rejected review state blocks
    rejected = _reviewed_candidate(
        candidate_ok,
        status=DecisionChainStatus.REJECTED,
        review_state=DecisionChainCandidateReviewState.REJECTED,
    )
    assert decision_chain_candidate_eligible_for_generation(rejected) is False


def test_candidate_fingerprint_covers_review_and_eligibility_fields() -> None:
    candidate = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[_relation(edge_uuid='edge-ok')],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    accepted = _accepted_candidate(candidate)
    assert decision_chain_candidate_eligible_for_generation(accepted) is True
    old_fingerprint = accepted.reviewed_evidence_sha256
    assert old_fingerprint == decision_chain_evidence_fingerprint(accepted)

    def edited_step(**updates):
        step = accepted.steps[0].model_copy(update=updates)
        return accepted.model_copy(update={'steps': [step]})

    mutations = {
        'step_status': edited_step(
            status=DecisionChainCandidateStepStatus.INFERRED,
        ),
        'step_inferred': edited_step(inferred=True),
        'step_source_edge_uuids': edited_step(source_edge_uuids=['edge-other']),
        'step_missing_dependencies': edited_step(missing_dependencies=['edge-missing']),
        'step_conflict_reasons': edited_step(conflict_reasons=['unsupported_evidence']),
        'candidate_status': accepted.model_copy(
            update={'status': DecisionChainStatus.NEEDS_REVIEW}
        ),
        'candidate_review_state': accepted.model_copy(
            update={'review_state': DecisionChainCandidateReviewState.PENDING}
        ),
        'candidate_source_relation_edge_uuids': accepted.model_copy(
            update={'source_relation_edge_uuids': ['edge-other']}
        ),
    }
    for name, mutated in mutations.items():
        assert decision_chain_evidence_fingerprint(mutated) != old_fingerprint, name
        assert decision_chain_candidate_eligible_for_generation(mutated) is False, name

    step_edit = edited_step(status=DecisionChainCandidateStepStatus.INFERRED)
    with pytest.raises(ValidationError, match='reviewed_evidence_sha256 must match'):
        DecisionChainExtractionCandidate.model_validate(step_edit.model_dump(mode='python'))
