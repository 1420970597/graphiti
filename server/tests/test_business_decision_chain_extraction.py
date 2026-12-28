from __future__ import annotations

from business_core.documents import EvidenceRef, SourceLocator
from pydantic import ValidationError

from graph_service.business.decision_chain_extraction import (
    DecisionChainCandidateStepStatus,
    DecisionChainExtractionCandidate,
    RelationEvidenceReview,
    VerifiedGraphRelation,
    decision_chain_candidate_eligible_for_generation,
    extract_decision_chain_candidate,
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
        'evidence_review': RelationEvidenceReview(status='supported'),
    }
    values.update(overrides)
    return VerifiedGraphRelation.model_validate(values)


def test_scope_isolation_rejects_mixed_scopes() -> None:
    rel_a = _relation(edge_uuid='edge-1', graph_scope=SCOPE)
    rel_b = _relation(edge_uuid='edge-2', graph_scope=OTHER_SCOPE)
    with __import__('pytest').raises(ValueError, match='same graph_scope'):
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


def test_explicit_inferred_missing_conflict_statuses() -> None:
    # explicit
    rel_explicit = _relation(edge_uuid='edge-explicit', evidence_review=RelationEvidenceReview(status='supported'))
    # inferred (partially supported)
    rel_inferred = _relation(edge_uuid='edge-inferred', evidence_review=RelationEvidenceReview(status='partially_supported'))
    # missing dependency
    rel_missing = _relation(
        edge_uuid='edge-missing',
        prerequisite_edge_uuids=['does-not-exist'],
        evidence_review=RelationEvidenceReview(status='supported'),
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
    with __import__('pytest').raises(ValueError, match='verified evidence'):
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
    with __import__('pytest').raises(ValueError, match='verified evidence'):
        extract_decision_chain_candidate(
            graph_scope=SCOPE,
            title='Chain',
            relations=[rel],
            extraction_profile_version=1,
            extraction_profile_hash='a' * 64,
        )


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


def test_generation_eligibility_gate() -> None:
    rel_ok = _relation(edge_uuid='edge-ok', evidence_review=RelationEvidenceReview(status='supported'))
    candidate_ok = extract_decision_chain_candidate(
        graph_scope=SCOPE,
        title='Chain',
        relations=[rel_ok],
        extraction_profile_version=1,
        extraction_profile_hash='a' * 64,
    )
    assert decision_chain_candidate_eligible_for_generation(candidate_ok) is True

    rel_missing = _relation(
        edge_uuid='edge-missing',
        prerequisite_edge_uuids=['nope'],
        evidence_review=RelationEvidenceReview(status='supported'),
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
    candidate_ok.review_state = __import__('graph_service.business.decision_chain_extraction', fromlist=['DecisionChainCandidateReviewState']).DecisionChainCandidateReviewState.REJECTED
    assert decision_chain_candidate_eligible_for_generation(candidate_ok) is False
