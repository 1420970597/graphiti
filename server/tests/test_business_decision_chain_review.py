from __future__ import annotations

import pytest
from business_core.documents import EvidenceRef, SourceLocator

from graph_service.business.decision_chains import (
    DecisionChainCreate,
    DecisionChainStatus,
    accept_decision_chain,
    create_decision_chain,
    decision_chain_eligible_for_generation,
    decision_chain_evidence_fingerprint,
    get_decision_chain_review_history,
    invalidate_decision_chain_review,
    reject_decision_chain,
    restore_decision_chain,
)
from graph_service.business.repository import BusinessRepository

SCOPE = 'graph-a'


def _evidence():
    return EvidenceRef(
        kind='document_chunk',
        source_id='chunk-1',
        document_id='doc-1',
        page_start=1,
        page_end=1,
        source_locators=(SourceLocator(kind='paragraph', block_start=0, block_end=1, char_start=0, char_end=10),),
    )


def _create(repository):
    return create_decision_chain(
        repository,
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'steps': [
                    {
                        'step_id': 'step-1',
                        'order_index': 0,
                        'title': 'Step one',
                        'entity_uuids': ['entity-1'],
                        'edge_uuids': ['edge-1'],
                        'evidence': [_evidence()],
                    }
                ],
                'entity_uuids': ['entity-1'],
                'edge_uuids': ['edge-1'],
                'evidence': [_evidence()],
                'extraction_profile_version': 1,
                'extraction_profile_hash': 'a' * 64,
                'correction_dependencies': [
                    {'graph_scope': SCOPE, 'edge_uuid': 'edge-1', 'revision': 2}
                ],
            }
        ),
        actor='tester',
    )


def test_accept_reject_and_eligibility(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        base = _create(repository)
        fingerprint = decision_chain_evidence_fingerprint(base)
        accepted = accept_decision_chain(repository, base, reviewer='reviewer-1', note='ok', actor='tester')
        assert accepted.status == DecisionChainStatus.ACCEPTED
        assert accepted.reviewed_evidence_sha256 == fingerprint
        assert decision_chain_eligible_for_generation(accepted) is True

        rejected = reject_decision_chain(repository, accepted, reviewer='reviewer-1', note='bad', actor='tester')
        assert rejected.status == DecisionChainStatus.REJECTED
        assert decision_chain_eligible_for_generation(rejected) is False

        with pytest.raises(ValueError):
            reject_decision_chain(repository, base, reviewer='reviewer-1', note='', actor='tester')
    finally:
        repository.close()


def test_invalidation_and_restore(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        base = _create(repository)
        accepted = accept_decision_chain(repository, base, reviewer='reviewer-1', note='ok', actor='tester')
        invalidated = invalidate_decision_chain_review(repository, accepted, reason='changed', actor='tester')
        assert invalidated.status == DecisionChainStatus.NEEDS_REVIEW
        assert invalidated.reviewed_evidence_sha256 is None
        assert decision_chain_eligible_for_generation(invalidated) is False

        restored = restore_decision_chain(repository, invalidated, actor='tester', reason='restore')
        assert restored.version == invalidated.version + 1
        history = get_decision_chain_review_history(repository, restored.chain_id, graph_scope=SCOPE)
        assert len(history) >= 1
    finally:
        repository.close()


def test_eligibility_rejects_empty_chain(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        empty = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(
                {
                    'graph_scope': SCOPE,
                    'title': 'Empty chain',
                    'entity_uuids': ['entity-1'],
                    'edge_uuids': ['edge-1'],
                    'evidence': [_evidence()],
                    'extraction_profile_version': 1,
                    'extraction_profile_hash': 'a' * 64,
                }
            ),
            actor='tester',
        )
        accepted = accept_decision_chain(repository, empty, reviewer='reviewer-1', note='ok', actor='tester')
        assert decision_chain_eligible_for_generation(accepted) is False
    finally:
        repository.close()