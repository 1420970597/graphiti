from __future__ import annotations

from uuid import uuid4

import pytest

from graph_service.business.decision_chains import (
    DecisionChainCreate,
    DecisionChainStatus,
    DecisionChainVersionConflictError,
    create_decision_chain,
    create_decision_chain_version,
    decision_chain_eligible_for_generation,
    get_decision_chain,
    get_decision_chain_versions,
    merge_decision_chain,
)
from graph_service.business.repository import BusinessRepository

SCOPE = 'graph-a'


def _accepted_chain(repository, title='Chain'):
    chain = create_decision_chain(
        repository,
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': title,
                'steps': [
                    {
                        'step_id': 'step-1',
                        'order_index': 0,
                        'title': 'Step one',
                        'entity_uuids': ['entity-1'],
                        'edge_uuids': ['edge-1'],
                        'evidence': [],
                    }
                ],
                'entity_uuids': ['entity-1'],
                'edge_uuids': ['edge-1'],
                'evidence': [],
                'extraction_profile_version': 1,
                'extraction_profile_hash': 'a' * 64,
            }
        ),
        actor='tester',
    )
    from graph_service.business.decision_chains import accept_decision_chain

    return accept_decision_chain(repository, chain, reviewer='reviewer-1', note='ok', actor='tester')


def test_merge_makes_donor_non_eligible_and_keeps_history(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        primary = _accepted_chain(repository, 'Primary')
        donor = _accepted_chain(repository, 'Donor')
        primary_versions_before = len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True))
        donor_versions_before = len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True))

        merged = merge_decision_chain(
            repository,
            primary,
            other_chain=donor,
            actor='tester',
            reason='merge donor',
            expected_version=primary.version,
            other_expected_version=donor.version,
        )

        assert merged.status == DecisionChainStatus.NEEDS_REVIEW
        assert merged.metadata.get('merged_chain_ids') == [str(donor.chain_id)]

        donor_latest = get_decision_chain(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)
        assert donor_latest is not None
        assert donor_latest.version == donor.version + 1
        assert donor_latest.status == DecisionChainStatus.NEEDS_REVIEW
        assert donor_latest.metadata.get('merged_into') == str(primary.chain_id)
        assert 'merge donor' in (donor_latest.review_note or '')
        assert decision_chain_eligible_for_generation(donor_latest) is False

        assert len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == primary_versions_before + 1
        assert len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == donor_versions_before + 1

        # audit rows exist for both new versions
        rows = repository._connection.execute(
            "SELECT object_ref FROM audit_events WHERE action = 'decision_chain_version_created'"
        ).fetchall()
        refs = {row['object_ref'] for row in rows}
        assert f'decision-chain:{primary.chain_id}:v{merged.version}' in refs
        assert f'decision-chain:{donor.chain_id}:v{donor_latest.version}' in refs
    finally:
        repository.close()


def test_merge_stale_expected_version_leaves_both_unchanged(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        primary = _accepted_chain(repository, 'Primary')
        donor = _accepted_chain(repository, 'Donor')
        primary_versions_before = len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True))
        donor_versions_before = len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True))
        primary_status_before = primary.status
        donor_status_before = donor.status

        with pytest.raises(DecisionChainVersionConflictError):
            merge_decision_chain(
                repository,
                primary,
                other_chain=donor,
                actor='tester',
                expected_version=primary.version + 99,
                other_expected_version=donor.version,
            )

        primary_after = get_decision_chain(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True)
        donor_after = get_decision_chain(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)
        assert primary_after.version == primary.version
        assert donor_after.version == donor.version
        assert primary_after.status == primary_status_before
        assert donor_after.status == donor_status_before
        assert len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == primary_versions_before
        assert len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == donor_versions_before
    finally:
        repository.close()


def test_merge_stale_donor_expected_version_leaves_both_unchanged(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        primary = _accepted_chain(repository, 'Primary')
        donor = _accepted_chain(repository, 'Donor')
        primary_versions_before = len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True))
        donor_versions_before = len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True))

        with pytest.raises(DecisionChainVersionConflictError):
            merge_decision_chain(
                repository,
                primary,
                other_chain=donor,
                actor='tester',
                expected_version=primary.version,
                other_expected_version=donor.version + 99,
            )

        primary_after = get_decision_chain(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True)
        donor_after = get_decision_chain(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)
        assert primary_after.version == primary.version
        assert donor_after.version == donor.version
        assert len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == primary_versions_before
        assert len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == donor_versions_before
    finally:
        repository.close()


def test_merge_scope_mismatch_rejected(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        primary = _accepted_chain(repository, 'Primary')
        other = create_decision_chain(
            repository,
            DecisionChainCreate.model_validate(
                {
                    'graph_scope': 'graph-b',
                    'title': 'Other',
                    'steps': [
                        {
                            'step_id': 'step-1',
                            'order_index': 0,
                            'title': 'Step one',
                            'entity_uuids': ['entity-1'],
                            'edge_uuids': ['edge-1'],
                            'evidence': [],
                        }
                    ],
                    'entity_uuids': ['entity-1'],
                    'edge_uuids': ['edge-1'],
                    'evidence': [],
                    'extraction_profile_version': 1,
                    'extraction_profile_hash': 'a' * 64,
                }
            ),
            actor='tester',
        )
        from graph_service.business.decision_chains import accept_decision_chain

        donor = accept_decision_chain(repository, other, reviewer='reviewer-1', note='ok', actor='tester')
        with pytest.raises(ValueError):
            merge_decision_chain(
                repository,
                primary,
                other_chain=donor,
                actor='tester',
                expected_version=primary.version,
                other_expected_version=donor.version,
            )
    finally:
        repository.close()


def test_merge_transaction_rolls_back_if_donor_audit_fails(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        primary = _accepted_chain(repository, 'Primary')
        donor = _accepted_chain(repository, 'Donor')
        primary_versions_before = len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True))
        donor_versions_before = len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True))
        primary_status_before = primary.status
        donor_status_before = donor.status
        audit_rows_before = [
            tuple(row)
            for row in repository._connection.execute(
                'SELECT * FROM audit_events ORDER BY event_id'
            ).fetchall()
        ]
        audit_count_before = len(audit_rows_before)
        audit_last_event_id_before = (
            repository._connection.execute(
                'SELECT COALESCE(MAX(event_id), 0) AS last_event_id FROM audit_events'
            ).fetchone()['last_event_id']
        )

        audit_calls = {'count': 0}
        original_record_audit = repository.record_audit

        def patched_record_audit(*args, **kwargs):
            audit_calls['count'] += 1
            if audit_calls['count'] == 2:
                raise RuntimeError('donor audit failure')
            return original_record_audit(*args, **kwargs)

        repository.record_audit = patched_record_audit

        with pytest.raises(RuntimeError, match='donor audit failure'):
            merge_decision_chain(
                repository,
                primary,
                other_chain=donor,
                actor='tester',
                reason='merge donor',
                expected_version=primary.version,
                other_expected_version=donor.version,
            )

        primary_after = get_decision_chain(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True)
        donor_after = get_decision_chain(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)
        assert primary_after.version == primary.version
        assert donor_after.version == donor.version
        assert primary_after.status == primary_status_before
        assert donor_after.status == donor_status_before
        assert len(get_decision_chain_versions(repository, primary.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == primary_versions_before
        assert len(get_decision_chain_versions(repository, donor.chain_id, graph_scope=SCOPE, allow_cross_scope=True)) == donor_versions_before

        audit_rows_after = [
            tuple(row)
            for row in repository._connection.execute(
                'SELECT * FROM audit_events ORDER BY event_id'
            ).fetchall()
        ]
        assert audit_rows_after == audit_rows_before
        assert len(audit_rows_after) == audit_count_before
        audit_last_event_id_after = repository._connection.execute(
            'SELECT COALESCE(MAX(event_id), 0) AS last_event_id FROM audit_events'
        ).fetchone()['last_event_id']
        assert audit_last_event_id_after == audit_last_event_id_before
    finally:
        repository.close()
