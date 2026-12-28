from __future__ import annotations

import sqlite3
from datetime import datetime

import pytest
from business_core.documents import EvidenceRef, SourceLocator
from pydantic import ValidationError

from graph_service.business.decision_chains import (
    DecisionChainCorrectionDependency,
    DecisionChainCreate,
    DecisionChainStatus,
    create_decision_chain,
    create_decision_chain_version,
    decision_chain_evidence_fingerprint,
    decision_chain_review_is_valid,
    get_decision_chain,
    invalidate_decision_chain_review,
    list_decision_chains,
)
from graph_service.business.repository import BusinessRepository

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


def _chain_create(**overrides) -> DecisionChainCreate:
    values = {
        'graph_scope': SCOPE,
        'title': 'Chain title',
        'description': 'Chain description',
        'status': DecisionChainStatus.DRAFT,
        'steps': [],
        'entity_uuids': ['entity-1'],
        'edge_uuids': ['edge-1'],
        'evidence': [_evidence()],
        'extraction_profile_version': 1,
        'extraction_profile_hash': 'a' * 64,
        'correction_dependencies': [
            DecisionChainCorrectionDependency(
                graph_scope=SCOPE,
                edge_uuid='edge-1',
                revision=2,
            )
        ],
    }
    values.update(overrides)
    return DecisionChainCreate.model_validate(values)


def test_schema_validation_rejects_invalid_chain() -> None:
    with pytest.raises(ValidationError, match='step ids must be unique'):
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'steps': [
                    {'step_id': 's1', 'order_index': 0},
                    {'step_id': 's1', 'order_index': 1},
                ],
            }
        )

    with pytest.raises(ValidationError, match='unknown prerequisite step ids'):
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'steps': [
                    {'step_id': 's1', 'order_index': 0, 'prerequisite_step_ids': ['missing']}
                ],
            }
        )

    with pytest.raises(ValidationError, match='extraction_profile_hash requires'):
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'extraction_profile_hash': 'b' * 64,
            }
        )

    with pytest.raises(ValidationError, match='reviewed_evidence_sha256 requires'):
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'reviewed_evidence_sha256': 'c' * 64,
            }
        )


def test_create_and_version_chain(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        first = create_decision_chain(repository, _chain_create(), actor='tester')
        assert first.version == 1
        assert first.graph_scope == SCOPE
        assert first.status == DecisionChainStatus.DRAFT

        second = create_decision_chain_version(
            repository,
            first.chain_id,
            _chain_create(title='Updated chain', status=DecisionChainStatus.NEEDS_REVIEW),
            expected_version=1,
            actor='tester',
        )
        assert second.version == 2
        assert second.title == 'Updated chain'
        assert second.status == DecisionChainStatus.NEEDS_REVIEW

        latest = get_decision_chain(repository, first.chain_id)
        assert latest is not None
        assert latest.version == 2

        v1 = get_decision_chain(repository, first.chain_id, 1)
        assert v1 is not None
        assert v1.title == 'Chain title'
        assert v1.version == 1
    finally:
        repository.close()


def test_versions_are_immutable(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        chain = create_decision_chain(repository, _chain_create(), actor='tester')
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'UPDATE decision_chains SET payload = ? WHERE chain_id = ? AND version = ?',
                ('{}', str(chain.chain_id), chain.version),
            )
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'DELETE FROM decision_chains WHERE chain_id = ? AND version = ?',
                (str(chain.chain_id), chain.version),
            )
    finally:
        repository.close()


def test_scope_isolation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        create_decision_chain(repository, _chain_create(graph_scope=SCOPE), actor='tester')
        create_decision_chain(repository, _chain_create(graph_scope=OTHER_SCOPE), actor='tester')

        scoped = list_decision_chains(repository, graph_scope=SCOPE)
        other = list_decision_chains(repository, graph_scope=OTHER_SCOPE)
        assert len(scoped) == 1
        assert len(other) == 1
        assert scoped[0].graph_scope == SCOPE
        assert other[0].graph_scope == OTHER_SCOPE
        assert {c.graph_scope for c in list_decision_chains(repository)} == {SCOPE, OTHER_SCOPE}
    finally:
        repository.close()


def test_evidence_and_correction_dependency_invalidation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        accepted = create_decision_chain(
            repository,
            _chain_create(
                status=DecisionChainStatus.ACCEPTED,
                reviewer='reviewer-1',
                reviewed_at=datetime.now(),
                reviewed_evidence_sha256=None,
            ),
            actor='tester',
        )
        # Set reviewed fingerprint to current fingerprint by creating a corrected version.
        fingerprint = decision_chain_evidence_fingerprint(accepted)
        reviewed = create_decision_chain_version(
            repository,
            accepted.chain_id,
            _chain_create(
                status=DecisionChainStatus.ACCEPTED,
                reviewer='reviewer-1',
                reviewed_at=datetime.now(),
                reviewed_evidence_sha256=fingerprint,
            ),
            expected_version=accepted.version,
            actor='tester',
        )
        assert decision_chain_review_is_valid(reviewed)

        # Changed correction dependency should invalidate review.
        changed = create_decision_chain_version(
            repository,
            reviewed.chain_id,
            _chain_create(
                status=DecisionChainStatus.ACCEPTED,
                reviewer='reviewer-1',
                reviewed_at=datetime.now(),
                reviewed_evidence_sha256=fingerprint,
                correction_dependencies=[
                    DecisionChainCorrectionDependency(
                        graph_scope=SCOPE,
                        edge_uuid='edge-1',
                        revision=3,
                    )
                ],
            ),
            expected_version=reviewed.version,
            actor='tester',
        )
        assert not decision_chain_review_is_valid(changed)
        # Old reviewed version remains valid/immutable.
        old = get_decision_chain(repository, reviewed.chain_id, reviewed.version)
        assert old is not None
        assert decision_chain_review_is_valid(old)

        # Explicit invalidation creates a new needs_review version.
        invalidated = invalidate_decision_chain_review(
            repository, changed, reason='evidence changed', actor='tester'
        )
        assert invalidated.version == changed.version + 1
        assert invalidated.status == DecisionChainStatus.NEEDS_REVIEW
        assert invalidated.reviewed_evidence_sha256 is None
    finally:
        repository.close()


def test_legacy_database_migration(tmp_path) -> None:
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
        columns = [
            row[1]
            for row in repository._connection.execute(
                'PRAGMA table_info(decision_chains)'
            ).fetchall()
        ]
        assert 'chain_id' in columns
        assert 'version' in columns
        assert 'graph_scope' in columns
        assert 'payload' in columns
        version = repository._connection.execute(
            'SELECT MAX(version) FROM schema_migrations'
        ).fetchone()[0]
        assert version >= 8

        # Table is usable after migration.
        chain = create_decision_chain(repository, _chain_create(), actor='tester')
        assert chain.version == 1
    finally:
        repository.close()
