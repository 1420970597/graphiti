from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from uuid import uuid4

import pytest
from business_core.documents import EvidenceRef, SourceLocator
from pydantic import ValidationError

from graph_service.business.decision_chains import (
    DecisionChainCorrectionDependency,
    DecisionChainCreate,
    DecisionChainStatus,
    accept_decision_chain,
    create_decision_chain,
    create_decision_chain_version,
    decision_chain_eligible_for_generation,
    decision_chain_evidence_fingerprint,
    decision_chain_review_is_valid,
    get_decision_chain,
    get_decision_chain_versions,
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

    with pytest.raises(ValidationError, match='order_index values must be unique'):
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'steps': [
                    {'step_id': 's1', 'order_index': 0},
                    {'step_id': 's2', 'order_index': 0},
                ],
            }
        )

    with pytest.raises(ValidationError, match='prerequisites must precede'):
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'steps': [
                    {'step_id': 's1', 'order_index': 0, 'prerequisite_step_ids': ['s2']},
                    {'step_id': 's2', 'order_index': 1},
                ],
            }
        )

    with pytest.raises(ValidationError, match='prerequisite relations must point'):
        DecisionChainCreate.model_validate(
            {
                'graph_scope': SCOPE,
                'title': 'Chain',
                'steps': [
                    {'step_id': 's1', 'order_index': 0},
                    {'step_id': 's2', 'order_index': 1},
                ],
                'step_relations': [
                    {
                        'source_step_id': 's2',
                        'target_step_id': 's1',
                        'relation_type': 'prerequisite',
                    }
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

        latest = get_decision_chain(repository, first.chain_id, graph_scope=SCOPE)
        assert latest is not None
        assert latest.version == 2

        v1 = get_decision_chain(repository, first.chain_id, 1, graph_scope=SCOPE)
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
        chain_a = create_decision_chain(
            repository, _chain_create(graph_scope=SCOPE), actor='tester'
        )
        chain_b = create_decision_chain(
            repository,
            _chain_create(
                graph_scope=OTHER_SCOPE,
                correction_dependencies=[
                    DecisionChainCorrectionDependency(
                        graph_scope=OTHER_SCOPE,
                        edge_uuid='edge-1',
                        revision=2,
                    )
                ],
            ),
            actor='tester',
        )

        scoped = list_decision_chains(repository, graph_scope=SCOPE)
        other = list_decision_chains(repository, graph_scope=OTHER_SCOPE)
        assert len(scoped) == 1
        assert len(other) == 1
        assert scoped[0].graph_scope == SCOPE
        assert other[0].graph_scope == OTHER_SCOPE
        assert {
            c.graph_scope for c in list_decision_chains(repository, allow_cross_scope=True)
        } == {SCOPE, OTHER_SCOPE}

        # A graph-a caller cannot read graph-b chains.
        assert get_decision_chain(repository, chain_b.chain_id, graph_scope=SCOPE) is None
        assert get_decision_chain(repository, chain_b.chain_id, graph_scope=OTHER_SCOPE) is not None
        assert get_decision_chain(repository, chain_a.chain_id, graph_scope=OTHER_SCOPE) is None
        with pytest.raises(ValueError):
            get_decision_chain(repository, chain_b.chain_id)
        with pytest.raises(ValueError):
            list_decision_chains(repository)
    finally:
        repository.close()


def test_evidence_and_correction_dependency_invalidation(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        base = create_decision_chain(repository, _chain_create(), actor='tester')
        fingerprint = decision_chain_evidence_fingerprint(base)

        reviewed = accept_decision_chain(
            repository,
            base,
            reviewer='reviewer-1',
            note='ok',
            actor='tester',
            expected_version=base.version,
        )
        assert reviewed.reviewed_evidence_sha256 == fingerprint
        assert decision_chain_review_is_valid(reviewed)

        # Changed correction dependency invalidates the stored review.
        changed_dep = DecisionChainCorrectionDependency(
            graph_scope=SCOPE,
            edge_uuid='edge-1',
            revision=3,
        )
        assert not decision_chain_review_is_valid(
            reviewed, current_correction_dependencies=[changed_dep]
        )

        # Old reviewed version remains valid/immutable.
        old = get_decision_chain(repository, reviewed.chain_id, reviewed.version, graph_scope=SCOPE)
        assert old is not None
        assert decision_chain_review_is_valid(old)

        # Explicit invalidation creates a new needs_review version.
        invalidated = invalidate_decision_chain_review(
            repository, reviewed, reason='evidence changed', actor='tester'
        )
        assert invalidated.version == reviewed.version + 1
        assert invalidated.status == DecisionChainStatus.NEEDS_REVIEW
        assert invalidated.reviewed_evidence_sha256 is None
    finally:
        repository.close()


def test_prerequisite_and_step_relation_fingerprint_invalidation() -> None:
    from uuid import uuid4

    from graph_service.business.decision_chains import DecisionChain

    chain_values = _chain_create(
        steps=[
            {'step_id': 's1', 'order_index': 0, 'title': 'Step one', 'step_type': 'action'},
            {
                'step_id': 's2',
                'order_index': 1,
                'title': 'Step two',
                'prerequisite_step_ids': ['s1'],
            },
        ],
        step_relations=[
            {'source_step_id': 's1', 'target_step_id': 's2', 'relation_type': 'prerequisite'},
        ],
    ).model_dump(exclude={'chain_id', 'version', 'created_at', 'updated_at'})

    chain_a = DecisionChain(
        **chain_values,
        chain_id=uuid4(),
        version=1,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    fp_a = decision_chain_evidence_fingerprint(chain_a)

    metadata_edit = chain_a.model_copy(update={'metadata': {'review_context': 'changed'}})
    assert decision_chain_evidence_fingerprint(metadata_edit) != fp_a

    # prerequisite edit
    edited_steps = [
        step.model_copy(update={'prerequisite_step_ids': []}) if step.step_id == 's2' else step
        for step in chain_a.steps
    ]
    chain_b = chain_a.model_copy(update={'steps': edited_steps})
    assert decision_chain_evidence_fingerprint(chain_b) != fp_a

    # step relation edit
    chain_c = chain_a.model_copy(update={'step_relations': []})
    assert decision_chain_evidence_fingerprint(chain_c) != fp_a

    # step text/type edit
    chain_d = chain_a.model_copy(
        update={
            'steps': [
                step.model_copy(update={'title': 'renamed', 'step_type': 'decision'})
                if step.step_id == 's1'
                else step
                for step in chain_a.steps
            ]
        }
    )
    assert decision_chain_evidence_fingerprint(chain_d) != fp_a

    # entity/edge id edit
    chain_e = chain_a.model_copy(update={'entity_uuids': ['entity-2'], 'edge_uuids': ['edge-2']})
    assert decision_chain_evidence_fingerprint(chain_e) != fp_a

    # evidence edit
    chain_f = chain_a.model_copy(update={'evidence': []})
    assert decision_chain_evidence_fingerprint(chain_f) != fp_a

    # correction dependency edit
    chain_g = chain_a.model_copy(update={'correction_dependencies': []})
    assert decision_chain_evidence_fingerprint(chain_g) != fp_a


def test_review_invalidated_by_content_edit(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        base = create_decision_chain(repository, _chain_create(), actor='tester')
        fingerprint = decision_chain_evidence_fingerprint(base)
        reviewed = accept_decision_chain(
            repository,
            base,
            reviewer='reviewer-1',
            note='ok',
            actor='tester',
            expected_version=base.version,
        )
        edited = base.model_copy(update={'title': 'changed title'})
        edited_fp = decision_chain_evidence_fingerprint(edited)
        assert edited_fp != fingerprint
        assert not decision_chain_review_is_valid(reviewed, current_evidence_sha256=edited_fp)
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


def _insert_legacy_chain_row(
    repository: BusinessRepository,
    *,
    chain_id,
    version: int,
    status: str,
    payload: dict,
    graph_scope: str = SCOPE,
) -> None:
    repository._connection.execute(
        'INSERT INTO decision_chains '
        '(chain_id, version, graph_scope, status, payload, created_at, updated_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?)',
        (
            str(chain_id),
            version,
            graph_scope,
            status,
            json.dumps(payload),
            '2020-01-01T00:00:00+00:00',
            '2020-01-01T00:00:00+00:00',
        ),
    )
    repository._connection.commit()


def test_legacy_payload_reload_is_compatible_and_not_eligible(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'legacy-payload.db'))
    try:
        chain_id = uuid4()

        # Minimal historical payload with missing/null optional fields and stale
        # review metadata must load without becoming generation-eligible.
        minimal_payload = {
            'title': 'Legacy minimal chain',
            'graph_scope': SCOPE,
            'steps': None,
            'step_relations': None,
            'entity_uuids': None,
            'edge_uuids': None,
            'evidence': None,
            'correction_dependencies': None,
            'metadata': None,
            'extraction_profile_version': None,
            'extraction_profile_hash': 'a' * 64,
            'reviewed_evidence_sha256': 'b' * 64,
            'reviewer': '',
            'reviewed_at': '2020-01-01T00:00:00+00:00',
        }
        _insert_legacy_chain_row(
            repository,
            chain_id=chain_id,
            version=1,
            status='draft',
            payload=minimal_payload,
        )

        # Historical accepted payload missing review metadata must not bypass review gate.
        accepted_payload = {
            'title': 'Legacy accepted chain',
            'graph_scope': SCOPE,
            'status': 'accepted',
            'reviewer': 'reviewer-1',
            'reviewed_at': '2020-01-01T00:00:00+00:00',
            'steps': [
                {
                    'step_id': 'legacy-step',
                    'order_index': 0,
                    'title': 'Legacy step',
                    'entity_uuids': None,
                    'edge_uuids': None,
                    'prerequisite_step_ids': None,
                    'evidence': None,
                    'correction_dependencies': None,
                }
            ],
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-1'],
        }
        _insert_legacy_chain_row(
            repository,
            chain_id=chain_id,
            version=2,
            status='accepted',
            payload=accepted_payload,
        )

        v1 = get_decision_chain(repository, chain_id, 1, graph_scope=SCOPE)
        assert v1 is not None
        assert v1.title == 'Legacy minimal chain'
        assert v1.status == DecisionChainStatus.DRAFT
        assert v1.steps == []
        assert v1.evidence == []
        assert v1.metadata == {}
        assert v1.extraction_profile_hash is None
        assert v1.reviewer is None
        assert v1.reviewed_at is None
        assert v1.reviewed_evidence_sha256 is None
        assert not decision_chain_eligible_for_generation(v1)

        v2 = get_decision_chain(repository, chain_id, 2, graph_scope=SCOPE)
        assert v2 is not None
        # Review metadata incomplete => downgraded, never eligible.
        assert v2.status == DecisionChainStatus.NEEDS_REVIEW
        assert v2.reviewer is None
        assert v2.reviewed_at is None
        assert v2.reviewed_evidence_sha256 is None
        assert not decision_chain_review_is_valid(v2)
        assert [step.step_id for step in v2.steps] == ['legacy-step']
        assert v2.steps[0].entity_uuids == []
        assert v2.steps[0].evidence == []

        latest = get_decision_chain(repository, chain_id, graph_scope=SCOPE)
        assert latest is not None
        assert latest.version == 2
    finally:
        repository.close()


def test_legacy_non_review_payload_with_malformed_review_metadata_loads(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'legacy-malformed-review.db'))
    try:
        chain_id = uuid4()
        payload = {
            'title': 'Legacy draft with malformed review metadata',
            'description': 'Preserve chain content',
            'graph_scope': SCOPE,
            'status': 'draft',
            'steps': [
                {
                    'step_id': 'legacy-step',
                    'order_index': 0,
                    'title': 'Legacy step',
                    'entity_uuids': ['entity-1'],
                    'edge_uuids': ['edge-1'],
                }
            ],
            'entity_uuids': ['entity-1'],
            'edge_uuids': ['edge-1'],
            'metadata': {'source': 'legacy'},
            'reviewer': 'stale-reviewer',
            'reviewed_at': 'not-an-iso-datetime',
            'reviewed_evidence_sha256': 'f' * 64,
        }
        _insert_legacy_chain_row(
            repository,
            chain_id=chain_id,
            version=1,
            status='draft',
            payload=payload,
        )

        loaded = get_decision_chain(repository, chain_id, 1, graph_scope=SCOPE)
        assert loaded is not None
        assert loaded.status == DecisionChainStatus.DRAFT
        assert loaded.title == 'Legacy draft with malformed review metadata'
        assert loaded.description == 'Preserve chain content'
        assert loaded.graph_scope == SCOPE
        assert [step.step_id for step in loaded.steps] == ['legacy-step']
        assert loaded.metadata == {'source': 'legacy'}
        assert loaded.reviewer is None
        assert loaded.reviewed_at is None
        assert loaded.reviewed_evidence_sha256 is None
        assert not decision_chain_eligible_for_generation(loaded)

        # Read-time normalization must not rewrite the immutable persisted row.
        row = repository._connection.execute(
            'SELECT status, payload FROM decision_chains WHERE chain_id = ? AND version = 1',
            (str(chain_id),),
        ).fetchone()
        assert row is not None
        assert row['status'] == 'draft'
        persisted = json.loads(row['payload'])
        assert persisted['reviewer'] == 'stale-reviewer'
        assert persisted['reviewed_at'] == 'not-an-iso-datetime'
        assert persisted['reviewed_evidence_sha256'] == 'f' * 64
    finally:
        repository.close()


def test_legacy_valid_review_is_preserved_and_mismatched_fingerprint_is_downgraded(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'legacy-review.db'))
    try:
        base = create_decision_chain(
            repository,
            _chain_create(metadata={'source': 'legacy'}),
            actor='tester',
        )
        reviewed = accept_decision_chain(
            repository,
            base,
            reviewer='reviewer-1',
            note='ok',
            actor='tester',
            expected_version=base.version,
        )
        assert reviewed.status == DecisionChainStatus.ACCEPTED
        row = repository._connection.execute(
            'SELECT payload FROM decision_chains WHERE chain_id = ? AND version = ?',
            (str(reviewed.chain_id), reviewed.version),
        ).fetchone()
        assert row is not None
        raw_payload = json.loads(row['payload'])

        valid_chain_id = uuid4()
        valid_payload = {
            **raw_payload,
            'chain_id': str(valid_chain_id),
            'version': 1,
            'status': ' Accepted ',
        }
        _insert_legacy_chain_row(
            repository,
            chain_id=valid_chain_id,
            version=1,
            status='accepted',
            payload=valid_payload,
        )
        loaded = get_decision_chain(repository, valid_chain_id, 1, graph_scope=SCOPE)
        assert loaded is not None
        assert loaded.status == DecisionChainStatus.ACCEPTED
        assert loaded.reviewer == 'reviewer-1'
        assert loaded.metadata == {'source': 'legacy'}
        assert loaded.reviewed_evidence_sha256 == reviewed.reviewed_evidence_sha256
        assert decision_chain_review_is_valid(loaded)

        stale_chain_id = uuid4()
        stale_payload = {
            **raw_payload,
            'chain_id': str(stale_chain_id),
            'version': 1,
            'reviewed_evidence_sha256': 'f' * 64,
        }
        _insert_legacy_chain_row(
            repository,
            chain_id=stale_chain_id,
            version=1,
            status='accepted',
            payload=stale_payload,
        )
        stale = get_decision_chain(repository, stale_chain_id, 1, graph_scope=SCOPE)
        assert stale is not None
        assert stale.status == DecisionChainStatus.NEEDS_REVIEW
        assert stale.reviewer is None
        assert stale.reviewed_at is None
        assert stale.reviewed_evidence_sha256 is None
        assert not decision_chain_review_is_valid(stale)
    finally:
        repository.close()


def test_immutable_history_read_and_fingerprint_stability(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'history.db'))
    try:
        base = create_decision_chain(repository, _chain_create(), actor='tester')
        reviewed = accept_decision_chain(
            repository,
            base,
            reviewer='reviewer-1',
            note='ok',
            actor='tester',
            expected_version=base.version,
        )

        first = get_decision_chain(
            repository, reviewed.chain_id, reviewed.version, graph_scope=SCOPE
        )
        second = get_decision_chain(
            repository, reviewed.chain_id, reviewed.version, graph_scope=SCOPE
        )
        assert first is not None and second is not None
        assert first.status == DecisionChainStatus.ACCEPTED
        assert decision_chain_review_is_valid(first)
        assert first.model_dump(mode='json') == second.model_dump(mode='json')
        assert decision_chain_evidence_fingerprint(first) == decision_chain_evidence_fingerprint(
            second
        )

        versions_a = get_decision_chain_versions(repository, reviewed.chain_id, graph_scope=SCOPE)
        versions_b = get_decision_chain_versions(repository, reviewed.chain_id, graph_scope=SCOPE)
        assert [v.version for v in versions_a] == [1, 2]
        assert [v.status for v in versions_a] == [
            DecisionChainStatus.DRAFT,
            DecisionChainStatus.ACCEPTED,
        ]
        assert [v.version for v in versions_a] == [v.version for v in versions_b]
        assert [decision_chain_evidence_fingerprint(v) for v in versions_a] == [
            decision_chain_evidence_fingerprint(v) for v in versions_b
        ]

        # Immutable trigger still prevents mutation/deletion.
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'UPDATE decision_chains SET payload = ? WHERE chain_id = ? AND version = ?',
                ('{}', str(reviewed.chain_id), reviewed.version),
            )
        with pytest.raises(sqlite3.Error):
            repository._connection.execute(
                'DELETE FROM decision_chains WHERE chain_id = ? AND version = ?',
                (str(reviewed.chain_id), reviewed.version),
            )
    finally:
        repository.close()
