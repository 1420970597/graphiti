from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from uuid import UUID

import pytest

from graph_service.business.graph_corrections import (
    CorrectionConflict,
    EndpointCorrection,
    correction_document_ids,
    effective_endpoints,
    get_correction_history,
    get_corrections,
    save_correction,
)
from graph_service.business.repository import BusinessRepository

SCOPE = 'public-books-graph'
OTHER_SCOPE = 'other-graph'
EDGE_UUID = 'edge-1'
SOURCE = 'node-source'
TARGET = 'node-target'
OTHER_NODE = 'node-other'
THIRD_NODE = 'node-third'
SECRET_FACT = 'SECRET_FACT_TEXT_MUST_NOT_BE_STORED'
RAW_EVIDENCE_SHA256 = hashlib.sha256(SECRET_FACT.encode()).hexdigest()
CHANGED_RAW_EVIDENCE_SHA256 = hashlib.sha256(b'changed relation evidence').hexdigest()


def _save_kwargs(**overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        'graph_scope': SCOPE,
        'edge_uuid': EDGE_UUID,
        'expected_revision': 0,
        'raw_evidence_sha256': RAW_EVIDENCE_SHA256,
        'source_node_uuid': SOURCE,
        'target_node_uuid': TARGET,
        'action': 'merge',
        'endpoint': 'source',
        'target_uuid': OTHER_NODE,
        'actor': 'reviewer-1',
        'reason': 'correct relation endpoint mapping',
    }
    values.update(overrides)
    return values


def _save(repository: BusinessRepository, **overrides: Any) -> EndpointCorrection:
    return save_correction(repository, **_save_kwargs(**overrides))


def _audit_events(repository: BusinessRepository, action: str | None = None) -> list[sqlite3.Row]:
    if action is None:
        return repository._connection.execute(
            'SELECT * FROM audit_events ORDER BY event_id'
        ).fetchall()
    return repository._connection.execute(
        'SELECT * FROM audit_events WHERE action = ? ORDER BY event_id', (action,)
    ).fetchall()


def test_endpoint_correction_model_exposes_contract_fields() -> None:
    public_fields = {
        'graph_scope',
        'edge_uuid',
        'revision',
        'action',
        'endpoint',
        'original_source_node_uuid',
        'original_target_node_uuid',
        'source_node_uuid',
        'target_node_uuid',
        'raw_evidence_sha256',
        'actor',
        'reason',
        'created_at',
    }
    internal_fields = {
        'source_document_ids',
        'target_document_ids',
        'source_alias_uuid',
        'target_alias_uuid',
    }
    assert set(EndpointCorrection.model_fields) == public_fields | internal_fields
    for field_name in internal_fields:
        assert EndpointCorrection.model_fields[field_name].exclude is True

    correction = EndpointCorrection(
        graph_scope=SCOPE,
        edge_uuid=EDGE_UUID,
        revision=1,
        action='split',
        endpoint='source',
        original_source_node_uuid=SOURCE,
        original_target_node_uuid=TARGET,
        source_node_uuid=OTHER_NODE,
        target_node_uuid=TARGET,
        raw_evidence_sha256=RAW_EVIDENCE_SHA256,
        actor='reviewer-1',
        reason='contract test',
        created_at='2026-01-01T00:00:00+00:00',
        source_document_ids=('doc-source',),
        target_document_ids=('doc-target',),
        source_alias_uuid=SOURCE,
        target_alias_uuid=None,
    )
    assert correction.source_document_ids == ('doc-source',)
    assert correction.target_document_ids == ('doc-target',)
    assert correction.source_alias_uuid == SOURCE
    assert correction.target_alias_uuid is None
    assert set(correction.model_dump()) == public_fields
    assert set(json.loads(correction.model_dump_json())) == public_fields


def test_correction_document_ids_unions_both_endpoints_stably() -> None:
    assert correction_document_ids(None) == ()
    correction = EndpointCorrection(
        graph_scope=SCOPE,
        edge_uuid=EDGE_UUID,
        revision=1,
        action='merge',
        endpoint='source',
        original_source_node_uuid=SOURCE,
        original_target_node_uuid=TARGET,
        source_node_uuid=OTHER_NODE,
        target_node_uuid=TARGET,
        raw_evidence_sha256=RAW_EVIDENCE_SHA256,
        actor='reviewer-1',
        reason='document dependency test',
        created_at='2026-01-01T00:00:00+00:00',
        source_document_ids=('doc-b', 'doc-a', 'doc-b'),
        target_document_ids=('doc-c', 'doc-a'),
    )
    assert correction_document_ids(correction) == ('doc-b', 'doc-a', 'doc-c')


def test_save_correction_versions_immutable_history_and_effective_endpoints(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        first = _save(repository)
        assert isinstance(first, EndpointCorrection)
        assert first.graph_scope == SCOPE
        assert first.edge_uuid == EDGE_UUID
        assert first.revision == 1
        assert first.action == 'merge'
        assert first.endpoint == 'source'
        assert first.original_source_node_uuid == SOURCE
        assert first.original_target_node_uuid == TARGET
        assert first.source_node_uuid == OTHER_NODE
        assert first.target_node_uuid == TARGET
        assert first.raw_evidence_sha256 == RAW_EVIDENCE_SHA256
        assert first.actor == 'reviewer-1'
        assert first.reason == 'correct relation endpoint mapping'
        assert datetime.fromisoformat(first.created_at).tzinfo is not None
        assert effective_endpoints(
            first,
            raw_evidence_sha256=RAW_EVIDENCE_SHA256,
            source_node_uuid=SOURCE,
            target_node_uuid=TARGET,
        ) == (OTHER_NODE, TARGET)

        second = _save(
            repository,
            expected_revision=1,
            action='split',
            endpoint='target',
            target_uuid=None,
            reason='split target onto a distinct entity',
        )
        assert second.revision == 2
        assert second.action == 'split'
        assert second.endpoint == 'target'
        assert second.original_source_node_uuid == SOURCE
        assert second.original_target_node_uuid == TARGET
        assert second.source_node_uuid == OTHER_NODE
        split_target = second.target_node_uuid
        assert split_target != TARGET
        assert split_target != OTHER_NODE
        assert UUID(split_target).version == 4

        third = _save(
            repository,
            expected_revision=2,
            action='restore',
            endpoint='source',
            target_uuid=None,
            reason='restore original source entity',
        )
        assert third.revision == 3
        assert third.action == 'restore'
        assert third.endpoint == 'source'
        assert third.original_source_node_uuid == SOURCE
        assert third.original_target_node_uuid == TARGET
        assert third.source_node_uuid == SOURCE
        assert third.target_node_uuid == split_target
        assert effective_endpoints(
            third,
            raw_evidence_sha256=RAW_EVIDENCE_SHA256,
            source_node_uuid=SOURCE,
            target_node_uuid=TARGET,
        ) == (SOURCE, split_target)

        latest = get_corrections(repository, SCOPE, [EDGE_UUID])
        assert latest == {EDGE_UUID: third}
        assert get_corrections(repository, SCOPE, []) == {}
        history = get_correction_history(repository, SCOPE, EDGE_UUID)
        assert history == [third, second, first]
        assert [item.revision for item in history] == [3, 2, 1]
        assert get_correction_history(repository, SCOPE, 'missing-edge') == []

        with pytest.raises(sqlite3.IntegrityError):
            repository._connection.execute(
                'UPDATE graph_relation_endpoint_corrections SET reason = ?',
                ('changed',),
            )
        with pytest.raises(sqlite3.IntegrityError):
            repository._connection.execute('DELETE FROM graph_relation_endpoint_corrections')
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == [third, second, first]
    finally:
        repository.close()


def test_save_correction_accepts_business_aliases_and_validates_formats(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        saved = _save(
            repository,
            graph_scope='scope-alias',
            edge_uuid='edge-alias',
            source_node_uuid='source-alias',
            target_node_uuid='target-alias',
            target_uuid='merged-alias',
        )
        assert saved.graph_scope == 'scope-alias'
        assert saved.edge_uuid == 'edge-alias'
        assert saved.original_source_node_uuid == 'source-alias'
        assert saved.original_target_node_uuid == 'target-alias'
        assert saved.source_node_uuid == 'merged-alias'
        assert saved.target_node_uuid == 'target-alias'
    finally:
        repository.close()


def test_save_correction_rejects_invalid_arguments_without_side_effects(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        invalid_overrides: list[dict[str, Any]] = [
            {'graph_scope': ''},
            {'graph_scope': '   '},
            {'graph_scope': ' scope '},
            {'graph_scope': None},
            {'edge_uuid': ''},
            {'edge_uuid': 'edge 1'},
            {'raw_evidence_sha256': RAW_EVIDENCE_SHA256.upper()},
            {'raw_evidence_sha256': 'a' * 63},
            {'raw_evidence_sha256': 'g' * 64},
            {'raw_evidence_sha256': None},
            {'source_node_uuid': ''},
            {'source_node_uuid': ' source '},
            {'source_node_uuid': 'source node'},
            {'source_node_uuid': None},
            {'target_node_uuid': ''},
            {'target_node_uuid': 'target\nnode'},
            {'expected_revision': -1},
            {'expected_revision': True},
            {'expected_revision': '0'},
            {'action': 'replace'},
            {'endpoint': 'both'},
            {'actor': '  '},
            {'reason': ''},
            {'reason': '   '},
            {'reason': None},
            {'target_uuid': None},
            {'target_uuid': ' '},
            {'target_uuid': 'node other'},
        ]
        for overrides in invalid_overrides:
            with pytest.raises(ValueError):
                _save(repository, **overrides)
        with pytest.raises(ValueError):
            _save(
                repository,
                action='split',
                endpoint='source',
                target_uuid=OTHER_NODE,
            )
        with pytest.raises(ValueError):
            _save(
                repository,
                action='restore',
                endpoint='source',
                target_uuid=OTHER_NODE,
            )
        with pytest.raises(ValueError):
            _save(repository, action='restore', endpoint='source', target_uuid=None)

        assert get_correction_history(repository, SCOPE, EDGE_UUID) == []
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 0
        )

        first = _save(repository)
        assert first.revision == 1
        assert repository._connection.in_transaction is False

        with pytest.raises(ValueError):
            _save(repository, expected_revision=1, target_uuid=OTHER_NODE)
        with pytest.raises(ValueError):
            _save(repository, expected_revision=1, target_uuid=TARGET)
        with pytest.raises(ValueError):
            _save(
                repository,
                expected_revision=1,
                action='restore',
                endpoint='target',
                target_uuid=None,
            )
        with pytest.raises(ValueError):
            _save(repository, expected_revision=1, target_uuid='bad target')
        with pytest.raises(CorrectionConflict):
            _save(repository, expected_revision=0, target_uuid=THIRD_NODE)
        with pytest.raises(CorrectionConflict):
            _save(repository, expected_revision=2, target_uuid=THIRD_NODE)

        assert len(get_correction_history(repository, SCOPE, EDGE_UUID)) == 1
        assert len(_audit_events(repository, 'graph_relation_endpoint_corrected')) == 1
    finally:
        repository.close()


def test_effective_endpoints_rejects_stale_fingerprint_and_changed_originals(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        correction = _save(repository)
        assert effective_endpoints(
            None,
            raw_evidence_sha256=RAW_EVIDENCE_SHA256,
            source_node_uuid=SOURCE,
            target_node_uuid=TARGET,
        ) == (SOURCE, TARGET)
        for kwargs in (
            {
                'raw_evidence_sha256': CHANGED_RAW_EVIDENCE_SHA256,
                'source_node_uuid': SOURCE,
                'target_node_uuid': TARGET,
            },
            {
                'raw_evidence_sha256': RAW_EVIDENCE_SHA256,
                'source_node_uuid': 'node-source-changed',
                'target_node_uuid': TARGET,
            },
            {
                'raw_evidence_sha256': RAW_EVIDENCE_SHA256,
                'source_node_uuid': SOURCE,
                'target_node_uuid': 'node-target-changed',
            },
        ):
            with pytest.raises(CorrectionConflict):
                effective_endpoints(correction, **kwargs)
        assert effective_endpoints(
            correction,
            raw_evidence_sha256=RAW_EVIDENCE_SHA256,
            source_node_uuid=SOURCE,
            target_node_uuid=TARGET,
        ) == (OTHER_NODE, TARGET)
        assert issubclass(CorrectionConflict, ValueError)
    finally:
        repository.close()


def test_evidence_drift_requires_explicit_restore_and_resets_all_stale_endpoints(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        _save(repository)
        corrected = _save(
            repository,
            expected_revision=1,
            endpoint='target',
            target_uuid=THIRD_NODE,
            reason='merge target endpoint',
        )
        assert corrected.revision == 2
        assert (corrected.source_node_uuid, corrected.target_node_uuid) == (
            OTHER_NODE,
            THIRD_NODE,
        )

        with pytest.raises(CorrectionConflict):
            _save(
                repository,
                expected_revision=2,
                raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
                target_uuid=SOURCE,
            )
        with pytest.raises(CorrectionConflict):
            _save(
                repository,
                expected_revision=2,
                raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
                action='split',
                target_uuid=None,
            )

        restored = _save(
            repository,
            expected_revision=2,
            raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
            action='restore',
            endpoint='source',
            target_uuid=None,
            reason='refresh stale correction after evidence change',
        )
        assert restored.revision == 3
        assert restored.action == 'restore'
        assert restored.endpoint == 'source'
        assert restored.original_source_node_uuid == SOURCE
        assert restored.original_target_node_uuid == TARGET
        assert restored.source_node_uuid == SOURCE
        assert restored.target_node_uuid == TARGET
        assert restored.raw_evidence_sha256 == CHANGED_RAW_EVIDENCE_SHA256
        assert effective_endpoints(
            restored,
            raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
            source_node_uuid=SOURCE,
            target_node_uuid=TARGET,
        ) == (SOURCE, TARGET)
        with pytest.raises(CorrectionConflict):
            effective_endpoints(
                restored,
                raw_evidence_sha256=RAW_EVIDENCE_SHA256,
                source_node_uuid=SOURCE,
                target_node_uuid=TARGET,
            )
        audit = _audit_events(repository, 'graph_relation_endpoint_corrected')[-1]
        details = json.loads(audit['details_json'])
        assert details['stale_evidence_reset'] is True
        assert details['previous_source_node_uuid'] == OTHER_NODE
        assert details['previous_target_node_uuid'] == THIRD_NODE
        assert details['source_node_uuid'] == SOURCE
        assert details['target_node_uuid'] == TARGET

        fresh = _save(
            repository,
            expected_revision=3,
            raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
            target_uuid=OTHER_NODE,
            reason='apply correction to refreshed evidence',
        )
        assert fresh.revision == 4
        assert (fresh.source_node_uuid, fresh.target_node_uuid) == (OTHER_NODE, TARGET)

        drifted_original = _save(
            repository,
            edge_uuid='edge-drift-originals',
        )
        assert drifted_original.revision == 1
        with pytest.raises(CorrectionConflict):
            _save(
                repository,
                edge_uuid='edge-drift-originals',
                expected_revision=1,
                source_node_uuid='node-source-v2',
                target_uuid=THIRD_NODE,
            )
        reset_new_original = _save(
            repository,
            edge_uuid='edge-drift-originals',
            expected_revision=1,
            source_node_uuid='node-source-v2',
            action='restore',
            endpoint='target',
            target_uuid=None,
            reason='reset stale endpoint originals',
        )
        assert reset_new_original.revision == 2
        assert reset_new_original.original_source_node_uuid == 'node-source-v2'
        assert reset_new_original.original_target_node_uuid == TARGET
        assert reset_new_original.source_node_uuid == 'node-source-v2'
        assert reset_new_original.target_node_uuid == TARGET
        details = json.loads(
            _audit_events(repository, 'graph_relation_endpoint_corrected')[-1]['details_json']
        )
        assert details['stale_evidence_reset'] is True

        refreshed = _save(
            repository,
            edge_uuid='edge-drift-originals',
            expected_revision=2,
            raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
            source_node_uuid='node-source-v2',
            action='restore',
            endpoint='target',
            target_uuid=None,
            reason='refresh stale revision fingerprint',
        )
        assert refreshed.revision == 3
        assert refreshed.raw_evidence_sha256 == CHANGED_RAW_EVIDENCE_SHA256
        assert (refreshed.source_node_uuid, refreshed.target_node_uuid) == (
            'node-source-v2',
            TARGET,
        )
        assert effective_endpoints(
            refreshed,
            raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
            source_node_uuid='node-source-v2',
            target_node_uuid=TARGET,
        ) == ('node-source-v2', TARGET)
        assert len(get_correction_history(repository, SCOPE, 'edge-drift-originals')) == 3
    finally:
        repository.close()


def test_corrections_are_isolated_by_scope_and_batch_reads_respect_sqlite_limit(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        scoped_a = _save(repository)
        scoped_b = _save(
            repository,
            graph_scope=OTHER_SCOPE,
            target_uuid=THIRD_NODE,
            reason='other scope correction',
        )
        edge_two = _save(
            repository,
            edge_uuid='edge-2',
            target_uuid=THIRD_NODE,
            reason='second edge correction',
        )
        assert get_corrections(repository, SCOPE, [EDGE_UUID, 'edge-2', 'missing']) == {
            EDGE_UUID: scoped_a,
            'edge-2': edge_two,
        }
        assert get_corrections(repository, SCOPE, [EDGE_UUID, EDGE_UUID]) == {EDGE_UUID: scoped_a}
        assert get_corrections(repository, OTHER_SCOPE, [EDGE_UUID]) == {EDGE_UUID: scoped_b}
        assert get_correction_history(repository, OTHER_SCOPE, 'edge-2') == []
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == [scoped_a]

        second_in_b = _save(
            repository,
            graph_scope=OTHER_SCOPE,
            expected_revision=1,
            action='split',
            endpoint='target',
            target_uuid=None,
            reason='split only in other scope',
        )
        assert second_in_b.revision == 2
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == [scoped_a]
        assert get_correction_history(repository, OTHER_SCOPE, EDGE_UUID) == [
            second_in_b,
            scoped_b,
        ]

        with pytest.raises(ValueError):
            get_corrections(repository, '', [EDGE_UUID])
        with pytest.raises(ValueError):
            get_corrections(repository, SCOPE, [''])
        with pytest.raises(ValueError):
            get_corrections(repository, SCOPE, [123])  # type: ignore[list-item]
        with pytest.raises(ValueError):
            get_correction_history(repository, SCOPE, '')

        batch_ids = [f'edge-batch-{index}' for index in range(1200)]
        first_batch = _save(
            repository,
            edge_uuid=batch_ids[0],
            target_uuid=OTHER_NODE,
            merge_document_ids=('batch-doc-1',),
            merge_alias_uuid='batch-alias-1',
            reason='batch first',
        )
        last_batch = _save(
            repository,
            edge_uuid=batch_ids[-1],
            target_uuid=THIRD_NODE,
            merge_document_ids=('batch-doc-2', 'batch-doc-1'),
            merge_alias_uuid='batch-alias-2',
            reason='batch last',
        )
        loaded = get_corrections(repository, SCOPE, batch_ids)
        assert loaded == {
            batch_ids[0]: first_batch,
            batch_ids[-1]: last_batch,
        }
    finally:
        repository.close()


def test_correction_clears_current_review_and_preserves_review_history_audit(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-1',
            note='review before correction',
            evidence_sha256=RAW_EVIDENCE_SHA256,
        )
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID]['status']
            == 'supported'
        )

        correction = _save(repository)
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
        history = repository.get_graph_relation_review_history(SCOPE, [EDGE_UUID])
        assert history[EDGE_UUID] == [
            {
                'status': 'supported',
                'reviewer': 'reviewer-1',
                'note': 'review before correction',
                'evidence_sha256': RAW_EVIDENCE_SHA256,
                'correction_revision': 0,
                'updated_at': history[EDGE_UUID][0]['updated_at'],
            }
        ]

        events = _audit_events(repository)
        assert [event['action'] for event in events] == [
            'graph_relation_reviewed',
            'graph_relation_endpoint_corrected',
        ]
        correction_event = events[-1]
        assert correction_event['actor'] == 'reviewer-1'
        assert correction_event['object_ref'] == f'{SCOPE}:{EDGE_UUID}'
        details = json.loads(correction_event['details_json'])
        assert details == {
            'action': 'merge',
            'endpoint': 'source',
            'previous_revision': 0,
            'revision': 1,
            'previous_source_node_uuid': SOURCE,
            'previous_target_node_uuid': TARGET,
            'original_source_node_uuid': SOURCE,
            'original_target_node_uuid': TARGET,
            'source_node_uuid': OTHER_NODE,
            'target_node_uuid': TARGET,
            'raw_evidence_sha256': RAW_EVIDENCE_SHA256,
            'reason': 'correct relation endpoint mapping',
            'stale_evidence_reset': False,
        }
        assert SECRET_FACT not in correction_event['details_json']
        assert 'fact' not in details
        assert 'source_text' not in details
        assert correction.revision == 1
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
        assert len(repository.get_graph_relation_review_history(SCOPE, [EDGE_UUID])[EDGE_UUID]) == 1
    finally:
        repository.close()


def test_save_graph_relation_review_checks_expected_correction_revision(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        old_review = repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-1',
            note='baseline review',
            evidence_sha256=RAW_EVIDENCE_SHA256,
        )
        assert old_review['status'] == 'supported'
        assert old_review['correction_revision'] == 0
        _save(repository)
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}

        with pytest.raises(CorrectionConflict):
            repository.save_graph_relation_review(
                graph_scope=SCOPE,
                edge_uuid=EDGE_UUID,
                status='supported',
                reviewer='reviewer-2',
                note='stale review',
                evidence_sha256=RAW_EVIDENCE_SHA256,
                expected_correction_revision=0,
            )
        assert repository._connection.in_transaction is False
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
        assert len(_audit_events(repository, 'graph_relation_reviewed')) == 1

        matched = repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-2',
            note='review matches correction revision',
            evidence_sha256=RAW_EVIDENCE_SHA256,
            expected_correction_revision=1,
        )
        assert matched['reviewer'] == 'reviewer-2'
        assert matched['correction_revision'] == 1
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID]['reviewer']
            == 'reviewer-2'
        )
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID][
                'correction_revision'
            ]
            == 1
        )
        matched_event = _audit_events(repository, 'graph_relation_reviewed')[-1]
        assert json.loads(matched_event['details_json'])['correction_revision'] == 1
        assert len(_audit_events(repository, 'graph_relation_reviewed')) == 2

        _save(
            repository,
            expected_revision=1,
            endpoint='target',
            target_uuid=THIRD_NODE,
            reason='second correction',
        )
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
        with pytest.raises(CorrectionConflict):
            repository.save_graph_relation_review(
                graph_scope=SCOPE,
                edge_uuid=EDGE_UUID,
                status='supported',
                reviewer='reviewer-2',
                note='review bound to old correction revision',
                evidence_sha256=RAW_EVIDENCE_SHA256,
                expected_correction_revision=1,
            )
        repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='partially_supported',
            reviewer='reviewer-2',
            note='review bound to current revision',
            evidence_sha256=RAW_EVIDENCE_SHA256,
            expected_correction_revision=2,
        )
        assert len(_audit_events(repository, 'graph_relation_reviewed')) == 3

        legacy = repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-1',
            note='legacy call without expected revision',
            evidence_sha256=RAW_EVIDENCE_SHA256,
        )
        assert legacy['reviewer'] == 'reviewer-1'
        assert legacy['correction_revision'] == 2
        assert len(_audit_events(repository, 'graph_relation_reviewed')) == 4

        for invalid in (-1, True, '2'):
            with pytest.raises(ValueError):
                repository.save_graph_relation_review(
                    graph_scope=SCOPE,
                    edge_uuid=EDGE_UUID,
                    status='supported',
                    reviewer='reviewer-1',
                    note='invalid expected revision',
                    evidence_sha256=RAW_EVIDENCE_SHA256,
                    expected_correction_revision=invalid,  # type: ignore[arg-type]
                )
        assert len(_audit_events(repository, 'graph_relation_reviewed')) == 4
    finally:
        repository.close()


def test_correction_failure_rolls_back_review_delete_insert_and_audit(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-1',
            note='existing review must survive rollback',
            evidence_sha256=RAW_EVIDENCE_SHA256,
        )
        repository._connection.execute(
            """
            CREATE TRIGGER reject_correction_audit
            BEFORE INSERT ON audit_events
            WHEN NEW.action = 'graph_relation_endpoint_corrected'
            BEGIN
                SELECT RAISE(ABORT, 'injected correction audit failure');
            END
            """
        )
        with pytest.raises(sqlite3.IntegrityError, match='injected correction audit failure'):
            _save(repository)
        assert repository._connection.in_transaction is False
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == []
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID]['status']
            == 'supported'
        )
        assert len(_audit_events(repository)) == 1
        repository._connection.execute('DROP TRIGGER reject_correction_audit')

        repository._connection.execute(
            """
            CREATE TRIGGER reject_review_delete
            BEFORE DELETE ON graph_relation_reviews
            BEGIN
                SELECT RAISE(ABORT, 'injected review delete failure');
            END
            """
        )
        with pytest.raises(sqlite3.IntegrityError, match='injected review delete failure'):
            _save(repository)
        assert repository._connection.in_transaction is False
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == []
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID]['status']
            == 'supported'
        )
        assert len(_audit_events(repository)) == 1
        repository._connection.execute('DROP TRIGGER reject_review_delete')

        saved = _save(repository)
        assert saved.revision == 1
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == [saved]
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
        assert [event['action'] for event in _audit_events(repository)] == [
            'graph_relation_reviewed',
            'graph_relation_endpoint_corrected',
        ]
        assert len(repository.get_graph_relation_review_history(SCOPE, [EDGE_UUID])[EDGE_UUID]) == 1
    finally:
        repository.close()


def test_save_correction_does_not_commit_external_transaction(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    repository = BusinessRepository(database_path)
    connection = repository._connection
    try:
        connection.execute('BEGIN IMMEDIATE')
        correction = _save(repository)
        assert correction.revision == 1
        assert connection.in_transaction is True
        assert (
            connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_corrections'
            ).fetchone()[0]
            == 1
        )
        observer = sqlite3.connect(database_path)
        try:
            assert (
                observer.execute(
                    'SELECT COUNT(*) FROM graph_relation_endpoint_corrections'
                ).fetchone()[0]
                == 0
            )
            assert (
                observer.execute(
                    'SELECT COUNT(*) FROM graph_relation_endpoint_provenance'
                ).fetchone()[0]
                == 0
            )
            assert observer.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0] == 0
        finally:
            observer.close()
        connection.rollback()
        assert connection.in_transaction is False
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == []
        assert (
            connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance'
            ).fetchone()[0]
            == 0
        )
        assert _audit_events(repository) == []

        connection.execute(
            """
            CREATE TRIGGER reject_correction_audit
            BEFORE INSERT ON audit_events
            WHEN NEW.action = 'graph_relation_endpoint_corrected'
            BEGIN
                SELECT RAISE(ABORT, 'injected correction audit failure');
            END
            """
        )
        connection.execute('BEGIN IMMEDIATE')
        repository.record_audit(
            actor='caller',
            action='caller_event',
            object_ref='caller-object',
            method='POST',
            status_code=200,
            commit=False,
        )
        with pytest.raises(sqlite3.IntegrityError, match='injected correction audit failure'):
            _save(repository)
        assert connection.in_transaction is True
        assert (
            connection.execute(
                "SELECT COUNT(*) FROM audit_events WHERE action = 'caller_event'"
            ).fetchone()[0]
            == 1
        )
        assert (
            connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_corrections'
            ).fetchone()[0]
            == 0
        )
        assert (
            connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance'
            ).fetchone()[0]
            == 0
        )
        connection.rollback()
        connection.execute('DROP TRIGGER reject_correction_audit')

        connection.execute('BEGIN IMMEDIATE')
        committed = _save(repository)
        assert committed.revision == 1
        assert connection.in_transaction is True
        connection.commit()
        assert connection.in_transaction is False
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == [committed]
        assert (
            connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance'
            ).fetchone()[0]
            == 2
        )
        assert len(_audit_events(repository, 'graph_relation_endpoint_corrected')) == 1
    finally:
        repository.close()


def test_concurrent_correction_writes_serialize_across_sqlite_connections(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    initializer = BusinessRepository(database_path)
    initializer.close()
    repositories = [BusinessRepository(database_path) for _ in range(4)]
    try:
        barrier = threading.Barrier(len(repositories))

        def worker(index: int, expected_revision: int, target_prefix: str) -> tuple[Any, ...]:
            repository = repositories[index]
            barrier.wait(timeout=15)
            try:
                result = _save(
                    repository,
                    expected_revision=expected_revision,
                    target_uuid=f'{target_prefix}-{index}',
                    actor=f'actor-{index}',
                    reason=f'reason-{index}',
                )
                return ('ok', index, result)
            except CorrectionConflict as error:
                return ('conflict', index, str(error))
            except BaseException as error:  # pragma: no cover - defensive assertion path
                return ('error', index, repr(error))

        with ThreadPoolExecutor(max_workers=len(repositories)) as executor:
            results = list(
                executor.map(
                    lambda index: worker(index, 0, 'merged-node'),
                    range(len(repositories)),
                )
            )
        successes = [result for result in results if result[0] == 'ok']
        conflicts = [result for result in results if result[0] == 'conflict']
        assert len(successes) == 1
        assert len(conflicts) == len(repositories) - 1
        assert not [result for result in results if result[0] == 'error']
        winner_index = successes[0][1]
        winner = successes[0][2]
        assert winner.revision == 1
        assert winner.source_node_uuid == f'merged-node-{winner_index}'
        assert winner.actor == f'actor-{winner_index}'
        history = get_correction_history(repositories[0], SCOPE, EDGE_UUID)
        assert history == [winner]
        assert len(_audit_events(repositories[0], 'graph_relation_endpoint_corrected')) == 1

        barrier = threading.Barrier(len(repositories))
        with ThreadPoolExecutor(max_workers=len(repositories)) as executor:
            second_results = list(
                executor.map(
                    lambda index: worker(index, 1, 'merged-again'),
                    range(len(repositories)),
                )
            )
        second_successes = [result for result in second_results if result[0] == 'ok']
        second_conflicts = [result for result in second_results if result[0] == 'conflict']
        assert len(second_successes) == 1
        assert len(second_conflicts) == len(repositories) - 1
        assert not [result for result in second_results if result[0] == 'error']
        second_winner = second_successes[0][2]
        assert second_winner.revision == 2
        history = get_correction_history(repositories[0], SCOPE, EDGE_UUID)
        assert history == [second_winner, winner]
        assert len(_audit_events(repositories[0], 'graph_relation_endpoint_corrected')) == 2
    finally:
        for repository in repositories:
            repository.close()


def test_concurrent_saves_on_same_repository_serialize(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    worker_count = 4
    try:
        barrier = threading.Barrier(worker_count)

        def worker(index: int) -> tuple[Any, ...]:
            barrier.wait(timeout=15)
            try:
                result = _save(
                    repository,
                    target_uuid=f'same-repo-node-{index}',
                    actor=f'same-repo-actor-{index}',
                    reason=f'same-repo-reason-{index}',
                )
                return ('ok', index, result)
            except CorrectionConflict:
                return ('conflict', index, None)
            except BaseException as error:  # pragma: no cover - defensive assertion path
                return ('error', index, repr(error))

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            results = list(executor.map(worker, range(worker_count)))
        successes = [result for result in results if result[0] == 'ok']
        assert len(successes) == 1
        assert len([result for result in results if result[0] == 'conflict']) == worker_count - 1
        assert not [result for result in results if result[0] == 'error']
        assert len(get_correction_history(repository, SCOPE, EDGE_UUID)) == 1
        assert len(_audit_events(repository, 'graph_relation_endpoint_corrected')) == 1
    finally:
        repository.close()


def test_concurrent_review_guard_and_correction_invalidates_review(tmp_path) -> None:
    database_path = str(tmp_path / 'business.db')
    setup = BusinessRepository(database_path)
    _save(setup)
    review_repository = BusinessRepository(database_path)
    correction_repository = BusinessRepository(database_path)
    try:
        barrier = threading.Barrier(2)

        def save_next_correction() -> tuple[Any, ...]:
            barrier.wait(timeout=15)
            try:
                result = _save(
                    correction_repository,
                    expected_revision=1,
                    endpoint='target',
                    target_uuid=THIRD_NODE,
                    reason='concurrent correction update',
                )
                return ('ok', result)
            except BaseException as error:
                return ('error', error)

        def save_review() -> tuple[Any, ...]:
            barrier.wait(timeout=15)
            try:
                result = review_repository.save_graph_relation_review(
                    graph_scope=SCOPE,
                    edge_uuid=EDGE_UUID,
                    status='supported',
                    reviewer='concurrent-reviewer',
                    note='concurrent review',
                    evidence_sha256=RAW_EVIDENCE_SHA256,
                    expected_correction_revision=1,
                )
                return ('ok', result)
            except CorrectionConflict as error:
                return ('conflict', error)
            except BaseException as error:
                return ('error', error)

        with ThreadPoolExecutor(max_workers=2) as executor:
            correction_future = executor.submit(save_next_correction)
            review_future = executor.submit(save_review)
            correction_outcome = correction_future.result(timeout=30)
            review_outcome = review_future.result(timeout=30)

        assert correction_outcome[0] == 'ok'
        assert correction_outcome[1].revision == 2
        assert review_outcome[0] in {'ok', 'conflict'}
        assert correction_repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
        assert len(get_correction_history(correction_repository, SCOPE, EDGE_UUID)) == 2
        review_events = _audit_events(correction_repository, 'graph_relation_reviewed')
        assert len(review_events) == (1 if review_outcome[0] == 'ok' else 0)
    finally:
        setup.close()
        review_repository.close()
        correction_repository.close()


def test_merge_target_revision_guard_records_audit_and_scopes_target(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        target_correction = _save(
            repository,
            edge_uuid='edge-target',
            target_uuid=THIRD_NODE,
            reason='target relation correction',
        )
        assert target_correction.revision == 1
        repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-1',
            note='review before guarded merge',
            evidence_sha256=RAW_EVIDENCE_SHA256,
        )
        events_before = len(_audit_events(repository))

        with pytest.raises(CorrectionConflict):
            _save(
                repository,
                target_edge_uuid='edge-target',
                expected_target_revision=0,
            )
        assert repository._connection.in_transaction is False
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == []
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID]['status']
            == 'supported'
        )
        assert len(_audit_events(repository)) == events_before

        guarded = _save(
            repository,
            target_edge_uuid='edge-target',
            expected_target_revision=1,
            reason='merge using verified target revision',
        )
        assert guarded.revision == 1
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == [guarded]
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
        assert len(_audit_events(repository)) == events_before + 1
        details = json.loads(
            _audit_events(repository, 'graph_relation_endpoint_corrected')[-1]['details_json']
        )
        assert details['target_edge_uuid'] == 'edge-target'
        assert details['expected_target_revision'] == 1
        assert details['target_revision'] == 1
        assert details['revision'] == 1
        assert details['action'] == 'merge'

        _save(
            repository,
            graph_scope=OTHER_SCOPE,
            edge_uuid='edge-scope-target',
            target_uuid=THIRD_NODE,
            reason='other scope target revision',
        )
        scoped = _save(
            repository,
            expected_revision=1,
            target_uuid=SOURCE,
            target_edge_uuid='edge-scope-target',
            expected_target_revision=0,
            reason='target revision is scoped to current graph scope',
        )
        assert scoped.revision == 2
        assert scoped.source_node_uuid == SOURCE
        assert scoped.target_node_uuid == TARGET
    finally:
        repository.close()


def test_merge_target_revision_guard_rejects_invalid_arguments_without_side_effects(
    tmp_path,
) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-1',
            note='review must remain untouched on invalid arguments',
            evidence_sha256=RAW_EVIDENCE_SHA256,
        )
        events_before = len(_audit_events(repository))
        invalid_overrides: list[dict[str, Any]] = [
            {'target_edge_uuid': 'edge-target'},
            {'expected_target_revision': 0},
            {'target_edge_uuid': 'edge-target', 'expected_target_revision': None},
            {'target_edge_uuid': None, 'expected_target_revision': 0},
            {'target_edge_uuid': 'edge-target', 'expected_target_revision': -1},
            {'target_edge_uuid': 'edge-target', 'expected_target_revision': True},
            {'target_edge_uuid': 'edge-target', 'expected_target_revision': '0'},
            {'target_edge_uuid': ' ', 'expected_target_revision': 0},
            {'target_edge_uuid': 'edge target', 'expected_target_revision': 0},
            {'target_edge_uuid': EDGE_UUID, 'expected_target_revision': 0},
            {
                'action': 'split',
                'endpoint': 'target',
                'target_uuid': None,
                'target_edge_uuid': 'edge-target',
                'expected_target_revision': 0,
            },
            {
                'action': 'restore',
                'endpoint': 'source',
                'target_uuid': None,
                'target_edge_uuid': 'edge-target',
                'expected_target_revision': 0,
            },
            {
                'action': 'split',
                'endpoint': 'target',
                'target_uuid': None,
                'target_edge_uuid': 'edge-target',
            },
        ]
        for overrides in invalid_overrides:
            with pytest.raises(ValueError):
                _save(repository, **overrides)
        assert get_correction_history(repository, SCOPE, EDGE_UUID) == []
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID]['status']
            == 'supported'
        )
        assert len(_audit_events(repository)) == events_before

        legacy = _save(
            repository,
            target_uuid=OTHER_NODE,
            reason='legacy merge without target guard',
        )
        assert legacy.revision == 1
        assert (legacy.source_node_uuid, legacy.target_node_uuid) == (OTHER_NODE, TARGET)
    finally:
        repository.close()


def test_concurrent_target_correction_conflict_leaves_merge_side_effects_empty(
    tmp_path,
) -> None:
    database_path = str(tmp_path / 'business.db')
    setup = BusinessRepository(database_path)
    setup.save_graph_relation_review(
        graph_scope=SCOPE,
        edge_uuid=EDGE_UUID,
        status='supported',
        reviewer='reviewer-1',
        note='baseline review on merge source edge',
        evidence_sha256=RAW_EVIDENCE_SHA256,
    )
    merge_repository = BusinessRepository(database_path)
    target_repository = BusinessRepository(database_path)
    try:
        barrier = threading.Barrier(2)

        def save_target_correction() -> tuple[Any, ...]:
            barrier.wait(timeout=15)
            try:
                result = _save(
                    target_repository,
                    edge_uuid='edge-target',
                    target_uuid=THIRD_NODE,
                    reason='concurrent target correction',
                )
                return ('ok', result)
            except BaseException as error:  # pragma: no cover - defensive assertion path
                return ('error', error)

        def save_guarded_merge() -> tuple[Any, ...]:
            barrier.wait(timeout=15)
            try:
                result = _save(
                    merge_repository,
                    target_edge_uuid='edge-target',
                    expected_target_revision=0,
                    reason='guarded concurrent merge',
                )
                return ('ok', result)
            except CorrectionConflict as error:
                return ('conflict', error)
            except BaseException as error:  # pragma: no cover - defensive assertion path
                return ('error', error)

        with ThreadPoolExecutor(max_workers=2) as executor:
            target_future = executor.submit(save_target_correction)
            merge_future = executor.submit(save_guarded_merge)
            target_outcome = target_future.result(timeout=30)
            merge_outcome = merge_future.result(timeout=30)

        assert target_outcome[0] == 'ok'
        assert target_outcome[1].revision == 1
        assert merge_outcome[0] in {'ok', 'conflict'}
        assert len(get_correction_history(merge_repository, SCOPE, 'edge-target')) == 1
        main_history = get_correction_history(merge_repository, SCOPE, EDGE_UUID)
        main_correction_events = _audit_events(
            merge_repository, 'graph_relation_endpoint_corrected'
        )
        if merge_outcome[0] == 'ok':
            assert len(main_history) == 1
            assert main_history[0].revision == 1
            assert merge_repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}
            assert len(main_correction_events) == 2
            assert merge_outcome[1].revision == 1
        else:
            assert main_history == []
            assert (
                merge_repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID]['note']
                == 'baseline review on merge source edge'
            )
            assert len(main_correction_events) == 1
    finally:
        setup.close()
        merge_repository.close()
        target_repository.close()


def test_endpoint_provenance_tracks_both_sides_across_revisions(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        edge_uuid = 'edge-provenance'
        first = _save(
            repository,
            edge_uuid=edge_uuid,
            merge_document_ids=('doc-2', 'doc-1', 'doc-2'),
            merge_alias_uuid='alias-source',
        )
        assert first.source_document_ids == ('doc-2', 'doc-1')
        assert first.target_document_ids == ()
        assert first.source_alias_uuid == 'alias-source'
        assert first.target_alias_uuid is None
        assert correction_document_ids(first) == ('doc-2', 'doc-1')

        provenance_rows = repository._connection.execute(
            'SELECT revision, side, document_ids_json, alias_uuid '
            'FROM graph_relation_endpoint_provenance '
            'WHERE graph_scope = ? AND edge_uuid = ? ORDER BY revision, side',
            (SCOPE, edge_uuid),
        ).fetchall()
        assert [tuple(row) for row in provenance_rows] == [
            (1, 'source', '["doc-2", "doc-1"]', 'alias-source'),
            (1, 'target', '[]', None),
        ]
        with pytest.raises(sqlite3.IntegrityError):
            repository._connection.execute(
                'UPDATE graph_relation_endpoint_provenance SET alias_uuid = ?',
                ('changed',),
            )
        with pytest.raises(sqlite3.IntegrityError):
            repository._connection.execute('DELETE FROM graph_relation_endpoint_provenance')

        second = _save(
            repository,
            edge_uuid=edge_uuid,
            expected_revision=1,
            endpoint='target',
            target_uuid=THIRD_NODE,
            merge_document_ids=('doc-c', 'doc-1', 'doc-c'),
            merge_alias_uuid='alias-target',
            reason='merge other endpoint',
        )
        assert second.source_document_ids == ('doc-2', 'doc-1')
        assert second.target_document_ids == ('doc-c', 'doc-1')
        assert second.source_alias_uuid == 'alias-source'
        assert second.target_alias_uuid == 'alias-target'
        assert correction_document_ids(second) == ('doc-2', 'doc-1', 'doc-c')

        third = _save(
            repository,
            edge_uuid=edge_uuid,
            expected_revision=2,
            action='split',
            endpoint='source',
            target_uuid=None,
            reason='split source endpoint',
        )
        assert third.source_document_ids == ()
        assert third.target_document_ids == ('doc-c', 'doc-1')
        assert third.source_alias_uuid == SOURCE
        assert third.target_alias_uuid == 'alias-target'

        fourth = _save(
            repository,
            edge_uuid=edge_uuid,
            expected_revision=3,
            action='restore',
            endpoint='target',
            target_uuid=None,
            reason='restore only target endpoint',
        )
        assert fourth.source_document_ids == ()
        assert fourth.source_alias_uuid == SOURCE
        assert fourth.target_document_ids == ()
        assert fourth.target_alias_uuid is None

        fifth = _save(
            repository,
            edge_uuid=edge_uuid,
            expected_revision=4,
            action='split',
            endpoint='target',
            target_uuid=None,
            reason='split target endpoint',
        )
        assert fifth.source_alias_uuid == SOURCE
        assert fifth.target_alias_uuid == TARGET
        assert fifth.source_document_ids == ()
        assert fifth.target_document_ids == ()

        sixth = _save(
            repository,
            edge_uuid=edge_uuid,
            expected_revision=5,
            action='restore',
            endpoint='source',
            target_uuid=None,
            reason='restore only source endpoint',
        )
        assert sixth.source_alias_uuid is None
        assert sixth.target_alias_uuid == TARGET
        assert sixth.source_document_ids == ()
        assert sixth.target_document_ids == ()

        history = get_correction_history(repository, SCOPE, edge_uuid)
        assert history == [sixth, fifth, fourth, third, second, first]
        assert [item.source_alias_uuid for item in history] == [
            None,
            SOURCE,
            SOURCE,
            SOURCE,
            'alias-source',
            'alias-source',
        ]
        assert [item.target_alias_uuid for item in history] == [
            TARGET,
            TARGET,
            None,
            'alias-target',
            'alias-target',
            None,
        ]
        assert [item.source_document_ids for item in history] == [
            (),
            (),
            (),
            (),
            ('doc-2', 'doc-1'),
            ('doc-2', 'doc-1'),
        ]
        assert [item.target_document_ids for item in history] == [
            (),
            (),
            (),
            ('doc-c', 'doc-1'),
            ('doc-c', 'doc-1'),
            (),
        ]
        assert get_corrections(repository, SCOPE, [edge_uuid]) == {edge_uuid: sixth}
    finally:
        repository.close()


def test_stale_restore_clears_both_endpoint_provenance(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        first = _save(
            repository,
            merge_document_ids=('doc-a',),
            merge_alias_uuid='alias-a',
        )
        assert first.source_document_ids == ('doc-a',)
        second = _save(
            repository,
            expected_revision=1,
            endpoint='target',
            target_uuid=THIRD_NODE,
            merge_document_ids=('doc-b',),
            merge_alias_uuid='alias-b',
            reason='merge target endpoint',
        )
        assert second.target_document_ids == ('doc-b',)

        restored = _save(
            repository,
            expected_revision=2,
            raw_evidence_sha256=CHANGED_RAW_EVIDENCE_SHA256,
            action='restore',
            endpoint='source',
            target_uuid=None,
            reason='stale restore must reset both endpoints',
        )
        assert restored.source_document_ids == ()
        assert restored.target_document_ids == ()
        assert restored.source_alias_uuid is None
        assert restored.target_alias_uuid is None
        assert correction_document_ids(restored) == ()
        assert (restored.source_node_uuid, restored.target_node_uuid) == (SOURCE, TARGET)
    finally:
        repository.close()


def test_merge_provenance_validation_target_guard_and_rollback(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        invalid_overrides: list[dict[str, Any]] = [
            {'action': 'split', 'target_uuid': None, 'merge_document_ids': ('doc-a',)},
            {'action': 'restore', 'target_uuid': None, 'merge_document_ids': ('doc-a',)},
            {'action': 'split', 'target_uuid': None, 'merge_alias_uuid': 'alias-a'},
            {'action': 'restore', 'target_uuid': None, 'merge_alias_uuid': 'alias-a'},
            {'merge_document_ids': ['doc-a']},
            {'merge_document_ids': None},
            {'merge_document_ids': 'doc-a'},
            {'merge_document_ids': (123,)},
            {'merge_document_ids': ('',)},
            {'merge_document_ids': ('doc a',)},
            {'merge_document_ids': (None,)},
            {'merge_alias_uuid': ''},
            {'merge_alias_uuid': '   '},
            {'merge_alias_uuid': 'alias a'},
            {'merge_alias_uuid': 123},
        ]
        for overrides in invalid_overrides:
            with pytest.raises(ValueError):
                _save(repository, edge_uuid='edge-invalid-prov', **overrides)
        assert get_correction_history(repository, SCOPE, 'edge-invalid-prov') == []
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance'
            ).fetchone()[0]
            == 0
        )
        assert len(_audit_events(repository)) == 0

        target = _save(
            repository,
            edge_uuid='edge-target-prov',
            target_uuid=THIRD_NODE,
            reason='target relation correction',
        )
        assert target.revision == 1
        events_before = len(_audit_events(repository))
        with pytest.raises(CorrectionConflict):
            _save(
                repository,
                edge_uuid='edge-main-prov',
                target_edge_uuid='edge-target-prov',
                expected_target_revision=0,
                merge_document_ids=('doc-target',),
                merge_alias_uuid='alias-target',
            )
        assert get_correction_history(repository, SCOPE, 'edge-main-prov') == []
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance WHERE edge_uuid = ?',
                ('edge-main-prov',),
            ).fetchone()[0]
            == 0
        )
        assert len(_audit_events(repository)) == events_before

        guarded = _save(
            repository,
            edge_uuid='edge-main-prov',
            target_edge_uuid='edge-target-prov',
            expected_target_revision=1,
            merge_document_ids=('doc-target',),
            merge_alias_uuid='alias-target',
        )
        assert guarded.source_document_ids == ('doc-target',)
        assert guarded.source_alias_uuid == 'alias-target'
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance WHERE edge_uuid = ?',
                ('edge-main-prov',),
            ).fetchone()[0]
            == 2
        )

        repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid='edge-rollback-prov',
            status='supported',
            reviewer='reviewer-1',
            note='review survives rollback',
            evidence_sha256=RAW_EVIDENCE_SHA256,
        )
        events_before = len(_audit_events(repository))
        repository._connection.execute(
            """
            CREATE TRIGGER reject_provenance_insert
            BEFORE INSERT ON graph_relation_endpoint_provenance
            WHEN NEW.edge_uuid = 'edge-rollback-prov'
            BEGIN
                SELECT RAISE(ABORT, 'injected provenance failure');
            END
            """
        )
        with pytest.raises(sqlite3.IntegrityError, match='injected provenance failure'):
            _save(
                repository,
                edge_uuid='edge-rollback-prov',
                merge_document_ids=('doc-rollback',),
                merge_alias_uuid='alias-rollback',
            )
        assert repository._connection.in_transaction is False
        assert get_correction_history(repository, SCOPE, 'edge-rollback-prov') == []
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance WHERE edge_uuid = ?',
                ('edge-rollback-prov',),
            ).fetchone()[0]
            == 0
        )
        assert (
            repository.get_graph_relation_reviews(SCOPE, ['edge-rollback-prov'])[
                'edge-rollback-prov'
            ]['status']
            == 'supported'
        )
        assert len(_audit_events(repository)) == events_before
        repository._connection.execute('DROP TRIGGER reject_provenance_insert')

        repository._connection.execute(
            """
            CREATE TRIGGER reject_provenance_audit
            BEFORE INSERT ON audit_events
            WHEN NEW.action = 'graph_relation_endpoint_corrected'
            BEGIN
                SELECT RAISE(ABORT, 'injected provenance audit failure');
            END
            """
        )
        with pytest.raises(sqlite3.IntegrityError, match='injected provenance audit failure'):
            _save(
                repository,
                edge_uuid='edge-rollback-prov',
                merge_document_ids=('doc-rollback',),
                merge_alias_uuid='alias-rollback',
            )
        assert repository._connection.in_transaction is False
        assert get_correction_history(repository, SCOPE, 'edge-rollback-prov') == []
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM graph_relation_endpoint_provenance WHERE edge_uuid = ?',
                ('edge-rollback-prov',),
            ).fetchone()[0]
            == 0
        )
        assert len(_audit_events(repository)) == events_before
    finally:
        repository.close()


def test_get_corrections_batch_loads_provenance_once_and_persists_restart(tmp_path) -> None:
    database_path = str(tmp_path / 'business-batch-provenance.db')
    repository = BusinessRepository(database_path)
    try:
        edge_ids = [f'edge-prov-batch-{index}' for index in range(12)]
        for index, edge_uuid in enumerate(edge_ids):
            _save(
                repository,
                edge_uuid=edge_uuid,
                target_uuid=OTHER_NODE,
                merge_document_ids=(f'doc-{index}', 'shared-doc'),
                merge_alias_uuid=f'alias-{index}',
            )
        statements: list[str] = []
        repository._connection.set_trace_callback(statements.append)
        try:
            loaded = get_corrections(repository, SCOPE, edge_ids)
        finally:
            repository._connection.set_trace_callback(None)
        assert set(loaded) == set(edge_ids)
        assert (
            sum('graph_relation_endpoint_provenance' in statement for statement in statements) == 1
        )
        for index, edge_uuid in enumerate(edge_ids):
            correction = loaded[edge_uuid]
            assert correction.source_document_ids == (f'doc-{index}', 'shared-doc')
            assert correction.target_document_ids == ()
            assert correction.source_alias_uuid == f'alias-{index}'
            assert correction.target_alias_uuid is None
    finally:
        repository.close()

    reopened = BusinessRepository(database_path)
    try:
        loaded_again = get_corrections(reopened, SCOPE, ['edge-prov-batch-0'])
        correction = loaded_again['edge-prov-batch-0']
        assert correction.source_document_ids == ('doc-0', 'shared-doc')
        assert correction.source_alias_uuid == 'alias-0'
        assert correction_document_ids(correction) == ('doc-0', 'shared-doc')
        history = get_correction_history(reopened, SCOPE, 'edge-prov-batch-0')
        assert history == [correction]
    finally:
        reopened.close()


def test_legacy_corrections_without_provenance_rows_load_and_extend(tmp_path) -> None:
    database_path = str(tmp_path / 'legacy-business.db')
    repository = BusinessRepository(database_path)
    try:
        legacy_split = _save(
            repository,
            edge_uuid='edge-legacy',
            action='split',
            endpoint='source',
            target_uuid=None,
            reason='legacy split row',
        )
    finally:
        repository.close()

    raw_connection = sqlite3.connect(database_path)
    try:
        raw_connection.execute(
            'DROP TRIGGER IF EXISTS immutable_graph_relation_endpoint_provenance_update'
        )
        raw_connection.execute(
            'DROP TRIGGER IF EXISTS immutable_graph_relation_endpoint_provenance_delete'
        )
        raw_connection.execute('DROP TABLE graph_relation_endpoint_provenance')
        raw_connection.commit()
    finally:
        raw_connection.close()

    reopened = BusinessRepository(database_path)
    try:
        table_names = {
            row['name']
            for row in reopened._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert 'graph_relation_endpoint_provenance' in table_names

        loaded = get_corrections(reopened, SCOPE, ['edge-legacy'])['edge-legacy']
        assert loaded.source_document_ids == ()
        assert loaded.target_document_ids == ()
        assert loaded.source_alias_uuid == SOURCE
        assert loaded.target_alias_uuid is None
        assert loaded.model_dump(exclude_none=False) == legacy_split.model_dump(exclude_none=False)
        history = get_correction_history(reopened, SCOPE, 'edge-legacy')
        assert history == [loaded]

        extended = _save(
            reopened,
            edge_uuid='edge-legacy',
            expected_revision=1,
            action='split',
            endpoint='target',
            target_uuid=None,
            reason='extend legacy correction',
        )
        assert extended.source_document_ids == ()
        assert extended.source_alias_uuid == SOURCE
        assert extended.target_document_ids == ()
        assert extended.target_alias_uuid == TARGET
        assert get_correction_history(reopened, SCOPE, 'edge-legacy') == [
            extended,
            loaded,
        ]
    finally:
        reopened.close()

    restarted = BusinessRepository(database_path)
    try:
        restarted_latest = get_corrections(restarted, SCOPE, ['edge-legacy'])['edge-legacy']
        assert restarted_latest.source_alias_uuid == SOURCE
        assert restarted_latest.target_alias_uuid == TARGET
    finally:
        restarted.close()


def test_corrupt_provenance_rows_are_rejected(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:

        def assert_rejected(edge_uuid: str) -> None:
            with pytest.raises(ValueError):
                get_corrections(repository, SCOPE, [edge_uuid])
            with pytest.raises(ValueError):
                get_correction_history(repository, SCOPE, edge_uuid)

        _save(
            repository,
            edge_uuid='edge-corrupt-json',
            merge_document_ids=('doc-a',),
            merge_alias_uuid='alias-a',
        )
        _save(repository, edge_uuid='edge-corrupt-list')
        _save(repository, edge_uuid='edge-corrupt-duplicate')
        _save(repository, edge_uuid='edge-corrupt-identifier')
        _save(repository, edge_uuid='edge-corrupt-alias')
        _save(repository, edge_uuid='edge-corrupt-partial')

        repository._connection.execute(
            'DROP TRIGGER immutable_graph_relation_endpoint_provenance_update'
        )
        repository._connection.execute(
            'DROP TRIGGER immutable_graph_relation_endpoint_provenance_delete'
        )

        repository._connection.execute(
            'UPDATE graph_relation_endpoint_provenance SET document_ids_json = ? '
            "WHERE edge_uuid = ? AND side = 'source'",
            ('not json', 'edge-corrupt-json'),
        )
        assert_rejected('edge-corrupt-json')
        with pytest.raises(ValueError):
            _save(
                repository,
                edge_uuid='edge-corrupt-json',
                expected_revision=1,
                endpoint='target',
                target_uuid=THIRD_NODE,
            )

        repository._connection.execute(
            'UPDATE graph_relation_endpoint_provenance SET document_ids_json = ? '
            "WHERE edge_uuid = ? AND side = 'source'",
            ('{"document_ids": ["doc-a"]}', 'edge-corrupt-list'),
        )
        assert_rejected('edge-corrupt-list')

        repository._connection.execute(
            'UPDATE graph_relation_endpoint_provenance SET document_ids_json = ? '
            "WHERE edge_uuid = ? AND side = 'source'",
            ('["doc-a", "doc-a"]', 'edge-corrupt-duplicate'),
        )
        assert_rejected('edge-corrupt-duplicate')

        repository._connection.execute(
            'UPDATE graph_relation_endpoint_provenance SET document_ids_json = ? '
            "WHERE edge_uuid = ? AND side = 'source'",
            ('["bad doc"]', 'edge-corrupt-identifier'),
        )
        assert_rejected('edge-corrupt-identifier')

        repository._connection.execute(
            'UPDATE graph_relation_endpoint_provenance SET alias_uuid = ? '
            "WHERE edge_uuid = ? AND side = 'source'",
            ('bad alias', 'edge-corrupt-alias'),
        )
        assert_rejected('edge-corrupt-alias')

        repository._connection.execute(
            'DELETE FROM graph_relation_endpoint_provenance '
            "WHERE edge_uuid = ? AND side = 'target'",
            ('edge-corrupt-partial',),
        )
        assert_rejected('edge-corrupt-partial')
    finally:
        repository.close()


def test_legacy_review_table_defaults_missing_correction_revision(tmp_path) -> None:
    database_path = tmp_path / 'legacy-reviews.db'
    connection = sqlite3.connect(database_path)
    try:
        connection.executescript(
            """
            CREATE TABLE schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );
            CREATE TABLE graph_relation_reviews (
                graph_scope TEXT NOT NULL,
                edge_uuid TEXT NOT NULL,
                status TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                note TEXT NOT NULL,
                evidence_sha256 TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (graph_scope, edge_uuid)
            );
            CREATE TABLE graph_relation_endpoint_corrections (
                graph_scope TEXT NOT NULL,
                edge_uuid TEXT NOT NULL,
                revision INTEGER NOT NULL CHECK (revision >= 1),
                action TEXT NOT NULL CHECK (action IN ('merge', 'split', 'restore')),
                endpoint TEXT NOT NULL CHECK (endpoint IN ('source', 'target')),
                original_source_node_uuid TEXT NOT NULL,
                original_target_node_uuid TEXT NOT NULL,
                source_node_uuid TEXT NOT NULL,
                target_node_uuid TEXT NOT NULL,
                raw_evidence_sha256 TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (graph_scope, edge_uuid, revision)
            );
            """
        )
        connection.execute(
            'INSERT INTO graph_relation_reviews VALUES (?, ?, ?, ?, ?, ?, ?)',
            (
                SCOPE,
                'edge-legacy-review',
                'supported',
                'legacy-reviewer',
                'legacy note',
                RAW_EVIDENCE_SHA256,
                '2026-01-01T00:00:00+00:00',
            ),
        )
        connection.execute(
            'INSERT INTO graph_relation_reviews VALUES (?, ?, ?, ?, ?, ?, ?)',
            (
                SCOPE,
                'edge-legacy-review-zero',
                'supported',
                'legacy-reviewer',
                'uncorrected legacy note',
                RAW_EVIDENCE_SHA256,
                '2026-01-01T00:00:00+00:00',
            ),
        )
        for revision in (1, 2):
            connection.execute(
                'INSERT INTO graph_relation_endpoint_corrections VALUES '
                '(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    SCOPE,
                    'edge-legacy-review',
                    revision,
                    'split' if revision == 1 else 'restore',
                    'source',
                    SOURCE,
                    TARGET,
                    OTHER_NODE if revision == 1 else SOURCE,
                    TARGET,
                    RAW_EVIDENCE_SHA256,
                    'legacy-admin',
                    f'revision {revision}',
                    f'2026-01-0{revision + 1}T00:00:00+00:00',
                ),
            )
        connection.commit()
    finally:
        connection.close()

    repository = BusinessRepository(str(database_path))
    try:
        columns = {
            row['name']
            for row in repository._connection.execute('PRAGMA table_info(graph_relation_reviews)')
        }
        assert 'correction_revision' in columns
        reviews = repository.get_graph_relation_reviews(
            SCOPE, ['edge-legacy-review', 'edge-legacy-review-zero']
        )
        assert reviews['edge-legacy-review']['correction_revision'] == 0
        assert reviews['edge-legacy-review-zero']['correction_revision'] == 0
        with pytest.raises(CorrectionConflict):
            repository.save_graph_relation_review(
                graph_scope=SCOPE,
                edge_uuid='edge-legacy-review',
                status='supported',
                reviewer='stale-reviewer',
                note='legacy review cannot claim current revision',
                evidence_sha256=RAW_EVIDENCE_SHA256,
                expected_correction_revision=1,
            )
        updated = repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid='edge-legacy-review',
            status='partially_supported',
            reviewer='new-reviewer',
            note='migrated review updated',
            evidence_sha256=RAW_EVIDENCE_SHA256,
            expected_correction_revision=2,
        )
        assert updated['correction_revision'] == 2
    finally:
        repository.close()


def test_review_history_keeps_correction_revision_after_round_trip(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        baseline = repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-1',
            note='review at original revision',
            evidence_sha256=RAW_EVIDENCE_SHA256,
            expected_correction_revision=0,
        )
        assert baseline['correction_revision'] == 0
        _save(repository, action='split', target_uuid=None)
        restored = _save(
            repository,
            expected_revision=1,
            action='restore',
            target_uuid=None,
            reason='restore original endpoints',
        )
        assert restored.raw_evidence_sha256 == RAW_EVIDENCE_SHA256
        assert (restored.source_node_uuid, restored.target_node_uuid) == (SOURCE, TARGET)
        assert repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID]) == {}

        current = repository.save_graph_relation_review(
            graph_scope=SCOPE,
            edge_uuid=EDGE_UUID,
            status='supported',
            reviewer='reviewer-2',
            note='review after restore',
            evidence_sha256=RAW_EVIDENCE_SHA256,
            expected_correction_revision=2,
        )
        assert current['correction_revision'] == 2
        history = repository.get_graph_relation_review_history(SCOPE, [EDGE_UUID])[EDGE_UUID]
        assert [(item['note'], item['correction_revision']) for item in history] == [
            ('review after restore', 2),
            ('review at original revision', 0),
        ]
        assert (
            repository.get_graph_relation_reviews(SCOPE, [EDGE_UUID])[EDGE_UUID][
                'correction_revision'
            ]
            == 2
        )
    finally:
        repository.close()
