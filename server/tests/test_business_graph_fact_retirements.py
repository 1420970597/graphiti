from __future__ import annotations

import json
import sqlite3

import pytest
from pydantic import ValidationError

from graph_service.business.graph_fact_retirements import (
    FACT_RETIREMENT_RECORD_VERSION,
    GRAPH_FACT_RETIREMENT_AUDIT_ACTION,
    GraphFactRetirementConflict,
    GraphFactRetirementRecord,
    get_fact_retirement_history,
    get_fact_retirements,
    get_latest_fact_retirement,
    is_fact_retired,
    save_fact_retirement,
)
from graph_service.business.repository import BusinessRepository

SCOPE = 'public-books-graph'
OTHER_SCOPE = 'restricted-graph'
EPISODE_UUID = 'episode-1'
RELATION_UUID = 'edge-1'
REPLACEMENT_UUID = 'edge-2'


def _save(repository: BusinessRepository, **overrides):
    values = {
        'graph_scope': SCOPE,
        'fact_kind': 'relation',
        'fact_uuid': RELATION_UUID,
        'expected_revision': 0,
        'action': 'retire',
        'actor': 'graph-admin',
        'reason': 'retire outdated relation',
    }
    values.update(overrides)
    return save_fact_retirement(repository, **values)


def test_fact_retirement_versions_append_only_history_and_audit(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        assert get_latest_fact_retirement(repository, SCOPE, 'relation', RELATION_UUID) is None
        assert get_fact_retirement_history(repository, SCOPE, 'relation', RELATION_UUID) == []
        assert get_fact_retirements(
            repository, SCOPE, [('relation', RELATION_UUID), ('episode', EPISODE_UUID)]
        ) == {}

        retired = _save(repository)
        assert retired.version == FACT_RETIREMENT_RECORD_VERSION
        assert retired.revision == 1
        assert retired.lifecycle_status == 'retired'
        assert retired.replacement_fact_kind is None
        assert retired.replacement_fact_uuid is None
        assert is_fact_retired(retired) is True
        assert is_fact_retired(None) is False

        audits = repository._connection.execute(
            'SELECT * FROM audit_events WHERE action = ?',
            (GRAPH_FACT_RETIREMENT_AUDIT_ACTION,),
        ).fetchall()
        assert len(audits) == 1
        details = json.loads(audits[0]['details_json'])
        assert details == {
            'graph_scope': SCOPE,
            'fact_kind': 'relation',
            'fact_uuid': RELATION_UUID,
            'previous_revision': 0,
            'revision': 1,
            'action': 'retire',
            'lifecycle_status': 'retired',
            'replacement_fact_kind': None,
            'replacement_fact_uuid': None,
            'reason': 'retire outdated relation',
        }

        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            repository._connection.execute(
                'UPDATE graph_fact_retirements SET reason = ? WHERE fact_uuid = ?',
                ('tampered', RELATION_UUID),
            )
        with pytest.raises(sqlite3.IntegrityError, match='append-only'):
            repository._connection.execute('DELETE FROM graph_fact_retirements')
        repository._connection.rollback()

        with pytest.raises(GraphFactRetirementConflict, match='already retired'):
            _save(repository, expected_revision=1, action='retire')
        with pytest.raises(GraphFactRetirementConflict, match='expected 0'):
            _save(repository, expected_revision=0, action='restore')

        restored = _save(
            repository,
            expected_revision=1,
            action='restore',
            reason='restore relation after review',
        )
        assert restored.revision == 2
        assert restored.lifecycle_status == 'active'
        assert is_fact_retired(restored) is False

        superseded = _save(
            repository,
            expected_revision=2,
            action='supersede',
            replacement_fact_kind='relation',
            replacement_fact_uuid=REPLACEMENT_UUID,
            reason='replace with corrected relation',
        )
        assert superseded.revision == 3
        assert superseded.lifecycle_status == 'superseded'
        assert superseded.replacement_fact_kind == 'relation'
        assert superseded.replacement_fact_uuid == REPLACEMENT_UUID
        assert is_fact_retired(superseded) is True

        history = get_fact_retirement_history(repository, SCOPE, 'relation', RELATION_UUID)
        assert [item.revision for item in history] == [3, 2, 1]
        assert history == [superseded, restored, retired]
    finally:
        repository.close()


def test_fact_retirement_scope_isolation_and_batch_reads(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        first = _save(repository)
        second = _save(repository, graph_scope=OTHER_SCOPE)
        episode = _save(
            repository,
            fact_kind='episode',
            fact_uuid=EPISODE_UUID,
            reason='retire episode',
        )
        assert first.graph_scope == SCOPE
        assert second.graph_scope == OTHER_SCOPE
        assert get_fact_retirement_history(repository, SCOPE, 'relation', RELATION_UUID) == [
            first
        ]
        assert get_fact_retirement_history(
            repository, OTHER_SCOPE, 'relation', RELATION_UUID
        ) == [second]
        batch = get_fact_retirements(
            repository,
            SCOPE,
            [
                ('relation', RELATION_UUID),
                ('episode', EPISODE_UUID),
                ('relation', RELATION_UUID),
            ],
        )
        assert batch == {
            ('relation', RELATION_UUID): first,
            ('episode', EPISODE_UUID): episode,
        }
    finally:
        repository.close()


def test_fact_retirement_rejects_invalid_transitions_and_replacement(tmp_path) -> None:
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    try:
        with pytest.raises(ValidationError):
            GraphFactRetirementRecord(
                graph_scope=SCOPE,
                fact_kind='relation',
                fact_uuid=RELATION_UUID,
                revision=1,
                action='supersede',
                actor='graph-admin',
                reason='missing replacement',
                created_at='2026-01-01T00:00:00+00:00',
            )
        with pytest.raises(ValueError, match='replacement fact must differ'):
            _save(
                repository,
                action='supersede',
                replacement_fact_kind='relation',
                replacement_fact_uuid=RELATION_UUID,
            )
        with pytest.raises(ValueError, match='replacement fact kind'):
            _save(
                repository,
                action='supersede',
                replacement_fact_kind='episode',
                replacement_fact_uuid=REPLACEMENT_UUID,
            )
        with pytest.raises(ValueError, match='only allowed for supersede'):
            _save(repository, action='retire', replacement_fact_kind='relation',
                  replacement_fact_uuid=REPLACEMENT_UUID)
        with pytest.raises(GraphFactRetirementConflict, match='not retired'):
            _save(repository, action='restore')

        _save(
            repository,
            fact_uuid=REPLACEMENT_UUID,
            expected_revision=0,
            action='retire',
            reason='retire replacement fact',
        )
        with pytest.raises(GraphFactRetirementConflict, match='replacement graph fact'):
            _save(
                repository,
                action='supersede',
                replacement_fact_kind='relation',
                replacement_fact_uuid=REPLACEMENT_UUID,
            )
        _save(repository)
        restored = _save(repository, expected_revision=1, action='restore')
        assert restored.lifecycle_status == 'active'
        assert is_fact_retired(restored) is False
    finally:
        repository.close()
