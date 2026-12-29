from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from business_core.data_models import (
    COMPLETION_SCHEMA_VERSION,
    CORPUS_SCHEMA_VERSION,
    DATASET_JOB_SCHEMA_VERSION,
    PREFERENCE_PAIR_SCHEMA_VERSION,
    QUESTION_SCHEMA_VERSION,
    Completion,
    Corpus,
    DatasetJob,
    PreferencePair,
    PreferenceSource,
    Question,
)
from business_core.datasets import DPO_PREFERENCE_SOURCE, DatasetStatus, Rubric
from business_core.documents import EvidenceRef
from pydantic import ValidationError

from graph_service.business.data_model_contracts import (
    DATA_MODEL_CONTRACTS,
    migrate_completion_payload,
    migrate_dataset_job_payload,
    migrate_legacy_model_payload,
    migrate_preference_pair_payload,
    migrate_question_payload,
)
from graph_service.business.models import (
    DatasetTask,
    ScenarioInstance,
    ScenarioSnapshot,
    ScenarioTemplate,
    ScenarioTemplateCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository


def _legacy_sample_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        'sample_id': 'sample-1',
        'task_id': 'task-1',
        'scenario_id': 'scenario-1',
        'scenario_version': '3',
        'question': '依据图谱证据说明关联事实。',
        'think': '检查关系及其来源。',
        'answer': '来源记录支持该关联。',
        'instruction': '按模板回答。',
        'scenario_context': '仅模拟态势。',
        'evidence': [
            EvidenceRef(
                kind='document_chunk',
                source_id='book:chunk:0',
                document_id='book',
                page_start=1,
                page_end=1,
            ).model_dump(mode='json')
        ],
        'status': DatasetStatus.APPROVED.value,
        'provenance': {
            'graph_version': 'graph-4',
            'scenario_snapshot_id': 'scenario-1:3',
            'model_id': 'teacher-model',
            'prompt_version': 'prompt-2',
            'generator_version': 'generator-1',
            'schema_version': 'sample.v1',
            'generation_stages': {
                'question': {
                    'model_id': 'question-model',
                    'prompt_version': 'question.v1',
                    'parameters': {'temperature': 0.2},
                },
                'think': {
                    'model_id': 'think-model',
                    'prompt_version': 'think.v2.sha256',
                    'parameters': {'temperature': 0.1},
                },
                'answer': {
                    'model_id': 'answer-model',
                    'prompt_version': 'answer.v3.sha256',
                    'parameters': {'temperature': 0.3},
                },
            },
        },
        'metadata': {
            'graph_scope': 'graph-a',
            'decision_chain_id': 'chain-1',
            'decision_chain_version': 2,
            'scenario_chain_pair_id': 'pair-1',
        },
    }
    payload.update(overrides)
    return payload


def _dpo_sample_payload() -> dict[str, object]:
    payload = _legacy_sample_payload(
        chosen='candidate A',
        rejected='candidate B',
        rubric=Rubric(
            version='rubric-v1',
            dimensions={'quality': 'Answer quality'},
            weights={'quality': 1.0},
        ).model_dump(mode='json'),
        completions=[
            {
                'completion_id': 'completion-a',
                'answer': 'candidate A',
                'reward': {
                    'total': 0.9,
                    'dimensions': {'quality': 0.9},
                    'reward_model_version': 'teacher-v2',
                },
            },
            {
                'completion_id': 'completion-b',
                'answer': 'candidate B',
                'reward': {
                    'total': 0.3,
                    'dimensions': {'quality': 0.3},
                    'reward_model_version': 'teacher-v2',
                },
            },
        ],
    )
    payload['metadata'] = {
        'graph_scope': 'graph-a',
        'preference_source': DPO_PREFERENCE_SOURCE,
        'chosen_completion_id': 'completion-a',
        'rejected_completion_id': 'completion-b',
        'preference_reviewer': 'reviewer-1',
        'preference_decided_at': '2026-01-01T00:00:00+00:00',
        'preference_reason': 'Chosen answer is better supported by evidence.',
    }
    return payload


def test_contract_registry_covers_all_base_data_models() -> None:
    contracts = {contract.name: contract for contract in DATA_MODEL_CONTRACTS}
    assert set(contracts) == {
        'Corpus',
        'Document',
        'DocumentChunk',
        'EvidenceRef',
        'ScenarioTemplate',
        'ScenarioInstance',
        'ScenarioSnapshot',
        'DatasetJob',
        'Question',
        'Completion',
        'Rubric',
        'Reward',
        'PreferencePair',
        'DatasetExport',
    }
    assert contracts['Corpus'].schema_version == CORPUS_SCHEMA_VERSION
    assert contracts['DatasetJob'].schema_version == DATASET_JOB_SCHEMA_VERSION
    assert contracts['Question'].schema_version == QUESTION_SCHEMA_VERSION
    assert contracts['Completion'].schema_version == COMPLETION_SCHEMA_VERSION
    assert contracts['PreferencePair'].schema_version == PREFERENCE_PAIR_SCHEMA_VERSION
    for contract in contracts.values():
        assert contract.model
        assert contract.storage
        assert contract.versioning
        assert contract.immutability


def test_legacy_sample_payload_projects_to_versioned_question_and_completion() -> None:
    payload = _legacy_sample_payload()

    question = migrate_question_payload(payload)
    completion = migrate_completion_payload(payload)

    assert isinstance(question, Question)
    assert question.schema_version == QUESTION_SCHEMA_VERSION
    assert question.question_id == 'sample-1'
    assert question.scenario_snapshot_version == 3
    assert question.decision_chain_id == 'chain-1'
    assert question.decision_chain_version == 2
    assert question.scenario_chain_pair_id == 'pair-1'
    assert question.evidence[0].kind == 'document_chunk'
    assert question.status is DatasetStatus.APPROVED

    assert isinstance(completion, Completion)
    assert completion.schema_version == COMPLETION_SCHEMA_VERSION
    assert completion.completion_id == 'sample-1'
    assert completion.answer == '来源记录支持该关联。'
    assert completion.think == '检查关系及其来源。'
    assert completion.status is DatasetStatus.APPROVED
    assert completion.provenance['model_id'] == 'teacher-model'

    with pytest.raises(ValidationError):
        completion.answer = 'changed'
    with pytest.raises(ValidationError):
        question.question = 'changed'


def test_dpo_sample_payload_projects_to_preference_pair_with_provenance() -> None:
    pair = migrate_preference_pair_payload(_dpo_sample_payload())

    assert isinstance(pair, PreferencePair)
    assert pair.schema_version == PREFERENCE_PAIR_SCHEMA_VERSION
    assert pair.preference_pair_id == 'sample-1:preference'
    assert pair.sample_id == 'sample-1'
    assert pair.prompt_id == 'sample-1'
    assert pair.chosen == 'candidate A'
    assert pair.rejected == 'candidate B'
    assert pair.chosen_completion_id == 'completion-a'
    assert pair.rejected_completion_id == 'completion-b'
    assert pair.preference_source is PreferenceSource.TEACHER_SCORED_CANDIDATES_HUMAN_SELECTED
    assert pair.reviewer == 'reviewer-1'
    assert pair.reason == 'Chosen answer is better supported by evidence.'
    assert pair.teacher_model_version == 'teacher-v2'
    assert pair.review_status is DatasetStatus.APPROVED

    missing_provenance = _dpo_sample_payload()
    missing_provenance['metadata'] = {'graph_scope': 'graph-a'}
    with pytest.raises(ValueError, match='preference_source'):
        migrate_preference_pair_payload(missing_provenance)

    missing_choice = _legacy_sample_payload()
    with pytest.raises(ValueError, match='chosen and rejected'):
        migrate_preference_pair_payload(missing_choice)


def test_dataset_job_migration_preserves_legacy_task_fields_and_adds_contract_version() -> None:
    task_id = uuid4()
    scenario_id = uuid4()
    legacy_payload = {
        'task_id': str(task_id),
        'task_type': 'dataset_generation',
        'scenario_id': str(scenario_id),
        'scenario_snapshot_version': 2,
        'graph_scope': 'graph-a',
        'status': 'queued',
        'progress': 0,
        'error': None,
        'idempotency_key': 'legacy-key',
        'created_at': '2026-01-01T00:00:00+00:00',
        'updated_at': '2026-01-01T00:00:00+00:00',
    }

    job = migrate_dataset_job_payload(legacy_payload)
    assert isinstance(job, DatasetJob)
    assert job.schema_version == DATASET_JOB_SCHEMA_VERSION
    assert job.task_id == task_id
    assert job.scenario_id == scenario_id
    assert job.idempotency_key == 'legacy-key'

    task = DatasetTask(
        task_id=task_id,
        task_type='dataset_generation',
        scenario_id=scenario_id,
        scenario_snapshot_version=2,
        graph_scope='graph-a',
        status=TaskStatus.QUEUED,
        progress=0,
        idempotency_key='legacy-key',
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    assert migrate_dataset_job_payload(task).task_id == task_id
    assert migrate_legacy_model_payload('DatasetJob', legacy_payload).schema_version == (
        DATASET_JOB_SCHEMA_VERSION
    )


def test_scenario_and_task_dtos_are_frozen_without_changing_fields() -> None:
    now = datetime(2026, 1, 1, tzinfo=UTC)
    template = ScenarioTemplate(
        template_id=uuid4(),
        version=1,
        status=TemplateStatus.DRAFT,
        name='Synthetic template',
        created_at=now,
        updated_at=now,
    )
    with pytest.raises(ValidationError):
        template.name = 'Changed'

    snapshot = ScenarioSnapshot(
        scenario_id=uuid4(),
        template_id=template.template_id,
        template_version=1,
        snapshot_version=1,
        graph_scope='graph-a',
        data={'name': 'Synthetic snapshot'},
        has_instantiation=True,
        created_at=now,
    )
    with pytest.raises(ValidationError):
        snapshot.data = {}
    instance = ScenarioInstance(
        scenario_id=snapshot.scenario_id,
        template_id=template.template_id,
        template_version=1,
        snapshot_version=1,
        graph_scope='graph-a',
        input_parameters={},
        overrides={},
        diff=[],
        snapshot=snapshot,
        created_at=now,
    )
    with pytest.raises(ValidationError):
        instance.overrides = {'name': 'Changed'}

    task = DatasetTask(
        task_id=uuid4(),
        task_type='dataset_generation',
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=1,
        graph_scope='graph-a',
        status=TaskStatus.QUEUED,
        progress=0,
        created_at=now,
        updated_at=now,
    )
    with pytest.raises(ValidationError):
        task.progress = 100


def test_corpus_versions_persist_and_reject_mutation(tmp_path) -> None:
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    try:
        first = repository.create_corpus(
            Corpus(
                corpus_id='corpus-a',
                group_id='graph-a',
                display_name='Corpus A',
                domain='doctrine',
                version=1,
                access_policy={'visibility': 'private'},
            )
        )
        second = repository.create_corpus_version(
            Corpus(
                corpus_id='corpus-a',
                group_id='graph-a',
                display_name='Corpus A updated',
                domain='doctrine',
                version=2,
                access_policy={'visibility': 'shared'},
            )
        )

        assert first.version == 1
        assert second.version == 2
        assert repository.get_corpus('corpus-a') == second
        assert repository.get_corpus('corpus-a', 1) == first
        assert repository.list_corpora() == [second]
        with pytest.raises(ValueError, match='already exists'):
            repository.create_corpus(first)
        with pytest.raises(ValueError, match='increment by one'):
            repository.create_corpus_version(first)
        with pytest.raises(ValueError, match='group_id cannot change'):
            repository.create_corpus_version(
                Corpus(
                    corpus_id='corpus-a',
                    group_id='graph-b',
                    display_name='Changed scope',
                    version=3,
                )
            )
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            repository._connection.execute(
                'UPDATE business_corpora SET payload = ? WHERE corpus_id = ? AND version = 1',
                ('{}', 'corpus-a'),
            )
        with pytest.raises(sqlite3.IntegrityError, match='immutable'):
            repository._connection.execute(
                'DELETE FROM business_corpora WHERE corpus_id = ? AND version = 1',
                ('corpus-a',),
            )
    finally:
        repository.close()

    reopened = BusinessRepository(str(database_path))
    try:
        assert reopened.get_corpus('corpus-a', 1) is not None
        latest = reopened.get_corpus('corpus-a')
        assert latest is not None
        assert latest.version == 2
    finally:
        reopened.close()


def test_corpus_migration_upgrades_legacy_database_without_touching_existing_data(
    tmp_path,
) -> None:
    database_path = tmp_path / 'legacy.db'
    repository = BusinessRepository(str(database_path))
    try:
        template = repository.create_template(ScenarioTemplateCreate(name='Existing template'))
        repository._connection.execute('DROP TABLE business_corpora')
        repository._connection.execute('DELETE FROM schema_migrations WHERE version = 15')
        repository._connection.commit()
    finally:
        repository.close()

    migrated = BusinessRepository(str(database_path))
    try:
        assert migrated.get_template(template.template_id, 1) is not None
        assert migrated.get_corpus('corpus-a') is None
        assert (
            migrated._connection.execute(
                'SELECT 1 FROM schema_migrations WHERE version = 15'
            ).fetchone()
            is not None
        )
        triggers = {
            row['name']
            for row in migrated._connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'trigger'"
            )
        }
        assert {
            'immutable_business_corpora_update',
            'immutable_business_corpora_delete',
        } <= triggers
    finally:
        migrated.close()
