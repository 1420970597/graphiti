from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from business_core.data_models import (
    COMPLETION_SCHEMA_VERSION,
    CORPUS_SCHEMA_VERSION,
    DATASET_JOB_SCHEMA_VERSION,
    PREFERENCE_PAIR_SCHEMA_VERSION,
    QUESTION_SCHEMA_VERSION,
    CandidateCompletion,
    Completion,
    Corpus,
    DatasetJob,
    PreferencePair,
    PreferenceSource,
    Question,
    Reward,
    RewardScore,
    Rubric,
)
from business_core.documents import CorpusScope, EvidenceRef


def test_corpus_contract_is_versioned_immutable_and_casts_scope() -> None:
    corpus = Corpus(
        corpus_id='corpus-a',
        group_id='graph-a',
        display_name='Corpus A',
        domain='doctrine',
        version=1,
        access_policy={'visibility': 'private'},
    )

    assert corpus.schema_version == CORPUS_SCHEMA_VERSION
    assert corpus.scope() == CorpusScope(
        corpus_id='corpus-a', group_id='graph-a', display_name='Corpus A'
    )
    with pytest.raises(ValidationError):
        corpus.version = 2
    with pytest.raises(ValidationError, match='version'):
        Corpus(
            corpus_id='corpus-a',
            group_id='graph-a',
            display_name='Corpus A',
            version=0,
        )
    with pytest.raises(ValidationError, match='corpus_id must not be blank'):
        Corpus(corpus_id=' ', group_id='graph-a', display_name='Corpus A', version=1)


def test_dataset_job_projects_legacy_task_payload_and_is_frozen() -> None:
    task_id = uuid4()
    scenario_id = uuid4()
    payload = {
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

    job = DatasetJob.from_payload(payload)
    assert job.schema_version == DATASET_JOB_SCHEMA_VERSION
    assert job.task_id == task_id
    assert job.scenario_id == scenario_id
    assert job.output_mode == 'single_turn'
    assert job.include_think is True
    assert job.question_count == 1
    assert job.coverage_goals == ()
    with pytest.raises(ValidationError):
        job.status = 'failed'
    with pytest.raises(ValidationError, match='completed dataset jobs require progress 100'):
        DatasetJob.from_payload({**payload, 'status': 'completed', 'progress': 99})


def test_question_contract_requires_versioned_bindings_and_unique_coverage() -> None:
    evidence = EvidenceRef(kind='graph_edge', source_id='edge-1')
    question = Question(
        question_id='sample-1',
        task_id='task-1',
        question='What follows from the evidence?',
        output_mode='multi_turn',
        scenario_id='scenario-1',
        scenario_version='3',
        decision_chain_id='chain-1',
        decision_chain_version=2,
        scenario_chain_pair_id='pair-1',
        evidence=(evidence,),
        coverage_units=('edge-1',),
    )
    assert question.schema_version == QUESTION_SCHEMA_VERSION
    assert question.evidence == (evidence,)
    with pytest.raises(ValidationError):
        question.question = 'changed'
    with pytest.raises(ValidationError, match='must be paired'):
        Question(
            question_id='sample-1',
            task_id='task-1',
            question='Missing chain version',
            scenario_id='scenario-1',
            scenario_version='3',
            decision_chain_id='chain-1',
        )
    with pytest.raises(ValidationError, match='duplicates'):
        Question(
            question_id='sample-1',
            task_id='task-1',
            question='Duplicate units',
            scenario_id='scenario-1',
            scenario_version='3',
            coverage_units=('edge-1', 'edge-1'),
        )


def test_completion_contract_accepts_candidates_and_requires_content() -> None:
    candidate = CandidateCompletion(completion_id='candidate-1', answer='Answer A', think='Think A')
    completion = Completion.from_candidate(candidate, sample_id='sample-1', question_id='sample-1')
    assert completion.schema_version == COMPLETION_SCHEMA_VERSION
    assert completion.completion_id == 'candidate-1'
    assert completion.answer == 'Answer A'
    with pytest.raises(ValidationError):
        completion.answer = 'changed'
    with pytest.raises(ValidationError, match='nonblank answer or conversation'):
        Completion(completion_id='candidate-2')
    with pytest.raises(ValidationError, match='answer must not be blank'):
        Completion(completion_id='candidate-2', answer='   ')


def test_preference_pair_contract_validates_identity_and_provenance() -> None:
    human = PreferencePair(
        preference_pair_id='pair-1',
        sample_id='sample-1',
        prompt='Prompt',
        chosen='better answer',
        rejected='worse answer',
        chosen_completion_id='candidate-1',
        rejected_completion_id='candidate-2',
        scenario_id='scenario-1',
        scenario_version='3',
        preference_source=PreferenceSource.HUMAN_REVIEW,
        reason='Better supported by evidence',
        reviewer='reviewer-1',
    )
    assert human.schema_version == PREFERENCE_PAIR_SCHEMA_VERSION
    with pytest.raises(ValidationError):
        human.chosen = 'mutated'
    with pytest.raises(ValidationError, match='chosen and rejected must differ'):
        PreferencePair.model_validate({**human.model_dump(), 'chosen': human.rejected})
    with pytest.raises(ValidationError, match='completion identifiers must differ'):
        PreferencePair.model_validate(
            {**human.model_dump(), 'rejected_completion_id': human.chosen_completion_id}
        )
    with pytest.raises(ValidationError, match='require a reviewer'):
        PreferencePair.model_validate({**human.model_dump(), 'reviewer': None})
    teacher = PreferencePair(
        preference_pair_id='pair-2',
        prompt='Prompt',
        chosen='better answer',
        rejected='worse answer',
        chosen_completion_id='candidate-1',
        rejected_completion_id='candidate-2',
        scenario_id='scenario-1',
        scenario_version='3',
        preference_source=PreferenceSource.TEACHER_MODEL_COMPARISON,
        reason='Teacher preferred candidate 1',
        teacher_model_version='teacher-v1',
    )
    assert teacher.preference_source is PreferenceSource.TEACHER_MODEL_COMPARISON
    with pytest.raises(ValidationError, match='teacher_model_version'):
        PreferencePair.model_validate({**teacher.model_dump(), 'teacher_model_version': None})


def test_existing_rubric_reward_and_candidate_contracts_are_frozen() -> None:
    rubric = Rubric(version='rubric-v1', dimensions={'quality': 'Quality'})
    reward = Reward(
        total=0.8,
        dimensions={'quality': 0.8},
        reward_model_version='teacher-v1',
    )
    assert Reward is RewardScore
    assert reward.reward_model_version == 'teacher-v1'
    candidate = CandidateCompletion(completion_id='candidate-1', answer='answer')
    for model, field, value in (
        (rubric, 'version', 'v2'),
        (reward, 'total', 0.1),
        (candidate, 'answer', 'changed'),
    ):
        with pytest.raises(ValidationError):
            setattr(model, field, value)
