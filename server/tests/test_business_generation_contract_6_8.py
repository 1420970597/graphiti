from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance, GenerationStageProvenance
from business_core.documents import EvidenceRef
from fastapi import HTTPException
from pydantic import ValidationError

from graph_service.business.generation import (
    GenerationRequest,
    _parse_questions,
    _parse_score,
)
from graph_service.business.generation_router import (
    _scenario_field_errors,
    _stage_source_validation_errors,
)
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.repository import BusinessRepository

CHUNK_ID = 'books:book-1:0'
EPISODE_ID = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
FILE_HASH = 'c' * 64
CHUNK_TEXT = '公开书籍第 8 页记载了该关系。'
CHUNK_HASH = __import__('hashlib').sha256(CHUNK_TEXT.encode()).hexdigest()
EDGE_NAME = 'relates_to'


def _make_repository(tmp_path):
    return BusinessRepository(str(tmp_path / 'business.db'))


def _create_scenario_and_task(repository, *, graph_scope='books-graph'):
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Generation contract scenario',
            initial_situation={'area': 'test-area'},
            forces=[{'unit': 'test-unit'}],
        )
    )
    repository.submit_template_for_review(template.template_id, 1, actor='test-admin')
    repository.review_template(template.template_id, 1, approved=True, actor='test-reviewer')
    repository.set_template_status(
        template.template_id, 1, TemplateStatus.PUBLISHED, actor='test-admin'
    )
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope=graph_scope,
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope=graph_scope,
        )
    )
    return snapshot, task


def _base_request(snapshot) -> dict[str, Any]:
    return {
        'scenario_id': snapshot.scenario_id,
        'scenario_snapshot_version': snapshot.snapshot_version,
        'question_count': 1,
        'coverage_goals': ['关系识别'],
        'think_template_version': 'think-v1',
        'think_template': '按步骤整理证据依据。',
        'answer_template_version': 'answer-v1',
        'answer_template': '按训练公文结构生成答案。',
        'instruction': '仅使用给定图谱与场景信息。',
    }


# ---------------------------------------------------------------------------
# Template rendering / input constraints
# ---------------------------------------------------------------------------


def test_generation_request_requires_templates_according_to_include_think_contract():
    repository = None
    import tempfile, os
    d = tempfile.mkdtemp()
    repository = BusinessRepository(str(__import__('pathlib').Path(d) / 'b.db'))
    try:
        snapshot, _ = _create_scenario_and_task(repository)
        base = _base_request(snapshot)
        omitted = {k: v for k, v in base.items() if k not in {'think_template', 'think_template_version'}}
        with pytest.raises(ValidationError):
            GenerationRequest.model_validate(omitted)
        # include_think=True (default) requires think templates
        for update in (
            {'think_template': None},
            {'think_template_version': None},
            {'think_template': '   '},
            {'think_template_version': '   '},
            {'answer_template': None},
            {'answer_template_version': None},
            {'answer_template': '   '},
            {'answer_template_version': '   '},
        ):
            with pytest.raises(ValidationError):
                GenerationRequest.model_validate({**base, **update})
        # include_think=False allows omitting think templates entirely
        disabled_omitted = GenerationRequest.model_validate({**omitted, 'include_think': False})
        assert disabled_omitted.include_think is False
        assert disabled_omitted.think_template is None
        # think template and version must be supplied together when present
        with pytest.raises(ValidationError):
            GenerationRequest.model_validate({**base, 'include_think': False, 'think_template': 'x', 'think_template_version': None})
        with pytest.raises(ValidationError):
            GenerationRequest.model_validate({**base, 'include_think': False, 'think_template': None, 'think_template_version': 'v'})
    finally:
        repository.close()


def test_generation_request_rejects_paired_think_template_mismatch():
    import tempfile
    from pathlib import Path
    d = tempfile.mkdtemp()
    repository = BusinessRepository(str(Path(d) / 'b.db'))
    try:
        snapshot, _ = _create_scenario_and_task(repository)
        base = _base_request(snapshot)
        # None template with non-None version
        with pytest.raises(ValidationError):
            GenerationRequest.model_validate({**base, 'think_template': None})
        # blank paired values
        with pytest.raises(ValidationError):
            GenerationRequest.model_validate({**base, 'think_template': '   ', 'think_template_version': 'v'})
    finally:
        repository.close()


# ---------------------------------------------------------------------------
# Malformed JSON / retry-failure paths (pure parsing)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('response', ['', 'not json', '{', '{"foo":1}', '```json\n{bad}\n```'])
def test_parse_questions_rejects_malformed_json(response):
    with pytest.raises(ValueError):
        _parse_questions(response)


def test_parse_questions_rejects_non_string_entries():
    with pytest.raises(ValueError):
        _parse_questions('["q1", 42]')


def test_parse_questions_accepts_fenced_json():
    result = _parse_questions('```json\n["a", "b"]\n```')
    assert result == ['a', 'b']


@pytest.mark.parametrize('response', ['', 'not json', '{', 'nope', '{"dimensions":{}}'])
def test_parse_score_rejects_malformed_json(response):
    with pytest.raises(ValueError):
        _parse_score(response, {'quality'})


def test_parse_score_rejects_missing_rationale():
    with pytest.raises(ValueError):
        _parse_score('{"dimensions":{"quality":0.5}}', {'quality'})


def test_parse_score_rejects_dimension_mismatch():
    with pytest.raises(ValueError):
        _parse_score('{"dimensions":{"quality":0.5,"extra":0.5},"rationale":"ok"}', {'quality'})


def test_parse_score_rejects_out_of_range():
    with pytest.raises(ValueError):
        _parse_score('{"dimensions":{"quality":1.5},"rationale":"ok"}', {'quality'})


def test_parse_score_accepts_valid():
    result = _parse_score('{"dimensions":{"quality":0.75},"rationale":"good"}', {'quality'})
    assert result['dimensions'] == {'quality': 0.75}
    assert result['rationale'] == 'good'


# ---------------------------------------------------------------------------
# Think on/off schema validation at service boundary (stage source validation)
# ---------------------------------------------------------------------------


def _make_sample(snapshot, task, *, include_think=True, think_value='think text', stage_keys=None):
    if stage_keys is None:
        stage_keys = {'question', 'think', 'answer'} if include_think else {'question', 'answer'}
    metadata = {
        'include_think': include_think,
        'answer_template_version': 'answer-v1',
        'answer_template_snapshot': 'answer tpl',
        'coverage_goals': ['关系识别'],
        'graph_scope': 'books-graph',
        'stage_sources_version': 'stage-sources.v1',
        'scenario_evidence_version': 'snapshot-fields.v2',
    }
    if include_think:
        metadata['think_template_version'] = 'think-v1'
        metadata['think_template_snapshot'] = 'think tpl'
    generation_stages = {}
    for k in stage_keys:
        generation_stages[k] = GenerationStageProvenance(
            model_id='test-model',
            prompt_version={'question': 'question.v1', 'think': 'think-v1.abc', 'answer': 'answer-v1.def'}[k],
            parameters={},
        )
    stage_sources = {}
    for k in stage_keys:
        stage_sources[k] = {
            'prompt_version': generation_stages[k].prompt_version,
            'source_keys': ['document_chunk:chunk-1'],
            'source_sha256': 'a' * 64,
        }
    if 'question' in stage_sources:
        stage_sources['question']['goal'] = '关系识别'
        stage_sources['question']['budget'] = 1
    metadata['stage_sources'] = stage_sources
    sample = DatasetSample(
        sample_id=str(uuid4()),
        task_id=str(task.task_id),
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        question='q',
        think=think_value if include_think else None,
        answer='answer text',
        evidence=[],
        status=DatasetStatus.NEEDS_REVIEW,
        provenance=GenerationProvenance(
            graph_version='evidence-sha256:' + 'a' * 64,
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            model_id='test-model',
            prompt_version='question.v1;think.think-v1.abc;answer.answer-v1.def' if include_think else 'question.v1;answer.answer-v1.def',
            generator_version='g',
            schema_version='dataset.sample.v2',
            generation_stages=generation_stages,
        ),
        metadata=metadata,
    )
    return sample


def test_stage_source_validation_think_on_requires_think_field():
    import tempfile
    from pathlib import Path
    d = tempfile.mkdtemp()
    repo = BusinessRepository(str(Path(d) / 'b.db'))
    try:
        snapshot, task = _create_scenario_and_task(repo)
        # include_think=True but think is None -> should error
        sample = _make_sample(snapshot, task, include_think=True, think_value=None)
        # fix think field None
        sample.think = None
        errors = _stage_source_validation_errors(sample)
        assert any('think field is required' in e for e in errors)
    finally:
        repo.close()


def test_stage_source_validation_think_off_rejects_think_field():
    import tempfile
    from pathlib import Path
    d = tempfile.mkdtemp()
    repo = BusinessRepository(str(Path(d) / 'b.db'))
    try:
        snapshot, task = _create_scenario_and_task(repo)
        sample = _make_sample(snapshot, task, include_think=False, think_value='leak')
        sample.think = 'leak'
        errors = _stage_source_validation_errors(sample)
        assert any('must be omitted' in e for e in errors)
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# Immutable scenario version checks
# ---------------------------------------------------------------------------


def test_export_sample_binding_rejects_scenario_version_mismatch():
    import tempfile
    from pathlib import Path
    from graph_service.business.generation_router import _export_sample_binding_errors
    d = tempfile.mkdtemp()
    repo = BusinessRepository(str(Path(d) / 'b.db'))
    try:
        snapshot, task = _create_scenario_and_task(repo)
        sample = _make_sample(snapshot, task, include_think=False, think_value=None)
        # tamper scenario_version
        sample.scenario_version = str(int(snapshot.snapshot_version) + 999)
        errors = _export_sample_binding_errors(sample, repo)
        assert any('scenario snapshot' in e.lower() or 'scenario' in e.lower() for e in errors)
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# Stale / retired evidence in export binding
# ---------------------------------------------------------------------------


def test_export_sample_binding_rejects_disabled_source_document():
    import tempfile
    from pathlib import Path
    from graph_service.business.generation_router import _export_sample_binding_errors
    from graph_service.business.source_policy import ensure_source_policy_schema, set_source_export_policy
    d = tempfile.mkdtemp()
    repo = BusinessRepository(str(Path(d) / 'b.db'))
    try:
        snapshot, task = _create_scenario_and_task(repo)
        sample = _make_sample(snapshot, task, include_think=False, think_value=None)
        # give sample evidence a document_id that we will retire
        from business_core.documents import EvidenceRef
        sample.evidence = [
            EvidenceRef(kind='document_chunk', source_id='chunk-1', document_id='book-1', excerpt='x')
        ]
        ensure_source_policy_schema(repo)
        set_source_export_policy(repo, 'book-1', export_enabled=False, reason='retired', actor='admin')
        errors = _export_sample_binding_errors(sample, repo)
        assert any('disabled export source' in e for e in errors)
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# Citation / source references: undeclared graph evidence
# ---------------------------------------------------------------------------


def test_stage_source_validation_rejects_undeclared_source_keys():
    import tempfile
    from pathlib import Path
    d = tempfile.mkdtemp()
    repo = BusinessRepository(str(Path(d) / 'b.db'))
    try:
        snapshot, task = _create_scenario_and_task(repo)
        sample = _make_sample(snapshot, task, include_think=False, think_value=None)
        sample.metadata['stage_sources']['answer']['source_keys'] = ['document_chunk:does-not-exist']
        errors = _stage_source_validation_errors(sample)
        assert any('reference undeclared graph evidence' in e for e in errors)
    finally:
        repo.close()


# ---------------------------------------------------------------------------
# Citation / source references: unsupported output & stale/retired evidence
# ---------------------------------------------------------------------------


def test_scenario_field_errors_rejects_unknown_version():
    import tempfile
    from pathlib import Path
    d = tempfile.mkdtemp()
    repo = BusinessRepository(str(Path(d) / 'b.db'))
    try:
        snapshot, task = _create_scenario_and_task(repo)
        sample = _make_sample(snapshot, task, include_think=False, think_value=None)
        sample.metadata['scenario_evidence_version'] = 'scenario-evidence.v999'
        errors = _scenario_field_errors(sample, snapshot)
        assert any('unknown or unsupported' in e for e in errors)
    finally:
        repo.close()
