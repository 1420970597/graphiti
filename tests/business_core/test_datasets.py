import base64
import copy
import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
import warnings
import zipfile
from collections.abc import Callable
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from uuid import UUID
from zipfile import ZIP_BZIP2, ZIP_DEFLATED, ZIP_LZMA, ZIP_STORED, ZipFile

import pytest

import business_core.datasets as datasets_module
from business_core.datasets import (
    CandidateCompletion,
    DatasetBudgetExceeded,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    DpoExporter,
    GenerationProvenance,
    GenerationStageProvenance,
    GrpoExporter,
    LlamaFactoryDpoExporter,
    LlamaFactorySftExporter,
    RewardScore,
    Rubric,
    SftAlpacaExporter,
    SftShareGptExporter,
    duplicate_training_content_groups,
    duplicate_training_content_message,
    grpo_rubric_hash,
    project_llamafactory_trainer_zip,
    read_alpaca_jsonl,
    read_dpo_jsonl,
    read_grpo_parquet,
    read_llamafactory_dpo_zip,
    read_llamafactory_sft_zip,
    read_sharegpt_jsonl,
    training_content_projection,
    validate_dpo_preference,
    validate_export_content,
    validate_export_sample_limits,
)
from business_core.documents import EvidenceRef, SourceLocator


def _sample(**overrides: object) -> DatasetSample:
    values: dict[str, object] = {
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
                source_id='corpus:book:0',
                document_id='book',
                page_start=1,
                page_end=2,
            )
        ],
        'status': DatasetStatus.APPROVED,
        'provenance': GenerationProvenance(
            graph_version='graph-4',
            scenario_snapshot_id='snapshot-3',
            model_id='teacher-model',
            prompt_version='prompt-2',
            generator_version='generator-1',
            schema_version='sample.v1',
            generation_stages={
                'question': GenerationStageProvenance(
                    model_id='question-model',
                    prompt_version='question.v1',
                    parameters={'temperature': 0.2},
                ),
                'think': GenerationStageProvenance(
                    model_id='think-model',
                    prompt_version='think.v2.sha256',
                    parameters={'temperature': 0.1},
                ),
                'answer': GenerationStageProvenance(
                    model_id='answer-model',
                    prompt_version='answer.v3.sha256',
                    parameters={'temperature': 0.3},
                ),
            },
        ),
        **overrides,
    }
    return DatasetSample.model_validate(values)


def _grpo_sample(**overrides: object) -> DatasetSample:
    values: dict[str, object] = {
        'rubric': Rubric(
            version='rubric-v1',
            dimensions={'quality': 'Answer quality'},
            weights={'quality': 1.0},
            minimum_score=0.7,
        ),
        'completions': [
            CandidateCompletion(
                completion_id='completion-a',
                answer='candidate A',
                think='reasoning A',
                reward=RewardScore(
                    total=0.9,
                    dimensions={'quality': 0.9},
                    rationale='Strong source support',
                    reward_model_version='teacher-v1',
                ),
            ),
            CandidateCompletion(
                completion_id='completion-b',
                answer='candidate B',
                think='reasoning B',
                reward=RewardScore(
                    total=0.3,
                    dimensions={'quality': 0.3},
                    rationale='Incomplete source support',
                    reward_model_version='teacher-v1',
                ),
            ),
        ],
    }
    values.update(overrides)
    if 'metadata' not in values:
        rubric = values.get('rubric')
        rubric_version = getattr(rubric, 'version', 'rubric-v1')
        values['metadata'] = {
            'teacher_scoring': {
                'actor': 'reviewer-1',
                'model_id': 'teacher-v1',
                'prompt_version': 'teacher-score.v1',
                'rubric_version': rubric_version,
                'evidence_sha256': 'a' * 64,
                'scored_at': '2026-12-18T08:00:00+00:00',
            }
        }
    return _sample(**values)


def _dpo_sample(**overrides: object) -> DatasetSample:
    metadata = {
        'preference_source': 'teacher_scored_candidates_human_selected',
        'chosen_completion_id': 'completion-a',
        'rejected_completion_id': 'completion-b',
        'preference_reviewer': 'reviewer-1',
        'preference_decided_at': '2026-12-18T09:00:00+00:00',
        'preference_reason': 'Candidate A has stronger evidence support.',
        'teacher_scoring': {
            'actor': 'reviewer-1',
            'model_id': 'teacher-v1',
            'prompt_version': 'teacher-score.v1',
            'rubric_version': 'rubric-v1',
            'evidence_sha256': 'a' * 64,
            'scored_at': '2026-12-18T08:00:00+00:00',
        },
    }
    values: dict[str, object] = {
        'chosen': 'candidate A',
        'rejected': 'candidate B',
        'review_reason': 'Approved after comparing both candidates.',
        'metadata': metadata,
        **overrides,
    }
    return _grpo_sample(**values)


def _jsonl(record: dict[str, object]) -> bytes:
    return json.dumps(record, ensure_ascii=False).encode('utf-8')


def _dpo_with_metadata(metadata: dict[str, Any]) -> DatasetSample:
    return _dpo_sample(metadata={**_dpo_sample().metadata, **metadata})


def _with_provenance_parameters(sample: DatasetSample, parameters: dict[str, Any]) -> DatasetSample:
    question = sample.provenance.generation_stages['question'].model_copy(
        update={'parameters': parameters}
    )
    provenance = sample.provenance.model_copy(
        update={
            'generation_stages': {
                **sample.provenance.generation_stages,
                'question': question,
            }
        }
    )
    return sample.model_copy(update={'provenance': provenance})


def _llamafactory_payloads(
    content: bytes, *, names: tuple[str, ...] = ('data.jsonl', 'dataset_info.json')
) -> dict[str, bytes]:
    with ZipFile(BytesIO(content)) as archive:
        assert archive.namelist() == list(names)
        return {name: archive.read(name) for name in archive.namelist()}


def _llamafactory_zip(
    payloads: dict[str, bytes],
    *,
    compression: int = ZIP_DEFLATED,
    member_compression: dict[str, int] | None = None,
) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, 'w', compression) as archive:
        for name, content in payloads.items():
            archive.writestr(
                name,
                content,
                compress_type=(member_compression or {}).get(name, compression),
            )
    return buffer.getvalue()


def _llamafactory_jsonl_records(payload: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in payload.decode('utf-8').split('\n') if line.strip()]


def _llamafactory_v2_zip(records: list[dict[str, Any]], dataset_info: dict[str, Any]) -> bytes:
    lines = '\n'.join(
        json.dumps(record, ensure_ascii=False, separators=(',', ':')) for record in records
    )
    return _llamafactory_zip(
        {
            'data.jsonl': lines.encode('utf-8'),
            'dataset_info.json': json.dumps(dataset_info, ensure_ascii=False, indent=2).encode(
                'utf-8'
            ),
        }
    )


def _llamafactory_v1_info(*, dpo: bool) -> dict[str, Any]:
    if dpo:
        return {
            'graphiti_dpo': {
                'file_name': 'data.json',
                'ranking': True,
                'columns': {
                    'prompt': 'prompt',
                    'chosen': 'chosen',
                    'rejected': 'rejected',
                    'system': 'system',
                },
            }
        }
    return {
        'graphiti_sft': {
            'file_name': 'data.json',
            'columns': {
                'prompt': 'instruction',
                'query': 'input',
                'response': 'output',
            },
        }
    }


def _llamafactory_v1_zip(
    records: list[dict[str, Any]], *, dpo: bool, dataset_info: dict[str, Any] | None = None
) -> bytes:
    info = dataset_info if dataset_info is not None else _llamafactory_v1_info(dpo=dpo)
    return _llamafactory_zip(
        {
            'data.json': json.dumps(records, ensure_ascii=False, indent=2).encode('utf-8'),
            'dataset_info.json': json.dumps(info, ensure_ascii=False, indent=2).encode('utf-8'),
        }
    )


def _unnormalized_weight_rubric_and_completions() -> tuple[Rubric, list[CandidateCompletion]]:
    rubric = Rubric(
        version='rubric-v1',
        dimensions={'evidence': 'Evidence use', 'format': 'Format compliance'},
        weights={'evidence': 3.0, 'format': 1.0},
        minimum_score=0.7,
    )
    completions = [
        CandidateCompletion(
            completion_id='completion-a',
            answer='candidate A',
            think='reasoning A',
            reward=RewardScore(
                total=0.875,
                dimensions={'evidence': 0.9, 'format': 0.8},
                rationale='Strong source support',
                reward_model_version='teacher-v1',
            ),
        ),
        CandidateCompletion(
            completion_id='completion-b',
            answer='candidate B',
            think='reasoning B',
            reward=RewardScore(
                total=0.15,
                dimensions={'evidence': 0.2, 'format': 0.0},
                rationale='Incomplete source support',
                reward_model_version='teacher-v1',
            ),
        ),
    ]
    return rubric, completions


def _parquet_with_rows(rows: list[dict[str, object]]) -> bytes:
    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    table = pa.Table.from_pylist(rows, schema=GrpoExporter.arrow_schema(pa))
    sink = pa.BufferOutputStream()
    parquet.write_table(table, sink)
    return sink.getvalue().to_pybytes()


def _rewrite_grpo_parquet(content: bytes, mutate: Callable[[list[dict[str, Any]]], None]) -> bytes:
    from io import BytesIO

    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    table = parquet.read_table(BytesIO(content))
    rows = table.to_pylist()
    mutate(rows)
    sink = pa.BufferOutputStream()
    parquet.write_table(pa.Table.from_pylist(rows, schema=table.schema), sink)
    return sink.getvalue().to_pybytes()


def test_alpaca_exporter_preserves_metadata_and_optional_think() -> None:
    sample = _sample()
    with_think = SftAlpacaExporter.to_records([sample])[0]
    without_think = SftAlpacaExporter.to_records([sample], include_think=False)[0]

    assert with_think['input'] == '仅模拟态势。\n\n问题：依据图谱证据说明关联事实。'
    assert with_think['output'].startswith('<think>')
    assert without_think['output'] == sample.answer
    assert with_think['metadata']['schema_version'] == 'alpaca.single-turn.v4'


def test_reserved_export_metadata_cannot_be_overridden_by_sample_metadata() -> None:
    sample = _sample(
        metadata={
            'schema_version': 'forged.v9',
            'sample_id': 'forged-sample',
            'provenance': {'model_id': 'unverified'},
        }
    )

    metadata = SftAlpacaExporter.to_records([sample])[0]['metadata']

    assert metadata['schema_version'] == 'alpaca.single-turn.v4'
    assert metadata['sample_id'] == sample.sample_id
    assert metadata['provenance'] == sample.provenance.model_dump(mode='json')


def test_export_metadata_is_limited_to_the_documented_allowlist() -> None:
    workflow_metadata: dict[str, Any] = {
        'answer_template_id': 'answer-template-1',
        'answer_template_ref': {'template_id': 'answer-template-1', 'version': 1},
        'answer_template_registry_version': 1,
        'answer_template_sha256': 'c' * 64,
        'answer_template_snapshot': '按公文模板回答。',
        'answer_template_version': 'answer-v1',
        'chosen_completion_id': 'completion-a',
        'coverage_goals': ['关系识别'],
        'correction_document_ids': ['book-1'],
        'evidence_package_id': 'evidence-package-1',
        'evidence_package_sha256': 'e' * 64,
        'evidence_package_version': 'evidence-package.v1',
        'generated_at': '2026-12-22T00:00:00+00:00',
        'graph_scope': 'books-graph',
        'preference_decided_at': '2026-12-18T09:00:00+00:00',
        'preference_reason': '候选 A 证据更充分。',
        'preference_reviewer': 'reviewer-1',
        'preference_source': 'teacher_scored_candidates_human_selected',
        'rejected_completion_id': 'completion-b',
        'scenario_evidence_version': 'snapshot-fields.v1',
        'stage_sources': {
            'answer': {'prompt_version': 'answer-v1', 'source_keys': [], 'source_sha256': 'a' * 64}
        },
        'stage_sources_version': 'stage-sources.v1',
        'teacher_scoring': {
            'actor': 'reviewer-1',
            'model_id': 'teacher-v1',
            'prompt_version': 'teacher-score.v1',
            'rubric_version': 'rubric-v1',
            'evidence_sha256': 'b' * 64,
            'scored_at': '2026-12-18T08:00:00+00:00',
        },
        'think_template_id': 'think-template-1',
        'think_template_ref': {'template_id': 'think-template-1', 'version': 2},
        'think_template_registry_version': 2,
        'think_template_sha256': 'd' * 64,
        'think_template_snapshot': '按步骤整理证据。',
        'think_template_version': 'think-v1',
    }
    sample = _sample(metadata={**workflow_metadata, 'unlisted': {'think': 'secret'}})

    metadata = SftAlpacaExporter.to_records([sample])[0]['metadata']

    canonical = {
        'sample_id',
        'task_id',
        'scenario_id',
        'scenario_version',
        'status',
        'include_think',
        'review_reason',
        'evidence_refs',
        'coverage_units',
        'provenance',
        'schema_version',
    }
    assert set(metadata) == canonical | set(datasets_module.EXPORT_METADATA_KEYS)
    for key, value in workflow_metadata.items():
        assert metadata[key] == value
    assert 'unlisted' not in metadata
    assert sample.metadata['unlisted'] == {'think': 'secret'}


def test_omit_think_export_drops_think_template_snapshot_only() -> None:
    snapshot_text = f'按步骤整理 {THINK_OPEN} 证据。'
    sample = _sample(
        think=None,
        metadata={
            'include_think': False,
            'think_template_version': 'think-v1',
            'think_template_snapshot': snapshot_text,
            'answer_template_snapshot': '按公文模板回答。',
        },
    )

    alpaca = SftAlpacaExporter.to_records([sample], include_think=False)[0]
    sharegpt = SftShareGptExporter.to_records([sample], include_think=False)[0]
    llamafactory = read_llamafactory_sft_zip(
        LlamaFactorySftExporter.to_zip_bytes([sample], include_think=False)
    )[0]

    for record in (alpaca, sharegpt, llamafactory):
        metadata = record['metadata']
        assert metadata['think_template_version'] == 'think-v1'
        assert 'think_template_snapshot' not in metadata
        assert metadata['answer_template_snapshot'] == '按公文模板回答。'
        serialized = json.dumps(record, ensure_ascii=False)
        assert '按步骤整理' not in serialized
        assert THINK_OPEN not in serialized
    assert sample.metadata['think_template_snapshot'] == snapshot_text


def test_omit_think_export_still_scrubs_nested_think_metadata() -> None:
    sample = _dpo_with_metadata(
        {
            'teacher_scoring': {
                **_dpo_sample().metadata['teacher_scoring'],
                'think': 'SECRET_THINK',
                'details': {'think': 'SECRET_NESTED_THINK', 'keep': 'kept'},
            }
        }
    )

    metadata = DpoExporter.to_records([sample], include_think=False)[0]['metadata']

    assert 'think' not in metadata['teacher_scoring']
    assert 'think' not in metadata['teacher_scoring']['details']
    assert metadata['teacher_scoring']['details']['keep'] == 'kept'
    serialized = json.dumps(metadata, ensure_ascii=False)
    assert 'SECRET_THINK' not in serialized
    assert 'SECRET_NESTED_THINK' not in serialized


def test_include_think_export_keeps_think_template_provenance() -> None:
    sample = _sample(
        metadata={
            'think_template_version': 'think-v1',
            'think_template_snapshot': '按步骤整理证据。',
        }
    )

    metadata = SftAlpacaExporter.to_records([sample])[0]['metadata']

    assert metadata['think_template_version'] == 'think-v1'
    assert metadata['think_template_snapshot'] == '按步骤整理证据。'


def test_generation_stages_retain_each_model_and_parameter_snapshot() -> None:
    stages = _sample().provenance.generation_stages

    assert stages['question'].model_id == 'question-model'
    assert stages['think'].prompt_version == 'think.v2.sha256'
    assert stages['answer'].parameters == {'temperature': 0.3}


def test_sharegpt_exporter_emits_one_user_and_assistant_turn() -> None:
    record = SftShareGptExporter.to_records([_sample()])[0]
    assert [message['from'] for message in record['conversations']] == ['system', 'human', 'gpt']


@pytest.mark.parametrize(
    ('instruction', 'expected_turns', 'expected_system'),
    [
        ('', ['human', 'gpt'], None),
        (' \t\n ', ['human', 'gpt'], None),
        (' 按模板回答。 ', ['system', 'human', 'gpt'], ' 按模板回答。 '),
    ],
    ids=['empty', 'whitespace-only', 'nonblank'],
)
def test_sharegpt_export_omits_only_blank_system_instructions(
    instruction: str, expected_turns: list[str], expected_system: str | None
) -> None:
    sample = _sample(instruction=instruction)
    record = SftShareGptExporter.to_records([sample])[0]
    assert [message['from'] for message in record['conversations']] == expected_turns
    if expected_system is None:
        assert all(message['from'] != 'system' for message in record['conversations'])
    else:
        assert record['conversations'][0]['value'] == expected_system
    assert record['metadata']['schema_version'] == SftShareGptExporter.schema_version

    content = SftShareGptExporter.to_jsonl([sample]).encode('utf-8')
    exported_record = read_sharegpt_jsonl(content)[0]
    assert exported_record['conversations'] == record['conversations']
    validate_export_content('sharegpt', content)


def test_jsonl_readers_round_trip_real_export_bytes() -> None:
    sample = _sample()
    alpaca = SftAlpacaExporter.to_jsonl([sample]).encode('utf-8')
    sharegpt = SftShareGptExporter.to_jsonl([sample]).encode('utf-8')

    assert read_alpaca_jsonl(alpaca)[0]['metadata']['sample_id'] == sample.sample_id
    assert read_sharegpt_jsonl(sharegpt)[0]['conversations'][-1]['from'] == 'gpt'
    validate_export_content('alpaca', alpaca)
    validate_export_content('sharegpt', sharegpt)


@pytest.mark.parametrize(
    ('exporter', 'reader', 'sample'),
    [
        (SftAlpacaExporter, read_alpaca_jsonl, _sample),
        (SftShareGptExporter, read_sharegpt_jsonl, _sample),
        (DpoExporter, read_dpo_jsonl, _dpo_sample),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_accept_current_and_legacy_schema_versions(
    exporter: Any,
    reader: Callable[..., list[dict[str, Any]]],
    sample: Callable[[], DatasetSample],
) -> None:
    record = exporter.to_records([sample()])[0]
    for version in exporter.readable_schema_versions:
        record['metadata']['schema_version'] = version
        assert reader(_jsonl(record))[0]['metadata']['schema_version'] == version
    record['metadata']['schema_version'] = 'unknown.schema.v0'
    with pytest.raises(DatasetValidationError, match='metadata.schema_version'):
        reader(_jsonl(record))


def test_jsonl_readers_accept_crlf_and_reject_multiline_records() -> None:
    samples = [_sample(), _sample(sample_id='sample-2')]
    crlf = SftAlpacaExporter.to_jsonl(samples).replace('\n', '\r\n').encode('utf-8')
    assert [row['metadata']['sample_id'] for row in read_alpaca_jsonl(crlf)] == [
        'sample-1',
        'sample-2',
    ]

    multiline = json.dumps(
        SftAlpacaExporter.to_records([samples[0]])[0], ensure_ascii=False, indent=2
    )
    with pytest.raises(DatasetValidationError, match='line 1 is not valid JSON'):
        read_alpaca_jsonl(multiline)


@pytest.mark.parametrize(
    ('reader', 'content', 'match'),
    [
        (
            read_alpaca_jsonl,
            '{"instruction":"a","instruction":"b"}',
            'duplicate JSON key',
        ),
        (
            read_sharegpt_jsonl,
            '{"conversations":[],"metadata":{"a":1,"a":2}}',
            'duplicate JSON key',
        ),
        (read_dpo_jsonl, '{"prompt":"a","metadata":{"a":1,"a":2}}', 'duplicate JSON key'),
        (read_alpaca_jsonl, '{"metadata":{"value":NaN}}', 'non-finite JSON number'),
        (
            read_sharegpt_jsonl,
            '{"metadata":{"value":Infinity}}',
            'non-finite JSON number',
        ),
        (read_dpo_jsonl, '{"metadata":{"value":-Infinity}}', 'non-finite JSON number'),
        (read_alpaca_jsonl, '{"metadata":{"value":1e999}}', 'non-finite JSON number'),
        (read_dpo_jsonl, '{"metadata":{"value":-1e999}}', 'non-finite JSON number'),
    ],
)
def test_jsonl_readers_share_strict_json_decoding(
    reader: Callable[[bytes | str], list[dict[str, Any]]],
    content: str,
    match: str,
) -> None:
    with pytest.raises(DatasetValidationError, match=match):
        reader(content)


@pytest.mark.parametrize('line_ending', ['\n', '\r\n'])
@pytest.mark.parametrize(
    ('bad_line', 'match'),
    [
        ('{"instruction":', 'line 4 is not valid JSON'),
        (
            '{"instruction":"a","instruction":"b"}',
            'line 4 has duplicate JSON keys',
        ),
        (
            '{"metadata":{"value":NaN}}',
            'line 4 contains a non-finite JSON number',
        ),
        ('[]', 'line 4 must be a JSON object'),
    ],
)
def test_jsonl_readers_report_physical_line_numbers(
    line_ending: str, bad_line: str, match: str
) -> None:
    content = line_ending.join(
        ['{"instruction":"a","input":"b","output":"c","metadata":{}}', '', '   ', bad_line]
    ).encode('utf-8')
    with pytest.raises(DatasetValidationError, match=match):
        read_alpaca_jsonl(content)


def test_jsonl_readers_reject_invalid_utf8_with_dataset_error() -> None:
    with pytest.raises(DatasetValidationError, match='UTF-8'):
        read_alpaca_jsonl(b'\xff')


def _mutate_metadata(record: dict[str, Any], mutate: Callable[[dict[str, Any]], None]) -> None:
    mutate(record['metadata'])


def _replace_generation_stages(metadata: dict[str, Any], value: Any) -> None:
    metadata['provenance']['generation_stages'] = value


def _move_generation_stages_to_json(metadata: dict[str, Any]) -> None:
    provenance = metadata['provenance']
    provenance['generation_stages_json'] = json.dumps(provenance.pop('generation_stages'))


@pytest.mark.parametrize(
    ('format_name', 'make_record', 'reader'),
    [
        ('alpaca', lambda: SftAlpacaExporter.to_records([_sample()])[0], read_alpaca_jsonl),
        (
            'sharegpt',
            lambda: SftShareGptExporter.to_records([_sample()])[0],
            read_sharegpt_jsonl,
        ),
        ('dpo', lambda: DpoExporter.to_records([_dpo_sample()])[0], read_dpo_jsonl),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
@pytest.mark.parametrize(
    ('mutate', 'match'),
    [
        (
            lambda record: _mutate_metadata(
                record, lambda metadata: metadata.update({'evidence_refs': []})
            ),
            'at least one evidence reference',
        ),
        (
            lambda record: _mutate_metadata(
                record, lambda metadata: metadata.update({'evidence_refs': ['not-an-object']})
            ),
            'evidence reference must be an object',
        ),
        (
            lambda record: _mutate_metadata(
                record,
                lambda metadata: metadata.update(
                    {'evidence_refs': [{'kind': 'document_chunk', 'source_id': 'source'}]}
                ),
            ),
            'must identify a document page or scenario field',
        ),
        (
            lambda record: _mutate_metadata(
                record, lambda metadata: metadata.update({'provenance': None})
            ),
            'provenance must be an object',
        ),
        (
            lambda record: _mutate_metadata(
                record, lambda metadata: metadata['provenance'].pop('graph_version')
            ),
            'provenance graph_version must not be blank',
        ),
        (
            lambda record: _mutate_metadata(
                record, lambda metadata: metadata['provenance'].pop('generation_stages')
            ),
            'provenance generation_stages is required',
        ),
        (
            lambda record: _mutate_metadata(record, _move_generation_stages_to_json),
            'provenance generation_stages is required',
        ),
        (
            lambda record: _mutate_metadata(
                record,
                lambda metadata: _replace_generation_stages(
                    metadata,
                    '{"question": {"model_id": "m", "prompt_version": "p"}}',
                ),
            ),
            'generation_stages must encode an object',
        ),
        (
            lambda record: _mutate_metadata(
                record,
                lambda metadata: _replace_generation_stages(
                    metadata, {'question': {'model_id': 'm', 'prompt_version': 'p'}}
                ),
            ),
            'generation_stages must include question and answer',
        ),
        (
            lambda record: _mutate_metadata(
                record,
                lambda metadata: _replace_generation_stages(
                    metadata,
                    {
                        'question': {'model_id': '', 'prompt_version': 'p'},
                        'answer': {'model_id': 'm', 'prompt_version': 'p'},
                    },
                ),
            ),
            'generation stages require model_id and prompt_version',
        ),
        (
            lambda record: _mutate_metadata(
                record, lambda metadata: metadata.update({'include_think': 1})
            ),
            'include_think must be a boolean',
        ),
        (
            lambda record: _mutate_metadata(record, lambda metadata: metadata.pop('include_think')),
            'include_think must be a boolean',
        ),
        (
            lambda record: record.update({'unexpected': True}),
            'unexpected fields',
        ),
    ],
    ids=[
        'empty-evidence',
        'untyped-evidence',
        'evidence-without-provenance',
        'null-provenance',
        'missing-provenance-field',
        'missing-generation-stages',
        'string-generation-stages',
        'non-object-generation-stages',
        'incomplete-generation-stages',
        'blank-stage-model',
        'non-boolean-include-think',
        'missing-include-think',
        'unexpected-record-field',
    ],
)
def test_jsonl_readers_and_export_validation_reject_unverified_metadata(
    format_name: str,
    make_record: Callable[[], dict[str, Any]],
    reader: Callable[[bytes], list[dict[str, Any]]],
    mutate: Callable[[dict[str, Any]], None],
    match: str,
) -> None:
    record = make_record()
    mutate(record)
    content = _jsonl(record)

    with pytest.raises(DatasetValidationError, match=match):
        reader(content)
    with pytest.raises(DatasetValidationError, match=match):
        validate_export_content(format_name, content)


@pytest.mark.parametrize('instruction', ['', '   ', '\t\n'])
def test_alpaca_export_keeps_blank_instruction_empty_and_reader_allows_it_with_input(
    instruction: str,
) -> None:
    sample = _sample(instruction=instruction)
    record = SftAlpacaExporter.to_records([sample])[0]
    assert record['instruction'] == ''

    content = SftAlpacaExporter.to_jsonl([sample]).encode('utf-8')
    assert read_alpaca_jsonl(content)[0]['instruction'] == ''
    validate_export_content('alpaca', content)

    both_empty = json.loads(content)
    both_empty['input'] = ''
    with pytest.raises(DatasetValidationError, match='non-empty instruction or input'):
        read_alpaca_jsonl(_jsonl(both_empty))


def test_alpaca_export_instruction_override_applies_to_every_record() -> None:
    samples = [
        _sample(instruction=''),
        _sample(sample_id='sample-2', instruction='样本自己的指令。'),
    ]
    override = 'Answer from the supplied evidence.'

    records = SftAlpacaExporter.to_records(samples, instruction=override)

    assert [record['instruction'] for record in records] == [override, override]
    content = SftAlpacaExporter.to_jsonl(samples, instruction=override).encode('utf-8')
    assert [record['instruction'] for record in read_alpaca_jsonl(content)] == [override, override]
    with pytest.raises(DatasetValidationError, match='instruction override must not be empty'):
        SftAlpacaExporter.to_records(samples, instruction='   ')


def test_llamafactory_sft_instruction_override_reaches_packaged_records() -> None:
    override = 'Explicit packaged instruction.'
    package = LlamaFactorySftExporter.to_zip_bytes([_sample(instruction='')], instruction=override)

    raw = _llamafactory_jsonl_records(_llamafactory_payloads(package)['data.jsonl'])[0]
    assert raw['instruction'] == override
    assert read_llamafactory_sft_zip(package)[0]['instruction'] == override


def test_duplicate_projection_uses_the_alpaca_instruction_override() -> None:
    samples = [
        _sample(sample_id='sample-1', instruction='第一条指令。'),
        _sample(sample_id='sample-2', instruction='第二条指令。'),
    ]

    assert (
        duplicate_training_content_groups(samples, format_name='alpaca', include_think=True) == []
    )
    groups = duplicate_training_content_groups(
        samples, format_name='alpaca', include_think=True, instruction='统一指令。'
    )
    assert [sample_ids for _, sample_ids in groups] == [['sample-1', 'sample-2']]


def test_sharegpt_reader_preserves_optional_system_turn() -> None:
    sample = _sample(instruction='')
    record = SftShareGptExporter.to_records([sample])[0]
    assert [message['from'] for message in record['conversations']] == ['human', 'gpt']

    content = SftShareGptExporter.to_jsonl([sample]).encode('utf-8')
    assert read_sharegpt_jsonl(content) == [record]
    validate_export_content('sharegpt', content)


def test_dpo_reader_preserves_absent_system_and_validates_present_value() -> None:
    content = DpoExporter.to_jsonl([_dpo_sample()]).encode('utf-8')

    without_system = json.loads(content)
    without_system.pop('system')
    assert 'system' not in read_dpo_jsonl(_jsonl(without_system))[0]
    validate_export_content('dpo', _jsonl(without_system))

    null_system = json.loads(content)
    null_system['system'] = None
    assert read_dpo_jsonl(_jsonl(null_system))[0]['system'] is None

    string_system = json.loads(content)
    string_system['system'] = '系统说明'
    assert read_dpo_jsonl(_jsonl(string_system))[0]['system'] == '系统说明'

    for invalid_system in (1, [], {}):
        invalid = json.loads(content)
        invalid['system'] = invalid_system
        with pytest.raises(DatasetValidationError, match='system must be a string or null'):
            read_dpo_jsonl(_jsonl(invalid))

    for blank_system in ('', ' ', ' \t\n '):
        blank = json.loads(content)
        blank['system'] = blank_system
        with pytest.raises(DatasetValidationError, match='system must not be blank'):
            read_dpo_jsonl(_jsonl(blank))


@pytest.mark.parametrize('schema_version', DpoExporter.legacy_schema_versions)
def test_dpo_reader_normalizes_blank_system_in_legacy_schema_versions(
    schema_version: str,
) -> None:
    record = DpoExporter.to_records([_dpo_sample()])[0]
    record['metadata']['schema_version'] = schema_version
    record['system'] = ' \t\n '

    assert read_dpo_jsonl(_jsonl(record))[0]['system'] is None
    assert read_llamafactory_dpo_zip(_llamafactory_v1_zip([record], dpo=True))[0]['system'] is None


@pytest.mark.parametrize(
    ('instruction', 'expected_system'),
    [
        ('', None),
        (' \t\n ', None),
        (' 系统说明 ', ' 系统说明 '),
    ],
    ids=['empty', 'whitespace-only', 'nonblank'],
)
def test_dpo_export_normalizes_blank_system_instructions(
    instruction: str, expected_system: str | None
) -> None:
    sample = _dpo_sample(instruction=instruction)
    record = DpoExporter.to_records([sample])[0]
    assert record['system'] == expected_system

    content = DpoExporter.to_jsonl([sample]).encode('utf-8')
    assert read_dpo_jsonl(content) == [record]
    validate_export_content('dpo', content)

    zip_bytes = LlamaFactoryDpoExporter.to_zip_bytes([sample])
    raw = _llamafactory_jsonl_records(_llamafactory_payloads(zip_bytes)['data.jsonl'])
    assert raw[0]['system'] == (expected_system or '')
    assert read_llamafactory_dpo_zip(zip_bytes) == [record]


def test_llamafactory_dpo_reader_rejects_blank_system_values() -> None:
    zip_bytes = LlamaFactoryDpoExporter.to_zip_bytes([_dpo_sample()])
    payloads = _llamafactory_payloads(zip_bytes)
    dataset_info = json.loads(payloads['dataset_info.json'])
    raw = _llamafactory_jsonl_records(payloads['data.jsonl'])
    for blank_system in (' ', ' \t\n '):
        records = copy.deepcopy(raw)
        records[0]['system'] = blank_system
        with pytest.raises(DatasetValidationError, match='system must not be blank'):
            read_llamafactory_dpo_zip(_llamafactory_v2_zip(records, dataset_info))

    # '' is LLaMA-Factory's v2 no-system sentinel in its string column ...
    records = copy.deepcopy(raw)
    records[0]['system'] = ''
    assert (
        read_llamafactory_dpo_zip(_llamafactory_v2_zip(records, dataset_info))[0]['system'] is None
    )

    # ... but a legacy data.json package stores canonical DPO records, where a
    # blank string is not a valid system value (null is the absent marker).
    legacy_records = DpoExporter.to_records([_dpo_sample()])
    legacy_records[0]['system'] = ''
    with pytest.raises(DatasetValidationError, match='system must not be blank'):
        read_llamafactory_dpo_zip(_llamafactory_v1_zip(legacy_records, dpo=True))

    legacy_absent = DpoExporter.to_records([_dpo_sample(instruction='')])
    assert legacy_absent[0]['system'] is None
    assert read_llamafactory_dpo_zip(_llamafactory_v1_zip(legacy_absent, dpo=True)) == legacy_absent


@pytest.mark.parametrize('schema_version', DpoExporter.legacy_schema_versions)
def test_llamafactory_v2_dpo_reader_normalizes_blank_system_for_legacy_schema(
    schema_version: str,
) -> None:
    zip_bytes = LlamaFactoryDpoExporter.to_zip_bytes([_dpo_sample()])
    payloads = _llamafactory_payloads(zip_bytes)
    dataset_info = json.loads(payloads['dataset_info.json'])
    records = _llamafactory_jsonl_records(payloads['data.jsonl'])
    records[0]['system'] = ' '
    metadata = json.loads(records[0]['metadata_json'])
    metadata['schema_version'] = schema_version
    records[0]['metadata_json'] = json.dumps(metadata, ensure_ascii=False)

    assert (
        read_llamafactory_dpo_zip(_llamafactory_v2_zip(records, dataset_info))[0]['system'] is None
    )


def test_llamafactory_dpo_zip_still_requires_the_system_column() -> None:
    records = DpoExporter.to_records([_dpo_sample()])
    records[0].pop('system')

    with pytest.raises(DatasetValidationError, match='system must be a string or null'):
        read_llamafactory_dpo_zip(_llamafactory_v1_zip(records, dpo=True))


def test_llamafactory_zip_entry_points_reject_unverified_metadata() -> None:
    sft_zip = LlamaFactorySftExporter.to_zip_bytes([_sample()])
    sft_payloads = _llamafactory_payloads(sft_zip)
    sft_info = json.loads(sft_payloads['dataset_info.json'])
    sft_raw = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])
    sft_metadata = json.loads(sft_raw[0]['metadata_json'])
    sft_metadata['evidence_refs'] = []
    sft_raw[0]['metadata_json'] = json.dumps(
        sft_metadata, ensure_ascii=False, separators=(',', ':')
    )
    tampered_sft = _llamafactory_v2_zip(sft_raw, sft_info)
    with pytest.raises(DatasetValidationError, match='at least one evidence reference'):
        read_llamafactory_sft_zip(tampered_sft)
    with pytest.raises(DatasetValidationError, match='at least one evidence reference'):
        validate_export_content('llamafactory_sft', tampered_sft)

    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([_dpo_sample()])
    dpo_payloads = _llamafactory_payloads(dpo_zip)
    dpo_info = json.loads(dpo_payloads['dataset_info.json'])
    dpo_raw = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])
    dpo_metadata = json.loads(dpo_raw[0]['metadata_json'])
    dpo_metadata['provenance'] = None
    dpo_raw[0]['metadata_json'] = json.dumps(
        dpo_metadata, ensure_ascii=False, separators=(',', ':')
    )
    tampered_dpo = _llamafactory_v2_zip(dpo_raw, dpo_info)
    with pytest.raises(DatasetValidationError, match='provenance must be an object'):
        read_llamafactory_dpo_zip(tampered_dpo)
    with pytest.raises(DatasetValidationError, match='provenance must be an object'):
        validate_export_content('llamafactory_dpo', tampered_dpo)

    legacy_records = SftAlpacaExporter.to_records([_sample()])
    legacy_records[0]['metadata']['include_think'] = 'yes'
    legacy_zip = _llamafactory_v1_zip(legacy_records, dpo=False)
    with pytest.raises(DatasetValidationError, match='include_think must be a boolean'):
        read_llamafactory_sft_zip(legacy_zip)
    with pytest.raises(DatasetValidationError, match='include_think must be a boolean'):
        validate_export_content('llamafactory_sft', legacy_zip)


def _docx_part_evidence() -> EvidenceRef:
    return EvidenceRef(
        kind='document_chunk',
        source_id='corpus:book:docx-parts',
        document_id='book',
        source_locators=(
            SourceLocator(
                kind='paragraph',
                block_start=1,
                block_end=2,
                char_start=0,
                char_end=12,
                part_path='word/header1.xml',
                part_role='header',
            ),
            SourceLocator(
                kind='paragraph',
                block_start=3,
                block_end=4,
                part_path='word/footnotes.xml',
                part_role='footnote',
            ),
        ),
    )


@pytest.mark.parametrize(
    ('format_name', 'export', 'reader', 'make_sample'),
    [
        (
            'alpaca',
            SftAlpacaExporter.to_jsonl,
            read_alpaca_jsonl,
            lambda: _sample(evidence=[_docx_part_evidence()]),
        ),
        (
            'sharegpt',
            SftShareGptExporter.to_jsonl,
            read_sharegpt_jsonl,
            lambda: _sample(evidence=[_docx_part_evidence()]),
        ),
        (
            'dpo',
            DpoExporter.to_jsonl,
            read_dpo_jsonl,
            lambda: _dpo_sample(evidence=[_docx_part_evidence()]),
        ),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_accept_canonical_docx_part_locators(
    format_name: str,
    export: Callable[[list[DatasetSample]], str],
    reader: Callable[[bytes], list[dict[str, Any]]],
    make_sample: Callable[[], DatasetSample],
) -> None:
    content = export([make_sample()]).encode('utf-8')

    records = reader(content)
    locators = records[0]['metadata']['evidence_refs'][0]['source_locators']
    assert [(locator['part_path'], locator['part_role']) for locator in locators] == [
        ('word/header1.xml', 'header'),
        ('word/footnotes.xml', 'footnote'),
    ]
    validate_export_content(format_name, content)


@pytest.mark.parametrize(
    'mutation',
    [
        {'part_role': None},
        {'part_path': None},
        {'part_role': 'footer'},
        {'part_path': 'word/header.xml'},
        {'part_role': 'body'},
        {'part_role': 1},
        {'part_path': 'x' * 201},
    ],
    ids=[
        'path-without-role',
        'role-without-path',
        'role-path-mismatch',
        'non-canonical-path',
        'unsupported-role',
        'non-string-role',
        'overlong-path',
    ],
)
def test_jsonl_readers_reject_inconsistent_docx_part_locators(
    mutation: dict[str, Any],
) -> None:
    record = SftAlpacaExporter.to_records([_sample(evidence=[_docx_part_evidence()])])[0]
    record['metadata']['evidence_refs'][0]['source_locators'][0].update(mutation)
    content = _jsonl(record)

    with pytest.raises(DatasetValidationError, match='invalid typed locator'):
        read_alpaca_jsonl(content)
    with pytest.raises(DatasetValidationError, match='invalid typed locator'):
        validate_export_content('alpaca', content)


@pytest.mark.parametrize(
    'mutation',
    [
        {'kind': ['paragraph']},
        {'kind': {'paragraph': True}},
        {'kind': 1},
        {'kind': None},
        {'block_start': '1', 'block_end': 2},
        {'block_start': True, 'block_end': 2},
        {'page_start': True, 'page_end': 2},
        {'char_start': 1.0, 'char_end': 2},
        {'section_path': 'Chapter 1'},
        {'table_index': '1'},
        {'row_index': -1},
        {'enrichment_model_ids': [1]},
    ],
    ids=[
        'list-kind',
        'object-kind',
        'integer-kind',
        'null-kind',
        'string-block-start',
        'boolean-block-start',
        'boolean-page-start',
        'float-char-start',
        'string-section-path',
        'string-table-index',
        'negative-row-index',
        'non-string-enrichment-model',
    ],
)
def test_jsonl_readers_reject_locator_field_type_errors_as_dataset_errors(
    mutation: dict[str, Any],
) -> None:
    record = SftAlpacaExporter.to_records([_sample(evidence=[_docx_part_evidence()])])[0]
    record['metadata']['evidence_refs'][0]['source_locators'][0].update(mutation)
    content = _jsonl(record)

    with pytest.raises(DatasetValidationError, match='invalid typed locator'):
        read_alpaca_jsonl(content)
    with pytest.raises(DatasetValidationError, match='invalid typed locator'):
        validate_export_content('alpaca', content)


@pytest.mark.parametrize(
    'kind',
    ['document_chunk', 'graph_node', 'graph_edge', 'episode', 'scenario_field'],
)
def test_jsonl_reader_accepts_every_evidence_kind_declared_by_the_contract(kind: str) -> None:
    record = SftAlpacaExporter.to_records([_sample(evidence=[_docx_part_evidence()])])[0]
    record['metadata']['evidence_refs'][0]['kind'] = kind

    exported = read_alpaca_jsonl(_jsonl(record))
    assert exported[0]['metadata']['evidence_refs'][0]['kind'] == kind


def test_jsonl_reader_roundtrips_root_and_empty_key_scenario_paths() -> None:
    evidence = [
        EvidenceRef(
            kind='scenario_field',
            source_id='scenario-field:root',
            field_path='#',
            excerpt='{}',
        ),
        EvidenceRef(
            kind='scenario_field',
            source_id='scenario-field:empty-key',
            field_path='/',
            excerpt='"empty-key-child"',
        ),
    ]
    record = SftAlpacaExporter.to_records([_sample(evidence=evidence)])[0]

    exported = read_alpaca_jsonl(_jsonl(record))

    assert [reference['field_path'] for reference in exported[0]['metadata']['evidence_refs']] == [
        '#',
        '/',
    ]


@pytest.mark.parametrize(
    'kind',
    ['made_up', 'DOCUMENT_CHUNK', ['document_chunk'], {'document_chunk': True}, 1, None],
)
def test_jsonl_reader_rejects_undeclared_evidence_kinds(kind: Any) -> None:
    record = SftAlpacaExporter.to_records([_sample(evidence=[_docx_part_evidence()])])[0]
    record['metadata']['evidence_refs'][0]['kind'] = kind

    with pytest.raises(DatasetValidationError, match='evidence reference kind must be one of'):
        read_alpaca_jsonl(_jsonl(record))


@pytest.mark.parametrize(
    'parameters',
    ['not-an-object', [], None, 1, True],
    ids=['string', 'list', 'null', 'integer', 'boolean'],
)
def test_jsonl_reader_rejects_non_object_generation_stage_parameters(
    parameters: Any,
) -> None:
    record = SftAlpacaExporter.to_records([_sample()])[0]
    record['metadata']['provenance']['generation_stages']['question']['parameters'] = parameters
    content = _jsonl(record)

    with pytest.raises(DatasetValidationError, match='parameters must be an object'):
        read_alpaca_jsonl(content)
    with pytest.raises(DatasetValidationError, match='parameters must be an object'):
        validate_export_content('alpaca', content)


def test_grpo_reader_rejects_non_object_generation_stage_parameters() -> None:
    pytest.importorskip('pyarrow')
    row = GrpoExporter.to_rows([_grpo_sample()])[0]
    stages = json.loads(row['provenance']['generation_stages_json'])
    stages['question']['parameters'] = 'not-an-object'
    row['provenance']['generation_stages_json'] = json.dumps(stages)

    with pytest.raises(DatasetValidationError, match='parameters must be an object'):
        read_grpo_parquet(_parquet_with_rows([row]))


def test_jsonl_reader_preserves_empty_and_parameterless_generation_stages() -> None:
    record = SftAlpacaExporter.to_records([_sample()])[0]
    provenance = record['metadata']['provenance']

    provenance['generation_stages'] = {}
    assert read_alpaca_jsonl(_jsonl(record))[0]['metadata']['provenance']['generation_stages'] == {}

    provenance['generation_stages'] = {
        'question': {'model_id': 'question-model', 'prompt_version': 'question.v1'},
        'answer': {'model_id': 'answer-model', 'prompt_version': 'answer.v1'},
    }
    stages = read_alpaca_jsonl(_jsonl(record))[0]['metadata']['provenance']['generation_stages']
    assert set(stages) == {'question', 'answer'}


def test_jsonl_reader_accepts_arbitrary_json_generation_stage_parameter_values() -> None:
    parameters = {
        'nested': {'items': [1, None, True, '文字'], 'empty': {}},
        'flag': False,
        'count': 0,
    }
    record = SftAlpacaExporter.to_records([_with_provenance_parameters(_sample(), parameters)])[0]

    stages = read_alpaca_jsonl(_jsonl(record))[0]['metadata']['provenance']['generation_stages']
    assert stages['question']['parameters'] == parameters


@pytest.mark.parametrize(
    'export',
    [
        pytest.param(SftAlpacaExporter.to_records, id='alpaca-records'),
        pytest.param(SftAlpacaExporter.to_jsonl, id='alpaca-jsonl'),
        pytest.param(SftShareGptExporter.to_records, id='sharegpt-records'),
        pytest.param(SftShareGptExporter.to_jsonl, id='sharegpt-jsonl'),
        pytest.param(GrpoExporter.to_rows, id='grpo-rows'),
        pytest.param(GrpoExporter.to_parquet_bytes, id='grpo-parquet'),
        pytest.param(DpoExporter.to_records, id='dpo-records'),
        pytest.param(DpoExporter.to_jsonl, id='dpo-jsonl'),
        pytest.param(LlamaFactorySftExporter.to_zip_bytes, id='llamafactory-sft-zip'),
        pytest.param(LlamaFactoryDpoExporter.to_zip_bytes, id='llamafactory-dpo-zip'),
    ],
)
@pytest.mark.parametrize(
    'make_empty_samples',
    [lambda: [], lambda: iter(())],
    ids=['empty-list', 'empty-iterator'],
)
def test_all_exporters_reject_empty_sample_inputs(
    export: Callable[..., Any], make_empty_samples: Callable[[], Any]
) -> None:
    with pytest.raises(DatasetValidationError, match='at least one sample'):
        export(make_empty_samples())


def test_exporters_keep_nonempty_iterator_and_approval_contracts() -> None:
    assert len(SftAlpacaExporter.to_records(iter([_sample()]))) == 1
    assert len(SftShareGptExporter.to_records(iter([_sample()]))) == 1
    assert len(GrpoExporter.to_rows(iter([_grpo_sample()]))) == 1
    assert len(DpoExporter.to_records(iter([_dpo_sample()]))) == 1
    assert LlamaFactorySftExporter.to_zip_bytes(iter([_sample()]))
    assert LlamaFactoryDpoExporter.to_zip_bytes(iter([_dpo_sample()]))
    with pytest.raises(DatasetValidationError, match='at least one sample'):
        SftAlpacaExporter.to_jsonl(iter(()), require_approved=False)
    pending = _sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError, match='status must be approved'):
        SftAlpacaExporter.to_records(iter([pending]))
    without_evidence = _sample(evidence=[])
    with pytest.raises(DatasetValidationError, match='evidence reference is required'):
        SftAlpacaExporter.to_records(iter([without_evidence]))


def test_duplicate_training_content_groups_name_samples_in_export_order() -> None:
    first = _sample()
    second = first.model_copy(update={'sample_id': 'sample-2', 'task_id': 'task-2'})
    third = first.model_copy(update={'sample_id': 'sample-3'})
    distinct = first.model_copy(update={'sample_id': 'sample-4', 'answer': '另一个答案。'})

    groups = duplicate_training_content_groups(
        [first, distinct, second, third], format_name='alpaca', include_think=True
    )

    assert [sample_ids for _, sample_ids in groups] == [['sample-1', 'sample-2', 'sample-3']]
    message = duplicate_training_content_message(groups)
    assert message.count('sha256') == 1
    for sample_id in ('sample-1', 'sample-2', 'sample-3'):
        assert f"'{sample_id}'" in message
    assert 'sample-4' not in message


def test_duplicate_training_content_ignores_identity_and_generation_metadata() -> None:
    first = _sample()
    second = first.model_copy(
        update={
            'sample_id': 'sample-2',
            'task_id': 'task-2',
            'metadata': {'generated_at': '2026-12-22T00:00:00+00:00'},
            'review_reason': '已复核。',
        }
    )

    groups = duplicate_training_content_groups(
        [first, second], format_name='alpaca', include_think=True
    )

    assert [sample_ids for _, sample_ids in groups] == [['sample-1', 'sample-2']]


def test_duplicate_training_content_respects_rendered_think() -> None:
    first = _sample()
    second = first.model_copy(update={'sample_id': 'sample-2', 'think': '另一个推理过程。'})

    omitted = duplicate_training_content_groups(
        [first, second], format_name='alpaca', include_think=False
    )
    included = duplicate_training_content_groups(
        [first, second], format_name='alpaca', include_think=True
    )

    assert [sample_ids for _, sample_ids in omitted] == [['sample-1', 'sample-2']]
    assert included == []


@pytest.mark.parametrize('format_name', ['alpaca', 'sharegpt', 'llamafactory_sft'])
def test_duplicate_training_content_ignores_sft_scoring_only_fields(format_name: str) -> None:
    first = _grpo_sample()
    changed_completion = first.completions[0].model_copy(
        update={
            'reward': first.completions[0].reward.model_copy(
                update={'total': 0.8, 'dimensions': {'quality': 0.8}, 'rationale': 'changed'}
            )
        }
    )
    second = first.model_copy(
        update={
            'sample_id': 'sample-2',
            'completions': [changed_completion, *first.completions[1:]],
            'rubric': first.rubric.model_copy(update={'version': 'rubric-v2'}),
        }
    )

    groups = duplicate_training_content_groups(
        [first, second], format_name=format_name, include_think=True
    )

    assert [sample_ids for _, sample_ids in groups] == [['sample-1', 'sample-2']]


@pytest.mark.parametrize('format_name', ['dpo', 'llamafactory_dpo'])
def test_duplicate_training_content_ignores_dpo_unused_candidates_and_trace_data(
    format_name: str,
) -> None:
    first = _dpo_sample()
    unused = CandidateCompletion(
        completion_id='completion-c',
        answer='not selected',
        reward=RewardScore(
            total=0.5,
            dimensions={'quality': 0.5},
            rationale='Unused candidate rationale',
            reward_model_version='teacher-v1',
        ),
    )
    second = first.model_copy(
        update={
            'sample_id': 'sample-2',
            'metadata': {**first.metadata, 'preference_reason': 'changed'},
            'completions': [
                first.completions[0].model_copy(
                    update={
                        'reward': first.completions[0].reward.model_copy(
                            update={'rationale': 'changed rationale'}
                        )
                    }
                ),
                *first.completions[1:],
                unused,
            ],
        }
    )

    groups = duplicate_training_content_groups(
        [first, second], format_name=format_name, include_think=True
    )

    assert [sample_ids for _, sample_ids in groups] == [['sample-1', 'sample-2']]


def test_duplicate_training_content_keeps_grpo_training_and_reward_inputs() -> None:
    first = _grpo_sample()
    trace_only = first.model_copy(
        update={
            'sample_id': 'sample-2',
            'completions': [
                first.completions[0].model_copy(
                    update={
                        'completion_id': 'renamed',
                        'reward': first.completions[0].reward.model_copy(
                            update={'rationale': 'changed', 'reward_model_version': 'teacher-v2'}
                        ),
                    }
                ),
                *first.completions[1:],
            ],
        }
    )
    different_text = first.model_copy(
        update={
            'sample_id': 'sample-3',
            'completions': [
                first.completions[0].model_copy(update={'answer': '另一个候选答案'}),
                *first.completions[1:],
            ],
        }
    )
    different_reward = first.model_copy(
        update={
            'sample_id': 'sample-4',
            'completions': [
                first.completions[0].model_copy(
                    update={
                        'reward': first.completions[0].reward.model_copy(
                            update={'total': 0.8, 'dimensions': {'quality': 0.8}}
                        )
                    }
                ),
                *first.completions[1:],
            ],
        }
    )

    groups = duplicate_training_content_groups(
        [first, trace_only, different_text, different_reward],
        format_name='grpo',
        include_think=True,
    )

    assert [sample_ids for _, sample_ids in groups] == [['sample-1', 'sample-2']]


def test_duplicate_training_content_message_bounds_groups_and_ids() -> None:
    groups = [
        (f'digest-{index}', [f'sample-{index}-{item}' for item in range(15)]) for index in range(12)
    ]

    message = duplicate_training_content_message(groups)

    assert message.count('sha256') == 10
    assert "'sample-0-9'" in message
    assert "'sample-0-10'" not in message
    assert '5 more samples' in message
    assert '2 more groups' in message


def test_exporters_keep_samples_with_distinct_training_content() -> None:
    first = _sample()
    second = first.model_copy(update={'sample_id': 'sample-2', 'answer': '另一个答案。'})

    assert len(SftAlpacaExporter.to_records([first, second])) == 2


def _non_finite_dpo_sample(value: float) -> DatasetSample:
    metadata = {**_dpo_sample().metadata, 'invalid': {'nested': [value]}}
    return _dpo_sample(metadata=metadata)


@pytest.mark.parametrize(
    ('export', 'sample'),
    [
        (SftAlpacaExporter.to_jsonl, _sample(metadata={'invalid': float('nan')})),
        (
            SftShareGptExporter.to_jsonl,
            _sample(metadata={'invalid': [float('inf')]}),
        ),
        (DpoExporter.to_jsonl, _non_finite_dpo_sample(-float('inf'))),
        (
            LlamaFactorySftExporter.to_zip_bytes,
            _sample(metadata={'invalid': float('nan')}),
        ),
        (
            LlamaFactoryDpoExporter.to_zip_bytes,
            _non_finite_dpo_sample(float('inf')),
        ),
        (SftAlpacaExporter.to_records, _sample(metadata={'invalid': float('-inf')})),
    ],
)
def test_exporters_reject_non_finite_values_with_dataset_error(
    export: Callable[..., Any], sample: DatasetSample
) -> None:
    with pytest.raises(DatasetValidationError, match='non-finite JSON numbers'):
        export([sample])


def test_grpo_exporter_rejects_non_finite_provenance_parameters() -> None:
    sample = _grpo_sample()
    question = sample.provenance.generation_stages['question'].model_copy(
        update={'parameters': {'temperature': float('nan')}}
    )
    provenance = sample.provenance.model_copy(
        update={
            'generation_stages': {
                **sample.provenance.generation_stages,
                'question': question,
            }
        }
    )
    sample = sample.model_copy(update={'provenance': provenance})
    with pytest.raises(DatasetValidationError, match='non-finite JSON numbers'):
        GrpoExporter.to_rows([sample])
    with pytest.raises(DatasetValidationError, match='non-finite JSON numbers'):
        SftAlpacaExporter.to_jsonl([sample])


def test_unreviewed_samples_are_not_exported_by_default() -> None:
    sample = _sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError, match='status must be approved'):
        SftAlpacaExporter.to_records([sample])


def test_evidence_is_required_before_export() -> None:
    sample = _sample(evidence=[])
    with pytest.raises(DatasetValidationError, match='evidence reference is required'):
        SftAlpacaExporter.to_records([sample])


def test_export_requires_a_source_document_page_reference() -> None:
    sample = _sample(
        evidence=[EvidenceRef(kind='graph_edge', source_id='edge-without-source-page')]
    )
    with pytest.raises(DatasetValidationError, match='document page or scenario field'):
        SftAlpacaExporter.to_records([sample])


@pytest.mark.parametrize('marker', [False, None])
def test_export_does_not_require_simulated_marker(marker: bool | None) -> None:
    metadata = {} if marker is None else {'simulated': marker}
    sample = _sample(metadata=metadata)

    records = SftAlpacaExporter.to_records([sample])

    assert len(records) == 1


def test_every_evidence_reference_requires_provenance() -> None:
    sample = _sample(
        evidence=[
            EvidenceRef(
                kind='document_chunk',
                source_id='book:page:1',
                document_id='book',
                page_start=1,
                page_end=1,
            ),
            EvidenceRef(kind='graph_edge', source_id='unlocated-edge'),
        ]
    )

    with pytest.raises(DatasetValidationError, match='every evidence reference'):
        SftAlpacaExporter.to_records([sample])


def test_export_rejects_blank_evidence_source_before_serialization() -> None:
    sample = _sample(
        evidence=[
            EvidenceRef(
                kind='document_chunk',
                source_id='   ',
                document_id='book',
                page_start=1,
                page_end=1,
            )
        ]
    )

    with pytest.raises(DatasetValidationError, match='evidence reference requires source_id'):
        SftAlpacaExporter.to_records([sample])


def test_export_rejects_blank_provenance_fields_before_serialization() -> None:
    provenance = _sample().provenance.model_copy(update={'model_id': '   '})
    with pytest.raises(DatasetValidationError, match='provenance model_id must not be blank'):
        SftAlpacaExporter.to_records([_sample(provenance=provenance)])

    stage = (
        _sample()
        .provenance.generation_stages['question']
        .model_copy(update={'prompt_version': '   '})
    )
    provenance = _sample().provenance.model_copy(
        update={
            'generation_stages': {
                **_sample().provenance.generation_stages,
                'question': stage,
            }
        }
    )
    with pytest.raises(
        DatasetValidationError,
        match='provenance generation stage question requires model_id and prompt_version',
    ):
        SftAlpacaExporter.to_records([_sample(provenance=provenance)])


@pytest.mark.parametrize(
    ('reader', 'format_name'),
    [
        (read_alpaca_jsonl, 'Alpaca'),
        (read_sharegpt_jsonl, 'ShareGPT'),
        (read_dpo_jsonl, 'DPO'),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_reject_empty_export_artifacts(reader, format_name) -> None:
    for content in (b'', b'\n  \n'):
        with pytest.raises(DatasetValidationError, match=f'{format_name} export must contain'):
            reader(content)


@pytest.mark.parametrize(
    ('exporter', 'reader', 'sample'),
    [
        (SftAlpacaExporter, read_alpaca_jsonl, _sample),
        (SftShareGptExporter, read_sharegpt_jsonl, _sample),
        (DpoExporter, read_dpo_jsonl, _dpo_sample),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_bound_input_bytes_before_decoding(
    monkeypatch, exporter, reader, sample
) -> None:
    content = exporter.to_jsonl([sample()]).encode('utf-8')
    text = content.decode('utf-8')

    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', len(content))
    assert reader(content)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', len(content) - 1)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        reader(content)

    # The byte bound is checked before UTF-8 decoding.
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', 8)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        reader(b'\xff' * 9)

    # str input is bounded by the same limit, measured as UTF-8 bytes.
    encoded_length = len(text.encode('utf-8'))
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', encoded_length)
    assert reader(text)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', encoded_length - 1)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        reader(text)


def test_jsonl_reader_measures_str_input_by_utf8_bytes_not_characters(monkeypatch) -> None:
    text = json.dumps(SftAlpacaExporter.to_records([_sample()])[0], ensure_ascii=False)
    encoded_length = len(text.encode('utf-8'))
    # The fixture is multibyte: a character-count check passes where the byte
    # budget is already exhausted.
    assert len(text) < encoded_length

    # Small chunks force the counting path across chunk boundaries.
    monkeypatch.setattr(datasets_module, '_UTF8_COUNT_CHUNK_CHARS', 4)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', encoded_length)
    assert read_alpaca_jsonl(text)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', encoded_length - 1)
    assert len(text) <= encoded_length - 1
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        read_alpaca_jsonl(text)

    # Unpaired surrogates can appear in str input from JSON escapes; they are
    # measured as their three-byte generalized encoding instead of failing.
    assert datasets_module._utf8_length_exceeds('\ud800', 2)
    assert not datasets_module._utf8_length_exceeds('\ud800', 3)


@pytest.mark.parametrize(
    ('exporter', 'reader', 'sample'),
    [
        (SftAlpacaExporter, read_alpaca_jsonl, _sample),
        (SftShareGptExporter, read_sharegpt_jsonl, _sample),
        (DpoExporter, read_dpo_jsonl, _dpo_sample),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_preserve_imports_beyond_the_export_selection_limit(
    exporter, reader, sample
) -> None:
    # MAX_EXPORT_SAMPLES bounds one server-side export selection, not a public
    # reader, so a larger external artifact that fits the byte budget is valid.
    samples = [
        sample().model_copy(update={'sample_id': f'sample-{index}'}) for index in range(1001)
    ]
    content = exporter.to_jsonl(samples)

    assert len(reader(content)) == 1001


def test_grpo_keeps_each_candidate_paired_with_its_reward_and_rubric() -> None:
    sample = _sample(
        metadata={
            'teacher_scoring': {
                'actor': 'reviewer-1',
                'model_id': 'reward-1',
                'prompt_version': 'teacher-score.v1',
                'rubric_version': 'rubric-2',
                'evidence_sha256': 'a' * 64,
                'scored_at': '2026-12-18T08:00:00+00:00',
            }
        },
        rubric=Rubric(
            version='rubric-2',
            dimensions={'evidence': 'Evidence use'},
            weights={'evidence': 1.0},
            minimum_score=0.7,
        ),
        completions=[
            CandidateCompletion(
                completion_id='completion-a',
                answer='candidate A',
                reward=RewardScore(
                    total=0.9,
                    dimensions={'evidence': 0.9},
                    rationale='Strong evidence support.',
                    reward_model_version='reward-1',
                ),
            ),
            CandidateCompletion(
                completion_id='completion-b',
                answer='candidate B',
                reward=RewardScore(
                    total=0.3,
                    dimensions={'evidence': 0.3},
                    rationale='Incomplete evidence support.',
                    reward_model_version='reward-1',
                ),
            ),
        ],
    )

    row = GrpoExporter.to_rows([sample])[0]
    assert row['completions'][0]['text'] == 'candidate A'
    assert row['completions'][0]['reward']['total'] == 0.9
    assert row['completions'][1]['text'] == 'candidate B'
    assert row['completions'][1]['reward']['total'] == 0.3
    assert row['rubric']['version'] == 'rubric-2'


def test_grpo_parquet_keeps_rubric_rewards_and_evidence_as_typed_fields() -> None:
    from io import BytesIO

    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')

    sample = _sample(
        metadata={
            'teacher_scoring': {
                'actor': 'reviewer-1',
                'model_id': 'reward-1',
                'prompt_version': 'teacher-score.v1',
                'rubric_version': 'rubric-typed',
                'evidence_sha256': 'a' * 64,
                'scored_at': '2026-12-18T08:00:00+00:00',
            }
        },
        review_reason='Approved after checking source usage and review evidence.',
        evidence=[
            EvidenceRef(
                kind='graph_edge',
                source_id='edge-1',
                document_id='book',
                source_title='Public book',
                author='Source Author',
                source_url='https://sources.example/book',
                authorization_note='Authorized for offline training.',
                usage_note='Training and evaluation only.',
                page_start=2,
                page_end=2,
                source_locators=(
                    SourceLocator(
                        kind='pdf_page',
                        block_start=3,
                        block_end=3,
                        page_start=2,
                        page_end=2,
                        char_start=0,
                        char_end=12,
                        section_path=('Chapter 1', 'Section 2'),
                        table_index=1,
                        row_index=2,
                        enrichment_model_ids=('vision-v1',),
                    ),
                ),
                file_sha256='a' * 64,
                chunk_id='book:chunk:2',
                chunk_sha256='b' * 64,
                parser_version='pdf-parser-v1',
                chunking_strategy_version='recursive-boundaries-v2',
                enrichment_model_ids=('vision-v1',),
                episode_source_ids=('episode-1', 'episode-2'),
                relation_name='RELATES_TO',
                source_node_uuid='node-source',
                target_node_uuid='node-target',
            )
        ],
        rubric=Rubric(
            version='rubric-typed',
            dimensions={'evidence': 'Evidence use'},
            weights={'evidence': 1.0},
        ),
        completions=[
            CandidateCompletion(
                completion_id='completion-a',
                answer='candidate A',
                reward=RewardScore(
                    total=0.9,
                    dimensions={'evidence': 0.9},
                    rationale='Strong evidence support.',
                    reward_model_version='reward-1',
                ),
            )
        ],
    )

    table = parquet.read_table(BytesIO(GrpoExporter.to_parquet_bytes([sample])))
    rubric = table.column('rubric')[0].as_py()
    completion = table.column('completions')[0].as_py()[0]
    evidence = table.column('evidence_refs')[0].as_py()[0]

    assert rubric['version'] == 'rubric-typed'
    assert rubric['dimensions'] == [('evidence', 'Evidence use')]
    assert completion['reward']['total'] == 0.9
    assert completion['reward']['dimensions'] == [('evidence', 0.9)]
    assert evidence['document_id'] == 'book'
    assert evidence['author'] == 'Source Author'
    assert evidence['source_url'] == 'https://sources.example/book'
    assert evidence['authorization_note'] == 'Authorized for offline training.'
    assert evidence['usage_note'] == 'Training and evaluation only.'
    assert evidence['file_sha256'] == 'a' * 64
    assert evidence['chunk_id'] == 'book:chunk:2'
    assert evidence['chunk_sha256'] == 'b' * 64
    assert evidence['parser_version'] == 'pdf-parser-v1'
    assert evidence['chunking_strategy_version'] == 'recursive-boundaries-v2'
    assert evidence['enrichment_model_ids'] == ['vision-v1']
    assert evidence['episode_source_ids'] == ['episode-1', 'episode-2']
    assert evidence['relation_name'] == 'RELATES_TO'
    assert evidence['source_node_uuid'] == 'node-source'
    assert evidence['target_node_uuid'] == 'node-target'
    assert 'source_locators_json' not in evidence
    locator = evidence['source_locators'][0]
    assert locator['kind'] == 'pdf_page'
    assert locator['block_start'] == 3
    assert locator['block_end'] == 3
    assert locator['char_start'] == 0
    assert locator['char_end'] == 12
    assert locator['page_start'] == 2
    assert locator['page_end'] == 2
    assert locator['section_path'] == ['Chapter 1', 'Section 2']
    assert locator['table_index'] == 1
    assert locator['row_index'] == 2
    assert locator['enrichment_model_ids'] == ['vision-v1']
    locator_type = table.schema.field('evidence_refs').type.value_type.field('source_locators').type
    assert pa.types.is_list(locator_type)
    assert pa.types.is_struct(locator_type.value_type)
    assert locator_type.value_type.field('kind').type == pa.string()
    assert table.schema.metadata[b'schema_version'] == b'grpo.parquet.v9'
    assert table.column('review_reason')[0].as_py() == sample.review_reason
    provenance = table.column('provenance')[0].as_py()
    exported_stages = json.loads(provenance['generation_stages_json'])
    assert exported_stages['question']['model_id'] == 'question-model'
    assert exported_stages['answer']['parameters'] == {'temperature': 0.3}
    assert (
        table.schema.field('completions').type.value_type.field('reward').type.field('total').type
    )

    rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([sample]))
    assert rows[0]['sample_id'] == sample.sample_id
    assert rows[0]['evidence_refs'][0]['source_locators'][0]['page_start'] == 2
    assert rows[0]['evidence_refs'][0]['usage_note'] == 'Training and evaluation only.'
    assert rows[0]['review_reason'] == sample.review_reason
    validate_export_content('grpo', GrpoExporter.to_parquet_bytes([sample]))


def _docx_part_and_body_evidence() -> EvidenceRef:
    """Body locator plus every supported DOCX auxiliary part role."""

    return EvidenceRef(
        kind='document_chunk',
        source_id='corpus:book:docx-parts',
        document_id='book',
        source_locators=(
            SourceLocator(kind='paragraph', block_start=1, block_end=1, char_start=0, char_end=12),
            SourceLocator(
                kind='paragraph',
                block_start=2,
                block_end=2,
                char_start=0,
                char_end=12,
                part_path='word/header1.xml',
                part_role='header',
            ),
            SourceLocator(
                kind='paragraph',
                block_start=3,
                block_end=3,
                char_start=0,
                char_end=12,
                part_path='word/footer1.xml',
                part_role='footer',
            ),
            SourceLocator(
                kind='paragraph',
                block_start=4,
                block_end=4,
                char_start=0,
                char_end=12,
                part_path='word/footnotes.xml',
                part_role='footnote',
            ),
            SourceLocator(
                kind='paragraph',
                block_start=5,
                block_end=5,
                char_start=0,
                char_end=12,
                part_path='word/endnotes.xml',
                part_role='endnote',
            ),
        ),
    )


def test_grpo_parquet_preserves_docx_part_locator_fields() -> None:
    from io import BytesIO

    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')

    sample = _grpo_sample(evidence=[_docx_part_and_body_evidence()])
    content = GrpoExporter.to_parquet_bytes([sample])
    table = parquet.read_table(BytesIO(content))

    locator_struct = (
        table.schema.field('evidence_refs').type.value_type.field('source_locators').type.value_type
    )
    assert pa.types.is_struct(locator_struct)
    assert locator_struct.field('part_path').type == pa.string()
    assert locator_struct.field('part_role').type == pa.string()

    parquet_file = parquet.ParquetFile(BytesIO(content))
    assert parquet_file.metadata.num_row_groups == 1
    assert parquet_file.metadata.num_rows == 1
    assert 0 < len(content) <= datasets_module.GRPO_MAX_ARTIFACT_BYTES

    rows = read_grpo_parquet(content)
    locators = rows[0]['evidence_refs'][0]['source_locators']
    expected = [locator.model_dump(mode='json') for locator in sample.evidence[0].source_locators]
    # The body locator's JSON omits unset part fields; the typed Parquet column
    # carries explicit nulls for them in the successor schema.
    assert 'part_path' not in expected[0] and 'part_role' not in expected[0]
    assert locators[0]['part_path'] is None
    assert locators[0]['part_role'] is None
    assert {key: value for key, value in locators[0].items() if not key.startswith('part_')} == (
        expected[0]
    )
    assert locators[1:] == expected[1:]
    assert [(locator['part_path'], locator['part_role']) for locator in locators[1:]] == [
        ('word/header1.xml', 'header'),
        ('word/footer1.xml', 'footer'),
        ('word/footnotes.xml', 'footnote'),
        ('word/endnotes.xml', 'endnote'),
    ]
    validate_export_content('grpo', content)


_GRPO_V7_ARTIFACT = Path(__file__).parent / 'fixtures' / 'grpo_v7_c95cabe8.parquet.b64'
_GRPO_V8_ARTIFACT = Path(__file__).parent / 'fixtures' / 'grpo_v8_e507c615.parquet.b64'


def _historical_grpo_v7_artifact() -> bytes:
    """Genuine v7 Parquet bytes from the writer at c95cabe8, before part columns."""

    return base64.b64decode(_GRPO_V7_ARTIFACT.read_bytes())


def _historical_grpo_v8_artifact() -> bytes:
    """Genuine v8 Parquet bytes from the writer at e507c615, before per-reward links."""

    return base64.b64decode(_GRPO_V8_ARTIFACT.read_bytes())


def test_grpo_reader_accepts_historical_v7_artifact_without_part_fields() -> None:
    from io import BytesIO

    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    content = _historical_grpo_v7_artifact()

    table = parquet.read_table(BytesIO(content))
    assert table.schema.metadata[b'schema_version'] == b'grpo.parquet.v7'
    fixture_locator = (
        table.schema.field('evidence_refs').type.value_type.field('source_locators').type.value_type
    )
    assert pa.types.is_struct(fixture_locator)
    with pytest.raises(KeyError):
        fixture_locator.field('part_path')

    rows = read_grpo_parquet(content)
    locator = rows[0]['evidence_refs'][0]['source_locators'][0]
    assert locator['kind'] == 'paragraph'
    assert locator['section_path'] == ['Chapter 1']
    # v7 predates the typed part columns: legacy rows omit the keys entirely.
    assert 'part_path' not in locator
    assert 'part_role' not in locator
    validate_export_content('grpo', content)


def test_grpo_reader_accepts_historical_v8_artifact_without_reward_links() -> None:
    from io import BytesIO

    pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    content = _historical_grpo_v8_artifact()

    table = parquet.read_table(BytesIO(content))
    assert table.schema.metadata[b'schema_version'] == b'grpo.parquet.v8'
    completion_type = table.schema.field('completions').type.value_type
    reward_type = completion_type.field('reward').type
    with pytest.raises(KeyError):
        reward_type.field('completion_id')
    with pytest.raises(KeyError):
        completion_type.field('reward_status')

    rows = read_grpo_parquet(content)
    completion = rows[0]['completions'][0]
    assert completion['completion_id'] == 'completion-a'
    assert 'reward_status' not in completion
    assert completion['reward']['total'] == 0.9
    assert 'completion_id' not in completion['reward']
    locators = rows[0]['evidence_refs'][0]['source_locators']
    assert locators[1]['part_path'] == 'word/header1.xml'
    assert locators[1]['part_role'] == 'header'
    validate_export_content('grpo', content)


def test_grpo_reader_binds_schema_version_to_physical_schema() -> None:
    from io import BytesIO

    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')

    def _relabel(content: bytes, version: bytes) -> bytes:
        table = parquet.read_table(BytesIO(content))
        sink = pa.BufferOutputStream()
        parquet.write_table(table.replace_schema_metadata({b'schema_version': version}), sink)
        return sink.getvalue().to_pybytes()

    v7_content = _historical_grpo_v7_artifact()
    v8_content = _historical_grpo_v8_artifact()
    v9_content = GrpoExporter.to_parquet_bytes([_grpo_sample()])
    assert parquet.read_table(BytesIO(v9_content)).schema.metadata[b'schema_version'] == (
        b'grpo.parquet.v9'
    )

    # Neither a newer artifact relabeled as an older schema nor an older
    # artifact relabeled as a newer schema may pass: the declared version must
    # match the physical schema.
    for relabeled in (
        _relabel(v9_content, b'grpo.parquet.v8'),
        _relabel(v9_content, b'grpo.parquet.v7'),
        _relabel(v8_content, b'grpo.parquet.v9'),
        _relabel(v8_content, b'grpo.parquet.v7'),
        _relabel(v7_content, b'grpo.parquet.v9'),
        _relabel(v7_content, b'grpo.parquet.v8'),
    ):
        with pytest.raises(DatasetValidationError, match='schema'):
            read_grpo_parquet(relabeled)


def test_grpo_reader_rejects_invalid_arrow_field_types() -> None:
    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    table = pa.Table.from_pylist(
        [
            {
                'sample_id': 'sample-1',
                'prompt': 'question',
                'scenario_id': 'scenario-1',
                'scenario_version': 3,
                'rubric': 'not a rubric struct',
                'completions': ['not a completion struct'],
                'evidence_refs': ['not an evidence struct'],
                'provenance': 'not a provenance struct',
                'status': 'approved',
            }
        ]
    )
    sink = pa.BufferOutputStream()
    parquet.write_table(table, sink)

    with pytest.raises(DatasetValidationError, match='schema'):
        read_grpo_parquet(sink.getvalue().to_pybytes())


def test_grpo_reader_rejects_unknown_schema_version() -> None:
    from io import BytesIO

    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    sample = _grpo_sample(
        rubric=Rubric(
            version='rubric-version',
            dimensions={'quality': 'quality'},
            weights={'quality': 1.0},
        ),
        completions=[
            CandidateCompletion(
                completion_id='completion-1',
                answer='candidate',
                reward=RewardScore(
                    total=0.8,
                    dimensions={'quality': 0.8},
                    rationale='Candidate satisfies the rubric.',
                    reward_model_version='teacher-v1',
                ),
            )
        ],
    )
    table = parquet.read_table(BytesIO(GrpoExporter.to_parquet_bytes([sample])))
    sink = pa.BufferOutputStream()
    parquet.write_table(
        table.replace_schema_metadata({b'schema_version': b'grpo.parquet.v2'}), sink
    )

    with pytest.raises(DatasetValidationError, match='schema'):
        read_grpo_parquet(sink.getvalue().to_pybytes())


def test_grpo_reader_bounds_input_bytes_before_parsing(monkeypatch) -> None:
    pytest.importorskip('pyarrow')
    content = GrpoExporter.to_parquet_bytes([_grpo_sample()])

    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', len(content))
    assert read_grpo_parquet(content)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', len(content) - 1)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        read_grpo_parquet(content)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_INPUT_BYTES', 8)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        read_grpo_parquet(b'\xff' * 9)


def test_grpo_reader_preserves_imports_beyond_the_export_selection_limit() -> None:
    pytest.importorskip('pyarrow')
    row = GrpoExporter.to_rows([_grpo_sample()])[0]
    # MAX_EXPORT_SAMPLES bounds one server-side export selection, not a public
    # reader, so a larger external Parquet artifact stays readable.
    rows = []
    for index in range(1001):
        sample_id = f'sample-{index}'
        updated_row = {**row, 'sample_id': sample_id}
        updated_row['completions'] = [
            {
                **completion,
                'reward': {
                    **completion['reward'],
                    'prompt_id': sample_id,
                },
            }
            for completion in row['completions']
        ]
        rows.append(updated_row)
    content = _parquet_with_rows(rows)

    assert len(read_grpo_parquet(content)) == 1001


def _patch_row_group_total_byte_size(content: bytes, *, row_group_index: int, total: int) -> bytes:
    """Rewrite one Parquet row group's declared aggregate size in the footer.

    A footer is plain attacker-controlled Thrift metadata, so a crafted file
    can keep a readable column chunk while understating its row-group total.
    PyArrow still reads the data from the column chunk metadata.
    """

    parquet = pytest.importorskip('pyarrow.parquet')
    metadata = parquet.ParquetFile(BytesIO(content)).metadata
    original = metadata.row_group(row_group_index).total_byte_size
    assert original != total

    footer_length = int.from_bytes(content[-8:-4], 'little')
    footer_start = len(content) - 8 - footer_length
    footer = content[footer_start:-8]
    prefix = content[:footer_start]

    def _varint(value: int) -> bytes:
        encoded = bytearray()
        while True:
            chunk = value & 0x7F
            value >>= 7
            if value:
                encoded.append(chunk | 0x80)
            else:
                encoded.append(chunk)
                return bytes(encoded)

    # Thrift compact protocol stores i64 fields as zigzag varints.
    target = _varint(original << 1)
    replacement = _varint(total << 1)
    start = 0
    while (position := footer.find(target, start)) >= 0:
        start = position + 1
        patched_footer = footer[:position] + replacement + footer[position + len(target) :]
        patched = prefix + patched_footer + len(patched_footer).to_bytes(4, 'little') + b'PAR1'
        try:
            candidate = parquet.ParquetFile(BytesIO(patched))
        except Exception:  # noqa: BLE001 - a wrong match makes the footer unreadable
            continue
        group = candidate.metadata.row_group(row_group_index)
        if group.total_byte_size == total and any(
            group.column(index).total_uncompressed_size > total
            for index in range(group.num_columns)
        ):
            return patched
    raise AssertionError('could not locate the row-group total size field in the footer')


def test_grpo_reader_checks_column_chunks_when_row_group_understates(monkeypatch) -> None:
    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    row = GrpoExporter.to_rows([_grpo_sample()])[0]
    row['completions'][0]['text'] = 'a' * (1024 * 1024)
    table = pa.Table.from_pylist([row], schema=GrpoExporter.arrow_schema(pa))
    sink = pa.BufferOutputStream()
    parquet.write_table(table, sink, compression='gzip')
    content = sink.getvalue().to_pybytes()

    group = parquet.ParquetFile(BytesIO(content)).metadata.row_group(0)
    column_bytes = sum(
        group.column(index).total_uncompressed_size for index in range(group.num_columns)
    )
    adversarial = _patch_row_group_total_byte_size(content, row_group_index=0, total=1)
    patched_group = parquet.ParquetFile(BytesIO(adversarial)).metadata.row_group(0)
    assert patched_group.total_byte_size == 1
    assert (
        sum(
            patched_group.column(index).total_uncompressed_size
            for index in range(patched_group.num_columns)
        )
        == column_bytes
    )

    monkeypatch.setattr(datasets_module, 'DATASET_MAX_MATERIALIZED_BYTES', column_bytes - 1)

    def fail_read(*args: object, **kwargs: object) -> None:
        raise AssertionError('Parquet data was read before the column chunk metadata check')

    monkeypatch.setattr(parquet.ParquetFile, 'read', fail_read)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed materialized size'):
        read_grpo_parquet(adversarial)


def test_grpo_reader_checks_declared_row_group_bytes_before_reading(monkeypatch) -> None:
    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    row = GrpoExporter.to_rows([_grpo_sample()])[0]
    row['completions'][0]['text'] = 'a' * (1024 * 1024)
    table = pa.Table.from_pylist([row], schema=GrpoExporter.arrow_schema(pa))
    sink = pa.BufferOutputStream()
    parquet.write_table(table, sink, compression='gzip')
    content = sink.getvalue().to_pybytes()

    parquet_file = parquet.ParquetFile(BytesIO(content))
    declared = sum(
        parquet_file.metadata.row_group(index).total_byte_size
        for index in range(parquet_file.metadata.num_row_groups)
    )
    actual = parquet.read_table(BytesIO(content)).nbytes
    assert declared > len(content)

    boundary = max(declared, actual)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_MATERIALIZED_BYTES', boundary)
    assert read_grpo_parquet(content)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_MATERIALIZED_BYTES', boundary - 1)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed materialized size'):
        read_grpo_parquet(content)

    # Each row group is measured from the footer before its data is read.
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_MATERIALIZED_BYTES', declared - 1)

    def fail_read(*args: object, **kwargs: object) -> None:
        raise AssertionError('Parquet data was read before the metadata size check')

    monkeypatch.setattr(parquet.ParquetFile, 'read', fail_read)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed materialized size'):
        read_grpo_parquet(content)


def test_grpo_reader_sums_row_group_metadata_across_groups(monkeypatch) -> None:
    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    rows = GrpoExporter.to_rows(
        [_grpo_sample(), _grpo_sample().model_copy(update={'sample_id': 'sample-2'})]
    )
    table = pa.Table.from_pylist(rows, schema=GrpoExporter.arrow_schema(pa))
    sink = pa.BufferOutputStream()
    parquet.write_table(table, sink, row_group_size=1)
    content = sink.getvalue().to_pybytes()

    parquet_file = parquet.ParquetFile(BytesIO(content))
    assert parquet_file.metadata.num_row_groups == 2
    group_sizes = [
        parquet_file.metadata.row_group(index).total_byte_size
        for index in range(parquet_file.metadata.num_row_groups)
    ]
    assert max(group_sizes) < sum(group_sizes)
    monkeypatch.setattr(datasets_module, 'DATASET_MAX_MATERIALIZED_BYTES', sum(group_sizes) - 1)

    def fail_read(*args: object, **kwargs: object) -> None:
        raise AssertionError('Parquet data was read before the summed metadata check')

    monkeypatch.setattr(parquet.ParquetFile, 'read', fail_read)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed materialized size'):
        read_grpo_parquet(content)


def test_grpo_reader_reports_unreadable_parquet_metadata() -> None:
    with pytest.raises(DatasetValidationError, match='not a readable Parquet file'):
        read_grpo_parquet(b'PAR1' + b'\x00' * 32)


def test_rubric_rejects_non_finite_weights_and_thresholds() -> None:
    with pytest.raises(ValueError, match='finite and non-negative'):
        Rubric(
            version='rubric-nan',
            dimensions={'quality': 'Quality'},
            weights={'quality': float('nan')},
        )
    with pytest.raises(ValueError, match='between 0 and 1'):
        Rubric(
            version='rubric-inf',
            dimensions={'quality': 'Quality'},
            minimum_score=float('inf'),
        )


def test_grpo_requires_rubric_and_rewarded_completion() -> None:
    with pytest.raises(DatasetValidationError, match='rubric is required'):
        GrpoExporter.to_rows([_sample()])


def test_grpo_and_dpo_exporters_support_explicit_think_policy() -> None:
    grpo_with_think = GrpoExporter.to_rows([_grpo_sample()], include_think=True)[0]
    grpo_without_think = GrpoExporter.to_rows([_grpo_sample()], include_think=False)[0]

    assert grpo_with_think['completions'][0]['text'] == ('<think>reasoning A</think>\ncandidate A')
    assert grpo_without_think['completions'][0]['text'] == 'candidate A'

    dpo_without_think = DpoExporter.to_records([_dpo_sample()], include_think=False)[0]

    assert dpo_without_think['chosen'] == 'candidate A'
    assert dpo_without_think['rejected'] == 'candidate B'


def test_dpo_requires_and_exports_preference_pair() -> None:
    sample = _dpo_sample()
    record = DpoExporter.to_records([sample])[0]
    assert record['chosen'] == '<think>reasoning A</think>\ncandidate A'
    assert record['rejected'] == '<think>reasoning B</think>\ncandidate B'

    with pytest.raises(DatasetValidationError, match='chosen and rejected are required'):
        DpoExporter.to_records([_sample()])

    mismatched = sample.model_copy(
        update={'metadata': {**sample.metadata, 'chosen_completion_id': 'other-candidate'}}
    )
    with pytest.raises(DatasetValidationError, match='completion identifiers'):
        DpoExporter.to_records([mismatched])


def test_dpo_reader_round_trip_and_rejects_equal_preferences() -> None:
    content = DpoExporter.to_jsonl([_dpo_sample()]).encode('utf-8')
    assert read_dpo_jsonl(content)[0]['chosen'].endswith('candidate A')
    validate_export_content('dpo', content)

    record = json.loads(content)
    record['chosen'] = record['rejected']
    with pytest.raises(DatasetValidationError, match='chosen and rejected must differ'):
        read_dpo_jsonl(_jsonl(record))


def test_include_think_policy_across_all_formats_does_not_leak_metadata() -> None:
    secret_metadata = {
        'stage_sources': {
            'think': 'SECRET_THINK',
            'chosen_think': 'SECRET_CHOSEN_THINK',
            'rejected_think': 'SECRET_REJECTED_THINK',
            'nested': {'think': 'SECRET_NESTED_THINK', 'keep': 'kept'},
        },
        'include_think': True,
    }
    sample = _sample(metadata=secret_metadata)

    alpaca_with_think = SftAlpacaExporter.to_records([sample], include_think=True)[0]
    alpaca_without_think = SftAlpacaExporter.to_records([sample], include_think=False)[0]
    sharegpt_without_think = SftShareGptExporter.to_records([sample], include_think=False)[0]

    assert alpaca_with_think['output'].startswith('<think>')
    assert alpaca_without_think['output'] == sample.answer
    assert sharegpt_without_think['conversations'][-1]['value'] == sample.answer
    for record in (alpaca_without_think, sharegpt_without_think):
        metadata = record['metadata']
        assert metadata['include_think'] is False
        assert metadata['stage_sources'] == {'nested': {'keep': 'kept'}}
        serialized = json.dumps(metadata, ensure_ascii=False)
        assert 'SECRET_THINK' not in serialized
        assert 'SECRET_CHOSEN_THINK' not in serialized
        assert 'SECRET_REJECTED_THINK' not in serialized
        assert 'SECRET_NESTED_THINK' not in serialized
    assert sample.metadata['stage_sources']['think'] == 'SECRET_THINK'

    grpo_without_think = GrpoExporter.to_rows([_grpo_sample()], include_think=False)[0]
    assert [item['text'] for item in grpo_without_think['completions']] == [
        'candidate A',
        'candidate B',
    ]

    dpo_metadata = {**_dpo_sample().metadata, **secret_metadata}
    dpo_without_think = DpoExporter.to_records(
        [_dpo_sample(metadata=dpo_metadata)], include_think=False
    )[0]
    assert dpo_without_think['chosen'] == 'candidate A'
    assert dpo_without_think['rejected'] == 'candidate B'
    metadata = dpo_without_think['metadata']
    assert metadata['include_think'] is False
    assert metadata['status'] == DatasetStatus.APPROVED.value
    assert metadata['preference_source'] == 'teacher_scored_candidates_human_selected'
    assert metadata['chosen_completion_id'] == 'completion-a'
    assert metadata['rejected_completion_id'] == 'completion-b'
    assert metadata['teacher_scoring']['model_id'] == 'teacher-v1'
    assert metadata['rubric']['version'] == 'rubric-v1'
    assert len(metadata['rewards']) == 2
    assert metadata['review_reason'] == 'Approved after comparing both candidates.'
    serialized = json.dumps(dpo_without_think, ensure_ascii=False)
    assert 'SECRET_THINK' not in serialized
    assert 'SECRET_NESTED_THINK' not in serialized


def test_include_think_policy_is_honored_by_grpo_parquet_round_trip() -> None:
    pytest.importorskip('pyarrow')

    grpo_rows = read_grpo_parquet(
        GrpoExporter.to_parquet_bytes([_grpo_sample()], include_think=False)
    )

    assert grpo_rows[0]['completions'][0]['text'] == 'candidate A'


# The reserved markers are assembled from fragments so this file never stores a
# ready-made boundary sequence that could be mistaken for rendered content.
THINK_OPEN = '<' + 'think>'
THINK_CLOSE = '</' + 'think>'


def test_think_boundary_markers_are_reserved_for_the_structural_think_field() -> None:
    for think in (f'reasoning {THINK_CLOSE} more', f'reasoning {THINK_OPEN} more'):
        sample = _sample(think=think)
        for export in (
            lambda item: SftAlpacaExporter.to_records([item]),
            lambda item: SftShareGptExporter.to_records([item]),
            lambda item: LlamaFactorySftExporter.to_zip_bytes([item]),
        ):
            with pytest.raises(DatasetValidationError, match='think must not contain reserved'):
                export(sample)


@pytest.mark.parametrize('include_think', [True, False])
def test_embedded_think_blocks_are_rejected_in_rendered_answers(include_think: bool) -> None:
    sample = _sample(answer=f'visible {THINK_OPEN} hidden {THINK_CLOSE} suffix')
    with pytest.raises(DatasetValidationError, match='answer must not contain reserved'):
        SftAlpacaExporter.to_records([sample], include_think=include_think)


@pytest.mark.parametrize('field', ['question', 'instruction', 'scenario_context'])
def test_reserved_markers_are_rejected_in_other_rendered_text(field: str) -> None:
    sample = _sample(**{field: f'prefix {THINK_CLOSE} suffix'})
    with pytest.raises(DatasetValidationError, match=f'{field} must not contain reserved'):
        SftAlpacaExporter.to_records([sample])


def test_preference_and_ranking_exports_reject_candidate_markers() -> None:
    grpo_sample = _grpo_sample()
    bad_grpo_think = grpo_sample.model_copy(
        update={
            'completions': [
                grpo_sample.completions[0].model_copy(
                    update={'think': f'reasoning {THINK_CLOSE} more'}
                ),
                grpo_sample.completions[1],
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match='completion-a'):
        GrpoExporter.to_rows([bad_grpo_think])
    bad_grpo_answer = grpo_sample.model_copy(
        update={
            'completions': [
                grpo_sample.completions[0].model_copy(
                    update={'answer': f'candidate {THINK_OPEN} hidden'}
                ),
                grpo_sample.completions[1],
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match='completion-a'):
        GrpoExporter.to_rows([bad_grpo_answer], include_think=False)

    dpo_sample = _dpo_sample()
    bad_dpo_answer = f'candidate {THINK_CLOSE} hidden'
    bad_dpo = dpo_sample.model_copy(
        update={
            'completions': [
                dpo_sample.completions[0].model_copy(update={'answer': bad_dpo_answer}),
                dpo_sample.completions[1],
            ],
            'chosen': bad_dpo_answer,
        }
    )
    with pytest.raises(DatasetValidationError, match='completion-a'):
        DpoExporter.to_records([bad_dpo], include_think=False)
    with pytest.raises(DatasetValidationError, match='completion-a'):
        LlamaFactoryDpoExporter.to_zip_bytes([bad_dpo], include_think=False)


def test_metadata_think_markers_are_rejected_only_when_think_is_omitted() -> None:
    trace = f'prefix {THINK_CLOSE} suffix'
    sample = _sample(metadata={'answer_template_snapshot': trace, 'think_template_snapshot': trace})
    with_think = SftAlpacaExporter.to_records([sample])[0]
    assert with_think['metadata']['answer_template_snapshot'] == trace
    assert with_think['metadata']['think_template_snapshot'] == trace

    with pytest.raises(DatasetValidationError, match="export field 'metadata'"):
        SftAlpacaExporter.to_records([sample], include_think=False)

    scrubbed = _sample(metadata={'think_template_snapshot': f'secret {THINK_OPEN} value'})
    record = SftAlpacaExporter.to_records([scrubbed], include_think=False)[0]
    assert 'think_template_snapshot' not in record['metadata']


def test_omitted_think_scans_fully_assembled_canonical_metadata() -> None:
    base = _sample()
    marked_excerpt = f'quote {THINK_CLOSE} tail'
    sample = base.model_copy(
        update={'evidence': [base.evidence[0].model_copy(update={'excerpt': marked_excerpt})]}
    )

    for export in (
        lambda: SftAlpacaExporter.to_records([sample], include_think=False),
        lambda: SftAlpacaExporter.to_jsonl([sample], include_think=False),
        lambda: LlamaFactorySftExporter.to_zip_bytes([sample], include_think=False),
    ):
        with pytest.raises(DatasetValidationError, match="export field 'metadata'"):
            export()

    record = SftAlpacaExporter.to_records([sample])[0]
    assert record['metadata']['evidence_refs'][0]['excerpt'] == marked_excerpt


@pytest.mark.parametrize('injected', ['rubric', 'rewards'])
def test_omitted_think_scans_dpo_metadata_added_after_assembly(injected: str) -> None:
    sample = _dpo_sample()
    if injected == 'rubric':
        assert sample.rubric is not None
        marked = sample.model_copy(
            update={
                'rubric': sample.rubric.model_copy(
                    update={'dimensions': {'quality': f'quality {THINK_CLOSE} trace'}}
                )
            }
        )
    else:
        reward = sample.completions[0].reward.model_copy(
            update={'rationale': f'evidence {THINK_OPEN} trace'}
        )
        marked = sample.model_copy(
            update={
                'completions': [
                    sample.completions[0].model_copy(update={'reward': reward}),
                    sample.completions[1],
                ]
            }
        )

    with pytest.raises(DatasetValidationError, match="export field 'metadata'"):
        DpoExporter.to_records([marked], include_think=False)
    with pytest.raises(DatasetValidationError, match="export field 'metadata'"):
        DpoExporter.to_jsonl([marked], include_think=False)
    with pytest.raises(DatasetValidationError, match="export field 'metadata'"):
        LlamaFactoryDpoExporter.to_zip_bytes([marked], include_think=False)
    marker = THINK_CLOSE if injected == 'rubric' else THINK_OPEN
    assert marker in json.dumps(DpoExporter.to_records([marked]), ensure_ascii=False)


def test_omitted_think_scans_grpo_row_after_provenance_encoding() -> None:
    marked_provenance = _with_provenance_parameters(
        _grpo_sample(), {'trace': f'prefix {THINK_CLOSE} suffix'}
    )
    with pytest.raises(DatasetValidationError, match="export field 'provenance'"):
        GrpoExporter.to_rows([marked_provenance], include_think=False)

    reward = marked_provenance.completions[0].reward.model_copy(
        update={'rationale': f'evidence {THINK_OPEN} trace'}
    )
    marked_rewards = marked_provenance.model_copy(
        update={
            'completions': [
                marked_provenance.completions[0].model_copy(update={'reward': reward}),
                marked_provenance.completions[1],
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match="export field 'completions'"):
        GrpoExporter.to_rows([marked_rewards], include_think=False)

    row = GrpoExporter.to_rows([_grpo_sample()], include_think=False)[0]
    stages = json.loads(row['provenance']['generation_stages_json'])
    assert stages['think']['prompt_version'] == 'think.v2.sha256'
    assert stages['question']['parameters'] == {'temperature': 0.2}


def test_omitted_think_scans_grpo_parquet() -> None:
    pytest.importorskip('pyarrow')
    marked = _with_provenance_parameters(_grpo_sample(), {'trace': f'prefix {THINK_OPEN} suffix'})
    with pytest.raises(DatasetValidationError, match="export field 'provenance'"):
        GrpoExporter.to_parquet_bytes([marked], include_think=False)


def test_omitted_think_marker_error_reports_only_trusted_field_names() -> None:
    arbitrary_key = f'user-{THINK_CLOSE}-key'
    sample = _dpo_with_metadata(
        {
            'teacher_scoring': {
                **_dpo_sample().metadata['teacher_scoring'],
                arbitrary_key: {'deep': [f'prefix {THINK_OPEN} suffix']},
            }
        }
    )
    with pytest.raises(DatasetValidationError) as error:
        DpoExporter.to_records([sample], include_think=False)

    message = str(error.value)
    assert "export field 'metadata'" in message
    assert arbitrary_key not in message
    assert '.deep[0]' not in message


def test_omitted_think_allows_ordinary_angle_brackets_in_metadata() -> None:
    comparison = 'a < b and <thought> tags'
    record = SftAlpacaExporter.to_records(
        [_sample(metadata={'answer_template_snapshot': comparison})], include_think=False
    )[0]

    assert record['metadata']['answer_template_snapshot'] == comparison


def test_complete_think_structure_round_trips_in_every_format() -> None:
    pytest.importorskip('pyarrow')

    sample = _sample()
    expected_output = f'{THINK_OPEN}{sample.think}{THINK_CLOSE}\n{sample.answer}'
    alpaca = SftAlpacaExporter.to_jsonl([sample]).encode('utf-8')
    assert read_alpaca_jsonl(alpaca)[0]['output'] == expected_output
    sharegpt = SftShareGptExporter.to_jsonl([sample]).encode('utf-8')
    assert read_sharegpt_jsonl(sharegpt)[0]['conversations'][-1]['value'] == expected_output
    sft_zip = LlamaFactorySftExporter.to_zip_bytes([sample])
    assert read_llamafactory_sft_zip(sft_zip)[0]['output'] == expected_output

    dpo_sample = _dpo_sample()
    expected_chosen = f'{THINK_OPEN}reasoning A{THINK_CLOSE}\ncandidate A'
    dpo = DpoExporter.to_jsonl([dpo_sample]).encode('utf-8')
    assert read_dpo_jsonl(dpo)[0]['chosen'] == expected_chosen
    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample])
    assert read_llamafactory_dpo_zip(dpo_zip)[0]['chosen'] == expected_chosen

    parquet = GrpoExporter.to_parquet_bytes([_grpo_sample()])
    grpo_rows = read_grpo_parquet(parquet)
    assert grpo_rows[0]['completions'][0]['text'] == (
        f'{THINK_OPEN}reasoning A{THINK_CLOSE}\ncandidate A'
    )


def test_include_think_false_still_round_trips_without_reserved_markers() -> None:
    sample = _sample()
    record = read_alpaca_jsonl(
        SftAlpacaExporter.to_jsonl([sample], include_think=False).encode('utf-8')
    )[0]
    assert record['output'] == sample.answer
    assert record['metadata']['include_think'] is False

    sharegpt = read_sharegpt_jsonl(
        SftShareGptExporter.to_jsonl([sample], include_think=False).encode('utf-8')
    )[0]
    assert sharegpt['conversations'][-1]['value'] == sample.answer

    dpo_record = read_dpo_jsonl(
        DpoExporter.to_jsonl([_dpo_sample()], include_think=False).encode('utf-8')
    )[0]
    assert dpo_record['chosen'] == 'candidate A'
    assert dpo_record['rejected'] == 'candidate B'


@pytest.mark.parametrize(
    ('format_name', 'sample', 'exporter', 'reader', 'field'),
    [
        (
            'llamafactory_sft',
            _sample(),
            LlamaFactorySftExporter,
            read_llamafactory_sft_zip,
            'output',
        ),
        (
            'llamafactory_dpo',
            _dpo_sample(),
            LlamaFactoryDpoExporter,
            read_llamafactory_dpo_zip,
            'chosen',
        ),
    ],
)
def test_llamafactory_trainer_projection_preserves_think_contract(
    format_name: str,
    sample: DatasetSample,
    exporter: Any,
    reader: Callable[[bytes], list[dict[str, Any]]],
    field: str,
) -> None:
    archive = exporter.to_zip_bytes([sample])
    projected = project_llamafactory_trainer_zip(archive, format_name=format_name)
    records = _llamafactory_jsonl_records(_llamafactory_payloads(projected)['data.jsonl'])

    assert 'metadata_json' not in records[0]
    assert records[0][field] == reader(archive)[0][field]


def test_training_content_projection_shares_the_marker_contract() -> None:
    sample = _sample(answer=f'prefix {THINK_CLOSE} suffix')
    with pytest.raises(DatasetValidationError, match='reserved think boundary'):
        duplicate_training_content_groups([sample], format_name='alpaca', include_think=True)


def test_non_reserved_angle_brackets_are_preserved() -> None:
    answer = 'compare <thinker> and </thought> tags'
    record = SftAlpacaExporter.to_records([_sample(answer=answer)])[0]

    assert record['output'].endswith(answer)


# Case and whitespace variants of the reserved boundaries, assembled from
# fragments like THINK_OPEN/THINK_CLOSE above.
THINK_OPEN_UPPER = '<' + 'THINK>'
THINK_OPEN_SPACED = '< ' + 'think >'
THINK_CLOSE_MIXED = '</ ' + 'Think >'
THINK_MARKER_VARIANTS = (THINK_OPEN_UPPER, THINK_OPEN_SPACED, THINK_CLOSE_MIXED)


@pytest.mark.parametrize('marker', THINK_MARKER_VARIANTS)
def test_think_marker_matching_ignores_case_and_whitespace(marker: str) -> None:
    with pytest.raises(DatasetValidationError, match='answer must not contain reserved'):
        SftAlpacaExporter.to_records([_sample(answer=f'visible {marker} hidden')])
    with pytest.raises(DatasetValidationError, match='think must not contain reserved'):
        SftAlpacaExporter.to_records([_sample(think=f'reasoning {marker} more')])


@pytest.mark.parametrize('marker', THINK_MARKER_VARIANTS)
def test_omitted_think_scan_matches_marker_variants(marker: str) -> None:
    sample = _sample(metadata={'answer_template_snapshot': f'quote {marker} tail'})

    with pytest.raises(DatasetValidationError, match="export field 'metadata'"):
        SftAlpacaExporter.to_records([sample], include_think=False)


@pytest.mark.parametrize('blank', ['   ', '\n\t ', '\u3000'])
def test_whitespace_only_think_renders_no_block(blank: str) -> None:
    sample = _sample(think=blank)
    assert SftAlpacaExporter.to_records([sample])[0]['output'] == sample.answer
    assert (
        SftShareGptExporter.to_records([sample])[0]['conversations'][-1]['value'] == sample.answer
    )

    grpo = _grpo_sample()
    grpo = grpo.model_copy(
        update={
            'completions': [
                completion.model_copy(update={'think': blank}) for completion in grpo.completions
            ]
        }
    )
    row = GrpoExporter.to_rows([grpo])[0]
    assert [completion['text'] for completion in row['completions']] == [
        'candidate A',
        'candidate B',
    ]

    dpo = _dpo_sample()
    dpo = dpo.model_copy(
        update={
            'completions': [
                completion.model_copy(update={'think': blank}) for completion in dpo.completions
            ]
        }
    )
    record = DpoExporter.to_records([dpo])[0]
    assert record['chosen'] == 'candidate A'
    assert record['rejected'] == 'candidate B'


@pytest.mark.parametrize(
    ('format_name', 'make_record', 'reader'),
    [
        ('alpaca', lambda: SftAlpacaExporter.to_records([_sample()])[0], read_alpaca_jsonl),
        (
            'sharegpt',
            lambda: SftShareGptExporter.to_records([_sample()])[0],
            read_sharegpt_jsonl,
        ),
        ('dpo', lambda: DpoExporter.to_records([_dpo_sample()])[0], read_dpo_jsonl),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_readers_reject_think_block_when_include_think_is_false(
    format_name: str,
    make_record: Callable[[], dict[str, Any]],
    reader: Callable[[bytes], list[dict[str, Any]]],
) -> None:
    record = make_record()
    record['metadata']['include_think'] = False

    with pytest.raises(DatasetValidationError, match='metadata.include_think is false'):
        reader(_jsonl(record))
    with pytest.raises(DatasetValidationError, match='metadata.include_think is false'):
        validate_export_content(format_name, _jsonl(record))


@pytest.mark.parametrize(
    'output',
    [
        f'{THINK_CLOSE}\nanswer',
        f'{THINK_OPEN}reasoning only',
        f'prefix {THINK_OPEN}reasoning{THINK_CLOSE}\nanswer',
        f'{THINK_OPEN}first{THINK_CLOSE}\nmid\n{THINK_OPEN}second{THINK_CLOSE}',
    ],
    ids=['close-only', 'open-only', 'not-leading', 'two-blocks'],
)
def test_reader_rejects_ambiguous_think_structure(output: str) -> None:
    record = SftAlpacaExporter.to_records([_sample()])[0]
    record['output'] = output

    with pytest.raises(DatasetValidationError, match='at most one leading think block'):
        read_alpaca_jsonl(_jsonl(record))


def test_reader_accepts_legacy_think_flag_without_block() -> None:
    record = SftAlpacaExporter.to_records([_sample(think=None)])[0]
    assert record['metadata']['include_think'] is True

    assert read_alpaca_jsonl(_jsonl(record))[0]['output'] == record['output']


def test_reader_accepts_legacy_whitespace_only_think_block() -> None:
    sample = _sample()
    record = SftAlpacaExporter.to_records([sample])[0]
    record['output'] = f'{THINK_OPEN}   {THINK_CLOSE}\n{sample.answer}'

    assert read_alpaca_jsonl(_jsonl(record))[0]['output'] == record['output']


def test_llamafactory_reader_rejects_think_block_when_include_think_is_false() -> None:
    archive = LlamaFactorySftExporter.to_zip_bytes([_sample()])
    payloads = _llamafactory_payloads(archive)
    dataset_info = json.loads(payloads['dataset_info.json'])
    records = _llamafactory_jsonl_records(payloads['data.jsonl'])
    metadata = json.loads(records[0]['metadata_json'])
    metadata['include_think'] = False
    records[0]['metadata_json'] = json.dumps(metadata, ensure_ascii=False, separators=(',', ':'))
    tampered = _llamafactory_v2_zip(records, dataset_info)

    with pytest.raises(DatasetValidationError, match='metadata.include_think is false'):
        read_llamafactory_sft_zip(tampered)
    with pytest.raises(DatasetValidationError, match='metadata.include_think is false'):
        validate_export_content('llamafactory_sft', tampered)


def test_json_exports_retain_usage_declarations_and_review_provenance() -> None:
    usage_evidence = EvidenceRef(
        kind='document_chunk',
        source_id='corpus:book:usage',
        document_id='book',
        source_title='Public book',
        author='Source Author',
        source_url='https://sources.example/book',
        authorization_note='Authorized for offline training.',
        usage_note='Training and evaluation only.',
        page_start=3,
        page_end=3,
    )
    sample = _sample(
        evidence=[usage_evidence],
        review_reason='Reviewed source usage and evidence.',
    )
    records = [
        SftAlpacaExporter.to_records([sample])[0],
        SftShareGptExporter.to_records([sample])[0],
    ]
    dpo_sample = _dpo_sample(evidence=[usage_evidence])
    records.append(DpoExporter.to_records([dpo_sample])[0])
    for record in records:
        metadata = record['metadata']
        assert metadata['status'] == DatasetStatus.APPROVED.value
        assert metadata['review_reason'] == (
            'Approved after comparing both candidates.'
            if 'chosen' in record
            else 'Reviewed source usage and evidence.'
        )
        exported_ref = metadata['evidence_refs'][0]
        assert exported_ref['author'] == 'Source Author'
        assert exported_ref['source_url'] == 'https://sources.example/book'
        assert exported_ref['authorization_note'] == 'Authorized for offline training.'
        assert exported_ref['usage_note'] == 'Training and evaluation only.'
    dpo_metadata = records[-1]['metadata']
    assert dpo_metadata['teacher_scoring']['prompt_version'] == 'teacher-score.v1'
    assert dpo_metadata['teacher_scoring']['actor'] == 'reviewer-1'
    assert dpo_metadata['preference_reviewer'] == 'reviewer-1'
    assert dpo_metadata['preference_decided_at'] == '2026-12-18T09:00:00+00:00'
    assert dpo_metadata['preference_reason'] == 'Candidate A has stronger evidence support.'


def test_grpo_parquet_rejects_invalid_typed_locators() -> None:
    pytest.importorskip('pyarrow')
    sample = _grpo_sample(
        evidence=[
            EvidenceRef(
                kind='graph_edge',
                source_id='edge-1',
                document_id='book',
                page_start=2,
                page_end=2,
                source_locators=(
                    SourceLocator(
                        kind='pdf_page',
                        block_start=3,
                        block_end=3,
                        page_start=2,
                        page_end=2,
                    ),
                ),
            )
        ]
    )
    base_row = GrpoExporter.to_rows([sample])[0]
    mutations = [
        {'kind': 'unknown'},
        {'page_start': 0},
        {'page_end': 1},
        {'block_end': 2},
        {'char_start': 1, 'char_end': None},
        {'section_path': ['Chapter', ' ']},
        {'table_index': -1},
        {'row_index': -1},
        {'enrichment_model_ids': ['']},
        {'part_path': 'word/header1.xml'},
        {'part_role': 'header'},
        {'part_path': 'word/footer1.xml', 'part_role': 'header'},
        {'part_path': 'word/header1.xml', 'part_role': 'body'},
        {'part_path': 'word/header.xml', 'part_role': 'header'},
        {'part_path': '', 'part_role': 'header'},
        {'part_path': 'x' * 201, 'part_role': 'header'},
    ]
    for mutation in mutations:
        row = copy.deepcopy(base_row)
        row['evidence_refs'][0]['source_locators'][0].update(mutation)
        with pytest.raises(DatasetValidationError, match='source_locators'):
            read_grpo_parquet(_parquet_with_rows([row]))

    accepted_row = copy.deepcopy(base_row)
    accepted_row['evidence_refs'][0]['source_locators'][0].update(
        {'part_path': 'word/header1.xml', 'part_role': 'header'}
    )
    accepted = read_grpo_parquet(_parquet_with_rows([accepted_row]))[0]
    accepted_locator = accepted['evidence_refs'][0]['source_locators'][0]
    assert (accepted_locator['part_path'], accepted_locator['part_role']) == (
        'word/header1.xml',
        'header',
    )


def test_grpo_parquet_accepts_valid_structural_locator_without_pages() -> None:
    pytest.importorskip('pyarrow')
    sample = _grpo_sample(
        evidence=[
            EvidenceRef(
                kind='document_chunk',
                source_id='chunk-1',
                document_id='book',
                source_locators=(
                    SourceLocator(
                        kind='paragraph',
                        block_start=4,
                        block_end=5,
                        char_start=0,
                        char_end=20,
                        section_path=('Chapter 1',),
                    ),
                ),
            )
        ]
    )
    rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([sample]))
    locator = rows[0]['evidence_refs'][0]['source_locators'][0]
    assert locator['kind'] == 'paragraph'
    assert locator['block_start'] == 4
    assert locator['block_end'] == 5
    assert locator['section_path'] == ['Chapter 1']


def test_rubric_and_reward_scoring_requires_finite_exact_dimensions() -> None:
    sample = _grpo_sample()
    completion = sample.completions[0]
    assert sample.rubric is not None

    missing_weights = sample.model_copy(
        update={'rubric': sample.rubric.model_copy(update={'weights': {}})}
    )
    with pytest.raises(DatasetValidationError, match='explicit weights'):
        GrpoExporter.to_rows([missing_weights])

    mismatched_weights = sample.model_copy(
        update={
            'rubric': sample.rubric.model_copy(update={'weights': {'quality': 1.0, 'other': 0.5}})
        }
    )
    with pytest.raises(DatasetValidationError, match='weights must match'):
        GrpoExporter.to_rows([mismatched_weights])

    nonfinite_weights = sample.model_copy(
        update={
            'rubric': Rubric.model_construct(
                version='rubric-v1',
                dimensions={'quality': 'Answer quality'},
                weights={'quality': float('nan')},
                minimum_score=None,
            )
        }
    )
    with pytest.raises(DatasetValidationError, match='finite'):
        GrpoExporter.to_rows([nonfinite_weights])

    nonfinite_threshold = sample.model_copy(
        update={
            'rubric': Rubric.model_construct(
                version='rubric-v1',
                dimensions={'quality': 'Answer quality'},
                weights={'quality': 1.0},
                minimum_score=float('inf'),
            )
        }
    )
    with pytest.raises(DatasetValidationError, match='minimum_score'):
        GrpoExporter.to_rows([nonfinite_threshold])

    missing_dimension = sample.model_copy(
        update={
            'completions': [
                completion.model_copy(
                    update={
                        'reward': completion.reward.model_copy(
                            update={'dimensions': {'quality': 0.9, 'extra': 0.5}}
                        )
                    }
                )
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match='dimensions must match'):
        GrpoExporter.to_rows([missing_dimension])

    nonfinite_total = sample.model_copy(
        update={
            'completions': [
                completion.model_copy(
                    update={'reward': completion.reward.model_copy(update={'total': float('nan')})}
                )
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match='finite'):
        GrpoExporter.to_rows([nonfinite_total])

    nonfinite_dimension = sample.model_copy(
        update={
            'completions': [
                completion.model_copy(
                    update={
                        'reward': completion.reward.model_copy(
                            update={'dimensions': {'quality': float('inf')}}
                        )
                    }
                )
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match='finite'):
        GrpoExporter.to_rows([nonfinite_dimension])

    with pytest.raises(ValueError, match='finite and between 0 and 1'):
        RewardScore(total=True, reward_model_version='teacher-v1')
    with pytest.raises(ValueError, match='finite and between 0 and 1'):
        RewardScore(
            total=0.5,
            dimensions={'quality': True},
            reward_model_version='teacher-v1',
        )
    with pytest.raises(ValueError, match='finite and non-negative'):
        Rubric(
            version='rubric-v1',
            dimensions={'quality': 'Quality'},
            weights={'quality': True},
        )
    with pytest.raises(ValueError, match='between 0 and 1'):
        Rubric(
            version='rubric-v1',
            dimensions={'quality': 'Quality'},
            weights={'quality': 1.0},
            minimum_score=True,
        )


def test_grpo_and_dpo_writes_require_reward_rationale_and_weighted_total() -> None:
    base = _grpo_sample()
    blank_reward = base.completions[0].reward.model_copy(update={'rationale': '   '})
    blank_completions = [
        base.completions[0].model_copy(update={'reward': blank_reward}),
        base.completions[1],
    ]
    with pytest.raises(DatasetValidationError, match='rationale'):
        GrpoExporter.to_rows([base.model_copy(update={'completions': blank_completions})])
    with pytest.raises(DatasetValidationError, match='rationale'):
        DpoExporter.to_records([_dpo_sample(completions=blank_completions)])

    forged_reward = base.completions[0].reward.model_copy(update={'total': 0.1})
    forged_completions = [
        base.completions[0].model_copy(update={'reward': forged_reward}),
        base.completions[1],
    ]
    with pytest.raises(DatasetValidationError, match='total'):
        GrpoExporter.to_rows([base.model_copy(update={'completions': forged_completions})])
    with pytest.raises(DatasetValidationError, match='total'):
        DpoExporter.to_records([_dpo_sample(completions=forged_completions)])


@pytest.mark.parametrize(
    ('field', 'value', 'expected_error'),
    [('rationale', '   ', 'rationale'), ('total', 0.1, 'total')],
)
def test_dpo_reader_rejects_tampered_reward_rationale_and_total(
    field: str, value: object, expected_error: str
) -> None:
    record = json.loads(DpoExporter.to_jsonl([_dpo_sample()]))
    record['metadata']['rewards'][0][field] = value
    with pytest.raises(DatasetValidationError, match=expected_error):
        read_dpo_jsonl(_jsonl(record))


@pytest.mark.parametrize(
    ('field', 'value', 'expected_error'),
    [('rationale', '   ', 'rationale'), ('total', 0.1, 'total')],
)
def test_grpo_parquet_reader_rejects_tampered_reward_rationale_and_total(
    field: str, value: object, expected_error: str
) -> None:
    pytest.importorskip('pyarrow')

    def mutate(rows: list[dict[str, Any]]) -> None:
        rows[0]['completions'][0]['reward'][field] = value

    content = _rewrite_grpo_parquet(GrpoExporter.to_parquet_bytes([_grpo_sample()]), mutate)
    with pytest.raises(DatasetValidationError, match=expected_error):
        read_grpo_parquet(content)


def test_grpo_and_dpo_reject_non_finite_weight_total() -> None:
    rubric = Rubric(
        version='rubric-v1',
        dimensions={'first': 'First dimension', 'second': 'Second dimension'},
        weights={'first': 1e308, 'second': 1e308},
    )
    completions = [
        CandidateCompletion(
            completion_id='completion-a',
            answer='candidate A',
            reward=RewardScore(
                total=0.5,
                dimensions={'first': 0.5, 'second': 0.5},
                rationale='Both dimension scores are finite.',
                reward_model_version='teacher-v1',
            ),
        ),
        CandidateCompletion(
            completion_id='completion-b',
            answer='candidate B',
            reward=RewardScore(
                total=0.5,
                dimensions={'first': 0.5, 'second': 0.5},
                rationale='Both dimension scores are finite.',
                reward_model_version='teacher-v1',
            ),
        ),
    ]
    with pytest.raises(DatasetValidationError, match='finite'):
        GrpoExporter.to_rows([_grpo_sample(rubric=rubric, completions=completions)])
    with pytest.raises(DatasetValidationError, match='finite'):
        DpoExporter.to_records([_dpo_sample(rubric=rubric, completions=completions)])

    record = json.loads(DpoExporter.to_jsonl([_dpo_sample()]))
    record['metadata']['rubric']['dimensions']['extra'] = 'Extra dimension'
    record['metadata']['rubric']['weights'] = {'quality': 1e308, 'extra': 1e308}
    record['metadata']['rewards'][0]['dimensions']['extra'] = 0.5
    record['metadata']['rewards'][1]['dimensions']['extra'] = 0.5
    with pytest.raises(DatasetValidationError, match='finite'):
        read_dpo_jsonl(_jsonl(record))


def test_grpo_parquet_reader_rejects_non_finite_weight_total() -> None:
    pytest.importorskip('pyarrow')

    def mutate_weights(rows: list[dict[str, Any]]) -> None:
        rows[0]['rubric']['dimensions'].append(('extra', 'Extra dimension'))
        rows[0]['rubric']['weights'] = [('quality', 1e308), ('extra', 1e308)]
        for completion in rows[0]['completions']:
            completion['reward']['dimensions'].append(('extra', 0.5))

    tampered_parquet = _rewrite_grpo_parquet(
        GrpoExporter.to_parquet_bytes([_grpo_sample()]), mutate_weights
    )
    with pytest.raises(DatasetValidationError, match='finite'):
        read_grpo_parquet(tampered_parquet)


def test_grpo_and_dpo_accept_unnormalized_weights_and_retain_low_scoring_candidates() -> None:
    rubric, completions = _unnormalized_weight_rubric_and_completions()
    grpo_sample = _grpo_sample(rubric=rubric, completions=completions)
    grpo_row = GrpoExporter.to_rows([grpo_sample])[0]
    assert grpo_row['rubric']['weights'] == {'evidence': 3.0, 'format': 1.0}
    assert grpo_row['completions'][0]['reward']['total'] == 0.875
    assert grpo_row['completions'][1]['reward']['total'] == 0.15

    dpo_sample = _dpo_sample(rubric=rubric, completions=completions)
    dpo_record = DpoExporter.to_records([dpo_sample])[0]
    assert dpo_record['metadata']['rubric']['weights'] == {'evidence': 3.0, 'format': 1.0}
    assert dpo_record['metadata']['rewards'][1]['total'] == 0.15
    dpo_rows = read_dpo_jsonl(DpoExporter.to_jsonl([dpo_sample]).encode('utf-8'))
    assert dpo_rows[0]['metadata']['rewards'][1]['total'] == 0.15


def test_grpo_parquet_accepts_unnormalized_weights_and_retains_low_scoring_candidates() -> None:
    pytest.importorskip('pyarrow')
    rubric, completions = _unnormalized_weight_rubric_and_completions()
    grpo_sample = _grpo_sample(rubric=rubric, completions=completions)

    grpo_rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([grpo_sample]))

    assert grpo_rows[0]['completions'][1]['reward']['total'] == 0.15


def test_reward_total_allows_small_floating_point_difference() -> None:
    sample = _grpo_sample()
    completion = sample.completions[0]
    rounded_completion = completion.model_copy(
        update={'reward': completion.reward.model_copy(update={'total': 0.9 + 1e-12})}
    )
    adjusted = sample.model_copy(
        update={'completions': [rounded_completion, sample.completions[1]]}
    )

    row = GrpoExporter.to_rows([adjusted])[0]

    assert row['completions'][0]['reward']['total'] == 0.9 + 1e-12


def test_dpo_rejects_duplicate_ids_and_inconsistent_preferences() -> None:
    sample = _dpo_sample()
    duplicate_ids = sample.model_copy(
        update={
            'completions': [
                sample.completions[0],
                sample.completions[1].model_copy(
                    update={'completion_id': sample.completions[0].completion_id}
                ),
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match='unique'):
        DpoExporter.to_records([duplicate_ids])

    same_preference_id = sample.model_copy(
        update={
            'metadata': {
                **sample.metadata,
                'chosen_completion_id': 'completion-a',
                'rejected_completion_id': 'completion-a',
            }
        }
    )
    with pytest.raises(DatasetValidationError, match='distinct'):
        DpoExporter.to_records([same_preference_id])

    swapped_ids = sample.model_copy(
        update={
            'metadata': {
                **sample.metadata,
                'chosen_completion_id': 'completion-b',
                'rejected_completion_id': 'completion-a',
            }
        }
    )
    with pytest.raises(DatasetValidationError, match='inconsistent'):
        DpoExporter.to_records([swapped_ids])

    record = json.loads(DpoExporter.to_jsonl([sample]))
    record['metadata']['rewards'][1]['completion_id'] = 'completion-a'
    with pytest.raises(DatasetValidationError, match='unique'):
        read_dpo_jsonl(_jsonl(record))

    record = json.loads(DpoExporter.to_jsonl([sample]))
    record['metadata']['chosen_completion_id'] = 'missing-completion'
    with pytest.raises(DatasetValidationError, match='scored rewards'):
        read_dpo_jsonl(_jsonl(record))

    record = json.loads(DpoExporter.to_jsonl([sample]))
    record['metadata'].pop('preference_reviewer')
    with pytest.raises(DatasetValidationError, match='preference_reviewer'):
        read_dpo_jsonl(_jsonl(record))

    record = json.loads(DpoExporter.to_jsonl([sample]))
    record['metadata']['teacher_scoring'].pop('actor')
    with pytest.raises(DatasetValidationError, match='actor'):
        read_dpo_jsonl(_jsonl(record))

    record = json.loads(DpoExporter.to_jsonl([sample]))
    record['metadata']['rewards'][0]['total'] = float('nan')
    with pytest.raises(DatasetValidationError, match='finite'):
        read_dpo_jsonl(_jsonl(record))


def test_generation_provenance_accepts_two_stages_or_empty_and_rejects_other_sets() -> None:
    base = _sample().provenance.model_dump(mode='json')
    question_stage = {'model_id': 'question-model', 'prompt_version': 'question.v1'}
    answer_stage = {'model_id': 'answer-model', 'prompt_version': 'answer.v1'}
    think_stage = {'model_id': 'think-model', 'prompt_version': 'think.v1'}

    two_stages = GenerationProvenance.model_validate(
        {**base, 'generation_stages': {'question': question_stage, 'answer': answer_stage}}
    )
    assert set(two_stages.generation_stages) == {'question', 'answer'}

    empty_stages = GenerationProvenance.model_validate({**base, 'generation_stages': {}})
    assert empty_stages.generation_stages == {}

    for stages in (
        {'question': question_stage},
        {'answer': answer_stage},
        {'think': think_stage},
        {'question': question_stage, 'think': think_stage},
        {'think': think_stage, 'answer': answer_stage},
    ):
        with pytest.raises(ValueError, match='question and answer'):
            GenerationProvenance.model_validate({**base, 'generation_stages': stages})


def test_grpo_parquet_readback_accepts_two_stage_or_empty_and_rejects_other_sets() -> None:
    pytest.importorskip('pyarrow')
    base_provenance = _sample().provenance.model_dump(mode='json')
    question_stage = {'model_id': 'question-model', 'prompt_version': 'question.v1'}
    answer_stage = {'model_id': 'answer-model', 'prompt_version': 'answer.v1'}
    think_stage = {'model_id': 'think-model', 'prompt_version': 'think.v1'}

    two_stage_sample = _grpo_sample(
        think=None,
        provenance=GenerationProvenance.model_validate(
            {
                **base_provenance,
                'generation_stages': {
                    'question': question_stage,
                    'answer': answer_stage,
                },
            }
        ),
    )
    two_stage_rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([two_stage_sample]))
    stages = json.loads(two_stage_rows[0]['provenance']['generation_stages_json'])
    assert set(stages) == {'question', 'answer'}

    empty_stage_sample = _grpo_sample(
        provenance=GenerationProvenance.model_validate({**base_provenance, 'generation_stages': {}})
    )
    empty_stage_rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([empty_stage_sample]))
    assert json.loads(empty_stage_rows[0]['provenance']['generation_stages_json']) == {}

    base_row = GrpoExporter.to_rows([_grpo_sample()])[0]
    for stages in (
        {'question': question_stage},
        {'answer': answer_stage},
        {'think': think_stage},
        {'question': question_stage, 'think': think_stage},
        {'think': think_stage, 'answer': answer_stage},
        {
            'question': question_stage,
            'answer': answer_stage,
            'extra': question_stage,
        },
    ):
        row = copy.deepcopy(base_row)
        row['provenance']['generation_stages_json'] = json.dumps(stages)
        with pytest.raises(DatasetValidationError, match='generation_stages'):
            read_grpo_parquet(_parquet_with_rows([row]))


@pytest.mark.parametrize(
    ('stages_json', 'match'),
    [
        (
            '{"question":{"model_id":"question-model","prompt_version":"question.v1"},'
            '"question":{"model_id":"other-model","prompt_version":"question.v2"}}',
            'duplicate JSON key',
        ),
        (
            '{"question":{"model_id":"question-model","prompt_version":"question.v1",'
            '"parameters":{"temperature":NaN}}}',
            'non-finite JSON number',
        ),
        (
            '{"answer":{"model_id":"answer-model","prompt_version":"answer.v1",'
            '"parameters":{"temperature":1e999}}}',
            'non-finite JSON number',
        ),
    ],
)
def test_grpo_parquet_nested_provenance_uses_strict_json(stages_json: str, match: str) -> None:
    pytest.importorskip('pyarrow')

    def mutate(rows: list[dict[str, Any]]) -> None:
        rows[0]['provenance']['generation_stages_json'] = stages_json

    content = _rewrite_grpo_parquet(GrpoExporter.to_parquet_bytes([_grpo_sample()]), mutate)
    with pytest.raises(DatasetValidationError, match=match):
        read_grpo_parquet(content)


LLAMAFACTORY_MIXED_VALUES: tuple[str, int] = ('00042', 424242)


def _llamafactory_reader_samples(
    kind: str, include_think: bool
) -> tuple[list[DatasetSample], list[str | int], list[str], list[str]]:
    """Build the shared LLaMA-Factory reader fixture with metadata canaries.

    The mixed string/integer scalar and the sentinel live in a generation-stage
    parameter object: a legitimate free-valued provenance field that canonical
    exports retain. The unexported canary sits at the metadata top level and
    must be dropped by the export allowlist.
    """

    dpo_metadata = _dpo_sample().metadata if kind == 'dpo' else {}
    mixed_values: list[str | int] = list(LLAMAFACTORY_MIXED_VALUES)
    sentinels = [f'META_{kind}_{include_think}_{index}' for index in (1, 2)]
    unexported = [f'UNEXPORTED_{kind}_{include_think}_{index}' for index in (1, 2)]
    samples: list[DatasetSample] = []
    for index, sample_id in enumerate(f'{kind}-{include_think}-{i}' for i in (0, 1)):
        metadata = {**dpo_metadata, 'unexported_canary': unexported[index]}
        sample = (
            _sample(sample_id=sample_id, metadata=metadata)
            if kind == 'sft'
            else _dpo_sample(sample_id=sample_id, metadata=metadata)
        )
        samples.append(
            _with_provenance_parameters(
                sample,
                {
                    'temperature': 0.2,
                    'mixed': mixed_values[index],
                    'meta_only': sentinels[index],
                },
            )
        )
    return samples, mixed_values, sentinels, unexported


@pytest.mark.parametrize('kind', ['sft', 'dpo'])
@pytest.mark.parametrize('include_think', [True, False])
def test_llamafactory_v2_reader_retains_provenance_and_drops_unknown_metadata(
    kind: str, include_think: bool
) -> None:
    samples, mixed_values, sentinels, unexported = _llamafactory_reader_samples(kind, include_think)
    if kind == 'sft':
        exporter: Any = LlamaFactorySftExporter
        logical_exporter: Any = SftAlpacaExporter
        reader: Callable[[bytes], list[dict[str, Any]]] = read_llamafactory_sft_zip
        text_fields = ('instruction', 'input', 'output')
    else:
        exporter = LlamaFactoryDpoExporter
        logical_exporter = DpoExporter
        reader = read_llamafactory_dpo_zip
        text_fields = ('prompt', 'chosen', 'rejected')

    expected = logical_exporter.to_records(samples, include_think=include_think)
    exported = exporter.to_zip_bytes(samples, include_think=include_think)
    payloads = _llamafactory_payloads(exported)
    raw_records = _llamafactory_jsonl_records(payloads['data.jsonl'])
    read_back = reader(exported)

    assert read_back == expected
    assert len(read_back) == len(raw_records) == 2
    assert json.loads(payloads['dataset_info.json']) == exporter.dataset_info()
    for record, raw, mixed, sentinel, unknown in zip(
        read_back, raw_records, mixed_values, sentinels, unexported, strict=True
    ):
        parameters = record['metadata']['provenance']['generation_stages']['question']['parameters']
        assert parameters == {'temperature': 0.2, 'mixed': mixed, 'meta_only': sentinel}
        assert type(parameters['mixed']) is type(mixed)
        assert not isinstance(parameters['mixed'], bool)
        metadata = json.loads(raw['metadata_json'])
        assert metadata == record['metadata']
        assert metadata['provenance']['generation_stages']['question']['parameters'] == (parameters)
        assert 'unexported_canary' not in metadata
        assert unknown not in raw['metadata_json']
        expected_keys = {*text_fields, 'metadata_json'} | ({'system'} if kind == 'dpo' else set())
        assert set(raw) == expected_keys
        assert all(raw[field] == record[field] for field in text_fields)
        if kind == 'dpo':
            assert raw['system'] == (record['system'] or '')


def test_llamafactory_v2_exporters_emit_jsonl_zip_packages_and_round_trip() -> None:
    sft_sample = _sample()
    dpo_sample = _dpo_sample()
    sft_zip = LlamaFactorySftExporter.to_zip_bytes([sft_sample])
    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample])

    assert LlamaFactorySftExporter.to_zip_bytes([sft_sample]) == sft_zip
    assert LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample]) == dpo_zip
    assert LlamaFactorySftExporter.schema_version == 'llamafactory.sft.zip.v2'
    assert LlamaFactoryDpoExporter.schema_version == 'llamafactory.dpo.zip.v2'

    sft_payloads = _llamafactory_payloads(sft_zip)
    dpo_payloads = _llamafactory_payloads(dpo_zip)
    assert json.loads(sft_payloads['dataset_info.json']) == {
        'graphiti_sft': {
            'file_name': 'data.jsonl',
            'columns': {
                'prompt': 'instruction',
                'query': 'input',
                'response': 'output',
            },
        }
    }
    assert json.loads(dpo_payloads['dataset_info.json']) == {
        'graphiti_dpo': {
            'file_name': 'data.jsonl',
            'ranking': True,
            'columns': {
                'prompt': 'prompt',
                'chosen': 'chosen',
                'rejected': 'rejected',
                'system': 'system',
            },
        }
    }
    sft_raw_records = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])
    dpo_raw_records = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])
    assert len(sft_raw_records) == 1
    assert len(dpo_raw_records) == 1
    expected_sft = SftAlpacaExporter.to_records([sft_sample])
    expected_dpo = DpoExporter.to_records([dpo_sample])
    for raw_record, expected_record, training_fields in (
        (sft_raw_records[0], expected_sft[0], ('instruction', 'input', 'output')),
        (dpo_raw_records[0], expected_dpo[0], ('prompt', 'chosen', 'rejected', 'system')),
    ):
        assert set(raw_record) == set(training_fields) | {'metadata_json'}
        assert all(isinstance(value, str) for value in raw_record.values())
        assert {field: raw_record[field] for field in training_fields} == {
            field: expected_record[field] for field in training_fields
        }
        assert json.loads(raw_record['metadata_json']) == expected_record['metadata']
    assert (
        json.loads(sft_raw_records[0]['metadata_json'])['schema_version'] == 'alpaca.single-turn.v4'
    )
    assert json.loads(dpo_raw_records[0]['metadata_json'])['schema_version'] == 'dpo.preference.v5'
    assert read_llamafactory_sft_zip(sft_zip) == expected_sft
    assert read_llamafactory_dpo_zip(dpo_zip) == expected_dpo
    validate_export_content('llamafactory_sft', sft_zip)
    validate_export_content('llamafactory_dpo', dpo_zip)
    with pytest.raises(DatasetValidationError, match='unsupported dataset export format'):
        validate_export_content('llamafactory_unknown', sft_zip)


@pytest.mark.parametrize('dpo', [False, True], ids=['sft', 'dpo'])
def test_llamafactory_v2_reader_accepts_legacy_inner_metadata_schema(dpo: bool) -> None:
    package_exporter = LlamaFactoryDpoExporter if dpo else LlamaFactorySftExporter
    inner_exporter = DpoExporter if dpo else SftAlpacaExporter
    reader = read_llamafactory_dpo_zip if dpo else read_llamafactory_sft_zip
    sample = _dpo_sample() if dpo else _sample()

    payloads = _llamafactory_payloads(package_exporter.to_zip_bytes([sample]))
    raw_records = _llamafactory_jsonl_records(payloads['data.jsonl'])
    legacy_version = inner_exporter.legacy_schema_versions[0]
    metadata = json.loads(raw_records[0]['metadata_json'])
    metadata['schema_version'] = legacy_version
    raw_records[0]['metadata_json'] = json.dumps(
        metadata, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    legacy_zip = _llamafactory_v2_zip(raw_records, json.loads(payloads['dataset_info.json']))

    assert reader(legacy_zip)[0]['metadata']['schema_version'] == legacy_version


def test_llamafactory_data_member_is_bounded_while_writing(monkeypatch) -> None:
    sample = _sample()
    zip_bytes = LlamaFactorySftExporter.to_zip_bytes([sample])
    with ZipFile(BytesIO(zip_bytes)) as archive:
        data_size = archive.getinfo('data.jsonl').file_size

    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_DATA_BYTES', data_size)
        assert LlamaFactorySftExporter.to_zip_bytes([sample]) == zip_bytes

    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_DATA_BYTES', data_size - 1)
        with pytest.raises(
            DatasetValidationError,
            match=r'data\.jsonl exceeds the allowed size',
        ):
            LlamaFactorySftExporter.to_zip_bytes([sample])


def test_llamafactory_v2_zip_bytes_are_stable_for_equivalent_json_key_orders() -> None:
    def reverse_object_key_order(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: reverse_object_key_order(value[key]) for key in reversed(list(value))}
        if isinstance(value, list):
            return [reverse_object_key_order(item) for item in value]
        return value

    sft_metadata = {
        '中文键': '保留值🙂',
        'nested': {
            'z': [1, {'right': '右', 'left': '左'}, None],
            'a': {'second': True, 'first': False},
        },
        'typed': [7, 2.5, True, False, None, '0007', '1e5'],
        'array_order': ['乙', {'later': 2, 'earlier': 1}, '甲'],
    }
    reordered_sft_metadata = reverse_object_key_order(sft_metadata)
    assert reordered_sft_metadata == sft_metadata
    assert list(reordered_sft_metadata) != list(sft_metadata)
    assert list(reordered_sft_metadata['nested']) != list(sft_metadata['nested'])
    assert list(reordered_sft_metadata['nested']['z'][1]) != list(sft_metadata['nested']['z'][1])

    sft_sample = _sample(sample_id='sft-json-order', metadata={'stage_sources': sft_metadata})
    reordered_sft_sample = _sample(
        sample_id='sft-json-order', metadata={'stage_sources': reordered_sft_metadata}
    )
    sft_zip = LlamaFactorySftExporter.to_zip_bytes([sft_sample])
    reordered_sft_zip = LlamaFactorySftExporter.to_zip_bytes([reordered_sft_sample])
    assert sft_zip == reordered_sft_zip

    base_dpo_metadata = {
        **_dpo_sample().metadata,
        'stage_sources': {
            'custom': {
                '中文': '保留🙂',
                'values': [3, {'right': '右', 'left': '左'}, False, None, '0007'],
            },
        },
    }
    reordered_dpo_metadata = reverse_object_key_order(base_dpo_metadata)
    assert reordered_dpo_metadata == base_dpo_metadata
    assert list(reordered_dpo_metadata) != list(base_dpo_metadata)
    assert list(reordered_dpo_metadata['teacher_scoring']) != list(
        base_dpo_metadata['teacher_scoring']
    )
    dpo_sample = _dpo_sample(sample_id='dpo-json-order', metadata=base_dpo_metadata)
    reordered_dpo_sample = _dpo_sample(sample_id='dpo-json-order', metadata=reordered_dpo_metadata)
    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample])
    reordered_dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([reordered_dpo_sample])
    assert dpo_zip == reordered_dpo_zip

    expected_sft = SftAlpacaExporter.to_records([sft_sample])
    expected_dpo = DpoExporter.to_records([dpo_sample])
    assert read_llamafactory_sft_zip(sft_zip) == expected_sft
    assert read_llamafactory_sft_zip(reordered_sft_zip) == expected_sft
    assert read_llamafactory_dpo_zip(dpo_zip) == expected_dpo
    assert read_llamafactory_dpo_zip(reordered_dpo_zip) == expected_dpo

    sft_payloads = _llamafactory_payloads(sft_zip)
    dpo_payloads = _llamafactory_payloads(dpo_zip)
    sft_raw = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])[0]
    dpo_raw = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])[0]
    assert json.loads(sft_payloads['dataset_info.json']) == LlamaFactorySftExporter.dataset_info()
    assert json.loads(dpo_payloads['dataset_info.json']) == LlamaFactoryDpoExporter.dataset_info()
    assert set(sft_raw) == {'instruction', 'input', 'output', 'metadata_json'}
    assert set(dpo_raw) == {'prompt', 'chosen', 'rejected', 'system', 'metadata_json'}
    assert all(isinstance(value, str) for value in (*sft_raw.values(), *dpo_raw.values()))
    for payload, raw in ((sft_payloads, sft_raw), (dpo_payloads, dpo_raw)):
        metadata = json.loads(raw['metadata_json'])
        assert raw['metadata_json'] == json.dumps(
            metadata, ensure_ascii=False, sort_keys=True, separators=(',', ':')
        )
        assert '保留' in payload['data.jsonl'].decode('utf-8')

    read_sft_metadata = read_llamafactory_sft_zip(sft_zip)[0]['metadata']['stage_sources']
    assert read_sft_metadata['中文键'] == '保留值🙂'
    assert read_sft_metadata['array_order'] == ['乙', {'later': 2, 'earlier': 1}, '甲']
    typed = read_sft_metadata['typed']
    assert type(typed[0]) is int and type(typed[1]) is float
    assert typed[2] is True and typed[3] is False and typed[4] is None
    assert type(typed[5]) is str and typed[5] == '0007'
    read_dpo_metadata = read_llamafactory_dpo_zip(dpo_zip)[0]['metadata']['stage_sources']
    assert read_dpo_metadata['custom'] == base_dpo_metadata['stage_sources']['custom']
    assert type(read_dpo_metadata['custom']['values'][0]) is int
    assert type(read_dpo_metadata['custom']['values'][4]) is str

    array_swapped_sample = _sample(
        sample_id='sft-json-order',
        metadata={
            'stage_sources': {
                **sft_metadata,
                'array_order': ['甲', {'later': 2, 'earlier': 1}, '乙'],
            },
        },
    )
    assert LlamaFactorySftExporter.to_zip_bytes([array_swapped_sample]) != sft_zip

    ordered_sft_samples = [
        _sample(sample_id='sft-order-1', metadata={'nested': {'b': 2, 'a': 1}}),
        _sample(sample_id='sft-order-2', metadata={'nested': {'a': 1, 'b': 2}}),
    ]
    ordered_zip = LlamaFactorySftExporter.to_zip_bytes(ordered_sft_samples)
    swapped_zip = LlamaFactorySftExporter.to_zip_bytes(list(reversed(ordered_sft_samples)))
    assert ordered_zip != swapped_zip
    assert [
        record['metadata']['sample_id'] for record in read_llamafactory_sft_zip(ordered_zip)
    ] == ['sft-order-1', 'sft-order-2']
    assert [
        record['metadata']['sample_id'] for record in read_llamafactory_sft_zip(swapped_zip)
    ] == ['sft-order-2', 'sft-order-1']


def test_llamafactory_v2_zip_bytes_canonicalize_mixed_nested_json_keys() -> None:
    def reverse_object_key_order(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: reverse_object_key_order(value[key]) for key in reversed(list(value))}
        if isinstance(value, list):
            return [reverse_object_key_order(item) for item in value]
        return value

    mixed_nested = {
        3: '整数键',
        '中文键': '保留值🙂',
        1.5: '浮点键',
        True: '布尔键',
        None: '空键',
        'nested': {7: '七', 'a': {'z': 1, 2: 'two'}},
        'items': [{'right': '右', 2: 'two'}, {'left': '左', 1: 'one'}, '甲'],
    }
    reordered_nested = reverse_object_key_order(mixed_nested)
    assert reordered_nested == mixed_nested
    assert list(reordered_nested) != list(mixed_nested)
    assert list(reordered_nested['nested']) != list(mixed_nested['nested'])
    assert list(reordered_nested['items'][0]) != list(mixed_nested['items'][0])

    sft_sample = _sample(sample_id='sft-mixed-keys', metadata={'stage_sources': mixed_nested})
    reordered_sft_sample = _sample(
        sample_id='sft-mixed-keys', metadata={'stage_sources': reordered_nested}
    )
    sft_zip = LlamaFactorySftExporter.to_zip_bytes([sft_sample])
    reordered_sft_zip = LlamaFactorySftExporter.to_zip_bytes([reordered_sft_sample])
    assert sft_zip == reordered_sft_zip
    validate_export_content('llamafactory_sft', sft_zip)

    expected_sft = json.loads(
        json.dumps(SftAlpacaExporter.to_records([sft_sample]), ensure_ascii=False)
    )
    assert read_llamafactory_sft_zip(sft_zip) == expected_sft
    assert read_llamafactory_sft_zip(reordered_sft_zip) == expected_sft
    sft_payloads = _llamafactory_payloads(sft_zip)
    sft_raw = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])[0]
    sft_metadata_json = json.loads(sft_raw['metadata_json'])
    assert sft_raw['metadata_json'] == json.dumps(
        sft_metadata_json, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    normalized_mixed = {
        '1.5': '浮点键',
        '3': '整数键',
        'items': [{'2': 'two', 'right': '右'}, {'1': 'one', 'left': '左'}, '甲'],
        'nested': {'7': '七', 'a': {'2': 'two', 'z': 1}},
        'null': '空键',
        'true': '布尔键',
        '中文键': '保留值🙂',
    }
    assert sft_metadata_json['stage_sources'] == normalized_mixed
    assert list(sft_metadata_json['stage_sources']) == sorted(normalized_mixed)

    base_dpo_metadata = {
        **_dpo_sample().metadata,
        'stage_sources': mixed_nested,
    }
    reordered_dpo_metadata = reverse_object_key_order(base_dpo_metadata)
    assert reordered_dpo_metadata == base_dpo_metadata
    assert list(reordered_dpo_metadata) != list(base_dpo_metadata)
    dpo_sample = _dpo_sample(sample_id='dpo-mixed-keys', metadata=base_dpo_metadata)
    reordered_dpo_sample = _dpo_sample(sample_id='dpo-mixed-keys', metadata=reordered_dpo_metadata)
    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample])
    reordered_dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([reordered_dpo_sample])
    assert dpo_zip == reordered_dpo_zip
    validate_export_content('llamafactory_dpo', dpo_zip)

    expected_dpo = json.loads(json.dumps(DpoExporter.to_records([dpo_sample]), ensure_ascii=False))
    assert read_llamafactory_dpo_zip(dpo_zip) == expected_dpo
    assert read_llamafactory_dpo_zip(reordered_dpo_zip) == expected_dpo
    dpo_payloads = _llamafactory_payloads(dpo_zip)
    dpo_raw = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])[0]
    dpo_metadata_json = json.loads(dpo_raw['metadata_json'])
    assert dpo_raw['metadata_json'] == json.dumps(
        dpo_metadata_json, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    assert dpo_metadata_json['stage_sources'] == normalized_mixed

    alias_sft_sample = _sample(
        sample_id='sft-key-aliases',
        metadata={'stage_sources': {'aliases': {3: '整数别名', '3': '字符串别名'}}},
    )
    with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
        LlamaFactorySftExporter.to_zip_bytes([alias_sft_sample])

    alias_dpo_metadata = {
        **_dpo_sample().metadata,
        'stage_sources': {'aliases': {3: '整数别名', '3': '字符串别名'}},
    }
    with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
        LlamaFactoryDpoExporter.to_zip_bytes(
            [_dpo_sample(sample_id='dpo-key-aliases', metadata=alias_dpo_metadata)]
        )

    unsupported_key_sample = _sample(
        sample_id='sft-unsupported-key',
        metadata={'stage_sources': {'invalid': {('tuple',): 'value'}}},
    )
    with pytest.raises(TypeError, match='keys must be str, int, float, bool or None'):
        LlamaFactorySftExporter.to_zip_bytes([unsupported_key_sample])


@pytest.mark.parametrize(
    ('export', 'make_sample'),
    [
        (
            SftAlpacaExporter.to_jsonl,
            lambda metadata: _sample(metadata={'stage_sources': metadata}),
        ),
        (
            SftShareGptExporter.to_jsonl,
            lambda metadata: _sample(metadata={'stage_sources': metadata}),
        ),
        (DpoExporter.to_jsonl, lambda metadata: _dpo_with_metadata({'stage_sources': metadata})),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
@pytest.mark.parametrize(
    'aliases',
    [
        pytest.param({3: '整数', '3': '字符串'}, id='int-string'),
        pytest.param({True: '布尔', 'true': '字符串'}, id='bool-string'),
        pytest.param({None: '空值', 'null': '字符串'}, id='null-string'),
        pytest.param({1.5: '浮点', '1.5': '字符串'}, id='float-string'),
    ],
)
def test_jsonl_writers_reject_ambiguous_coerced_json_keys(
    export: Callable[..., str],
    make_sample: Callable[[dict[str, Any]], DatasetSample],
    aliases: dict[Any, str],
) -> None:
    sample = make_sample({'aliases': aliases})
    with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
        export([sample])


@pytest.mark.parametrize(
    ('export', 'reader', 'make_sample'),
    [
        (
            SftAlpacaExporter.to_jsonl,
            read_alpaca_jsonl,
            lambda metadata: _sample(metadata={'stage_sources': metadata}),
        ),
        (
            SftShareGptExporter.to_jsonl,
            read_sharegpt_jsonl,
            lambda metadata: _sample(metadata={'stage_sources': metadata}),
        ),
        (
            DpoExporter.to_jsonl,
            read_dpo_jsonl,
            lambda metadata: _dpo_with_metadata({'stage_sources': metadata}),
        ),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_writers_preserve_valid_mixed_key_coercion_unicode_and_list_order(
    export: Callable[..., str],
    reader: Callable[[bytes | str], list[dict[str, Any]]],
    make_sample: Callable[[dict[str, Any]], DatasetSample],
) -> None:
    mixed = {
        3: '整数键',
        '中文键': '保留值🙂',
        1.5: '浮点键',
        True: '布尔键',
        None: '空键',
        'nested': {7: '七', 'a': {'z': 1, 2: 'two'}},
        'items': [{'right': '右', 2: 'two'}, {'left': '左', 1: 'one'}, '甲'],
    }
    sample = make_sample({'mixed': mixed})
    content = export([sample])

    assert '中文键' in content and '保留值🙂' in content
    exported = reader(content.encode('utf-8'))[0]['metadata']['stage_sources']['mixed']
    normalized = {
        '1.5': '浮点键',
        '3': '整数键',
        'items': [{'2': 'two', 'right': '右'}, {'1': 'one', 'left': '左'}, '甲'],
        'nested': {'7': '七', 'a': {'2': 'two', 'z': 1}},
        'null': '空键',
        'true': '布尔键',
        '中文键': '保留值🙂',
    }
    assert exported == normalized
    # Object keys are canonicalized at every nesting level, including keys that
    # were coerced from other Python types, while list order stays as written.
    assert list(exported) == ['1.5', '3', 'items', 'nested', 'null', 'true', '中文键']
    assert list(exported['nested']) == ['7', 'a']
    assert list(exported['nested']['a']) == ['2', 'z']
    assert [
        item.get('right') or item.get('left') or item if isinstance(item, dict) else item
        for item in exported['items']
    ] == ['右', '左', '甲']


@pytest.mark.parametrize(
    ('export', 'reader', 'make_sample'),
    [
        (
            SftAlpacaExporter.to_jsonl,
            read_alpaca_jsonl,
            lambda metadata: _sample(metadata=metadata),
        ),
        (
            SftShareGptExporter.to_jsonl,
            read_sharegpt_jsonl,
            lambda metadata: _sample(metadata=metadata),
        ),
        (
            DpoExporter.to_jsonl,
            read_dpo_jsonl,
            lambda metadata: _dpo_with_metadata(metadata),
        ),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_export_bytes_are_stable_for_equivalent_object_key_orders(
    export: Callable[..., str],
    reader: Callable[[bytes | str], list[dict[str, Any]]],
    make_sample: Callable[[dict[str, Any]], DatasetSample],
) -> None:
    metadata = {
        'stage_sources': {
            'answer': {'prompt_version': 'answer-v1', 'source_keys': ['a', 'b']},
            'question': {'parameters': {'temperature': 0.2, 'top_p': 0.9}},
        },
        'coverage_goals': ['关系识别', '表格行'],
    }

    def reverse_object_key_order(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: reverse_object_key_order(value[key]) for key in reversed(list(value))}
        if isinstance(value, list):
            return [reverse_object_key_order(item) for item in value]
        return value

    reordered = reverse_object_key_order(metadata)
    assert reordered == metadata
    assert list(reordered['stage_sources']) != list(metadata['stage_sources'])
    assert list(reordered['stage_sources']['question']['parameters']) != list(
        metadata['stage_sources']['question']['parameters']
    )

    content = export([make_sample(metadata)])
    reordered_content = export([make_sample(reordered)])

    assert content == reordered_content
    # The export manifest hashes the artifact bytes, so equal bytes mean the
    # manifest file_sha256 and its request identity are stable as well.
    assert (
        hashlib.sha256(content.encode('utf-8')).hexdigest()
        == hashlib.sha256(reordered_content.encode('utf-8')).hexdigest()
    )
    # Every object key is rendered in sorted order; lists keep their order.
    line = content.split('\n')[0]
    assert line == json.dumps(json.loads(line), ensure_ascii=False, sort_keys=True)
    exported = reader(content.encode('utf-8'))[0]['metadata']
    assert exported['coverage_goals'] == ['关系识别', '表格行']
    assert exported['stage_sources']['answer']['source_keys'] == ['a', 'b']


@pytest.mark.parametrize(
    ('export', 'make_sample'),
    [
        (
            SftAlpacaExporter.to_jsonl,
            lambda parameters: _with_provenance_parameters(_sample(), parameters),
        ),
        (
            SftShareGptExporter.to_jsonl,
            lambda parameters: _with_provenance_parameters(_sample(), parameters),
        ),
        (
            DpoExporter.to_jsonl,
            lambda parameters: _with_provenance_parameters(_dpo_sample(), parameters),
        ),
        (
            LlamaFactorySftExporter.to_zip_bytes,
            lambda parameters: _with_provenance_parameters(_sample(), parameters),
        ),
        (
            LlamaFactoryDpoExporter.to_zip_bytes,
            lambda parameters: _with_provenance_parameters(_dpo_sample(), parameters),
        ),
    ],
    ids=['alpaca-jsonl', 'sharegpt-jsonl', 'dpo-jsonl', 'sft-zip', 'dpo-zip'],
)
def test_exporters_reject_ambiguous_nested_provenance_keys(
    export: Callable[[list[DatasetSample]], str | bytes],
    make_sample: Callable[[dict[str, Any]], DatasetSample],
) -> None:
    sample = make_sample({'raw_parameters': {3: '整数', '3': '字符串'}})
    with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
        export([sample])


def test_grpo_serialized_provenance_rejects_ambiguous_and_preserves_mixed_keys() -> None:
    alias_sample = _with_provenance_parameters(
        _grpo_sample(), {'raw_parameters': {3: '整数', '3': '字符串'}}
    )
    with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
        GrpoExporter.to_rows([alias_sample])
    pytest.importorskip('pyarrow')
    with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
        GrpoExporter.to_parquet_bytes([alias_sample])

    mixed_parameters = {
        'raw_parameters': {
            3: '整数键',
            '中文键': '保留值🙂',
            None: '空键',
            True: '布尔键',
            1.5: '浮点键',
            'items': ['甲', {'right': '右', 2: 'two'}, '乙'],
        }
    }
    mixed_sample = _with_provenance_parameters(_grpo_sample(), mixed_parameters)
    rows = GrpoExporter.to_rows([mixed_sample])
    stages = json.loads(rows[0]['provenance']['generation_stages_json'])
    raw = stages['question']['parameters']['raw_parameters']
    assert raw == {
        '1.5': '浮点键',
        '3': '整数键',
        'items': ['甲', {'2': 'two', 'right': '右'}, '乙'],
        'null': '空键',
        'true': '布尔键',
        '中文键': '保留值🙂',
    }
    assert list(raw) == sorted(raw)
    sft_content = SftAlpacaExporter.to_jsonl(
        [_with_provenance_parameters(_sample(), mixed_parameters)]
    )
    sft_params = read_alpaca_jsonl(sft_content.encode('utf-8'))[0]['metadata']['provenance'][
        'generation_stages'
    ]['question']['parameters']
    assert sft_params['raw_parameters'] == raw
    assert list(sft_params['raw_parameters']) == ['1.5', '3', 'items', 'null', 'true', '中文键']
    assert sft_params['raw_parameters']['items'] == [
        '甲',
        {'right': '右', '2': 'two'},
        '乙',
    ]


def test_provenance_parameters_convert_pydantic_json_values_across_exporters() -> None:
    started_at = datetime(2025, 1, 1, tzinfo=UTC)
    request_id = UUID(int=1)
    parameters = {
        'started_at': started_at,
        'request_id': request_id,
        'nested': {
            'started_at': started_at,
            'request_id': request_id,
            3: '整数键',
            None: '空键',
            True: '布尔键',
        },
        'items': [started_at, request_id, {2: 'two'}],
    }
    expected_parameters = {
        'started_at': '2025-01-01T00:00:00Z',
        'request_id': '00000000-0000-0000-0000-000000000001',
        'nested': {
            'started_at': '2025-01-01T00:00:00Z',
            'request_id': '00000000-0000-0000-0000-000000000001',
            '3': '整数键',
            'null': '空键',
            'true': '布尔键',
        },
        'items': [
            '2025-01-01T00:00:00Z',
            '00000000-0000-0000-0000-000000000001',
            {'2': 'two'},
        ],
    }
    sft_sample = _with_provenance_parameters(_sample(), parameters)
    dpo_sample = _with_provenance_parameters(_dpo_sample(), parameters)
    grpo_sample = _with_provenance_parameters(_grpo_sample(), parameters)

    alpaca_record = SftAlpacaExporter.to_records([sft_sample])[0]
    sharegpt_record = SftShareGptExporter.to_records([sft_sample])[0]
    dpo_record = DpoExporter.to_records([dpo_sample])[0]
    for record in (alpaca_record, sharegpt_record, dpo_record):
        assert json.loads(json.dumps(record, ensure_ascii=False)) == record
        assert (
            record['metadata']['provenance']['generation_stages']['question']['parameters']
            == expected_parameters
        )

    assert (
        read_alpaca_jsonl(SftAlpacaExporter.to_jsonl([sft_sample]).encode('utf-8'))[0]
        == alpaca_record
    )
    assert (
        read_sharegpt_jsonl(SftShareGptExporter.to_jsonl([sft_sample]).encode('utf-8'))[0]
        == sharegpt_record
    )
    assert read_dpo_jsonl(DpoExporter.to_jsonl([dpo_sample]).encode('utf-8'))[0] == dpo_record

    sft_zip = LlamaFactorySftExporter.to_zip_bytes([sft_sample])
    assert LlamaFactorySftExporter.to_zip_bytes([sft_sample]) == sft_zip
    assert read_llamafactory_sft_zip(sft_zip) == [alpaca_record]
    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample])
    assert LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample]) == dpo_zip
    assert read_llamafactory_dpo_zip(dpo_zip) == [dpo_record]

    rows = GrpoExporter.to_rows([grpo_sample])
    stages = json.loads(rows[0]['provenance']['generation_stages_json'])
    assert stages['question']['parameters'] == expected_parameters
    assert rows[0]['provenance']['generation_stages_json'] == json.dumps(
        stages, ensure_ascii=False, sort_keys=True, separators=(',', ':')
    )
    pytest.importorskip('pyarrow')
    parquet_rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([grpo_sample]))
    assert json.loads(parquet_rows[0]['provenance']['generation_stages_json']) == stages


def test_provenance_parameters_reject_ambiguous_keys_beside_serializable_values() -> None:
    parameters = {
        'started_at': datetime(2025, 1, 1, tzinfo=UTC),
        'request_id': UUID(int=1),
        'nested': {
            'started_at': datetime(2025, 1, 1, tzinfo=UTC),
            3: '整数键',
            '3': '字符串键',
        },
    }
    sft_sample = _with_provenance_parameters(_sample(), parameters)
    dpo_sample = _with_provenance_parameters(_dpo_sample(), parameters)
    grpo_sample = _with_provenance_parameters(_grpo_sample(), parameters)
    for export, sample in [
        (SftAlpacaExporter.to_jsonl, sft_sample),
        (SftShareGptExporter.to_jsonl, sft_sample),
        (DpoExporter.to_jsonl, dpo_sample),
        (LlamaFactorySftExporter.to_zip_bytes, sft_sample),
        (LlamaFactoryDpoExporter.to_zip_bytes, dpo_sample),
        (GrpoExporter.to_rows, grpo_sample),
    ]:
        with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
            export([sample])
    pytest.importorskip('pyarrow')
    with pytest.raises(DatasetValidationError, match='ambiguous JSON object keys'):
        GrpoExporter.to_parquet_bytes([grpo_sample])


def test_llamafactory_v2_metadata_json_preserves_heterogeneous_values_without_arrow_drift() -> None:
    sft_samples = [
        _sample(
            sample_id='sft-hetero-1',
            review_reason='已核对来源证据。',
            metadata={
                'stage_sources': {
                    'custom_key': 'text',
                    'tags': ['a', 'b'],
                    'flag': True,
                    'source': {'document': 'book-1', 'rights': 'allowed'},
                }
            },
        ),
        _sample(
            sample_id='sft-hetero-2',
            metadata={
                'stage_sources': {
                    'custom_key': 42,
                    'tags': [1, 2],
                    'flag': False,
                    'nested': {'score': 1.5, 'none': None},
                    'source': {'document': 'book-2', 'rights': 'allowed', 'version': 3},
                }
            },
        ),
    ]
    base_dpo_metadata = _dpo_sample().metadata
    dpo_samples = [
        _dpo_sample(
            sample_id='dpo-hetero-1',
            metadata={**base_dpo_metadata, 'stage_sources': {'custom_key': 'text', 'tags': ['a']}},
        ),
        _dpo_sample(
            sample_id='dpo-hetero-2',
            metadata={
                **base_dpo_metadata,
                'stage_sources': {'custom_key': 7, 'tags': [1, 2], 'flag': True},
            },
        ),
    ]
    sft_zip = LlamaFactorySftExporter.to_zip_bytes(sft_samples)
    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes(dpo_samples)
    sft_payloads = _llamafactory_payloads(sft_zip)
    dpo_payloads = _llamafactory_payloads(dpo_zip)
    sft_raw = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])
    dpo_raw = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])
    assert all(isinstance(record['metadata_json'], str) for record in sft_raw + dpo_raw)
    sft_metadata = [json.loads(record['metadata_json']) for record in sft_raw]
    expected_sft_metadata = [
        SftAlpacaExporter.to_records([sample])[0]['metadata'] for sample in sft_samples
    ]
    assert sft_metadata == expected_sft_metadata
    assert type(sft_metadata[0]['stage_sources']['custom_key']) is str
    assert type(sft_metadata[1]['stage_sources']['custom_key']) is int
    assert sft_metadata[1]['stage_sources']['custom_key'] == 42
    assert sft_metadata[1]['stage_sources']['tags'] == [1, 2]
    assert sft_metadata[1]['stage_sources']['nested'] == {'score': 1.5, 'none': None}
    assert sft_metadata[0]['stage_sources']['source'] == {
        'document': 'book-1',
        'rights': 'allowed',
    }
    assert sft_metadata[1]['stage_sources']['source']['version'] == 3
    assert sft_metadata[0]['evidence_refs'] == expected_sft_metadata[0]['evidence_refs']
    assert sft_metadata[0]['evidence_refs'][0]['document_id'] == 'book'
    assert sft_metadata[0]['review_reason'] == '已核对来源证据。'
    assert sft_metadata[0]['status'] == DatasetStatus.APPROVED.value
    assert sft_metadata[0]['provenance']['schema_version'] == 'sample.v1'
    assert sft_metadata[0]['schema_version'] == 'alpaca.single-turn.v4'
    dpo_metadata = [json.loads(record['metadata_json']) for record in dpo_raw]
    assert dpo_metadata == [
        DpoExporter.to_records([sample])[0]['metadata'] for sample in dpo_samples
    ]
    assert type(dpo_metadata[0]['stage_sources']['custom_key']) is str
    assert type(dpo_metadata[1]['stage_sources']['custom_key']) is int
    assert read_llamafactory_sft_zip(sft_zip) == SftAlpacaExporter.to_records(sft_samples)
    assert read_llamafactory_dpo_zip(dpo_zip) == DpoExporter.to_records(dpo_samples)

    pa = pytest.importorskip('pyarrow')
    pa_json = pytest.importorskip('pyarrow.json')
    for payload, expected_names in (
        (sft_payloads['data.jsonl'], {'instruction', 'input', 'output', 'metadata_json'}),
        (
            dpo_payloads['data.jsonl'],
            {'prompt', 'chosen', 'rejected', 'system', 'metadata_json'},
        ),
    ):
        table = pa_json.read_json(BytesIO(payload))
        assert table.num_rows == 2
        assert set(table.schema.names) == expected_names
        assert all(field.type == pa.string() for field in table.schema)


def test_llamafactory_v2_dpo_system_empty_string_round_trips_to_none() -> None:
    dpo_without_system = _dpo_sample(sample_id='dpo-no-system', instruction='')
    dpo_with_system = _dpo_sample(sample_id='dpo-with-system', instruction='系统说明')
    expected = DpoExporter.to_records([dpo_without_system, dpo_with_system])
    assert [record['system'] for record in expected] == [None, '系统说明']
    jsonl_records = [
        json.loads(line)
        for line in DpoExporter.to_jsonl([dpo_without_system]).split('\n')
        if line.strip()
    ]
    assert jsonl_records[0]['system'] is None

    zip_bytes = LlamaFactoryDpoExporter.to_zip_bytes([dpo_without_system, dpo_with_system])
    raw = _llamafactory_jsonl_records(_llamafactory_payloads(zip_bytes)['data.jsonl'])
    assert [record['system'] for record in raw] == ['', '系统说明']
    assert all(isinstance(value, str) for record in raw for value in record.values())
    assert read_llamafactory_dpo_zip(zip_bytes) == expected


def test_llamafactory_v2_preserves_numeric_style_text_as_strings() -> None:
    sft_sample = _sample(
        sample_id='sft-numeric-text',
        instruction='000123',
        question='1e5',
        scenario_context='42',
        answer='007',
        metadata={'stage_sources': {'code': '00123', 'version_text': '2.0'}},
    )
    expected_sft = SftAlpacaExporter.to_records([sft_sample], include_think=False)
    sft_zip = LlamaFactorySftExporter.to_zip_bytes([sft_sample], include_think=False)
    sft_raw = _llamafactory_jsonl_records(_llamafactory_payloads(sft_zip)['data.jsonl'])
    assert sft_raw[0]['instruction'] == '000123'
    assert sft_raw[0]['input'] == '42\n\n问题：1e5'
    assert sft_raw[0]['output'] == '007'
    sft_metadata = json.loads(sft_raw[0]['metadata_json'])['stage_sources']
    assert sft_metadata['code'] == '00123'
    assert type(sft_metadata['code']) is str
    assert sft_metadata['version_text'] == '2.0'
    assert read_llamafactory_sft_zip(sft_zip) == expected_sft

    dpo_sample = _dpo_sample(
        sample_id='dpo-numeric-text',
        instruction='007',
        question='00042',
        scenario_context='1e2',
        metadata={**_dpo_sample().metadata, 'stage_sources': {'code': '0007'}},
    )
    expected_dpo = DpoExporter.to_records([dpo_sample], include_think=False)
    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample], include_think=False)
    dpo_raw = _llamafactory_jsonl_records(_llamafactory_payloads(dpo_zip)['data.jsonl'])
    assert dpo_raw[0]['prompt'] == '1e2\n\n问题：00042'
    assert dpo_raw[0]['system'] == '007'
    assert dpo_raw[0]['chosen'] == 'candidate A'
    assert dpo_raw[0]['rejected'] == 'candidate B'
    assert json.loads(dpo_raw[0]['metadata_json'])['stage_sources']['code'] == '0007'
    assert read_llamafactory_dpo_zip(dpo_zip) == expected_dpo


def test_llamafactory_v2_exports_include_only_requested_samples_and_honor_think_policy() -> None:
    sft_second = _sample(
        sample_id='sft-2',
        metadata={
            'stage_sources': {
                'think': 'SECRET_THINK',
                'nested': {'think': 'SECRET_NESTED_THINK', 'keep': 'kept'},
            },
        },
    )
    sft_payloads = _llamafactory_payloads(LlamaFactorySftExporter.to_zip_bytes([sft_second]))
    sft_records = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])
    assert [json.loads(record['metadata_json'])['sample_id'] for record in sft_records] == ['sft-2']
    without_think_payloads = _llamafactory_payloads(
        LlamaFactorySftExporter.to_zip_bytes([sft_second], include_think=False)
    )
    without_think = _llamafactory_jsonl_records(without_think_payloads['data.jsonl'])[0]
    without_think_metadata = json.loads(without_think['metadata_json'])
    assert without_think['output'] == sft_second.answer
    assert without_think_metadata['include_think'] is False
    assert without_think_metadata['stage_sources'] == {'nested': {'keep': 'kept'}}
    serialized = without_think_payloads['data.jsonl'].decode('utf-8')
    assert 'SECRET_THINK' not in serialized
    assert 'SECRET_NESTED_THINK' not in serialized

    dpo_metadata = {
        **_dpo_sample().metadata,
        'stage_sources': {'chosen_think': 'SECRET_CHOSEN_THINK'},
    }
    dpo_second = _dpo_sample(sample_id='dpo-2', metadata=dpo_metadata)
    dpo_payloads = _llamafactory_payloads(
        LlamaFactoryDpoExporter.to_zip_bytes([dpo_second], include_think=False)
    )
    dpo_records = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])
    assert [json.loads(record['metadata_json'])['sample_id'] for record in dpo_records] == ['dpo-2']
    assert dpo_records[0]['chosen'] == 'candidate A'
    assert dpo_records[0]['rejected'] == 'candidate B'
    assert json.loads(dpo_records[0]['metadata_json'])['include_think'] is False
    assert 'SECRET_CHOSEN_THINK' not in dpo_payloads['data.jsonl'].decode('utf-8')


def test_llamafactory_v2_exporters_preserve_approval_evidence_and_dpo_gates() -> None:
    pending = _sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError, match='status must be approved'):
        LlamaFactorySftExporter.to_zip_bytes([pending])
    unapproved_zip = LlamaFactorySftExporter.to_zip_bytes([pending], require_approved=False)
    unapproved_records = _llamafactory_jsonl_records(
        _llamafactory_payloads(unapproved_zip)['data.jsonl']
    )
    assert (
        json.loads(unapproved_records[0]['metadata_json'])['status']
        == DatasetStatus.NEEDS_REVIEW.value
    )
    with pytest.raises(DatasetValidationError, match='approved status'):
        read_llamafactory_sft_zip(unapproved_zip)
    assert read_llamafactory_sft_zip(unapproved_zip, require_approved=False) == [
        {
            'instruction': unapproved_records[0]['instruction'],
            'input': unapproved_records[0]['input'],
            'output': unapproved_records[0]['output'],
            'metadata': json.loads(unapproved_records[0]['metadata_json']),
        }
    ]

    without_evidence = _sample(evidence=[])
    with pytest.raises(DatasetValidationError, match='evidence reference is required'):
        LlamaFactorySftExporter.to_zip_bytes([without_evidence])
    with pytest.raises(DatasetValidationError, match='evidence reference is required'):
        LlamaFactoryDpoExporter.to_zip_bytes([_dpo_sample(evidence=[])])
    with pytest.raises(DatasetValidationError, match='chosen and rejected are required'):
        LlamaFactoryDpoExporter.to_zip_bytes([_sample()])
    dpo = _dpo_sample()
    with pytest.raises(DatasetValidationError, match='preferences must be different'):
        LlamaFactoryDpoExporter.to_zip_bytes([dpo.model_copy(update={'chosen': dpo.rejected})])
    mismatched = dpo.model_copy(
        update={'metadata': {**dpo.metadata, 'chosen_completion_id': 'other-candidate'}}
    )
    with pytest.raises(DatasetValidationError, match='completion identifiers'):
        LlamaFactoryDpoExporter.to_zip_bytes([mismatched])
    missing_reason = dpo.model_copy(
        update={
            'metadata': {
                key: value for key, value in dpo.metadata.items() if key != 'preference_reason'
            }
        }
    )
    with pytest.raises(DatasetValidationError, match='preference_reason'):
        LlamaFactoryDpoExporter.to_zip_bytes([missing_reason])
    missing_teacher = dpo.model_copy(
        update={
            'metadata': {
                key: value for key, value in dpo.metadata.items() if key != 'teacher_scoring'
            }
        }
    )
    with pytest.raises(DatasetValidationError, match='teacher_scoring'):
        LlamaFactoryDpoExporter.to_zip_bytes([missing_teacher])


def test_llamafactory_v2_zip_readers_reject_tampered_packages_and_records() -> None:
    sft_zip = LlamaFactorySftExporter.to_zip_bytes([_sample()])
    sft_payloads = _llamafactory_payloads(sft_zip)
    sft_info = json.loads(sft_payloads['dataset_info.json'])
    sft_raw = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])

    def sft_zip_with(records: list[dict[str, Any]]) -> bytes:
        return _llamafactory_v2_zip(records, sft_info)

    with pytest.raises(DatasetValidationError, match='readable ZIP package'):
        read_llamafactory_sft_zip(b'not-a-zip')
    with pytest.raises(DatasetValidationError, match='must contain exactly'):
        read_llamafactory_sft_zip(_llamafactory_zip({**sft_payloads, 'extra.txt': b'extra'}))
    with pytest.raises(DatasetValidationError, match='must contain exactly'):
        read_llamafactory_sft_zip(_llamafactory_zip({'data.jsonl': sft_payloads['data.jsonl']}))
    with pytest.raises(DatasetValidationError, match='must contain exactly'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    **sft_payloads,
                    'data.json': json.dumps(SftAlpacaExporter.to_records([_sample()])).encode(
                        'utf-8'
                    ),
                }
            )
        )
    with pytest.raises(DatasetValidationError, match='must contain exactly'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            buffer = BytesIO()
            with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
                archive.writestr('data.jsonl', b'{}')
                archive.writestr('dataset_info.json', b'{}')
                archive.writestr('data.jsonl', sft_payloads['data.jsonl'])
        read_llamafactory_sft_zip(buffer.getvalue())
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.json': json.dumps(SftAlpacaExporter.to_records([_sample()])).encode(
                        'utf-8'
                    ),
                    'dataset_info.json': sft_payloads['dataset_info.json'],
                }
            )
        )
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.jsonl': sft_payloads['data.jsonl'],
                    'dataset_info.json': json.dumps(_llamafactory_v1_info(dpo=False)).encode(
                        'utf-8'
                    ),
                }
            )
        )

    tampered_info = copy.deepcopy(sft_info)
    tampered_info['graphiti_sft']['columns']['prompt'] = 'output'
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_sft_zip(_llamafactory_v2_zip(sft_raw, tampered_info))
    tampered_info = copy.deepcopy(sft_info)
    tampered_info['graphiti_sft']['file_name'] = 'data.json'
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_sft_zip(_llamafactory_v2_zip(sft_raw, tampered_info))
    with pytest.raises(DatasetValidationError, match='not valid JSON'):
        read_llamafactory_sft_zip(
            _llamafactory_zip({'data.jsonl': sft_payloads['data.jsonl'], 'dataset_info.json': b'{'})
        )
    with pytest.raises(DatasetValidationError, match='must be UTF-8 JSON'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.jsonl': sft_payloads['data.jsonl'],
                    'dataset_info.json': b'\xff',
                }
            )
        )
    with pytest.raises(DatasetValidationError, match='UTF-8'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.jsonl': b'\xff',
                    'dataset_info.json': sft_payloads['dataset_info.json'],
                }
            )
        )
    with pytest.raises(DatasetValidationError, match='not valid JSON'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.jsonl': b'{',
                    'dataset_info.json': sft_payloads['dataset_info.json'],
                }
            )
        )
    for empty_payload in (b'', b'\n  \n'):
        with pytest.raises(DatasetValidationError, match='at least one JSON record'):
            read_llamafactory_sft_zip(
                _llamafactory_zip(
                    {
                        'data.jsonl': empty_payload,
                        'dataset_info.json': sft_payloads['dataset_info.json'],
                    }
                )
            )
    with pytest.raises(DatasetValidationError, match='must be a JSON object'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.jsonl': b'[]',
                    'dataset_info.json': sft_payloads['dataset_info.json'],
                }
            )
        )
    duplicate_line = json.dumps(sft_raw[0], ensure_ascii=False, separators=(',', ':'))
    duplicate_line = duplicate_line.replace(
        '"instruction":', '"instruction":"duplicate","instruction":', 1
    )
    with pytest.raises(DatasetValidationError, match='duplicate'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.jsonl': duplicate_line.encode('utf-8'),
                    'dataset_info.json': sft_payloads['dataset_info.json'],
                }
            )
        )

    def update_sft_metadata(
        record: dict[str, Any], mutate: Callable[[dict[str, Any]], None]
    ) -> None:
        metadata = json.loads(record['metadata_json'])
        mutate(metadata)
        record['metadata_json'] = json.dumps(metadata, ensure_ascii=False, separators=(',', ':'))

    for mutate, match in (
        (lambda record: record.pop('metadata_json'), 'missing required fields'),
        (lambda record: record.pop('instruction'), 'missing required fields'),
        (lambda record: record.update({'extra': 'x'}), 'unexpected field'),
        (
            lambda record: record.update({'metadata': json.loads(record['metadata_json'])}),
            'duplicate metadata columns',
        ),
        (
            lambda record: record.update({'metadata': json.loads(record.pop('metadata_json'))}),
            'unexpected field',
        ),
        (lambda record: record.update({'instruction': 123}), 'must be a string'),
        (lambda record: record.update({'output': 123}), 'must be a string'),
        (lambda record: record.update({'metadata_json': {'a': 1}}), 'must be a string'),
        (lambda record: record.update({'metadata_json': '{'}), 'not valid JSON'),
        (lambda record: record.update({'metadata_json': ''}), 'not valid JSON'),
        (lambda record: record.update({'metadata_json': '[]'}), 'must encode a JSON object'),
        (lambda record: record.update({'metadata_json': '"text"'}), 'must encode a JSON object'),
        (lambda record: record.update({'metadata_json': 'null'}), 'must encode a JSON object'),
        (lambda record: record.update({'metadata_json': '1'}), 'must encode a JSON object'),
        (
            lambda record: record.update({'metadata_json': '{"a":1,"a":2}'}),
            'duplicate',
        ),
        (
            lambda record: update_sft_metadata(
                record,
                lambda metadata: metadata.update({'status': DatasetStatus.NEEDS_REVIEW.value}),
            ),
            'approved status',
        ),
        (lambda record: record.update({'output': '   '}), 'output must not be empty'),
    ):
        records = copy.deepcopy(sft_raw)
        mutate(records[0])
        with pytest.raises(DatasetValidationError, match=match):
            read_llamafactory_sft_zip(sft_zip_with(records))

    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([_dpo_sample()])
    dpo_payloads = _llamafactory_payloads(dpo_zip)
    dpo_info = json.loads(dpo_payloads['dataset_info.json'])
    dpo_raw = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])

    def dpo_zip_with(records: list[dict[str, Any]]) -> bytes:
        return _llamafactory_v2_zip(records, dpo_info)

    def update_dpo_metadata(
        record: dict[str, Any], mutate: Callable[[dict[str, Any]], None]
    ) -> None:
        metadata = json.loads(record['metadata_json'])
        mutate(metadata)
        record['metadata_json'] = json.dumps(metadata, ensure_ascii=False, separators=(',', ':'))

    tampered_dpo_info = copy.deepcopy(dpo_info)
    tampered_dpo_info['graphiti_dpo']['ranking'] = 1
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_dpo_zip(_llamafactory_v2_zip(dpo_raw, tampered_dpo_info))
    tampered_dpo_info = copy.deepcopy(dpo_info)
    tampered_dpo_info['graphiti_dpo']['columns']['chosen'] = 'rejected'
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_dpo_zip(_llamafactory_v2_zip(dpo_raw, tampered_dpo_info))
    tampered_dpo_info = copy.deepcopy(dpo_info)
    tampered_dpo_info['graphiti_dpo']['file_name'] = 'data.json'
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_dpo_zip(_llamafactory_v2_zip(dpo_raw, tampered_dpo_info))

    for mutate, match in (
        (lambda record: record.pop('metadata_json'), 'missing required fields'),
        (lambda record: record.pop('system'), 'missing required fields'),
        (lambda record: record.update({'system': None}), 'system must be a string'),
        (lambda record: record.update({'system': 1}), 'system must be a string'),
        (lambda record: record.update({'extra': 'x'}), 'unexpected field'),
        (
            lambda record: record.update({'metadata': json.loads(record['metadata_json'])}),
            'duplicate metadata columns',
        ),
        (lambda record: record.update({'chosen': record['rejected']}), 'chosen and rejected'),
        (lambda record: record.update({'metadata_json': '{'}), 'not valid JSON'),
        (lambda record: record.update({'metadata_json': '[]'}), 'must encode a JSON object'),
        (lambda record: record.update({'metadata_json': {'a': 1}}), 'must be a string'),
        (
            lambda record: update_dpo_metadata(
                record,
                lambda metadata: metadata.update({'status': DatasetStatus.NEEDS_REVIEW.value}),
            ),
            'approved status',
        ),
        (
            lambda record: update_dpo_metadata(
                record, lambda metadata: metadata.pop('preference_reason')
            ),
            'preference_reason',
        ),
        (
            lambda record: update_dpo_metadata(
                record, lambda metadata: metadata.pop('teacher_scoring')
            ),
            'teacher_scoring',
        ),
        (
            lambda record: update_dpo_metadata(record, lambda metadata: metadata.pop('rubric')),
            'rubric is required',
        ),
        (
            lambda record: update_dpo_metadata(record, lambda metadata: metadata.pop('rewards')),
            'rewards are required',
        ),
    ):
        records = copy.deepcopy(dpo_raw)
        mutate(records[0])
        with pytest.raises(DatasetValidationError, match=match):
            read_llamafactory_dpo_zip(dpo_zip_with(records))

    unapproved_dpo = copy.deepcopy(dpo_raw)
    update_dpo_metadata(
        unapproved_dpo[0],
        lambda metadata: metadata.update({'status': DatasetStatus.NEEDS_REVIEW.value}),
    )
    unapproved_dpo_zip = dpo_zip_with(unapproved_dpo)
    with pytest.raises(DatasetValidationError, match='approved status'):
        read_llamafactory_dpo_zip(unapproved_dpo_zip)
    assert (
        read_llamafactory_dpo_zip(unapproved_dpo_zip, require_approved=False)[0]['metadata'][
            'status'
        ]
        == DatasetStatus.NEEDS_REVIEW.value
    )


def test_llamafactory_v1_legacy_zip_readers_accept_valid_packages_and_round_trip() -> None:
    sft_sample = _sample()
    dpo_sample = _dpo_sample()
    dpo_without_system = _dpo_sample(sample_id='dpo-v1-no-system', instruction='')
    sft_records = SftAlpacaExporter.to_records([sft_sample])
    dpo_records = DpoExporter.to_records([dpo_sample, dpo_without_system])
    sft_zip = _llamafactory_v1_zip(sft_records, dpo=False)
    dpo_zip = _llamafactory_v1_zip(dpo_records, dpo=True)

    sft_payloads = _llamafactory_payloads(sft_zip, names=('data.json', 'dataset_info.json'))
    dpo_payloads = _llamafactory_payloads(dpo_zip, names=('data.json', 'dataset_info.json'))
    assert json.loads(sft_payloads['dataset_info.json']) == _llamafactory_v1_info(dpo=False)
    assert json.loads(dpo_payloads['dataset_info.json']) == _llamafactory_v1_info(dpo=True)
    assert json.loads(sft_payloads['data.json']) == sft_records
    assert json.loads(dpo_payloads['data.json']) == dpo_records
    assert dpo_records[1]['system'] is None
    assert read_llamafactory_sft_zip(sft_zip) == sft_records
    assert read_llamafactory_dpo_zip(dpo_zip) == dpo_records
    validate_export_content('llamafactory_sft', sft_zip)
    validate_export_content('llamafactory_dpo', dpo_zip)


def test_llamafactory_v1_legacy_zip_readers_reject_tampered_packages_and_records() -> None:
    sft_records = SftAlpacaExporter.to_records([_sample()])
    sft_zip = _llamafactory_v1_zip(sft_records, dpo=False)
    sft_payloads = _llamafactory_payloads(sft_zip, names=('data.json', 'dataset_info.json'))
    with pytest.raises(DatasetValidationError, match='readable ZIP package'):
        read_llamafactory_sft_zip(b'not-a-zip')
    with pytest.raises(DatasetValidationError, match='must contain exactly'):
        read_llamafactory_sft_zip(_llamafactory_zip({**sft_payloads, 'extra.txt': b'extra'}))
    with pytest.raises(DatasetValidationError, match='must contain exactly'):
        read_llamafactory_sft_zip(_llamafactory_zip({'data.json': sft_payloads['data.json']}))
    with pytest.raises(DatasetValidationError, match='must contain exactly'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            buffer = BytesIO()
            with ZipFile(buffer, 'w', ZIP_DEFLATED) as archive:
                archive.writestr('data.json', b'[]')
                archive.writestr('dataset_info.json', b'{}')
                archive.writestr('data.json', sft_payloads['data.json'])
        read_llamafactory_sft_zip(buffer.getvalue())

    tampered_info = json.loads(sft_payloads['dataset_info.json'])
    tampered_info['graphiti_sft']['columns']['prompt'] = 'output'
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.json': sft_payloads['data.json'],
                    'dataset_info.json': json.dumps(tampered_info).encode('utf-8'),
                }
            )
        )
    tampered_info = json.loads(sft_payloads['dataset_info.json'])
    tampered_info['graphiti_sft']['file_name'] = 'data.jsonl'
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {
                    'data.json': sft_payloads['data.json'],
                    'dataset_info.json': json.dumps(tampered_info).encode('utf-8'),
                }
            )
        )
    with pytest.raises(DatasetValidationError, match='not valid JSON'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {'data.json': b'{', 'dataset_info.json': sft_payloads['dataset_info.json']}
            )
        )
    with pytest.raises(DatasetValidationError, match='non-empty JSON array'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {'data.json': b'[]', 'dataset_info.json': sft_payloads['dataset_info.json']}
            )
        )
    with pytest.raises(DatasetValidationError, match='non-empty JSON array'):
        read_llamafactory_sft_zip(
            _llamafactory_zip(
                {'data.json': b'{}', 'dataset_info.json': sft_payloads['dataset_info.json']}
            )
        )
    for mutate in (
        lambda record: record['metadata'].update({'status': DatasetStatus.NEEDS_REVIEW.value}),
        lambda record: record.update({'output': '   '}),
    ):
        records = json.loads(sft_payloads['data.json'])
        mutate(records[0])
        with pytest.raises(DatasetValidationError):
            read_llamafactory_sft_zip(
                _llamafactory_zip(
                    {
                        'data.json': json.dumps(records).encode('utf-8'),
                        'dataset_info.json': sft_payloads['dataset_info.json'],
                    }
                )
            )

    dpo_records = DpoExporter.to_records([_dpo_sample()])
    dpo_zip = _llamafactory_v1_zip(dpo_records, dpo=True)
    dpo_payloads = _llamafactory_payloads(dpo_zip, names=('data.json', 'dataset_info.json'))
    for mutate, match in (
        (lambda record: record.pop('system'), 'system must be a string or null'),
        (lambda record: record.update({'chosen': record['rejected']}), 'chosen and rejected'),
        (
            lambda record: record['metadata'].update({'status': DatasetStatus.NEEDS_REVIEW.value}),
            'approved status',
        ),
    ):
        records = json.loads(dpo_payloads['data.json'])
        mutate(records[0])
        with pytest.raises(DatasetValidationError, match=match):
            read_llamafactory_dpo_zip(
                _llamafactory_zip(
                    {
                        'data.json': json.dumps(records).encode('utf-8'),
                        'dataset_info.json': dpo_payloads['dataset_info.json'],
                    }
                )
            )


def test_llamafactory_archive_readers_share_strict_json_decoding() -> None:
    sft_payloads = _llamafactory_payloads(LlamaFactorySftExporter.to_zip_bytes([_sample()]))
    sft_info = sft_payloads['dataset_info.json']
    sft_raw = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])[0]

    duplicate_info_zip = _llamafactory_zip(
        {
            'data.jsonl': sft_payloads['data.jsonl'],
            'dataset_info.json': b'{"graphiti_sft":{},"graphiti_sft":{}}',
        }
    )
    with pytest.raises(DatasetValidationError, match='duplicate JSON key'):
        read_llamafactory_sft_zip(duplicate_info_zip)

    non_finite_info_zip = _llamafactory_zip(
        {
            'data.jsonl': sft_payloads['data.jsonl'],
            'dataset_info.json': b'{"graphiti_sft":NaN}',
        }
    )
    with pytest.raises(DatasetValidationError, match='non-finite JSON number'):
        read_llamafactory_sft_zip(non_finite_info_zip)

    duplicate_metadata_zip = _llamafactory_v2_zip(
        [{**sft_raw, 'metadata_json': '{"value":1,"value":2}'}],
        json.loads(sft_info),
    )
    with pytest.raises(DatasetValidationError, match='duplicate JSON key'):
        read_llamafactory_sft_zip(duplicate_metadata_zip)

    for metadata_json in ('{"value":NaN}', '{"value":-Infinity}', '{"value":1e999}'):
        non_finite_metadata_zip = _llamafactory_v2_zip(
            [{**sft_raw, 'metadata_json': metadata_json}],
            json.loads(sft_info),
        )
        with pytest.raises(DatasetValidationError, match='non-finite JSON number'):
            read_llamafactory_sft_zip(non_finite_metadata_zip)

    duplicate_record_zip = _llamafactory_zip(
        {
            'data.jsonl': (sft_payloads['data.jsonl'] + b'\n{"instruction":"a","instruction":"b"}'),
            'dataset_info.json': sft_info,
        }
    )
    with pytest.raises(DatasetValidationError, match='line 2 has duplicate JSON keys'):
        read_llamafactory_sft_zip(duplicate_record_zip)

    non_finite_record_zip = _llamafactory_zip(
        {
            'data.jsonl': (
                sft_payloads['data.jsonl'] + b'\n{"instruction":"a","metadata":{"value":Infinity}}'
            ),
            'dataset_info.json': sft_info,
        }
    )
    with pytest.raises(DatasetValidationError, match='line 2 contains a non-finite'):
        read_llamafactory_sft_zip(non_finite_record_zip)

    numbered_lines = '\n'.join(
        ['', sft_payloads['data.jsonl'].decode('utf-8'), '   ', '{"bad":']
    ).encode('utf-8')
    with pytest.raises(DatasetValidationError, match='data.jsonl line 4 is not valid JSON'):
        read_llamafactory_sft_zip(
            _llamafactory_zip({'data.jsonl': numbered_lines, 'dataset_info.json': sft_info})
        )

    legacy_info = json.dumps(_llamafactory_v1_info(dpo=False)).encode('utf-8')
    duplicate_legacy_zip = _llamafactory_zip(
        {
            'data.json': b'[{"instruction":"a","instruction":"b"}]',
            'dataset_info.json': legacy_info,
        }
    )
    with pytest.raises(DatasetValidationError, match='duplicate JSON key'):
        read_llamafactory_sft_zip(duplicate_legacy_zip)

    non_finite_legacy_zip = _llamafactory_zip(
        {
            'data.json': b'[{"instruction":"a","metadata":{"value":1e999}}]',
            'dataset_info.json': legacy_info,
        }
    )
    with pytest.raises(DatasetValidationError, match='non-finite JSON number'):
        read_llamafactory_sft_zip(non_finite_legacy_zip)


@pytest.mark.parametrize(
    ('reader', 'dpo'),
    [
        (read_llamafactory_sft_zip, False),
        (read_llamafactory_dpo_zip, True),
    ],
    ids=['sft', 'dpo'],
)
def test_llamafactory_zip_readers_reject_small_synthetic_duplicate_json_keys(
    reader: Callable[[bytes], list[dict[str, Any]]], dpo: bool
) -> None:
    v2_info = json.dumps(
        LlamaFactoryDpoExporter.dataset_info() if dpo else LlamaFactorySftExporter.dataset_info(),
        ensure_ascii=False,
    ).encode('utf-8')
    legacy_info = json.dumps(_llamafactory_v1_info(dpo=dpo), ensure_ascii=False).encode('utf-8')

    duplicate_v2_record = _llamafactory_zip(
        {
            'data.jsonl': b'{"prompt":"a","prompt":"b"}',
            'dataset_info.json': v2_info,
        }
    )
    with pytest.raises(DatasetValidationError, match='duplicate JSON key'):
        reader(duplicate_v2_record)

    duplicate_legacy_record = _llamafactory_zip(
        {
            'data.json': b'[{"prompt":"a","prompt":"b"}]',
            'dataset_info.json': legacy_info,
        }
    )
    with pytest.raises(DatasetValidationError, match='duplicate JSON key'):
        reader(duplicate_legacy_record)

    duplicate_info = _llamafactory_zip(
        {
            'data.jsonl': b'{"a":1}',
            'dataset_info.json': b'{"a":1,"a":2}',
        }
    )
    with pytest.raises(DatasetValidationError, match='duplicate JSON key'):
        reader(duplicate_info)

    synthetic_record = (
        {'prompt': 'a', 'chosen': 'b', 'rejected': 'c', 'system': ''}
        if dpo
        else {'instruction': 'a', 'input': 'b', 'output': 'c'}
    )
    synthetic_record['metadata_json'] = '{"value":1,"value":2}'
    duplicate_metadata = _llamafactory_zip(
        {
            'data.jsonl': json.dumps(synthetic_record).encode('utf-8'),
            'dataset_info.json': v2_info,
        }
    )
    with pytest.raises(DatasetValidationError, match='duplicate JSON key'):
        reader(duplicate_metadata)


@pytest.mark.parametrize('separator', ['\u2028', '\u2029', '\u0085'])
def test_sft_jsonl_and_llamafactory_zip_preserve_unicode_line_separators(
    separator: str,
) -> None:
    samples = [
        _sample(
            sample_id='sft-unicode-1',
            instruction=f'按模板回答{separator}并保留正文。',
            answer=f'第一段{separator}第二段',
            metadata={'note': f'保留{separator}元数据'},
        ),
        _sample(
            sample_id='sft-unicode-2',
            instruction='',
            metadata={'note': f'第二条{separator}元数据'},
        ),
    ]
    expected_records = SftAlpacaExporter.to_records(samples)
    jsonl = SftAlpacaExporter.to_jsonl(samples)
    assert separator in jsonl
    assert read_alpaca_jsonl(jsonl) == expected_records

    zip_bytes = LlamaFactorySftExporter.to_zip_bytes(samples)
    payloads = _llamafactory_payloads(zip_bytes)
    assert separator in payloads['data.jsonl'].decode('utf-8')
    assert read_llamafactory_sft_zip(zip_bytes) == expected_records

    legacy_zip = _llamafactory_v1_zip(expected_records, dpo=False)
    legacy_payloads = _llamafactory_payloads(legacy_zip, names=('data.json', 'dataset_info.json'))
    assert separator in legacy_payloads['data.json'].decode('utf-8')
    assert read_llamafactory_sft_zip(legacy_zip) == expected_records


@pytest.mark.parametrize('separator', ['\u2028', '\u2029', '\u0085'])
def test_dpo_jsonl_and_llamafactory_zip_preserve_unicode_line_separators(
    separator: str,
) -> None:
    base_metadata = _dpo_sample().metadata
    samples = [
        _dpo_sample(
            sample_id='dpo-unicode-1',
            instruction=f'系统说明{separator}保持完整。',
            metadata={
                **base_metadata,
                'note': f'保留{separator}元数据',
                'preference_reason': f'第一候选{separator}更完整。',
            },
        ),
        _dpo_sample(
            sample_id='dpo-unicode-2',
            instruction='',
            metadata={**base_metadata, 'note': f'第二条{separator}元数据'},
        ),
    ]
    expected_records = DpoExporter.to_records(samples)
    jsonl = DpoExporter.to_jsonl(samples)
    assert separator in jsonl
    assert read_dpo_jsonl(jsonl) == expected_records

    zip_bytes = LlamaFactoryDpoExporter.to_zip_bytes(samples)
    payloads = _llamafactory_payloads(zip_bytes)
    assert separator in payloads['data.jsonl'].decode('utf-8')
    assert read_llamafactory_dpo_zip(zip_bytes) == expected_records

    legacy_zip = _llamafactory_v1_zip(expected_records, dpo=True)
    legacy_payloads = _llamafactory_payloads(legacy_zip, names=('data.json', 'dataset_info.json'))
    assert separator in legacy_payloads['data.json'].decode('utf-8')
    assert read_llamafactory_dpo_zip(legacy_zip) == expected_records


def test_llamafactory_dpo_reader_requires_boolean_ranking() -> None:
    payloads = _llamafactory_payloads(LlamaFactoryDpoExporter.to_zip_bytes([_dpo_sample()]))
    dataset_info = json.loads(payloads['dataset_info.json'])
    assert dataset_info['graphiti_dpo']['ranking'] is True
    for invalid_ranking in (1, 'true', None):
        tampered_info = copy.deepcopy(dataset_info)
        tampered_info['graphiti_dpo']['ranking'] = invalid_ranking
        tampered = _llamafactory_v2_zip(
            _llamafactory_jsonl_records(payloads['data.jsonl']), tampered_info
        )
        with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
            read_llamafactory_dpo_zip(tampered)

    legacy_records = DpoExporter.to_records([_dpo_sample()])
    legacy_zip = _llamafactory_v1_zip(legacy_records, dpo=True)
    legacy_payloads = _llamafactory_payloads(legacy_zip, names=('data.json', 'dataset_info.json'))
    legacy_info = json.loads(legacy_payloads['dataset_info.json'])
    legacy_info['graphiti_dpo']['ranking'] = 1
    tampered_legacy = _llamafactory_zip(
        {
            'data.json': legacy_payloads['data.json'],
            'dataset_info.json': json.dumps(legacy_info).encode('utf-8'),
        }
    )
    with pytest.raises(DatasetValidationError, match='documented LLaMA-Factory column mapping'):
        read_llamafactory_dpo_zip(tampered_legacy)


def test_llamafactory_documented_columns_leave_metadata_unmapped_for_preprocessing() -> None:
    """Verify static documented column mappings and the unmapped metadata boundary.

    Official guidance: https://llamafactory.readthedocs.io/en/latest/getting_started/data_preparation.html
    Actual LLaMA-Factory loading and preprocessing are outside this unit check.
    """

    sft_zip = LlamaFactorySftExporter.to_zip_bytes([_sample()])
    sft_payloads = _llamafactory_payloads(sft_zip)
    sft_info = json.loads(sft_payloads['dataset_info.json'])['graphiti_sft']
    sft_records = _llamafactory_jsonl_records(sft_payloads['data.jsonl'])
    mapped_sft_columns = set(sft_info['columns'].values())
    assert mapped_sft_columns == {'instruction', 'input', 'output'}
    assert 'metadata_json' not in mapped_sft_columns
    for record in sft_records:
        assert set(record) - mapped_sft_columns == {'metadata_json'}
        assert isinstance(record['metadata_json'], str)
        assert isinstance(json.loads(record['metadata_json']), dict)

    dpo_zip = LlamaFactoryDpoExporter.to_zip_bytes([_dpo_sample()])
    dpo_payloads = _llamafactory_payloads(dpo_zip)
    dpo_info = json.loads(dpo_payloads['dataset_info.json'])['graphiti_dpo']
    dpo_records = _llamafactory_jsonl_records(dpo_payloads['data.jsonl'])
    mapped_dpo_columns = set(dpo_info['columns'].values())
    assert dpo_info['ranking'] is True
    assert mapped_dpo_columns == {'prompt', 'chosen', 'rejected', 'system'}
    assert 'metadata_json' not in mapped_dpo_columns
    for record in dpo_records:
        assert set(record) - mapped_dpo_columns == {'metadata_json'}
        assert isinstance(record['metadata_json'], str)
        assert isinstance(json.loads(record['metadata_json']), dict)


def test_llamafactory_sft_prompt_and_dpo_sharegpt_system_mapping_is_explicit() -> None:
    """The same sample instruction is an SFT prompt but a ShareGPT/DPO system turn."""

    instruction = '统一指令。'
    sample = _sample(instruction=instruction)
    dpo_sample = _dpo_sample(instruction=instruction)

    sft_record = SftAlpacaExporter.to_records([sample])[0]
    assert sft_record['instruction'] == instruction
    assert 'system' not in sft_record
    raw_sft = _llamafactory_jsonl_records(
        _llamafactory_payloads(LlamaFactorySftExporter.to_zip_bytes([sample]))['data.jsonl']
    )[0]
    assert raw_sft['instruction'] == instruction
    assert 'system' not in raw_sft

    sharegpt = SftShareGptExporter.to_records([sample])[0]
    assert sharegpt['conversations'][0] == {'from': 'system', 'value': instruction}
    dpo_record = DpoExporter.to_records([dpo_sample])[0]
    assert dpo_record['system'] == instruction
    raw_dpo = _llamafactory_jsonl_records(
        _llamafactory_payloads(LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample]))['data.jsonl']
    )[0]
    assert raw_dpo['system'] == instruction


@pytest.mark.parametrize(
    ('exporter', 'reader', 'format_name', 'dpo', 'training_fields'),
    [
        (
            LlamaFactorySftExporter,
            read_llamafactory_sft_zip,
            'llamafactory_sft',
            False,
            ('instruction', 'input', 'output'),
        ),
        (
            LlamaFactoryDpoExporter,
            read_llamafactory_dpo_zip,
            'llamafactory_dpo',
            True,
            ('prompt', 'chosen', 'rejected', 'system'),
        ),
    ],
)
def test_llamafactory_trainer_projection_removes_only_metadata_json(
    exporter: Any,
    reader: Callable[..., list[dict[str, Any]]],
    format_name: str,
    dpo: bool,
    training_fields: tuple[str, ...],
) -> None:
    sample = _dpo_sample() if dpo else _sample()
    canonical = exporter.to_zip_bytes([sample])
    source_payloads = _llamafactory_payloads(canonical)
    source_records = _llamafactory_jsonl_records(source_payloads['data.jsonl'])

    projected = project_llamafactory_trainer_zip(canonical, format_name=format_name)
    assert projected == project_llamafactory_trainer_zip(canonical, format_name=format_name)
    projected_payloads = _llamafactory_payloads(projected)
    assert projected_payloads['dataset_info.json'] == source_payloads['dataset_info.json']
    projected_records = _llamafactory_jsonl_records(projected_payloads['data.jsonl'])
    assert len(projected_records) == len(source_records)
    for source, result in zip(source_records, projected_records, strict=True):
        assert set(source) == set(training_fields) | {'metadata_json'}
        assert result == {field: source[field] for field in training_fields}
        assert all(isinstance(result[field], str) for field in training_fields)

    assert canonical != projected
    assert reader(canonical)
    with pytest.raises(DatasetValidationError, match='missing required fields'):
        reader(projected)
    with pytest.raises(DatasetValidationError, match='missing required fields'):
        project_llamafactory_trainer_zip(projected, format_name=format_name)


@pytest.mark.parametrize(
    ('exporter', 'format_name'),
    [
        (LlamaFactorySftExporter, 'llamafactory_sft'),
        (LlamaFactoryDpoExporter, 'llamafactory_dpo'),
    ],
)
def test_llamafactory_trainer_projection_is_arrow_readable_without_metadata_column(
    exporter: Any, format_name: str
) -> None:
    pa_json = pytest.importorskip('pyarrow.json')
    sample = _dpo_sample() if format_name == 'llamafactory_dpo' else _sample()
    projected = project_llamafactory_trainer_zip(
        exporter.to_zip_bytes([sample]), format_name=format_name
    )
    table = pa_json.read_json(BytesIO(_llamafactory_payloads(projected)['data.jsonl']))
    assert table.num_rows == 1
    assert 'metadata_json' not in table.column_names


def test_llamafactory_trainer_projection_requires_canonical_validation() -> None:
    payloads = _llamafactory_payloads(LlamaFactorySftExporter.to_zip_bytes([_sample()]))
    info = json.loads(payloads['dataset_info.json'])
    records = _llamafactory_jsonl_records(payloads['data.jsonl'])
    metadata = json.loads(records[0]['metadata_json'])
    metadata['status'] = 'draft'
    records[0]['metadata_json'] = json.dumps(metadata, ensure_ascii=False)
    tampered = _llamafactory_v2_zip(records, info)
    with pytest.raises(DatasetValidationError, match='must have approved status'):
        project_llamafactory_trainer_zip(tampered, format_name='llamafactory_sft')


@pytest.mark.parametrize(
    ('format_name', 'dpo'),
    [('llamafactory_sft', False), ('llamafactory_dpo', True)],
)
def test_llamafactory_trainer_projection_rejects_legacy_packages(
    format_name: str, dpo: bool
) -> None:
    records = (
        DpoExporter.to_records([_dpo_sample()])
        if dpo
        else SftAlpacaExporter.to_records([_sample()])
    )
    legacy = _llamafactory_v1_zip(records, dpo=dpo)
    assert read_llamafactory_dpo_zip(legacy) if dpo else read_llamafactory_sft_zip(legacy)
    with pytest.raises(
        DatasetValidationError,
        match=r'legacy data\.json packages are not projected',
    ):
        project_llamafactory_trainer_zip(legacy, format_name=format_name)


def test_llamafactory_trainer_projection_rejects_unknown_format() -> None:
    with pytest.raises(DatasetValidationError, match='unsupported dataset export format'):
        project_llamafactory_trainer_zip(
            LlamaFactorySftExporter.to_zip_bytes([_sample()]),
            format_name='llamafactory_unknown',
        )


def test_llamafactory_trainer_projection_reuses_archive_budgets(monkeypatch) -> None:
    canonical = LlamaFactorySftExporter.to_zip_bytes([_sample()])
    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_DATA_BYTES', 1)
        with pytest.raises(
            DatasetValidationError,
            match=r'^LLaMA-Factory SFT ZIP package member data\.jsonl '
            r'exceeds the allowed size$',
        ):
            project_llamafactory_trainer_zip(canonical, format_name='llamafactory_sft')
    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_INPUT_BYTES', len(canonical) - 1)
        with pytest.raises(
            DatasetValidationError,
            match=r'^LLaMA-Factory SFT ZIP package exceeds the allowed input size$',
        ):
            project_llamafactory_trainer_zip(canonical, format_name='llamafactory_sft')


def test_llamafactory_trainer_projection_cli_writes_copy_without_replacing_input(
    tmp_path: Path,
) -> None:
    canonical = LlamaFactorySftExporter.to_zip_bytes([_sample()])
    source = tmp_path / 'canonical.zip'
    source.write_bytes(canonical)
    destination = tmp_path / 'trainer-only.zip'
    repo_root = Path(__file__).resolve().parents[2]
    script = repo_root / 'scripts' / 'project_llamafactory_trainer.py'
    env = {
        **os.environ,
        'PYTHONPATH': os.pathsep.join(filter(None, [str(repo_root), os.environ.get('PYTHONPATH')])),
    }
    command = [
        sys.executable,
        str(script),
        str(source),
        '--format',
        'llamafactory_sft',
        '--output',
        str(destination),
    ]
    completed = subprocess.run(
        command, cwd=repo_root, env=env, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert destination.read_bytes() == project_llamafactory_trainer_zip(
        canonical, format_name='llamafactory_sft'
    )
    assert source.read_bytes() == canonical

    existing = destination.read_bytes()
    repeated = subprocess.run(
        command, cwd=repo_root, env=env, capture_output=True, text=True, check=False
    )
    assert repeated.returncode == 2
    assert 'output already exists' in repeated.stderr
    assert destination.read_bytes() == existing

    fifo = tmp_path / 'fifo.zip'
    os.mkfifo(fifo)
    fifo_output = tmp_path / 'fifo-output.zip'
    nonregular = subprocess.run(
        [
            command[0],
            command[1],
            str(fifo),
            '--format',
            'llamafactory_sft',
            '--output',
            str(fifo_output),
        ],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert nonregular.returncode == 1
    assert 'input must be a regular file' in nonregular.stderr
    assert not fifo_output.exists()

    refused = subprocess.run(
        [*command[:-1], str(source)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode == 2
    assert 'must not replace the canonical input artifact' in refused.stderr
    assert source.read_bytes() == canonical

    hardlink = tmp_path / 'hardlink.zip'
    os.link(source, hardlink)
    linked_refused = subprocess.run(
        [*command[:-1], str(hardlink)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert linked_refused.returncode == 2
    assert 'must not replace the canonical input artifact' in linked_refused.stderr
    assert source.read_bytes() == canonical


def _load_projection_script():
    path = Path(__file__).resolve().parents[2] / 'scripts' / 'project_llamafactory_trainer.py'
    spec = importlib.util.spec_from_file_location('graphiti_llamafactory_projection', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ('exporter', 'format_name'),
    [
        (LlamaFactorySftExporter, 'llamafactory_sft'),
        (LlamaFactoryDpoExporter, 'llamafactory_dpo'),
    ],
)
def test_llamafactory_trainer_projection_reads_zip_and_metadata_once(
    monkeypatch, exporter: Any, format_name: str
) -> None:
    counts = {'zip_reads': 0, 'metadata_decodes': 0}
    original_read = datasets_module._read_llamafactory_zip_documents
    original_metadata = datasets_module._parse_llamafactory_metadata_json

    def counting_read(*args: Any, **kwargs: Any) -> Any:
        counts['zip_reads'] += 1
        return original_read(*args, **kwargs)

    def counting_metadata(*args: Any, **kwargs: Any) -> Any:
        counts['metadata_decodes'] += 1
        return original_metadata(*args, **kwargs)

    monkeypatch.setattr(datasets_module, '_read_llamafactory_zip_documents', counting_read)
    monkeypatch.setattr(datasets_module, '_parse_llamafactory_metadata_json', counting_metadata)
    sample = _dpo_sample() if format_name == 'llamafactory_dpo' else _sample()
    project_llamafactory_trainer_zip(exporter.to_zip_bytes([sample]), format_name=format_name)
    assert counts == {'zip_reads': 1, 'metadata_decodes': 1}


def test_llamafactory_trainer_read_is_bounded_on_one_handle(monkeypatch, tmp_path: Path) -> None:
    script = _load_projection_script()
    source = tmp_path / 'source.zip'
    source.write_bytes(b'12345')
    monkeypatch.setattr(script, 'LLAMAFACTORY_MAX_INPUT_BYTES', 4)
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        script._read_bounded(source)

    class _UnderreportedStatus:
        st_mode = stat.S_IFREG | 0o600
        st_size = 0

    monkeypatch.setattr(script.os, 'fstat', lambda descriptor: _UnderreportedStatus())
    with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
        script._read_bounded(source)


def test_llamafactory_trainer_publish_never_replaces_existing_destination(
    tmp_path: Path,
) -> None:
    script = _load_projection_script()
    destination = tmp_path / 'trainer-only.zip'
    destination.write_bytes(b'authoritative')
    with pytest.raises(FileExistsError):
        script._publish_exclusive(destination, b'projected')
    assert destination.read_bytes() == b'authoritative'
    assert not list(tmp_path.glob('.*.tmp'))

    target = tmp_path / 'target.zip'
    target.write_bytes(b'target')
    symlink = tmp_path / 'symlink.zip'
    symlink.symlink_to(target)
    dangling = tmp_path / 'dangling.zip'
    dangling.symlink_to(tmp_path / 'missing.zip')
    for linked in (symlink, dangling):
        with pytest.raises(FileExistsError):
            script._publish_exclusive(linked, b'projected')
    assert symlink.is_symlink() and target.read_bytes() == b'target'
    assert dangling.is_symlink() and not dangling.exists()

    source = tmp_path / 'canonical.zip'
    source.write_bytes(b'canonical')
    hardlink = tmp_path / 'hardlink.zip'
    os.link(source, hardlink)
    with pytest.raises(FileExistsError):
        script._publish_exclusive(hardlink, b'projected')
    assert source.read_bytes() == b'canonical'
    assert not list(tmp_path.glob('.*.tmp'))


def test_llamafactory_trainer_publish_cleans_staging_after_failure(
    monkeypatch, tmp_path: Path
) -> None:
    script = _load_projection_script()
    destination = tmp_path / 'trainer-only.zip'

    def failing_fsync(descriptor: int) -> None:
        raise OSError('injected staging failure')

    with monkeypatch.context() as patch:
        patch.setattr(script.os, 'fsync', failing_fsync)
        with pytest.raises(OSError, match='injected staging failure'):
            script._publish_exclusive(destination, b'projected')
    assert not destination.exists()
    assert not list(tmp_path.glob('.*.tmp'))

    def failing_link(source: object, target: object) -> None:
        raise OSError('injected publication failure')

    with monkeypatch.context() as patch:
        patch.setattr(script.os, 'link', failing_link)
        with pytest.raises(OSError, match='injected publication failure'):
            script._publish_exclusive(destination, b'projected')
    assert not destination.exists()
    assert not list(tmp_path.glob('.*.tmp'))


def _llamafactory_budget_fixture(kind: str, legacy: bool) -> tuple:
    if kind == 'sft':
        sample = _sample()
        expected = SftAlpacaExporter.to_records([sample])
        reader = read_llamafactory_sft_zip
        format_name = 'LLaMA-Factory SFT'
        data_name = 'data.json' if legacy else 'data.jsonl'
        zip_bytes = (
            _llamafactory_v1_zip(expected, dpo=False)
            if legacy
            else LlamaFactorySftExporter.to_zip_bytes([sample])
        )
    else:
        sample = _dpo_sample()
        expected = DpoExporter.to_records([sample])
        reader = read_llamafactory_dpo_zip
        format_name = 'LLaMA-Factory DPO'
        data_name = 'data.json' if legacy else 'data.jsonl'
        zip_bytes = (
            _llamafactory_v1_zip(expected, dpo=True)
            if legacy
            else LlamaFactoryDpoExporter.to_zip_bytes([sample])
        )
    with ZipFile(BytesIO(zip_bytes)) as archive:
        sizes = {entry.filename: entry.file_size for entry in archive.infolist()}
    return (
        reader,
        format_name,
        data_name,
        zip_bytes,
        expected,
        sizes[data_name],
        sizes['dataset_info.json'],
    )


def _set_llamafactory_budgets(
    monkeypatch,
    *,
    input_bytes: int,
    data_bytes: int,
    info_bytes: int,
    total_bytes: int,
) -> None:
    monkeypatch.setattr(datasets_module, 'LLAMAFACTORY_MAX_INPUT_BYTES', input_bytes)
    monkeypatch.setattr(datasets_module, 'LLAMAFACTORY_MAX_DATA_BYTES', data_bytes)
    monkeypatch.setattr(datasets_module, 'LLAMAFACTORY_MAX_DATASET_INFO_BYTES', info_bytes)
    monkeypatch.setattr(datasets_module, 'LLAMAFACTORY_MAX_UNCOMPRESSED_BYTES', total_bytes)


@pytest.mark.parametrize(
    ('kind', 'legacy'),
    [('sft', False), ('sft', True), ('dpo', False), ('dpo', True)],
)
def test_llamafactory_zip_readers_accept_stored_members(kind: str, legacy: bool) -> None:
    reader, _, data_name, zip_bytes, expected, _, _ = _llamafactory_budget_fixture(kind, legacy)
    names = (data_name, 'dataset_info.json')
    stored_zip = _llamafactory_zip(
        _llamafactory_payloads(zip_bytes, names=names), compression=ZIP_STORED
    )
    with ZipFile(BytesIO(stored_zip)) as archive:
        assert {entry.compress_type for entry in archive.infolist()} == {ZIP_STORED}
    assert reader(stored_zip) == expected


@pytest.mark.parametrize('compression', [ZIP_BZIP2, ZIP_LZMA])
@pytest.mark.parametrize(
    ('kind', 'legacy'),
    [('sft', False), ('sft', True), ('dpo', False), ('dpo', True)],
)
def test_llamafactory_zip_readers_reject_unsupported_compression_before_opening_member(
    monkeypatch, kind: str, legacy: bool, compression: int
) -> None:
    reader, format_name, data_name, zip_bytes, _, _, _ = _llamafactory_budget_fixture(kind, legacy)
    names = (data_name, 'dataset_info.json')
    payloads = _llamafactory_payloads(zip_bytes, names=names)

    def fail_open(*args: object, **kwargs: object) -> None:
        raise AssertionError('ZIP member content was opened before compression checks')

    for unsupported_name in names:
        alternate_zip = _llamafactory_zip(
            payloads,
            member_compression={unsupported_name: compression},
        )
        with monkeypatch.context() as patch:
            patch.setattr(ZipFile, 'open', fail_open)
            with pytest.raises(DatasetValidationError) as error:
                reader(alternate_zip)
        assert str(error.value) == (
            f'{format_name} ZIP package member {unsupported_name} uses an unsupported '
            'compression method'
        )


@pytest.mark.parametrize(
    ('kind', 'legacy'),
    [('sft', False), ('sft', True), ('dpo', False), ('dpo', True)],
)
def test_llamafactory_zip_readers_enforce_input_member_and_total_budget_edges(
    monkeypatch, kind: str, legacy: bool
) -> None:
    reader, format_name, data_name, zip_bytes, expected, data_size, info_size = (
        _llamafactory_budget_fixture(kind, legacy)
    )
    total_size = data_size + info_size

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size + 1,
        info_bytes=info_size + 1,
        total_bytes=total_size + 1,
    )
    assert reader(zip_bytes) == expected

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes) - 1,
        data_bytes=data_size + 1,
        info_bytes=info_size + 1,
        total_bytes=total_size + 1,
    )
    with pytest.raises(
        DatasetValidationError,
        match=rf'^{format_name} ZIP package exceeds the allowed input size$',
    ):
        reader(zip_bytes)

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size + 1,
        info_bytes=info_size,
        total_bytes=total_size + 1,
    )
    assert reader(zip_bytes) == expected

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size + 1,
        info_bytes=info_size - 1,
        total_bytes=total_size + 1,
    )
    with pytest.raises(
        DatasetValidationError,
        match=rf'^{format_name} ZIP package member dataset_info\.json exceeds the allowed size$',
    ):
        reader(zip_bytes)

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size,
        info_bytes=info_size + 1,
        total_bytes=total_size + 1,
    )
    assert reader(zip_bytes) == expected

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size - 1,
        info_bytes=info_size + 1,
        total_bytes=total_size + 1,
    )
    with pytest.raises(
        DatasetValidationError,
        match=rf'^{format_name} ZIP package member {data_name} exceeds the allowed size$',
    ):
        reader(zip_bytes)

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size + 1,
        info_bytes=info_size + 1,
        total_bytes=total_size,
    )
    assert reader(zip_bytes) == expected

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size + 1,
        info_bytes=info_size + 1,
        total_bytes=total_size - 1,
    )
    with pytest.raises(
        DatasetValidationError,
        match=rf'^{format_name} ZIP package expands beyond the allowed size$',
    ):
        reader(zip_bytes)


def test_llamafactory_zip_readers_reject_oversize_before_reading_member_content(
    monkeypatch,
) -> None:
    (
        reader,
        format_name,
        data_name,
        zip_bytes,
        _,
        data_size,
        info_size,
    ) = _llamafactory_budget_fixture('sft', False)
    total_size = data_size + info_size

    def fail_open(*args: object, **kwargs: object) -> None:
        raise AssertionError('ZIP member content was opened before size checks')

    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'ZipFile', fail_open)
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_INPUT_BYTES', len(zip_bytes) - 1)
        with pytest.raises(DatasetValidationError, match='exceeds the allowed input size'):
            reader(zip_bytes)

    patch = monkeypatch
    patch.setattr(ZipFile, 'open', fail_open)
    for info_bytes, data_bytes, total_bytes, message in (
        (
            info_size - 1,
            data_size + 1,
            total_size + 1,
            f'{format_name} ZIP package member dataset_info.json exceeds the allowed size',
        ),
        (
            info_size + 1,
            data_size - 1,
            total_size + 1,
            f'{format_name} ZIP package member {data_name} exceeds the allowed size',
        ),
        (
            info_size + 1,
            data_size + 1,
            total_size - 1,
            f'{format_name} ZIP package expands beyond the allowed size',
        ),
    ):
        _set_llamafactory_budgets(
            patch,
            input_bytes=len(zip_bytes),
            data_bytes=data_bytes,
            info_bytes=info_bytes,
            total_bytes=total_bytes,
        )
        with pytest.raises(DatasetValidationError, match=f'^{message}$'):
            reader(zip_bytes)


def test_llamafactory_zip_readers_stream_members_in_bounded_chunks(monkeypatch) -> None:
    reader, _, _, zip_bytes, expected, data_size, _ = _llamafactory_budget_fixture('dpo', False)
    chunk_size = 7
    monkeypatch.setattr(datasets_module, 'LLAMAFACTORY_READ_CHUNK_BYTES', chunk_size)
    read_sizes: list[int] = []
    original_read = zipfile.ZipExtFile.read

    def recording_read(self, n: int = -1) -> bytes:
        read_sizes.append(n)
        return original_read(self, n)

    monkeypatch.setattr(zipfile.ZipExtFile, 'read', recording_read)
    assert reader(zip_bytes) == expected
    assert read_sizes
    assert all(0 < size <= chunk_size for size in read_sizes)
    assert len(read_sizes) > data_size // chunk_size


@pytest.mark.parametrize(
    ('extra_budget', 'error_message'),
    [
        (10, 'member data.jsonl expands beyond the allowed size'),
        (100, 'member data.jsonl exceeds its declared size'),
    ],
)
def test_llamafactory_zip_readers_enforce_actual_member_read_limits(
    monkeypatch, extra_budget: int, error_message: str
) -> None:
    reader, _, _, zip_bytes, _, data_size, info_size = _llamafactory_budget_fixture('sft', False)
    original_open = ZipFile.open

    class ExcessStream:
        def __init__(self, stream: Any) -> None:
            self.stream = stream
            self.extra = b'x' * 11

        def __enter__(self) -> 'ExcessStream':
            return self

        def __exit__(self, *args: object) -> bool:
            self.stream.close()
            return False

        def read(self, size: int = -1) -> bytes:
            data = self.stream.read(size)
            if data or not self.extra:
                return data
            extra, self.extra = self.extra, b''
            return extra

    def open_for_budget_test(self: Any, name: Any, *args: Any, **kwargs: Any) -> Any:
        stream = original_open(self, name, *args, **kwargs)
        if getattr(name, 'filename', name) == 'data.jsonl':
            return ExcessStream(stream)
        return stream

    _set_llamafactory_budgets(
        monkeypatch,
        input_bytes=len(zip_bytes),
        data_bytes=data_size + extra_budget,
        info_bytes=info_size + 1,
        total_bytes=data_size + info_size + extra_budget,
    )
    monkeypatch.setattr(ZipFile, 'open', open_for_budget_test)
    with pytest.raises(DatasetValidationError, match=error_message):
        reader(zip_bytes)


def test_llamafactory_zip_readers_preserve_crc_checks_and_safe_errors() -> None:
    reader, _, _, zip_bytes, _, _, _ = _llamafactory_budget_fixture('sft', False)
    corrupted = bytearray(zip_bytes)
    end_record_offset = corrupted.rfind(b'PK\x05\x06')
    assert end_record_offset >= 0
    central_directory_offset = int.from_bytes(
        corrupted[end_record_offset + 16 : end_record_offset + 20], 'little'
    )
    assert corrupted[central_directory_offset : central_directory_offset + 4] == b'PK\x01\x02'
    corrupted[central_directory_offset + 16] ^= 0x01
    with pytest.raises(
        DatasetValidationError, match='^LLaMA-Factory SFT export is not a readable ZIP package$'
    ):
        reader(bytes(corrupted))

    local_header_offset = corrupted.find(b'PK\x03\x04')
    assert local_header_offset >= 0
    name_length = int.from_bytes(
        corrupted[local_header_offset + 26 : local_header_offset + 28], 'little'
    )
    extra_length = int.from_bytes(
        corrupted[local_header_offset + 28 : local_header_offset + 30], 'little'
    )
    compressed_offset = local_header_offset + 30 + name_length + extra_length
    corrupted_stream = bytearray(zip_bytes)
    corrupted_stream[compressed_offset + 2] ^= 0x55
    with pytest.raises(
        DatasetValidationError, match='^LLaMA-Factory SFT export is not a readable ZIP package$'
    ):
        reader(bytes(corrupted_stream))


def test_llamafactory_zip_writer_and_reader_accept_highly_repetitive_content() -> None:
    sample = _sample(sample_id='sft-repetitive-content', answer='A' * 1_000_001)
    expected = SftAlpacaExporter.to_records([sample])
    zip_bytes = LlamaFactorySftExporter.to_zip_bytes([sample])
    with ZipFile(BytesIO(zip_bytes)) as archive:
        entry = archive.getinfo('data.jsonl')
    assert entry.file_size > 1_000_000
    assert entry.file_size > entry.compress_size * 200
    assert read_llamafactory_sft_zip(zip_bytes) == expected
    validate_export_content('llamafactory_sft', zip_bytes)


def test_llamafactory_exporters_enforce_matching_archive_bounds(monkeypatch) -> None:
    sample = _sample()
    dpo_sample = _dpo_sample()
    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_DATA_BYTES', 1)
        with pytest.raises(
            DatasetValidationError,
            match='^LLaMA-Factory SFT ZIP package member data\\.jsonl exceeds the allowed size$',
        ):
            LlamaFactorySftExporter.to_zip_bytes([sample])
    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_DATASET_INFO_BYTES', 1)
        with pytest.raises(
            DatasetValidationError,
            match='^LLaMA-Factory DPO ZIP package member dataset_info\\.json exceeds the allowed size$',
        ):
            LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample])
    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_UNCOMPRESSED_BYTES', 1)
        with pytest.raises(
            DatasetValidationError,
            match='^LLaMA-Factory SFT ZIP package expands beyond the allowed size$',
        ):
            LlamaFactorySftExporter.to_zip_bytes([sample])
    with monkeypatch.context() as patch:
        patch.setattr(datasets_module, 'LLAMAFACTORY_MAX_INPUT_BYTES', 1)
        with pytest.raises(
            DatasetValidationError,
            match='^LLaMA-Factory DPO ZIP package exceeds the allowed input size$',
        ):
            LlamaFactoryDpoExporter.to_zip_bytes([dpo_sample])


def test_export_sample_limits_keep_legacy_dtos_readable() -> None:
    sample = _sample()
    grpo_sample = _grpo_sample()
    assert DatasetSample.model_validate_json(sample.model_dump_json()) == sample
    validate_export_sample_limits(sample)
    validate_export_sample_limits(grpo_sample)

    oversized_cases = [
        ('question', _sample(question='q' * (datasets_module.MAX_SAMPLE_TEXT_CHARS + 1))),
        (
            'completions',
            _grpo_sample(
                completions=[
                    _grpo_sample().completions[0]
                    for _ in range(datasets_module.MAX_SAMPLE_COMPLETION_COUNT + 1)
                ]
            ),
        ),
        (
            'completion text',
            _grpo_sample(
                completions=[
                    _grpo_sample()
                    .completions[0]
                    .model_copy(
                        update={
                            'answer': 'a' * (datasets_module.MAX_SAMPLE_COMPLETION_TEXT_CHARS + 1)
                        }
                    )
                ]
            ),
        ),
        ('evidence', _sample(evidence=[_sample().evidence[0]] * 257)),
        (
            'evidence reference',
            _sample(
                evidence=[
                    _sample()
                    .evidence[0]
                    .model_copy(
                        update={
                            'source_locators': tuple(
                                [SourceLocator(kind='paragraph', block_start=0, block_end=1)]
                                * 2_000
                            )
                        }
                    )
                ]
            ),
        ),
        ('coverage unit', _sample(coverage_units=['u' * 501])),
        (
            'metadata',
            _sample(metadata={'blob': 'm' * (datasets_module.MAX_SAMPLE_METADATA_BYTES + 1)}),
        ),
        (
            'provenance',
            _with_provenance_parameters(
                _sample(), {'blob': 'p' * (datasets_module.MAX_SAMPLE_PROVENANCE_BYTES + 1)}
            ),
        ),
        (
            'rubric',
            _grpo_sample(
                rubric=_grpo_sample().rubric.model_copy(
                    update={
                        'dimensions': {
                            'quality': 'x' * (datasets_module.MAX_SAMPLE_RUBRIC_BYTES + 1)
                        }
                    }
                )
            ),
        ),
    ]
    for expected_error, oversized in oversized_cases:
        # The stored DTO remains lenient so rows persisted before the export
        # bounds existed stay readable outside an export.
        assert DatasetSample.model_validate_json(oversized.model_dump_json()).sample_id
        with pytest.raises(DatasetValidationError, match=expected_error):
            validate_export_sample_limits(oversized)


def test_grpo_writer_bounds_rendered_rows_and_output_bytes(monkeypatch) -> None:
    pytest.importorskip('pyarrow')
    sample = _grpo_sample()
    row_bytes = len(
        json.dumps(GrpoExporter.to_rows([sample])[0], ensure_ascii=False).encode('utf-8')
    )

    assert len(GrpoExporter.to_rows([sample], max_rendered_bytes=row_bytes)) == 1
    with pytest.raises(DatasetBudgetExceeded, match='rendered content'):
        GrpoExporter.to_rows([sample], max_rendered_bytes=row_bytes - 1)
    with pytest.raises(DatasetBudgetExceeded, match='artifact size'):
        GrpoExporter.to_parquet_bytes([sample], max_bytes=1)
    with pytest.raises(ValueError, match='max_rendered_bytes must be positive'):
        GrpoExporter.to_rows([sample], max_rendered_bytes=0)
    with pytest.raises(ValueError, match='max_bytes must be positive'):
        GrpoExporter.to_parquet_bytes([sample], max_bytes=0)

    monkeypatch.setattr(datasets_module, 'GRPO_MAX_RENDERED_BYTES', 1)
    with pytest.raises(DatasetBudgetExceeded, match='rendered content'):
        GrpoExporter.to_rows([sample])


def test_grpo_bounded_writer_preserves_established_bytes_and_is_deterministic() -> None:
    pa = pytest.importorskip('pyarrow')
    parquet = pytest.importorskip('pyarrow.parquet')
    sample = _grpo_sample()

    established_sink = pa.BufferOutputStream()
    parquet.write_table(
        pa.Table.from_pylist(GrpoExporter.to_rows([sample]), schema=GrpoExporter.arrow_schema(pa)),
        established_sink,
    )
    established = established_sink.getvalue().to_pybytes()

    first = GrpoExporter.to_parquet_bytes([sample])
    second = GrpoExporter.to_parquet_bytes([sample])
    assert first == established
    assert second == first


ISOLATED_SURROGATES = ['\ud800', '\udfff']


def _surrogate_text_value(sample: DatasetSample, surrogate: str, field: str) -> DatasetSample:
    if field == 'answer':
        return sample.model_copy(update={'answer': f'answer {surrogate}'})
    if field == 'completion':
        completions = [
            completion.model_copy(update={'answer': f'candidate {surrogate}'})
            for completion in sample.completions
        ]
        return sample.model_copy(update={'completions': completions})
    if field == 'metadata':
        teacher_scoring = dict(sample.metadata.get('teacher_scoring') or {})
        teacher_scoring['actor'] = surrogate
        return sample.model_copy(
            update={
                'metadata': {
                    **sample.metadata,
                    'preference_reason': f'reason {surrogate}',
                    'teacher_scoring': teacher_scoring,
                }
            }
        )
    raise AssertionError(f'unexpected surrogate field {field}')


@pytest.mark.parametrize('surrogate', ISOLATED_SURROGATES)
def test_duplicate_training_content_rejects_isolated_surrogates(surrogate: str) -> None:
    sample = _surrogate_text_value(_sample(), surrogate, 'answer')
    with pytest.raises(DatasetValidationError, match='not valid UTF-8'):
        duplicate_training_content_groups([sample], format_name='alpaca', include_think=True)


@pytest.mark.parametrize('surrogate', ISOLATED_SURROGATES)
@pytest.mark.parametrize(
    ('export', 'sample', 'field'),
    [
        (SftAlpacaExporter.to_jsonl, _sample(), 'answer'),
        (SftShareGptExporter.to_jsonl, _sample(), 'answer'),
        (DpoExporter.to_jsonl, _dpo_sample(), 'metadata'),
        (LlamaFactorySftExporter.to_zip_bytes, _sample(), 'answer'),
        (LlamaFactoryDpoExporter.to_zip_bytes, _dpo_sample(), 'metadata'),
        (GrpoExporter.to_rows, _grpo_sample(), 'completion'),
        (GrpoExporter.to_parquet_bytes, _grpo_sample(), 'completion'),
    ],
    ids=[
        'alpaca',
        'sharegpt',
        'dpo',
        'llamafactory-sft',
        'llamafactory-dpo',
        'grpo',
        'grpo-parquet',
    ],
)
def test_exporters_reject_isolated_surrogates(
    export: Callable[..., Any], sample: DatasetSample, field: str, surrogate: str
) -> None:
    with pytest.raises(DatasetValidationError, match='not valid UTF-8') as error:
        export([_surrogate_text_value(sample, surrogate, field)])

    # The error detail itself must stay UTF-8 encodable so an HTTP response
    # can render it instead of failing while echoing the offending text.
    str(error.value).encode('utf-8')


def _inject_alpaca_surrogate(record: dict[str, Any], surrogate: str) -> None:
    record['output'] = f'answer {surrogate}'


def _inject_sharegpt_surrogate(record: dict[str, Any], surrogate: str) -> None:
    record['conversations'][-1]['value'] = f'answer {surrogate}'


def _inject_dpo_surrogate(record: dict[str, Any], surrogate: str) -> None:
    record['prompt'] = f'prompt {surrogate}'


@pytest.mark.parametrize('surrogate', ISOLATED_SURROGATES)
@pytest.mark.parametrize(
    ('exporter', 'reader', 'sample', 'inject'),
    [
        (SftAlpacaExporter, read_alpaca_jsonl, _sample, _inject_alpaca_surrogate),
        (SftShareGptExporter, read_sharegpt_jsonl, _sample, _inject_sharegpt_surrogate),
        (DpoExporter, read_dpo_jsonl, _dpo_sample, _inject_dpo_surrogate),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_reject_isolated_surrogates(
    exporter: Any,
    reader: Callable[[bytes | str], list[dict[str, Any]]],
    sample: Callable[..., DatasetSample],
    inject: Callable[[dict[str, Any], str], None],
    surrogate: str,
) -> None:
    record = exporter.to_records([sample()])[0]
    inject(record, surrogate)
    # Default ensure_ascii keeps the artifact valid UTF-8 while the decoded
    # record holds the lone surrogate, exactly like an external producer.
    payload = json.dumps(record)
    for content in (payload, payload.encode('utf-8')):
        with pytest.raises(DatasetValidationError, match='not valid UTF-8'):
            reader(content)


@pytest.mark.parametrize('surrogate', ISOLATED_SURROGATES)
@pytest.mark.parametrize(
    ('exporter', 'reader', 'sample'),
    [
        (SftAlpacaExporter, read_alpaca_jsonl, _sample),
        (SftShareGptExporter, read_sharegpt_jsonl, _sample),
        (DpoExporter, read_dpo_jsonl, _dpo_sample),
    ],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_reject_nested_isolated_surrogates(
    exporter: Any,
    reader: Callable[[bytes | str], list[dict[str, Any]]],
    sample: Callable[..., DatasetSample],
    surrogate: str,
) -> None:
    record = exporter.to_records([sample()])[0]
    record['metadata'][f'key-{surrogate}'] = {'items': [{'note': surrogate}]}
    with pytest.raises(DatasetValidationError, match='not valid UTF-8'):
        reader(json.dumps(record))


@pytest.mark.parametrize(
    'reader',
    [read_alpaca_jsonl, read_sharegpt_jsonl, read_dpo_jsonl],
    ids=['alpaca', 'sharegpt', 'dpo'],
)
def test_jsonl_readers_reject_invalid_utf8_bytes(reader: Callable[[bytes | str], Any]) -> None:
    with pytest.raises(DatasetValidationError, match='must be UTF-8 JSONL'):
        reader(b'{"instruction": "\xff"}')


@pytest.mark.parametrize('surrogate', ISOLATED_SURROGATES)
@pytest.mark.parametrize('dpo', [False, True], ids=['sft', 'dpo'])
def test_llamafactory_v2_reader_rejects_isolated_surrogates(surrogate: str, dpo: bool) -> None:
    exporter = LlamaFactoryDpoExporter if dpo else LlamaFactorySftExporter
    reader = read_llamafactory_dpo_zip if dpo else read_llamafactory_sft_zip
    sample = _dpo_sample() if dpo else _sample()
    payloads = _llamafactory_payloads(exporter.to_zip_bytes([sample]))
    records = _llamafactory_jsonl_records(payloads['data.jsonl'])
    metadata = json.loads(records[0]['metadata_json'])
    metadata['nested'] = {'items': [surrogate]}
    records[0]['metadata_json'] = json.dumps(metadata)
    content = _llamafactory_zip(
        {
            'data.jsonl': '\n'.join(json.dumps(record) for record in records).encode('utf-8'),
            'dataset_info.json': payloads['dataset_info.json'],
        }
    )
    with pytest.raises(DatasetValidationError, match='not valid UTF-8'):
        reader(content)


@pytest.mark.parametrize('surrogate', ISOLATED_SURROGATES)
@pytest.mark.parametrize('dpo', [False, True], ids=['sft', 'dpo'])
def test_llamafactory_legacy_reader_rejects_isolated_surrogates(surrogate: str, dpo: bool) -> None:
    reader = read_llamafactory_dpo_zip if dpo else read_llamafactory_sft_zip
    records = (
        DpoExporter.to_records([_dpo_sample()])
        if dpo
        else SftAlpacaExporter.to_records([_sample()])
    )
    records[0]['metadata']['nested'] = [surrogate]
    content = _llamafactory_zip(
        {
            'data.json': json.dumps(records).encode('utf-8'),
            'dataset_info.json': json.dumps(_llamafactory_v1_info(dpo=dpo)).encode('utf-8'),
        }
    )
    with pytest.raises(DatasetValidationError, match='not valid UTF-8'):
        reader(content)


def test_exporters_and_readers_preserve_valid_unicode_text() -> None:
    text = '中文 🚀 café e\u0301 \u2028'
    sample = _sample(answer=text, think=None, metadata={'note': text})
    jsonl = SftAlpacaExporter.to_jsonl([sample])
    assert text in jsonl
    assert read_alpaca_jsonl(jsonl)[0]['output'] == text

    zip_bytes = LlamaFactorySftExporter.to_zip_bytes([sample])
    payloads = _llamafactory_payloads(zip_bytes)
    assert text in payloads['data.jsonl'].decode('utf-8')
    assert read_llamafactory_sft_zip(zip_bytes)[0]['output'] == text


def test_grpo_v9_round_trips_mixed_valid_invalid_and_no_reward() -> None:
    pytest.importorskip('pyarrow')

    sample = _grpo_sample(
        completions=[
            CandidateCompletion(
                completion_id='completion-a',
                answer='candidate A',
                reward=RewardScore(
                    total=0.9,
                    dimensions={'quality': 0.9},
                    rationale='Strong source support',
                    reward_model_version='teacher-v1',
                ),
            ),
            CandidateCompletion(
                completion_id='completion-b',
                answer='candidate B',
                reward=None,
                reward_status='invalid',
            ),
            CandidateCompletion(
                completion_id='completion-c',
                answer='candidate C',
                reward=None,
                reward_status='failed',
            ),
            CandidateCompletion(
                completion_id='completion-d',
                answer='candidate D',
                reward=None,
            ),
        ]
    )
    validate_export_sample_limits(sample)
    content = GrpoExporter.to_parquet_bytes([sample])
    rows = read_grpo_parquet(content)
    completions = rows[0]['completions']
    assert completions[0]['reward']['total'] == 0.9
    assert completions[0]['reward_status'] == 'valid'
    assert completions[1]['reward'] is None
    assert completions[1]['reward_status'] == 'invalid'
    assert completions[2]['reward'] is None
    assert completions[2]['reward_status'] == 'failed'
    assert completions[3]['reward'] is None
    assert completions[3]['reward_status'] == 'missing'
    assert [item['completion_id'] for item in completions] == [
        'completion-a',
        'completion-b',
        'completion-c',
        'completion-d',
    ]
    projection = training_content_projection(sample, format_name='grpo', include_think=True)
    assert [item['reward'] for item in projection['completions']] == [
        {'total': 0.9, 'dimensions': {'quality': 0.9}},
        None,
        None,
        None,
    ]
    assert [item['reward_status'] for item in projection['completions']] == [
        'valid',
        'invalid',
        'failed',
        'missing',
    ]
    groups = duplicate_training_content_groups(
        [sample, sample.model_copy(update={'sample_id': 'sample-2'})],
        format_name='grpo',
        include_think=True,
    )
    assert [sample_ids for _, sample_ids in groups] == [['sample-1', 'sample-2']]
    validate_export_content('grpo', content)


def test_grpo_v9_links_every_valid_reward_to_exact_completion_and_provenance() -> None:
    pytest.importorskip('pyarrow')

    sample = _grpo_sample()
    row = GrpoExporter.to_rows([sample])[0]
    rubric_id = sample.rubric.version
    rubric_hash = grpo_rubric_hash(sample.rubric.model_dump(mode='json'))
    for completion, exported in zip(sample.completions, row['completions'], strict=True):
        reward = exported['reward']
        assert exported['reward_status'] == 'valid'
        assert reward['status'] == 'valid'
        assert reward['completion_id'] == completion.completion_id
        assert reward['prompt'] == row['prompt']
        assert reward['prompt_id'] == sample.sample_id
        assert reward['rubric_id'] == rubric_id
        assert reward['rubric_version'] == sample.rubric.version
        assert reward['rubric_hash'] == rubric_hash
        assert reward['teacher_scoring'] == sample.metadata['teacher_scoring']
        assert reward['teacher_scoring']['model_id'] == reward['reward_model_version']
    rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([sample]))
    teacher_scoring = rows[0]['completions'][0]['reward']['teacher_scoring']
    assert isinstance(teacher_scoring, dict)
    assert teacher_scoring == sample.metadata['teacher_scoring']
    validate_export_content('grpo', GrpoExporter.to_parquet_bytes([sample]))


def test_grpo_v9_validates_caller_supplied_links_instead_of_emitting_mismatches() -> None:
    pytest.importorskip('pyarrow')

    base = _grpo_sample()
    completion = base.completions[0]
    assert completion.reward is not None
    mismatch_cases = [
        ('completion_id', 'other-completion'),
        ('prompt', 'wrong prompt'),
        ('prompt_id', 'other-sample'),
        ('rubric_id', 'other-rubric'),
        ('rubric_version', 'other-version'),
        ('rubric_hash', 'b' * 64),
    ]
    for field, value in mismatch_cases:
        broken_reward = completion.reward.model_copy(update={field: value})
        broken_completion = completion.model_copy(update={'reward': broken_reward})
        sample = base.model_copy(update={'completions': [broken_completion, *base.completions[1:]]})
        with pytest.raises(DatasetValidationError, match=field):
            GrpoExporter.to_rows([sample])
        with pytest.raises(DatasetValidationError, match=field):
            GrpoExporter.to_parquet_bytes([sample])

    # A mismatched rubric hash on the stored rubric is also rejected.
    broken_rubric = base.model_copy(
        update={'rubric': base.rubric.model_copy(update={'rubric_hash': 'c' * 64})}
    )
    with pytest.raises(DatasetValidationError, match='rubric_hash'):
        GrpoExporter.to_rows([broken_rubric])

    # Reward-level and sample-level teacher-scoring provenance must agree.
    other_provenance = {
        **base.metadata['teacher_scoring'],
        'actor': 'other-reviewer',
    }
    mismatched_provenance_reward = completion.reward.model_copy(
        update={'teacher_scoring': other_provenance}
    )
    mismatched_provenance_sample = base.model_copy(
        update={
            'completions': [
                completion.model_copy(update={'reward': mismatched_provenance_reward}),
                *base.completions[1:],
            ]
        }
    )
    with pytest.raises(DatasetValidationError, match='teacher_scoring'):
        GrpoExporter.to_rows([mismatched_provenance_sample])

    missing_provenance = base.model_copy(update={'metadata': {}})
    with pytest.raises(DatasetValidationError, match='teacher_scoring provenance is required'):
        GrpoExporter.to_rows([missing_provenance])


def test_grpo_v9_rejects_non_string_teacher_scoring_before_arrow() -> None:
    pytest.importorskip('pyarrow')

    base = _grpo_sample()
    metadata_provenance = {
        **base.metadata['teacher_scoring'],
        'extra': 7,
    }
    bad_metadata = base.model_copy(
        update={'metadata': {**base.metadata, 'teacher_scoring': metadata_provenance}}
    )
    with pytest.raises(DatasetValidationError, match='string key/value'):
        GrpoExporter.to_rows([bad_metadata])
    with pytest.raises(DatasetValidationError, match='string key/value'):
        GrpoExporter.to_parquet_bytes([bad_metadata])

    completion = base.completions[0]
    assert completion.reward is not None
    bad_reward = completion.reward.model_copy(
        update={'teacher_scoring': {**base.metadata['teacher_scoring'], 'extra': 7}}
    )
    bad_reward_sample = base.model_copy(
        update={'completions': [completion.model_copy(update={'reward': bad_reward})]}
    )
    with pytest.raises(DatasetValidationError, match='string key/value'):
        GrpoExporter.to_rows([bad_reward_sample])
    with pytest.raises(DatasetValidationError, match='string key/value'):
        GrpoExporter.to_parquet_bytes([bad_reward_sample])


def test_grpo_v9_rejects_mismatched_reward_prompt_or_rubric() -> None:
    sample = _grpo_sample()
    content = GrpoExporter.to_parquet_bytes([sample])

    cases = [
        ('rubric_version', 'wrong-rubric'),
        ('rubric_hash', 'b' * 64),
        ('prompt', 'wrong prompt'),
        ('prompt_id', 'wrong-sample'),
        ('completion_id', 'wrong-completion'),
        ('status', 'invalid'),
    ]
    for field, value in cases:
        mutated = _rewrite_grpo_parquet(
            content,
            lambda rows, field=field, value=value: rows[0]['completions'][0]['reward'].__setitem__(
                field, value
            ),
        )
        with pytest.raises(DatasetValidationError, match=field):
            read_grpo_parquet(mutated)


def test_grpo_v9_reader_enforces_reward_status_coherence_and_required_links() -> None:
    sample = _grpo_sample()
    content = GrpoExporter.to_parquet_bytes([sample])

    def mutate_reward(rows: list[dict[str, Any]], field: str, value: Any) -> None:
        rows[0]['completions'][0]['reward'][field] = value

    for field in ('completion_id', 'prompt_id', 'rubric_hash', 'teacher_scoring', 'status'):
        null_value = None
        mutated = _rewrite_grpo_parquet(
            content,
            lambda rows, field=field, value=null_value: mutate_reward(rows, field, value),
        )
        with pytest.raises(DatasetValidationError, match=field):
            read_grpo_parquet(mutated)

    def missing_reward_with_valid_status(rows: list[dict[str, Any]]) -> None:
        rows[0]['completions'][0]['reward'] = None
        rows[0]['completions'][0]['reward_status'] = 'valid'

    with pytest.raises(DatasetValidationError, match='requires a reward'):
        read_grpo_parquet(_rewrite_grpo_parquet(content, missing_reward_with_valid_status))

    def present_reward_with_invalid_status(rows: list[dict[str, Any]]) -> None:
        rows[0]['completions'][0]['reward_status'] = 'invalid'

    with pytest.raises(DatasetValidationError, match='present reward requires reward_status valid'):
        read_grpo_parquet(_rewrite_grpo_parquet(content, present_reward_with_invalid_status))

    def missing_reward_status(rows: list[dict[str, Any]]) -> None:
        rows[0]['completions'][0]['reward'] = None
        rows[0]['completions'][0]['reward_status'] = None

    with pytest.raises(DatasetValidationError, match='reward_status must not be blank'):
        read_grpo_parquet(_rewrite_grpo_parquet(content, missing_reward_status))


def test_dpo_and_grpo_projections_handle_missing_rewards_without_attribute_errors() -> None:
    sample = _dpo_sample()
    completion = sample.completions[0]
    missing_completion = completion.model_copy(update={'reward': None, 'reward_status': 'missing'})
    broken = sample.model_copy(
        update={'completions': [missing_completion, *sample.completions[1:]]}
    )
    with pytest.raises(DatasetValidationError, match='reward is required'):
        validate_dpo_preference(broken)
    with pytest.raises(DatasetValidationError, match='reward is required'):
        DpoExporter.to_records([broken])
    with pytest.raises(DatasetValidationError, match='reward is required'):
        duplicate_training_content_groups([broken, broken], format_name='dpo', include_think=True)

    grpo_sample = _grpo_sample(
        completions=[
            completion.model_copy(update={'reward': None, 'reward_status': 'invalid'}),
            *[item.model_copy() for item in _grpo_sample().completions[1:]],
        ]
    )
    projection = training_content_projection(grpo_sample, format_name='grpo', include_think=True)
    assert projection['completions'][0]['reward'] is None
    assert projection['completions'][0]['reward_status'] == 'invalid'
    validate_export_sample_limits(grpo_sample)


def test_grpo_v9_deterministic_round_trip() -> None:
    sample = _grpo_sample()
    first = GrpoExporter.to_parquet_bytes([sample])
    second = GrpoExporter.to_parquet_bytes([sample])
    assert first == second
    assert read_grpo_parquet(first) == read_grpo_parquet(second)
