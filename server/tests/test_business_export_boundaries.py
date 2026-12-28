from __future__ import annotations

import hashlib
import json
from io import BytesIO
from typing import Any
from zipfile import ZipFile

import pytest
from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    DpoExporter,
    GrpoExporter,
    LlamaFactoryDpoExporter,
    LlamaFactorySftExporter,
    SftAlpacaExporter,
    SftShareGptExporter,
    read_alpaca_jsonl,
    read_dpo_jsonl,
    read_grpo_parquet,
    read_llamafactory_dpo_zip,
    read_llamafactory_sft_zip,
    read_sharegpt_jsonl,
    validate_export_content,
)
from business_core.documents import EvidenceRef
from fastapi import HTTPException
from pydantic import ValidationError
from test_business_export_integrity import (
    export_request,
    export_state,
    formal_export,
    preview,
)
from test_business_generation_api import approved_sample, save_supported_reviews_for_sample

from graph_service.business.generation import ExportRequest
from graph_service.business.generation_router import _serialize_export_samples_bounded

__all__ = ['export_state']

FORMAT_CASES = (
    ('alpaca', False, False, SftAlpacaExporter.schema_version),
    ('sharegpt', False, False, SftShareGptExporter.schema_version),
    ('grpo', True, False, GrpoExporter.schema_version),
    ('dpo', False, True, DpoExporter.schema_version),
    ('llamafactory_sft', False, False, LlamaFactorySftExporter.schema_version),
    ('llamafactory_dpo', False, True, LlamaFactoryDpoExporter.schema_version),
)

CHINESE_QUESTION = '中文问题：第 8 页与图谱关系共同说明了什么？🙂'
CHINESE_THINK = '中文思考：先核对第 8 页证据，再引用图谱关系。🙂'
CHINESE_ANSWER = '中文答案：依据图谱关系与第 8 页，结论成立。🙂'
CHINESE_INSTRUCTION = '请使用规范中文作答并保留证据。'
CHINESE_TEMPLATE = '中文答案模板：按证据分点回答。🙂'
CHINESE_THINK_VERSION = '思考模板版本-中文-1'
CHINESE_PREFERENCE_REASON = '人工选择候选甲：中文证据更充分。🙂'
THINK_SENTINEL = '仅用于边界测试的思考内容-8317'


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def _persist(state: Any, sample: DatasetSample) -> DatasetSample:
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    return sample


def _format_request(state: Any, format_name: str, **updates: Any) -> ExportRequest:
    return ExportRequest(format=format_name, task_id=str(state.task.task_id), **updates)


def _distinct_approved_sample(state: Any, index: int) -> DatasetSample:
    sample = approved_sample(str(state.task.task_id), snapshot=state.snapshot)
    return sample.model_copy(
        update={
            'sample_id': f'boundary-approved-{index}',
            'question': f'边界问题 {index}？',
            'answer': f'边界答案 {index}。',
        }
    )


def _localized_sample(state: Any, *, with_grpo: bool, with_dpo: bool) -> DatasetSample:
    sample = approved_sample(
        str(state.task.task_id),
        snapshot=state.snapshot,
        with_grpo=with_grpo,
        with_dpo=with_dpo,
    )
    metadata = {
        **sample.metadata,
        'answer_template_snapshot': CHINESE_TEMPLATE,
        'think_template_version': CHINESE_THINK_VERSION,
    }
    updates: dict[str, Any] = {
        'question': CHINESE_QUESTION,
        'think': CHINESE_THINK,
        'answer': CHINESE_ANSWER,
        'instruction': CHINESE_INSTRUCTION,
    }
    if sample.completions:
        first, second = sample.completions
        localized = [
            first.model_copy(
                update={
                    'answer': '候选答案甲：中文证据充分。🙂',
                    'think': '候选推理甲：核对中文来源。',
                    'reward': first.reward.model_copy(
                        update={'rationale': '评分理由甲：证据充分。🙂'}
                    ),
                }
            ),
            second.model_copy(
                update={
                    'answer': '候选答案乙：中文证据不足。',
                    'think': '候选推理乙：来源不完整。',
                    'reward': second.reward.model_copy(
                        update={'rationale': '评分理由乙：证据不足。'}
                    ),
                }
            ),
        ]
        updates['completions'] = localized
        if with_dpo:
            metadata['preference_reason'] = CHINESE_PREFERENCE_REASON
            updates['chosen'] = localized[0].answer
            updates['rejected'] = localized[1].answer
    updates['metadata'] = metadata
    return sample.model_copy(update=updates)


def _with_think_sentinel(sample: DatasetSample) -> DatasetSample:
    completions = [
        completion.model_copy(update={'think': THINK_SENTINEL}) for completion in sample.completions
    ]
    return sample.model_copy(update={'think': THINK_SENTINEL, 'completions': completions})


def _record_schema_version(format_name: str, schema_version: str) -> str:
    if format_name == 'llamafactory_sft':
        return SftAlpacaExporter.schema_version
    if format_name == 'llamafactory_dpo':
        return DpoExporter.schema_version
    return schema_version


def _raw_text_payload(format_name: str, content: bytes) -> bytes | None:
    if format_name in {'alpaca', 'sharegpt', 'dpo'}:
        return content
    if format_name in {'llamafactory_sft', 'llamafactory_dpo'}:
        with ZipFile(BytesIO(content)) as archive:
            assert set(archive.namelist()) == {'data.jsonl', 'dataset_info.json'}
            return archive.read('data.jsonl')
    return None


def _read_records(format_name: str, content: bytes) -> list[dict[str, Any]]:
    if format_name == 'alpaca':
        return read_alpaca_jsonl(content)
    if format_name == 'sharegpt':
        return read_sharegpt_jsonl(content)
    if format_name == 'grpo':
        return read_grpo_parquet(content)
    if format_name == 'dpo':
        return read_dpo_jsonl(content)
    if format_name == 'llamafactory_sft':
        return read_llamafactory_sft_zip(content)
    if format_name == 'llamafactory_dpo':
        return read_llamafactory_dpo_zip(content)
    raise AssertionError(f'unexpected format {format_name}')


def _assert_metadata_evidence_and_provenance(
    metadata: dict[str, Any], sample: DatasetSample
) -> None:
    assert metadata['sample_id'] == sample.sample_id
    assert metadata['status'] == DatasetStatus.APPROVED.value
    assert metadata['evidence_refs'] == [
        reference.model_dump(mode='json') for reference in sample.evidence
    ]
    assert metadata['provenance'] == sample.provenance.model_dump(mode='json')
    kinds = {reference['kind'] for reference in metadata['evidence_refs']}
    assert {'graph_edge', 'episode', 'scenario_field'} <= kinds
    assert all(
        reference.get('field_path')
        or (
            reference.get('document_id')
            and reference.get('page_start') is not None
            and reference.get('page_end') is not None
        )
        for reference in metadata['evidence_refs']
    )


def _assert_row_evidence_and_provenance(row: dict[str, Any], sample: DatasetSample) -> None:
    assert row['status'] == DatasetStatus.APPROVED.value
    assert row['evidence_refs'] == [
        reference.model_dump(mode='json') for reference in sample.evidence
    ]
    provenance = row['provenance']
    expected = sample.provenance.model_dump(mode='json')
    stages = json.loads(provenance['generation_stages_json'])
    assert stages == expected['generation_stages']
    assert {key: value for key, value in provenance.items() if key != 'generation_stages_json'} == {
        key: value for key, value in expected.items() if key != 'generation_stages'
    }
    assert any(reference['kind'] == 'graph_edge' for reference in row['evidence_refs'])
    assert any(reference['kind'] == 'scenario_field' for reference in row['evidence_refs'])


@pytest.mark.asyncio
async def test_preview_and_export_reject_empty_approved_selection(export_state):
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 0
    assert result.eligible_sample_count == 0
    assert result.invalid_sample_count == 0
    assert result.sample_issues == []
    assert result.selection_truncated is False
    assert result.warnings
    assert error.value.status_code == 422
    assert error.value.detail == 'no approved samples match the export filter'
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_export_excludes_draft_needs_review_and_rejected_samples(export_state):
    base = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(
        update={
            'question': '已批准问题：仅此样本可以导出。',
            'answer': '已批准答案：仅此样本可以导出。',
        }
    )
    save_supported_reviews_for_sample(export_state.repository, base)
    unapproved = [
        base.model_copy(
            update={
                'sample_id': 'boundary-draft',
                'question': '草稿问题不可导出。',
                'answer': '草稿答案不可导出。',
                'status': DatasetStatus.DRAFT,
                'review_reason': None,
            }
        ),
        base.model_copy(
            update={
                'sample_id': 'boundary-needs-review',
                'question': '待审问题不可导出。',
                'answer': '待审答案不可导出。',
                'status': DatasetStatus.NEEDS_REVIEW,
                'review_reason': None,
            }
        ),
        base.model_copy(
            update={
                'sample_id': 'boundary-rejected',
                'question': '拒绝问题不可导出。',
                'answer': '拒绝答案不可导出。',
                'status': DatasetStatus.REJECTED,
                'review_reason': '拒绝原因：证据不足。',
            }
        ),
    ]
    export_state.samples.create_many([base, *unapproved])
    request = export_request(export_state)

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert response.status_code == 200
    body = bytes(response.body)
    records = read_alpaca_jsonl(body)
    assert [record['metadata']['sample_id'] for record in records] == [base.sample_id]
    for marker in (
        '草稿问题不可导出',
        '草稿答案不可导出',
        '待审问题不可导出',
        '待审答案不可导出',
        '拒绝问题不可导出',
        '拒绝答案不可导出',
        '拒绝原因：证据不足',
    ):
        assert marker.encode('utf-8') not in body
    manifest = export_state.exports.list()[0]
    assert manifest.sample_ids == [base.sample_id]
    assert manifest.validation['approved_only'] is True

    rejected = base.model_copy(
        update={'status': DatasetStatus.REJECTED, 'review_reason': '人工拒绝：证据不足。'}
    )
    export_state.samples.update_review(rejected, expected_status=DatasetStatus.APPROVED)
    second_preview = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert second_preview.matching_approved_sample_count == 0
    assert error.value.status_code == 422
    assert error.value.detail == 'no approved samples match the export filter'
    assert len(export_state.exports.list()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('approved_count', 'truncated'),
    [(2, False), (3, True)],
    ids=['exact-approved-limit', 'over-approved-limit'],
)
async def test_export_batch_limit_counts_only_approved_samples(
    export_state, monkeypatch, approved_count, truncated
):
    approved = [_distinct_approved_sample(export_state, index) for index in range(approved_count)]
    for sample in approved:
        save_supported_reviews_for_sample(export_state.repository, sample)
    unapproved_source = approved[0]
    unapproved = [
        unapproved_source.model_copy(
            update={
                'sample_id': 'boundary-batch-draft',
                'question': '批次草稿问题不可导出。',
                'answer': '批次草稿答案不可导出。',
                'status': DatasetStatus.DRAFT,
                'review_reason': None,
            }
        ),
        unapproved_source.model_copy(
            update={
                'sample_id': 'boundary-batch-rejected',
                'question': '批次拒绝问题不可导出。',
                'answer': '批次拒绝答案不可导出。',
                'status': DatasetStatus.REJECTED,
                'review_reason': '批次拒绝原因。',
            }
        ),
    ]
    export_state.samples.create_many([*approved, *unapproved])
    monkeypatch.setattr('graph_service.business.generation_router.MAX_EXPORT_SAMPLES', 2)
    request = export_request(export_state)

    result = await preview(export_state, request)

    assert result.matching_approved_sample_count == 2
    assert result.eligible_sample_count == 2
    assert result.invalid_sample_count == 0
    assert result.sample_limit == 2
    assert result.selection_truncated is truncated
    warning_present = any(
        'truncated at the export sample limit' in warning for warning in result.warnings
    )
    assert warning_present is truncated

    if truncated:
        with pytest.raises(HTTPException) as error:
            await formal_export(export_state, request)
        assert error.value.status_code == 413
        assert 'sample count' in str(error.value.detail)
        assert export_state.exports.list() == []
        return

    response = await formal_export(export_state, request)
    assert response.status_code == 200
    body = bytes(response.body)
    records = read_alpaca_jsonl(body)
    assert {record['metadata']['sample_id'] for record in records} == {
        sample.sample_id for sample in approved
    }
    for marker in (
        '批次草稿问题不可导出',
        '批次草稿答案不可导出',
        '批次拒绝问题不可导出',
        '批次拒绝答案不可导出',
    ):
        assert marker.encode('utf-8') not in body
    manifest = export_state.exports.list()[0]
    assert manifest.sample_count == 2
    assert set(manifest.sample_ids) == {sample.sample_id for sample in approved}


@pytest.mark.asyncio
async def test_export_artifact_byte_limit_measures_utf8_bytes(export_state, monkeypatch):
    sample = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(
        update={
            'question': '中文问题：UTF-8 字节边界如何计量？🙂',
            'think': '中文思考：按 UTF-8 编码后的字节数计算。🙂',
            'answer': '证据支持该结论。🙂' * 8,
            'instruction': '请用中文回答🙂',
        }
    )
    _persist(export_state, sample)
    request = export_request(export_state)
    expected = _serialize_export_samples_bounded([sample], request)
    character_count = len(expected.decode('utf-8'))
    assert len(expected) > character_count

    with monkeypatch.context() as patch:
        patch.setattr(
            'graph_service.business.generation_router.MAX_EXPORT_ARTIFACT_BYTES',
            character_count,
        )
        preview_result = await preview(export_state, request)
        with pytest.raises(HTTPException) as error:
            await formal_export(export_state, request)

    assert preview_result.artifact_estimate_exceeds_limit is True
    assert preview_result.estimated_artifact_bytes == character_count
    assert any('estimated artifact exceeds' in warning for warning in preview_result.warnings)
    assert error.value.status_code == 413
    assert 'allowed size' in str(error.value.detail)
    assert export_state.exports.list() == []

    with monkeypatch.context() as patch:
        patch.setattr(
            'graph_service.business.generation_router.MAX_EXPORT_ARTIFACT_BYTES',
            len(expected),
        )
        exact_preview = await preview(export_state, request)
        response = await formal_export(export_state, request)

    assert exact_preview.artifact_estimate_exceeds_limit is False
    assert exact_preview.estimated_artifact_bytes == len(expected)
    assert response.status_code == 200
    assert bytes(response.body) == expected
    assert bytes(response.body).decode('utf-8') == expected.decode('utf-8')
    manifest = export_state.exports.list()[0]
    assert manifest.file_sha256 == hashlib.sha256(expected).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('format_name', 'with_grpo', 'with_dpo', 'schema_version'),
    FORMAT_CASES,
)
async def test_chinese_utf8_exports_round_trip_all_formats(
    export_state, format_name, with_grpo, with_dpo, schema_version
):
    if format_name == 'grpo':
        pytest.importorskip('pyarrow')
    sample = _persist(
        export_state,
        _localized_sample(export_state, with_grpo=with_grpo, with_dpo=with_dpo),
    )
    request = _format_request(export_state, format_name)

    preview_result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert preview_result.eligible_sample_count == 1
    assert preview_result.invalid_sample_count == 0
    assert response.status_code == 200
    assert response.headers['x-dataset-schema-version'] == schema_version
    content = bytes(response.body)
    validate_export_content(format_name, content)
    raw_text = _raw_text_payload(format_name, content)
    if raw_text is not None:
        decoded = raw_text.decode('utf-8')
        assert '中文'.encode() in raw_text
        assert '🙂'.encode() in raw_text
        assert b'\\u4e2d\\u6587' not in raw_text
        assert b'\\ud83d\\ude42' not in raw_text
        assert CHINESE_INSTRUCTION in decoded
    records = _read_records(format_name, content)
    assert len(records) == 1

    if format_name == 'grpo':
        row = records[0]
        _assert_row_evidence_and_provenance(row, sample)
        assert CHINESE_QUESTION in row['prompt']
        completions = row['completions']
        assert len(completions) == 2
        assert sample.completions[0].think in completions[0]['text']
        assert sample.completions[0].answer in completions[0]['text']
        assert sample.completions[1].think in completions[1]['text']
        assert sample.completions[1].answer in completions[1]['text']
        return

    record = records[0]
    metadata = record['metadata']
    assert metadata['schema_version'] == _record_schema_version(format_name, schema_version)
    assert metadata['include_think'] is True
    assert metadata['answer_template_snapshot'] == CHINESE_TEMPLATE
    assert metadata['think_template_version'] == CHINESE_THINK_VERSION
    _assert_metadata_evidence_and_provenance(metadata, sample)
    if with_dpo:
        assert metadata['preference_reason'] == CHINESE_PREFERENCE_REASON
        assert CHINESE_QUESTION in record['prompt']
        assert record['system'] == CHINESE_INSTRUCTION
        assert record['chosen'].endswith(sample.completions[0].answer)
        assert record['rejected'].endswith(sample.completions[1].answer)
        assert sample.completions[0].think in record['chosen']
        assert sample.completions[1].think in record['rejected']
    elif format_name == 'sharegpt':
        conversations = record['conversations']
        assert [message['from'] for message in conversations] == ['system', 'human', 'gpt']
        assert sum(message['from'] == 'human' for message in conversations) == 1
        assert sum(message['from'] == 'gpt' for message in conversations) == 1
        assert conversations[0]['value'] == CHINESE_INSTRUCTION
        assert CHINESE_QUESTION in conversations[1]['value']
        assert CHINESE_THINK in conversations[2]['value']
        assert CHINESE_ANSWER in conversations[2]['value']
    else:
        assert record['instruction'] == CHINESE_INSTRUCTION
        assert CHINESE_QUESTION in record['input']
        assert CHINESE_THINK in record['output']
        assert CHINESE_ANSWER in record['output']


@pytest.mark.asyncio
async def test_single_turn_boundary_accepts_one_round_and_rejects_multiple_turns(export_state):
    sample = _persist(
        export_state,
        approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot).model_copy(
            update={'instruction': '系统指令。'}
        ),
    )
    request = _format_request(export_state, 'sharegpt')

    response = await formal_export(export_state, request)

    assert response.status_code == 200
    content = bytes(response.body)
    record = json.loads(content)
    conversations = record['conversations']
    assert [message['from'] for message in conversations] == ['system', 'human', 'gpt']
    assert sum(message['from'] == 'human' for message in conversations) == 1
    assert sum(message['from'] == 'gpt' for message in conversations) == 1
    assert read_sharegpt_jsonl(content)[0]['conversations'] == conversations

    multi_turn = {
        **record,
        'conversations': [
            *conversations,
            {'from': 'human', 'value': '第二轮问题。'},
            {'from': 'gpt', 'value': '第二轮回答。'},
        ],
    }
    multi_turn_bytes = json.dumps(multi_turn, ensure_ascii=False).encode('utf-8')
    with pytest.raises(DatasetValidationError, match='turn sequence'):
        read_sharegpt_jsonl(multi_turn_bytes)
    with pytest.raises(DatasetValidationError, match='turn sequence'):
        validate_export_content('sharegpt', multi_turn_bytes)

    wrong_order = {**record, 'conversations': conversations[:2]}
    wrong_order_bytes = json.dumps(wrong_order, ensure_ascii=False).encode('utf-8')
    with pytest.raises(DatasetValidationError, match='turns must be'):
        read_sharegpt_jsonl(wrong_order_bytes)

    raw_sample = sample.model_dump(mode='json')
    raw_sample['conversations'] = conversations
    with pytest.raises(ValidationError, match='Extra inputs are not permitted'):
        DatasetSample.model_validate(raw_sample)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('format_name', 'with_grpo', 'with_dpo', 'schema_version'),
    FORMAT_CASES,
)
async def test_include_think_toggle_is_honored_across_all_formats(
    export_state, format_name, with_grpo, with_dpo, schema_version
):
    if format_name == 'grpo':
        pytest.importorskip('pyarrow')
    sample = _persist(
        export_state,
        _with_think_sentinel(
            approved_sample(
                str(export_state.task.task_id),
                snapshot=export_state.snapshot,
                with_grpo=with_grpo,
                with_dpo=with_dpo,
            )
        ),
    )
    included_request = _format_request(export_state, format_name, include_think=True)
    omitted_request = _format_request(export_state, format_name, include_think=False)

    included_preview = await preview(export_state, included_request)
    included_response = await formal_export(export_state, included_request)
    omitted_preview = await preview(export_state, omitted_request)
    omitted_response = await formal_export(export_state, omitted_request)

    assert included_preview.eligible_sample_count == 1
    assert included_preview.invalid_sample_count == 0
    assert included_preview.sample_issues == []
    assert omitted_preview.eligible_sample_count == 1
    assert omitted_preview.invalid_sample_count == 0
    assert any(
        'omits' in warning for issue in omitted_preview.sample_issues for warning in issue.warnings
    )
    assert included_response.status_code == 200
    assert omitted_response.status_code == 200
    assert included_response.headers['x-dataset-schema-version'] == schema_version
    assert omitted_response.headers['x-dataset-schema-version'] == schema_version

    for include_think, response in (
        (True, included_response),
        (False, omitted_response),
    ):
        content = bytes(response.body)
        validate_export_content(format_name, content)
        records = _read_records(format_name, content)
        serialized = json.dumps(records, ensure_ascii=False)
        assert (THINK_SENTINEL in serialized) is include_think
        if format_name == 'grpo':
            row = records[0]
            assert row['status'] == DatasetStatus.APPROVED.value
            for completion in row['completions']:
                assert (THINK_SENTINEL in completion['text']) is include_think
        else:
            metadata = records[0]['metadata']
            assert metadata['schema_version'] == _record_schema_version(format_name, schema_version)
            assert metadata['sample_id'] == sample.sample_id
            assert metadata['include_think'] is include_think


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tamper', 'expected_detail'),
    [
        ('empty_evidence', 'no approved samples match the export filter'),
        (
            'unlocated_evidence',
            'every evidence reference must identify a document page or scenario field',
        ),
        ('blank_evidence_source', 'evidence reference requires source_id'),
        ('blank_provenance_field', 'provenance model_id must not be blank'),
        (
            'blank_generation_stage',
            'provenance generation stage question requires model_id and prompt_version',
        ),
    ],
    ids=[
        'empty-evidence',
        'unlocated-evidence',
        'blank-evidence-source',
        'blank-provenance',
        'blank-stage-provenance',
    ],
)
async def test_evidence_and_provenance_policy_rejects_invalid_samples(
    export_state, tamper, expected_detail
):
    sample = _persist(
        export_state,
        approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot),
    )
    if tamper == 'empty_evidence':
        tampered = sample.model_copy(update={'evidence': []})
    elif tamper == 'unlocated_evidence':
        unlocated = EvidenceRef(
            kind='document_chunk', source_id='unlocated-chunk', document_id='book-1'
        )
        tampered = sample.model_copy(update={'evidence': [unlocated, *sample.evidence[1:]]})
    elif tamper == 'blank_evidence_source':
        blank_source = EvidenceRef(
            kind='document_chunk',
            source_id='   ',
            document_id='book-1',
            page_start=1,
            page_end=1,
        )
        tampered = sample.model_copy(update={'evidence': [blank_source, *sample.evidence[1:]]})
    elif tamper == 'blank_provenance_field':
        provenance = sample.provenance.model_copy(update={'model_id': '   '})
        tampered = sample.model_copy(update={'provenance': provenance})
    else:
        question = sample.provenance.generation_stages['question'].model_copy(
            update={'model_id': '   '}
        )
        provenance = sample.provenance.model_copy(
            update={
                'generation_stages': {
                    **sample.provenance.generation_stages,
                    'question': question,
                }
            }
        )
        tampered = sample.model_copy(update={'provenance': provenance})
    export_state.samples.update_review(tampered, expected_status=DatasetStatus.APPROVED)
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert error.value.status_code == 422
    assert export_state.exports.list() == []
    if tamper == 'empty_evidence':
        assert result.matching_approved_sample_count == 0
        assert result.invalid_sample_count == 0
        assert error.value.detail == expected_detail
        return
    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 0
    assert result.invalid_sample_count == 1
    assert any(expected_detail in issue for issue in result.sample_issues[0].errors)
    assert expected_detail in str(error.value.detail)
