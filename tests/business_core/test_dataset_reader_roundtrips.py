"""Independent reader/round-trip regression tests for dataset exports (TODO 8.10).

Each target training format is exercised through its own writer and its own
reader using actual serialized bytes/files. Assertions are scoped to that
format's own contract; no format's expectations are imposed on another.
Synthetic, invented data only; no external training framework or model is
downloaded.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from business_core.datasets import (
    CandidateCompletion,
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
    read_alpaca_jsonl,
    read_dpo_jsonl,
    read_grpo_parquet,
    read_llamafactory_dpo_zip,
    read_llamafactory_sft_zip,
    read_sharegpt_jsonl,
    validate_export_content,
)
from business_core.documents import EvidenceRef


def _sample(**overrides: Any) -> DatasetSample:
    values: dict[str, Any] = {
        'sample_id': 'roundtrip-sample-1',
        'task_id': 'roundtrip-task-1',
        'scenario_id': 'roundtrip-scenario-1',
        'scenario_version': '7',
        'question': 'Synthetic invented question with unicode: café, 日本語, emoji 😀.',
        'think': 'Synthetic invented think with unicode: naïve résumé.',
        'answer': 'Synthetic invented answer with unicode: über straße.',
        'instruction': 'Synthetic instruction with unicode: Привет.',
        'scenario_context': 'Synthetic scenario context.',
        'evidence': [
            EvidenceRef(
                kind='document_chunk',
                source_id='corpus:synthetic:0',
                document_id='synthetic-book',
                page_start=3,
                page_end=4,
            )
        ],
        'status': DatasetStatus.APPROVED,
        'provenance': GenerationProvenance(
            graph_version='graph-synthetic-9',
            scenario_snapshot_id='snapshot-synthetic-9',
            model_id='teacher-synthetic',
            prompt_version='prompt-synthetic-2',
            generator_version='generator-synthetic-1',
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
        'coverage_units': ['unit-alpha', 'unit-beta'],
    }
    values.update(overrides)
    return DatasetSample.model_validate(values)


def _grpo_sample(**overrides: Any) -> DatasetSample:
    values: dict[str, Any] = {
        'rubric': Rubric(
            version='rubric-synthetic-v1',
            dimensions={'quality': 'Synthetic answer quality'},
            weights={'quality': 1.0},
            minimum_score=0.7,
        ),
        'completions': [
            CandidateCompletion(
                completion_id='completion-alpha',
                answer='Synthetic candidate alpha',
                think='Synthetic reasoning alpha',
                reward=RewardScore(
                    total=0.9,
                    dimensions={'quality': 0.9},
                    rationale='Synthetic strong support',
                    reward_model_version='teacher-synthetic-v1',
                ),
            ),
            CandidateCompletion(
                completion_id='completion-beta',
                answer='Synthetic candidate beta',
                think='Synthetic reasoning beta',
                reward=RewardScore(
                    total=0.3,
                    dimensions={'quality': 0.3},
                    rationale='Synthetic weak support',
                    reward_model_version='teacher-synthetic-v1',
                ),
            ),
        ],
        'metadata': {
            'teacher_scoring': {
                'actor': 'synthetic-reviewer',
                'model_id': 'teacher-synthetic-v1',
                'prompt_version': 'teacher-score.v1',
                'rubric_version': 'rubric-synthetic-v1',
                'evidence_sha256': 'b' * 64,
                'scored_at': '2026-12-29T08:00:00+00:00',
            }
        },
    }
    base = _sample(**values)
    base_values = base.model_dump(mode='python')
    base_values.update(overrides)
    return DatasetSample.model_validate(base_values)


def _dpo_sample(**overrides: Any) -> DatasetSample:
    metadata = {
        'preference_source': 'teacher_scored_candidates_human_selected',
        'chosen_completion_id': 'completion-alpha',
        'rejected_completion_id': 'completion-beta',
        'preference_reviewer': 'synthetic-reviewer',
        'preference_decided_at': '2026-12-29T09:00:00+00:00',
        'preference_reason': 'Synthetic candidate alpha has stronger evidence.',
        'teacher_scoring': {
            'actor': 'synthetic-reviewer',
            'model_id': 'teacher-synthetic-v1',
            'prompt_version': 'teacher-score.v1',
            'rubric_version': 'rubric-synthetic-v1',
            'evidence_sha256': 'b' * 64,
            'scored_at': '2026-12-29T08:00:00+00:00',
        },
    }
    values: dict[str, Any] = {
        'chosen': 'Synthetic candidate alpha',
        'rejected': 'Synthetic candidate beta',
        'review_reason': 'Synthetic approved after comparing candidates.',
        'metadata': metadata,
    }
    values.update(overrides)
    return _grpo_sample(**values)


# ---------------------------------------------------------------------------
# Alpaca
# ---------------------------------------------------------------------------


def test_alpaca_roundtrip_actual_bytes_version_unicode_provenance() -> None:
    sample = _sample()
    content = SftAlpacaExporter.to_jsonl([sample]).encode('utf-8')
    rows = read_alpaca_jsonl(content)
    assert len(rows) == 1
    row = rows[0]
    assert row['metadata']['schema_version'] == SftAlpacaExporter.schema_version
    assert row['metadata']['status'] == DatasetStatus.APPROVED.value
    assert row['metadata']['sample_id'] == sample.sample_id
    # unicode survives the independent reader on actual training text fields
    assert (
        'café' in row['instruction']
        or '日本語' in row['instruction']
        or 'Привет' in row['instruction']
    )
    assert 'über' in row['output'] or 'straß' in row['output'] or 'naïve' in row['output']
    assert row['metadata']['provenance']['graph_version'] == 'graph-synthetic-9'
    assert row['metadata']['provenance']['scenario_snapshot_id'] == 'snapshot-synthetic-9'
    validate_export_content('alpaca', content)


def test_alpaca_think_on_off_roundtrip() -> None:
    sample = _sample()
    for include_think in (True, False):
        content = SftAlpacaExporter.to_jsonl([sample], include_think=include_think).encode('utf-8')
        rows = read_alpaca_jsonl(content)
        assert rows[0]['metadata']['include_think'] is include_think
        if include_think:
            assert '<think>' in rows[0]['output']
        else:
            assert '<think>' not in rows[0]['output']
        validate_export_content('alpaca', content)


def test_alpaca_approved_only_gate() -> None:
    pending = _sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError):
        SftAlpacaExporter.to_jsonl([pending])
    record = SftAlpacaExporter.to_records([_sample()], require_approved=False)[0]
    record['metadata']['status'] = DatasetStatus.NEEDS_REVIEW.value
    with pytest.raises(DatasetValidationError):
        read_alpaca_jsonl(json.dumps(record).encode('utf-8'), require_approved=True)


def test_alpaca_legacy_schema_version_roundtrip() -> None:
    sample = _sample()
    record = SftAlpacaExporter.to_records([sample])[0]
    for version in SftAlpacaExporter.readable_schema_versions:
        record['metadata']['schema_version'] = version
        rows = read_alpaca_jsonl(json.dumps(record).encode('utf-8'))
        assert rows[0]['metadata']['schema_version'] == version
    record['metadata']['schema_version'] = 'unknown.schema.v0'
    with pytest.raises(DatasetValidationError, match='metadata.schema_version'):
        read_alpaca_jsonl(json.dumps(record).encode('utf-8'))


# ---------------------------------------------------------------------------
# ShareGPT
# ---------------------------------------------------------------------------


def test_sharegpt_roundtrip_actual_bytes_version_unicode_provenance() -> None:
    sample = _sample()
    content = SftShareGptExporter.to_jsonl([sample]).encode('utf-8')
    rows = read_sharegpt_jsonl(content)
    assert len(rows) == 1
    row = rows[0]
    assert row['metadata']['schema_version'] == SftShareGptExporter.schema_version
    assert row['metadata']['status'] == DatasetStatus.APPROVED.value
    assert row['metadata']['sample_id'] == sample.sample_id
    # unicode survives the independent reader on actual training text fields
    assert any(
        'café' in m['value']
        or '日本語' in m['value']
        or 'Привет' in m['value']
        or 'über' in m['value']
        for m in row['conversations']
    )
    assert row['metadata']['provenance']['graph_version'] == 'graph-synthetic-9'
    validate_export_content('sharegpt', content)


def test_sharegpt_think_on_off_roundtrip() -> None:
    sample = _sample()
    for include_think in (True, False):
        content = SftShareGptExporter.to_jsonl([sample], include_think=include_think).encode(
            'utf-8'
        )
        rows = read_sharegpt_jsonl(content)
        assert rows[0]['metadata']['include_think'] is include_think
        gpt_value = rows[0]['conversations'][-1]['value']
        if include_think:
            assert '<think>' in gpt_value
        else:
            assert '<think>' not in gpt_value
        validate_export_content('sharegpt', content)


def test_sharegpt_approved_only_gate() -> None:
    pending = _sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError):
        SftShareGptExporter.to_jsonl([pending])


# ---------------------------------------------------------------------------
# GRPO Parquet
# ---------------------------------------------------------------------------


def test_grpo_roundtrip_actual_bytes_version_unicode_provenance() -> None:
    sample = _grpo_sample()
    content = GrpoExporter.to_parquet_bytes([sample])
    rows = read_grpo_parquet(content)
    assert len(rows) == 1
    row = rows[0]
    assert row['sample_id'] == sample.sample_id
    assert row['status'] == DatasetStatus.APPROVED.value
    # unicode survives the independent reader on actual training text fields
    assert (
        'café' in row['prompt']
        or '日本語' in row['prompt']
        or '😀' in row['prompt']
        or 'Привет' in row['prompt']
    )
    assert row['provenance']['graph_version'] == 'graph-synthetic-9'
    validate_export_content('grpo', content)


def test_grpo_think_on_off_roundtrip() -> None:
    sample = _grpo_sample()
    for include_think in (True, False):
        content = GrpoExporter.to_parquet_bytes([sample], include_think=include_think)
        rows = read_grpo_parquet(content)
        text = rows[0]['completions'][0]['text']
        if include_think:
            assert '<think>' in text
        else:
            assert '<think>' not in text
        validate_export_content('grpo', content)


def test_grpo_approved_only_gate() -> None:
    pending = _grpo_sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError):
        GrpoExporter.to_parquet_bytes([pending])


def test_grpo_pair_reward_linkage() -> None:
    sample = _grpo_sample()
    content = GrpoExporter.to_parquet_bytes([sample])
    rows = read_grpo_parquet(content)
    row = rows[0]
    completions = row['completions']
    assert len(completions) == 2
    ids = {c['completion_id'] for c in completions}
    assert ids == {'completion-alpha', 'completion-beta'}
    for c in completions:
        assert 'reward' in c and isinstance(c['reward'], dict)
        assert c['reward']['total'] in (0.9, 0.3)
    assert row['rubric']['version'] == 'rubric-synthetic-v1'


# ---------------------------------------------------------------------------
# DPO
# ---------------------------------------------------------------------------


def test_dpo_roundtrip_actual_bytes_version_unicode_provenance() -> None:
    sample = _dpo_sample()
    content = DpoExporter.to_jsonl([sample]).encode('utf-8')
    rows = read_dpo_jsonl(content)
    assert len(rows) == 1
    row = rows[0]
    assert row['metadata']['schema_version'] == DpoExporter.schema_version
    assert row['metadata']['status'] == DatasetStatus.APPROVED.value
    assert row['metadata']['sample_id'] == sample.sample_id
    # unicode survives the independent reader on actual training text fields
    assert (
        'café' in row['prompt']
        or '日本語' in row['prompt']
        or '😀' in row['prompt']
        or 'über' in row['chosen']
        or 'naïve' in row['chosen']
    )
    assert row['metadata']['provenance']['graph_version'] == 'graph-synthetic-9'
    validate_export_content('dpo', content)


def test_dpo_think_on_off_roundtrip() -> None:
    sample = _dpo_sample()
    for include_think in (True, False):
        content = DpoExporter.to_jsonl([sample], include_think=include_think).encode('utf-8')
        rows = read_dpo_jsonl(content)
        assert rows[0]['metadata']['include_think'] is include_think
        if include_think:
            assert '<think>' in rows[0]['chosen'] or '<think>' in rows[0]['rejected']
        else:
            assert '<think>' not in rows[0]['chosen']
            assert '<think>' not in rows[0]['rejected']
        validate_export_content('dpo', content)


def test_dpo_approved_only_gate() -> None:
    pending = _dpo_sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError):
        DpoExporter.to_jsonl([pending])


def test_dpo_pair_reward_linkage() -> None:
    sample = _dpo_sample()
    content = DpoExporter.to_jsonl([sample]).encode('utf-8')
    rows = read_dpo_jsonl(content)
    row = rows[0]
    assert row['chosen'] != row['rejected']
    meta = row['metadata']
    chosen_id, rejected_id = meta['chosen_completion_id'], meta['rejected_completion_id']
    assert chosen_id != rejected_id
    reward_ids = {r['completion_id'] for r in meta['rewards']}
    assert chosen_id in reward_ids
    assert rejected_id in reward_ids
    assert meta['preference_source'] == 'teacher_scored_candidates_human_selected'


def test_dpo_legacy_schema_versions_roundtrip() -> None:
    sample = _dpo_sample()
    record = DpoExporter.to_records([sample])[0]
    for version in DpoExporter.readable_schema_versions:
        record['metadata']['schema_version'] = version
        rows = read_dpo_jsonl(json.dumps(record).encode('utf-8'))
        assert rows[0]['metadata']['schema_version'] == version


# ---------------------------------------------------------------------------
# LLaMA-Factory SFT
# ---------------------------------------------------------------------------


def test_llamafactory_sft_roundtrip_actual_zip_version_unicode_provenance() -> None:
    sample = _sample()
    content = LlamaFactorySftExporter.to_zip_bytes([sample])
    rows = read_llamafactory_sft_zip(content)
    assert len(rows) == 1
    row = rows[0]
    assert row['metadata']['schema_version'] == SftAlpacaExporter.schema_version
    assert row['metadata']['sample_id'] == sample.sample_id
    # unicode survives the independent reader on actual training text fields
    assert (
        'café' in row['instruction']
        or '日本語' in row['instruction']
        or 'Привет' in row['instruction']
        or 'über' in row['output']
    )
    assert row['metadata']['provenance']['graph_version'] == 'graph-synthetic-9'
    validate_export_content('llamafactory_sft', content)


def test_llamafactory_sft_think_on_off_roundtrip() -> None:
    sample = _sample()
    for include_think in (True, False):
        content = LlamaFactorySftExporter.to_zip_bytes([sample], include_think=include_think)
        rows = read_llamafactory_sft_zip(content)
        assert rows[0]['metadata']['include_think'] is include_think
        if include_think:
            assert '<think>' in rows[0]['output']
        else:
            assert '<think>' not in rows[0]['output']
        validate_export_content('llamafactory_sft', content)


def test_llamafactory_sft_approved_only_gate() -> None:
    pending = _sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError):
        LlamaFactorySftExporter.to_zip_bytes([pending])


# ---------------------------------------------------------------------------
# LLaMA-Factory DPO
# ---------------------------------------------------------------------------


def test_llamafactory_dpo_roundtrip_actual_zip_version_unicode_provenance() -> None:
    sample = _dpo_sample()
    content = LlamaFactoryDpoExporter.to_zip_bytes([sample])
    rows = read_llamafactory_dpo_zip(content)
    assert len(rows) == 1
    row = rows[0]
    assert row['metadata']['schema_version'] == DpoExporter.schema_version
    assert row['metadata']['sample_id'] == sample.sample_id
    # unicode survives the independent reader on actual training text fields
    assert (
        'café' in row['prompt']
        or '日本語' in row['prompt']
        or '😀' in row['prompt']
        or 'über' in row['chosen']
        or 'naïve' in row['chosen']
    )
    assert row['metadata']['provenance']['graph_version'] == 'graph-synthetic-9'
    validate_export_content('llamafactory_dpo', content)


def test_llamafactory_dpo_think_on_off_roundtrip() -> None:
    sample = _dpo_sample()
    for include_think in (True, False):
        content = LlamaFactoryDpoExporter.to_zip_bytes([sample], include_think=include_think)
        rows = read_llamafactory_dpo_zip(content)
        assert rows[0]['metadata']['include_think'] is include_think
        if include_think:
            assert '<think>' in rows[0]['chosen'] or '<think>' in rows[0]['rejected']
        else:
            assert '<think>' not in rows[0]['chosen']
            assert '<think>' not in rows[0]['rejected']
        validate_export_content('llamafactory_dpo', content)


def test_llamafactory_dpo_approved_only_gate() -> None:
    pending = _dpo_sample(status=DatasetStatus.NEEDS_REVIEW)
    with pytest.raises(DatasetValidationError):
        LlamaFactoryDpoExporter.to_zip_bytes([pending])


def test_llamafactory_dpo_pair_reward_linkage() -> None:
    sample = _dpo_sample()
    content = LlamaFactoryDpoExporter.to_zip_bytes([sample])
    rows = read_llamafactory_dpo_zip(content)
    row = rows[0]
    assert row['chosen'] != row['rejected']
    meta = row['metadata']
    chosen_id, rejected_id = meta['chosen_completion_id'], meta['rejected_completion_id']
    assert chosen_id != rejected_id
    reward_ids = {r['completion_id'] for r in meta['rewards']}
    assert chosen_id in reward_ids
    assert rejected_id in reward_ids


# ---------------------------------------------------------------------------
# LLaMA-Factory historical v1 (legacy data.json) compatibility
# ---------------------------------------------------------------------------


def test_llamafactory_v1_sft_zip_still_readable() -> None:
    sample = _sample()
    record = SftAlpacaExporter.to_records([sample])[0]
    info = {
        'graphiti_sft': {
            'file_name': 'data.json',
            'columns': {'prompt': 'instruction', 'query': 'input', 'response': 'output'},
        }
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('data.json', json.dumps([record], ensure_ascii=False))
        zf.writestr('dataset_info.json', json.dumps(info, ensure_ascii=False))
    content = buf.getvalue()
    rows = read_llamafactory_sft_zip(content)
    assert rows[0]['metadata']['sample_id'] == sample.sample_id


def test_llamafactory_v1_dpo_zip_still_readable() -> None:
    sample = _dpo_sample()
    record = DpoExporter.to_records([sample])[0]
    info = {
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
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('data.json', json.dumps([record], ensure_ascii=False))
        zf.writestr('dataset_info.json', json.dumps(info, ensure_ascii=False))
    content = buf.getvalue()
    rows = read_llamafactory_dpo_zip(content)
    assert rows[0]['metadata']['sample_id'] == sample.sample_id
    assert rows[0]['system'] is None or isinstance(rows[0]['system'], str)


def test_grpo_reader_accepts_historical_v7_fixture() -> None:
    import base64 as _base64

    fixture_path = Path(__file__).parent / 'fixtures' / 'grpo_v7_c95cabe8.parquet.b64'
    content = _base64.b64decode(fixture_path.read_bytes())

    _parquet = pytest.importorskip('pyarrow.parquet')
    _pa = pytest.importorskip('pyarrow')
    from io import BytesIO as _BytesIO

    table = _parquet.read_table(_BytesIO(content))
    assert table.schema.metadata[b'schema_version'] == b'grpo.parquet.v7'

    rows = read_grpo_parquet(content)
    assert len(rows) >= 1
    row = rows[0]
    assert 'sample_id' in row
    locator = row['evidence_refs'][0]['source_locators'][0]
    assert locator['kind'] == 'paragraph'
    assert locator['section_path'] == ['Chapter 1']
    assert 'part_path' not in locator
    assert 'part_role' not in locator
    validate_export_content('grpo', content)
