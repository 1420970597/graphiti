"""Single-turn training-data contracts and format exporters.

The internal model keeps provenance and review state alongside generated content. The
exporters intentionally operate on approved samples by default and expose the schema
version in every result so a downstream training job can reproduce its input.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from enum import StrEnum
from io import BytesIO
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from business_core.documents import EvidenceRef


class DatasetValidationError(ValueError):
    """Raised when a sample cannot pass a deterministic export gate."""


def _read_jsonl(content: bytes | str, *, format_name: str) -> list[dict[str, Any]]:
    text = content.decode('utf-8') if isinstance(content, bytes) else content
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise DatasetValidationError(f'{format_name} export must contain at least one record')
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(lines, start=1):
        try:
            value = json.loads(line)
        except (TypeError, json.JSONDecodeError) as exc:
            raise DatasetValidationError(
                f'{format_name} export line {line_number} is not valid JSON'
            ) from exc
        if not isinstance(value, dict):
            raise DatasetValidationError(
                f'{format_name} export line {line_number} must be a JSON object'
            )
        records.append(value)
    return records


def _require_schema_metadata(record: dict[str, Any], *, schema_version: str, index: int) -> None:
    metadata = record.get('metadata')
    if not isinstance(metadata, dict) or metadata.get('schema_version') != schema_version:
        raise DatasetValidationError(
            f'record {index} metadata.schema_version must be {schema_version}'
        )


def read_alpaca_jsonl(content: bytes | str) -> list[dict[str, Any]]:
    """Read and validate Alpaca single-turn JSONL exported by this package."""

    records = _read_jsonl(content, format_name='Alpaca')
    required = {'instruction', 'input', 'output', 'metadata'}
    for index, record in enumerate(records, start=1):
        if not required <= record.keys():
            raise DatasetValidationError(f'Alpaca record {index} is missing required fields')
        if any(not isinstance(record[field], str) for field in ('instruction', 'input', 'output')):
            raise DatasetValidationError(f'Alpaca record {index} text fields must be strings')
        if not record['output'].strip():
            raise DatasetValidationError(f'Alpaca record {index} output must not be empty')
        _require_schema_metadata(
            record, schema_version=SftAlpacaExporter.schema_version, index=index
        )
    return records


def read_sharegpt_jsonl(content: bytes | str) -> list[dict[str, Any]]:
    """Read and validate ShareGPT single-turn JSONL exported by this package."""

    records = _read_jsonl(content, format_name='ShareGPT')
    for index, record in enumerate(records, start=1):
        conversations = record.get('conversations')
        if not isinstance(conversations, list) or len(conversations) not in (2, 3):
            raise DatasetValidationError(
                f'ShareGPT record {index} must contain a system, human and gpt turn sequence'
            )
        expected = ['human', 'gpt'] if len(conversations) == 2 else ['system', 'human', 'gpt']
        actual: list[str] = []
        for message in conversations:
            if not isinstance(message, dict) or not isinstance(message.get('from'), str):
                raise DatasetValidationError(f'ShareGPT record {index} has an invalid message')
            if not isinstance(message.get('value'), str) or not message['value'].strip():
                raise DatasetValidationError(f'ShareGPT record {index} message value is empty')
            actual.append(message['from'])
        if actual != expected:
            raise DatasetValidationError(
                f'ShareGPT record {index} turns must be {expected}, got {actual}'
            )
        _require_schema_metadata(
            record, schema_version=SftShareGptExporter.schema_version, index=index
        )
    return records


def read_dpo_jsonl(content: bytes | str) -> list[dict[str, Any]]:
    """Read and validate DPO preference JSONL exported by this package."""

    records = _read_jsonl(content, format_name='DPO')
    required = {'prompt', 'chosen', 'rejected', 'metadata'}
    for index, record in enumerate(records, start=1):
        if not required <= record.keys():
            raise DatasetValidationError(f'DPO record {index} is missing required fields')
        text_fields = required - {'metadata'}
        if any(
            not isinstance(record[field], str) or not record[field].strip() for field in text_fields
        ):
            raise DatasetValidationError(
                f'DPO record {index} text fields must be non-empty strings'
            )
        if record['chosen'] == record['rejected']:
            raise DatasetValidationError(f'DPO record {index} chosen and rejected must differ')
        _require_schema_metadata(record, schema_version=DpoExporter.schema_version, index=index)
    return records


def read_grpo_parquet(content: bytes) -> list[dict[str, Any]]:
    """Read and validate the typed GRPO Parquet export."""

    try:
        import pyarrow as pa
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError(
            'GRPO Parquet validation requires the optional pyarrow dependency'
        ) from exc
    try:
        table = parquet.read_table(BytesIO(content))
    except Exception as exc:
        raise DatasetValidationError('GRPO export is not a readable Parquet file') from exc
    expected_schema = GrpoExporter.arrow_schema(pa)
    actual_schema_version = (table.schema.metadata or {}).get(b'schema_version')
    if actual_schema_version != GrpoExporter.schema_version.encode(
        'ascii'
    ) or not table.schema.equals(expected_schema):
        raise DatasetValidationError(
            f'GRPO export schema does not match {GrpoExporter.schema_version}'
        )
    rows = table.to_pylist()
    if not rows:
        raise DatasetValidationError('GRPO export must contain at least one record')
    for index, row in enumerate(rows, start=1):
        if row.get('status') != DatasetStatus.APPROVED.value:
            raise DatasetValidationError(f'GRPO record {index} must have approved status')
        if not row.get('sample_id') or not row.get('prompt'):
            raise DatasetValidationError(f'GRPO record {index} requires sample_id and prompt')
        if not row.get('rubric') or not row.get('completions'):
            raise DatasetValidationError(f'GRPO record {index} requires rubric and completions')
    return rows


def validate_export_content(format_name: str, content: bytes) -> None:
    """Validate serialized content using the corresponding target-format reader."""

    if format_name == 'alpaca':
        read_alpaca_jsonl(content)
    elif format_name == 'sharegpt':
        read_sharegpt_jsonl(content)
    elif format_name == 'grpo':
        read_grpo_parquet(content)
    elif format_name == 'dpo':
        read_dpo_jsonl(content)
    else:
        raise DatasetValidationError(f'unsupported dataset export format: {format_name}')


class DatasetStatus(StrEnum):
    DRAFT = 'draft'
    NEEDS_REVIEW = 'needs_review'
    APPROVED = 'approved'
    REJECTED = 'rejected'


class GenerationStageProvenance(BaseModel):
    model_config = ConfigDict(extra='forbid')

    model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class GenerationProvenance(BaseModel):
    model_config = ConfigDict(extra='forbid')

    graph_version: str = Field(min_length=1)
    scenario_snapshot_id: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    generator_version: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    generation_stages: dict[Literal['question', 'think', 'answer'], GenerationStageProvenance] = (
        Field(default_factory=dict)
    )

    @field_validator('generation_stages')
    @classmethod
    def validate_generation_stages(
        cls, value: dict[Literal['question', 'think', 'answer'], GenerationStageProvenance]
    ) -> dict[Literal['question', 'think', 'answer'], GenerationStageProvenance]:
        if value and set(value) != {'question', 'think', 'answer'}:
            raise ValueError('generation_stages must include question, think and answer')
        return value


class RewardScore(BaseModel):
    model_config = ConfigDict(extra='forbid')

    total: float
    dimensions: dict[str, float] = Field(default_factory=dict)
    rationale: str = ''
    reward_model_version: str = Field(min_length=1)


class CandidateCompletion(BaseModel):
    model_config = ConfigDict(extra='forbid')

    completion_id: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    think: str | None = None
    reward: RewardScore


class Rubric(BaseModel):
    model_config = ConfigDict(extra='forbid')

    version: str = Field(min_length=1)
    dimensions: dict[str, str] = Field(min_length=1)
    weights: dict[str, float] = Field(default_factory=dict)
    minimum_score: float | None = None

    @field_validator('weights')
    @classmethod
    def validate_weights(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(weight) or weight < 0 for weight in value.values()):
            raise ValueError('rubric weights must be finite and non-negative')
        return value

    @field_validator('minimum_score')
    @classmethod
    def validate_minimum_score(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('rubric minimum_score must be between 0 and 1')
        return value

    @model_validator(mode='after')
    def validate_weight_dimensions(self) -> Rubric:
        if self.weights and set(self.weights) != set(self.dimensions):
            raise ValueError('rubric weights must match all rubric dimensions')
        if self.weights and sum(self.weights.values()) <= 0:
            raise ValueError('rubric weights must have a positive total')
        return self


class DatasetSample(BaseModel):
    """Format-neutral, single-turn sample used by all first-release exporters."""

    model_config = ConfigDict(extra='forbid')

    sample_id: str = Field(min_length=1, max_length=200)
    task_id: str = Field(min_length=1, max_length=200)
    scenario_id: str = Field(min_length=1, max_length=200)
    scenario_version: str = Field(min_length=1, max_length=100)
    question: str = Field(min_length=1)
    think: str | None = None
    answer: str = ''
    instruction: str = ''
    scenario_context: str = ''
    evidence: list[EvidenceRef] = Field(default_factory=list)
    coverage_units: list[str] = Field(default_factory=list)
    completions: list[CandidateCompletion] = Field(default_factory=list)
    rubric: Rubric | None = None
    status: DatasetStatus = DatasetStatus.DRAFT
    provenance: GenerationProvenance
    chosen: str | None = None
    rejected: str | None = None
    review_reason: str | None = Field(default=None, max_length=2_000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode='after')
    def validate_preference_pair(self) -> DatasetSample:
        if (self.chosen is None) != (self.rejected is None):
            raise ValueError('chosen and rejected must be provided together')
        return self


def validate_sample(
    sample: DatasetSample,
    *,
    require_approved: bool = True,
    require_evidence: bool = True,
    require_answer: bool = True,
) -> None:
    """Apply the deterministic checks shared by all exporters."""

    failures: list[str] = []
    if require_approved and sample.status is not DatasetStatus.APPROVED:
        failures.append(f'status must be approved, got {sample.status.value}')
    if require_evidence and not sample.evidence:
        failures.append('at least one evidence reference is required')
    if require_evidence and sample.evidence:
        for reference in sample.evidence:
            has_document_page = (
                reference.document_id is not None
                and reference.page_start is not None
                and reference.page_end is not None
            )
            has_scenario_field = (
                reference.kind == 'scenario_field' and reference.field_path is not None
            )
            if not (has_document_page or has_scenario_field):
                failures.append(
                    'every evidence reference must identify a document page or scenario field'
                )
                break
    if require_answer and not sample.answer.strip():
        failures.append('answer must not be empty')
    if not sample.question.strip():
        failures.append('question must not be empty')
    if failures:
        raise DatasetValidationError('; '.join(failures))


def validate_dpo_preference(sample: DatasetSample) -> None:
    """Require a human-selected pair of distinct, teacher-scored completions."""

    if not sample.chosen or not sample.rejected:
        raise DatasetValidationError(
            f'{sample.sample_id}: chosen and rejected are required for DPO'
        )
    if sample.chosen == sample.rejected:
        raise DatasetValidationError(f'{sample.sample_id}: DPO preferences must be different')
    if sample.rubric is None or not sample.completions:
        raise DatasetValidationError(
            f'{sample.sample_id}: DPO preferences must come from teacher-scored candidates'
        )
    candidates = [
        item for item in sample.completions if item.answer in {sample.chosen, sample.rejected}
    ]
    if len(candidates) != 2 or {item.answer for item in candidates} != {
        sample.chosen,
        sample.rejected,
    }:
        raise DatasetValidationError(
            f'{sample.sample_id}: DPO preferences must match distinct scored completions'
        )
    if sample.metadata.get('preference_source') != 'teacher_scored_candidates_human_selected':
        raise DatasetValidationError(
            f'{sample.sample_id}: DPO preference review provenance is required'
        )
    chosen = next(item for item in candidates if item.answer == sample.chosen)
    rejected = next(item for item in candidates if item.answer == sample.rejected)
    if (
        sample.metadata.get('chosen_completion_id') != chosen.completion_id
        or sample.metadata.get('rejected_completion_id') != rejected.completion_id
    ):
        raise DatasetValidationError(
            f'{sample.sample_id}: DPO preference completion identifiers are inconsistent'
        )


def _checked_samples(
    samples: Iterable[DatasetSample],
    *,
    require_approved: bool,
) -> list[DatasetSample]:
    checked = list(samples)
    for sample in checked:
        validate_sample(sample, require_approved=require_approved)
    return checked


def _render_output(sample: DatasetSample, include_think: bool) -> str:
    if include_think and sample.think:
        return f'<think>{sample.think}</think>\n{sample.answer}'
    return sample.answer


def _render_candidate(completion: CandidateCompletion) -> str:
    if completion.think:
        return f'<think>{completion.think}</think>\n{completion.answer}'
    return completion.answer


class SftAlpacaExporter:
    schema_version = 'alpaca.single-turn.v3'

    @classmethod
    def to_records(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
    ) -> list[dict[str, Any]]:
        records = _checked_samples(samples, require_approved=require_approved)
        return [
            {
                'instruction': sample.instruction or '请依据给定证据和场景信息生成规范回答。',
                'input': _join_input(sample),
                'output': _render_output(sample, include_think),
                'metadata': _metadata(sample, cls.schema_version),
            }
            for sample in records
        ]

    @classmethod
    def to_jsonl(cls, samples: Iterable[DatasetSample], **kwargs: Any) -> str:
        return '\n'.join(
            json.dumps(record, ensure_ascii=False) for record in cls.to_records(samples, **kwargs)
        )


class SftShareGptExporter:
    schema_version = 'sharegpt.single-turn.v3'

    @classmethod
    def to_records(
        cls,
        samples: Iterable[DatasetSample],
        *,
        include_think: bool = True,
        require_approved: bool = True,
    ) -> list[dict[str, Any]]:
        records = _checked_samples(samples, require_approved=require_approved)
        return [
            {
                'conversations': [
                    {'from': 'system', 'value': sample.instruction}
                    for sample in [sample]
                    if sample.instruction
                ]
                + [{'from': 'human', 'value': _join_input(sample)}]
                + [{'from': 'gpt', 'value': _render_output(sample, include_think)}],
                'metadata': _metadata(sample, cls.schema_version),
            }
            for sample in records
        ]

    @classmethod
    def to_jsonl(cls, samples: Iterable[DatasetSample], **kwargs: Any) -> str:
        return '\n'.join(
            json.dumps(record, ensure_ascii=False) for record in cls.to_records(samples, **kwargs)
        )


class GrpoExporter:
    schema_version = 'grpo.parquet.v6'

    @classmethod
    def arrow_schema(cls, pa: Any) -> Any:
        rubric_type = pa.struct(
            [
                ('version', pa.string()),
                ('dimensions', pa.map_(pa.string(), pa.string())),
                ('weights', pa.map_(pa.string(), pa.float64())),
                ('minimum_score', pa.float64()),
            ]
        )
        reward_type = pa.struct(
            [
                ('total', pa.float64()),
                ('dimensions', pa.map_(pa.string(), pa.float64())),
                ('rationale', pa.string()),
                ('reward_model_version', pa.string()),
            ]
        )
        completion_type = pa.struct(
            [
                ('completion_id', pa.string()),
                ('text', pa.string()),
                ('reward', reward_type),
            ]
        )
        evidence_type = pa.struct(
            [
                ('kind', pa.string()),
                ('source_id', pa.string()),
                ('document_id', pa.string()),
                ('source_title', pa.string()),
                ('page_start', pa.int64()),
                ('page_end', pa.int64()),
                ('source_locators_json', pa.string()),
                ('field_path', pa.string()),
                ('excerpt', pa.string()),
                ('file_sha256', pa.string()),
                ('chunk_id', pa.string()),
                ('chunk_sha256', pa.string()),
                ('parser_version', pa.string()),
                ('chunking_strategy_version', pa.string()),
                ('enrichment_model_ids', pa.list_(pa.string())),
                ('episode_source_ids', pa.list_(pa.string())),
            ]
        )
        provenance_type = pa.struct(
            [
                ('graph_version', pa.string()),
                ('scenario_snapshot_id', pa.string()),
                ('model_id', pa.string()),
                ('prompt_version', pa.string()),
                ('generator_version', pa.string()),
                ('schema_version', pa.string()),
                ('generation_stages_json', pa.string()),
            ]
        )
        return pa.schema(
            [
                ('sample_id', pa.string()),
                ('prompt', pa.string()),
                ('scenario_id', pa.string()),
                ('scenario_version', pa.string()),
                ('rubric', rubric_type),
                ('completions', pa.list_(completion_type)),
                ('evidence_refs', pa.list_(evidence_type)),
                ('provenance', provenance_type),
                ('status', pa.string()),
            ],
            metadata={b'schema_version': cls.schema_version.encode('ascii')},
        )

    @classmethod
    def to_rows(
        cls,
        samples: Iterable[DatasetSample],
        *,
        require_approved: bool = True,
    ) -> list[dict[str, Any]]:
        records = _checked_samples(samples, require_approved=require_approved)
        rows: list[dict[str, Any]] = []
        for sample in records:
            if sample.rubric is None:
                raise DatasetValidationError(f'{sample.sample_id}: rubric is required for GRPO')
            if not sample.completions:
                raise DatasetValidationError(
                    f'{sample.sample_id}: at least one rewarded completion is required for GRPO'
                )
            completions = [
                {
                    'completion_id': completion.completion_id,
                    'text': _render_candidate(completion),
                    'reward': completion.reward.model_dump(mode='json'),
                }
                for completion in sample.completions
            ]
            provenance = sample.provenance.model_dump(mode='json')
            generation_stages = provenance.pop('generation_stages')
            provenance['generation_stages_json'] = json.dumps(
                generation_stages, ensure_ascii=False, sort_keys=True, separators=(',', ':')
            )
            rows.append(
                {
                    'sample_id': sample.sample_id,
                    'prompt': _join_input(sample),
                    'scenario_id': sample.scenario_id,
                    'scenario_version': sample.scenario_version,
                    'rubric': sample.rubric.model_dump(mode='json'),
                    'completions': completions,
                    'evidence_refs': [
                        {
                            **ref.model_dump(mode='json', exclude={'source_locators'}),
                            'source_locators_json': json.dumps(
                                [
                                    locator.model_dump(mode='json')
                                    for locator in ref.source_locators
                                ],
                                ensure_ascii=False,
                                sort_keys=True,
                                separators=(',', ':'),
                            ),
                        }
                        for ref in sample.evidence
                    ],
                    'provenance': provenance,
                    'status': sample.status.value,
                }
            )
        return rows

    @classmethod
    def to_parquet_bytes(cls, samples: Iterable[DatasetSample], **kwargs: Any) -> bytes:
        """Serialize GRPO rows to Parquet with a stable, typed nested schema."""

        try:
            import pyarrow as pa
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise RuntimeError(
                'GRPO Parquet export requires the optional pyarrow dependency'
            ) from exc

        rows = cls.to_rows(samples, **kwargs)
        schema = cls.arrow_schema(pa)
        table = pa.Table.from_pylist(rows, schema=schema)
        sink = pa.BufferOutputStream()
        parquet.write_table(table, sink)
        return sink.getvalue().to_pybytes()


class DpoExporter:
    schema_version = 'dpo.preference.v3'

    @classmethod
    def to_records(
        cls,
        samples: Iterable[DatasetSample],
        *,
        require_approved: bool = True,
    ) -> list[dict[str, Any]]:
        records = _checked_samples(samples, require_approved=require_approved)
        result: list[dict[str, Any]] = []
        for sample in records:
            validate_dpo_preference(sample)
            result.append(
                {
                    'prompt': _join_input(sample),
                    'chosen': sample.chosen,
                    'rejected': sample.rejected,
                    'system': sample.instruction or None,
                    'metadata': _metadata(sample, cls.schema_version),
                }
            )
        return result

    @classmethod
    def to_jsonl(cls, samples: Iterable[DatasetSample], **kwargs: Any) -> str:
        return '\n'.join(
            json.dumps(record, ensure_ascii=False) for record in cls.to_records(samples, **kwargs)
        )


def _join_input(sample: DatasetSample) -> str:
    if sample.scenario_context:
        return f'{sample.scenario_context}\n\n问题：{sample.question}'
    return sample.question


def _metadata(sample: DatasetSample, schema_version: str) -> dict[str, Any]:
    return {
        **sample.metadata,
        'sample_id': sample.sample_id,
        'task_id': sample.task_id,
        'scenario_id': sample.scenario_id,
        'scenario_version': sample.scenario_version,
        'evidence_refs': [ref.model_dump(mode='json') for ref in sample.evidence],
        'coverage_units': sample.coverage_units,
        'provenance': sample.provenance.model_dump(mode='json'),
        'schema_version': schema_version,
    }
