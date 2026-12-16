import json

import pytest

from business_core.datasets import (
    CandidateCompletion,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    DpoExporter,
    GenerationProvenance,
    GrpoExporter,
    RewardScore,
    Rubric,
    SftAlpacaExporter,
    SftShareGptExporter,
    read_alpaca_jsonl,
    read_dpo_jsonl,
    read_grpo_parquet,
    read_sharegpt_jsonl,
    validate_export_content,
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
        ),
        **overrides,
    }
    return DatasetSample.model_validate(values)


def test_alpaca_exporter_preserves_metadata_and_optional_think() -> None:
    sample = _sample()
    with_think = SftAlpacaExporter.to_records([sample])[0]
    without_think = SftAlpacaExporter.to_records([sample], include_think=False)[0]

    assert with_think['input'] == '仅模拟态势。\n\n问题：依据图谱证据说明关联事实。'
    assert with_think['output'].startswith('<think>')
    assert without_think['output'] == sample.answer
    assert with_think['metadata']['schema_version'] == 'alpaca.single-turn.v3'


def test_reserved_export_metadata_cannot_be_overridden_by_sample_metadata() -> None:
    sample = _sample(
        metadata={
            'schema_version': 'forged.v9',
            'sample_id': 'forged-sample',
            'provenance': {'model_id': 'unverified'},
        }
    )

    metadata = SftAlpacaExporter.to_records([sample])[0]['metadata']

    assert metadata['schema_version'] == 'alpaca.single-turn.v3'
    assert metadata['sample_id'] == sample.sample_id
    assert metadata['provenance'] == sample.provenance.model_dump(mode='json')


def test_generation_stages_retain_each_model_and_parameter_snapshot() -> None:
    stages = _sample().provenance.generation_stages

    assert stages['question'].model_id == 'question-model'
    assert stages['think'].prompt_version == 'think.v2.sha256'
    assert stages['answer'].parameters == {'temperature': 0.3}


def test_sharegpt_exporter_emits_one_user_and_assistant_turn() -> None:
    record = SftShareGptExporter.to_records([_sample()])[0]
    assert [message['from'] for message in record['conversations']] == ['system', 'human', 'gpt']


def test_jsonl_readers_round_trip_real_export_bytes() -> None:
    sample = _sample()
    alpaca = SftAlpacaExporter.to_jsonl([sample]).encode('utf-8')
    sharegpt = SftShareGptExporter.to_jsonl([sample]).encode('utf-8')

    assert read_alpaca_jsonl(alpaca)[0]['metadata']['sample_id'] == sample.sample_id
    assert read_sharegpt_jsonl(sharegpt)[0]['conversations'][-1]['from'] == 'gpt'
    validate_export_content('alpaca', alpaca)
    validate_export_content('sharegpt', sharegpt)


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


def test_grpo_keeps_each_candidate_paired_with_its_reward_and_rubric() -> None:
    sample = _sample(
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
                    reward_model_version='reward-1',
                ),
            ),
            CandidateCompletion(
                completion_id='completion-b',
                answer='candidate B',
                reward=RewardScore(
                    total=0.3,
                    dimensions={'evidence': 0.3},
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

    parquet = pytest.importorskip('pyarrow.parquet')

    sample = _sample(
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
                        char_start=0,
                        char_end=12,
                    ),
                ),
                file_sha256='a' * 64,
                chunk_id='book:chunk:2',
                chunk_sha256='b' * 64,
                parser_version='pdf-parser-v1',
                chunking_strategy_version='recursive-boundaries-v2',
                enrichment_model_ids=('vision-v1',),
                episode_source_ids=('episode-1', 'episode-2'),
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
    assert evidence['file_sha256'] == 'a' * 64
    assert evidence['chunk_id'] == 'book:chunk:2'
    assert evidence['chunk_sha256'] == 'b' * 64
    assert evidence['parser_version'] == 'pdf-parser-v1'
    assert evidence['chunking_strategy_version'] == 'recursive-boundaries-v2'
    assert evidence['enrichment_model_ids'] == ['vision-v1']
    assert evidence['episode_source_ids'] == ['episode-1', 'episode-2']
    exported_locators = json.loads(evidence['source_locators_json'])
    assert exported_locators[0]['page_start'] == 2
    provenance = table.column('provenance')[0].as_py()
    exported_stages = json.loads(provenance['generation_stages_json'])
    assert exported_stages['question']['model_id'] == 'question-model'
    assert exported_stages['answer']['parameters'] == {'temperature': 0.3}
    assert (
        table.schema.field('completions').type.value_type.field('reward').type.field('total').type
    )

    rows = read_grpo_parquet(GrpoExporter.to_parquet_bytes([sample]))
    assert rows[0]['sample_id'] == sample.sample_id
    validate_export_content('grpo', GrpoExporter.to_parquet_bytes([sample]))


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
    sample = _sample(
        rubric=Rubric(version='rubric-version', dimensions={'quality': 'quality'}),
        completions=[
            CandidateCompletion(
                completion_id='completion-1',
                answer='candidate',
                reward=RewardScore(total=0.8, reward_model_version='teacher-v1'),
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


def test_dpo_requires_and_exports_preference_pair() -> None:
    sample = _sample(
        chosen='preferred',
        rejected='less preferred',
        rubric=Rubric(version='rubric-dpo', dimensions={'quality': 'quality'}),
        completions=[
            CandidateCompletion(
                completion_id='preferred-id',
                answer='preferred',
                reward=RewardScore(total=0.9, reward_model_version='teacher-v1'),
            ),
            CandidateCompletion(
                completion_id='rejected-id',
                answer='less preferred',
                reward=RewardScore(total=0.2, reward_model_version='teacher-v1'),
            ),
        ],
        metadata={
            'preference_source': 'teacher_scored_candidates_human_selected',
            'chosen_completion_id': 'preferred-id',
            'rejected_completion_id': 'rejected-id',
        },
    )
    record = DpoExporter.to_records([sample])[0]
    assert record['chosen'] == 'preferred'
    assert record['rejected'] == 'less preferred'

    with pytest.raises(DatasetValidationError, match='chosen and rejected are required'):
        DpoExporter.to_records([_sample()])

    mismatched = sample.model_copy(
        update={'metadata': {**sample.metadata, 'chosen_completion_id': 'other-candidate'}}
    )
    with pytest.raises(DatasetValidationError, match='identifiers are inconsistent'):
        DpoExporter.to_records([mismatched])


def test_dpo_reader_round_trip_and_rejects_equal_preferences() -> None:
    sample = _sample(
        chosen='preferred',
        rejected='less preferred',
        rubric=Rubric(version='rubric-reader', dimensions={'quality': 'quality'}),
        completions=[
            CandidateCompletion(
                completion_id='preferred-id',
                answer='preferred',
                reward=RewardScore(total=0.9, reward_model_version='teacher-v1'),
            ),
            CandidateCompletion(
                completion_id='rejected-id',
                answer='less preferred',
                reward=RewardScore(total=0.2, reward_model_version='teacher-v1'),
            ),
        ],
        metadata={
            'preference_source': 'teacher_scored_candidates_human_selected',
            'chosen_completion_id': 'preferred-id',
            'rejected_completion_id': 'rejected-id',
        },
    )
    content = DpoExporter.to_jsonl([sample]).encode('utf-8')
    assert read_dpo_jsonl(content)[0]['chosen'] == 'preferred'
    validate_export_content('dpo', content)

    invalid = content.replace(b'less preferred', b'preferred')
    with pytest.raises(DatasetValidationError, match='chosen and rejected must differ'):
        read_dpo_jsonl(invalid)
