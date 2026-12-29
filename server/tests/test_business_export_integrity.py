from __future__ import annotations

import copy
import hashlib
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import pytest
from business_core.datasets import (
    CandidateCompletion,
    DatasetSample,
    DatasetStatus,
    RewardScore,
    read_alpaca_jsonl,
    read_sharegpt_jsonl,
)
from business_core.documents import CHUNKING_STRATEGY_VERSION, EvidenceRef
from fastapi import HTTPException
from pydantic import ValidationError
from test_business_generation_api import (
    EPISODE_ID,
    FILE_HASH,
    FakeDocumentStore,
    FakeGraphiti,
    _tampered_historical_sample,
    approved_sample,
    historical_scenario_sample,
    publish_template_for_test,
    save_supported_reviews_for_sample,
)

from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.exports import DatasetExportRepository
from graph_service.business.generation import (
    SCENARIO_FIELD_EXCERPT_LIMIT,
    SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK,
    DatasetSampleRepository,
    ExportRequest,
)
from graph_service.business.generation_router import (
    DatasetExportRevokeRequest,
    download_dataset_export,
    export_dataset,
    preview_dataset_export,
    revoke_dataset_export,
)
from graph_service.business.models import ScenarioInstanceCreate, ScenarioTemplateCreate, TaskCreate
from graph_service.business.repository import BusinessRepository

OTHER_DOCUMENT_ID = 'book-2'
OTHER_EPISODE_ID = str(uuid5(NAMESPACE_URL, 'graphiti-document-chunk:other:book-2:0'))
OTHER_CHUNK_ID = 'other:book-2:0'
OTHER_FILE_HASH = 'd' * 64
OTHER_CHUNK_TEXT = '另一个语料库中的独立证据。'
OTHER_CHUNK_HASH = hashlib.sha256(OTHER_CHUNK_TEXT.encode()).hexdigest()


class MetadataDocumentStore(FakeDocumentStore):
    def get(self, document_id):
        document = super().get(document_id)
        if document is not None:
            document.title = 'Public book title'
            document.author = 'Public book author'
            document.source_url = 'https://sources.example/book-1'
            document.authorization_note = 'Authorized for offline training.'
            document.usage_note = 'Evaluation and training use only.'
        return document


class MixedCorpusDocumentStore(MetadataDocumentStore):
    def get(self, document_id):
        if document_id != OTHER_DOCUMENT_ID:
            return super().get(document_id)
        primary = super().get('book-1')
        assert primary is not None
        chunk = SimpleNamespace(**vars(primary.chunks[0]))
        chunk.chunk_id = OTHER_CHUNK_ID
        chunk.document_id = OTHER_DOCUMENT_ID
        chunk.corpus_id = 'other-corpus'
        chunk.text = OTHER_CHUNK_TEXT
        chunk.text_sha256 = OTHER_CHUNK_HASH
        return SimpleNamespace(
            **(
                vars(primary)
                | {
                    'document_id': OTHER_DOCUMENT_ID,
                    'corpus_id': 'other-corpus',
                    'title': 'Other corpus book',
                    'file_sha256': OTHER_FILE_HASH,
                    'chunks': [chunk],
                }
            )
        )


class MixedCorpusGraphiti(FakeGraphiti):
    async def get_edges(self, uuids, group_id):
        edges = await super().get_edges(uuids, group_id)
        for edge in edges:
            edge.episodes = [EPISODE_ID, OTHER_EPISODE_ID]
        return edges


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def align_sample_with_documents(sample, document_store):
    evidence = []
    for reference in sample.evidence:
        if reference.kind == 'scenario_field' or reference.document_id is None:
            evidence.append(reference)
            continue
        document = document_store.get(reference.document_id)
        if document is None:
            evidence.append(reference)
            continue
        evidence.append(
            reference.model_copy(
                update={
                    'source_title': document.title or document.file_name,
                    'author': getattr(document, 'author', '') or '',
                    'source_url': getattr(document, 'source_url', '') or '',
                    'authorization_note': getattr(document, 'authorization_note', '') or '',
                    'usage_note': getattr(document, 'usage_note', '') or '',
                }
            )
        )
    return sample.model_copy(update={'evidence': evidence})


@pytest.fixture
def export_state():
    repository = BusinessRepository(':memory:')
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Export integrity scenario',
            initial_situation={'area': 'training-area'},
            forces=[{'unit': 'training-unit'}],
        )
    )
    publish_template_for_test(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=1,
            graph_scope='books-graph',
        )
    )
    task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='books-graph',
        )
    )
    principal = BusinessPrincipal(
        subject='export-reviewer',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'books-graph'},
        corpus_ids={'books', 'other-corpus'},
    )
    state = SimpleNamespace(
        repository=repository,
        samples=DatasetSampleRepository(repository),
        exports=DatasetExportRepository(repository),
        snapshot=snapshot,
        task=task,
        principal=principal,
        documents=FakeDocumentStore(),
        graphiti=FakeGraphiti(),
    )
    yield state
    repository.close()


def persist_valid_sample(state):
    sample = approved_sample(str(state.task.task_id), snapshot=state.snapshot)
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    return sample


def export_request(state, **updates):
    return ExportRequest(format='alpaca', task_id=str(state.task.task_id), **updates)


async def preview(state, request, *, documents=None, graphiti=None):
    return await preview_dataset_export(
        request,
        state.samples,
        state.repository,
        documents or state.documents,
        state.principal,
        graphiti or state.graphiti,
    )


async def formal_export(state, request, *, documents=None, graphiti=None):
    return await export_dataset(
        request,
        state.samples,
        state.repository,
        documents or state.documents,
        state.exports,
        state.principal,
        graphiti or state.graphiti,
    )


@pytest.mark.asyncio
async def test_graph_scope_filter_is_explicit_authorized_and_recorded(export_state):
    persist_valid_sample(export_state)

    with pytest.raises(HTTPException) as denied:
        await preview(export_state, export_request(export_state, graph_scopes=['other-graph']))
    response = await formal_export(
        export_state, export_request(export_state, graph_scopes=['books-graph'])
    )

    assert denied.value.status_code == 403
    assert response.status_code == 200
    manifest = export_state.exports.list()[0]
    assert manifest.filters['graph_scopes'] == ['books-graph']
    assert manifest.graph_scopes == ['books-graph']


@pytest.mark.asyncio
async def test_preview_and_export_report_duplicate_training_content(export_state):
    first = persist_valid_sample(export_state)
    second = persist_valid_sample(export_state)
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 2
    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 1
    assert len(result.sample_issues) == 1
    issue = result.sample_issues[0]
    assert issue.sample_id in {first.sample_id, second.sample_id}
    assert any('duplicate training content' in message for message in issue.errors)
    assert error.value.status_code == 422
    assert 'duplicate training content' in error.value.detail
    assert export_state.exports.list() == []

    export_state.samples.update_review(
        second.model_copy(update={'status': DatasetStatus.REJECTED}),
        expected_status=DatasetStatus.APPROVED,
    )
    response = await formal_export(export_state, request)
    assert response.status_code == 200
    manifest = export_state.exports.list()[0]
    assert manifest.sample_count == 1
    assert manifest.sample_ids == [first.sample_id]


@pytest.mark.asyncio
async def test_duplicate_gate_ignores_think_only_when_output_omits_it(export_state):
    first = persist_valid_sample(export_state)
    second = first.model_copy(update={'sample_id': str(uuid4()), 'think': '另一个推理过程。'})
    export_state.samples.create_many([second])

    omitted_preview = await preview(export_state, export_request(export_state, include_think=False))
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, export_request(export_state, include_think=False))

    assert omitted_preview.eligible_sample_count == 1
    assert omitted_preview.invalid_sample_count == 1
    assert any(
        'duplicate training content' in item
        for issue in omitted_preview.sample_issues
        for item in issue.errors
    )
    assert error.value.status_code == 422
    assert export_state.exports.list() == []

    included_preview = await preview(export_state, export_request(export_state, include_think=True))
    response = await formal_export(export_state, export_request(export_state, include_think=True))

    assert included_preview.eligible_sample_count == 2
    assert included_preview.invalid_sample_count == 0
    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize('format_name', ['alpaca', 'llamafactory_sft'])
async def test_duplicate_gate_for_sft_ignores_scoring_only_differences(export_state, format_name):
    first = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot, with_grpo=True
    )
    save_supported_reviews_for_sample(export_state.repository, first)
    export_state.samples.create_many([first])
    changed = first.completions[0].model_copy(
        update={
            'reward': first.completions[0].reward.model_copy(
                update={'total': 0.8, 'dimensions': {'evidence': 0.8, 'format': 0.8}}
            )
        }
    )
    second = first.model_copy(
        update={
            'sample_id': str(uuid4()),
            'completions': [changed, *first.completions[1:]],
        }
    )
    export_state.samples.create_many([second])
    request = ExportRequest(format=format_name, task_id=str(export_state.task.task_id))

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 1
    assert error.value.status_code == 422
    assert 'duplicate training content' in error.value.detail
    assert export_state.exports.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize('format_name', ['dpo', 'llamafactory_dpo'])
async def test_duplicate_gate_for_dpo_ignores_unused_candidates_and_trace_data(
    export_state, format_name
):
    first = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot, with_dpo=True
    )
    save_supported_reviews_for_sample(export_state.repository, first)
    export_state.samples.create_many([first])
    unused = CandidateCompletion(
        completion_id='completion-unused',
        answer='未选择的候选答案',
        reward=RewardScore(
            total=0.5,
            dimensions={'evidence': 0.5, 'format': 0.5},
            rationale='未选择的候选理由。',
            reward_model_version='teacher-v1',
        ),
    )
    second = first.model_copy(
        update={
            'sample_id': str(uuid4()),
            'metadata': {**first.metadata, 'preference_reason': '另一个选择理由。'},
            'completions': [
                first.completions[0].model_copy(
                    update={
                        'reward': first.completions[0].reward.model_copy(
                            update={'rationale': '变化的评分理由。'}
                        )
                    }
                ),
                *first.completions[1:],
                unused,
            ],
        }
    )
    export_state.samples.create_many([second])
    request = ExportRequest(format=format_name, task_id=str(export_state.task.task_id))

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 1
    assert error.value.status_code == 422
    assert 'duplicate training content' in error.value.detail
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_duplicate_gate_for_grpo_keeps_distinct_reward_inputs(export_state):
    first = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot, with_grpo=True
    )
    save_supported_reviews_for_sample(export_state.repository, first)
    changed = first.completions[0].model_copy(
        update={
            'reward': RewardScore(
                total=0.8,
                dimensions={'evidence': 0.82, 'format': 0.74},
                rationale='changed rationale',
                reward_model_version='teacher-v1',
            )
        }
    )
    second = first.model_copy(
        update={'sample_id': str(uuid4()), 'completions': [changed, *first.completions[1:]]}
    )
    export_state.samples.create_many([first, second])
    request = ExportRequest(format='grpo', task_id=str(export_state.task.task_id))

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.eligible_sample_count == 2
    assert result.invalid_sample_count == 0
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_export_keeps_samples_with_distinct_training_content(export_state):
    first = persist_valid_sample(export_state)
    distinct = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(update={'answer': '另一个可区分的训练答案。'})
    export_state.samples.create_many([distinct])

    result = await preview(export_state, export_request(export_state))
    response = await formal_export(export_state, export_request(export_state))

    assert result.eligible_sample_count == 2
    assert result.invalid_sample_count == 0
    assert response.status_code == 200
    manifest = export_state.exports.list()[0]
    assert manifest.sample_ids == [first.sample_id, distinct.sample_id]


@pytest.mark.asyncio
@pytest.mark.parametrize('configured', [None, ' unknown '])
async def test_code_version_gate_rejects_export_but_preview_reports_issue(
    export_state, monkeypatch, configured
):
    persist_valid_sample(export_state)
    monkeypatch.delenv('BUSINESS_CODE_VERSION', raising=False)
    monkeypatch.delenv('VCS_REF', raising=False)
    if configured is not None:
        monkeypatch.setenv('BUSINESS_CODE_VERSION', configured)
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.eligible_sample_count == 1
    assert any('production code version' in warning for warning in result.warnings)
    assert error.value.status_code == 422
    assert 'production code version' in error.value.detail
    assert export_state.exports.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['missing_task', 'missing_snapshot', 'graph_mismatch'])
async def test_task_and_snapshot_bindings_are_prepared_for_preview_and_enforced_for_export(
    export_state, monkeypatch, failure
):
    sample = persist_valid_sample(export_state)
    if failure == 'missing_task':
        replacement = sample.model_copy(update={'task_id': str(uuid4())})
        state_samples = export_state.samples
        state_samples.update_review(replacement, expected_status=DatasetStatus.APPROVED)
    elif failure == 'missing_snapshot':
        monkeypatch.setattr(export_state.repository, 'get_snapshot', lambda *_args: None)
    else:
        original_get_task = export_state.repository.get_task

        def mismatched_task(task_id):
            task = original_get_task(task_id)
            return task.model_copy(update={'graph_scope': 'other-graph'}) if task else None

        monkeypatch.setattr(export_state.repository, 'get_task', mismatched_task)
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 0
    assert result.invalid_sample_count == 1
    assert result.sample_issues[0].sample_id == sample.sample_id
    assert result.sample_issues[0].errors
    assert error.value.status_code == 422
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_corpus_filter_selects_whole_samples_only_when_all_source_corpora_are_selected(
    export_state,
):
    documents = MixedCorpusDocumentStore()
    graphiti = MixedCorpusGraphiti()
    sample = approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot)
    primary_relation = next(ref for ref in sample.evidence if ref.kind == 'graph_edge')
    other_episode = EvidenceRef(
        kind='episode',
        source_id=OTHER_EPISODE_ID,
        document_id=OTHER_DOCUMENT_ID,
        source_title='Other corpus book',
        page_start=8,
        page_end=8,
        excerpt=OTHER_CHUNK_TEXT,
        file_sha256=OTHER_FILE_HASH,
        chunk_id=OTHER_CHUNK_ID,
        chunk_sha256=OTHER_CHUNK_HASH,
        parser_version='test-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        enrichment_model_ids=(),
    )
    mixed_evidence = [
        primary_relation.model_copy(update={'episode_source_ids': (EPISODE_ID, OTHER_EPISODE_ID)}),
        *(ref for ref in sample.evidence if ref.kind != 'graph_edge'),
        other_episode,
    ]
    sample = align_sample_with_documents(
        sample.model_copy(update={'evidence': mixed_evidence}), documents
    )
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])

    partial_request = export_request(
        export_state, corpus_ids=['books'], graph_scopes=['books-graph']
    )
    partial_preview = await preview(
        export_state, partial_request, documents=documents, graphiti=graphiti
    )
    with pytest.raises(HTTPException) as denied:
        await formal_export(export_state, partial_request, documents=documents, graphiti=graphiti)

    assert partial_preview.matching_approved_sample_count == 0
    assert partial_preview.eligible_sample_count == 0
    assert partial_preview.invalid_sample_count == 0
    assert partial_preview.sample_issues == []
    assert denied.value.status_code == 422
    assert denied.value.detail == 'no approved samples match the export filter'
    assert export_state.exports.list() == []

    complete_request = export_request(
        export_state,
        corpus_ids=['books', 'other-corpus'],
        graph_scopes=['books-graph'],
    )
    complete_preview = await preview(
        export_state, complete_request, documents=documents, graphiti=graphiti
    )
    response = await formal_export(
        export_state, complete_request, documents=documents, graphiti=graphiti
    )

    assert complete_preview.matching_approved_sample_count == 1
    assert complete_preview.eligible_sample_count == 1
    assert complete_preview.invalid_sample_count == 0
    assert response.status_code == 200
    response_body = bytes(response.body)
    record = json.loads(response_body)
    assert record['metadata']['evidence_refs'] == [
        reference.model_dump(mode='json') for reference in sample.evidence
    ]
    evidence = record['metadata']['evidence_refs']
    assert {ref['document_id'] for ref in evidence if ref['document_id']} == {
        'book-1',
        OTHER_DOCUMENT_ID,
    }
    assert 'graph_edge' in {ref['kind'] for ref in evidence}
    assert OTHER_CHUNK_TEXT in response_body.decode()
    manifest = export_state.exports.list()[0]
    assert manifest.corpus_ids == ['books', 'other-corpus']
    assert manifest.source_document_ids == ['book-1', OTHER_DOCUMENT_ID]
    assert manifest.filters['corpus_ids'] == ['books', 'other-corpus']
    assert manifest.filters['graph_scopes'] == ['books-graph']
    assert manifest.validation['source_provenance_verified'] is True
    assert manifest.source_document_versions == [
        {
            'document_id': 'book-1',
            'corpus_id': 'books',
            'graph_scope': 'books-graph',
            'title': 'Public book title',
            'author': 'Public book author',
            'source_url': 'https://sources.example/book-1',
            'authorization_note': 'Authorized for offline training.',
            'usage_note': 'Evaluation and training use only.',
            'file_sha256': FILE_HASH,
            'parser_version': 'test-parser-v1',
            'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
        },
        {
            'document_id': OTHER_DOCUMENT_ID,
            'corpus_id': 'other-corpus',
            'graph_scope': 'books-graph',
            'title': 'Other corpus book',
            'author': 'Public book author',
            'source_url': 'https://sources.example/book-1',
            'authorization_note': 'Authorized for offline training.',
            'usage_note': 'Evaluation and training use only.',
            'file_sha256': OTHER_FILE_HASH,
            'parser_version': 'test-parser-v1',
            'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
        },
    ]


@pytest.mark.asyncio
async def test_export_filters_compose_deterministically_and_are_recorded_in_manifest(
    export_state,
):
    target = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(
        update={
            'sample_id': 'filter-range-b',
            'question': '目标筛选问题。',
            'answer': '目标筛选答案。',
            'coverage_units': ['unit-alpha', 'shared'],
        }
    )
    other_coverage = target.model_copy(
        update={
            'sample_id': 'filter-range-c',
            'question': '覆盖单元不匹配的问题。',
            'answer': '覆盖单元不匹配的答案。',
            'coverage_units': ['unit-beta'],
        }
    )
    draft = target.model_copy(
        update={
            'sample_id': 'filter-range-b2',
            'question': '草稿问题不可导出。',
            'answer': '草稿答案不可导出。',
            'status': DatasetStatus.DRAFT,
            'review_reason': None,
        }
    )
    below_range = target.model_copy(
        update={
            'sample_id': 'filter-range-a',
            'question': '范围外问题。',
            'answer': '范围外答案。',
        }
    )
    other_snapshot, other_task = _scenario_snapshot_and_task(
        export_state, {'situation': '另一场景'}
    )
    other_task_sample = approved_sample(
        str(other_task.task_id), snapshot=other_snapshot
    ).model_copy(
        update={
            'sample_id': 'filter-range-d',
            'question': '其他任务快照问题。',
            'answer': '其他任务快照答案。',
            'coverage_units': ['unit-alpha', 'shared'],
        }
    )
    for sample in (target, other_coverage, below_range, other_task_sample):
        save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many(
        [target, other_coverage, draft, below_range, other_task_sample]
    )

    request = ExportRequest(
        format='alpaca',
        task_id=str(export_state.task.task_id),
        sample_ids=[target.sample_id, draft.sample_id, other_coverage.sample_id],
        sample_id_start='filter-range-b',
        sample_id_end='filter-range-d',
        review_status='approved',
        scenario_id=export_state.snapshot.scenario_id,
        scenario_snapshot_version=export_state.snapshot.snapshot_version,
        coverage_units=['unit-alpha', 'shared'],
        corpus_ids=['books'],
    )
    reordered = ExportRequest(
        format='alpaca',
        task_id=str(export_state.task.task_id),
        sample_ids=[other_coverage.sample_id, draft.sample_id, target.sample_id],
        sample_id_start='filter-range-b',
        sample_id_end='filter-range-d',
        review_status='approved',
        scenario_id=export_state.snapshot.scenario_id,
        scenario_snapshot_version=export_state.snapshot.snapshot_version,
        coverage_units=['shared', 'unit-alpha'],
        corpus_ids=['books'],
    )
    assert reordered.model_dump() == request.model_dump()

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)
    replay = await formal_export(export_state, reordered)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert response.status_code == 200
    assert replay.headers['x-dataset-export-id'] == response.headers['x-dataset-export-id']
    record = json.loads(bytes(response.body))
    assert record['metadata']['sample_id'] == target.sample_id
    body = bytes(response.body).decode()
    assert '草稿问题不可导出' not in body
    assert '覆盖单元不匹配的问题' not in body
    assert '其他任务快照问题' not in body
    manifest = export_state.exports.list()[0]
    assert manifest.sample_ids == [target.sample_id]
    assert manifest.filters['task_id'] == str(export_state.task.task_id)
    assert manifest.filters['status'] == 'approved'
    assert manifest.filters['review_status'] == 'approved'
    assert manifest.filters['sample_ids'] == sorted(
        [target.sample_id, draft.sample_id, other_coverage.sample_id]
    )
    assert manifest.filters['sample_id_start'] == 'filter-range-b'
    assert manifest.filters['sample_id_end'] == 'filter-range-d'
    assert manifest.filters['scenario_id'] == str(export_state.snapshot.scenario_id)
    assert manifest.filters['scenario_snapshot_version'] == (export_state.snapshot.snapshot_version)
    assert manifest.filters['coverage_units'] == ['shared', 'unit-alpha']
    assert manifest.filters['corpus_ids'] == ['books']
    assert manifest.validation['approved_only'] is True


@pytest.mark.asyncio
async def test_export_sample_range_and_explicit_ids_no_match(export_state):
    sample = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(update={'sample_id': 'filter-range-b'})
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(
        export_state,
        sample_ids=[sample.sample_id],
        sample_id_start='filter-range-c',
        sample_id_end='filter-range-d',
    )

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 0
    assert result.eligible_sample_count == 0
    assert result.sample_issues == []
    assert error.value.status_code == 422
    assert error.value.detail == 'no approved samples match the export filter'
    assert export_state.exports.list() == []


@pytest.mark.parametrize(
    'updates',
    [
        {'sample_id_start': 'z', 'sample_id_end': 'a'},
        {'sample_id_start': '   '},
        {'sample_id_end': 'x' * 501},
    ],
    ids=['reversed-range', 'blank-start', 'oversized-end'],
)
def test_export_request_rejects_invalid_sample_range(updates):
    with pytest.raises(ValidationError):
        ExportRequest(format='alpaca', **updates)


@pytest.mark.parametrize(
    'review_status',
    ['draft', 'needs_review', 'rejected', 'not-a-status'],
)
def test_export_request_rejects_non_approved_or_unknown_review_status(review_status):
    with pytest.raises(ValidationError, match='review_status'):
        ExportRequest(format='alpaca', review_status=review_status)


@pytest.mark.asyncio
async def test_export_review_status_approved_excludes_unapproved_samples_even_when_requested(
    export_state,
):
    approved = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(
        update={
            'sample_id': 'review-status-approved',
            'question': '已批准问题。',
            'answer': '已批准答案。',
        }
    )
    unapproved = [
        approved.model_copy(
            update={
                'sample_id': 'review-status-draft',
                'question': '草稿问题不可导出。',
                'answer': '草稿答案不可导出。',
                'status': DatasetStatus.DRAFT,
                'review_reason': None,
            }
        ),
        approved.model_copy(
            update={
                'sample_id': 'review-status-needs-review',
                'question': '待审问题不可导出。',
                'answer': '待审答案不可导出。',
                'status': DatasetStatus.NEEDS_REVIEW,
                'review_reason': None,
            }
        ),
        approved.model_copy(
            update={
                'sample_id': 'review-status-rejected',
                'question': '拒绝问题不可导出。',
                'answer': '拒绝答案不可导出。',
                'status': DatasetStatus.REJECTED,
                'review_reason': '拒绝原因。',
            }
        ),
    ]
    save_supported_reviews_for_sample(export_state.repository, approved)
    export_state.samples.create_many([approved, *unapproved])
    request = export_request(
        export_state,
        review_status='approved',
        sample_ids=[sample.sample_id for sample in [approved, *unapproved]],
    )

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 1
    assert response.status_code == 200
    record = json.loads(bytes(response.body))
    assert record['metadata']['sample_id'] == approved.sample_id
    body = bytes(response.body).decode()
    for sample in unapproved:
        assert sample.question not in body
        assert sample.answer not in body
    manifest = export_state.exports.list()[0]
    assert manifest.sample_ids == [approved.sample_id]
    assert manifest.filters['review_status'] == 'approved'
    assert manifest.validation['approved_only'] is True

    unapproved_only = export_request(
        export_state,
        review_status='approved',
        sample_ids=[sample.sample_id for sample in unapproved],
    )
    empty_preview = await preview(export_state, unapproved_only)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, unapproved_only)

    assert empty_preview.matching_approved_sample_count == 0
    assert error.value.status_code == 422
    assert error.value.detail == 'no approved samples match the export filter'
    assert len(export_state.exports.list()) == 1


@pytest.mark.asyncio
async def test_export_corpus_filter_denies_unassigned_corpus_scope(export_state):
    persist_valid_sample(export_state)
    restricted = export_state.principal.model_copy(update={'corpus_ids': {'books'}})
    for corpus_ids in (['other-corpus'], ['books', 'other-corpus']):
        request = export_request(export_state, corpus_ids=corpus_ids)
        with pytest.raises(HTTPException) as denied_preview:
            await preview_dataset_export(
                request,
                export_state.samples,
                export_state.repository,
                export_state.documents,
                restricted,
                export_state.graphiti,
            )
        with pytest.raises(HTTPException) as denied_export:
            await export_dataset(
                request,
                export_state.samples,
                export_state.repository,
                export_state.documents,
                export_state.exports,
                restricted,
                export_state.graphiti,
            )
        assert denied_preview.value.status_code == 403
        assert denied_export.value.status_code == 403
        assert denied_preview.value.detail == 'corpus scope is not assigned'
        assert denied_export.value.detail == 'corpus scope is not assigned'
    assert export_state.exports.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('instruction', 'expected_turns', 'expected_system'),
    [
        ('', ['human', 'gpt'], None),
        (' \t\n ', ['human', 'gpt'], None),
        (' 按模板回答。 ', ['system', 'human', 'gpt'], ' 按模板回答。 '),
    ],
    ids=['empty', 'whitespace-only', 'nonblank'],
)
async def test_sharegpt_export_omits_only_blank_system_instructions(
    export_state, instruction, expected_turns, expected_system
):
    sample = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(update={'instruction': instruction})
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = ExportRequest(format='sharegpt', task_id=str(export_state.task.task_id))

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert response.status_code == 200
    record = read_sharegpt_jsonl(bytes(response.body))[0]
    assert [message['from'] for message in record['conversations']] == expected_turns
    if expected_system is not None:
        assert record['conversations'][0]['value'] == expected_system


@pytest.mark.asyncio
async def test_missing_source_document_is_not_visible_for_preview_or_export(export_state):
    sample = persist_valid_sample(export_state)

    class MissingDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            return None

    request = export_request(export_state, sample_ids=[sample.sample_id])
    result = await preview(export_state, request, documents=MissingDocumentStore())
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request, documents=MissingDocumentStore())

    assert result.matching_approved_sample_count == 0
    assert result.eligible_sample_count == 0
    assert result.sample_issues == []
    assert sample.sample_id not in result.model_dump_json()
    assert error.value.status_code == 422
    assert error.value.detail == 'no approved samples match the export filter'
    assert export_state.exports.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('kind', 'field'),
    [
        ('graph_edge', 'usage_note'),
        ('graph_edge', 'authorization_note'),
        ('episode', 'usage_note'),
    ],
)
async def test_export_rejects_mismatched_source_declarations(export_state, kind, field):
    documents = MetadataDocumentStore()
    sample = align_sample_with_documents(
        approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot),
        documents,
    )
    evidence = list(sample.evidence)
    index = next(i for i, reference in enumerate(evidence) if reference.kind == kind)
    evidence[index] = evidence[index].model_copy(update={field: 'Changed declaration.'})
    sample = sample.model_copy(update={'evidence': evidence})
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state)

    result = await preview(export_state, request, documents=documents)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request, documents=documents)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 0
    assert result.invalid_sample_count == 1
    assert any('declarations' in issue for issue in result.sample_issues[0].errors)
    assert error.value.status_code == 422
    assert 'declarations' in error.value.detail
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_export_returns_stored_replacement_id_after_expired_archive(export_state):
    persist_valid_sample(export_state)
    request = export_request(export_state)
    first = await formal_export(export_state, request)
    original_id = first.headers['x-dataset-export-id']
    row = export_state.repository._connection.execute(
        'SELECT payload FROM dataset_exports WHERE export_id = ?', (original_id,)
    ).fetchone()
    payload = json.loads(row['payload'])
    payload['expires_at'] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    export_state.repository._connection.execute(
        'UPDATE dataset_exports SET payload = ? WHERE export_id = ?',
        (json.dumps(payload), original_id),
    )
    export_state.repository._connection.commit()

    second = await formal_export(export_state, request)

    stored_id = second.headers['x-dataset-export-id']
    manifests = {str(manifest.export_id): manifest for manifest in export_state.exports.list()}
    assert second.status_code == 200
    assert stored_id != original_id
    assert manifests[stored_id].archived_at is None
    assert manifests[stored_id].revoked_at is None
    assert manifests[stored_id].file_sha256 == hashlib.sha256(second.body).hexdigest()
    assert manifests[original_id].archived_at is not None


@pytest.mark.asyncio
async def test_export_rechecks_current_review_before_archive_persist(export_state, monkeypatch):
    sample = persist_valid_sample(export_state)
    original_create = export_state.exports.create
    observed: list[bool] = []

    def create_with_revoked_review(manifest, content, *, before_persist=None):
        relation = next(ref for ref in sample.evidence if ref.kind == 'graph_edge')
        export_state.repository.save_graph_relation_review(
            graph_scope='books-graph',
            edge_uuid=relation.source_id,
            status='unsupported',
            reviewer='test-reviewer',
            note='Review withdrawn after validation.',
            evidence_sha256='0' * 64,
        )

        def wrapped_before_persist():
            assert before_persist is not None
            observed.append(export_state.repository._connection.in_transaction)
            return before_persist()

        return original_create(manifest, content, before_persist=wrapped_before_persist)

    monkeypatch.setattr(export_state.exports, 'create', create_with_revoked_review)

    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, export_request(export_state))

    assert error.value.status_code == 409
    assert 'current supporting review' in error.value.detail
    assert observed == [True]
    assert export_state.exports.list() == []
    assert export_state.repository._connection.in_transaction is False


@pytest.mark.asyncio
async def test_export_retry_avoids_duplicate_post_audits_and_downloads_are_distinct_gets(
    export_state,
):
    persist_valid_sample(export_state)
    request = export_request(export_state)
    first = await formal_export(export_state, request)
    retry = await formal_export(export_state, request)
    export_id = first.headers['x-dataset-export-id']
    first_download = await download_dataset_export(
        UUID(export_id), export_state.exports, export_state.repository, export_state.principal
    )
    second_download = await download_dataset_export(
        UUID(export_id), export_state.exports, export_state.repository, export_state.principal
    )

    assert retry.headers['x-dataset-export-id'] == export_id
    assert len(export_state.exports.list()) == 1
    assert first_download.body == second_download.body == first.body
    audits = export_state.repository._connection.execute(
        'SELECT action, method FROM audit_events WHERE object_ref = ? ORDER BY event_id',
        (export_id,),
    ).fetchall()
    assert [(row['action'], row['method']) for row in audits] == [
        ('dataset_export_created', 'POST'),
        ('dataset_export_downloaded', 'POST'),
        ('dataset_export_downloaded', 'GET'),
        ('dataset_export_downloaded', 'GET'),
    ]

    admin = export_state.principal.model_copy(
        update={'subject': 'export-admin', 'roles': {BusinessRole.DATA_ADMIN}}
    )
    revoked = await revoke_dataset_export(
        UUID(export_id),
        DatasetExportRevokeRequest(reason='Authorization withdrawn.'),
        export_state.exports,
        export_state.repository,
        admin,
    )
    with pytest.raises(HTTPException) as conflict:
        await revoke_dataset_export(
            UUID(export_id),
            DatasetExportRevokeRequest(reason='Authorization withdrawn again.'),
            export_state.exports,
            export_state.repository,
            admin,
        )
    revocation_audits = export_state.repository._connection.execute(
        "SELECT action, method FROM audit_events WHERE action = 'dataset_export_revoked'"
    ).fetchall()

    assert revoked.revoked_at is not None
    assert conflict.value.status_code == 409
    assert [(row['action'], row['method']) for row in revocation_audits] == [
        ('dataset_export_revoked', 'POST')
    ]


@pytest.mark.asyncio
async def test_scenario_context_and_snapshot_provenance_must_match(export_state):
    sample = approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot)
    sample = sample.model_copy(update={'scenario_context': '{"invented":"context"}'})
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.invalid_sample_count == 1
    assert any('scenario context' in issue for issue in result.sample_issues[0].errors)
    assert error.value.status_code == 422
    assert export_state.exports.list() == []


def _test_evidence_digest(evidence):
    payload = json.dumps(
        [reference.model_dump(mode='json') for reference in evidence],
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _source_key_for_test(reference):
    return f'{reference.kind}:{reference.source_id}'


def new_stage_sample(
    state,
    *,
    include_think: bool = True,
    legacy_think_template_metadata: bool = True,
    with_grpo: bool = False,
    with_dpo: bool = False,
    question_prompt_version: str = 'question.v1',
):
    sample = approved_sample(
        str(state.task.task_id),
        snapshot=state.snapshot,
        with_grpo=with_grpo,
        with_dpo=with_dpo,
    )
    raw = sample.model_dump(mode='json')
    if not include_think:
        raw['think'] = None
    graph_evidence = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ]
    source_keys = [_source_key_for_test(reference) for reference in graph_evidence]
    source_sha256 = _test_evidence_digest(graph_evidence)
    think_template = '按步骤整理证据依据。'
    answer_template = '按训练公文结构生成答案。'
    think_prompt = f'think-v1.{hashlib.sha256(think_template.encode()).hexdigest()}'
    answer_prompt = f'answer-v1.{hashlib.sha256(answer_template.encode()).hexdigest()}'
    prompt_version = f'{question_prompt_version};'
    if include_think:
        prompt_version += f'think.{think_prompt};'
    prompt_version += f'answer.{answer_prompt}'
    stage_sources = {
        'question': {
            'prompt_version': question_prompt_version,
            'source_keys': list(source_keys),
            'source_sha256': source_sha256,
            'goal': '关系识别',
            'budget': 1,
        },
        'answer': {
            'prompt_version': answer_prompt,
            'source_keys': list(source_keys),
            'source_sha256': source_sha256,
        },
    }
    generation_stages = {
        'question': {
            'model_id': 'test-model',
            'prompt_version': question_prompt_version,
            'parameters': {'temperature': 0.2},
        },
        'answer': {
            'model_id': 'test-model',
            'prompt_version': answer_prompt,
            'parameters': {'temperature': 0.2},
        },
    }
    if include_think:
        stage_sources['think'] = {
            'prompt_version': think_prompt,
            'source_keys': list(source_keys),
            'source_sha256': source_sha256,
        }
        generation_stages['think'] = {
            'model_id': 'test-model',
            'prompt_version': think_prompt,
            'parameters': {'temperature': 0.2},
        }
    raw['provenance'].update(
        {
            'graph_version': f'evidence-sha256:{source_sha256}',
            'prompt_version': prompt_version,
            'generation_stages': generation_stages,
        }
    )
    metadata_updates = {
        'include_think': include_think,
        'coverage_goals': ['关系识别'],
        'answer_template_version': 'answer-v1',
        'answer_template_snapshot': answer_template,
        'stage_sources_version': 'stage-sources.v1',
        'stage_sources': stage_sources,
    }
    if include_think or legacy_think_template_metadata:
        metadata_updates.update(
            {
                'think_template_version': 'think-v1',
                'think_template_snapshot': think_template,
            }
        )
    raw['metadata'].update(metadata_updates)
    return DatasetSample.model_validate(raw)


def _stage_records(sample):
    return {
        _source_key_for_test(reference): reference
        for reference in sample.evidence
        if reference.kind != 'scenario_field'
    }


def tampered_stage_sample(sample, tamper: str):
    raw = sample.model_dump(mode='json')
    metadata = raw['metadata']
    stage_sources = metadata.get('stage_sources')
    if tamper == 'only_version':
        metadata.pop('stage_sources')
    elif tamper == 'only_sources':
        metadata.pop('stage_sources_version')
    elif tamper == 'unknown_version':
        metadata['stage_sources_version'] = 'stage-sources.v2'
    elif tamper == 'missing_scenario_marker':
        metadata.pop('scenario_evidence_version')
    elif tamper == 'missing_question_budget':
        stage_sources['question'].pop('budget')
    elif tamper == 'unknown_question_field':
        stage_sources['question']['extra'] = 'not allowed'
    elif tamper == 'unknown_stage':
        stage_sources['summary'] = copy.deepcopy(stage_sources['answer'])
    elif tamper == 'missing_think_stage':
        stage_sources.pop('think')
    elif tamper == 'undeclared_key':
        stage_sources['answer']['source_keys'][0] = 'graph_edge:missing'
    elif tamper == 'duplicate_key':
        stage_sources['answer']['source_keys'].append(stage_sources['answer']['source_keys'][0])
    elif tamper == 'reordered_keys':
        records = _stage_records(sample)
        keys = list(reversed(stage_sources['question']['source_keys']))
        stage_sources['question']['source_keys'] = keys
        stage_sources['question']['source_sha256'] = _test_evidence_digest(
            [records[key] for key in keys]
        )
    elif tamper == 'missing_graph_source':
        records = _stage_records(sample)
        for stage in ('question', 'answer', 'think'):
            if stage not in stage_sources:
                continue
            keys = stage_sources[stage]['source_keys'][:-1]
            stage_sources[stage]['source_keys'] = keys
            stage_sources[stage]['source_sha256'] = _test_evidence_digest(
                [records[key] for key in keys]
            )
    elif tamper == 'duplicate_graph_evidence':
        raw['evidence'].append(copy.deepcopy(raw['evidence'][0]))
        graph_evidence = [
            reference
            for reference in DatasetSample.model_validate(raw).evidence
            if reference.kind != 'scenario_field'
        ]
        raw['provenance']['graph_version'] = (
            f'evidence-sha256:{_test_evidence_digest(graph_evidence)}'
        )
    elif tamper == 'digest_mismatch':
        stage_sources['answer']['source_sha256'] = '0' * 64
    elif tamper == 'stage_prompt_version_mismatch':
        stage_sources['answer']['prompt_version'] = 'answer-v2.other'
    elif tamper == 'generation_stage_prompt_mismatch':
        raw['provenance']['generation_stages']['answer']['prompt_version'] = 'answer-v2.other'
    elif tamper == 'provenance_prompt_mismatch':
        raw['provenance']['prompt_version'] = 'question.v1;answer.other'
    elif tamper == 'template_snapshot_mismatch':
        metadata['answer_template_snapshot'] = '篡改后的模板。'
    elif tamper == 'question_source_stage_version_mismatch':
        raw['provenance']['generation_stages']['question']['prompt_version'] = 'question.refill.v1'
        raw['provenance']['prompt_version'] = raw['provenance']['prompt_version'].replace(
            'question.v1;', 'question.refill.v1;', 1
        )
    elif tamper == 'unknown_question_prompt_version':
        stage_sources['question']['prompt_version'] = 'question.v9'
    elif tamper == 'graph_version_mismatch':
        raw['provenance']['graph_version'] = f'evidence-sha256:{"0" * 64}'
    elif tamper == 'goal_mismatch':
        stage_sources['question']['goal'] = '未配置目标'
    elif tamper == 'budget_zero':
        stage_sources['question']['budget'] = 0
    elif tamper == 'budget_string':
        stage_sources['question']['budget'] = '1'
    elif tamper == 'missing_coverage_goals':
        metadata.pop('coverage_goals')
    elif tamper == 'missing_think_content':
        raw['think'] = None
    elif tamper == 'missing_think_template_version':
        metadata.pop('think_template_version')
    elif tamper == 'missing_think_template_snapshot':
        metadata.pop('think_template_snapshot')
    elif tamper == 'blank_think_template_version':
        metadata['think_template_version'] = '   '
    elif tamper == 'blank_think_template_snapshot':
        metadata['think_template_snapshot'] = '   '
    elif tamper == 'include_think_disabled_with_think':
        metadata['include_think'] = False
    elif tamper == 'think_answer_source_mismatch':
        records = _stage_records(sample)
        keys = stage_sources['think']['source_keys'][:1]
        stage_sources['think']['source_keys'] = keys
        stage_sources['think']['source_sha256'] = _test_evidence_digest(
            [records[key] for key in keys]
        )
    elif tamper == 'teacher_scoring_mismatch':
        metadata['teacher_scoring']['evidence_sha256'] = '0' * 64
    else:
        raise AssertionError(f'unhandled tamper {tamper}')
    return DatasetSample.model_validate(raw)


async def assert_new_stage_sample_rejected(export_state, sample, expected_error):
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 0
    assert result.invalid_sample_count == 1
    assert result.sample_issues[0].sample_id == sample.sample_id
    assert any(expected_error in item for item in result.sample_issues[0].errors)
    assert error.value.status_code == 422
    assert 'export sample validation failed' in error.value.detail
    assert export_state.exports.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize('include_think', [True, False])
async def test_new_stage_source_samples_are_valid_for_preview_and_export(
    export_state, include_think
):
    sample = new_stage_sample(export_state, include_think=include_think)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state)

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert result.sample_issues == []
    assert response.status_code == 200
    record = json.loads(bytes(response.body))
    if include_think:
        assert sample.think in record['output']
        assert record['output'].endswith(sample.answer)
    else:
        assert record['output'] == sample.answer
    manifest = export_state.exports.list()[0]
    assert manifest.sample_ids == [sample.sample_id]
    assert manifest.validation['passed'] is True


@pytest.mark.asyncio
async def test_new_stage_source_samples_accept_question_refill_prompt_version(export_state):
    sample = new_stage_sample(export_state, question_prompt_version='question.refill.v1')
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state)

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert result.sample_issues == []
    assert response.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize('include_think', [True, False])
async def test_new_stage_source_samples_without_unused_think_templates_export(
    export_state, include_think
):
    sample = new_stage_sample(
        export_state,
        include_think=include_think,
        legacy_think_template_metadata=include_think,
    )
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state, include_think=include_think)

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.matching_approved_sample_count == 1
    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert result.sample_issues == []
    assert response.status_code == 200
    record = json.loads(bytes(response.body))
    if include_think:
        assert sample.think in record['output']
        assert record['output'].endswith(sample.answer)
    else:
        assert record['output'] == sample.answer
        serialized = bytes(response.body).decode()
        assert 'think_template_version' not in serialized
        assert 'think_template_snapshot' not in serialized
        assert 'think-v1' not in serialized
        assert '按步骤整理证据依据。' not in serialized
    assert export_state.exports.list()[0].validation['passed'] is True


@pytest.mark.asyncio
async def test_omit_think_export_redacts_legacy_think_template_snapshot(export_state):
    sample = new_stage_sample(export_state, include_think=False)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state, include_think=False)

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert response.status_code == 200
    serialized = bytes(response.body).decode()
    assert '"think_template_snapshot"' not in serialized
    assert '按步骤整理证据依据。' not in serialized
    assert sample.metadata['think_template_snapshot'] == '按步骤整理证据依据。'


@pytest.mark.asyncio
async def test_large_scenario_field_export_uses_bounded_evidence(export_state):
    huge = '态势' * 20_000
    template = export_state.repository.create_template(
        ScenarioTemplateCreate(
            name='Large export scenario',
            initial_situation={'situation': huge},
            forces=[{'unit': 'training-unit'}],
        )
    )
    publish_template_for_test(export_state.repository, template)
    snapshot = export_state.repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope='books-graph',
        )
    )
    task = export_state.repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='books-graph',
        )
    )
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = ExportRequest(format='alpaca', task_id=str(task.task_id))

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert response.status_code == 200
    record = json.loads(bytes(response.body))
    scenario_references = [
        reference
        for reference in record['metadata']['evidence_refs']
        if reference['kind'] == 'scenario_field'
    ]
    assert all(
        len(reference['excerpt']) <= SCENARIO_FIELD_EXCERPT_LIMIT
        for reference in scenario_references
    )
    assert any(
        reference['excerpt'].endswith(SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK)
        for reference in scenario_references
    )
    assert record['metadata']['scenario_evidence_version'] == 'snapshot-fields.v2'


def _scenario_snapshot_and_task(export_state, initial_situation):
    template = export_state.repository.create_template(
        ScenarioTemplateCreate(
            name='Scenario evidence export',
            initial_situation=initial_situation,
            forces=[{'unit': 'training-unit'}],
        )
    )
    publish_template_for_test(export_state.repository, template)
    snapshot = export_state.repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
            graph_scope='books-graph',
        )
    )
    task = export_state.repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=snapshot.scenario_id,
            scenario_snapshot_version=snapshot.snapshot_version,
            graph_scope='books-graph',
        )
    )
    return snapshot, task


@pytest.mark.asyncio
async def test_historical_v1_scenario_evidence_still_previews_and_exports(export_state):
    snapshot, task = _scenario_snapshot_and_task(export_state, {'situation': '态' * 2_500})
    sample = historical_scenario_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = ExportRequest(format='alpaca', task_id=str(task.task_id))

    result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert result.eligible_sample_count == 1
    assert result.invalid_sample_count == 0
    assert response.status_code == 200
    record = json.loads(bytes(response.body))
    scenario_references = [
        reference
        for reference in record['metadata']['evidence_refs']
        if reference['kind'] == 'scenario_field'
    ]
    assert any(
        len(reference['excerpt']) > SCENARIO_FIELD_EXCERPT_LIMIT
        for reference in scenario_references
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tamper', 'expected_error'),
    [
        ('tampered-excerpt', 'sample scenario field provenance is invalid'),
        ('missing-reference', 'sample scenario field provenance is incomplete'),
        ('duplicate-reference', 'sample scenario field provenance is incomplete'),
        ('unknown-version', 'sample scenario evidence version is unknown or unsupported'),
    ],
)
async def test_export_rejects_tampered_or_unknown_scenario_evidence(
    export_state, tamper, expected_error
):
    sample = _tampered_historical_sample(
        historical_scenario_sample(str(export_state.task.task_id), snapshot=export_state.snapshot),
        tamper,
    )

    await assert_new_stage_sample_rejected(export_state, sample, expected_error)


@pytest.mark.asyncio
async def test_empty_key_scenario_identity_survives_export_roundtrip(export_state):
    snapshot, task = _scenario_snapshot_and_task(export_state, {'': 'empty-key-child'})
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    scenario_references = [
        (reference.field_path, reference.source_id, reference.excerpt)
        for reference in sample.evidence
        if reference.kind == 'scenario_field'
    ]
    empty_key_paths = [
        reference for reference in scenario_references if reference[0] == '/initial_situation/'
    ]
    assert len(empty_key_paths) == 1
    assert '#' not in {field_path for field_path, _, _ in scenario_references}
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])

    response = await formal_export(
        export_state, ExportRequest(format='alpaca', task_id=str(task.task_id))
    )

    assert response.status_code == 200
    records = read_alpaca_jsonl(bytes(response.body))
    exported = [
        (reference['field_path'], reference['source_id'], reference['excerpt'])
        for reference in records[0]['metadata']['evidence_refs']
        if reference['kind'] == 'scenario_field'
    ]
    assert exported == scenario_references


@pytest.mark.asyncio
async def test_new_stage_source_sample_with_teacher_scoring_uses_full_evidence(export_state):
    sample = new_stage_sample(export_state, with_grpo=True)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])

    result = await preview(export_state, export_request(export_state))
    response = await formal_export(export_state, export_request(export_state))

    assert result.eligible_sample_count == 1
    assert response.status_code == 200
    assert export_state.exports.list()[0].validation['passed'] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tamper', 'expected_error'),
    [
        ('only_version', 'marker is incomplete'),
        ('only_sources', 'marker is incomplete'),
        ('unknown_version', 'stage_sources_version is unknown or unsupported'),
        ('missing_scenario_marker', 'supported scenario evidence'),
    ],
)
async def test_new_stage_marker_requires_complete_known_version(
    export_state, tamper, expected_error
):
    sample = tampered_stage_sample(new_stage_sample(export_state), tamper)

    await assert_new_stage_sample_rejected(export_state, sample, expected_error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tamper', 'expected_error'),
    [
        ('missing_question_budget', 'missing or unexpected fields'),
        ('unknown_question_field', 'missing or unexpected fields'),
        ('unknown_stage', 'unsupported stage'),
        ('missing_think_stage', 'stage_sources keys'),
        ('undeclared_key', 'undeclared graph evidence'),
        ('duplicate_key', 'source_keys contain duplicates'),
        ('reordered_keys', 'ordered graph evidence union'),
        ('missing_graph_source', 'cover every graph evidence source'),
        ('duplicate_graph_evidence', 'duplicate source key'),
        ('digest_mismatch', 'source_sha256 does not match'),
        ('think_answer_source_mismatch', 'think must match stage_sources.answer'),
    ],
)
async def test_new_stage_sources_reject_tampered_sources_and_digests(
    export_state, tamper, expected_error
):
    sample = tampered_stage_sample(new_stage_sample(export_state), tamper)

    await assert_new_stage_sample_rejected(export_state, sample, expected_error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tamper', 'expected_error'),
    [
        ('stage_prompt_version_mismatch', 'prompt_version does not match metadata'),
        ('question_source_stage_version_mismatch', 'does not match generation stage'),
        ('unknown_question_prompt_version', 'prompt_version does not match metadata'),
        ('generation_stage_prompt_mismatch', 'generation stage prompt_version'),
        ('provenance_prompt_mismatch', 'sample prompt_version does not match'),
        ('template_snapshot_mismatch', 'prompt_version does not match metadata'),
        ('graph_version_mismatch', 'graph_version does not match'),
        ('goal_mismatch', 'goal is not in configured coverage_goals'),
        ('budget_zero', 'question.budget is invalid'),
        ('budget_string', 'question.budget is invalid'),
        ('missing_coverage_goals', 'coverage_goals is missing or invalid'),
        ('missing_think_content', 'think field is required'),
        ('include_think_disabled_with_think', 'stage_sources keys must match'),
    ],
)
async def test_new_stage_sources_reject_prompt_graph_budget_and_think_mismatches(
    export_state, tamper, expected_error
):
    sample = tampered_stage_sample(new_stage_sample(export_state), tamper)

    await assert_new_stage_sample_rejected(export_state, sample, expected_error)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tamper', 'expected_error'),
    [
        (
            'missing_think_template_version',
            'think_template_version is missing or invalid',
        ),
        (
            'missing_think_template_snapshot',
            'think_template_snapshot is missing or invalid',
        ),
        (
            'blank_think_template_version',
            'think_template_version is missing or invalid',
        ),
        (
            'blank_think_template_snapshot',
            'think_template_snapshot is missing or invalid',
        ),
    ],
)
async def test_disabled_legacy_think_template_metadata_requires_complete_fields(
    export_state, tamper, expected_error
):
    sample = tampered_stage_sample(
        new_stage_sample(
            export_state,
            include_think=False,
            legacy_think_template_metadata=True,
        ),
        tamper,
    )

    await assert_new_stage_sample_rejected(export_state, sample, expected_error)


@pytest.mark.asyncio
async def test_new_stage_sources_reject_mismatched_teacher_scoring_evidence_digest(export_state):
    sample = tampered_stage_sample(
        new_stage_sample(export_state, with_grpo=True), 'teacher_scoring_mismatch'
    )

    await assert_new_stage_sample_rejected(
        export_state, sample, 'teacher_scoring evidence_sha256 does not match full sample evidence'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('gate', ['scenario_context', 'declaration', 'review'])
async def test_new_stage_samples_cannot_bypass_existing_export_gates(export_state, gate):
    sample = new_stage_sample(export_state)
    raw = sample.model_dump(mode='json')
    if gate == 'scenario_context':
        raw['scenario_context'] = '{"invented":"context"}'
        sample = DatasetSample.model_validate(raw)
    elif gate == 'declaration':
        for reference in raw['evidence']:
            if reference['kind'] == 'graph_edge':
                reference['usage_note'] = 'Changed declaration.'
        sample = DatasetSample.model_validate(raw)
    if gate != 'review':
        save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    expected = {
        'scenario_context': 'scenario context',
        'declaration': 'declarations',
        'review': 'current supporting review',
    }[gate]
    assert result.invalid_sample_count == 1
    assert any(expected in item for item in result.sample_issues[0].errors)
    assert error.value.status_code == 422
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_export_rechecks_stage_sources_before_archive_persist(export_state, monkeypatch):
    sample = new_stage_sample(export_state)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    original_create = export_state.exports.create

    def create_with_tampered_stage_sources(manifest, content, *, before_persist=None):
        tampered = tampered_stage_sample(sample, 'unknown_version')
        export_state.samples.update_review(tampered, expected_status=DatasetStatus.APPROVED)
        return original_create(manifest, content, before_persist=before_persist)

    monkeypatch.setattr(export_state.exports, 'create', create_with_tampered_stage_sources)

    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, export_request(export_state))

    assert error.value.status_code == 409
    assert 'stage_sources_version' in error.value.detail
    assert export_state.exports.list() == []
    assert export_state.repository._connection.in_transaction is False


@pytest.mark.asyncio
async def test_export_rechecks_whole_sample_corpus_filter_before_archive_persist(
    export_state, monkeypatch
):
    class MutableCorpusDocumentStore(FakeDocumentStore):
        def __init__(self):
            self.corpus_id = 'books'

        def get(self, document_id):
            document = super().get(document_id)
            if document is not None:
                document.corpus_id = self.corpus_id
                for chunk in document.chunks:
                    chunk.corpus_id = self.corpus_id
            return document

    documents = MutableCorpusDocumentStore()
    sample = new_stage_sample(export_state)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    original_create = export_state.exports.create

    def create_with_moved_corpus(manifest, content, *, before_persist=None):
        documents.corpus_id = 'other-corpus'
        return original_create(manifest, content, before_persist=before_persist)

    monkeypatch.setattr(export_state.exports, 'create', create_with_moved_corpus)
    request = export_request(export_state, corpus_ids=['books'])

    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request, documents=documents)

    assert error.value.status_code == 409
    assert 'corpora' in error.value.detail
    assert export_state.exports.list() == []
    assert export_state.repository._connection.in_transaction is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('format_name', 'with_grpo', 'with_dpo'),
    [
        ('alpaca', False, False),
        ('sharegpt', False, False),
        ('grpo', True, False),
        ('dpo', False, True),
    ],
)
async def test_disabled_think_is_not_leaked_in_preview_or_formal_export(
    export_state, format_name, with_grpo, with_dpo
):
    sample = new_stage_sample(export_state, with_grpo=with_grpo, with_dpo=with_dpo)
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = ExportRequest(
        format=format_name,
        task_id=str(export_state.task.task_id),
        include_think=False,
    )

    preview_result = await preview(export_state, request)
    response = await formal_export(export_state, request)

    assert preview_result.eligible_sample_count == 1
    assert any('omits' in warning for warning in preview_result.sample_issues[0].warnings)
    assert response.status_code == 200
    assert sample.think is not None
    think_bytes = sample.think.encode('utf-8')
    assert think_bytes not in response.body
    if format_name in {'alpaca', 'sharegpt', 'dpo'}:
        record = json.loads(bytes(response.body))
        assert record['metadata']['include_think'] is False
        assert sample.think not in json.dumps(record, ensure_ascii=False)
    assert export_state.exports.list()[0].validation['passed'] is True


@pytest.mark.asyncio
async def test_embedded_think_marker_blocks_preview_and_export(export_state):
    think_open = '<' + 'think>'
    think_close = '</' + 'think>'
    sample = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(update={'answer': f'visible {think_open} hidden {think_close} suffix'})
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = export_request(export_state)

    result = await preview(export_state, request)
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert result.eligible_sample_count == 0
    assert result.invalid_sample_count == 1
    assert any('reserved think boundary' in message for message in result.sample_issues[0].errors)
    assert error.value.status_code == 422
    assert 'reserved think boundary' in error.value.detail
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_metadata_think_marker_is_scoped_to_disabled_think(export_state):
    think_close = '</' + 'think>'
    base = approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot)
    sample = base.model_copy(
        update={
            'metadata': {
                **base.metadata,
                'answer_template_snapshot': f'prefix {think_close} suffix',
            }
        }
    )
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])

    omitted = await preview(export_state, export_request(export_state, include_think=False))
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, export_request(export_state, include_think=False))

    assert omitted.invalid_sample_count == 1
    assert any("export field 'metadata'" in message for message in omitted.sample_issues[0].errors)
    assert error.value.status_code == 422
    assert export_state.exports.list() == []

    response = await formal_export(export_state, export_request(export_state))
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_provenance_think_marker_blocks_omitted_preview_and_export(export_state):
    think_close = '</' + 'think>'
    base = approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot)
    stage = base.provenance.generation_stages['question'].model_copy(
        update={'parameters': {'trace': f'prefix {think_close} suffix'}}
    )
    provenance = base.provenance.model_copy(
        update={'generation_stages': {**base.provenance.generation_stages, 'question': stage}}
    )
    sample = base.model_copy(update={'provenance': provenance})
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])

    omitted = await preview(export_state, export_request(export_state, include_think=False))
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, export_request(export_state, include_think=False))

    assert omitted.invalid_sample_count == 1
    assert any("export field 'metadata'" in message for message in omitted.sample_issues[0].errors)
    assert error.value.status_code == 422
    assert export_state.exports.list() == []

    response = await formal_export(export_state, export_request(export_state))
    assert response.status_code == 200
