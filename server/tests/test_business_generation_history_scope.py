from __future__ import annotations

import json

import pytest
from test_business_corrected_evidence import (
    CORRECTION_DOCUMENT_IDS_KEY,
    DEPENDENCY_CORPUS_ID,
    DEPENDENCY_DOCUMENT_ID,
    GRAPH_SCOPE,
    _document_store_with_dependency,
    business_state,
)
from test_business_generation_api import (
    FakeGraphiti,
    approved_sample,
    generation_request,
    save_relation_review_for_test,
)

from graph_service.business.generation import GenerationService
from graph_service.business.graph_corrections import save_correction

HISTORY_EDGE_UUID = 'edge-history'


def _existing_sample(
    state,
    *,
    question: str,
    pinned: tuple[str, ...] | None = None,
    edge_uuid: str | None = None,
):
    sample = approved_sample('earlier-task', snapshot=state.snapshot)
    metadata = dict(sample.metadata)
    if pinned is not None:
        metadata[CORRECTION_DOCUMENT_IDS_KEY] = list(pinned)
    evidence = [
        reference.model_copy(update={'source_id': edge_uuid})
        if edge_uuid is not None and reference.kind == 'graph_edge'
        else reference
        for reference in sample.evidence
    ]
    return sample.model_copy(update={'question': question, 'metadata': metadata, 'evidence': evidence})


def _save_history_correction(state, *, dependency_document_id: str) -> None:
    save_correction(
        state.repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid=HISTORY_EDGE_UUID,
        expected_revision=0,
        raw_evidence_sha256='a' * 64,
        source_node_uuid='entity-alpha',
        target_node_uuid='entity-beta',
        action='merge',
        endpoint='source',
        target_uuid='entity-gamma',
        actor='test-reviewer',
        reason='Correct the history relation source endpoint.',
        merge_document_ids=(dependency_document_id,),
    )


def _service(state, documents, generated_questions: list[str]) -> GenerationService:
    outputs = iter(
        [
            json.dumps(generated_questions, ensure_ascii=False),
            '推理过程。',
            '依据证据生成的回答。',
        ]
    )

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    return GenerationService(
        business_repository=state.repository,
        sample_repository=state.samples,
        graphiti=FakeGraphiti(),
        document_store=documents,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )


@pytest.mark.asyncio
@pytest.mark.parametrize('dependency_mode', ['current', 'pinned', 'both'])
@pytest.mark.parametrize(
    ('dependency_corpus', 'expected_duplicates', 'expected_question'),
    [
        pytest.param('books', 2, '全新问题？', id='allowed-dependency'),
        pytest.param(DEPENDENCY_CORPUS_ID, 1, '受限依赖问题？', id='disallowed-dependency'),
    ],
)
async def test_generation_history_uses_direct_current_and_pinned_document_scope(
    business_state, dependency_mode, dependency_corpus, expected_duplicates, expected_question
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=dependency_corpus)
    save_relation_review_for_test(state.repository, FakeGraphiti(), documents)
    if dependency_mode in {'current', 'both'}:
        _save_history_correction(state, dependency_document_id=DEPENDENCY_DOCUMENT_ID)
    pinned = (DEPENDENCY_DOCUMENT_ID,) if dependency_mode in {'pinned', 'both'} else None
    restricted = _existing_sample(
        state,
        question='受限依赖问题？',
        pinned=pinned,
        edge_uuid=HISTORY_EDGE_UUID,
    )
    control = _existing_sample(state, question='可见控制问题？')
    state.samples.create_many([restricted, control])
    service = _service(
        state,
        documents,
        ['受限依赖问题？', '可见控制问题？', '全新问题？'],
    )

    result = await service.generate(str(state.task.task_id), generation_request(state.snapshot))

    assert result.duplicate_question_count == expected_duplicates
    stored = state.samples.get(result.sample_ids[0])
    assert stored is not None
    assert stored.question == expected_question
