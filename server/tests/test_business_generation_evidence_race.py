from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    DocumentChunk,
    DocumentManifest,
    EvidenceRef,
    SourceLocator,
)
from test_business_corrected_evidence import (
    CORRECTED_SOURCE,
    CORRECTION_DOCUMENT_IDS_KEY,
    DEPENDENCY_CORPUS_ID,
    DEPENDENCY_DOCUMENT_ID,
    EDGE_UUID,
    GRAPH_SCOPE,
    _document_store_with_dependency,
    _raw_evidence_sha256,
    _save_review,
    _save_source_correction,
)
from test_business_generation_api import (
    CHUNK_ID,
    CHUNK_TEXT,
    FILE_HASH,
    SOURCE_NODE_UUID,
    FakeDocumentStore,
    FakeGraphiti,
    create_snapshot_and_task,
    generation_request,
)
from test_business_provenance import _rewrite_stored_chunks

from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    _graph_edge_matches_source,
)
from graph_service.business.graph_corrections import save_correction
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.models import TaskStatus
from graph_service.business.provenance import EVIDENCE_DECLARATION_FIELDS
from graph_service.business.repository import BusinessRepository

SECOND_CORRECTED_SOURCE = 'entity-delta'
UNRELATED_EDGE_UUID = 'edge-other'
UNRELATED_EDGE_TARGET = 'entity-unrelated'


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


@pytest.fixture
def business_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    sample_repository = DatasetSampleRepository(repository)
    queue = SQLiteJobQueue(repository.database_path)
    queue.enqueue(
        'dataset_generation',
        {'task_id': str(task.task_id)},
        max_attempts=1,
    )
    claimed = queue.claim_next('evidence-race-worker', lease_seconds=60)
    assert claimed is not None
    assert claimed.lease_token is not None
    state = SimpleNamespace(
        repository=repository,
        samples=sample_repository,
        snapshot=snapshot,
        task=task,
        queue=queue,
        job=claimed,
    )
    try:
        yield state
    finally:
        queue.close()
        repository.close()


def _generation_request(state: SimpleNamespace) -> GenerationRequest:
    return generation_request(state.snapshot).model_copy(update={'include_think': False})


def _service(
    state: SimpleNamespace,
    *,
    graphiti: Any | None = None,
    document_store: Any,
    allowed_corpus_ids: set[str] | None = None,
    llm_call: Callable[[str], Awaitable[str]],
) -> GenerationService:
    return GenerationService(
        business_repository=state.repository,
        sample_repository=state.samples,
        graphiti=graphiti or FakeGraphiti(),
        document_store=document_store,
        allowed_corpus_ids={'books'} if allowed_corpus_ids is None else allowed_corpus_ids,
        llm_call=llm_call,
        model_id='test-model',
        job_id=str(state.job.job_id),
        job_lease_token=state.job.lease_token,
    )


def _restore_source(repository: BusinessRepository, *, expected_revision: int) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        expected_revision=expected_revision,
        raw_evidence_sha256=_raw_evidence_sha256(),
        source_node_uuid='entity-alpha',
        target_node_uuid='entity-beta',
        action='restore',
        endpoint='source',
        target_uuid=None,
        actor='test-reviewer',
        reason='Restore original relation source endpoint.',
    )


def _save_merge(
    repository: BusinessRepository,
    *,
    expected_revision: int,
    target_uuid: str = CORRECTED_SOURCE,
    merge_document_ids: tuple[str, ...] = (),
) -> None:
    save_correction(
        repository,
        graph_scope=GRAPH_SCOPE,
        edge_uuid=EDGE_UUID,
        expected_revision=expected_revision,
        raw_evidence_sha256=_raw_evidence_sha256(),
        source_node_uuid='entity-alpha',
        target_node_uuid='entity-beta',
        action='merge',
        endpoint='source',
        target_uuid=target_uuid,
        actor='test-reviewer',
        reason='Merge the relation source endpoint.',
        merge_document_ids=merge_document_ids,
    )


def _assert_not_persisted(state: SimpleNamespace) -> None:
    assert state.samples.list(task_id=str(state.task.task_id)) == []
    running = state.queue.get(state.job.job_id)
    assert running.result is None
    assert state.repository._connection.in_transaction is False
    assert state.repository.get_task(state.task.task_id).status is TaskStatus.FAILED


@pytest.mark.asyncio
async def test_generation_rolls_back_when_correction_restored_while_model_returns(
    business_state,
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        _restore_source(state.repository, expected_revision=1)
        _save_review(state.repository, source_node_uuid='entity-alpha')
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rolls_back_when_review_withdrawn_while_model_returns(business_state):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        _save_review(
            state.repository,
            source_node_uuid=CORRECTED_SOURCE,
            status='unsupported',
        )
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rolls_back_when_correction_changed_before_transaction(
    business_state, monkeypatch
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
    original_create_many = state.samples.create_many
    observed_transaction: list[bool] = []

    def create_many_with_changed_revision(samples, **kwargs):
        _save_merge(
            state.repository,
            expected_revision=1,
            target_uuid=SECOND_CORRECTED_SOURCE,
            merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
        )
        _save_review(state.repository, source_node_uuid=SECOND_CORRECTED_SOURCE)
        before_persist = kwargs.get('before_persist')

        def wrapped_before_persist() -> None:
            assert before_persist is not None
            observed_transaction.append(state.repository._connection.in_transaction)
            before_persist()

        return original_create_many(
            samples,
            **{**kwargs, 'before_persist': wrapped_before_persist},
        )

    monkeypatch.setattr(state.samples, 'create_many', create_many_with_changed_revision)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    assert observed_transaction == [True]
    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rolls_back_when_review_withdrawn_before_transaction(
    business_state, monkeypatch
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
    original_create_many = state.samples.create_many

    def create_many_with_withdrawn_review(samples, **kwargs):
        _save_review(
            state.repository,
            source_node_uuid=CORRECTED_SOURCE,
            status='unsupported',
        )
        return original_create_many(samples, **kwargs)

    monkeypatch.setattr(state.samples, 'create_many', create_many_with_withdrawn_review)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_succeeds_with_current_correction_and_pinned_dependencies(business_state):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    result = await service.generate(str(state.task.task_id), _generation_request(state))
    sample = state.samples.get(result.sample_ids[0])

    assert sample is not None
    assert sample.metadata[CORRECTION_DOCUMENT_IDS_KEY] == [DEPENDENCY_DOCUMENT_ID]
    relation = next(ref for ref in sample.evidence if ref.kind == 'graph_edge')
    assert relation.source_node_uuid == CORRECTED_SOURCE
    assert state.queue.get(state.job.job_id).result == result.model_dump(mode='json')
    assert state.repository.get_task(state.task.task_id).status is TaskStatus.REVIEW
    assert state.repository._connection.in_transaction is False


@pytest.mark.asyncio
async def test_generation_allows_unrelated_edge_correction_and_review_changes(business_state):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_review(state.repository, source_node_uuid='entity-alpha')

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        save_correction(
            state.repository,
            graph_scope=GRAPH_SCOPE,
            edge_uuid=UNRELATED_EDGE_UUID,
            expected_revision=0,
            raw_evidence_sha256='a' * 64,
            source_node_uuid='entity-alpha',
            target_node_uuid='entity-beta',
            action='merge',
            endpoint='source',
            target_uuid=UNRELATED_EDGE_TARGET,
            actor='test-reviewer',
            reason='Update an unrelated relation.',
        )
        state.repository.save_graph_relation_review(
            graph_scope=GRAPH_SCOPE,
            edge_uuid=UNRELATED_EDGE_UUID,
            status='unsupported',
            reviewer='test-reviewer',
            note='Unrelated relation review.',
            evidence_sha256='b' * 64,
        )
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    result = await service.generate(str(state.task.task_id), _generation_request(state))
    sample = state.samples.get(result.sample_ids[0])

    assert sample is not None
    assert CORRECTION_DOCUMENT_IDS_KEY not in sample.metadata
    assert state.queue.get(state.job.job_id).result == result.model_dump(mode='json')
    assert state.repository.get_task(state.task.task_id).status is TaskStatus.REVIEW


@pytest.mark.asyncio
async def test_generation_rejects_same_endpoint_dependency_revision_mix_after_model_returns(
    business_state,
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        _restore_source(state.repository, expected_revision=1)
        _save_merge(
            state.repository,
            expected_revision=2,
            target_uuid=CORRECTED_SOURCE,
            merge_document_ids=('book-1',),
        )
        _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_rejects_relation_state_mix_between_question_and_answer_retrieval(
    business_state,
):
    state = business_state
    documents, _ = _document_store_with_dependency(corpus_id=DEPENDENCY_CORPUS_ID)
    _save_source_correction(
        state.repository,
        target_uuid=CORRECTED_SOURCE,
        merge_document_ids=(DEPENDENCY_DOCUMENT_ID,),
    )
    _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            _restore_source(state.repository, expected_revision=1)
            _save_merge(
                state.repository,
                expected_revision=2,
                target_uuid=CORRECTED_SOURCE,
                merge_document_ids=('book-1',),
            )
            _save_review(state.repository, source_node_uuid=CORRECTED_SOURCE)
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(
        state,
        document_store=documents,
        allowed_corpus_ids={'books', DEPENDENCY_CORPUS_ID},
        llm_call=llm_call,
    )

    with pytest.raises(ValueError):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


def _stable_document_store() -> tuple[Any, Any]:
    """Return a store whose registered book can be mutated between lookups."""
    store = FakeDocumentStore()
    original_get = store.get
    book = original_get('book-1')
    assert book is not None

    def get(document_id: str) -> Any | None:
        return book if document_id == 'book-1' else original_get(document_id)

    store.get = get
    return store, book


def _mutate_chunk_text(book: Any) -> None:
    chunk = book.chunks[0]
    chunk.text = f'{chunk.text} late change'
    chunk.text_sha256 = hashlib.sha256(chunk.text.encode()).hexdigest()


def _mutate_chunk_locator(book: Any) -> None:
    book.chunks[0].source_locators = (
        SourceLocator(kind='pdf_page', block_start=1, block_end=1, page_start=8, page_end=8),
    )


def _mutate_document_declaration(book: Any) -> None:
    book.author = 'Late Author'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'mutate',
    [_mutate_chunk_text, _mutate_chunk_locator, _mutate_document_declaration],
    ids=['chunk-text', 'chunk-locator', 'document-declaration'],
)
async def test_generation_rolls_back_when_registered_source_changes_while_model_returns(
    business_state, mutate
):
    state = business_state
    documents, book = _stable_document_store()
    _save_review(state.repository, source_node_uuid=SOURCE_NODE_UUID)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        mutate(book)
        return '依据图谱证据生成的回答。'

    service = _service(state, document_store=documents, llm_call=llm_call)

    with pytest.raises(ValueError, match='sample source evidence is no longer valid'):
        await service.generate(str(state.task.task_id), _generation_request(state))

    _assert_not_persisted(state)


@pytest.mark.asyncio
async def test_generation_persists_when_registered_source_is_unchanged(business_state):
    state = business_state
    documents, _ = _stable_document_store()
    _save_review(state.repository, source_node_uuid=SOURCE_NODE_UUID)

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            return '["实体甲与实体乙有什么关系？"]'
        return '依据图谱证据生成的回答。'

    service = _service(state, document_store=documents, llm_call=llm_call)

    result = await service.generate(str(state.task.task_id), _generation_request(state))
    sample = state.samples.get(result.sample_ids[0])

    assert sample is not None
    assert state.queue.get(state.job.job_id).result == result.model_dump(mode='json')
    assert state.repository.get_task(state.task.task_id).status is TaskStatus.REVIEW


def test_sample_persistence_guard_keeps_legacy_evidence_without_document(business_state):
    state = business_state

    async def llm_call(_: str) -> str:
        raise AssertionError('legacy evidence guard must not call the model')

    service = _service(state, document_store=FakeDocumentStore(), llm_call=llm_call)
    sample = DatasetSample(
        sample_id='legacy-sample',
        task_id=str(state.task.task_id),
        scenario_id=str(state.snapshot.scenario_id),
        scenario_version=str(state.snapshot.snapshot_version),
        question='What does the legacy evidence describe?',
        answer='Legacy answer.',
        evidence=[
            EvidenceRef(kind='graph_node', source_id='legacy-node'),
            EvidenceRef(kind='scenario_field', source_id='initial_situation', field_path='/area'),
        ],
        status=DatasetStatus.NEEDS_REVIEW,
        provenance=GenerationProvenance(
            graph_version='legacy-graph-v1',
            scenario_snapshot_id=(
                f'{state.snapshot.scenario_id}:{state.snapshot.snapshot_version}'
            ),
            model_id='test-model',
            prompt_version='legacy-prompt-v1',
            generator_version='legacy-generator-v1',
            schema_version='dataset.sample.v1',
        ),
    )

    service._sample_persistence_guard(GRAPH_SCOPE, [sample])()


def _real_document_store(
    tmp_path, database_path: str, *, chunk_count: int
) -> tuple[DocumentStore, Any]:
    """Write a real stored PDF document matching the fake generation sources."""
    store = DocumentStore(database_path, str(tmp_path / 'document-files'))
    chunks = []
    for sequence in range(chunk_count):
        text = CHUNK_TEXT if sequence == 0 else f'{CHUNK_TEXT} part {sequence}'
        chunks.append(
            DocumentChunk(
                chunk_id=CHUNK_ID if sequence == 0 else f'books:book-1:{sequence}',
                document_id='book-1',
                corpus_id='books',
                group_id=GRAPH_SCOPE,
                text=text,
                page_start=8,
                page_end=8,
                source_locators=(
                    SourceLocator(
                        kind='pdf_page', block_start=0, block_end=0, page_start=8, page_end=8
                    ),
                ),
                sequence=sequence,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                parser_version='test-parser-v1',
                chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            )
        )
    manifest = DocumentManifest(
        document_id='book-1',
        file_name='public-book.pdf',
        file_sha256=FILE_HASH,
        title='Public book',
        parser_version='test-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        page_count=8,
        status='parsed',
    )
    store.save(
        StoredDocument(
            **manifest.model_dump(),
            corpus_id='books',
            group_id=GRAPH_SCOPE,
            storage_key='public-book.pdf',
            pages=[],
            chunks=chunks,
            ingest_status='completed',
        )
    )
    document = store.get('book-1')
    assert document is not None
    return store, document


def _episode_reference(document: Any, chunk: Any) -> EvidenceRef:
    return EvidenceRef(
        kind='episode',
        source_id=str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}')),
        document_id=document.document_id,
        source_title=document.title or document.file_name,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        source_locators=chunk.source_locators,
        excerpt=chunk.text[:10_000],
        file_sha256=document.file_sha256,
        chunk_id=chunk.chunk_id,
        chunk_sha256=chunk.text_sha256,
        parser_version=chunk.parser_version,
        chunking_strategy_version=chunk.chunking_strategy_version,
        enrichment_model_ids=chunk.enrichment_model_ids,
    )


def _evidence_sample(state: SimpleNamespace, evidence: list[EvidenceRef]) -> DatasetSample:
    return DatasetSample(
        sample_id='evidence-sample',
        task_id=str(state.task.task_id),
        scenario_id=str(state.snapshot.scenario_id),
        scenario_version=str(state.snapshot.snapshot_version),
        question='What does the registered evidence describe?',
        answer='Registered evidence answer.',
        evidence=evidence,
        status=DatasetStatus.NEEDS_REVIEW,
        provenance=GenerationProvenance(
            graph_version='evidence-graph-v1',
            scenario_snapshot_id=(
                f'{state.snapshot.scenario_id}:{state.snapshot.snapshot_version}'
            ),
            model_id='test-model',
            prompt_version='question.v1',
            generator_version='generator-v1',
            schema_version='dataset.sample.v2',
        ),
    )


async def _unused_llm(_: str) -> str:
    raise AssertionError('persistence guard must not call the model')


def test_sample_persistence_reads_each_referenced_document_once(business_state, tmp_path):
    state = business_state
    store, document = _real_document_store(tmp_path, state.repository.database_path, chunk_count=2)
    try:
        sample = _evidence_sample(
            state, [_episode_reference(document, chunk) for chunk in document.chunks]
        )
        observed: list[tuple[str, bool]] = []
        original_get = store.get

        def counting_get(document_id: str) -> Any | None:
            observed.append((document_id, state.repository._connection.in_transaction))
            return original_get(document_id)

        store.get = counting_get
        service = _service(state, document_store=store, llm_call=_unused_llm)
        before_persist = service._sample_persistence_guard(GRAPH_SCOPE, [sample])
        state.samples.create_many(
            [sample],
            job_id=str(state.job.job_id),
            lease_token=state.job.lease_token,
            result={'task_id': str(state.task.task_id), 'sample_ids': [sample.sample_id]},
            before_persist=before_persist,
        )
    finally:
        store.close()

    assert observed == [('book-1', True)]
    assert state.repository._connection.in_transaction is False
    assert len(state.samples.list(task_id=str(state.task.task_id))) == 1
    assert state.queue.get(state.job.job_id).result is not None


@pytest.mark.parametrize('drift', ['locators', 'format'])
def test_sample_persistence_rejects_stored_pdf_drift_without_result(
    business_state, tmp_path, drift
):
    state = business_state
    store, document = _real_document_store(tmp_path, state.repository.database_path, chunk_count=1)
    try:
        chunk = document.chunks[0]
        reference = _episode_reference(document, chunk)
        if drift == 'locators':
            reference = reference.model_copy(update={'source_locators': ()})
            _rewrite_stored_chunks(
                store,
                [
                    chunk.model_copy(
                        update={
                            'source_locators': (
                                SourceLocator(
                                    kind='pdf_page',
                                    block_start=1,
                                    block_end=1,
                                    page_start=8,
                                    page_end=8,
                                ),
                            )
                        }
                    )
                ],
                document_id='book-1',
            )
        else:
            store.update(document.model_copy(update={'source_format': 'docx'}))
        sample = _evidence_sample(state, [reference])
        service = _service(state, document_store=store, llm_call=_unused_llm)
        before_persist = service._sample_persistence_guard(GRAPH_SCOPE, [sample])
        with pytest.raises(ValueError, match='sample source evidence is no longer valid'):
            state.samples.create_many(
                [sample],
                job_id=str(state.job.job_id),
                lease_token=state.job.lease_token,
                result={'task_id': str(state.task.task_id), 'sample_ids': [sample.sample_id]},
                before_persist=before_persist,
            )
    finally:
        store.close()

    assert state.samples.list(task_id=str(state.task.task_id)) == []
    assert state.queue.get(state.job.job_id).result is None
    assert state.repository._connection.in_transaction is False


def test_graph_edge_source_matching_includes_every_copied_declaration():
    source = EvidenceRef(
        kind='episode',
        source_id='episode-1',
        document_id='book-1',
        source_title='Public book',
        author='Example Author',
        source_url='https://sources.example/book',
        authorization_note='Authorized for offline training.',
        usage_note='Evaluation and training use only.',
        page_start=8,
        page_end=8,
        source_locators=(
            SourceLocator(kind='pdf_page', block_start=0, block_end=0, page_start=8, page_end=8),
        ),
        excerpt='Registered evidence.',
        file_sha256=FILE_HASH,
        chunk_id=CHUNK_ID,
        chunk_sha256=hashlib.sha256(b'Registered evidence.').hexdigest(),
        parser_version='test-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
    )
    edge = EvidenceRef(
        kind='graph_edge',
        source_id='edge-1',
        document_id=source.document_id,
        source_title=source.source_title,
        author=source.author,
        source_url=source.source_url,
        authorization_note=source.authorization_note,
        usage_note=source.usage_note,
        page_start=source.page_start,
        page_end=source.page_end,
        source_locators=source.source_locators,
        excerpt='Relation fact.',
        file_sha256=source.file_sha256,
        chunk_id=source.chunk_id,
        chunk_sha256=source.chunk_sha256,
        parser_version=source.parser_version,
        chunking_strategy_version=source.chunking_strategy_version,
        enrichment_model_ids=source.enrichment_model_ids,
        episode_source_ids=(source.source_id,),
    )

    assert _graph_edge_matches_source(edge, source)
    for field in EVIDENCE_DECLARATION_FIELDS:
        assert not _graph_edge_matches_source(
            edge.model_copy(update={field: 'Drifted value.'}), source
        )
