from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from io import BytesIO
from types import SimpleNamespace
from typing import Any, Literal, cast
from uuid import NAMESPACE_URL, uuid4, uuid5
from zipfile import ZipFile

import pytest
import pytest_asyncio
from business_core.datasets import (
    CandidateCompletion,
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GenerationStageProvenance,
    GrpoExporter,
    RewardScore,
    Rubric,
    read_grpo_parquet,
)
from business_core.documents import CHUNKING_STRATEGY_VERSION, EvidenceRef, SourceLocator
from fastapi import FastAPI, HTTPException
from graphiti_core.errors import NodeNotFoundError
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from graph_service.business import generation_router
from graph_service.business.answer_validation import (
    ANSWER_VALIDATION_VERSION,
    validate_generated_answer,
    validate_generated_think,
)
from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import (
    get_document_store,
    get_model_call_admission,
)
from graph_service.business.exports import DatasetExportRepository, new_export_manifest
from graph_service.business.generation import (
    SCENARIO_FIELD_EXCERPT_LIMIT,
    SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK,
    SCENARIO_FIELD_MAX_DEPTH,
    SCENARIO_ROOT_FIELD_PATH,
    CoverageIterationPolicy,
    CoverageUnit,
    DatasetSampleRepository,
    GenerationModelParameters,
    GenerationRequest,
    GenerationResult,
    GenerationService,
    SampleReview,
    ScoreCandidatesRequest,
    ScoringCandidateInput,
    _candidate_attempt_limit,
    _coverage_dimension_inventories,
    _coverage_meets_threshold,
    _coverage_threshold_basis_points,
    _parse_questions,
    _parse_score,
    _QuestionDeduplicator,
    _unique_questions,
    generation_request_identity_payload,
    iter_legacy_scenario_field_values,
    scenario_field_evidence,
    scenario_field_excerpt_matches,
    scenario_field_source_id,
)
from graph_service.business.generation_diagnostics import (
    GEN_NO_COVERAGE_EVIDENCE,
    GEN_NO_SUPPORTED_SAMPLES,
    GEN_NO_USABLE_QUESTIONS,
    STAGE_ANSWER_GENERATION,
    STAGE_GRAPH_RETRIEVAL,
    STAGE_QUESTION_GENERATION,
    make_generation_diagnostic,
)
from graph_service.business.generation_router import (
    DATASET_SAMPLE_STALE_REVIEW_DETAIL,
    _scenario_field_errors,
    _stage_source_validation_errors,
    get_dataset_sample_repository,
    review_sample,
    router,
)
from graph_service.business.graph_review import (
    relation_evidence_hash,
    relation_review_blocks_evidence,
)
from graph_service.business.jobs import JobCancelledError, JobStatus, SQLiteJobQueue
from graph_service.business.jobs_router import (
    _get_document_store,
    get_job_queue,
)
from graph_service.business.jobs_router import (
    router as jobs_router,
)
from graph_service.business.model_admission import ModelCallAdmission, content_digest
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.worker import BusinessJobWorker
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti

CHUNK_ID = 'books:book-1:0'
EPISODE_ID = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{CHUNK_ID}'))
FILE_HASH = 'c' * 64
CHUNK_TEXT = '公开书籍第 8 页记载了该关系。'
CHUNK_HASH = hashlib.sha256(CHUNK_TEXT.encode()).hexdigest()
EDGE_NAME = 'relates_to'
SOURCE_NODE_UUID = 'entity-alpha'
TARGET_NODE_UUID = 'entity-beta'


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def _review_source_reference(**updates: Any) -> EvidenceRef:
    values: dict[str, Any] = {
        'kind': 'episode',
        'source_id': EPISODE_ID,
        'document_id': 'book-1',
        'file_sha256': FILE_HASH,
        'chunk_id': CHUNK_ID,
        'chunk_sha256': CHUNK_HASH,
        'page_start': 8,
        'page_end': 8,
        'parser_version': 'test-parser-v1',
        'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
        'enrichment_model_ids': (),
    }
    values.update(updates)
    return EvidenceRef(**values)


@pytest.mark.parametrize(
    ('status', 'is_current', 'expected'),
    [
        (None, True, True),
        ('supported', True, False),
        ('partially_supported', True, True),
        ('unsupported', True, True),
        ('supported', False, True),
    ],
)
def test_relation_review_requires_current_supporting_evidence(status, is_current, expected):
    source = _review_source_reference()
    fact = '实体甲与实体乙存在关系。'
    relation_identity: dict[str, Any] = {
        'graph_scope': 'books-graph',
        'edge_uuid': 'edge-1',
        'edge_name': EDGE_NAME,
        'source_node_uuid': SOURCE_NODE_UUID,
        'target_node_uuid': TARGET_NODE_UUID,
    }
    review = (
        {
            'status': status,
            'reviewer': 'test-reviewer',
            'evidence_sha256': (
                relation_evidence_hash(fact, [source], **relation_identity)
                if is_current
                else '0' * 64
            ),
        }
        if status
        else None
    )

    assert relation_review_blocks_evidence(fact, [source], review, **relation_identity) is expected


@pytest.mark.parametrize('reviewer', [None, '', '   '])
def test_relation_review_requires_human_reviewer(reviewer):
    source = _review_source_reference()
    fact = '实体甲与实体乙存在关系。'
    relation_identity: dict[str, Any] = {
        'graph_scope': 'books-graph',
        'edge_uuid': 'edge-1',
        'edge_name': EDGE_NAME,
        'source_node_uuid': SOURCE_NODE_UUID,
        'target_node_uuid': TARGET_NODE_UUID,
    }
    review: dict[str, str] = {
        'status': 'supported',
        'evidence_sha256': relation_evidence_hash(fact, [source], **relation_identity),
    }
    if reviewer is not None:
        review['reviewer'] = reviewer

    assert relation_review_blocks_evidence(fact, [source], review, **relation_identity) is True


def test_relation_review_fingerprint_binds_edge_type_endpoints_and_scope():
    source = _review_source_reference()
    fact = '实体甲与实体乙存在关系。'
    relation_identity: dict[str, Any] = {
        'graph_scope': 'books-graph',
        'edge_uuid': 'edge-1',
        'edge_name': EDGE_NAME,
        'source_node_uuid': SOURCE_NODE_UUID,
        'target_node_uuid': TARGET_NODE_UUID,
    }
    fingerprint = relation_evidence_hash(fact, [source], **relation_identity)
    changed_identities = [
        {**relation_identity, 'graph_scope': 'other-graph'},
        {**relation_identity, 'edge_uuid': 'edge-2'},
        {**relation_identity, 'edge_name': 'supports'},
        {**relation_identity, 'source_node_uuid': 'entity-gamma'},
        {**relation_identity, 'target_node_uuid': 'entity-delta'},
    ]

    for changed_identity in changed_identities:
        assert relation_evidence_hash(fact, [source], **changed_identity) != fingerprint
        assert relation_review_blocks_evidence(
            fact,
            [source],
            {
                'status': 'supported',
                'reviewer': 'test-reviewer',
                'evidence_sha256': fingerprint,
            },
            **changed_identity,
        )


def test_relation_review_fingerprint_binds_fact_source_episode_and_fingerprints():
    source = _review_source_reference()
    fact = '实体甲与实体乙存在关系。'
    relation_identity: dict[str, Any] = {
        'graph_scope': 'books-graph',
        'edge_uuid': 'edge-1',
        'edge_name': EDGE_NAME,
        'source_node_uuid': SOURCE_NODE_UUID,
        'target_node_uuid': TARGET_NODE_UUID,
    }
    fingerprint = relation_evidence_hash(fact, [source], **relation_identity)
    review = {
        'status': 'supported',
        'reviewer': 'test-reviewer',
        'evidence_sha256': fingerprint,
    }
    changed_cases = [
        ('forged fact', [source], relation_identity),
        (
            'changed source episode',
            [_review_source_reference(source_id='episode-other')],
            relation_identity,
        ),
        (
            'changed document id',
            [_review_source_reference(document_id='book-2')],
            relation_identity,
        ),
        (
            'changed document fingerprint',
            [_review_source_reference(file_sha256='d' * 64)],
            relation_identity,
        ),
        (
            'changed chunk id',
            [_review_source_reference(chunk_id='books:book-1:1')],
            relation_identity,
        ),
        (
            'changed chunk fingerprint',
            [_review_source_reference(chunk_sha256='e' * 64)],
            relation_identity,
        ),
    ]

    for label, sources, identity in changed_cases:
        candidate_fact = '伪造的关系事实。' if label == 'forged fact' else fact
        assert relation_evidence_hash(candidate_fact, sources, **identity) != fingerprint, label
        assert (
            relation_review_blocks_evidence(candidate_fact, sources, review, **identity) is True
        ), label


def publish_template_for_test(repository: BusinessRepository, template) -> None:
    repository.submit_template_for_review(
        template.template_id, template.version, actor='test-admin'
    )
    repository.review_template(
        template.template_id,
        template.version,
        approved=True,
        actor='test-reviewer',
    )
    repository.set_template_status(
        template.template_id, template.version, TemplateStatus.PUBLISHED, actor='test-admin'
    )


def create_snapshot_and_task(
    repository: BusinessRepository,
    *,
    graph_scope: str = 'books-graph',
    initial_situation: dict[str, Any] | None = None,
) -> tuple[ScenarioSnapshot, Any]:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Scenario sample',
            initial_situation=(
                {'area': 'training-area'} if initial_situation is None else initial_situation
            ),
            forces=[{'unit': 'training-unit'}],
        )
    )
    publish_template_for_test(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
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


def scenario_snapshot(data: dict[str, Any]) -> ScenarioSnapshot:
    return ScenarioSnapshot(
        scenario_id=uuid4(),
        template_id=uuid4(),
        template_version=1,
        snapshot_version=1,
        graph_scope='books-graph',
        data=data,
        has_instantiation=False,
        created_at=datetime.now(UTC),
    )


def test_scenario_field_evidence_preserves_ordinary_excerpts_order_and_paths() -> None:
    data = {
        'zeta': [{'b': 2, 'a': 1}],
        'alpha': {'k/x': 'slash', 'k~y': 'tilde'},
        'empty': {},
        'blank': '',
    }
    snapshot = scenario_snapshot(data)

    references = scenario_field_evidence(snapshot)

    assert [reference.field_path for reference in references] == [
        '/alpha/k~1x',
        '/alpha/k~0y',
        '/blank',
        '/empty',
        '/zeta/0/a',
        '/zeta/0/b',
    ]
    assert [reference.excerpt for reference in references] == [
        '"slash"',
        '"tilde"',
        '""',
        '{}',
        '1',
        '2',
    ]
    assert references[0].source_id == (
        f'scenario-field:{snapshot.scenario_id}:{snapshot.snapshot_version}:'
        f'{hashlib.sha256(b"/alpha/k~1x").hexdigest()}'
    )
    assert all(reference.kind == 'scenario_field' for reference in references)
    assert references == scenario_field_evidence(snapshot)


def test_scenario_field_evidence_bounds_large_leaf_excerpt() -> None:
    huge = '态势' * 20_000
    snapshot = scenario_snapshot({'situation': huge})

    references = scenario_field_evidence(snapshot)

    assert len(references) == 1
    excerpt = references[0].excerpt
    assert len(excerpt) <= SCENARIO_FIELD_EXCERPT_LIMIT
    assert excerpt.endswith(SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK)
    assert excerpt.startswith('"态势态势')


def test_scenario_field_evidence_never_serializes_a_whole_large_leaf() -> None:
    class GuardedText(str):
        def __getitem__(self, key: Any) -> str:
            if isinstance(key, slice) and key.stop is None:
                raise AssertionError('the whole leaf was consumed')
            return super().__getitem__(key)

    snapshot = scenario_snapshot({'situation': GuardedText('x' * 50_000)})
    assert isinstance(snapshot.data['situation'], GuardedText)
    reference = scenario_field_evidence(snapshot)[0]

    assert len(reference.excerpt) <= SCENARIO_FIELD_EXCERPT_LIMIT
    assert reference.excerpt.endswith(SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK)


def test_scenario_field_evidence_stops_descending_at_the_depth_limit() -> None:
    value: Any = 'deep-leaf'
    for _ in range(SCENARIO_FIELD_MAX_DEPTH + 5):
        value = {'nested': value}

    references = scenario_field_evidence(scenario_snapshot({'root': value}))

    assert len(references) == 1
    assert references[0].field_path == '/root' + '/nested' * (SCENARIO_FIELD_MAX_DEPTH - 1)
    assert 'deep-leaf' in references[0].excerpt

    deeper: Any = 'deeper-leaf'
    for _ in range(SCENARIO_FIELD_MAX_DEPTH * 4):
        deeper = {'nested': deeper}
    deeper_reference = scenario_field_evidence(scenario_snapshot({'root': deeper}))[0]
    assert deeper_reference.field_path == references[0].field_path
    assert len(deeper_reference.excerpt) <= SCENARIO_FIELD_EXCERPT_LIMIT
    assert deeper_reference.excerpt.endswith(SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK)


def test_scenario_field_evidence_bounds_depth_limited_subtree_excerpt() -> None:
    value: Any = {'situation': 'x' * 50_000}
    for _ in range(SCENARIO_FIELD_MAX_DEPTH):
        value = {'nested': value}

    references = scenario_field_evidence(scenario_snapshot({'root': value}))

    assert len(references) == 1
    assert len(references[0].excerpt) <= SCENARIO_FIELD_EXCERPT_LIMIT
    assert references[0].excerpt.endswith(SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK)


def test_scenario_field_evidence_keeps_exact_path_when_a_child_path_is_too_long() -> None:
    long_key = 'k' * 600

    references = scenario_field_evidence(scenario_snapshot({'root': {long_key: 'value'}}))

    assert len(references) == 1
    assert references[0].field_path == '/root'
    assert long_key in references[0].excerpt


def test_scenario_field_evidence_root_and_empty_key_paths_are_distinct() -> None:
    empty_key_snapshot = scenario_snapshot({'': 'empty-key-child'})
    empty_key = scenario_field_evidence(empty_key_snapshot)[0]

    assert empty_key.field_path == '/'
    assert empty_key.source_id == scenario_field_source_id(empty_key_snapshot, '/')
    assert empty_key.source_id != scenario_field_source_id(
        empty_key_snapshot, SCENARIO_ROOT_FIELD_PATH
    )

    root_snapshot = scenario_snapshot({})
    root = scenario_field_evidence(root_snapshot)[0]

    assert SCENARIO_ROOT_FIELD_PATH == '#'
    assert root.field_path == '#'
    assert root.excerpt == '{}'
    assert root.source_id == scenario_field_source_id(root_snapshot, '#')


def test_legacy_scenario_field_values_keep_v1_paths_and_exact_excerpts() -> None:
    huge = '态' * 2_500
    snapshot = scenario_snapshot({'situation': huge, '': 'empty-key-child'})
    expected = dict(iter_legacy_scenario_field_values(snapshot.data))

    assert set(expected) == {'/', '/situation'}
    exact = json.dumps(huge, ensure_ascii=False, sort_keys=True)
    assert len(exact) == 2_502
    assert scenario_field_excerpt_matches(expected['/situation'], exact)
    truncated = (
        exact[: SCENARIO_FIELD_EXCERPT_LIMIT - len(SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK)]
        + SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK
    )
    assert not scenario_field_excerpt_matches(expected['/situation'], truncated)


def test_scenario_field_binding_uses_the_root_identifier_for_v2_only() -> None:
    snapshot = scenario_snapshot({})
    current = approved_sample('task-1', snapshot=snapshot)
    historical = historical_scenario_sample('task-1', snapshot=snapshot)

    assert _scenario_field_errors(current, snapshot) == []
    assert _scenario_field_errors(historical, snapshot) == []
    assert [ref.field_path for ref in current.evidence if ref.kind == 'scenario_field'] == ['#']
    assert [ref.field_path for ref in historical.evidence if ref.kind == 'scenario_field'] == ['/']


def test_dataset_export_repository_physically_purges_expired_and_revoked_payloads(
    tmp_path,
) -> None:
    business_repository = BusinessRepository(str(tmp_path / 'export-purge.db'))
    export_repository = DatasetExportRepository(business_repository)
    common = {
        'actor': 'exporter',
        'format': 'alpaca',
        'schema_version': 'alpaca.single-turn.v1',
        'sample_ids': ['sample-1'],
        'filters': {'status': 'approved'},
        'graph_scopes': {'books'},
        'corpus_ids': {'corpus-1'},
        'source_document_ids': {'book-1'},
        'source_document_versions': [],
        'scenario_snapshot_versions': {'scenario-1:1'},
        'scenario_snapshot_hashes': [],
        'template_versions': {'template-1:1'},
        'code_version': 'test',
        'validation': {'passed': True},
        'file_name': 'dataset.jsonl',
        'media_type': 'application/x-ndjson',
        'content': b'{}\n',
    }
    fresh = new_export_manifest(**common)
    expired = fresh.model_copy(
        update={
            'export_id': uuid4(),
            'expires_at': datetime.now(UTC) - timedelta(seconds=1),
        }
    )
    revoked = fresh.model_copy(update={'export_id': uuid4()})
    content = common['content']
    export_repository.create(fresh, content)
    export_repository.create(expired, content)
    export_repository.create(revoked, content)
    export_repository.revoke(revoked.export_id, actor='admin', reason='撤回授权')

    assert export_repository.purge_expired() == 2
    assert export_repository.get(fresh.export_id) is not None
    assert export_repository.get(expired.export_id) is None
    assert export_repository.get(revoked.export_id) is None
    business_repository.close()


class FakeGraphiti:
    def __init__(self, *, with_evidence: bool = True) -> None:
        self.group_ids: list[list[str]] = []
        self.with_evidence = with_evidence
        self.edge_name = EDGE_NAME
        self.source_node_uuid = SOURCE_NODE_UUID
        self.target_node_uuid = TARGET_NODE_UUID
        self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuids=self.get_edges))
        self.edge_episode_ids = [EPISODE_ID]
        self.search_episode_ids = [EPISODE_ID]
        self.episode_nodes = {EPISODE_ID: self._episode(EPISODE_ID, 'book-1', CHUNK_TEXT)}
        self.requested_episode_ids: list[str] = []
        self.nodes = SimpleNamespace(episode=SimpleNamespace(get_by_uuids=self.get_episodes))

    @staticmethod
    def _episode(episode_id, document_id, text):
        return SimpleNamespace(
            uuid=episode_id,
            group_id='books-graph',
            content=text,
            episode_metadata={
                'document_id': document_id,
                'file_sha256': FILE_HASH if document_id == 'book-1' else 'd' * 64,
                'chunk_id': CHUNK_ID if document_id == 'book-1' else 'books:book-2:0',
                'page_start': 8 if document_id == 'book-1' else 3,
                'page_end': 8 if document_id == 'book-1' else 3,
                'parser_version': 'test-parser-v1',
                'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
                'enrichment_model_ids': [],
                'business_ingestion_status': 'completed',
            },
        )

    async def get_episodes(self, uuids, group_id):
        self.requested_episode_ids.extend(uuids)
        return [
            self.episode_nodes[episode_id]
            for episode_id in uuids
            if episode_id in self.episode_nodes
            and self.episode_nodes[episode_id].group_id == group_id
        ]

    async def get_edges(self, uuids, group_id):
        return [
            SimpleNamespace(
                uuid=edge_uuid,
                group_id=group_id,
                fact='实体甲与实体乙存在关系。',
                name=self.edge_name,
                source_node_uuid=self.source_node_uuid,
                target_node_uuid=self.target_node_uuid,
                episodes=[EPISODE_ID],
            )
            for edge_uuid in uuids
            if edge_uuid == 'edge-1'
        ]

    async def search(self, *, group_ids, query, scope, limit):
        self.group_ids.append(group_ids)
        if not self.with_evidence:
            return SimpleNamespace(edges=[], episodes=[])
        edge = SimpleNamespace(
            uuid='edge-1',
            group_id='books-graph',
            name=self.edge_name,
            fact='实体甲与实体乙存在关系。',
            source_node_uuid=self.source_node_uuid,
            target_node_uuid=self.target_node_uuid,
            episodes=self.edge_episode_ids,
        )
        episodes = [self.episode_nodes[episode_id] for episode_id in self.search_episode_ids]
        return SimpleNamespace(edges=[edge], episodes=episodes)

    async def close(self):
        return None


class FakeSettings:
    model_name = 'test-model'
    openai_api_key = 'test-key'
    openai_base_url = 'https://llm.example/v1'


class FakeDocumentStore:
    def get(self, document_id):
        if document_id != 'book-1':
            return None
        chunk = SimpleNamespace(
            chunk_id=CHUNK_ID,
            document_id='book-1',
            corpus_id='books',
            group_id='books-graph',
            text=CHUNK_TEXT,
            text_sha256=CHUNK_HASH,
            page_start=8,
            page_end=8,
            source_locators=(
                SourceLocator(
                    kind='pdf_page',
                    block_start=0,
                    block_end=0,
                    page_start=8,
                    page_end=8,
                ),
            ),
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            enrichment_model_ids=(),
        )
        return SimpleNamespace(
            document_id='book-1',
            group_id='books-graph',
            corpus_id='books',
            title='Public book',
            file_name='public-book.pdf',
            file_sha256=FILE_HASH,
            source_format='pdf',
            ingest_status='completed',
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            page_count=8,
            chunks=[chunk],
        )


def configure_mixed_document_store(document_store: FakeDocumentStore) -> tuple[str, str]:
    book = document_store.get('book-1')
    assert book is not None
    first_chunk = book.chunks[0]
    second_text = '第二本公开书籍记载了独立证据。'
    second_chunk_id = 'books:book-2:0'
    second_episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{second_chunk_id}'))
    second_hash = hashlib.sha256(second_text.encode()).hexdigest()
    second_locator = SourceLocator(
        kind='pdf_page', block_start=1, block_end=1, page_start=3, page_end=3
    )
    second_chunk = SimpleNamespace(
        **(
            vars(first_chunk)
            | {
                'chunk_id': second_chunk_id,
                'document_id': 'book-2',
                'text': second_text,
                'text_sha256': second_hash,
                'page_start': 3,
                'page_end': 3,
                'source_locators': (second_locator,),
            }
        )
    )
    second_document = SimpleNamespace(
        **(
            vars(book)
            | {
                'document_id': 'book-2',
                'title': 'Second public book',
                'file_name': 'second-book.pdf',
                'file_sha256': 'd' * 64,
                'chunks': [second_chunk],
            }
        )
    )
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    documents = {
        'book-1': book,
        'book-2': second_document,
        'restricted-book': restricted_book,
    }
    document_store.get = lambda document_id: documents.get(document_id)
    return second_episode_id, second_text


def save_relation_review_for_test(
    repository: BusinessRepository,
    graphiti: FakeGraphiti,
    document_store: Any,
    *,
    status: str = 'supported',
    edge_uuid: str = 'edge-1',
    fact: str = '实体甲与实体乙存在关系。',
    is_current: bool = True,
    reviewer: str = 'test-reviewer',
) -> None:
    references = []
    for episode_id in graphiti.edge_episode_ids:
        reference = verified_episode_reference(
            graphiti.episode_nodes[episode_id],
            document_store=document_store,
            graph_scope='books-graph',
            allowed_corpus_ids={'books'},
        )
        assert reference is not None
        references.append(reference)
    repository.save_graph_relation_review(
        graph_scope='books-graph',
        edge_uuid=edge_uuid,
        status=status,
        reviewer=reviewer,
        note='Reviewed against the source snapshot.',
        evidence_sha256=(
            relation_evidence_hash(
                fact,
                references,
                graph_scope='books-graph',
                edge_uuid=edge_uuid,
                edge_name=graphiti.edge_name,
                source_node_uuid=graphiti.source_node_uuid,
                target_node_uuid=graphiti.target_node_uuid,
            )
            if is_current
            else '0' * 64
        ),
    )


@pytest.fixture
def app_state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    samples = DatasetSampleRepository(repository)
    yield repository, samples, snapshot, task
    repository.close()


def test_dataset_sample_repository_initialization_does_not_commit_caller_transaction(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'sample-initialization.db'))
    try:
        repository._connection.execute('BEGIN IMMEDIATE')

        DatasetSampleRepository(repository)

        assert repository._connection.in_transaction
    finally:
        repository._connection.rollback()
        repository.close()


def test_dataset_export_repository_initialization_does_not_commit_caller_transaction(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'export-initialization.db'))
    try:
        repository._connection.execute('BEGIN IMMEDIATE')

        DatasetExportRepository(repository)

        assert repository._connection.in_transaction
    finally:
        repository._connection.rollback()
        repository.close()


def generation_request(snapshot) -> GenerationRequest:
    return GenerationRequest(
        scenario_id=snapshot.scenario_id,
        scenario_snapshot_version=snapshot.snapshot_version,
        question_count=1,
        coverage_goals=['关系识别'],
        think_template_version='think-v1',
        think_template='按步骤整理证据依据。',
        answer_template_version='answer-v1',
        answer_template='按训练公文结构生成答案。',
        instruction='仅使用给定图谱与场景信息。',
    )


def test_generation_request_requires_templates_according_to_include_think(app_state):
    _, _, snapshot, _ = app_state
    base = generation_request(snapshot).model_dump(mode='json')
    omitted_think = {
        key: value
        for key, value in base.items()
        if key not in {'think_template', 'think_template_version'}
    }

    with pytest.raises(ValidationError, match='think_template'):
        GenerationRequest.model_validate(omitted_think)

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

    disabled_omitted = GenerationRequest.model_validate({**omitted_think, 'include_think': False})
    assert disabled_omitted.include_think is False
    assert disabled_omitted.think_template is None
    assert disabled_omitted.think_template_version is None

    disabled_legacy = GenerationRequest.model_validate(
        {
            **base,
            'include_think': False,
            'think_template': '旧版思维模板。',
            'think_template_version': 'old-think-v1',
        }
    )
    assert disabled_legacy.think_template == '旧版思维模板。'

    for update in (
        {'answer_template': None},
        {'answer_template_version': None},
        {'answer_template': '   '},
        {'answer_template_version': '   '},
        {'think_template': None},
        {'think_template_version': None},
        {'think_template': '   '},
        {'think_template_version': '   '},
    ):
        with pytest.raises(ValidationError):
            GenerationRequest.model_validate({**base, 'include_think': False, **update})


def test_question_deduplication_normalizes_punctuation_and_compares_across_goals():
    unique, duplicate_count = _unique_questions(
        ['甲乙之间有什么关系？', '甲乙之间有什么关系。', '甲丙之间有什么关系？'],
        existing_questions=['甲乙之间有什么关系'],
    )

    assert unique == ['甲丙之间有什么关系？']
    assert duplicate_count == 2


def test_question_deduplication_applies_nfkc_before_comparison():
    unique, duplicate_count = _unique_questions(
        ['１＋１等于几？', '1+1等于几', '1+2等于几', '甲是谁', '甲是谁。']
    )

    assert unique == ['１＋１等于几？', '1+2等于几', '甲是谁']
    assert duplicate_count == 2


def test_question_deduplication_does_not_merge_similar_stems_with_different_entities():
    unique, duplicate_count = _unique_questions(
        ['甲公司与乙公司的合作关系是什么？', '甲公司与丙公司的合作关系是什么？']
    )

    assert unique == ['甲公司与乙公司的合作关系是什么？', '甲公司与丙公司的合作关系是什么？']
    assert duplicate_count == 0


def test_question_deduplication_does_not_merge_questions_with_different_numbers():
    unique, duplicate_count = _unique_questions(
        ['第1章讲了什么？', '第2章讲了什么？', '1+1', '1+2']
    )

    assert unique == ['第1章讲了什么？', '第2章讲了什么？', '1+1', '1+2']
    assert duplicate_count == 0


def test_question_deduplication_threshold_merges_filler_variants_only():
    unique, duplicate_count = _unique_questions(
        [
            '甲乙之间有什么关系',
            '甲乙之间有什么关系呢',
            '甲与乙的关系是什么',
            '甲与乙的关系有哪些',
        ]
    )

    assert unique == ['甲乙之间有什么关系', '甲与乙的关系是什么', '甲与乙的关系有哪些']
    assert duplicate_count == 1


@pytest.mark.parametrize(
    ('left', 'right'),
    [
        ('1+12等于几？', '11+2等于几？'),
        ('12.5是什么意思？', '125是什么意思？'),
        ('1+2等于几？', '1-2等于几？'),
        ('第12章讲了什么？', '第1章和第2章讲什么？'),
        ('比较 1 12 两个值', '比较 11 2 两个值'),
        ('2*(3+4) 等于几？', '2*3+4 等于几？'),
        ('3−1 等于几？', '31 等于几？'),
        ('值应 ≤ 2 吗？', '值应 ≥ 2 吗？'),
    ],
)
def test_question_deduplication_keeps_numeric_boundaries_and_operators(left, right):
    unique, duplicate_count = _unique_questions([left, right])

    assert unique == [left, right]
    assert duplicate_count == 0


def test_question_deduplication_still_merges_fullwidth_and_punctuation_variants():
    unique, duplicate_count = _unique_questions(
        [
            '１＋１等于几？',
            '1+1等于几。',
            '12.5是多少？',
            '12.5是多少',
            '２＊（３＋４）等于几？',
            '2 * (3 + 4) 等于几',
            '3−1 等于几？',
            '3 - 1 等于几',
        ]
    )

    assert unique == ['１＋１等于几？', '12.5是多少？', '２＊（３＋４）等于几？', '3−1 等于几？']
    assert duplicate_count == 4


def test_question_deduplicator_carries_history_across_coverage_goals():
    deduplicator = _QuestionDeduplicator(['甲乙之间有什么关系'])

    first, first_duplicates = deduplicator.deduplicate(
        ['甲乙之间有什么关系？', '甲丙之间有什么关系？']
    )
    deduplicator.remember(first)
    second, second_duplicates = deduplicator.deduplicate(
        ['甲丙之间有什么关系', '甲丁之间有什么关系？']
    )

    assert first == ['甲丙之间有什么关系？']
    assert first_duplicates == 1
    assert second == ['甲丁之间有什么关系？']
    assert second_duplicates == 1


def test_question_parser_requires_structured_json():
    with pytest.raises(ValueError, match='invalid JSON'):
        _parse_questions('问题一？\n问题二？')
    with pytest.raises(ValueError, match='JSON array'):
        _parse_questions('{"not_questions": []}')
    with pytest.raises(ValueError, match='must be text'):
        _parse_questions('[1]')

    assert _parse_questions('[" 问题一？ ", "问题二？"]') == ['问题一？', '问题二？']
    assert _parse_questions('{"questions": ["问题一？"]}') == ['问题一？']


def test_coverage_dimension_inventories_require_relation_and_document_identities():
    relation_only = EvidenceRef(
        kind='graph_edge',
        source_id='edge-relation-only',
        relation_name='relates_to',
        source_node_uuid='entity-a',
        target_node_uuid='entity-b',
        excerpt='fact',
    )
    source_only = EvidenceRef(
        kind='graph_edge',
        source_id='edge-source-only',
        document_id='book-1',
        excerpt='fact',
    )
    units = {
        'graph_edge:edge-relation-only': CoverageUnit(
            unit_id='graph_edge:edge-relation-only',
            unit_type='graph_edge',
            graph_scope='books-graph',
            source_id='edge-relation-only',
            label='fact',
            evidence_ref_sha256='0' * 64,
        ),
        'graph_edge:edge-source-only': CoverageUnit(
            unit_id='graph_edge:edge-source-only',
            unit_type='graph_edge',
            graph_scope='books-graph',
            source_id='edge-source-only',
            label='fact',
            evidence_ref_sha256='0' * 64,
        ),
    }

    relation_coverage, source_coverage = _coverage_dimension_inventories(
        ['goal'],
        {'goal': [relation_only, source_only]},
        units,
        set(),
    )

    assert [entry.relation_type for entry in relation_coverage] == ['relates_to']
    assert relation_coverage[0].candidate_unit_ids == ['graph_edge:edge-relation-only']
    assert relation_coverage[0].uncovered_unit_ids == ['graph_edge:edge-relation-only']
    assert [entry.document_id for entry in source_coverage] == ['book-1']
    assert source_coverage[0].candidate_unit_ids == ['graph_edge:edge-source-only']
    assert source_coverage[0].uncovered_unit_ids == ['graph_edge:edge-source-only']


def test_score_parser_requires_exact_dimensions_and_non_empty_rationale():
    assert _parse_score(
        '{"dimensions":{"quality":0.8},"rationale":" supported "}', {'quality'}
    ) == {'dimensions': {'quality': 0.8}, 'rationale': 'supported'}

    for response in (
        '{"dimensions":{},"rationale":"missing"}',
        '{"dimensions":{"quality":0.8,"extra":0.2},"rationale":"extra"}',
        '{"dimensions":{"quality":0.8},"rationale":"   "}',
        '{"dimensions":{"quality":0.8}}',
    ):
        with pytest.raises(ValueError, match='teacher model'):
            _parse_score(response, {'quality'})


@pytest.mark.asyncio
async def test_generation_uses_task_graph_scope_and_persists_provenance(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            assert 'training-area' in prompt
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))
    sample = samples.get(result.sample_ids[0])

    assert result.question_count == 1
    assert 'does not assert exhaustive' in result.coverage_note
    assert result.coverage[0].matched is True
    assert result.uncovered_goals == []
    assert result.stop_reason == 'question_budget_exhausted'
    assert graphiti.group_ids == [['books-graph'], ['books-graph']]
    assert sample is not None
    assert sample.status is DatasetStatus.NEEDS_REVIEW
    assert 'simulated' not in sample.metadata
    assert sample.provenance.model_id == 'test-model'
    assert sample.provenance.prompt_version.startswith('question.v1;think.think-v1.')
    assert set(sample.provenance.generation_stages) == {'question', 'think', 'answer'}
    assert sample.provenance.generation_stages['question'].parameters == {'temperature': 0.2}
    assert sample.provenance.generation_stages['think'].prompt_version.startswith('think-v1.')
    assert sample.provenance.generation_stages['answer'].prompt_version.startswith('answer-v1.')
    assert sample.provenance.graph_version.startswith('evidence-sha256:')
    graph_references = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ]
    expected_source_keys = [
        f'{reference.kind}:{reference.source_id}' for reference in graph_references
    ]
    expected_source_sha256 = _evidence_sha256(graph_references)
    assert sample.provenance.graph_version == f'evidence-sha256:{expected_source_sha256}'
    assert sample.metadata['stage_sources_version'] == 'stage-sources.v1'
    stage_sources = sample.metadata['stage_sources']
    assert set(stage_sources) == {'question', 'think', 'answer'}
    assert stage_sources['question']['prompt_version'] == 'question.v1'
    assert stage_sources['question']['goal'] == '关系识别'
    assert stage_sources['question']['budget'] == 1
    assert stage_sources['question']['source_keys'] == expected_source_keys
    assert stage_sources['question']['source_sha256'] == expected_source_sha256
    assert stage_sources['think']['prompt_version'].startswith('think-v1.')
    assert stage_sources['think']['source_keys'] == expected_source_keys
    assert stage_sources['think']['source_sha256'] == expected_source_sha256
    assert 'goal' not in stage_sources['think']
    assert 'budget' not in stage_sources['think']
    assert stage_sources['answer']['prompt_version'].startswith('answer-v1.')
    assert stage_sources['answer']['source_keys'] == expected_source_keys
    assert stage_sources['answer']['source_sha256'] == expected_source_sha256
    serialized_stage_sources = json.dumps(stage_sources, ensure_ascii=False)
    assert CHUNK_TEXT not in serialized_stage_sources
    assert '实体甲与实体乙存在关系。' not in serialized_stage_sources
    assert 'excerpt' not in serialized_stage_sources
    assert sample.metadata['think_template_snapshot'] == '按步骤整理证据依据。'
    assert any(ref.document_id == 'book-1' and ref.page_start == 8 for ref in sample.evidence)
    assert sample.metadata['scenario_evidence_version'] == 'snapshot-fields.v2'
    assert {ref.field_path for ref in sample.evidence if ref.kind == 'scenario_field'} == {
        ref.field_path for ref in scenario_field_evidence(snapshot)
    }
    assert all(
        ref.source_title == 'Public book' for ref in sample.evidence if ref.kind != 'scenario_field'
    )
    assert repository.get_task(task.task_id).status is TaskStatus.REVIEW


@pytest.mark.asyncio
async def test_generation_bounds_large_scenario_field_evidence(app_state):
    repository, samples, _, _ = app_state
    huge = '态势' * 20_000
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Large scenario sample',
            initial_situation={'situation': huge},
            forces=[{'unit': 'training-unit'}],
        )
    )
    publish_template_for_test(repository, template)
    snapshot = repository.create_snapshot(
        ScenarioInstanceCreate(
            template_id=template.template_id,
            template_version=template.version,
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
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    scenario_references = [ref for ref in sample.evidence if ref.kind == 'scenario_field']
    assert scenario_references == scenario_field_evidence(snapshot)
    assert all(len(ref.excerpt) <= SCENARIO_FIELD_EXCERPT_LIMIT for ref in scenario_references)
    assert any(
        ref.excerpt.endswith(SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK) for ref in scenario_references
    )


@pytest.mark.asyncio
async def test_generation_compares_existing_questions_in_the_authorized_scope(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    samples.create_many([approved_sample('earlier-task', snapshot=snapshot)])
    outputs = iter(['["模拟问题？", "新的问题？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.duplicate_question_count == 1
    assert result.question_count == 1
    stored = samples.get(result.sample_ids[0])
    assert stored is not None
    assert stored.question == '新的问题？'


@pytest.mark.asyncio
async def test_generation_ignores_existing_questions_from_other_corpora(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()

    class OtherCorpusDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            if document_id == 'book-2':
                return SimpleNamespace(
                    document_id='book-2', group_id='books-graph', corpus_id='other'
                )
            return super().get(document_id)

    other_corpus_store = OtherCorpusDocumentStore()
    save_relation_review_for_test(repository, graphiti, other_corpus_store)
    existing = approved_sample('earlier-task', snapshot=snapshot)
    samples.create_many(
        [
            existing.model_copy(
                update={
                    'evidence': [
                        reference.model_copy(update={'document_id': 'book-2'})
                        if reference.document_id == 'book-1'
                        else reference
                        for reference in existing.evidence
                    ],
                }
            )
        ]
    )
    outputs = iter(['["模拟问题？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, other_corpus_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.duplicate_question_count == 0
    assert result.question_count == 1
    stored = samples.get(result.sample_ids[0])
    assert stored is not None
    assert stored.question == '模拟问题？'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'metadata_update',
    [
        pytest.param({'graph_scope': 'other-graph'}, id='other-graph-scope'),
        pytest.param({}, id='legacy-without-graph-scope'),
    ],
)
async def test_generation_ignores_unverifiable_existing_sample_scopes(app_state, metadata_update):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    existing = approved_sample('earlier-task', snapshot=snapshot)
    metadata = {**existing.metadata, **metadata_update}
    if not metadata_update:
        metadata.pop('graph_scope', None)
    samples.create_many([existing.model_copy(update={'metadata': metadata})])
    outputs = iter(['["模拟问题？"]', '依据图谱证据整理。', '模拟分析结果。'])

    async def llm_call(prompt: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.duplicate_question_count == 0
    assert result.question_count == 1


@pytest.mark.asyncio
async def test_generation_without_think_skips_think_stage_and_provenance(app_state, monkeypatch):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '仅依据证据生成的回答。'])
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    task_statuses: list[TaskStatus] = []
    original_update_task = repository.update_task

    def record_update_task(task_id, status, progress, error=None):
        task_statuses.append(status)
        return original_update_task(task_id, status, progress, error)

    monkeypatch.setattr(repository, 'update_task', record_update_task)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        generation_parameters=GenerationModelParameters(temperature=0.7),
    )
    request = generation_request(snapshot).model_copy(update={'include_think': False})

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert len(prompts) == 2
    assert all('按步骤整理证据依据。' not in prompt for prompt in prompts)
    assert TaskStatus.THINK_GENERATION not in task_statuses
    assert TaskStatus.ANSWER_GENERATION in task_statuses
    assert sample is not None
    assert sample.think is None
    assert sample.metadata['include_think'] is False
    assert sample.provenance.prompt_version.startswith('question.v1;answer.answer-v1.')
    assert 'think' not in sample.provenance.prompt_version
    stages = sample.provenance.generation_stages
    assert set(stages) == {'question', 'answer'}
    assert 'think' not in stages
    assert stages['question'].model_id == 'test-model'
    assert stages['question'].prompt_version == 'question.v1'
    assert stages['question'].parameters == {'temperature': 0.7}
    assert stages['answer'].model_id == 'test-model'
    assert stages['answer'].prompt_version.startswith('answer-v1.')
    assert stages['answer'].parameters == {'temperature': 0.7}
    assert sample.metadata['stage_sources_version'] == 'stage-sources.v1'
    stage_sources = sample.metadata['stage_sources']
    assert set(stage_sources) == {'question', 'answer'}
    assert stage_sources['question']['goal'] == '关系识别'
    assert stage_sources['question']['budget'] == 1
    graph_references = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ]
    expected_source_keys = [
        f'{reference.kind}:{reference.source_id}' for reference in graph_references
    ]
    expected_source_sha256 = _evidence_sha256(graph_references)
    assert stage_sources['question']['source_keys'] == expected_source_keys
    assert stage_sources['question']['source_sha256'] == expected_source_sha256
    assert stage_sources['answer']['source_keys'] == expected_source_keys
    assert stage_sources['answer']['source_sha256'] == expected_source_sha256
    assert sample.provenance.graph_version == f'evidence-sha256:{expected_source_sha256}'


@pytest.mark.asyncio
@pytest.mark.parametrize('omit_think_template_fields', [True, False])
async def test_generation_without_think_omitted_template_fields_are_not_used_or_persisted(
    app_state, omit_think_template_fields
):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["实体甲与实体乙有什么关系？"]', '仅依据证据生成的回答。'])
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return next(outputs)

    unused_think_template = '旧版未使用的思维模板。'
    unused_think_version = 'think-unused-v9'
    payload = generation_request(snapshot).model_dump(mode='json')
    payload['include_think'] = False
    if omit_think_template_fields:
        del payload['think_template']
        del payload['think_template_version']
    else:
        payload.update(
            {
                'think_template': unused_think_template,
                'think_template_version': unused_think_version,
            }
        )
    request = GenerationRequest.model_validate(payload)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), request)
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    assert len(prompts) == 2
    assert all(unused_think_template not in prompt for prompt in prompts)
    assert sample.think is None
    assert sample.metadata['include_think'] is False
    assert 'think_template_version' not in sample.metadata
    assert 'think_template_snapshot' not in sample.metadata
    assert sample.metadata['answer_template_version'] == 'answer-v1'
    assert sample.metadata['answer_template_snapshot'] == '按训练公文结构生成答案。'
    assert set(sample.provenance.generation_stages) == {'question', 'answer'}
    assert set(sample.metadata['stage_sources']) == {'question', 'answer'}
    assert sample.provenance.prompt_version.startswith('question.v1;answer.answer-v1.')
    serialized = json.dumps(sample.model_dump(mode='json'), ensure_ascii=False)
    for unused in (
        unused_think_template,
        unused_think_version,
        hashlib.sha256(unused_think_template.encode()).hexdigest(),
    ):
        assert unused not in serialized


@pytest.mark.asyncio
async def test_generation_copies_source_declarations_to_graph_edge_evidence(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    declarations = {
        'author': 'Public Author',
        'source_url': 'https://example.test/public-book',
        'authorization_note': 'Approved for training data preparation.',
        'usage_note': 'Internal evaluation only.',
    }
    base_get = document_store.get

    def get_document_with_declarations(document_id):
        document = base_get(document_id)
        if document is None:
            return None
        return SimpleNamespace(**(vars(document) | declarations))

    document_store.get = get_document_with_declarations
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["受证据支持的问题？"]', '依据图谱证据整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))
    sample = samples.get(result.sample_ids[0])

    assert sample is not None
    graph_edge = next(reference for reference in sample.evidence if reference.kind == 'graph_edge')
    episode = next(reference for reference in sample.evidence if reference.kind == 'episode')
    for reference in (graph_edge, episode):
        assert reference.author == declarations['author']
        assert reference.source_url == declarations['source_url']
        assert reference.authorization_note == declarations['authorization_note']
        assert reference.usage_note == declarations['usage_note']


@pytest.mark.asyncio
async def test_generation_rejects_conflicting_question_and_answer_evidence_sources(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    base_get = document_store.get
    current_author = 'First Author'

    def get_document_with_variant(document_id):
        document = base_get(document_id)
        if document is None:
            return None
        return SimpleNamespace(**(vars(document) | {'author': current_author}))

    document_store.get = get_document_with_variant
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["受证据支持的问题？"]', '依据图谱证据整理。', '形成回答。'])

    async def llm_call(prompt: str) -> str:
        nonlocal current_author
        if '生成训练样本问题' in prompt:
            current_author = 'Second Author'
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    with pytest.raises(ValueError, match='conflicting evidence'):
        await service.generate(str(task.task_id), generation_request(snapshot))
    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
async def test_generation_records_question_goal_budget_and_ordered_stage_sources_per_sample(
    app_state,
):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(
        [
            '["目标甲问题一？", "目标甲问题二？"]',
            '["目标乙问题？"]',
            '分析甲一。',
            '回答甲一。',
            '分析甲二。',
            '回答甲二。',
            '分析乙。',
            '回答乙。',
        ]
    )

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['目标甲', '目标乙'], 'question_count': 3}
    )

    result = await service.generate(str(task.task_id), request)
    samples_by_question = {
        sample.question: sample for sample in samples.list(task_id=str(task.task_id))
    }

    assert result.question_count == 3
    assert samples_by_question['目标甲问题一？'].metadata['stage_sources']['question'] == {
        'prompt_version': 'question.v1',
        'source_keys': ['graph_edge:edge-1', f'episode:{EPISODE_ID}'],
        'source_sha256': _evidence_sha256(
            [
                reference
                for reference in samples_by_question['目标甲问题一？'].evidence
                if reference.kind != 'scenario_field'
            ]
        ),
        'goal': '目标甲',
        'budget': 2,
    }
    assert (
        samples_by_question['目标甲问题二？'].metadata['stage_sources']['question']['budget'] == 2
    )
    assert (
        samples_by_question['目标乙问题？'].metadata['stage_sources']['question']['goal']
        == '目标乙'
    )
    assert samples_by_question['目标乙问题？'].metadata['stage_sources']['question']['budget'] == 1
    for sample in samples_by_question.values():
        graph_references = [
            reference for reference in sample.evidence if reference.kind != 'scenario_field'
        ]
        expected_source_keys = [
            f'{reference.kind}:{reference.source_id}' for reference in graph_references
        ]
        expected_source_sha256 = _evidence_sha256(graph_references)
        stage_sources = sample.metadata['stage_sources']
        assert stage_sources['question']['source_keys'] == expected_source_keys
        assert stage_sources['question']['source_sha256'] == expected_source_sha256
        assert stage_sources['answer']['source_keys'] == expected_source_keys
        assert stage_sources['answer']['source_sha256'] == expected_source_sha256


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('include_think', 'outputs', 'message'),
    [
        (True, ['["问题？"]', '   '], 'think-generation model returned empty content'),
        (
            True,
            ['["问题？"]', '分析内容。', '   '],
            'answer-generation model returned empty content',
        ),
        (False, ['["问题？"]', '   '], 'answer-generation model returned empty content'),
    ],
)
async def test_generation_rejects_empty_enabled_content(app_state, include_think, outputs, message):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    responses = iter(outputs)

    async def llm_call(_: str) -> str:
        return next(responses)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(update={'include_think': include_think})

    with pytest.raises(ValueError, match=message):
        await service.generate(str(task.task_id), request)
    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'is_current', 'reviewer'),
    [
        (None, True, 'test-reviewer'),
        ('unsupported', True, 'test-reviewer'),
        ('partially_supported', True, 'test-reviewer'),
        ('unsupported', False, 'test-reviewer'),
        ('supported', False, 'test-reviewer'),
        ('supported', True, ''),
        ('supported', True, '   '),
    ],
)
async def test_generation_requires_current_supported_graph_review(
    app_state, status, is_current, reviewer
):
    repository, samples, snapshot, task = app_state
    document_store = FakeDocumentStore()
    if status is not None:
        save_relation_review_for_test(
            repository,
            FakeGraphiti(),
            document_store,
            status=status,
            is_current=is_current,
            reviewer=reviewer,
        )
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(),
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.FAILED
    assert result.stop_reason == 'no_verified_graph_evidence'
    assert result.sample_ids == []
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('include_supplemental_episode', [True, False])
async def test_retrieval_loads_missing_episode_sources_for_cross_document_relations(
    app_state, include_supplemental_episode
):
    repository, samples, _, _ = app_state
    first_store = FakeDocumentStore()
    first_document = first_store.get('book-1')
    assert first_document is not None
    first_chunk = first_document.chunks[0]
    second_text = '第二本书也记载了实体甲与实体乙之间的关系。'
    second_chunk_id = 'books:book-2:0'
    second_episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{second_chunk_id}'))
    second_hash = hashlib.sha256(second_text.encode()).hexdigest()
    second_locator = SourceLocator(
        kind='pdf_page',
        block_start=1,
        block_end=1,
        page_start=3,
        page_end=3,
    )
    second_chunk = SimpleNamespace(
        **(
            vars(first_chunk)
            | {
                'chunk_id': second_chunk_id,
                'document_id': 'book-2',
                'text': second_text,
                'text_sha256': second_hash,
                'page_start': 3,
                'page_end': 3,
                'source_locators': (second_locator,),
            }
        )
    )
    second_document = SimpleNamespace(
        **(
            vars(first_document)
            | {
                'document_id': 'book-2',
                'title': 'Second public book',
                'file_name': 'second-book.pdf',
                'file_sha256': 'd' * 64,
                'chunks': [second_chunk],
            }
        )
    )
    document_store = first_store
    documents = {'book-1': first_document, 'book-2': second_document}

    def get_document(document_id: str) -> SimpleNamespace | None:
        return documents.get(document_id)

    document_store.get = get_document
    graphiti = FakeGraphiti()
    graphiti.edge_episode_ids = [EPISODE_ID, second_episode_id]
    if include_supplemental_episode:
        graphiti.episode_nodes[second_episode_id] = FakeGraphiti._episode(
            second_episode_id, 'book-2', second_text
        )
        save_relation_review_for_test(repository, graphiti, document_store)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', '跨文档关系', limit=10)

    assert graphiti.requested_episode_ids == [second_episode_id]
    relations = [reference for reference in evidence if reference.kind == 'graph_edge']
    if include_supplemental_episode:
        source_episodes = [reference for reference in evidence if reference.kind == 'episode']
        assert len(relations) == 1
        assert relations[0].episode_source_ids == (EPISODE_ID, second_episode_id)
        assert {reference.document_id for reference in source_episodes} == {'book-1', 'book-2'}
    else:
        assert relations == []
        assert evidence == []


@pytest.mark.asyncio
async def test_generation_omits_relation_from_another_scope_with_accessible_episode(app_state):
    repository, samples, _, _ = app_state

    class ForeignScopeGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            result.edges[0].group_id = 'restricted-graph'
            return result

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=ForeignScopeGraph(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-scope relation', limit=10)

    assert all(reference.kind != 'graph_edge' for reference in evidence)


@pytest.mark.asyncio
async def test_generation_recovers_authorized_evidence_after_restricted_top_candidate(app_state):
    repository, samples, _, _ = app_state

    class RankedGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            self.search_limit = limit
            restricted_id = 'restricted-episode'
            self.episode_nodes[restricted_id] = self._episode(
                restricted_id, 'restricted-book', 'Restricted source text'
            )
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='restricted-edge',
                        group_id='books-graph',
                        fact='Restricted corpus relation',
                        name=self.edge_name,
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[restricted_id],
                    ),
                    SimpleNamespace(
                        uuid='edge-1',
                        group_id='books-graph',
                        fact='实体甲与实体乙存在关系。',
                        name=self.edge_name,
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[EPISODE_ID],
                    ),
                ],
                episodes=[self.episode_nodes[restricted_id], self.episode_nodes[EPISODE_ID]],
            )

    graphiti = RankedGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_store.get = lambda document_id: (
        restricted_book if document_id == 'restricted-book' else get_document(document_id)
    )
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-corpus relation', limit=1)

    assert graphiti.search_limit == 4
    assert {reference.source_id for reference in evidence} == {'edge-1', EPISODE_ID}
    assert {reference.document_id for reference in evidence} == {'book-1'}
    assert all('Restricted' not in reference.excerpt for reference in evidence)


@pytest.mark.asyncio
async def test_generation_expands_saturated_candidates_until_authorized_evidence(app_state):
    repository, samples, _, _ = app_state

    class SaturatedGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            restricted_edges = []
            restricted_episodes = []
            for index in range(100):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                restricted_episodes.append(episode)
                restricted_edges.append(
                    SimpleNamespace(
                        uuid=f'restricted-edge-{index}',
                        group_id='books-graph',
                        fact=f'Restricted relation {index}',
                        name=self.edge_name,
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[episode_id],
                    )
                )
            authorized_edge = SimpleNamespace(
                uuid='edge-1',
                group_id='books-graph',
                fact='实体甲与实体乙存在关系。',
                name=self.edge_name,
                source_node_uuid=SOURCE_NODE_UUID,
                target_node_uuid=TARGET_NODE_UUID,
                episodes=[EPISODE_ID],
            )
            edges = (restricted_edges + [authorized_edge])[:limit]
            episode_ids = {episode_id for edge in edges for episode_id in edge.episodes}
            episodes = [
                self.episode_nodes[episode_id]
                for episode_id in episode_ids
                if episode_id in self.episode_nodes
            ]
            return SimpleNamespace(edges=edges, episodes=episodes)

    graphiti = SaturatedGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_store.get = lambda document_id: (
        restricted_book if document_id == 'restricted-book' else get_document(document_id)
    )
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-corpus relation', limit=1)

    assert graphiti.search_limits == [4, 8, 16, 32, 64, 128]
    assert {reference.source_id for reference in evidence} == {'edge-1', EPISODE_ID}
    assert {reference.document_id for reference in evidence} == {'book-1'}
    assert all('Restricted' not in reference.excerpt for reference in evidence)


@pytest.mark.asyncio
async def test_generation_expands_saturated_standalone_episode_candidates(app_state):
    repository, samples, _, _ = app_state

    class SaturatedStandaloneEpisodesGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            episodes = []
            for index in range(100):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                episodes.append(episode)
            episodes.append(self.episode_nodes[EPISODE_ID])
            return SimpleNamespace(edges=[], episodes=episodes[:limit])

    graphiti = SaturatedStandaloneEpisodesGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    assert book is not None
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_store.get = lambda document_id: (
        restricted_book if document_id == 'restricted-book' else get_document(document_id)
    )
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-corpus episodes', limit=1)

    assert graphiti.search_limits == [4, 8, 16, 32, 64, 128]
    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('episode', EPISODE_ID)
    ]
    assert {reference.document_id for reference in evidence} == {'book-1'}
    assert all('Restricted' not in reference.excerpt for reference in evidence)


@pytest.mark.asyncio
async def test_generation_stops_standalone_episode_expansion_when_authorized_limit_met(app_state):
    repository, samples, _, _ = app_state

    class MixedStandaloneEpisodesGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            restricted = []
            for index in range(100):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                restricted.append(episode)
            episodes = [*restricted[:4], self.episode_nodes[EPISODE_ID], *restricted[4:]]
            return SimpleNamespace(edges=[], episodes=episodes[:limit])

    graphiti = MixedStandaloneEpisodesGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    assert book is not None
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_store.get = lambda document_id: (
        restricted_book if document_id == 'restricted-book' else get_document(document_id)
    )
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'cross-corpus episodes', limit=1)

    assert graphiti.search_limits == [4, 8]
    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('episode', EPISODE_ID)
    ]


@pytest.mark.asyncio
async def test_generation_expands_mixed_blocked_relation_episode_window(app_state):
    repository, samples, _, _ = app_state
    document_store = FakeDocumentStore()
    authorized_episode_id, second_book_text = configure_mixed_document_store(document_store)

    class MixedBlockedStandaloneGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            restricted = []
            for index in range(100):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                restricted.append(episode)
            self.episode_nodes[authorized_episode_id] = self._episode(
                authorized_episode_id, 'book-2', second_book_text
            )
            episodes = [
                self.episode_nodes[EPISODE_ID],
                restricted[0],
                restricted[1],
                restricted[2],
                self.episode_nodes[authorized_episode_id],
                *restricted[3:],
            ]
            blocked_edge = SimpleNamespace(
                uuid='blocked-edge',
                group_id='books-graph',
                fact='未经复核的关系。',
                name=self.edge_name,
                source_node_uuid=self.source_node_uuid,
                target_node_uuid=self.target_node_uuid,
                episodes=[EPISODE_ID],
            )
            return SimpleNamespace(edges=[blocked_edge], episodes=episodes[:limit])

    graphiti = MixedBlockedStandaloneGraph()
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'mixed blocked episode', limit=1)

    assert graphiti.search_limits == [4, 8]
    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('episode', authorized_episode_id)
    ]
    assert all(reference.document_id == 'book-2' for reference in evidence)


@pytest.mark.asyncio
async def test_retrieval_keeps_disappeared_blocked_relation_episode_out_of_standalone_evidence(
    app_state,
):
    repository, samples, _, _ = app_state
    document_store = FakeDocumentStore()
    authorized_episode_id, second_book_text = configure_mixed_document_store(document_store)

    class DriftingEdgeRankingGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            restricted = []
            for index in range(100):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                restricted.append(episode)
            self.episode_nodes[authorized_episode_id] = self._episode(
                authorized_episode_id, 'book-2', second_book_text
            )
            episodes = [
                self.episode_nodes[EPISODE_ID],
                restricted[0],
                restricted[1],
                restricted[2],
                self.episode_nodes[authorized_episode_id],
                *restricted[3:],
            ]
            blocked_edge = SimpleNamespace(
                uuid='blocked-edge',
                group_id='books-graph',
                fact='未经复核的关系。',
                name=self.edge_name,
                source_node_uuid=self.source_node_uuid,
                target_node_uuid=self.target_node_uuid,
                episodes=[EPISODE_ID],
            )
            edges = [blocked_edge] if limit < 8 else []
            return SimpleNamespace(edges=edges, episodes=episodes[:limit])

    graphiti = DriftingEdgeRankingGraph()
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'drifting blocked relation', limit=1)

    assert graphiti.search_limits == [4, 8]
    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('episode', authorized_episode_id)
    ]
    assert all(reference.source_id != EPISODE_ID for reference in evidence)


@pytest.mark.asyncio
async def test_retrieval_does_not_count_duplicate_direct_episode_uuids_toward_saturation(
    app_state,
):
    repository, samples, _, _ = app_state
    document_store = FakeDocumentStore()
    configure_mixed_document_store(document_store)

    class DuplicateDirectEpisodesGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            restricted = []
            for index in range(6):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                restricted.append(episode)
            episodes = [
                self.episode_nodes[EPISODE_ID],
                self.episode_nodes[EPISODE_ID],
                *restricted,
            ]
            if limit >= 16:
                episodes.append(self.episode_nodes[EPISODE_ID])
            return SimpleNamespace(edges=[], episodes=episodes[:limit])

    graphiti = DuplicateDirectEpisodesGraph()
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'duplicate direct episodes', limit=2)

    assert graphiti.search_limits == [8]
    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('episode', EPISODE_ID)
    ]


@pytest.mark.asyncio
async def test_retrieval_keeps_blocked_relation_episode_out_of_standalone_evidence(app_state):
    repository, samples, _, _ = app_state
    graphiti = FakeGraphiti()
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'unreviewed relation', limit=10)

    assert evidence == []


@pytest.mark.asyncio
async def test_retrieval_batches_relation_source_lookups_in_stable_unique_order(app_state):
    repository, samples, _, _ = app_state
    missing_ids = [f'missing-{index}' for index in range(30)]

    class ManyMissingSourcesGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            self.group_ids.append(group_ids)
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='edge-missing',
                        group_id='books-graph',
                        fact='关系来源缺失。',
                        name=self.edge_name,
                        source_node_uuid=self.source_node_uuid,
                        target_node_uuid=self.target_node_uuid,
                        episodes=[*missing_ids, 'missing-0', 'missing-7'],
                    ),
                    SimpleNamespace(
                        uuid='edge-1',
                        group_id='books-graph',
                        fact='实体甲与实体乙存在关系。',
                        name=self.edge_name,
                        source_node_uuid=self.source_node_uuid,
                        target_node_uuid=self.target_node_uuid,
                        episodes=[EPISODE_ID],
                    ),
                ],
                episodes=[self.episode_nodes[EPISODE_ID]],
            )

    graphiti = ManyMissingSourcesGraph()
    batches: list[list[str]] = []
    get_episodes = graphiti.get_episodes

    async def record_batches(uuids, group_id):
        batches.append(list(uuids))
        return await get_episodes(uuids, group_id)

    graphiti.nodes.episode.get_by_uuids = record_batches
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'many missing sources', limit=10)

    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('graph_edge', 'edge-1'),
        ('episode', EPISODE_ID),
    ]
    assert graphiti.requested_episode_ids == missing_ids
    assert batches == [missing_ids[:25], missing_ids[25:]]


@pytest.mark.asyncio
async def test_retrieval_validates_looked_up_episode_ids_and_scope(app_state):
    repository, samples, _, _ = app_state

    class RogueLookupGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            self.group_ids.append(group_ids)
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='edge-missing',
                        group_id='books-graph',
                        fact='关系来源缺失。',
                        name=self.edge_name,
                        source_node_uuid=self.source_node_uuid,
                        target_node_uuid=self.target_node_uuid,
                        episodes=['missing-episode'],
                    )
                ],
                episodes=[self.episode_nodes[EPISODE_ID]],
            )

        async def get_episodes(self, uuids, group_id):
            self.requested_episode_ids.extend(uuids)
            rogue_unrequested = self._episode(EPISODE_ID, 'book-1', CHUNK_TEXT)
            rogue_unrequested.group_id = 'restricted-graph'
            wrong_scope_requested = self._episode('missing-episode', 'book-1', CHUNK_TEXT)
            wrong_scope_requested.group_id = 'restricted-graph'
            return [rogue_unrequested, wrong_scope_requested]

    graphiti = RogueLookupGraph()
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'rogue lookup', limit=10)

    assert graphiti.requested_episode_ids == ['missing-episode']
    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('episode', EPISODE_ID)
    ]


@pytest.mark.asyncio
async def test_retrieval_keeps_evidenced_relation_when_missing_source_lookup_fails(app_state):
    repository, samples, _, _ = app_state

    class FailingLookupGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            self.group_ids.append(group_ids)
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='edge-missing',
                        group_id='books-graph',
                        fact='关系来源缺失。',
                        name=self.edge_name,
                        source_node_uuid=self.source_node_uuid,
                        target_node_uuid=self.target_node_uuid,
                        episodes=['missing-episode'],
                    ),
                    SimpleNamespace(
                        uuid='edge-1',
                        group_id='books-graph',
                        fact='实体甲与实体乙存在关系。',
                        name=self.edge_name,
                        source_node_uuid=self.source_node_uuid,
                        target_node_uuid=self.target_node_uuid,
                        episodes=[EPISODE_ID],
                    ),
                ],
                episodes=[self.episode_nodes[EPISODE_ID]],
            )

        async def get_episodes(self, uuids, group_id):
            self.requested_episode_ids.extend(uuids)
            raise NodeNotFoundError(uuids[0])

    graphiti = FailingLookupGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'missing lookup', limit=10)

    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('graph_edge', 'edge-1'),
        ('episode', EPISODE_ID),
    ]
    assert all('缺失' not in reference.excerpt for reference in evidence)


@pytest.mark.asyncio
async def test_retrieval_checks_cancellation_between_relation_source_batches(app_state):
    repository, samples, _, _ = app_state
    missing_ids = [f'missing-{index}' for index in range(26)]

    class ManyMissingSourcesGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            self.group_ids.append(group_ids)
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='edge-missing',
                        group_id='books-graph',
                        fact='关系来源缺失。',
                        name=self.edge_name,
                        source_node_uuid=self.source_node_uuid,
                        target_node_uuid=self.target_node_uuid,
                        episodes=missing_ids,
                    )
                ],
                episodes=[],
            )

    graphiti = ManyMissingSourcesGraph()
    batches: list[list[str]] = []
    cancelled = False

    async def lookup(uuids, group_id):
        batches.append(list(uuids))
        nonlocal cancelled
        cancelled = True
        return []

    def check_cancelled():
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    graphiti.nodes.episode.get_by_uuids = lookup
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
        check_cancelled=check_cancelled,
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service._retrieve('books-graph', 'many missing sources', limit=10)
    assert batches == [missing_ids[:25]]


@pytest.mark.asyncio
async def test_retrieval_avoids_repeating_lookups_and_verification_across_expansion(app_state):
    repository, samples, _, _ = app_state

    class MixedSourceExpansionGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.search_limits = []

        async def search(self, *, group_ids, query, scope, limit):
            self.search_limits.append(limit)
            episodes = []
            for index in range(4):
                episode_id = f'restricted-episode-{index}'
                episode = self._episode(episode_id, 'restricted-book', f'Restricted source {index}')
                self.episode_nodes[episode_id] = episode
                episodes.append(episode)
            if limit >= 8:
                episodes.append(self.episode_nodes[EPISODE_ID])
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='edge-missing',
                        group_id='books-graph',
                        fact='关系来源缺失。',
                        name=self.edge_name,
                        source_node_uuid=self.source_node_uuid,
                        target_node_uuid=self.target_node_uuid,
                        episodes=['missing-episode'],
                    )
                ],
                episodes=episodes,
            )

    graphiti = MixedSourceExpansionGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    assert book is not None
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_calls: list[str] = []

    def get_document_with_count(document_id: str) -> SimpleNamespace | None:
        document_calls.append(document_id)
        if document_id == 'restricted-book':
            return restricted_book
        return get_document(document_id)

    document_store.get = get_document_with_count
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    evidence = await service._retrieve('books-graph', 'mixed sources', limit=1)

    assert graphiti.search_limits == [4, 8]
    assert graphiti.requested_episode_ids == ['missing-episode']
    assert document_calls.count('restricted-book') == 4
    assert document_calls.count('book-1') == 1
    assert [(reference.kind, reference.source_id) for reference in evidence] == [
        ('episode', EPISODE_ID)
    ]


@pytest.mark.asyncio
async def test_retrieval_checks_cancellation_after_loading_relation_sources(app_state):
    repository, samples, _, _ = app_state
    graphiti = FakeGraphiti()
    graphiti.edge_episode_ids = [EPISODE_ID, 'missing-episode']
    cancelled = False
    get_episodes = graphiti.nodes.episode.get_by_uuids

    async def cancel_after_source_lookup(uuids, group_id):
        nonlocal cancelled
        episodes = await get_episodes(uuids, group_id)
        cancelled = True
        return episodes

    def check_cancelled():
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    graphiti.nodes.episode.get_by_uuids = cancel_after_source_lookup
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
        check_cancelled=check_cancelled,
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service._retrieve('books-graph', '跨文档关系', limit=10)


@pytest.mark.asyncio
async def test_generation_reports_every_goal_when_no_verified_evidence_exists(app_state):
    repository, samples, snapshot, task = app_state
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(with_evidence=False),
        document_store=cast(DocumentStore, FakeDocumentStore()),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['goal-a', 'goal-b'], 'question_count': 2}
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.FAILED
    assert result.sample_ids == []
    assert result.question_count == 0
    assert result.retrieved_evidence_count == 0
    assert result.coverage_goals == ['goal-a', 'goal-b']
    assert [coverage.status for coverage in result.coverage] == ['no_evidence', 'no_evidence']
    assert result.uncovered_goals == ['goal-a', 'goal-b']
    assert result.stop_reason == 'no_verified_graph_evidence'
    assert result.candidate_coverage_units == []
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == []
    assert result.coverage_exhaustive is False
    assert 'no samples were stored' in result.coverage_note.lower()
    failed_task = repository.get_task(task.task_id)
    assert failed_task.status is TaskStatus.FAILED
    assert (
        failed_task.error
        == make_generation_diagnostic(
            GEN_NO_COVERAGE_EVIDENCE,
            stage=STAGE_GRAPH_RETRIEVAL,
            task_id=str(task.task_id),
        ).public_message()
    )
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('model_response', ['[]', '["   ", ""]'])
async def test_generation_reports_no_usable_questions_with_matched_and_unmatched_goals(
    app_state, monkeypatch, model_response
):
    repository, samples, snapshot, task = app_state

    class MixedGoalGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('unmatched goal'):
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    graphiti = MixedGoalGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return model_response

    task_updates: list[tuple[TaskStatus, int, str | None]] = []
    original_update_task = repository.update_task

    def record_update_task(task_id, status, progress, error=None):
        task_updates.append((status, progress, error))
        return original_update_task(task_id, status, progress, error)

    def fail_create_many(*args, **kwargs):
        raise AssertionError('create_many must not be called')

    monkeypatch.setattr(repository, 'update_task', record_update_task)
    monkeypatch.setattr(samples, 'create_many', fail_create_many)
    progress_events: list[tuple[str, int, dict[str, Any] | None]] = []
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        on_progress=lambda stage, progress, detail: progress_events.append(
            (stage, progress, detail)
        ),
    )
    request = generation_request(snapshot).model_copy(
        update={
            'coverage_goals': ['matched goal', 'unmatched goal'],
            'question_count': 2,
        }
    )

    result = await service.generate(str(task.task_id), request)

    assert len(prompts) == 1
    assert '生成训练样本问题' in prompts[0]
    assert result.status is TaskStatus.FAILED
    assert result.sample_ids == []
    assert result.question_count == 0
    assert result.retrieved_evidence_count == 0
    assert result.duplicate_question_count == 0
    assert result.unsupported_question_count == 0
    assert result.coverage_goals == ['matched goal', 'unmatched goal']
    assert result.uncovered_goals == ['matched goal', 'unmatched goal']
    assert result.stop_reason == 'no_usable_questions'
    assert [item.goal for item in result.coverage] == ['matched goal', 'unmatched goal']
    assert [item.matched for item in result.coverage] == [True, False]
    assert [item.status for item in result.coverage] == ['no_questions', 'no_evidence']
    matched, unmatched = result.coverage
    assert matched.evidence_count == 2
    assert matched.generated_question_count == 0
    assert matched.duplicate_question_count == 0
    assert matched.unsupported_question_count == 0
    assert matched.supported_sample_count == 0
    assert matched.candidate_coverage_unit_ids == ['graph_edge:edge-1']
    assert matched.covered_coverage_unit_ids == []
    assert matched.uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    assert unmatched.evidence_count == 0
    assert unmatched.generated_question_count == 0
    assert unmatched.candidate_coverage_unit_ids == []
    assert unmatched.covered_coverage_unit_ids == []
    assert unmatched.uncovered_coverage_unit_ids == []
    assert [unit.unit_id for unit in result.candidate_coverage_units] == ['graph_edge:edge-1']
    failed_unit = result.candidate_coverage_units[0]
    assert failed_unit.label == ''
    assert failed_unit.source_id == 'edge-1'
    assert failed_unit.graph_scope == 'books-graph'
    assert failed_unit.evidence_source_ids == [EPISODE_ID]
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    assert [entry.relation_type for entry in result.relation_type_coverage] == [EDGE_NAME]
    assert result.relation_type_coverage[0].candidate_unit_ids == ['graph_edge:edge-1']
    assert result.relation_type_coverage[0].covered_unit_ids == []
    assert result.relation_type_coverage[0].uncovered_unit_ids == ['graph_edge:edge-1']
    assert [entry.document_id for entry in result.source_coverage] == ['book-1']
    assert result.source_coverage[0].candidate_unit_ids == ['graph_edge:edge-1']
    assert result.source_coverage[0].covered_unit_ids == []
    assert result.source_coverage[0].uncovered_unit_ids == ['graph_edge:edge-1']
    assert result.coverage_scope == 'configured_goal_retrieval_results'
    assert result.coverage_exhaustive is False
    assert 'no samples were stored' in result.coverage_note.lower()
    assert 'Stop reason: no_usable_questions.' in result.coverage_note
    assert 'does not assert exhaustive graph coverage' in result.coverage_note
    assert 'are not exhaustive' in result.coverage_note
    serialized = result.model_dump_json()
    assert '实体甲与实体乙存在关系。' not in serialized
    assert CHUNK_TEXT not in serialized
    dumped = result.model_dump(mode='json')
    assert set(dumped) == {
        'task_id',
        'sample_ids',
        'status',
        'question_count',
        'retrieved_evidence_count',
        'duplicate_question_count',
        'unsupported_question_count',
        'coverage_goals',
        'coverage',
        'uncovered_goals',
        'stop_reason',
        'coverage_note',
        'candidate_coverage_units',
        'covered_coverage_unit_ids',
        'uncovered_coverage_unit_ids',
        'relation_type_coverage',
        'source_coverage',
        'coverage_scope',
        'coverage_exhaustive',
        'coverage_iteration',
        'question_generation_call_count',
        'candidate_attempt_count',
        'candidate_attempt_limit',
        'question_similarity',
        'duplicate_report',
        'termination',
    }
    assert set(dumped['coverage'][0]) == {
        'goal',
        'matched',
        'evidence_count',
        'generated_question_count',
        'duplicate_question_count',
        'unsupported_question_count',
        'supported_sample_count',
        'status',
        'candidate_coverage_unit_ids',
        'covered_coverage_unit_ids',
        'uncovered_coverage_unit_ids',
        'generation_rounds',
        'candidate_attempt_count',
        'coverage_threshold_met',
    }
    assert set(dumped['candidate_coverage_units'][0]) == {
        'unit_id',
        'unit_type',
        'graph_scope',
        'source_id',
        'label',
        'evidence_source_ids',
        'evidence_ref_sha256',
    }
    failed_task = repository.get_task(task.task_id)
    assert failed_task.status is TaskStatus.FAILED
    assert (
        failed_task.error
        == make_generation_diagnostic(
            GEN_NO_USABLE_QUESTIONS,
            stage=STAGE_QUESTION_GENERATION,
            task_id=str(task.task_id),
        ).public_message()
    )
    assert failed_task.progress >= 10
    assert samples.list(task_id=str(task.task_id)) == []
    assert [status for status, _, _ in task_updates] == [
        TaskStatus.QUESTION_GENERATION,
        TaskStatus.FAILED,
    ]
    assert all(stage != 'review' for stage, _, _ in progress_events)
    assert [stage for stage, _, _ in progress_events] == [
        'retrieving_coverage_evidence',
        'generating_questions',
    ]


@pytest.mark.asyncio
async def test_generation_reports_no_supported_samples_without_leaking_rejected_questions(
    app_state, monkeypatch
):
    repository, samples, snapshot, task = app_state

    class MissingAnswerEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('unmatched goal'):
                return SimpleNamespace(edges=[], episodes=[])
            if query.startswith('敏感问题不应出现在诊断') or query.startswith('第二个问题'):
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    graphiti = MissingAnswerEvidenceGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return '["敏感问题不应出现在诊断？", "敏感问题不应出现在诊断。", "第二个问题？"]'

    def fail_create_many(*args, **kwargs):
        raise AssertionError('create_many must not be called')

    monkeypatch.setattr(samples, 'create_many', fail_create_many)
    progress_events: list[tuple[str, int, dict[str, Any] | None]] = []
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        on_progress=lambda stage, progress, detail: progress_events.append(
            (stage, progress, detail)
        ),
    )
    request = generation_request(snapshot).model_copy(
        update={
            'coverage_goals': ['matched goal', 'unmatched goal'],
            'question_count': 3,
        }
    )

    result = await service.generate(str(task.task_id), request)

    assert len(prompts) == 1
    assert '生成训练样本问题' in prompts[0]
    assert result.status is TaskStatus.FAILED
    assert result.sample_ids == []
    assert result.question_count == 0
    assert result.retrieved_evidence_count == 0
    assert result.duplicate_question_count == 1
    assert result.unsupported_question_count == 2
    assert result.coverage_goals == ['matched goal', 'unmatched goal']
    assert result.uncovered_goals == ['matched goal', 'unmatched goal']
    assert result.stop_reason == 'no_supported_samples'
    assert [item.status for item in result.coverage] == ['no_supported_samples', 'no_evidence']
    matched, unmatched = result.coverage
    assert matched.matched is True
    assert matched.evidence_count == 2
    assert matched.generated_question_count == 2
    assert matched.duplicate_question_count == 1
    assert matched.unsupported_question_count == 2
    assert matched.supported_sample_count == 0
    assert matched.candidate_coverage_unit_ids == ['graph_edge:edge-1']
    assert matched.covered_coverage_unit_ids == []
    assert matched.uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    assert unmatched.matched is False
    assert unmatched.evidence_count == 0
    assert unmatched.generated_question_count == 0
    assert unmatched.duplicate_question_count == 0
    assert unmatched.unsupported_question_count == 0
    assert unmatched.supported_sample_count == 0
    assert unmatched.status == 'no_evidence'
    assert [unit.unit_id for unit in result.candidate_coverage_units] == ['graph_edge:edge-1']
    failed_unit = result.candidate_coverage_units[0]
    assert failed_unit.label == ''
    assert failed_unit.source_id == 'edge-1'
    assert failed_unit.graph_scope == 'books-graph'
    assert failed_unit.evidence_source_ids == [EPISODE_ID]
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.coverage_scope == 'configured_goal_retrieval_results'
    assert result.coverage_exhaustive is False
    assert 'no samples were stored' in result.coverage_note.lower()
    assert 'Stop reason: no_supported_samples.' in result.coverage_note
    assert 'does not assert exhaustive graph coverage' in result.coverage_note
    serialized = result.model_dump_json()
    assert '实体甲与实体乙存在关系。' not in serialized
    assert CHUNK_TEXT not in serialized
    assert '敏感问题不应出现在诊断' not in serialized
    assert '第二个问题' not in serialized
    assert samples.list(task_id=str(task.task_id)) == []
    failed_task = repository.get_task(task.task_id)
    assert failed_task.status is TaskStatus.FAILED
    assert (
        failed_task.error
        == make_generation_diagnostic(
            GEN_NO_SUPPORTED_SAMPLES,
            stage=STAGE_ANSWER_GENERATION,
            task_id=str(task.task_id),
        ).public_message()
    )
    assert failed_task.progress == 35
    assert '敏感问题不应出现在诊断' not in (failed_task.error or '')
    assert all(stage != 'review' for stage, _, _ in progress_events)
    assert [stage for stage, _, _ in progress_events] == [
        'retrieving_coverage_evidence',
        'generating_questions',
    ]


@pytest.mark.asyncio
async def test_generation_cancellation_precedes_empty_question_diagnostic(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    cancelled = False

    async def llm_call(_: str) -> str:
        return '[]'

    def on_progress(stage: str, progress: int, detail: dict[str, Any] | None) -> None:
        nonlocal cancelled
        if stage == 'generating_questions':
            cancelled = True

    def check_cancelled() -> None:
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        check_cancelled=check_cancelled,
        on_progress=on_progress,
        defer_task_failure=True,
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service.generate(str(task.task_id), generation_request(snapshot))

    assert samples.list(task_id=str(task.task_id)) == []
    current_task = repository.get_task(task.task_id)
    assert current_task.status is TaskStatus.QUESTION_GENERATION


@pytest.mark.asyncio
async def test_generation_cancellation_precedes_no_supported_samples_diagnostic(
    app_state, monkeypatch
):
    repository, samples, snapshot, task = app_state

    class EmptyQuestionEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('problem question'):
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    graphiti = EmptyQuestionEvidenceGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    cancelled = False
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        return '["problem question?"]'

    original_get_reviews = repository.get_graph_relation_reviews

    def cancel_after_answer_evidence_lookup(graph_scope, edge_ids):
        nonlocal cancelled
        if not edge_ids and prompts:
            cancelled = True
        return original_get_reviews(graph_scope, edge_ids)

    def check_cancelled() -> None:
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    monkeypatch.setattr(
        repository, 'get_graph_relation_reviews', cancel_after_answer_evidence_lookup
    )
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        check_cancelled=check_cancelled,
        defer_task_failure=True,
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service.generate(str(task.task_id), generation_request(snapshot))

    assert samples.list(task_id=str(task.task_id)) == []
    current_task = repository.get_task(task.task_id)
    assert current_task.status is TaskStatus.THINK_GENERATION


@pytest.mark.asyncio
async def test_generation_fails_closed_when_only_retrieved_corpus_is_unauthorized(app_state):
    repository, samples, snapshot, task = app_state
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'another-corpus'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.FAILED
    assert result.uncovered_goals == ['关系识别']
    assert result.coverage[0].status == 'no_evidence'
    assert samples.list(task_id=str(task.task_id)) == []


@pytest.mark.asyncio
async def test_generation_omits_relation_with_any_unverified_source(app_state):
    repository, samples, snapshot, task = app_state

    class MixedSourceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            result.edges[0].episodes.append('unverified-episode')
            result.episodes.append(
                SimpleNamespace(
                    uuid='unverified-episode',
                    content='No registered source document',
                    episode_metadata={
                        'document_id': 'missing-document',
                        'page_start': 1,
                        'page_end': 1,
                    },
                )
            )
            return result

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=MixedSourceGraph(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.FAILED
    assert result.uncovered_goals == ['关系识别']
    assert result.coverage[0].status == 'no_evidence'


@pytest.mark.asyncio
async def test_generation_reports_each_goal_and_skips_goals_without_evidence(app_state):
    repository, samples, snapshot, task = app_state

    class PartialEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('uncovered goal'):
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    outputs = iter(['["受证据支持的问题？"]', '证据分析。', '模拟回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    graphiti = PartialEvidenceGraph()
    save_relation_review_for_test(repository, graphiti, FakeDocumentStore())
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['covered goal', 'uncovered goal'], 'question_count': 2}
    )

    result = await service.generate(str(task.task_id), request)

    assert [item.status for item in result.coverage] == ['covered', 'no_evidence']
    assert [item.goal for item in result.coverage] == ['covered goal', 'uncovered goal']
    assert [item.matched for item in result.coverage] == [True, False]
    assert result.uncovered_goals == ['uncovered goal']
    assert result.stop_reason == 'coverage_goals_unresolved'
    assert result.coverage[0].supported_sample_count == 1
    assert result.coverage[1].generated_question_count == 0
    assert result.coverage[0].candidate_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.coverage[0].covered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.coverage[0].uncovered_coverage_unit_ids == []
    assert [unit.unit_id for unit in result.candidate_coverage_units] == ['graph_edge:edge-1']
    assert result.candidate_coverage_units[0].label == '实体甲与实体乙存在关系。'
    assert result.covered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.uncovered_coverage_unit_ids == []
    assert result.coverage_scope == 'configured_goal_retrieval_results'
    assert result.coverage_exhaustive is False
    assert 'does not enumerate all graph entities or relationships' in result.coverage_note
    sample = samples.list(task_id=str(task.task_id))[0]
    assert sample.coverage_units == ['covered goal', 'graph_edge:edge-1']
    assert result.model_dump(mode='json')['candidate_coverage_units'][0]['evidence_source_ids'] == [
        EPISODE_ID
    ]


@pytest.mark.asyncio
async def test_generation_reports_candidate_edges_without_claiming_they_were_covered(app_state):
    repository, samples, snapshot, task = app_state

    class DifferentQuestionEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            if not query.startswith('关系识别'):
                result.edges[0].uuid = 'edge-2'
                result.edges[0].fact = '实体甲与实体丙存在另一关系。'
            return result

    graphiti = DifferentQuestionEvidenceGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(
        repository,
        graphiti,
        document_store,
        edge_uuid='edge-2',
        fact='实体甲与实体丙存在另一关系。',
    )
    outputs = iter(['["受证据支持的问题？"]', '依据图谱证据整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert [unit.unit_id for unit in result.candidate_coverage_units] == ['graph_edge:edge-1']
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.coverage[0].uncovered_coverage_unit_ids == ['graph_edge:edge-1']
    assert [entry.relation_type for entry in result.relation_type_coverage] == [EDGE_NAME]
    assert result.relation_type_coverage[0].candidate_unit_ids == ['graph_edge:edge-1']
    assert result.relation_type_coverage[0].covered_unit_ids == []
    assert result.relation_type_coverage[0].uncovered_unit_ids == ['graph_edge:edge-1']
    assert [entry.document_id for entry in result.source_coverage] == ['book-1']
    assert result.source_coverage[0].candidate_unit_ids == ['graph_edge:edge-1']
    assert result.source_coverage[0].covered_unit_ids == []
    assert result.source_coverage[0].uncovered_unit_ids == ['graph_edge:edge-1']
    sample = samples.list(task_id=str(task.task_id))[0]
    assert sample.coverage_units == ['关系识别', 'graph_edge:edge-2']
    assert [
        (reference.kind, reference.source_id)
        for reference in sample.evidence
        if reference.kind != 'scenario_field'
    ] == [
        ('graph_edge', 'edge-1'),
        ('episode', EPISODE_ID),
        ('graph_edge', 'edge-2'),
    ]
    graph_references = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ]
    expected_source_sha256 = _evidence_sha256(graph_references)
    assert sample.provenance.graph_version == f'evidence-sha256:{expected_source_sha256}'
    stage_sources = sample.metadata['stage_sources']
    assert stage_sources['question']['source_keys'] == [
        'graph_edge:edge-1',
        f'episode:{EPISODE_ID}',
    ]
    assert stage_sources['think']['source_keys'] == [
        'graph_edge:edge-2',
        f'episode:{EPISODE_ID}',
    ]
    assert stage_sources['answer']['source_keys'] == [
        'graph_edge:edge-2',
        f'episode:{EPISODE_ID}',
    ]


@pytest.mark.asyncio
async def test_generation_reports_relation_type_and_source_coverage_inventory(app_state):
    repository, samples, snapshot, task = app_state
    document_store = FakeDocumentStore()
    second_episode_id, second_text = configure_mixed_document_store(document_store)

    class TwoRelationGraph(FakeGraphiti):
        def __init__(self):
            super().__init__()
            self.episode_nodes[second_episode_id] = self._episode(
                second_episode_id, 'book-2', second_text
            )

        async def search(self, *, group_ids, query, scope, limit):
            self.group_ids.append(group_ids)
            edges = [
                SimpleNamespace(
                    uuid='edge-1',
                    group_id='books-graph',
                    fact='实体甲与实体乙存在关系。',
                    name='relates_to',
                    source_node_uuid=SOURCE_NODE_UUID,
                    target_node_uuid=TARGET_NODE_UUID,
                    episodes=[EPISODE_ID],
                ),
                SimpleNamespace(
                    uuid='edge-2',
                    group_id='books-graph',
                    fact='第二本书支持另一关系。',
                    name='supports',
                    source_node_uuid=SOURCE_NODE_UUID,
                    target_node_uuid=TARGET_NODE_UUID,
                    episodes=[second_episode_id],
                ),
            ]
            if query.startswith('关系识别'):
                return SimpleNamespace(
                    edges=edges,
                    episodes=[
                        self.episode_nodes[EPISODE_ID],
                        self.episode_nodes[second_episode_id],
                    ],
                )
            return SimpleNamespace(
                edges=[edges[0]],
                episodes=[self.episode_nodes[EPISODE_ID]],
            )

    graphiti = TwoRelationGraph()
    graphiti.edge_name = 'relates_to'
    graphiti.edge_episode_ids = [EPISODE_ID]
    save_relation_review_for_test(
        repository,
        graphiti,
        document_store,
        edge_uuid='edge-1',
        fact='实体甲与实体乙存在关系。',
    )
    graphiti.edge_name = 'supports'
    graphiti.edge_episode_ids = [second_episode_id]
    save_relation_review_for_test(
        repository,
        graphiti,
        document_store,
        edge_uuid='edge-2',
        fact='第二本书支持另一关系。',
    )
    outputs = iter(['["受证据支持的问题？"]', '依据图谱证据整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.REVIEW
    assert result.covered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.uncovered_coverage_unit_ids == ['graph_edge:edge-2']
    assert [entry.relation_type for entry in result.relation_type_coverage] == [
        'relates_to',
        'supports',
    ]
    relates, supports = result.relation_type_coverage
    assert relates.candidate_unit_ids == ['graph_edge:edge-1']
    assert relates.covered_unit_ids == ['graph_edge:edge-1']
    assert relates.uncovered_unit_ids == []
    assert relates.candidate_unit_count == 1
    assert relates.covered_unit_count == 1
    assert relates.uncovered_unit_count == 0
    assert supports.candidate_unit_ids == ['graph_edge:edge-2']
    assert supports.covered_unit_ids == []
    assert supports.uncovered_unit_ids == ['graph_edge:edge-2']
    assert supports.candidate_unit_count == 1
    assert supports.covered_unit_count == 0
    assert supports.uncovered_unit_count == 1
    assert [entry.document_id for entry in result.source_coverage] == ['book-1', 'book-2']
    first_source, second_source = result.source_coverage
    assert first_source.candidate_unit_ids == ['graph_edge:edge-1']
    assert first_source.covered_unit_ids == ['graph_edge:edge-1']
    assert first_source.uncovered_unit_ids == []
    assert first_source.candidate_unit_count == 1
    assert first_source.covered_unit_count == 1
    assert first_source.uncovered_unit_count == 0
    assert second_source.candidate_unit_ids == ['graph_edge:edge-2']
    assert second_source.covered_unit_ids == []
    assert second_source.uncovered_unit_ids == ['graph_edge:edge-2']
    assert second_source.candidate_unit_count == 1
    assert second_source.covered_unit_count == 0
    assert second_source.uncovered_unit_count == 1
    assert 'neither inventory is exhaustive' in result.coverage_note
    dumped = result.model_dump(mode='json')
    assert dumped['relation_type_coverage'][0]['relation_type'] == 'relates_to'
    assert dumped['relation_type_coverage'][0]['candidate_unit_count'] == 1
    assert dumped['source_coverage'][0]['document_id'] == 'book-1'
    assert dumped['source_coverage'][0]['candidate_unit_count'] == 1


@pytest.mark.asyncio
async def test_generation_inventory_excludes_restricted_candidate_sources(app_state):
    repository, samples, snapshot, task = app_state

    class RestrictedCandidateGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            self.group_ids.append(group_ids)
            restricted_id = 'restricted-episode'
            self.episode_nodes[restricted_id] = self._episode(
                restricted_id, 'restricted-book', 'Restricted source text'
            )
            return SimpleNamespace(
                edges=[
                    SimpleNamespace(
                        uuid='restricted-edge',
                        group_id='books-graph',
                        fact='Restricted corpus relation',
                        name='restricted_relation',
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[restricted_id],
                    ),
                    SimpleNamespace(
                        uuid='edge-1',
                        group_id='books-graph',
                        fact='实体甲与实体乙存在关系。',
                        name=EDGE_NAME,
                        source_node_uuid=SOURCE_NODE_UUID,
                        target_node_uuid=TARGET_NODE_UUID,
                        episodes=[EPISODE_ID],
                    ),
                ],
                episodes=[self.episode_nodes[restricted_id], self.episode_nodes[EPISODE_ID]],
            )

    graphiti = RestrictedCandidateGraph()
    document_store = FakeDocumentStore()
    get_document = document_store.get
    book = get_document('book-1')
    assert book is not None
    restricted_book = SimpleNamespace(**(vars(book) | {'corpus_id': 'restricted-books'}))
    document_store.get = lambda document_id: (
        restricted_book if document_id == 'restricted-book' else get_document(document_id)
    )
    save_relation_review_for_test(repository, graphiti, document_store)
    outputs = iter(['["受证据支持的问题？"]', '依据图谱证据整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.status is TaskStatus.REVIEW
    assert [unit.unit_id for unit in result.candidate_coverage_units] == ['graph_edge:edge-1']
    assert [entry.relation_type for entry in result.relation_type_coverage] == [EDGE_NAME]
    assert [entry.document_id for entry in result.source_coverage] == ['book-1']
    serialized = result.model_dump_json()
    assert 'restricted-edge' not in serialized
    assert 'restricted-book' not in serialized
    assert 'restricted_relation' not in serialized
    assert 'Restricted' not in serialized


@pytest.mark.asyncio
async def test_generation_keeps_episode_only_evidence_without_inventing_edge_units(app_state):
    repository, samples, snapshot, task = app_state

    class EpisodeOnlyGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            result = await super().search(
                group_ids=group_ids, query=query, scope=scope, limit=limit
            )
            result.edges = []
            return result

    outputs = iter(['["受证据支持的问题？"]', '依据图谱文本整理。', '形成回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=EpisodeOnlyGraph(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )

    result = await service.generate(str(task.task_id), generation_request(snapshot))

    assert result.coverage[0].status == 'covered'
    assert result.candidate_coverage_units == []
    assert result.covered_coverage_unit_ids == []
    assert result.uncovered_coverage_unit_ids == []
    assert result.coverage_exhaustive is False
    assert 'does not enumerate all graph entities or relationships' in result.coverage_note
    sample = samples.list(task_id=str(task.task_id))[0]
    assert sample.coverage_units == ['关系识别']


@pytest.mark.asyncio
async def test_generation_reports_duplicate_and_unsupported_questions(app_state):
    repository, samples, snapshot, task = app_state

    class MissingQuestionEvidenceGraph(FakeGraphiti):
        async def search(self, *, group_ids, query, scope, limit):
            if query.startswith('无证据问题'):
                self.group_ids.append(group_ids)
                return SimpleNamespace(edges=[], episodes=[])
            return await super().search(group_ids=group_ids, query=query, scope=scope, limit=limit)

    outputs = iter(
        [
            '["有证据的问题？", "无证据问题是什么？"]',
            '依据图谱证据整理。',
            '模拟分析结果。',
        ]
    )

    async def llm_call(_: str) -> str:
        return next(outputs)

    graphiti = MissingQuestionEvidenceGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(update={'question_count': 2})

    result = await service.generate(str(task.task_id), request)

    assert result.question_count == 1
    assert result.unsupported_question_count == 1
    assert result.coverage[0].unsupported_question_count == 1
    assert result.coverage[0].supported_sample_count == 1


@pytest.mark.asyncio
async def test_generation_requires_budget_for_each_coverage_goal(app_state):
    repository, samples, snapshot, task = app_state
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=FakeGraphiti(),
        document_store=FakeDocumentStore(),
        allowed_corpus_ids={'books'},
        llm_call=_unexpected_llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['goal-a', 'goal-b'], 'question_count': 1}
    )

    with pytest.raises(ValueError, match='at least the number of coverage goals'):
        await service.generate(str(task.task_id), request)
    assert repository.get_task(task.task_id).status is TaskStatus.QUEUED


async def _unexpected_llm_call(_: str) -> str:
    raise AssertionError('LLM must not be called when graph evidence is unavailable')


@pytest.fixture
def api_app(app_state, monkeypatch, tmp_path):
    repository, samples, _, _ = app_state
    # The queue and repository share one database in production; the cancel
    # route reconciles the task and the job record in one repository transaction.
    queue = SQLiteJobQueue(repository.database_path)
    api = FastAPI()
    api.state.job_queue = queue
    api.include_router(router)
    api.include_router(jobs_router)
    api.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='reviewer-1',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    api.dependency_overrides[get_business_repository] = lambda: repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: samples
    api.dependency_overrides[get_document_store] = FakeDocumentStore
    api.dependency_overrides[_get_document_store] = FakeDocumentStore
    api.dependency_overrides[get_job_queue] = lambda: queue
    api.dependency_overrides[get_settings] = lambda: FakeSettings()
    api.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()
    yield api
    queue.close()


@pytest_asyncio.fixture
async def client(api_app):
    async with AsyncClient(transport=ASGITransport(app=api_app), base_url='http://test') as value:
        yield value


@pytest.mark.asyncio
async def test_generation_endpoint_enqueues_scoped_single_turn_pipeline(client, app_state, api_app):
    repository, samples, snapshot, task = app_state
    response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=generation_request(snapshot).model_dump(mode='json'),
    )

    assert response.status_code == 202
    assert response.json()['status'] == 'queued'
    assert response.json()['task_id'] == str(task.task_id)
    assert response.json()['job_id']
    assert samples.list(task_id=str(task.task_id)) == []
    queued = api_app.state.job_queue.get(response.json()['job_id'])
    assert (
        datetime.fromisoformat(response.json()['updated_at'].replace('Z', '+00:00'))
        == queued.updated_at
    )
    assert queued.payload['generation_parameters'] == {'temperature': 0.2}

    job_id = response.json()['job_id']
    visible = await client.get(f'/api/v1/jobs/{job_id}')
    events = await client.get(f'/api/v1/jobs/{job_id}/events')
    cancelled = await client.post(f'/api/v1/jobs/{job_id}/cancel')

    assert visible.status_code == 200, visible.text
    assert visible.json()['status'] == 'queued'
    assert events.status_code == 200
    assert events.json()[0]['event_type'] == 'enqueued'
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert repository.get_task(task.task_id).status is TaskStatus.CANCELLED
    queue = api_app.state.job_queue
    assert queue.get(job_id).domain_reconciled is True
    job_events = queue.list_events(job_id)
    assert job_events[-1].event_type == 'cancelled'
    termination = job_events[-1].detail
    assert termination is not None
    assert termination['category'] == 'manual_stop'
    assert termination['reason'] == 'manual_stop'
    assert termination['manual_stop'] is True
    assert termination['question_budget'] == 1
    assert termination['max_rounds_per_goal'] == 1


def enqueue_generation_for_task(queue: SQLiteJobQueue, task: Any) -> Any:
    return queue.enqueue(
        'dataset_generation',
        {
            'task_id': str(task.task_id),
            'graph_scope': 'books-graph',
            'corpus_ids': ['books'],
        },
    )


@pytest.mark.asyncio
async def test_cancel_api_preserves_committed_output_and_newer_job_state(
    client, app_state, api_app
):
    repository, _, _, task = app_state
    queue = api_app.state.job_queue

    committed = enqueue_generation_for_task(queue, task)
    repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
    response = await client.post(f'/api/v1/jobs/{committed.job_id}/cancel')
    assert response.status_code == 200, response.text
    stored = repository.get_task(task.task_id)
    assert stored is not None
    assert stored.status is TaskStatus.REVIEW
    assert stored.progress == 90
    assert queue.get(committed.job_id).domain_reconciled is True

    _, newer_task = create_snapshot_and_task(repository)
    obsolete = enqueue_generation_for_task(queue, newer_task)
    assert queue.request_cancel(obsolete.job_id).status is JobStatus.CANCELLED
    enqueue_generation_for_task(queue, newer_task)
    repository.update_task(newer_task.task_id, TaskStatus.ANSWER_GENERATION, 55)
    response = await client.post(f'/api/v1/jobs/{obsolete.job_id}/cancel')
    assert response.status_code == 200, response.text
    current = repository.get_task(newer_task.task_id)
    assert current is not None
    assert current.status is TaskStatus.ANSWER_GENERATION
    assert current.progress == 55
    assert queue.get(obsolete.job_id).domain_reconciled is True


@pytest.mark.asyncio
async def test_repeated_cancel_settles_task_left_pending_by_earlier_failure(
    client, app_state, api_app
):
    repository, _, _, task = app_state
    queue = api_app.state.job_queue
    job = enqueue_generation_for_task(queue, task)
    assert queue.request_cancel(job.job_id).status is JobStatus.CANCELLED
    assert queue.get(job.job_id).domain_reconciled is False
    assert repository.get_task(task.task_id).status is TaskStatus.QUEUED

    response = await client.post(f'/api/v1/jobs/{job.job_id}/cancel')

    assert response.status_code == 200, response.text
    stored = repository.get_task(task.task_id)
    assert stored is not None
    assert stored.status is TaskStatus.CANCELLED
    assert stored.error == 'Cancelled by user'
    assert queue.get(job.job_id).domain_reconciled is True


@pytest.mark.asyncio
async def test_generation_endpoint_accepts_disabled_think_without_template_fields(
    client, app_state, api_app
):
    _, _, snapshot, task = app_state
    payload = generation_request(snapshot).model_dump(mode='json')
    payload['include_think'] = False
    del payload['think_template']
    del payload['think_template_version']

    response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=payload,
    )

    assert response.status_code == 202, response.text
    queued = api_app.state.job_queue.get(response.json()['job_id'])
    assert queued.payload['request']['include_think'] is False
    assert queued.payload['request']['think_template'] is None
    assert queued.payload['request']['think_template_version'] is None


@pytest.mark.asyncio
async def test_no_evidence_generation_job_exposes_failed_diagnostic_without_samples(
    client, api_app, app_state, monkeypatch
):
    repository, samples, snapshot, task = app_state
    request = generation_request(snapshot).model_copy(
        update={'coverage_goals': ['goal-a', 'goal-b'], 'question_count': 2}
    )
    response = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=request.model_dump(mode='json'),
    )
    assert response.status_code == 202, response.text

    graphiti = FakeGraphiti(with_evidence=False)
    monkeypatch.setattr(
        'graph_service.business.worker._create_graphiti_client',
        lambda _settings, **_kwargs: graphiti,
    )
    worker = BusinessJobWorker(
        queue=api_app.state.job_queue,
        business_repository=repository,
        document_store=cast(DocumentStore, FakeDocumentStore()),
        settings=FakeSettings(),
        worker_id='no-evidence-test-worker',
    )

    assert await worker.run_once() is True

    visible_job = await client.get(f'/api/v1/jobs/{response.json()["job_id"]}')
    assert visible_job.status_code == 200, visible_job.text
    job = visible_job.json()
    assert job['status'] == JobStatus.SUCCEEDED.value
    assert job['result']['status'] == TaskStatus.FAILED.value
    assert job['result']['sample_ids'] == []
    assert job['result']['question_count'] == 0
    assert job['result']['retrieved_evidence_count'] == 0
    assert job['result']['coverage_goals'] == ['goal-a', 'goal-b']
    assert [item['status'] for item in job['result']['coverage']] == [
        'no_evidence',
        'no_evidence',
    ]
    assert job['result']['uncovered_goals'] == ['goal-a', 'goal-b']
    assert job['result']['stop_reason'] == 'no_verified_graph_evidence'
    assert repository.get_task(task.task_id).status is TaskStatus.FAILED
    assert samples.list(task_id=str(task.task_id)) == []
    assert graphiti.group_ids == [['books-graph'], ['books-graph']]


@pytest.mark.asyncio
async def test_job_list_endpoint_recovers_recent_scoped_jobs(client, api_app):
    queue = api_app.state.job_queue
    visible = queue.enqueue(
        'page_enrichment',
        {
            'document_id': 'book-1',
            'page_numbers': [3, 8],
            'graph_scope': 'books-graph',
            'corpus_id': 'books',
        },
    )
    queue.enqueue(
        'document_ingest',
        {'document_id': 'other-book', 'graph_scope': 'other-graph', 'corpus_id': 'other'},
    )

    response = await client.get('/api/v1/jobs?status=queued&job_type=page_enrichment')

    assert response.status_code == 200, response.text
    body = response.json()
    assert (
        datetime.fromisoformat(body[0].pop('updated_at').replace('Z', '+00:00'))
        == visible.updated_at
    )
    assert body == [
        {
            'job_id': str(visible.job_id),
            'job_type': 'page_enrichment',
            'task_id': None,
            'document_id': 'book-1',
            'status': 'queued',
            'progress': 0,
            'stage': None,
            'error': None,
            'result': None,
            'cancellation_requested': False,
            'cancellation_effective': False,
            'cancellation_reason': None,
            'page_numbers': [3, 8],
        }
    ]


@pytest.mark.asyncio
async def test_job_list_scans_past_other_scopes_to_fill_requested_page(client, api_app):
    queue = api_app.state.job_queue
    queue.enqueue(
        'document_ingest',
        {'document_id': 'book-1', 'graph_scope': 'books-graph', 'corpus_id': 'books'},
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )
    for index in range(105):
        queue.enqueue(
            'document_ingest',
            {
                'document_id': f'other-book-{index}',
                'graph_scope': 'other-graph',
                'corpus_id': 'other',
            },
            now=datetime(2026, 1, 2, tzinfo=UTC) + timedelta(seconds=index),
        )

    response = await client.get('/api/v1/jobs?limit=1')

    assert response.status_code == 200, response.text
    assert len(response.json()) == 1
    assert response.json()[0]['document_id'] == 'book-1'


@pytest.mark.asyncio
async def test_generation_idempotency_and_active_task_conflict(client, app_state, api_app):
    _, _, snapshot, task = app_state
    body = generation_request(snapshot).model_dump(mode='json')
    changed_body = (
        generation_request(snapshot)
        .model_copy(update={'question_count': 2})
        .model_dump(mode='json')
    )
    headers = {'Idempotency-Key': 'generation-request-1'}
    url = f'/api/v1/tasks/{task.task_id}/generate'

    first = await client.post(url, json=body, headers=headers)
    repeated = await client.post(url, json=body, headers=headers)
    replay_without_key = await client.post(url, json=body)
    changed_without_key = await client.post(url, json=changed_body)
    changed_same_key = await client.post(url, json=changed_body, headers=headers)

    assert first.status_code == repeated.status_code == 202
    assert replay_without_key.status_code == 202
    job_id = first.json()['job_id']
    assert repeated.json()['job_id'] == job_id
    assert replay_without_key.json()['job_id'] == job_id
    assert changed_without_key.status_code == 409
    conflict = changed_without_key.json()['detail']
    assert conflict['active_job_id'] == job_id
    assert 'already active' in conflict['message']
    assert changed_same_key.status_code == 409
    assert 'idempotency key' in changed_same_key.json()['detail']
    assert len(api_app.state.job_queue.list_jobs()) == 1


@pytest.mark.asyncio
async def test_generation_active_conflict_omits_other_actors_job_id(client, app_state, api_app):
    _, _, snapshot, task = app_state
    owner_body = generation_request(snapshot).model_dump(mode='json')
    other_body = (
        generation_request(snapshot)
        .model_copy(update={'question_count': 2})
        .model_dump(mode='json')
    )
    url = f'/api/v1/tasks/{task.task_id}/generate'

    first = await client.post(url, json=owner_body)
    assert first.status_code == 202, first.text
    job_id = first.json()['job_id']

    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='reviewer-2',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    conflict = await client.post(url, json=other_body)

    assert conflict.status_code == 409, conflict.text
    assert conflict.json() == {
        'detail': {'message': 'a different generation request is already active for this task'}
    }
    assert job_id not in conflict.text


@pytest.mark.asyncio
async def test_generation_and_sample_access_require_an_assigned_graph_scope(
    client, app_state, api_app, monkeypatch
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])
    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='unassigned-preparer', roles={BusinessRole.DATA_PREPARER}
    )

    async def unexpected_generator(**_):
        raise AssertionError('generation must be denied before constructing a model client')

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', unexpected_generator)
    request = generation_request(snapshot)
    generation = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate', json=request.model_dump(mode='json')
    )
    sample_read = await client.get(f'/api/v1/samples/{sample.sample_id}')
    sample_list = await client.get('/api/v1/samples')

    assert generation.status_code == 403
    assert sample_read.status_code == 403
    assert sample_list.json() == []


@pytest.mark.asyncio
async def test_read_only_users_can_read_only_approved_samples(client, app_state, api_app):
    _, samples, snapshot, task = app_state
    approved = approved_sample(str(task.task_id), snapshot=snapshot)
    pending = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([approved, pending])
    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='dataset-reader',
        roles={BusinessRole.READ_ONLY},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )

    listed = await client.get('/api/v1/samples')
    explicit_pending = await client.get('/api/v1/samples', params={'status': 'needs_review'})
    approved_detail = await client.get(f'/api/v1/samples/{approved.sample_id}')
    pending_detail = await client.get(f'/api/v1/samples/{pending.sample_id}')
    score = await client.post(
        f'/api/v1/samples/{approved.sample_id}/score',
        json={
            'rubric': {
                'version': 'v1',
                'dimensions': {'evidence': 'Evidence quality'},
                'weights': {'evidence': 1.0},
            },
            'candidates': [{'completion_id': 'candidate', 'answer': 'A supported answer'}],
        },
    )
    review = await client.patch(
        f'/api/v1/samples/{approved.sample_id}/review', json={'status': 'rejected', 'reason': 'x'}
    )
    export = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})

    assert listed.status_code == 200
    assert [item['sample_id'] for item in listed.json()] == [approved.sample_id]
    assert explicit_pending.status_code == 200
    assert explicit_pending.json() == []
    assert approved_detail.status_code == 200
    assert pending_detail.status_code == 404
    assert score.status_code == 403
    assert review.status_code == 403
    assert export.status_code == 403


@pytest.mark.asyncio
async def test_samples_and_exports_require_corpus_access(client, app_state, api_app):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    class RestrictedDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            document = super().get(document_id)
            if document is not None:
                document.corpus_id = 'restricted-books'
            return document

    api_app.dependency_overrides[get_document_store] = RestrictedDocumentStore
    listed = await client.get('/api/v1/samples')
    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})

    assert listed.json() == []
    assert fetched.status_code == 403
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_sample_access_rejects_forged_scenario_field_reference(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    field_index = next(
        index
        for index, reference in enumerate(sample.evidence)
        if reference.kind == 'scenario_field'
    )
    evidence = list(sample.evidence)
    evidence[field_index] = evidence[field_index].model_copy(update={'field_path': '/forged/path'})
    samples.create_many([sample.model_copy(update={'evidence': evidence})])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 403
    assert response.json()['detail'] == 'sample scenario field provenance is invalid'


def _deep_scenario_data(depth: int) -> dict[str, Any]:
    value: Any = 'deep-leaf'
    for _ in range(depth):
        value = {'n': value}
    return {'root': value}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'scenario_data',
    [
        {'situation': '态' * 2_500},
        _deep_scenario_data(SCENARIO_FIELD_MAX_DEPTH + 6),
    ],
    ids=['historical-long-excerpt', 'historical-deep-leaf'],
)
async def test_sample_read_accepts_historical_v1_scenario_evidence(
    client, app_state, scenario_data
):
    repository, samples, _, _ = app_state
    snapshot, task = create_snapshot_and_task(repository, initial_situation=scenario_data)
    sample = historical_scenario_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_sample_read_accepts_v2_bounded_scenario_evidence(client, app_state):
    repository, samples, _, _ = app_state
    snapshot, task = create_snapshot_and_task(
        repository, initial_situation={'situation': '态' * 20_000}
    )
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 200
    scenario_references = [ref for ref in sample.evidence if ref.kind == 'scenario_field']
    assert scenario_references == scenario_field_evidence(snapshot)
    assert all(
        len(reference.excerpt) <= SCENARIO_FIELD_EXCERPT_LIMIT for reference in scenario_references
    )


@pytest.mark.asyncio
async def test_sample_read_keeps_unmarked_legacy_scenario_subset(client, app_state):
    repository, samples, _, _ = app_state
    snapshot, task = create_snapshot_and_task(
        repository, initial_situation={'area': 'training-area', 'extra': 1}
    )
    sample = historical_scenario_sample(str(task.task_id), snapshot=snapshot, marker=None)
    scenario_index = next(
        index
        for index, reference in enumerate(sample.evidence)
        if reference.kind == 'scenario_field'
    )
    evidence = [
        reference for index, reference in enumerate(sample.evidence) if index != scenario_index
    ]
    samples.create_many([sample.model_copy(update={'evidence': evidence})])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 200


def _tampered_historical_sample(sample: DatasetSample, tamper: str) -> DatasetSample:
    scenario_index = next(
        index
        for index, reference in enumerate(sample.evidence)
        if reference.kind == 'scenario_field'
    )
    evidence = list(sample.evidence)
    metadata = dict(sample.metadata)
    if tamper == 'tampered-excerpt':
        evidence[scenario_index] = evidence[scenario_index].model_copy(
            update={'excerpt': '"forged"'}
        )
    elif tamper == 'missing-reference':
        del evidence[scenario_index]
    elif tamper == 'duplicate-reference':
        evidence.append(evidence[scenario_index])
    elif tamper == 'unknown-version':
        metadata['scenario_evidence_version'] = 'snapshot-fields.v99'
    else:  # pragma: no cover - the parametrization is exhaustive
        raise AssertionError(tamper)
    return sample.model_copy(update={'evidence': evidence, 'metadata': metadata})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('tamper', 'detail'),
    [
        ('tampered-excerpt', 'sample scenario field provenance is invalid'),
        ('missing-reference', 'sample scenario field provenance is incomplete'),
        ('duplicate-reference', 'sample scenario field provenance is incomplete'),
        ('unknown-version', 'sample scenario evidence version is unknown or unsupported'),
    ],
)
async def test_sample_read_rejects_tampered_or_unknown_scenario_evidence(
    client, app_state, tamper, detail
):
    repository, samples, _, _ = app_state
    snapshot, task = create_snapshot_and_task(repository)
    sample = _tampered_historical_sample(
        historical_scenario_sample(str(task.task_id), snapshot=snapshot), tamper
    )
    samples.create_many([sample])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 403
    assert response.json()['detail'] == detail


@pytest.mark.asyncio
async def test_sample_read_reports_unverifiable_legacy_scenario_path(client, app_state):
    repository, samples, _, _ = app_state
    snapshot, task = create_snapshot_and_task(
        repository, initial_situation={'root': {'k' * 600: 'value'}}
    )
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    metadata = dict(sample.metadata)
    metadata['scenario_evidence_version'] = 'snapshot-fields.v1'
    evidence = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ] + [
        EvidenceRef(
            kind='scenario_field',
            source_id=scenario_field_source_id(snapshot, '/root'),
            field_path='/root',
            excerpt='{}',
        )
    ]
    samples.create_many([sample.model_copy(update={'evidence': evidence, 'metadata': metadata})])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 403
    assert response.json()['detail'] == 'sample scenario field provenance could not be verified'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('source_id', 'forged-episode-id'),
        ('page_end', 9),
        ('excerpt', 'forged source text'),
        ('chunk_id', 'books:book-1:previous'),
        ('file_sha256', 'd' * 64),
        ('chunk_sha256', 'e' * 64),
        ('parser_version', 'old-parser'),
        ('chunking_strategy_version', 'old-chunker'),
        ('enrichment_model_ids', ('old-vision-model',)),
    ],
)
async def test_sample_access_review_and_export_reject_tampered_episode_sources(
    client, app_state, field, value
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    evidence = list(sample.evidence)
    episode_index = next(
        index for index, reference in enumerate(evidence) if reference.kind == 'episode'
    )
    evidence[episode_index] = evidence[episode_index].model_copy(update={field: value})
    sample = sample.model_copy(update={'evidence': evidence})
    samples.create_many([sample])

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    listed = await client.get('/api/v1/samples')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert fetched.status_code == 403
    assert listed.json() == []
    assert reviewed.status_code == 403

    approved_tampered = sample.model_copy(update={'status': DatasetStatus.APPROVED})
    samples.update_review(approved_tampered)
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_sample_access_and_export_reject_unfinished_document_source(
    client, api_app, app_state
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    class UnfinishedDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            document = super().get(document_id)
            if document is not None:
                document.ingest_status = 'processing'
            return document

    api_app.dependency_overrides[get_document_store] = UnfinishedDocumentStore
    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    listed = await client.get('/api/v1/samples')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})

    assert fetched.status_code == 403
    assert listed.json() == []
    assert reviewed.status_code == 403
    assert exported.status_code == 422


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('field', 'value'),
    [
        ('source_id', 'forged-edge-id'),
        ('excerpt', 'forged relation fact'),
        ('episode_source_ids', ('forged-episode-id',)),
        ('page_end', 9),
        ('chunk_id', 'books:book-1:old'),
        ('file_sha256', 'd' * 64),
        ('chunking_strategy_version', 'old-chunker'),
    ],
)
async def test_sample_access_review_and_export_reject_graph_edges_without_valid_source_links(
    client, app_state, field, value
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    evidence = list(sample.evidence)
    edge_index = next(
        index for index, reference in enumerate(evidence) if reference.kind == 'graph_edge'
    )
    evidence[edge_index] = evidence[edge_index].model_copy(update={field: value})
    sample = sample.model_copy(update={'evidence': evidence})
    samples.create_many([sample])

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert fetched.status_code == 403
    assert reviewed.status_code == 403

    samples.update_review(sample.model_copy(update={'status': DatasetStatus.APPROVED}))
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_legacy_graph_evidence_cannot_be_approved_without_relation_identity(
    client, app_state
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    evidence = list(sample.evidence)
    edge_index = next(
        index for index, reference in enumerate(evidence) if reference.kind == 'graph_edge'
    )
    relation = evidence[edge_index]
    evidence[edge_index] = relation.model_copy(
        update={
            'relation_name': None,
            'source_node_uuid': None,
            'target_node_uuid': None,
        }
    )
    sample = sample.model_copy(update={'evidence': evidence})
    samples.create_many([sample])
    source = next(reference for reference in sample.evidence if reference.kind == 'episode')
    repository.save_graph_relation_review(
        graph_scope='books-graph',
        edge_uuid=relation.source_id,
        status='supported',
        reviewer='test-reviewer',
        note='The current graph relation is supported.',
        evidence_sha256=relation_evidence_hash(
            relation.excerpt,
            [source],
            graph_scope='books-graph',
            edge_uuid=relation.source_id,
            edge_name=EDGE_NAME,
            source_node_uuid=SOURCE_NODE_UUID,
            target_node_uuid=TARGET_NODE_UUID,
        ),
    )

    response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW


@pytest.mark.asyncio
async def test_sample_access_rejects_scenario_context_outside_snapshot(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'scenario_context': '{"invented":"value"}'}
    )
    samples.create_many([sample])

    response = await client.get(f'/api/v1/samples/{sample.sample_id}')

    assert response.status_code == 403
    assert response.json()['detail'] == 'sample scenario context is invalid'


@pytest.mark.asyncio
async def test_review_rejects_preferences_without_teacher_scored_candidates(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': 'unverified preferred answer',
            'rejected': 'unverified rejected answer',
            'reason': '人工偏好选择',
        },
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW
    assert restored.chosen is None


@pytest.mark.asyncio
async def test_rejected_review_requires_reason_persists_reason_and_audits(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    missing_reason = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.REJECTED.value},
    )
    assert missing_reason.status_code == 422
    assert samples.get(sample.sample_id).status is DatasetStatus.NEEDS_REVIEW

    rejected = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.REJECTED.value, 'reason': '证据不足，退回补充来源'},
    )
    assert rejected.status_code == 200
    assert rejected.json()['status'] == DatasetStatus.REJECTED.value
    assert rejected.json()['review_reason'] == '证据不足，退回补充来源'

    audit = repository._connection.execute(
        'SELECT action, object_ref, details_json FROM audit_events '
        'WHERE object_ref = ? ORDER BY event_id',
        (sample.sample_id,),
    ).fetchall()
    assert [(row['action'], row['object_ref']) for row in audit] == [
        ('dataset_sample_review_rejected', sample.sample_id)
    ]
    assert json.loads(audit[0]['details_json']) == {
        'reason': '证据不足，退回补充来源',
        'status': 'rejected',
    }

    approved = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    assert approved.status_code == 200
    assert approved.json()['review_reason'] == '证据不足，退回补充来源'


@pytest.mark.asyncio
async def test_review_and_audit_roll_back_together_when_audit_write_fails(
    client, app_state, monkeypatch
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    original_record_audit = repository.record_audit

    def fail_audit_write(**kwargs):
        original_record_audit(**kwargs)
        raise RuntimeError('audit store unavailable')

    monkeypatch.setattr(repository, 'record_audit', fail_audit_write)
    with pytest.raises(RuntimeError, match='audit store unavailable'):
        await client.patch(
            f'/api/v1/samples/{sample.sample_id}/review',
            json={'status': DatasetStatus.REJECTED.value, 'reason': '证据不足'},
        )

    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW
    assert restored.review_reason is None
    assert (
        repository._connection.execute(
            'SELECT 1 FROM audit_events WHERE object_ref = ?', (sample.sample_id,)
        ).fetchone()
        is None
    )


def _direct_review_call(
    repository: DatasetSampleRepository,
    business_repository: BusinessRepository,
    sample_id: str,
    *,
    reason: str,
) -> DatasetSample:
    return asyncio.run(
        review_sample(
            sample_id,
            SampleReview(status=DatasetStatus.REJECTED, reason=reason),
            repository,
            business_repository,
            cast(Any, FakeDocumentStore()),
            BusinessPrincipal(
                subject='reviewer-1',
                roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
                graph_scopes={'books-graph'},
                corpus_ids={'books'},
            ),
            cast(Any, FakeGraphiti()),
            None,
        )
    )


def test_concurrent_reviews_across_two_connections_serialize_and_audit_once(tmp_path, monkeypatch):
    database_path = str(tmp_path / 'concurrent-review-connections.db')
    first_repository = BusinessRepository(database_path)
    second_repository = BusinessRepository(database_path)
    try:
        snapshot, task = create_snapshot_and_task(first_repository)
        sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
            update={'status': DatasetStatus.NEEDS_REVIEW}
        )
        first_samples = DatasetSampleRepository(first_repository)
        second_samples = DatasetSampleRepository(second_repository)
        first_samples.create_many([sample])
        verification_barrier = threading.Barrier(2)
        original_verify_graph_edges = generation_router._verify_graph_edges

        async def synchronize_verification(*args, **kwargs):
            await original_verify_graph_edges(*args, **kwargs)
            verification_barrier.wait(timeout=5)

        monkeypatch.setattr(generation_router, '_verify_graph_edges', synchronize_verification)

        def review(
            repository: DatasetSampleRepository,
            business: BusinessRepository,
            reason: str,
        ):
            try:
                return _direct_review_call(
                    repository,
                    business,
                    sample.sample_id,
                    reason=reason,
                )
            except Exception as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(review, first_samples, first_repository, '第一条驳回理由'),
                executor.submit(review, second_samples, second_repository, '第二条驳回理由'),
            ]
            outcomes = [future.result(timeout=30) for future in futures]

        successes = [outcome for outcome in outcomes if isinstance(outcome, DatasetSample)]
        conflicts = [outcome for outcome in outcomes if isinstance(outcome, HTTPException)]
        assert len(successes) == 1, outcomes
        assert len(conflicts) == 1, outcomes
        assert conflicts[0].status_code == 409
        assert all(isinstance(outcome, DatasetSample | HTTPException) for outcome in outcomes)
        stored = first_samples.get(sample.sample_id)
        assert stored is not None
        assert stored.status is DatasetStatus.REJECTED
        assert stored.review_reason == successes[0].review_reason
        audits = first_repository._connection.execute(
            'SELECT action, details_json FROM audit_events WHERE object_ref = ?',
            (sample.sample_id,),
        ).fetchall()
        assert len(audits) == 1
        assert audits[0]['action'] == 'dataset_sample_review_rejected'
        assert json.loads(audits[0]['details_json']) == {
            'reason': stored.review_reason,
            'status': DatasetStatus.REJECTED.value,
        }
        assert first_repository._connection.in_transaction is False
        assert second_repository._connection.in_transaction is False
    finally:
        second_repository.close()
        first_repository.close()


def test_review_holds_shared_connection_lock_through_competing_write(app_state, monkeypatch):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])
    review_entered_transaction = threading.Event()
    release_review = threading.Event()
    original_record_audit = repository.record_audit

    def blocking_record_audit(**kwargs):
        if str(kwargs.get('action', '')).startswith('dataset_sample_review_'):
            review_entered_transaction.set()
            assert release_review.wait(timeout=10)
        return original_record_audit(**kwargs)

    monkeypatch.setattr(repository, 'record_audit', blocking_record_audit)
    competing_started = threading.Event()
    competing_finished = threading.Event()

    def run_review():
        return _direct_review_call(
            samples,
            repository,
            sample.sample_id,
            reason='并发审核理由',
        )

    def run_competing_write():
        competing_started.set()
        repository.record_audit(
            actor='competing-writer',
            action='synthetic_competing_write',
            object_ref='synthetic-competing-object',
            method='POST',
            status_code=200,
        )
        competing_finished.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        review_future = executor.submit(run_review)
        try:
            assert review_entered_transaction.wait(timeout=5)
            assert repository._connection.in_transaction is True
            acquired = repository._lock.acquire(blocking=False)
            if acquired:
                repository._lock.release()
            assert acquired is False
            competing_future = executor.submit(run_competing_write)
            assert competing_started.wait(timeout=5)
            assert competing_finished.wait(timeout=0.5) is False
        finally:
            release_review.set()

        persisted = review_future.result(timeout=30)
        competing_future.result(timeout=30)

    assert persisted.status is DatasetStatus.REJECTED
    assert persisted.review_reason == '并发审核理由'
    assert repository._connection.in_transaction is False
    audits = repository._connection.execute(
        'SELECT action, details_json FROM audit_events WHERE action IN (?, ?) ORDER BY event_id',
        ('dataset_sample_review_rejected', 'synthetic_competing_write'),
    ).fetchall()
    assert [row['action'] for row in audits] == [
        'dataset_sample_review_rejected',
        'synthetic_competing_write',
    ]
    assert json.loads(audits[0]['details_json']) == {
        'reason': '并发审核理由',
        'status': DatasetStatus.REJECTED.value,
    }
    acquired = repository._lock.acquire(blocking=False)
    assert acquired is True
    repository._lock.release()


@pytest.mark.asyncio
async def test_review_if_match_requires_current_strong_revision_and_keeps_audit_gate(
    client, app_state, api_app
):
    repository, samples, snapshot, task = app_state
    to_approve = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    to_reject = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(repository, to_approve)
    samples.create_many([to_approve, to_reject])

    # Tokens are the same strong content digests the page envelope exposes.
    tokens = {
        sample.sample_id: content_digest(sample.model_dump(mode='json'))
        for sample in (to_approve, to_reject)
    }
    approve_url = f'/api/v1/samples/{to_approve.sample_id}/review'
    reject_url = f'/api/v1/samples/{to_reject.sample_id}/review'

    # A bare digest is not a valid entity tag; a weak tag, the wildcard, a tag
    # list (even one containing the matching tag), a single opaque tag that
    # merely contains a wildcard/comma, and a malformed tag all fail closed.
    token = tokens[to_approve.sample_id]
    audit_before = repository._connection.execute(
        'SELECT COUNT(*) FROM audit_events WHERE object_ref = ?',
        (to_approve.sample_id,),
    ).fetchone()[0]
    for header in (
        token,
        f'W/"{token}"',
        '*',
        f'"{token}", "other-revision"',
        f'"{token}", *',
        f'"*{token},mismatch"',
        f'"{token}',
        '',
    ):
        response = await client.patch(
            approve_url,
            headers={'If-Match': header},
            json={'status': 'approved'},
        )
        assert response.status_code == 412, header
        assert response.json() == {'detail': DATASET_SAMPLE_STALE_REVIEW_DETAIL}
    assert samples.get(to_approve.sample_id).status is DatasetStatus.NEEDS_REVIEW
    assert (
        repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events WHERE object_ref = ?',
            (to_approve.sample_id,),
        ).fetchone()[0]
        == audit_before
    )

    # The same content revision still permits a different operation; the token
    # guards content, not the chosen transition.
    rejected = await client.patch(
        reject_url,
        headers={'If-Match': f'"{tokens[to_reject.sample_id]}"'},
        json={'status': 'rejected', 'reason': '证据不足，退回补充来源'},
    )
    assert rejected.status_code == 200
    assert rejected.json()['status'] == 'rejected'

    approved = await client.patch(
        approve_url,
        headers={'If-Match': f'"{tokens[to_approve.sample_id]}"'},
        json={'status': 'approved'},
    )
    assert approved.status_code == 200
    assert approved.json()['status'] == 'approved'

    # Replaying the token after either write is stale: the row content changed,
    # so no second write, audit event or export eligibility lands.
    stale = await client.patch(
        approve_url,
        headers={'If-Match': f'"{tokens[to_approve.sample_id]}"'},
        json={'status': 'rejected', 'reason': '重复提交'},
    )
    assert stale.status_code == 412
    assert stale.json() == {'detail': DATASET_SAMPLE_STALE_REVIEW_DETAIL}
    restored = samples.get(to_approve.sample_id)
    assert restored.status is DatasetStatus.APPROVED
    assert restored.review_reason is None

    audit = repository._connection.execute(
        'SELECT action, object_ref FROM audit_events WHERE object_ref IN (?, ?) ORDER BY event_id',
        (to_reject.sample_id, to_approve.sample_id),
    ).fetchall()
    assert [(row['action'], row['object_ref']) for row in audit] == [
        ('dataset_sample_review_rejected', to_reject.sample_id),
        ('dataset_sample_review_approved', to_approve.sample_id),
    ]

    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    assert preview.status_code == 200, preview.text
    assert preview.json()['matching_approved_sample_count'] == 1

    # Authorization is checked before the precondition, so a caller outside the
    # sample scope sees the ordinary scope refusal, never a 412 oracle.
    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='outsider-1',
        roles={BusinessRole.REVIEWER},
        graph_scopes={'other-graph'},
        corpus_ids={'books'},
    )
    hidden = await client.patch(
        approve_url,
        headers={'If-Match': f'"{tokens[to_approve.sample_id]}"'},
        json={'status': 'rejected', 'reason': '越权尝试'},
    )
    assert hidden.status_code == 403
    assert samples.get(to_approve.sample_id).status is DatasetStatus.APPROVED


def _evidence_sha256(evidence: list[EvidenceRef]) -> str:
    payload = json.dumps(
        [reference.model_dump(mode='json') for reference in evidence],
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def approved_sample(
    task_id: str,
    *,
    snapshot: ScenarioSnapshot,
    with_grpo: bool = False,
    with_dpo: bool = False,
) -> DatasetSample:
    episode_reference = EvidenceRef(
        kind='episode',
        source_id=EPISODE_ID,
        document_id='book-1',
        source_title='Public book',
        page_start=8,
        page_end=8,
        excerpt=CHUNK_TEXT,
        file_sha256=FILE_HASH,
        chunk_id=CHUNK_ID,
        chunk_sha256=CHUNK_HASH,
        parser_version='test-parser-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        enrichment_model_ids=(),
    )
    evidence = [
        EvidenceRef(
            kind='graph_edge',
            source_id='edge-1',
            document_id='book-1',
            source_title='Public book',
            page_start=8,
            page_end=8,
            excerpt='实体甲与实体乙存在关系。',
            relation_name=EDGE_NAME,
            source_node_uuid=SOURCE_NODE_UUID,
            target_node_uuid=TARGET_NODE_UUID,
            file_sha256=FILE_HASH,
            chunk_id=CHUNK_ID,
            chunk_sha256=CHUNK_HASH,
            parser_version='test-parser-v1',
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
            enrichment_model_ids=(),
            episode_source_ids=(EPISODE_ID,),
        ),
        episode_reference,
    ]
    evidence.extend(scenario_field_evidence(snapshot))
    rubric = (
        Rubric(
            version='rubric-v1',
            dimensions={'evidence': '证据一致性', 'format': '格式合规'},
            weights={'evidence': 0.75, 'format': 0.25},
            minimum_score=0.5,
        )
        if with_grpo or with_dpo
        else None
    )
    completions = (
        [
            CandidateCompletion(
                completion_id='completion-1',
                answer='较好答案',
                reward=RewardScore(
                    total=0.9,
                    dimensions={'evidence': 0.92, 'format': 0.84},
                    rationale='证据支持充分且格式完整。',
                    reward_model_version='teacher-v1',
                ),
            ),
            CandidateCompletion(
                completion_id='completion-2',
                answer='较差答案',
                reward=RewardScore(
                    total=0.3,
                    dimensions={'evidence': 0.32, 'format': 0.24},
                    rationale='证据支持不足且格式不完整。',
                    reward_model_version='teacher-v1',
                ),
            ),
        ]
        if with_grpo or with_dpo
        else []
    )
    metadata: dict[str, Any] = {
        'graph_scope': snapshot.graph_scope,
        'scenario_evidence_version': 'snapshot-fields.v2',
    }
    if with_grpo or with_dpo:
        metadata['teacher_scoring'] = {
            'actor': 'reviewer-1',
            'model_id': 'teacher-v1',
            'prompt_version': 'teacher-score.v1',
            'rubric_version': 'rubric-v1',
            'evidence_sha256': _evidence_sha256(evidence),
            'scored_at': '2026-12-18T08:00:00+00:00',
        }
    if with_dpo:
        metadata.update(
            {
                'preference_source': 'teacher_scored_candidates_human_selected',
                'chosen_completion_id': 'completion-1',
                'rejected_completion_id': 'completion-2',
                'preference_reviewer': 'reviewer-1',
                'preference_decided_at': '2026-12-18T09:00:00+00:00',
                'preference_reason': '候选答案甲更符合图谱证据。',
            }
        )
    generation_stages: dict[Literal['question', 'think', 'answer'], GenerationStageProvenance] = {
        'question': GenerationStageProvenance(
            model_id='test-model',
            prompt_version='question.v1',
            parameters={'temperature': 0.2},
        ),
        'think': GenerationStageProvenance(
            model_id='test-model',
            prompt_version='think.v1',
            parameters={'temperature': 0.2},
        ),
        'answer': GenerationStageProvenance(
            model_id='test-model',
            prompt_version='answer.v1',
            parameters={'temperature': 0.2},
        ),
    }
    return DatasetSample(
        sample_id=str(uuid4()),
        task_id=task_id,
        scenario_id=str(snapshot.scenario_id),
        scenario_version=str(snapshot.snapshot_version),
        question='模拟问题？',
        think='依据模板整理的分析。',
        answer='模拟训练答案。',
        instruction='基于证据回答',
        scenario_context=json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True),
        evidence=evidence,
        rubric=rubric,
        completions=completions,
        chosen='较好答案' if with_dpo else None,
        rejected='较差答案' if with_dpo else None,
        review_reason=('已比较两个教师评分候选答案并完成人工复核。' if with_dpo else None),
        status=DatasetStatus.APPROVED,
        provenance=GenerationProvenance(
            graph_version=f'evidence-sha256:{_evidence_sha256(evidence)}',
            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
            model_id='test-model',
            prompt_version='question.v1;think.v1;answer.v1',
            generator_version='single-turn.v1',
            schema_version='dataset.sample.v2',
            generation_stages=generation_stages,
        ),
        metadata=metadata,
    )


def historical_scenario_sample(
    task_id: str,
    *,
    snapshot: ScenarioSnapshot,
    marker: str | None = 'snapshot-fields.v1',
) -> DatasetSample:
    """Build a sample whose scenario evidence follows the original v1 contract."""

    sample = approved_sample(task_id, snapshot=snapshot)
    legacy_references = [
        EvidenceRef(
            kind='scenario_field',
            source_id=scenario_field_source_id(snapshot, field_path),
            field_path=field_path,
            excerpt=json.dumps(value, ensure_ascii=False, sort_keys=True),
        )
        for field_path, value in iter_legacy_scenario_field_values(snapshot.data)
    ]
    metadata = dict(sample.metadata)
    if marker is None:
        metadata.pop('scenario_evidence_version', None)
    else:
        metadata['scenario_evidence_version'] = marker
    return sample.model_copy(
        update={
            'evidence': [
                reference for reference in sample.evidence if reference.kind != 'scenario_field'
            ]
            + legacy_references,
            'metadata': metadata,
        }
    )


def save_supported_reviews_for_sample(
    repository: BusinessRepository, sample: DatasetSample
) -> None:
    graph_scope = sample.metadata.get('graph_scope')
    assert isinstance(graph_scope, str) and graph_scope
    episodes = {
        reference.source_id: reference
        for reference in sample.evidence
        if reference.kind == 'episode'
    }
    for relation in sample.evidence:
        if relation.kind != 'graph_edge':
            continue
        assert relation.relation_name is not None
        assert relation.source_node_uuid is not None
        assert relation.target_node_uuid is not None
        sources = [episodes[source_id] for source_id in relation.episode_source_ids]
        repository.save_graph_relation_review(
            graph_scope=graph_scope,
            edge_uuid=relation.source_id,
            status='supported',
            reviewer='test-reviewer',
            note='The relation is supported by its cited source.',
            evidence_sha256=relation_evidence_hash(
                relation.excerpt,
                sources,
                graph_scope=graph_scope,
                edge_uuid=relation.source_id,
                edge_name=relation.relation_name,
                source_node_uuid=relation.source_node_uuid,
                target_node_uuid=relation.target_node_uuid,
            ),
        )


@pytest.mark.asyncio
async def test_teacher_scoring_uses_weighted_rubric_and_keeps_sample_in_review(
    client, app_state, monkeypatch
):
    business_repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(business_repository, sample)
    samples.create_many([sample])
    outputs = iter(
        [
            '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"evidence aligned"}',
            '{"dimensions":{"evidence":0.5,"format":0.6},"rationale":"partial support"}',
        ]
    )

    class FakeGenerator:
        async def __call__(self, prompt: str) -> str:
            assert 'teacher scoring' not in prompt.lower()
            return next(outputs)

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    request = ScoreCandidatesRequest(
        rubric=Rubric(
            version='rubric-v2',
            dimensions={'evidence': 'evidence fidelity', 'format': 'format compliance'},
            weights={'evidence': 0.75, 'format': 0.25},
        ),
        candidates=[
            ScoringCandidateInput(completion_id='candidate-a', answer='候选答案甲'),
            ScoringCandidateInput(completion_id='candidate-b', answer='候选答案乙'),
        ],
    )
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score', json=request.model_dump(mode='json')
    )

    assert response.status_code == 200
    scored = response.json()
    assert scored['status'] == DatasetStatus.NEEDS_REVIEW.value
    assert scored['rubric']['version'] == 'rubric-v2'
    assert scored['rubric']['weights'] == {'evidence': 0.75, 'format': 0.25}
    assert scored['completions'][0]['reward']['total'] == pytest.approx(0.875)
    assert scored['completions'][1]['reward']['total'] == pytest.approx(0.525)
    assert scored['completions'][0]['reward']['dimensions'] == {
        'evidence': 0.9,
        'format': 0.8,
    }
    assert scored['completions'][1]['reward']['dimensions'] == {
        'evidence': 0.5,
        'format': 0.6,
    }
    assert scored['completions'][0]['reward']['reward_model_version'] == 'test-model'
    assert scored['completions'][0]['reward']['completion_id'] == 'candidate-a'
    assert scored['completions'][1]['reward']['completion_id'] == 'candidate-b'
    assert scored['completions'][0]['reward']['prompt_id'] == sample.sample_id
    assert (
        scored['completions'][0]['reward']['prompt'] == scored['completions'][1]['reward']['prompt']
    )
    assert scored['completions'][0]['reward']['rubric_id'] == 'rubric-v2'
    assert scored['completions'][0]['reward']['rubric_version'] == 'rubric-v2'
    assert len(scored['completions'][0]['reward']['rubric_hash']) == 64
    assert (
        scored['completions'][0]['reward']['teacher_scoring']
        == scored['metadata']['teacher_scoring']
    )
    assert scored['completions'][0]['reward']['status'] == 'valid'
    assert scored['completions'][0]['reward_status'] == 'valid'
    assert scored['metadata']['teacher_scoring']['actor'] == 'reviewer-1'
    assert scored['metadata']['teacher_scoring']['model_id'] == 'test-model'
    assert scored['metadata']['teacher_scoring']['rubric_version'] == 'rubric-v2'
    scoring_audit = business_repository._connection.execute(
        'SELECT actor, action, details_json FROM audit_events WHERE object_ref = ?',
        (sample.sample_id,),
    ).fetchone()
    assert scoring_audit['actor'] == 'reviewer-1'
    assert scoring_audit['action'] == 'dataset_sample_scored'
    assert json.loads(scoring_audit['details_json']) == {
        'completion_ids': ['candidate-a', 'candidate-b'],
        'evidence_sha256': scored['metadata']['teacher_scoring']['evidence_sha256'],
        'model_id': 'test-model',
        'prompt_version': 'teacher-score.v1',
        'rubric_version': 'rubric-v2',
    }

    invalid_preference = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': 'unscored answer',
            'rejected': '候选答案乙',
            'reason': '人工核对候选答案',
        },
    )
    assert invalid_preference.status_code == 422

    for missing_reason in (None, '', '   '):
        review_payload: dict[str, Any] = {
            'status': DatasetStatus.APPROVED.value,
            'chosen': '候选答案甲',
            'rejected': '候选答案乙',
        }
        if missing_reason is not None:
            review_payload['reason'] = missing_reason
        unreviewed = await client.patch(
            f'/api/v1/samples/{sample.sample_id}/review', json=review_payload
        )
        assert unreviewed.status_code == 422
        restored = samples.get(sample.sample_id)
        assert restored is not None
        assert restored.status is DatasetStatus.NEEDS_REVIEW
        assert restored.chosen is None
        assert restored.metadata.get('preference_reason') is None

    reason = '候选答案甲更符合证据且格式完整。'
    approved = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': '候选答案甲',
            'rejected': '候选答案乙',
            'reason': reason,
        },
    )
    assert approved.status_code == 200
    approved_payload = approved.json()
    metadata = approved_payload['metadata']
    assert metadata['preference_source'] == 'teacher_scored_candidates_human_selected'
    assert metadata['chosen_completion_id'] == 'candidate-a'
    assert metadata['rejected_completion_id'] == 'candidate-b'
    assert metadata['preference_reviewer'] == 'reviewer-1'
    assert metadata['preference_reason'] == reason
    assert datetime.fromisoformat(metadata['preference_decided_at']).tzinfo is not None
    assert approved_payload['rubric']['weights'] == {'evidence': 0.75, 'format': 0.25}
    assert approved_payload['completions'][0]['reward']['dimensions'] == {
        'evidence': 0.9,
        'format': 0.8,
    }
    assert (
        approved_payload['completions'][0]['reward']['teacher_scoring']
        == metadata['teacher_scoring']
    )
    exported_row = GrpoExporter.to_rows([DatasetSample.model_validate(approved_payload)])[0]
    assert exported_row['completions'][0]['reward']['completion_id'] == 'candidate-a'
    assert (
        exported_row['completions'][0]['reward']['teacher_scoring'] == metadata['teacher_scoring']
    )


@pytest.mark.asyncio
async def test_teacher_scoring_rejects_out_of_range_scores_without_persisting(
    client, app_state, monkeypatch
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    class FakeGenerator:
        async def __call__(self, _: str) -> str:
            return '{"dimensions":{"quality":1.2},"rationale":"invalid"}'

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v1',
                'dimensions': {'quality': 'quality'},
                'weights': {'quality': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.completions == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'output',
    [
        '{"dimensions":{"quality":0.8},"rationale":"   "}',
        '{"dimensions":{"quality":0.8,"extra":0.2},"rationale":"supported"}',
        '{"dimensions":{},"rationale":"supported"}',
    ],
)
async def test_teacher_scoring_requires_exact_dimensions_and_rationale(
    client, app_state, monkeypatch, output
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    class FakeGenerator:
        async def __call__(self, _: str) -> str:
            return output

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v1',
                'dimensions': {'quality': 'quality'},
                'weights': {'quality': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.completions == []


@pytest.mark.asyncio
async def test_teacher_scoring_persists_normalized_effective_weights(
    client, app_state, monkeypatch
):
    business_repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(business_repository, sample)
    samples.create_many([sample])
    outputs = iter(
        [
            '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"evidence aligned"}',
            '{"dimensions":{"evidence":0.5,"format":0.6},"rationale":"partial support"}',
            '{"dimensions":{"evidence":0.6,"format":0.4},"rationale":"balanced"}',
            '{"dimensions":{"evidence":0.2,"format":0.0},"rationale":"weak"}',
        ]
    )

    class FakeGenerator:
        async def __call__(self, _: str) -> str:
            return next(outputs)

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    weighted = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v2',
                'dimensions': {'evidence': 'evidence fidelity', 'format': 'format compliance'},
                'weights': {'evidence': 3.0, 'format': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': '候选答案甲'},
                {'completion_id': 'candidate-b', 'answer': '候选答案乙'},
            ],
        },
    )
    uniform = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v3',
                'dimensions': {'evidence': 'evidence fidelity', 'format': 'format compliance'},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': '候选答案甲'},
                {'completion_id': 'candidate-b', 'answer': '候选答案乙'},
            ],
        },
    )

    assert weighted.status_code == 200, weighted.text
    weighted_payload = weighted.json()
    assert weighted_payload['rubric']['weights'] == {'evidence': 0.75, 'format': 0.25}
    assert weighted_payload['completions'][0]['reward']['total'] == pytest.approx(0.875)
    assert weighted_payload['completions'][1]['reward']['total'] == pytest.approx(0.525)
    assert uniform.status_code == 200, uniform.text
    uniform_payload = uniform.json()
    assert uniform_payload['rubric']['weights'] == {'evidence': 0.5, 'format': 0.5}
    assert uniform_payload['completions'][0]['reward']['total'] == pytest.approx(0.5)
    assert uniform_payload['completions'][1]['reward']['total'] == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_concurrent_review_cannot_be_overwritten_by_stale_teacher_score(
    client, app_state, monkeypatch
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    review_verification_started = asyncio.Event()
    finish_review_verification = asyncio.Event()
    verification_calls = 0

    async def pause_first_verification(*_args):
        nonlocal verification_calls
        verification_calls += 1
        if verification_calls == 1:
            review_verification_started.set()
            await finish_review_verification.wait()

    class FakeGenerator:
        async def __call__(self, _prompt: str) -> str:
            return '{"dimensions":{"quality":0.8},"rationale":"supported"}'

    monkeypatch.setattr(generation_router, '_verify_graph_edges', pause_first_verification)
    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())

    review_task = asyncio.create_task(
        client.patch(
            f'/api/v1/samples/{sample.sample_id}/review',
            json={'status': DatasetStatus.APPROVED.value},
        )
    )
    await asyncio.wait_for(review_verification_started.wait(), timeout=2)
    scored = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v1',
                'dimensions': {'quality': 'quality'},
                'weights': {'quality': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )
    finish_review_verification.set()
    stale_review = await review_task

    assert scored.status_code == 200
    assert stale_review.status_code == 409
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.status is DatasetStatus.NEEDS_REVIEW
    assert restored.rubric is not None
    assert [candidate.completion_id for candidate in restored.completions] == [
        'candidate-a',
        'candidate-b',
    ]


@pytest.mark.asyncio
async def test_teacher_score_and_audit_roll_back_together_when_audit_write_fails(
    client, app_state, monkeypatch
):
    business_repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    class FakeGenerator:
        async def __call__(self, _prompt: str) -> str:
            return '{"dimensions":{"quality":0.8},"rationale":"supported"}'

    original_record_audit = business_repository.record_audit

    def fail_audit_write(**kwargs):
        original_record_audit(**kwargs)
        raise RuntimeError('audit store unavailable')

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeGenerator())
    monkeypatch.setattr(business_repository, 'record_audit', fail_audit_write)
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v1',
                'dimensions': {'quality': 'quality'},
                'weights': {'quality': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': 'answer a'},
                {'completion_id': 'candidate-b', 'answer': 'answer b'},
            ],
        },
    )

    assert response.status_code == 502
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.rubric is None
    assert restored.completions == []
    assert (
        business_repository._connection.execute(
            'SELECT 1 FROM audit_events WHERE object_ref = ?', (sample.sample_id,)
        ).fetchone()
        is None
    )


@pytest.mark.asyncio
async def test_review_cannot_overwrite_teacher_scores(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([sample])

    response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'rubric': {
                'version': 'forged',
                'dimensions': {'quality': 'forged'},
                'weights': {'quality': 1.0},
            },
            'completions': [],
        },
    )

    assert response.status_code == 422
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.rubric is None
    assert restored.completions == []


def test_dataset_samples_persist_across_repository_restart(tmp_path):
    database_path = tmp_path / 'business.db'
    repository = BusinessRepository(str(database_path))
    snapshot, task = create_snapshot_and_task(repository)
    sample_repository = DatasetSampleRepository(repository)
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    sample_repository.create_many([sample])
    repository.close()

    reopened_repository = BusinessRepository(str(database_path))
    try:
        reopened_samples = DatasetSampleRepository(reopened_repository)
        restored = reopened_samples.get(sample.sample_id)
        assert restored is not None
        assert restored.question == sample.question
        assert restored.provenance == sample.provenance
        assert restored.evidence == sample.evidence
    finally:
        reopened_repository.close()


def test_interrupted_generation_recovers_saved_samples_and_fails_empty_tasks(app_state):
    repository, samples, snapshot, task = app_state
    repository.update_task(task.task_id, TaskStatus.ANSWER_GENERATION, 65)
    saved = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    samples.create_many([saved])

    empty_task = repository.create_task(
        TaskCreate(
            task_type='dataset_generation',
            scenario_id=task.scenario_id,
            scenario_snapshot_version=task.scenario_snapshot_version,
            graph_scope=task.graph_scope,
        )
    )
    repository.update_task(empty_task.task_id, TaskStatus.QUESTION_GENERATION, 10)

    assert samples.recover_interrupted_tasks(repository) == 2
    assert repository.get_task(task.task_id).status is TaskStatus.REVIEW
    recovered_empty = repository.get_task(empty_task.task_id)
    assert recovered_empty.status is TaskStatus.FAILED
    assert 'interrupted' in recovered_empty.error


@pytest.mark.asyncio
async def test_review_and_exports_only_include_approved_samples(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    sample.status = DatasetStatus.NEEDS_REVIEW
    samples.create_many([sample])
    draft_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )
    approved = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review', json={'status': 'approved'}
    )
    sft_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )
    sharegpt_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'sharegpt', 'task_id': str(task.task_id)}
    )

    assert draft_export.status_code == 422
    assert approved.status_code == 200
    assert sft_export.status_code == 200
    assert b'<think>' in sft_export.content
    assert sft_export.headers['x-dataset-schema-version'] == 'alpaca.single-turn.v4'
    assert b'conversations' in sharegpt_export.content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('format_name', 'with_grpo', 'with_dpo', 'schema_version'),
    [
        ('alpaca', False, False, 'alpaca.single-turn.v4'),
        ('sharegpt', False, False, 'sharegpt.single-turn.v4'),
        ('grpo', True, False, 'grpo.parquet.v9'),
        ('dpo', False, True, 'dpo.preference.v5'),
        ('llamafactory_sft', False, False, 'llamafactory.sft.zip.v2'),
        ('llamafactory_dpo', False, True, 'llamafactory.dpo.zip.v2'),
    ],
)
async def test_export_preview_validates_all_formats_without_creating_exports(
    client, app_state, format_name, with_grpo, with_dpo, schema_version
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(
        str(task.task_id),
        with_grpo=with_grpo,
        with_dpo=with_dpo,
        snapshot=snapshot,
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    export_repository = DatasetExportRepository(repository)

    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': format_name, 'task_id': str(task.task_id)},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['format'] == format_name
    assert payload['schema_version'] == schema_version
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 1
    assert payload['invalid_sample_count'] == 0
    assert payload['sample_issues'] == []
    assert export_repository.list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status', 'is_current', 'reviewer'),
    [
        (None, True, 'test-reviewer'),
        ('unsupported', True, 'test-reviewer'),
        ('partially_supported', True, 'test-reviewer'),
        ('unsupported', False, 'test-reviewer'),
        ('supported', False, 'test-reviewer'),
        ('supported', True, ''),
        ('supported', True, '   '),
    ],
)
async def test_export_preview_and_export_require_current_supported_graph_reviews(
    client, app_state, status, is_current, reviewer
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    source = next(reference for reference in sample.evidence if reference.kind == 'episode')
    relation = next(reference for reference in sample.evidence if reference.kind == 'graph_edge')
    if status is not None:
        assert relation.relation_name is not None
        assert relation.source_node_uuid is not None
        assert relation.target_node_uuid is not None
        repository.save_graph_relation_review(
            graph_scope='books-graph',
            edge_uuid='edge-1',
            status=status,
            reviewer=reviewer,
            note='The source does not support this relation.',
            evidence_sha256=(
                relation_evidence_hash(
                    relation.excerpt,
                    [source],
                    graph_scope='books-graph',
                    edge_uuid=relation.source_id,
                    edge_name=relation.relation_name,
                    source_node_uuid=relation.source_node_uuid,
                    target_node_uuid=relation.target_node_uuid,
                )
                if is_current
                else '0' * 64
            ),
        )
    samples.create_many([sample])

    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )

    assert preview.status_code == 200, preview.text
    assert preview.json()['eligible_sample_count'] == 0
    assert preview.json()['invalid_sample_count'] == 1
    assert 'current supporting review' in preview.json()['sample_issues'][0]['errors'][0]
    assert exported.status_code == 422
    assert 'current supporting review' in exported.json()['detail']


@pytest.mark.asyncio
async def test_export_preview_reports_format_failures_for_visible_samples(client, app_state):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'dpo', 'task_id': str(task.task_id)},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 0
    assert payload['invalid_sample_count'] == 1
    assert payload['sample_issues'][0]['sample_id'] == sample.sample_id
    assert 'chosen and rejected are required' in payload['sample_issues'][0]['errors'][0]


@pytest.mark.asyncio
async def test_export_surfaces_isolated_surrogate_as_validation_error(
    client, app_state, monkeypatch
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    stored = samples.get(sample.sample_id)
    assert stored is not None
    tampered = stored.model_copy(update={'answer': 'answer with lone surrogate \ud800'})

    async def matching_samples(*_args, **_kwargs):
        return [tampered], False

    monkeypatch.setattr(generation_router, '_matching_export_samples', matching_samples)

    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )

    assert preview.status_code == 200, preview.text
    preview_payload = preview.json()
    assert preview_payload['invalid_sample_count'] == 1
    assert 'not valid UTF-8' in preview_payload['sample_issues'][0]['errors'][0]
    assert exported.status_code == 422, exported.text
    assert 'not valid UTF-8' in exported.json()['detail']


def _passed_v1_answer_validation_for_sample(sample: DatasetSample) -> dict[str, Any]:
    metadata = sample.metadata
    scenario_context = sample.scenario_context or ''
    scenario_evidence_version = metadata.get('scenario_evidence_version')
    scenario_snapshot_id = sample.provenance.scenario_snapshot_id
    think_validation = validate_generated_think(
        think=sample.think or '',
        template=str(metadata['think_template_snapshot']),
        template_version=str(metadata['think_template_version']),
        evidence=sample.evidence,
        scenario_id=sample.scenario_id,
        scenario_version=sample.scenario_version,
        scenario_snapshot_id=scenario_snapshot_id,
        scenario_context=scenario_context,
        scenario_evidence_version=(
            scenario_evidence_version if isinstance(scenario_evidence_version, str) else None
        ),
    )
    assert think_validation['status'] == 'passed', think_validation['issues']
    think_validation['attempts'] = 1
    answer_validation = validate_generated_answer(
        answer=sample.answer,
        template=str(metadata['answer_template_snapshot']),
        template_version=str(metadata['answer_template_version']),
        question=sample.question,
        scenario_context=scenario_context,
        scenario_evidence_version=(
            scenario_evidence_version if isinstance(scenario_evidence_version, str) else None
        ),
        evidence=sample.evidence,
        think_validation=think_validation,
        scenario_id=sample.scenario_id,
        scenario_version=sample.scenario_version,
        scenario_snapshot_id=scenario_snapshot_id,
    )
    assert answer_validation['status'] == 'passed', answer_validation['issues']
    answer_validation['attempts'] = 1
    answer_validation['think']['attempts'] = 1
    return answer_validation


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('target', 'field', 'expected_error'),
    [
        (
            'answer',
            'scenario_binding',
            'sample answer validation scenario binding is required',
        ),
        (
            'think',
            'template_adherence',
            'sample think validation template adherence is required',
        ),
    ],
)
async def test_export_rejects_v1_validation_metadata_missing_required_fields(
    client, app_state, target, field, expected_error
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    sample.metadata.update(
        {
            'include_think': True,
            'answer_template_snapshot': '按证据生成答案。',
            'answer_template_version': 'answer-v1',
            'think_template_snapshot': '按步骤整理。',
            'think_template_version': 'think-v1',
        }
    )
    validation = _passed_v1_answer_validation_for_sample(sample)
    if target == 'answer':
        validation = {key: value for key, value in validation.items() if key != field}
    else:
        validation = {
            **validation,
            'think': {key: value for key, value in validation['think'].items() if key != field},
        }
    sample.metadata.update(
        {
            'answer_validation_version': ANSWER_VALIDATION_VERSION,
            'answer_validation': validation,
        }
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )

    assert preview.status_code == 200, preview.text
    payload = preview.json()
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 0
    assert payload['invalid_sample_count'] == 1
    assert any(expected_error in error for error in payload['sample_issues'][0]['errors'])
    assert exported.status_code == 422, exported.text
    assert expected_error in exported.json()['detail']


@pytest.mark.asyncio
async def test_export_preview_reports_missing_parquet_dependency_as_service_unavailable(
    client, app_state, monkeypatch
):
    _, samples, snapshot, task = app_state
    samples.create_many([approved_sample(str(task.task_id), with_grpo=True, snapshot=snapshot)])

    def unavailable(*_args):
        raise generation_router.ExportPreflightUnavailable(
            'Parquet validation dependency is unavailable'
        )

    monkeypatch.setattr(generation_router, '_validate_export_sample_for_preview', unavailable)
    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'grpo', 'task_id': str(task.task_id)},
    )

    assert response.status_code == 501
    assert response.json()['detail'] == 'Parquet validation dependency is unavailable'


@pytest.mark.asyncio
async def test_export_preview_reports_think_omission_and_bounds_issue_details(client, app_state):
    repository, samples, snapshot, task = app_state
    visible_samples = [
        approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
            update={'answer': f'模拟训练答案 {index}。'}
        )
        for index in range(101)
    ]
    for sample in visible_samples:
        save_supported_reviews_for_sample(repository, sample)
    samples.create_many(visible_samples)

    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={
            'format': 'alpaca',
            'task_id': str(task.task_id),
            'include_think': False,
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['matching_approved_sample_count'] == 101
    assert payload['eligible_sample_count'] == 101
    assert len(payload['sample_issues']) == 100
    assert payload['sample_issues_truncated'] is True
    assert payload['sample_issues'][0]['warnings'] == [
        'Configured output omits this sample’s think field.'
    ]


@pytest.mark.asyncio
async def test_export_preview_does_not_disclose_samples_outside_accessible_scopes(
    client, api_app, app_state
):
    _, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    samples.create_many([sample])

    class RestrictedDocumentStore(FakeDocumentStore):
        def get(self, document_id):
            document = super().get(document_id)
            if document is not None:
                document.corpus_id = 'restricted-books'
            return document

    api_app.dependency_overrides[get_document_store] = RestrictedDocumentStore
    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'sample_ids': [sample.sample_id]},
    )

    assert response.status_code == 200, response.text
    assert response.json()['matching_approved_sample_count'] == 0
    assert response.json()['sample_issues'] == []
    assert sample.sample_id not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize('configured', [None, ' unknown '])
async def test_export_requires_explicit_business_code_version(
    client, app_state, monkeypatch, configured
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    monkeypatch.delenv('BUSINESS_CODE_VERSION', raising=False)
    monkeypatch.delenv('VCS_REF', raising=False)
    if configured is not None:
        monkeypatch.setenv('BUSINESS_CODE_VERSION', configured)

    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    exported = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )

    assert preview.status_code == 200, preview.text
    assert preview.json()['eligible_sample_count'] == 1
    assert any('production code version' in warning for warning in preview.json()['warnings'])
    assert exported.status_code == 422
    assert 'production code version' in exported.json()['detail']
    assert DatasetExportRepository(repository).list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'tamper',
    ['missing_task', 'graph_scope_mismatch', 'snapshot_id', 'scenario_context'],
)
async def test_export_requires_persisted_task_matching_snapshot_and_scope(
    client, app_state, tamper
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    if tamper == 'missing_task':
        sample = sample.model_copy(update={'task_id': str(uuid4())})
    elif tamper == 'graph_scope_mismatch':
        repository._connection.execute(
            'UPDATE dataset_tasks SET graph_scope = ? WHERE task_id = ?',
            ('other-graph', str(task.task_id)),
        )
        repository._connection.commit()
    elif tamper == 'snapshot_id':
        sample = sample.model_copy(
            update={
                'provenance': sample.provenance.model_copy(
                    update={'scenario_snapshot_id': f'{snapshot.scenario_id}:99'}
                )
            }
        )
    else:
        sample = sample.model_copy(update={'scenario_context': '{"invented":"value"}'})
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    preview = await client.post('/api/v1/datasets/export/preview', json={'format': 'alpaca'})
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})

    assert preview.status_code == 200, preview.text
    payload = preview.json()
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 0
    assert payload['invalid_sample_count'] == 1
    assert payload['sample_issues'][0]['sample_id'] == sample.sample_id
    assert payload['sample_issues'][0]['errors']
    assert exported.status_code == 422
    assert DatasetExportRepository(repository).list() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('format_name', 'tamper'),
    [
        ('grpo', 'missing_weights'),
        ('grpo', 'mismatched_reward_dimensions'),
        ('dpo', 'missing_preference_reason'),
        ('dpo', 'missing_teacher_scoring'),
        ('llamafactory_dpo', 'missing_preference_reason'),
        ('llamafactory_dpo', 'missing_teacher_scoring'),
    ],
)
async def test_export_preview_rejects_incomplete_rubric_and_dpo_review_provenance(
    client, app_state, format_name, tamper
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), with_grpo=True, with_dpo=True, snapshot=snapshot)
    if tamper == 'missing_weights':
        assert sample.rubric is not None
        sample = sample.model_copy(
            update={'rubric': sample.rubric.model_copy(update={'weights': {}})}
        )
    elif tamper == 'mismatched_reward_dimensions':
        assert sample.completions
        assert all(completion.reward is not None for completion in sample.completions)
        sample = sample.model_copy(
            update={
                'completions': [
                    completion.model_copy(
                        update={
                            'reward': cast(Any, completion.reward).model_copy(
                                update={'dimensions': {'evidence': 0.9}}
                            )
                        }
                    )
                    for completion in sample.completions
                ]
            }
        )
    elif tamper == 'missing_preference_reason':
        sample = sample.model_copy(
            update={
                'metadata': {
                    key: value
                    for key, value in sample.metadata.items()
                    if key != 'preference_reason'
                }
            }
        )
    else:
        sample = sample.model_copy(
            update={
                'metadata': {
                    key: value for key, value in sample.metadata.items() if key != 'teacher_scoring'
                }
            }
        )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    response = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': format_name, 'task_id': str(task.task_id)},
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 0
    assert payload['invalid_sample_count'] == 1
    assert payload['sample_issues'][0]['sample_id'] == sample.sample_id
    assert payload['sample_issues'][0]['errors']


@pytest.mark.asyncio
async def test_export_supports_sample_scenario_coverage_and_corpus_filters(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'coverage_units': ['关系识别', '跨文档关联']}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    exported = await client.post(
        '/api/v1/datasets/export',
        json={
            'format': 'alpaca',
            'task_id': str(task.task_id),
            'sample_ids': [sample.sample_id],
            'scenario_id': str(snapshot.scenario_id),
            'scenario_snapshot_version': snapshot.snapshot_version,
            'coverage_units': ['跨文档关联'],
            'corpus_ids': ['books'],
        },
    )

    assert exported.status_code == 200, exported.text
    manifest = (await client.get('/api/v1/datasets/exports')).json()[0]
    assert manifest['sample_ids'] == [sample.sample_id]
    assert manifest['filters']['sample_ids'] == [sample.sample_id]
    assert manifest['filters']['scenario_id'] == str(snapshot.scenario_id)
    assert manifest['filters']['scenario_snapshot_version'] == snapshot.snapshot_version
    assert manifest['filters']['coverage_units'] == ['跨文档关联']
    assert manifest['filters']['corpus_ids'] == ['books']

    empty = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'sample_ids': ['missing-sample']},
    )
    assert empty.status_code == 422


@pytest.mark.asyncio
async def test_export_api_composes_all_filters_and_records_manifest(client, app_state):
    repository, samples, snapshot, task = app_state
    approved = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={
            'sample_id': 'api-filter-b',
            'question': 'API 目标筛选问题。',
            'answer': 'API 目标筛选答案。',
            'coverage_units': ['unit-alpha', 'shared'],
        }
    )
    draft = approved.model_copy(
        update={
            'sample_id': 'api-filter-a',
            'question': 'API 草稿问题不可导出。',
            'answer': 'API 草稿答案不可导出。',
            'status': DatasetStatus.DRAFT,
            'review_reason': None,
        }
    )
    other_coverage = approved.model_copy(
        update={
            'sample_id': 'api-filter-c',
            'question': 'API 覆盖不匹配问题。',
            'answer': 'API 覆盖不匹配答案。',
            'coverage_units': ['unit-beta'],
        }
    )
    save_supported_reviews_for_sample(repository, approved)
    save_supported_reviews_for_sample(repository, other_coverage)
    samples.create_many([approved, draft, other_coverage])
    payload = {
        'format': 'alpaca',
        'task_id': str(task.task_id),
        'sample_ids': ['api-filter-c', 'api-filter-a', 'api-filter-b'],
        'sample_id_start': 'api-filter-a',
        'sample_id_end': 'api-filter-c',
        'review_status': 'approved',
        'scenario_id': str(snapshot.scenario_id),
        'scenario_snapshot_version': snapshot.snapshot_version,
        'coverage_units': ['shared', 'unit-alpha'],
        'corpus_ids': ['books'],
    }

    preview = await client.post('/api/v1/datasets/export/preview', json=payload)
    exported = await client.post('/api/v1/datasets/export', json=payload)

    assert preview.status_code == 200, preview.text
    assert preview.json()['matching_approved_sample_count'] == 1
    assert preview.json()['eligible_sample_count'] == 1
    assert exported.status_code == 200, exported.text
    body = exported.content.decode()
    assert 'API 目标筛选问题' in body
    assert 'API 草稿问题不可导出' not in body
    assert 'API 覆盖不匹配问题' not in body
    manifest = (await client.get('/api/v1/datasets/exports')).json()[0]
    assert manifest['sample_ids'] == [approved.sample_id]
    assert manifest['filters']['task_id'] == str(task.task_id)
    assert manifest['filters']['status'] == 'approved'
    assert manifest['filters']['review_status'] == 'approved'
    assert manifest['filters']['sample_ids'] == [
        'api-filter-a',
        'api-filter-b',
        'api-filter-c',
    ]
    assert manifest['filters']['sample_id_start'] == 'api-filter-a'
    assert manifest['filters']['sample_id_end'] == 'api-filter-c'
    assert manifest['filters']['scenario_id'] == str(snapshot.scenario_id)
    assert manifest['filters']['scenario_snapshot_version'] == snapshot.snapshot_version
    assert manifest['filters']['coverage_units'] == ['shared', 'unit-alpha']
    assert manifest['filters']['corpus_ids'] == ['books']
    assert manifest['validation']['approved_only'] is True


@pytest.mark.asyncio
async def test_export_api_filter_intersection_no_match(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'sample_id': 'api-nomatch-b', 'coverage_units': ['alpha']}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    payload = {
        'format': 'alpaca',
        'task_id': str(task.task_id),
        'sample_ids': [sample.sample_id],
        'sample_id_start': sample.sample_id,
        'sample_id_end': sample.sample_id,
        'review_status': 'approved',
        'scenario_id': str(snapshot.scenario_id),
        'scenario_snapshot_version': snapshot.snapshot_version,
        'coverage_units': ['beta'],
        'corpus_ids': ['books'],
    }

    preview = await client.post('/api/v1/datasets/export/preview', json=payload)
    exported = await client.post('/api/v1/datasets/export', json=payload)

    assert preview.status_code == 200, preview.text
    assert preview.json()['matching_approved_sample_count'] == 0
    assert preview.json()['eligible_sample_count'] == 0
    assert preview.json()['sample_issues'] == []
    assert exported.status_code == 422
    assert exported.json()['detail'] == 'no approved samples match the export filter'
    assert (await client.get('/api/v1/datasets/exports')).json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'review_status',
    ['draft', 'needs_review', 'rejected', 'not-a-status'],
)
async def test_export_api_rejects_non_approved_or_unknown_review_status(
    client, app_state, review_status
):
    repository, samples, snapshot, task = app_state
    approved = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'sample_id': 'api-status-approved'}
    )
    draft = approved.model_copy(
        update={
            'sample_id': 'api-status-draft',
            'status': DatasetStatus.DRAFT,
            'review_reason': None,
        }
    )
    save_supported_reviews_for_sample(repository, approved)
    samples.create_many([approved, draft])
    payload = {'format': 'alpaca', 'task_id': str(task.task_id), 'review_status': review_status}

    preview = await client.post('/api/v1/datasets/export/preview', json=payload)
    exported = await client.post('/api/v1/datasets/export', json=payload)

    assert preview.status_code == 422
    assert exported.status_code == 422
    assert preview.json()['detail']
    assert exported.json()['detail']
    assert (await client.get('/api/v1/datasets/exports')).json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize('corpus_ids', [['other-corpus'], ['books', 'other-corpus']])
async def test_export_api_denies_cross_corpus_filter(client, app_state, corpus_ids):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'sample_id': 'api-corpus-approved'}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    payload = {'format': 'alpaca', 'task_id': str(task.task_id), 'corpus_ids': corpus_ids}

    preview = await client.post('/api/v1/datasets/export/preview', json=payload)
    exported = await client.post('/api/v1/datasets/export', json=payload)

    assert preview.status_code == 403
    assert exported.status_code == 403
    assert preview.json()['detail'] == 'corpus scope is not assigned'
    assert exported.json()['detail'] == 'corpus scope is not assigned'
    assert (await client.get('/api/v1/datasets/exports')).json() == []


@pytest.mark.asyncio
async def test_export_alpaca_instruction_defaults_empty_and_accepts_explicit_override(
    client, app_state
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'instruction': ''}
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    default_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )

    assert default_export.status_code == 200, default_export.text
    assert json.loads(default_export.content)['instruction'] == ''
    default_manifest = (await client.get('/api/v1/datasets/exports')).json()[0]
    assert 'instruction' not in default_manifest['filters']

    override = 'Answer in English using only the supplied evidence.'
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id), 'instruction': override},
    )
    overridden = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(task.task_id), 'instruction': override},
    )

    assert preview.status_code == 200, preview.text
    assert preview.json()['eligible_sample_count'] == 1
    assert overridden.status_code == 200, overridden.text
    assert json.loads(overridden.content)['instruction'] == override
    manifests = (await client.get('/api/v1/datasets/exports')).json()
    overridden_manifest = next(
        manifest for manifest in manifests if manifest['filters'].get('instruction') == override
    )
    assert overridden_manifest['filters']['instruction'] == override


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'payload',
    [
        {'format': 'sharegpt', 'instruction': 'Not an Alpaca export.'},
        {'format': 'alpaca', 'instruction': '   '},
        {'format': 'alpaca', 'instruction': 'x' * 5_001},
    ],
    ids=['unsupported-format', 'blank', 'too-long'],
)
async def test_export_rejects_invalid_instruction_overrides(client, payload):
    response = await client.post('/api/v1/datasets/export/preview', json=payload)

    assert response.status_code == 422
    assert response.json()['detail']


@pytest.mark.asyncio
async def test_export_manifest_history_repeat_download_and_scope_filtering(
    client, app_state, api_app
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    exported = await client.post(
        '/api/v1/datasets/export', json={'format': 'alpaca', 'task_id': str(task.task_id)}
    )
    export_id = exported.headers['x-dataset-export-id']
    history = await client.get('/api/v1/datasets/exports')
    manifest = history.json()[0]
    downloaded = await client.get(f'/api/v1/datasets/exports/{export_id}/download')

    assert exported.status_code == 200
    assert history.status_code == 200
    assert manifest['export_id'] == export_id
    assert manifest['format'] == 'alpaca'
    assert manifest['schema_version'] == 'alpaca.single-turn.v4'
    assert manifest['sample_count'] == 1
    assert manifest['filters']['task_id'] == str(task.task_id)
    assert manifest['graph_scopes'] == ['books-graph']
    assert manifest['corpus_ids'] == ['books']
    assert manifest['source_document_ids'] == ['book-1']
    assert manifest['source_document_versions'] == [
        {
            'document_id': 'book-1',
            'corpus_id': 'books',
            'graph_scope': 'books-graph',
            'title': 'Public book',
            'author': '',
            'source_url': '',
            'authorization_note': '',
            'usage_note': '',
            'file_sha256': FILE_HASH,
            'parser_version': 'test-parser-v1',
            'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
        }
    ]
    assert manifest['code_version'] == 'test-code-version'
    assert manifest['scenario_snapshot_versions'] == [
        f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    ]
    assert manifest['scenario_snapshot_hashes'][0]['snapshot'] == (
        f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    )
    assert len(manifest['scenario_snapshot_hashes'][0]['sha256']) == 64
    assert manifest['template_versions'] == [f'{snapshot.template_id}:1']
    assert manifest['validation']['passed'] is True
    assert manifest['validation'] == {
        'passed': True,
        'approved_only': True,
        'source_provenance_verified': True,
        'schema_validated': True,
    }
    assert manifest['file_sha256'] == hashlib.sha256(exported.content).hexdigest()
    assert downloaded.status_code == 200
    assert downloaded.content == exported.content
    assert downloaded.headers['x-dataset-schema-version'] == manifest['schema_version']

    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='restricted-user',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'another-graph'},
        corpus_ids={'another-corpus'},
    )
    assert (await client.get('/api/v1/datasets/exports')).json() == []
    assert (await client.get(f'/api/v1/datasets/exports/{export_id}/download')).status_code == 404

    audit_actions = [
        row['action']
        for row in app_state[0]
        ._connection.execute(
            'SELECT action FROM audit_events WHERE object_ref = ? ORDER BY event_id',
            (export_id,),
        )
        .fetchall()
    ]
    assert audit_actions == [
        'dataset_export_created',
        'dataset_export_downloaded',
        'dataset_export_downloaded',
    ]


@pytest.mark.asyncio
async def test_export_can_be_revoked_and_download_is_denied(client, app_state, api_app):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    export_id = exported.headers['x-dataset-export-id']
    api_app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='export-admin',
        roles={BusinessRole.DATA_ADMIN},
    )

    revoked = await client.post(
        f'/api/v1/datasets/exports/{export_id}/revoke', json={'reason': '授权范围已撤回'}
    )
    denied = await client.get(f'/api/v1/datasets/exports/{export_id}/download')
    manifest = (await client.get('/api/v1/datasets/exports')).json()[0]

    assert revoked.status_code == 200
    assert revoked.json()['revoked_by'] == 'export-admin'
    assert revoked.json()['revocation_reason'] == '授权范围已撤回'
    assert denied.status_code == 410
    assert manifest['revoked_at'] is not None


@pytest.mark.asyncio
async def test_export_download_is_denied_after_manifest_expiry(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    export_id = exported.headers['x-dataset-export-id']
    payload = json.loads(
        repository._connection.execute(
            'SELECT payload FROM dataset_exports WHERE export_id = ?', (export_id,)
        ).fetchone()['payload']
    )
    payload['expires_at'] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    repository._connection.execute(
        'UPDATE dataset_exports SET payload = ? WHERE export_id = ?',
        (json.dumps(payload), export_id),
    )
    repository._connection.commit()

    denied = await client.get(f'/api/v1/datasets/exports/{export_id}/download')

    assert denied.status_code == 410
    assert denied.json()['detail'] == 'dataset export has expired'


@pytest.mark.asyncio
async def test_export_route_snapshots_configured_download_validity(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    repository.update_system_settings({'export_download_validity_days': 14}, actor='admin')
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 200
    export_id = exported.headers['x-dataset-export-id']
    payload = json.loads(
        repository._connection.execute(
            'SELECT payload FROM dataset_exports WHERE export_id = ?', (export_id,)
        ).fetchone()['payload']
    )
    created_at = datetime.fromisoformat(payload['created_at'])
    expires_at = datetime.fromisoformat(payload['expires_at'])
    assert expires_at - created_at == timedelta(days=14)

    repository.update_system_settings({'export_download_validity_days': 30}, actor='admin')
    replay = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert replay.status_code == 200
    assert replay.headers['x-dataset-export-id'] == export_id
    replayed_payload = json.loads(
        repository._connection.execute(
            'SELECT payload FROM dataset_exports WHERE export_id = ?', (export_id,)
        ).fetchone()['payload']
    )
    assert replayed_payload['expires_at'] == payload['expires_at']


@pytest.mark.asyncio
async def test_grpo_and_dpo_exports_use_serializer_validation(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), with_grpo=True, with_dpo=True, snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])
    assert GrpoExporter.to_parquet_bytes([sample])[:4] == b'PAR1'
    scenario_ref = next(ref for ref in sample.evidence if ref.kind == 'scenario_field')
    parquet_row = GrpoExporter.to_rows([sample])[0]
    assert any(
        ref['field_path'] == scenario_ref.field_path and ref['source_title'] is None
        for ref in parquet_row['evidence_refs']
    )
    assert parquet_row['rubric']['weights'] == {'evidence': 0.75, 'format': 0.25}
    assert parquet_row['completions'][0]['reward']['dimensions'] == {
        'evidence': 0.92,
        'format': 0.84,
    }
    exported_prompt = parquet_row['prompt']
    assert sample.rubric is not None
    for completion in parquet_row['completions']:
        reward = completion['reward']
        assert completion['reward_status'] == 'valid'
        assert reward['completion_id'] == completion['completion_id']
        assert reward['prompt'] == exported_prompt
        assert reward['prompt_id'] == sample.sample_id
        assert reward['rubric_id'] == sample.rubric.version
        assert reward['rubric_version'] == sample.rubric.version
        assert reward['teacher_scoring'] == sample.metadata['teacher_scoring']
        assert reward['status'] == 'valid'

    grpo_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'grpo', 'task_id': str(task.task_id)}
    )
    dpo_export = await client.post(
        '/api/v1/datasets/export', json={'format': 'dpo', 'task_id': str(task.task_id)}
    )

    assert grpo_export.status_code == 200
    assert grpo_export.headers['x-dataset-schema-version'] == 'grpo.parquet.v9'
    assert grpo_export.content[:4] == b'PAR1'
    exported_rows = read_grpo_parquet(grpo_export.content)
    exported_reward = exported_rows[0]['completions'][0]['reward']
    assert exported_reward['completion_id'] == 'completion-1'
    assert exported_reward['prompt_id'] == sample.sample_id
    assert exported_reward['teacher_scoring'] == sample.metadata['teacher_scoring']
    assert dpo_export.status_code == 200
    assert '较好答案'.encode() in dpo_export.content
    dpo_metadata = json.loads(dpo_export.content)['metadata']
    assert dpo_metadata['preference_source'] == 'teacher_scored_candidates_human_selected'
    assert dpo_metadata['chosen_completion_id'] == 'completion-1'
    assert dpo_metadata['rejected_completion_id'] == 'completion-2'
    assert dpo_metadata['preference_reviewer'] == 'reviewer-1'
    assert dpo_metadata['preference_decided_at'] == '2026-12-18T09:00:00+00:00'
    assert dpo_metadata['preference_reason'] == '候选答案甲更符合图谱证据。'
    assert dpo_metadata['teacher_scoring']['rubric_version'] == 'rubric-v1'


@pytest.mark.asyncio
async def test_llamafactory_exports_are_named_zip_packages_with_manifest_history(client, app_state):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), with_grpo=True, with_dpo=True, snapshot=snapshot)
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    sft_export = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'llamafactory_sft', 'task_id': str(task.task_id)},
    )
    dpo_export = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'llamafactory_dpo', 'task_id': str(task.task_id)},
    )

    assert sft_export.status_code == 200, sft_export.text
    assert dpo_export.status_code == 200, dpo_export.text
    expected_packages = (
        (
            sft_export,
            'llamafactory.sft.zip.v2',
            {
                'graphiti_sft': {
                    'file_name': 'data.jsonl',
                    'columns': {
                        'prompt': 'instruction',
                        'query': 'input',
                        'response': 'output',
                    },
                }
            },
            'alpaca.single-turn.v4',
        ),
        (
            dpo_export,
            'llamafactory.dpo.zip.v2',
            {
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
            },
            'dpo.preference.v5',
        ),
    )
    history = (await client.get('/api/v1/datasets/exports')).json()
    for response, schema_version, expected_info, record_schema_version in expected_packages:
        assert response.headers['content-type'] == 'application/zip'
        assert response.headers['content-disposition'] == 'attachment; filename="dataset.zip"'
        assert response.headers['x-dataset-schema-version'] == schema_version
        with ZipFile(BytesIO(response.content)) as archive:
            assert archive.namelist() == ['data.jsonl', 'dataset_info.json']
            data_lines = [
                line
                for line in archive.read('data.jsonl').decode('utf-8').split('\n')
                if line.strip()
            ]
            records = [json.loads(line) for line in data_lines]
            dataset_info = json.loads(archive.read('dataset_info.json'))
        assert isinstance(records, list) and len(records) == 1
        assert dataset_info == expected_info
        assert set(records[0]) == {'metadata_json'} | set(
            dataset_info[next(iter(dataset_info))]['columns'].values()
        )
        assert all(isinstance(value, str) for value in records[0].values())
        metadata = json.loads(records[0]['metadata_json'])
        assert metadata['sample_id'] == sample.sample_id
        assert metadata['status'] == 'approved'
        assert metadata['schema_version'] == record_schema_version

        export_id = response.headers['x-dataset-export-id']
        manifest = next(item for item in history if item['export_id'] == export_id)
        assert manifest['schema_version'] == schema_version
        assert manifest['file_name'] == 'dataset.zip'
        assert manifest['media_type'] == 'application/zip'
        assert manifest['sample_ids'] == [sample.sample_id]
        assert manifest['file_sha256'] == hashlib.sha256(response.content).hexdigest()
        downloaded = await client.get(f'/api/v1/datasets/exports/{export_id}/download')
        assert downloaded.status_code == 200
        assert downloaded.content == response.content
        assert downloaded.headers['content-type'] == 'application/zip'
        assert downloaded.headers['content-disposition'] == 'attachment; filename="dataset.zip"'


def _llamafactory_zip_payload(package: bytes) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with ZipFile(BytesIO(package)) as archive:
        assert archive.namelist() == ['data.jsonl', 'dataset_info.json']
        records = [
            json.loads(line)
            for line in archive.read('data.jsonl').decode('utf-8').split('\n')
            if line.strip()
        ]
        dataset_info = json.loads(archive.read('dataset_info.json'))
    return records, dataset_info


@pytest.mark.asyncio
@pytest.mark.parametrize('format_name', ['llamafactory_sft', 'llamafactory_dpo'])
async def test_llamafactory_trainer_only_export_is_opt_in_and_keeps_canonical_archive(
    client, app_state, format_name
):
    repository, samples, snapshot, task = app_state
    sample = approved_sample(
        str(task.task_id),
        with_dpo=format_name == 'llamafactory_dpo',
        snapshot=snapshot,
    )
    save_supported_reviews_for_sample(repository, sample)
    samples.create_many([sample])

    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={
            'format': format_name,
            'task_id': str(task.task_id),
            'trainer_only': True,
        },
    )
    canonical = await client.post(
        '/api/v1/datasets/export',
        json={'format': format_name, 'task_id': str(task.task_id)},
    )
    projected = await client.post(
        '/api/v1/datasets/export',
        json={
            'format': format_name,
            'task_id': str(task.task_id),
            'trainer_only': True,
        },
    )

    assert preview.status_code == 200, preview.text
    assert preview.json()['trainer_only'] is True
    assert any('canonical package' in warning for warning in preview.json()['warnings'])
    assert canonical.status_code == 200, canonical.text
    assert projected.status_code == 200, projected.text
    assert canonical.headers['x-dataset-artifact-kind'] == 'canonical'
    assert projected.headers['x-dataset-artifact-kind'] == 'trainer-only-projection'
    assert projected.headers['content-disposition'] == (
        'attachment; filename="dataset-trainer-only.zip"'
    )
    assert projected.headers['x-dataset-projection-schema-version'] == (
        'llamafactory.trainer-only.zip.v1'
    )
    canonical_sha256 = hashlib.sha256(canonical.content).hexdigest()
    projected_sha256 = hashlib.sha256(projected.content).hexdigest()
    assert projected.headers['x-dataset-projection-of'] == canonical_sha256
    assert projected.headers['x-dataset-projection-file-sha256'] == projected_sha256

    canonical_records, canonical_info = _llamafactory_zip_payload(canonical.content)
    projected_records, projected_info = _llamafactory_zip_payload(projected.content)
    assert projected_info == canonical_info
    assert all('metadata_json' in record for record in canonical_records)
    assert all('metadata_json' not in record for record in projected_records)
    assert [
        {key: value for key, value in record.items() if key != 'metadata_json'}
        for record in canonical_records
    ] == projected_records

    manifests = (await client.get('/api/v1/datasets/exports')).json()
    canonical_manifest = next(
        item for item in manifests if item['export_id'] == canonical.headers['x-dataset-export-id']
    )
    projection_manifest = next(
        item for item in manifests if item['export_id'] == projected.headers['x-dataset-export-id']
    )
    assert 'trainer_only' not in canonical_manifest['filters']
    assert 'trainer_only_projection' not in canonical_manifest['validation']
    assert projection_manifest['filters']['trainer_only'] is True
    projection = projection_manifest['validation']['trainer_only_projection']
    assert projection == {
        'schema_version': 'llamafactory.trainer-only.zip.v1',
        'source_schema_version': canonical_manifest['schema_version'],
        'source_file_sha256': canonical_sha256,
        'file_sha256': projected_sha256,
        'removed_columns': ['metadata_json'],
        'canonical_artifact_retained': True,
    }
    # The retained archive and every history download stay metadata-rich.
    assert projection_manifest['file_sha256'] == canonical_sha256
    downloaded = await client.get(
        f'/api/v1/datasets/exports/{projection_manifest["export_id"]}/download'
    )
    assert downloaded.status_code == 200
    assert downloaded.content == canonical.content
    assert hashlib.sha256(downloaded.content).hexdigest() == projection_manifest['file_sha256']


@pytest.mark.asyncio
async def test_export_rejects_trainer_only_for_non_llamafactory_formats(client):
    for format_name in ('alpaca', 'sharegpt', 'grpo', 'dpo'):
        response = await client.post(
            '/api/v1/datasets/export/preview',
            json={'format': format_name, 'trainer_only': True},
        )
        assert response.status_code == 422, format_name
        assert response.json()['detail']


def _admission_settings() -> SimpleNamespace:
    return SimpleNamespace(
        model_name='test-model',
        openai_api_key='test-key',
        openai_base_url='https://llm.example/v1',
        business_model_call_concurrency=4,
        business_model_call_actor_concurrency=1,
        business_model_call_actor_window_limit=100,
        business_model_call_actor_window_seconds=60,
    )


def _scoring_request(version: str = 'rubric-v2') -> dict[str, Any]:
    return {
        'rubric': {
            'version': version,
            'dimensions': {'evidence': 'evidence fidelity', 'format': 'format compliance'},
            'weights': {'evidence': 0.75, 'format': 0.25},
        },
        'candidates': [
            {'completion_id': 'candidate-a', 'answer': '候选答案甲'},
            {'completion_id': 'candidate-b', 'answer': '候选答案乙'},
        ],
    }


def _scorable_sample(app_state) -> DatasetSample:
    business_repository, samples, snapshot, task = app_state
    sample = approved_sample(str(task.task_id), snapshot=snapshot).model_copy(
        update={'status': DatasetStatus.NEEDS_REVIEW}
    )
    save_supported_reviews_for_sample(business_repository, sample)
    samples.create_many([sample])
    return sample


@pytest.mark.asyncio
async def test_teacher_scoring_bounds_actor_concurrency(client, app_state, api_app, monkeypatch):
    sample = _scorable_sample(app_state)
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingGenerator:
        async def __call__(self, _prompt: str) -> str:
            started.set()
            await release.wait()
            return '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"aligned"}'

    monkeypatch.setitem(api_app.dependency_overrides, get_settings, _admission_settings)
    monkeypatch.setattr(
        generation_router, 'OpenAICompatibleGenerator', lambda **_: BlockingGenerator()
    )
    first = asyncio.create_task(
        client.post(f'/api/v1/samples/{sample.sample_id}/score', json=_scoring_request())
    )
    await asyncio.wait_for(started.wait(), timeout=5)
    try:
        second = await asyncio.wait_for(
            client.post(f'/api/v1/samples/{sample.sample_id}/score', json=_scoring_request()),
            timeout=2,
        )
    finally:
        release.set()
    first_response = await asyncio.wait_for(first, timeout=5)

    assert first_response.status_code == 200, first_response.text
    assert second.status_code == 429, second.text
    assert second.json()['detail'] == (
        'active model call limit reached for this account; retry later'
    )
    assert int(second.headers['Retry-After']) >= 1
    assert 'llm.example' not in second.text
    assert 'test-key' not in second.text


@pytest.mark.asyncio
async def test_teacher_scoring_idempotency_replays_recorded_score(
    client, app_state, api_app, monkeypatch
):
    business_repository, _, _, _ = app_state
    sample = _scorable_sample(app_state)
    calls = 0

    class CountingGenerator:
        async def __call__(self, _prompt: str) -> str:
            nonlocal calls
            calls += 1
            return '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"aligned"}'

    monkeypatch.setitem(api_app.dependency_overrides, get_settings, _admission_settings)
    monkeypatch.setattr(
        generation_router, 'OpenAICompatibleGenerator', lambda **_: CountingGenerator()
    )
    url = f'/api/v1/samples/{sample.sample_id}/score'
    headers = {'Idempotency-Key': 'score-1'}

    first = await client.post(url, json=_scoring_request(), headers=headers)
    second = await client.post(url, json=_scoring_request(), headers=headers)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json() == second.json()
    assert calls == 2
    assert first.json()['metadata']['teacher_scoring']['actor'] == 'reviewer-1'


@pytest.mark.asyncio
async def test_teacher_scoring_idempotency_conflicts_and_stale_replays(
    client, app_state, api_app, monkeypatch
):
    samples = app_state[1]
    sample = _scorable_sample(app_state)
    calls = 0

    class CountingGenerator:
        async def __call__(self, _prompt: str) -> str:
            nonlocal calls
            calls += 1
            return '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"aligned"}'

    monkeypatch.setitem(api_app.dependency_overrides, get_settings, _admission_settings)
    monkeypatch.setattr(
        generation_router, 'OpenAICompatibleGenerator', lambda **_: CountingGenerator()
    )
    url = f'/api/v1/samples/{sample.sample_id}/score'
    headers = {'Idempotency-Key': 'score-stale'}
    first = await client.post(url, json=_scoring_request(), headers=headers)
    assert first.status_code == 200, first.text

    conflict = await client.post(url, json=_scoring_request(version='rubric-v3'), headers=headers)
    assert conflict.status_code == 409
    assert conflict.json()['detail'] == ('idempotency key is already bound to a different request')

    samples.update_review(
        sample.model_copy(update={'metadata': {**sample.metadata, 'review_note': 'changed'}})
    )
    stale = await client.post(url, json=_scoring_request(), headers=headers)
    assert stale.status_code == 409
    assert stale.json()['detail'] == (
        'the resource changed after the original request; use a new idempotency key'
    )
    assert calls == 2


@pytest.mark.asyncio
async def test_teacher_scoring_partial_audit_failure_leaves_no_replay(
    client, app_state, api_app, monkeypatch
):
    business_repository, samples, _, _ = app_state
    sample = _scorable_sample(app_state)
    calls = 0

    class CountingGenerator:
        async def __call__(self, _prompt: str) -> str:
            nonlocal calls
            calls += 1
            return '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"aligned"}'

    original_record_audit = business_repository.record_audit
    fail_once = {'value': True}

    def fail_audit_once(**kwargs):
        original_record_audit(**kwargs)
        if fail_once['value']:
            fail_once['value'] = False
            raise RuntimeError('audit store unavailable')

    monkeypatch.setitem(api_app.dependency_overrides, get_settings, _admission_settings)
    monkeypatch.setattr(
        generation_router, 'OpenAICompatibleGenerator', lambda **_: CountingGenerator()
    )
    monkeypatch.setattr(business_repository, 'record_audit', fail_audit_once)
    url = f'/api/v1/samples/{sample.sample_id}/score'
    headers = {'Idempotency-Key': 'score-partial'}

    failed = await client.post(url, json=_scoring_request(), headers=headers)
    assert failed.status_code == 502
    assert calls == 2
    restored = samples.get(sample.sample_id)
    assert restored is not None
    assert restored.rubric is None

    retried = await client.post(url, json=_scoring_request(), headers=headers)
    assert retried.status_code == 200, retried.text
    assert calls == 4
    assert retried.json()['rubric']['version'] == 'rubric-v2'


@pytest.mark.asyncio
async def test_teacher_scoring_renews_lease_while_model_runs(
    client, app_state, api_app, monkeypatch
):
    business_repository, _, _, _ = app_state
    sample = _scorable_sample(app_state)
    started = asyncio.Event()
    release = asyncio.Event()

    class BlockingGenerator:
        async def __call__(self, _prompt: str) -> str:
            started.set()
            await release.wait()
            return '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"aligned"}'

    monkeypatch.setitem(api_app.dependency_overrides, get_settings, _admission_settings)
    monkeypatch.setitem(
        api_app.dependency_overrides,
        get_model_call_admission,
        lambda: ModelCallAdmission(
            business_repository,
            global_limit=4,
            actor_limit=1,
            actor_window_limit=100,
            actor_window_seconds=60,
            lease_seconds=1,
            max_lifetime_seconds=60,
        ),
    )
    monkeypatch.setattr(
        generation_router, 'OpenAICompatibleGenerator', lambda **_: BlockingGenerator()
    )
    url = f'/api/v1/samples/{sample.sample_id}/score'
    first = asyncio.create_task(client.post(url, json=_scoring_request()))
    await asyncio.wait_for(started.wait(), timeout=5)
    try:
        # The lease is one second; the running score must renew it.
        await asyncio.sleep(1.6)
        second = await asyncio.wait_for(client.post(url, json=_scoring_request()), timeout=5)
    finally:
        release.set()
    first_response = await asyncio.wait_for(first, timeout=10)

    assert first_response.status_code == 200, first_response.text
    assert second.status_code == 429, second.text
    assert second.json()['detail'] == (
        'active model call limit reached for this account; retry later'
    )


@pytest.mark.asyncio
async def test_teacher_scoring_stale_completion_rolls_back(client, app_state, api_app, monkeypatch):
    business_repository, samples, _, _ = app_state
    sample = _scorable_sample(app_state)
    started = asyncio.Event()
    release = asyncio.Event()
    instances = {'count': 0}

    class ControlledGenerator:
        def __init__(self) -> None:
            instances['count'] += 1
            self.index = instances['count']

        async def __call__(self, _prompt: str) -> str:
            if self.index == 1:
                started.set()
                await release.wait()
                return '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"aligned"}'
            raise RuntimeError('upstream model failed')

    monkeypatch.setitem(api_app.dependency_overrides, get_settings, _admission_settings)
    monkeypatch.setitem(
        api_app.dependency_overrides,
        get_model_call_admission,
        lambda: ModelCallAdmission(
            business_repository,
            global_limit=4,
            actor_limit=1,
            actor_window_limit=100,
            actor_window_seconds=60,
            lease_seconds=1,
            max_lifetime_seconds=60,
        ),
    )
    monkeypatch.setattr(
        generation_router, 'OpenAICompatibleGenerator', lambda **_: ControlledGenerator()
    )
    url = f'/api/v1/samples/{sample.sample_id}/score'
    headers = {'Idempotency-Key': 'score-stale'}
    first = asyncio.create_task(client.post(url, json=_scoring_request(), headers=headers))
    await asyncio.wait_for(started.wait(), timeout=5)
    # Simulate the lease being declared lost while the score is still running.
    business_repository._connection.execute(
        "UPDATE business_model_call_admissions SET status = 'expired'"
    )
    business_repository._connection.commit()
    # The retry reclaims the lease and then fails without persisting a sample.
    second = await client.post(url, json=_scoring_request(), headers=headers)
    assert second.status_code == 502, second.text

    release.set()
    first_response = await asyncio.wait_for(first, timeout=10)

    # The stale score must not commit a sample or a replay receipt.
    assert first_response.status_code == 409, first_response.text
    stored = samples.get(sample.sample_id)
    assert stored is not None
    assert stored.rubric is None


def _sample_audit_events(repository: BusinessRepository, sample_id: str) -> list[dict[str, Any]]:
    rows = repository._connection.execute(
        'SELECT actor, action, details_json FROM audit_events '
        'WHERE object_ref = ? ORDER BY event_id',
        (sample_id,),
    ).fetchall()
    return [dict(row) for row in rows]


@pytest.mark.asyncio
async def test_scoring_and_review_permissions_keep_actor_separation(
    client, app_state, api_app, monkeypatch
):
    """TODO 7.8: scoring and preference review stay with separate roles and actors."""

    business_repository, samples, _, _ = app_state
    sample = _scorable_sample(app_state)
    preparer = BusinessPrincipal(
        subject='preparer-1',
        roles={BusinessRole.DATA_PREPARER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    reviewer = BusinessPrincipal(
        subject='reviewer-1',
        roles={BusinessRole.REVIEWER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    api_app.dependency_overrides[get_business_principal] = lambda: preparer
    teacher_calls: list[str] = []
    outputs = iter(
        [
            '{"dimensions":{"evidence":0.9,"format":0.8},"rationale":"evidence aligned"}',
            '{"dimensions":{"evidence":0.5,"format":0.6},"rationale":"partial support"}',
        ]
    )

    class FakeTeacher:
        async def __call__(self, prompt: str) -> str:
            teacher_calls.append(prompt)
            return next(outputs)

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', lambda **_: FakeTeacher())

    scored_response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score', json=_scoring_request()
    )
    assert scored_response.status_code == 200, scored_response.text
    scored = scored_response.json()
    assert len(teacher_calls) == 2
    assert scored['status'] == DatasetStatus.NEEDS_REVIEW.value
    assert scored['metadata']['teacher_scoring']['actor'] == 'preparer-1'
    assert [item['completion_id'] for item in scored['completions']] == [
        'candidate-a',
        'candidate-b',
    ]
    assert [item['reward']['total'] for item in scored['completions']] == pytest.approx(
        [0.875, 0.525]
    )
    evidence_sha256 = scored['metadata']['teacher_scoring']['evidence_sha256']

    audit_after_scoring = _sample_audit_events(business_repository, sample.sample_id)
    assert [(row['actor'], row['action']) for row in audit_after_scoring] == [
        ('preparer-1', 'dataset_sample_scored')
    ]
    stored_after_scoring = samples.get(sample.sample_id)
    assert stored_after_scoring is not None
    expected_evidence_sha256 = hashlib.sha256(
        json.dumps(
            [reference.model_dump(mode='json') for reference in stored_after_scoring.evidence],
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        ).encode()
    ).hexdigest()
    assert evidence_sha256 == expected_evidence_sha256

    denied_review = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': '候选答案乙',
            'rejected': '候选答案甲',
            'reason': '制备人员不应自行审核',
        },
    )
    assert denied_review.status_code == 403
    assert denied_review.json()['detail'] == 'insufficient business role'
    stored_after_denied_review = samples.get(sample.sample_id)
    assert stored_after_denied_review is not None
    assert stored_after_denied_review.model_dump() == stored_after_scoring.model_dump()
    assert _sample_audit_events(business_repository, sample.sample_id) == audit_after_scoring

    api_app.dependency_overrides[get_business_principal] = lambda: reviewer
    constructed_clients: list[dict[str, Any]] = []

    def unexpected_model_client(**kwargs: Any) -> None:
        constructed_clients.append(kwargs)
        raise AssertionError('scoring must be denied before constructing a model client')

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', unexpected_model_client)
    denied_score = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json=_scoring_request(version='rubric-v3'),
    )
    assert denied_score.status_code == 403
    assert denied_score.json()['detail'] == 'insufficient business role'
    assert constructed_clients == []
    stored_after_denied_score = samples.get(sample.sample_id)
    assert stored_after_denied_score is not None
    assert stored_after_denied_score.model_dump() == stored_after_scoring.model_dump()

    reason = '人工复核：乙候选虽教师分较低，但引用页码完整且证据可逐条核对。'
    reviewed_response = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={
            'status': DatasetStatus.APPROVED.value,
            'chosen': '候选答案乙',
            'rejected': '候选答案甲',
            'reason': reason,
        },
    )
    assert reviewed_response.status_code == 200, reviewed_response.text
    reviewed = reviewed_response.json()
    assert reviewed['status'] == DatasetStatus.APPROVED.value
    assert reviewed['evidence'] == scored['evidence']
    assert reviewed['rubric'] == scored['rubric']
    assert [item['completion_id'] for item in reviewed['completions']] == [
        'candidate-a',
        'candidate-b',
    ]
    assert [item['reward'] for item in reviewed['completions']] == [
        item['reward'] for item in scored['completions']
    ]
    assert reviewed['metadata']['teacher_scoring'] == scored['metadata']['teacher_scoring']
    assert reviewed['metadata']['teacher_scoring']['evidence_sha256'] == evidence_sha256
    preference_source = reviewed['metadata']['preference_source']
    assert preference_source == 'teacher_scored_candidates_human_selected'
    assert reviewed['metadata']['chosen_completion_id'] == 'candidate-b'
    assert reviewed['metadata']['rejected_completion_id'] == 'candidate-a'
    assert reviewed['metadata']['preference_reviewer'] == 'reviewer-1'
    assert reviewed['metadata']['preference_reason'] == reason

    audit = _sample_audit_events(business_repository, sample.sample_id)
    assert [(row['actor'], row['action']) for row in audit] == [
        ('preparer-1', 'dataset_sample_scored'),
        ('reviewer-1', 'dataset_sample_review_approved'),
    ]
    assert audit[0]['actor'] != audit[1]['actor']
    scoring_details = json.loads(audit[0]['details_json'])
    assert scoring_details['completion_ids'] == ['candidate-a', 'candidate-b']
    preference_details = json.loads(audit[1]['details_json'])
    assert preference_details['status'] == DatasetStatus.APPROVED.value
    assert preference_details['chosen_completion_id'] == 'candidate-b'
    assert preference_details['rejected_completion_id'] == 'candidate-a'
    assert preference_details['preference_reviewer'] == 'reviewer-1'
    assert preference_details['preference_reason'] == reason


class BoundedIterationGraph(FakeGraphiti):
    """Expose two verified goal edges and script answer retrieval per question."""

    def __init__(
        self,
        answer_edges_by_question: dict[str, list[str]] | None = None,
        default_answer_edges: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.answer_edges_by_question = answer_edges_by_question or {}
        self.default_answer_edges = default_answer_edges or []
        self.search_queries: list[str] = []

    def _edge(self, edge_uuid: str) -> SimpleNamespace:
        return SimpleNamespace(
            uuid=edge_uuid,
            group_id='books-graph',
            name=self.edge_name,
            fact='实体甲与实体乙存在关系。',
            source_node_uuid=self.source_node_uuid,
            target_node_uuid=self.target_node_uuid,
            episodes=[EPISODE_ID],
        )

    async def search(self, *, group_ids, query, scope, limit):
        self.group_ids.append(group_ids)
        self.search_queries.append(query)
        edge_ids = (
            ['edge-1', 'edge-2']
            if query.startswith('关系识别')
            else self.answer_edges_by_question.get(query, self.default_answer_edges)
        )
        edges = [self._edge(edge_uuid) for edge_uuid in edge_ids]
        episodes = [self.episode_nodes[EPISODE_ID]] if edges else []
        return SimpleNamespace(edges=edges, episodes=episodes)


def _iteration_request(snapshot, **policy_fields: Any) -> GenerationRequest:
    return generation_request(snapshot).model_copy(
        update={
            'question_count': policy_fields.pop('question_count', 2),
            'coverage_iteration': CoverageIterationPolicy(**policy_fields),
        }
    )


@pytest.mark.asyncio
async def test_generation_policy_refills_after_first_pass_leaves_coverage_gap(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph({'问题一？': ['edge-1'], '问题二？': ['edge-2']})
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(repository, graphiti, document_store, edge_uuid='edge-2')
    question_prompts: list[str] = []
    outputs = iter(['["问题一？"]', '分析一。', '回答一。', '["问题二？"]', '分析二。', '回答二。'])

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            question_prompts.append(prompt)
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot, question_count=2, max_rounds_per_goal=2, coverage_threshold=1.0
    )

    result = await service.generate(str(task.task_id), request)

    # The first pass admitted one sample and left one candidate unit uncovered,
    # so exactly one bounded refill asked for the remaining budget.
    assert len(question_prompts) == 2
    assert '目标数量：2' in question_prompts[0]
    assert '目标数量：1' in question_prompts[1]
    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 2
    assert result.stop_reason == 'coverage_threshold_met'
    assert result.covered_coverage_unit_ids == ['graph_edge:edge-1', 'graph_edge:edge-2']
    assert result.uncovered_coverage_unit_ids == []
    assert result.coverage_exhaustive is False
    assert result.coverage_iteration == CoverageIterationPolicy(
        max_rounds_per_goal=2, coverage_threshold=1.0
    )
    assert result.question_generation_call_count == 2
    assert result.candidate_attempt_count == 2
    assert result.candidate_attempt_limit == 4
    goal_coverage = result.coverage[0]
    assert goal_coverage.status == 'covered'
    assert goal_coverage.generation_rounds == 2
    assert goal_coverage.candidate_attempt_count == 2
    assert goal_coverage.coverage_threshold_met is True


def test_coverage_threshold_uses_exact_basis_points_and_half_up_rounding():
    assert _coverage_meets_threshold(2, 3, 0.6666) is True
    assert _coverage_meets_threshold(2, 3, 0.6667) is False
    assert _coverage_meets_threshold(1, 3, 0.3333) is True
    assert _coverage_meets_threshold(1, 3, 0.3334) is False
    # Exact equality on the configured threshold counts as met.
    assert _coverage_meets_threshold(3, 4, 0.75) is True
    assert _coverage_meets_threshold(3, 4, 0.7501) is False
    assert _coverage_meets_threshold(0, 4, 0.0) is True
    assert _coverage_meets_threshold(0, 4, 0.0001) is False
    # A goal with no verified candidate unit cannot claim positive coverage.
    assert _coverage_meets_threshold(0, 0, 0.0) is True
    assert _coverage_meets_threshold(0, 0, 0.1) is False
    assert _coverage_threshold_basis_points(0.66664) == 6666
    assert _coverage_threshold_basis_points(0.66665) == 6667
    assert _coverage_threshold_basis_points(1.0) == 10_000
    with pytest.raises(ValueError, match='non-negative'):
        _coverage_meets_threshold(-1, 2, 0.5)


def test_candidate_attempt_limit_combines_configured_and_derived_bounds(app_state):
    _, _, snapshot, _ = app_state
    one_pass = generation_request(snapshot).model_copy(update={'question_count': 5})
    assert _candidate_attempt_limit(one_pass) == 5
    derived = one_pass.model_copy(
        update={'coverage_iteration': CoverageIterationPolicy(max_rounds_per_goal=2)}
    )
    assert _candidate_attempt_limit(derived) == 10
    configured = one_pass.model_copy(
        update={
            'coverage_iteration': CoverageIterationPolicy(
                max_rounds_per_goal=2, max_candidate_attempts=7
            )
        }
    )
    assert _candidate_attempt_limit(configured) == 7
    upper_bound = one_pass.model_copy(
        update={
            'coverage_iteration': CoverageIterationPolicy(
                max_rounds_per_goal=3, max_candidate_attempts=100
            )
        }
    )
    assert _candidate_attempt_limit(upper_bound) == 15


def test_coverage_iteration_policy_defaults_and_bounds():
    default = CoverageIterationPolicy()
    assert default.version == 'coverage-iteration.v1'
    assert default.max_rounds_per_goal == 2
    assert default.max_candidate_attempts is None
    assert default.coverage_threshold == 1.0
    for invalid in (
        {'max_rounds_per_goal': 0},
        {'max_rounds_per_goal': 5},
        {'max_candidate_attempts': 0},
        {'max_candidate_attempts': 201},
        {'coverage_threshold': -0.01},
        {'coverage_threshold': 1.01},
        {'version': 'coverage-iteration.v2'},
        {'unexpected': True},
    ):
        with pytest.raises(ValidationError):
            CoverageIterationPolicy.model_validate(invalid)


def test_generation_request_identity_omits_default_policy_and_binds_configured_policy(app_state):
    _, _, snapshot, _ = app_state
    request = generation_request(snapshot)
    legacy_payload = generation_request_identity_payload(request)
    assert 'coverage_iteration' not in legacy_payload
    assert 'question_similarity' not in legacy_payload
    assert 'output_mode' not in legacy_payload
    assert 'multi_turn_assistant_turns' not in legacy_payload
    assert 'clarification_enabled' not in legacy_payload
    assert 'clarification_triggers' not in legacy_payload
    assert legacy_payload == {
        key: value
        for key, value in request.model_dump(mode='json').items()
        if key
        not in {
            'coverage_iteration',
            'question_similarity',
            'output_mode',
            'multi_turn_assistant_turns',
            'clarification_enabled',
            'clarification_triggers',
            'multi_turn_steps',
            'multi_turn_tools',
            'decision_chain_id',
            'decision_chain_version',
            'scenario_chain_pair_id',
            'think_template_ref',
            'answer_template_ref',
        }
    }

    configured = request.model_copy(
        update={
            'coverage_iteration': CoverageIterationPolicy(
                max_rounds_per_goal=3,
                max_candidate_attempts=5,
                coverage_threshold=0.5,
            )
        }
    )
    payload = generation_request_identity_payload(configured)
    assert payload['coverage_iteration'] == {
        'version': 'coverage-iteration.v1',
        'max_rounds_per_goal': 3,
        'max_candidate_attempts': 5,
        'coverage_threshold': 0.5,
    }


def test_stored_legacy_generation_result_defaults_iteration_fields():
    restored = GenerationResult.model_validate(
        {
            'task_id': 'task-1',
            'sample_ids': ['sample-a'],
            'status': 'review',
            'question_count': 1,
            'retrieved_evidence_count': 0,
            'duplicate_question_count': 0,
            'unsupported_question_count': 0,
            'coverage_goals': ['goal'],
            'coverage': [
                {
                    'goal': 'goal',
                    'matched': True,
                    'evidence_count': 1,
                    'generated_question_count': 1,
                    'duplicate_question_count': 0,
                    'unsupported_question_count': 0,
                    'supported_sample_count': 1,
                    'status': 'covered',
                }
            ],
            'uncovered_goals': [],
            'stop_reason': 'question_budget_exhausted',
            'coverage_note': 'legacy report',
        }
    )
    assert restored.coverage_iteration is None
    assert restored.question_generation_call_count == 0
    assert restored.candidate_attempt_count == 0
    assert restored.candidate_attempt_limit == 0
    assert restored.coverage_exhaustive is False
    assert restored.coverage[0].generation_rounds == 0
    assert restored.coverage[0].candidate_attempt_count == 0
    assert restored.coverage[0].coverage_threshold_met is False
    assert restored.question_similarity is None
    assert restored.duplicate_report is None
    assert restored.termination is None


@pytest.mark.asyncio
async def test_generation_policy_stops_at_max_rounds(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph(default_answer_edges=['edge-1'])
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(repository, graphiti, document_store, edge_uuid='edge-2')
    question_prompts: list[str] = []
    outputs = iter(['["问题一？"]', '分析一。', '回答一。', '["问题二？"]', '分析二。', '回答二。'])

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            question_prompts.append(prompt)
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot, question_count=3, max_rounds_per_goal=2, coverage_threshold=1.0
    )

    result = await service.generate(str(task.task_id), request)

    assert len(question_prompts) == 2
    assert result.question_count == 2
    assert result.stop_reason == 'retry_budget_exhausted'
    assert result.covered_coverage_unit_ids == ['graph_edge:edge-1']
    assert result.uncovered_coverage_unit_ids == ['graph_edge:edge-2']
    assert result.question_generation_call_count == 2
    assert result.candidate_attempt_count == 2
    assert result.coverage[0].generation_rounds == 2
    assert result.coverage[0].coverage_threshold_met is False


@pytest.mark.asyncio
async def test_generation_policy_stops_at_candidate_attempt_budget(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph(default_answer_edges=['edge-1'])
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(repository, graphiti, document_store, edge_uuid='edge-2')
    question_prompts: list[str] = []
    outputs = iter(['["问题一？", "问题二？"]', '分析一。', '回答一。', '分析二。', '回答二。'])

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            question_prompts.append(prompt)
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot,
        question_count=3,
        max_rounds_per_goal=3,
        max_candidate_attempts=2,
        coverage_threshold=1.0,
    )

    result = await service.generate(str(task.task_id), request)

    # One call produced both allowed candidates; the attempt bound, not the
    # round or question bound, stopped the refill.
    assert len(question_prompts) == 1
    assert '目标数量：2' in question_prompts[0]
    assert result.question_count == 2
    assert result.stop_reason == 'candidate_attempt_budget_exhausted'
    assert result.question_generation_call_count == 1
    assert result.candidate_attempt_count == 2
    assert result.candidate_attempt_limit == 2


@pytest.mark.asyncio
async def test_generation_policy_reports_goal_budget_exhaustion_with_uncovered_units(app_state):
    repository, samples, snapshot, task = app_state
    edge_facts = {
        'edge-a': '目标甲关系。',
        'edge-b1': '目标乙关系一。',
        'edge-b2': '目标乙关系二。',
    }
    graphiti = ScriptedCoverageGraph(
        goal_edges={'目标甲': ['edge-a'], '目标乙': ['edge-b1', 'edge-b2']},
        answer_edges={
            '问题甲一？': ['edge-a'],
            '问题甲二？': ['edge-a'],
            '问题乙一？': ['edge-b1'],
            '问题乙二？': ['edge-b1'],
        },
        edge_facts=edge_facts,
    )
    document_store = FakeDocumentStore()
    _save_relation_reviews(repository, graphiti, document_store, edge_facts)
    llm_call, _prompts = _scripted_llm(
        ['["问题甲一？", "问题甲二？"]', '["问题乙一？", "问题乙二？"]']
    )
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot,
        question_count=4,
        max_rounds_per_goal=2,
        max_candidate_attempts=4,
        coverage_threshold=0.75,
    ).model_copy(update={'coverage_goals': ['目标甲', '目标乙']})

    result = await service.generate(str(task.task_id), request)

    # Each goal was asked once and returned both requested questions. The first
    # goal met its threshold after one admitted sample; the second admitted both
    # samples but covered only one of its two units.
    assert result.status is TaskStatus.REVIEW, result.coverage_note
    assert result.question_count == 3
    assert result.question_generation_call_count == 2
    assert result.candidate_attempt_count == 4
    first, second = result.coverage
    assert first.supported_sample_count == 1
    assert first.coverage_threshold_met is True
    assert first.covered_coverage_unit_ids == ['graph_edge:edge-a']
    assert second.supported_sample_count == 2
    assert second.coverage_threshold_met is False
    assert second.covered_coverage_unit_ids == ['graph_edge:edge-b1']
    assert second.uncovered_coverage_unit_ids == ['graph_edge:edge-b2']
    # The second goal used its whole allocation while a unit stayed uncovered,
    # so the run must report that allocation exhaustion instead of blaming a
    # short model reply.
    assert result.stop_reason == 'goal_question_budget_exhausted'


@pytest.mark.asyncio
async def test_generation_policy_deduplicates_across_rounds_and_existing_scope(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph(default_answer_edges=['edge-1'])
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(repository, graphiti, document_store, edge_uuid='edge-2')
    samples.create_many([approved_sample('earlier-task', snapshot=snapshot)])
    outputs = iter(
        [
            '["模拟问题？", "新问题一？"]',
            '分析一。',
            '回答一。',
            '["新问题一？"]',
        ]
    )

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot, question_count=2, max_rounds_per_goal=2, coverage_threshold=1.0
    )

    result = await service.generate(str(task.task_id), request)

    # The historical question and the question accepted in round one both
    # block the round-two repeat, and no second sample is admitted.
    assert result.question_count == 1
    assert result.duplicate_question_count == 2
    assert result.coverage[0].duplicate_question_count == 2
    assert result.stop_reason == 'retry_budget_exhausted'
    assert len(samples.list(task_id=str(task.task_id))) == 1


@pytest.mark.asyncio
async def test_generation_policy_reports_no_answer_evidence_within_rounds(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    question_prompts: list[str] = []
    outputs = iter(['["问题一？"]', '["问题二？"]'])

    async def llm_call(prompt: str) -> str:
        if '生成训练样本问题' in prompt:
            question_prompts.append(prompt)
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot, question_count=2, max_rounds_per_goal=2, coverage_threshold=1.0
    )

    result = await service.generate(str(task.task_id), request)

    assert len(question_prompts) == 2
    assert result.status is TaskStatus.FAILED
    assert result.stop_reason == 'no_supported_samples'
    assert result.sample_ids == []
    assert result.unsupported_question_count == 2
    assert result.question_generation_call_count == 2
    assert samples.list(task_id=str(task.task_id)) == []
    failed_task = repository.get_task(task.task_id)
    assert failed_task.status is TaskStatus.FAILED
    assert (
        failed_task.error
        == make_generation_diagnostic(
            GEN_NO_SUPPORTED_SAMPLES,
            stage=STAGE_ANSWER_GENERATION,
            task_id=str(task.task_id),
        ).public_message()
    )


@pytest.mark.asyncio
async def test_generation_policy_honors_cancellation_during_refill(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = BoundedIterationGraph(default_answer_edges=['edge-1'])
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    save_relation_review_for_test(repository, graphiti, document_store, edge_uuid='edge-2')
    cancelled = False
    question_prompts: list[str] = []
    outputs = iter(['["问题一？"]', '分析一。', '回答一。', '["问题二？"]'])

    async def llm_call(prompt: str) -> str:
        nonlocal cancelled
        if '生成训练样本问题' in prompt:
            question_prompts.append(prompt)
            if len(question_prompts) == 2:
                cancelled = True
        return next(outputs)

    def check_cancelled() -> None:
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        check_cancelled=check_cancelled,
        defer_task_failure=True,
    )
    request = _iteration_request(
        snapshot, question_count=2, max_rounds_per_goal=2, coverage_threshold=1.0
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service.generate(str(task.task_id), request)

    assert len(question_prompts) == 2
    assert samples.list(task_id=str(task.task_id)) == []
    assert repository.get_task(task.task_id).status is TaskStatus.ANSWER_GENERATION


class ScriptedCoverageGraph(FakeGraphiti):
    """Return per-goal and per-question graph evidence with distinct facts."""

    def __init__(
        self,
        *,
        goal_edges: dict[str, list[str]],
        answer_edges: dict[str, list[str]],
        edge_facts: dict[str, str],
        default_answer_edges: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.goal_edges = goal_edges
        self.answer_edges = answer_edges
        self.edge_facts = edge_facts
        self.default_answer_edges = default_answer_edges or []
        self.search_queries: list[str] = []

    def _edge(self, edge_uuid: str) -> SimpleNamespace:
        return SimpleNamespace(
            uuid=edge_uuid,
            group_id='books-graph',
            name=self.edge_name,
            fact=self.edge_facts[edge_uuid],
            source_node_uuid=self.source_node_uuid,
            target_node_uuid=self.target_node_uuid,
            episodes=[EPISODE_ID],
        )

    async def search(self, *, group_ids, query, scope, limit):
        self.group_ids.append(group_ids)
        self.search_queries.append(query)
        edge_ids: list[str] | None = None
        for goal, configured in self.goal_edges.items():
            if query.startswith(goal):
                edge_ids = configured
                break
        if edge_ids is None:
            edge_ids = self.answer_edges.get(query, self.default_answer_edges)
        edges = [self._edge(edge_uuid) for edge_uuid in edge_ids]
        episodes = [self.episode_nodes[EPISODE_ID]] if edges else []
        return SimpleNamespace(edges=edges, episodes=episodes)


class MultiSourceCoverageGraph(ScriptedCoverageGraph):
    """Script per-edge verified source episodes for goal and answer retrieval."""

    def __init__(
        self,
        *,
        goal_edges: dict[str, list[str]],
        answer_edges: dict[str, list[str]],
        edge_facts: dict[str, str],
        edge_episodes: dict[str, list[str]],
    ) -> None:
        super().__init__(
            goal_edges=goal_edges,
            answer_edges=answer_edges,
            edge_facts=edge_facts,
        )
        self.edge_episodes = edge_episodes

    def _edge(self, edge_uuid: str) -> SimpleNamespace:
        edge = super()._edge(edge_uuid)
        edge.episodes = self.edge_episodes[edge_uuid]
        return edge

    async def get_edges(self, uuids, group_id):
        return [self._edge(edge_uuid) for edge_uuid in uuids if edge_uuid in self.edge_facts]

    async def search(self, *, group_ids, query, scope, limit):
        self.group_ids.append(group_ids)
        self.search_queries.append(query)
        edge_ids: list[str] | None = None
        for goal, configured in self.goal_edges.items():
            if query.startswith(goal):
                edge_ids = configured
                break
        if edge_ids is None:
            edge_ids = self.answer_edges.get(query, self.default_answer_edges)
        # Relation episodes stay out of the search payload on purpose: the
        # service must load them through the verified get_by_uuids path.
        return SimpleNamespace(
            edges=[self._edge(edge_uuid) for edge_uuid in edge_ids],
            episodes=[],
        )


def _save_relation_reviews(
    repository: BusinessRepository,
    graphiti: ScriptedCoverageGraph,
    document_store: FakeDocumentStore,
    edge_facts: dict[str, str],
) -> None:
    for edge_uuid, fact in edge_facts.items():
        save_relation_review_for_test(
            repository,
            graphiti,
            document_store,
            edge_uuid=edge_uuid,
            fact=fact,
        )


def _save_multi_source_relation_reviews(
    repository: BusinessRepository,
    graphiti: MultiSourceCoverageGraph,
    document_store: FakeDocumentStore,
    edge_facts: dict[str, str],
) -> None:
    for edge_uuid, fact in edge_facts.items():
        references = [
            verified_episode_reference(
                graphiti.episode_nodes[episode_id],
                document_store=document_store,
                graph_scope='books-graph',
                allowed_corpus_ids={'books'},
            )
            for episode_id in graphiti.edge_episodes[edge_uuid]
        ]
        assert all(reference is not None for reference in references)
        sources = [reference for reference in references if reference is not None]
        repository.save_graph_relation_review(
            graph_scope='books-graph',
            edge_uuid=edge_uuid,
            status='supported',
            reviewer='test-reviewer',
            note='Reviewed against the source snapshot.',
            evidence_sha256=relation_evidence_hash(
                fact,
                sources,
                graph_scope='books-graph',
                edge_uuid=edge_uuid,
                edge_name=graphiti.edge_name,
                source_node_uuid=graphiti.source_node_uuid,
                target_node_uuid=graphiti.target_node_uuid,
            ),
        )


def _scripted_llm(
    question_replies: list[str],
    *,
    think: str = '分析一。',
    answer: str = '回答一。',
) -> tuple[Any, list[str]]:
    pending = list(question_replies)
    prompts: list[str] = []

    async def llm_call(prompt: str) -> str:
        prompts.append(prompt)
        if '生成训练样本问题' in prompt:
            return pending.pop(0)
        if '思维过程字段' in prompt:
            return answer
        return think

    return llm_call, prompts


@pytest.mark.asyncio
async def test_generation_policy_charges_raw_prefix_before_filtering(app_state):
    repository, samples, snapshot, task = app_state
    edge_facts = {'edge-1': '关系证据甲。', 'edge-2': '关系证据乙。'}
    graphiti = ScriptedCoverageGraph(
        goal_edges={'关系识别': ['edge-1', 'edge-2']},
        answer_edges={'问题甲？': ['edge-1'], '问题乙？': ['edge-2']},
        edge_facts=edge_facts,
    )
    document_store = FakeDocumentStore()
    _save_relation_reviews(repository, graphiti, document_store, edge_facts)
    llm_call, _prompts = _scripted_llm(['["问题甲？", "问题甲？", "  ", 7]', '["问题乙？"]'])
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot,
        question_count=3,
        max_rounds_per_goal=2,
        max_candidate_attempts=4,
        coverage_threshold=1.0,
    )

    result = await service.generate(str(task.task_id), request)

    # The first reply inspected three entries (a repeat and a blank) and the
    # second inspected one. The overflow non-text entry was never parsed,
    # charged, or remembered.
    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 2
    assert result.question_generation_call_count == 2
    assert result.candidate_attempt_count == 4
    assert result.duplicate_question_count == 1
    assert result.coverage[0].candidate_attempt_count == 4
    assert sorted(sample.question for sample in samples.list(task_id=str(task.task_id))) == [
        '问题乙？',
        '问题甲？',
    ]


@pytest.mark.asyncio
async def test_generation_one_pass_reuses_unadmitted_overflow_for_later_goal(app_state):
    repository, samples, snapshot, task = app_state
    edge_facts = {'edge-a': '目标甲证据。', 'edge-b': '目标乙证据。'}
    graphiti = ScriptedCoverageGraph(
        goal_edges={'目标甲': ['edge-a'], '目标乙': ['edge-b']},
        answer_edges={'问题甲？': ['edge-a'], '共享问题？': ['edge-b']},
        edge_facts=edge_facts,
    )
    document_store = FakeDocumentStore()
    _save_relation_reviews(repository, graphiti, document_store, edge_facts)
    llm_call, prompts = _scripted_llm(['["问题甲？", "共享问题？"]', '["共享问题？"]'])
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={'question_count': 2, 'coverage_goals': ['目标甲', '目标乙']}
    )

    result = await service.generate(str(task.task_id), request)

    question_prompts = [prompt for prompt in prompts if '生成训练样本问题' in prompt]
    assert len(question_prompts) == 2
    assert '目标甲' in question_prompts[0]
    assert '目标数量：1' in question_prompts[0]
    assert '目标乙' in question_prompts[1]
    assert '目标数量：1' in question_prompts[1]
    # The second goal still gets the overflow question because only the
    # admitted prefix from the first goal enters near-duplicate memory.
    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 2
    assert result.duplicate_question_count == 0
    assert sorted(sample.question for sample in samples.list(task_id=str(task.task_id))) == [
        '共享问题？',
        '问题甲？',
    ]


@pytest.mark.asyncio
async def test_generation_policy_spreads_initial_attempts_across_goals(app_state):
    repository, samples, snapshot, task = app_state
    edge_facts = {'edge-a1': '目标甲关系。', 'edge-b1': '目标乙关系。'}
    graphiti = ScriptedCoverageGraph(
        goal_edges={'目标甲': ['edge-a1'], '目标乙': ['edge-b1']},
        answer_edges={'问题甲？': ['edge-a1'], '问题乙？': ['edge-b1']},
        edge_facts=edge_facts,
        default_answer_edges=['edge-a1'],
    )
    document_store = FakeDocumentStore()
    _save_relation_reviews(repository, graphiti, document_store, edge_facts)
    llm_call, prompts = _scripted_llm(['["问题甲？", "问题甲二？"]', '["问题乙？"]'])
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(
        update={
            'question_count': 4,
            'coverage_goals': ['目标甲', '目标乙'],
            'coverage_iteration': CoverageIterationPolicy(
                max_rounds_per_goal=2,
                max_candidate_attempts=2,
                coverage_threshold=1.0,
            ),
        }
    )

    result = await service.generate(str(task.task_id), request)

    question_prompts = [prompt for prompt in prompts if '生成训练样本问题' in prompt]
    assert len(question_prompts) == 2
    assert all('目标数量：1' in prompt for prompt in question_prompts)
    assert '目标甲' in question_prompts[0]
    assert '目标乙' in question_prompts[1]
    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 2
    assert result.question_generation_call_count == 2
    assert result.candidate_attempt_count == 2
    assert [item.status for item in result.coverage] == ['covered', 'covered']
    assert [item.generation_rounds for item in result.coverage] == [1, 1]


@pytest.mark.asyncio
async def test_generation_policy_refill_targets_uncovered_units_with_actual_stage_sources(
    app_state,
):
    repository, samples, snapshot, task = app_state
    edge_facts = {'edge-1': '关系证据甲。', 'edge-2': '关系证据乙。'}
    graphiti = ScriptedCoverageGraph(
        goal_edges={'关系识别': ['edge-1', 'edge-2']},
        answer_edges={'问题甲？': ['edge-1'], '问题乙？': ['edge-2']},
        edge_facts=edge_facts,
    )
    document_store = FakeDocumentStore()
    _save_relation_reviews(repository, graphiti, document_store, edge_facts)
    llm_call, prompts = _scripted_llm(['["问题甲？"]', '["问题乙？"]'])
    progress_events: list[tuple[str, int, dict[str, Any] | None]] = []
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        on_progress=lambda stage, progress, detail: progress_events.append(
            (stage, progress, detail)
        ),
    )
    request = _iteration_request(
        snapshot,
        question_count=2,
        max_rounds_per_goal=2,
        max_candidate_attempts=4,
        coverage_threshold=1.0,
    )

    result = await service.generate(str(task.task_id), request)

    question_prompts = [prompt for prompt in prompts if '生成训练样本问题' in prompt]
    assert len(question_prompts) == 2
    assert '目标数量：2' in question_prompts[0]
    assert '关系证据甲。' in question_prompts[0]
    assert '关系证据乙。' in question_prompts[0]
    # The refill asks for the remaining admitted budget, always names the
    # uncovered units, and reuses only their verified references.
    assert '目标数量：1' in question_prompts[1]
    assert '未覆盖关系单元' in question_prompts[1]
    assert '关系证据乙。' in question_prompts[1]
    assert '关系证据甲。' not in question_prompts[1]
    stored = {sample.question: sample for sample in samples.list(task_id=str(task.task_id))}
    assert set(stored) == {'问题甲？', '问题乙？'}
    first_source = stored['问题甲？'].metadata['stage_sources']['question']
    refill_source = stored['问题乙？'].metadata['stage_sources']['question']
    assert first_source['prompt_version'] == 'question.v1'
    assert first_source['budget'] == 2
    assert 'graph_edge:edge-1' in first_source['source_keys']
    assert 'graph_edge:edge-2' in first_source['source_keys']
    assert refill_source['prompt_version'] == 'question.refill.v1'
    assert refill_source['budget'] == 1
    # The refill keeps its uncovered edge and that edge's verified episode in
    # canonical goal-retrieval order; the covered edge and its source are out.
    assert refill_source['source_keys'] == [f'episode:{EPISODE_ID}', 'graph_edge:edge-2']
    assert (
        stored['问题乙？'].provenance.generation_stages['question'].prompt_version
        == 'question.refill.v1'
    )
    assert stored['问题乙？'].provenance.prompt_version.startswith('question.refill.v1;')
    assert _stage_source_validation_errors(stored['问题甲？']) == []
    assert _stage_source_validation_errors(stored['问题乙？']) == []
    assert result.stop_reason == 'coverage_threshold_met'
    question_progress = [
        (progress, detail)
        for stage, progress, detail in progress_events
        if stage == 'generating_questions'
    ]
    assert len(question_progress) == 2
    # The refill adds a completed call without advancing the goal count.
    assert question_progress[1][1] is not None
    assert question_progress[1][1]['completed_goals'] == 1
    assert question_progress[1][1]['question_generation_calls'] == 2
    assert question_progress[1][0] == question_progress[0][0]


@pytest.mark.asyncio
async def test_generation_refill_keeps_linked_episodes_for_review_and_export(
    client, app_state, api_app
):
    repository, samples, snapshot, task = app_state
    document_store = FakeDocumentStore()
    second_episode_id, second_text = configure_mixed_document_store(document_store)
    edge_facts = {
        'edge-1': '关系证据甲。',
        'edge-2': '关系证据乙。',
        'edge-3': '关系证据丙。',
    }
    graphiti = MultiSourceCoverageGraph(
        goal_edges={'关系识别': ['edge-1', 'edge-2', 'edge-3']},
        answer_edges={'问题甲？': ['edge-1'], '问题乙？': ['edge-2']},
        edge_facts=edge_facts,
        edge_episodes={
            'edge-1': [EPISODE_ID],
            'edge-2': [EPISODE_ID],
            'edge-3': [EPISODE_ID, second_episode_id],
        },
    )
    graphiti.episode_nodes[second_episode_id] = FakeGraphiti._episode(
        second_episode_id, 'book-2', second_text
    )
    _save_multi_source_relation_reviews(repository, graphiti, document_store, edge_facts)
    llm_call, prompts = _scripted_llm(['["问题甲？"]', '["问题乙？"]'])
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    api_app.dependency_overrides[get_graphiti] = lambda: graphiti
    api_app.dependency_overrides[get_document_store] = lambda: document_store
    request = _iteration_request(
        snapshot,
        question_count=2,
        max_rounds_per_goal=2,
        max_candidate_attempts=4,
        coverage_threshold=1.0,
    )

    result = await service.generate(str(task.task_id), request)

    assert result.status is TaskStatus.REVIEW
    stored = {sample.question: sample for sample in samples.list(task_id=str(task.task_id))}
    refill_sample = stored['问题乙？']
    reviewed = await client.patch(
        f'/api/v1/samples/{refill_sample.sample_id}/review',
        json={'status': 'approved'},
    )
    assert reviewed.status_code == 200, reviewed.text
    preview = await client.post(
        '/api/v1/datasets/export/preview',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    assert preview.status_code == 200, preview.text
    payload = preview.json()
    assert payload['matching_approved_sample_count'] == 1
    assert payload['eligible_sample_count'] == 1
    assert payload['invalid_sample_count'] == 0
    exported = await client.post(
        '/api/v1/datasets/export',
        json={'format': 'alpaca', 'task_id': str(task.task_id)},
    )
    assert exported.status_code == 200, exported.text
    assert '问题乙？' in exported.text

    records = {
        f'{reference.kind}:{reference.source_id}': reference
        for reference in refill_sample.evidence
        if reference.kind != 'scenario_field'
    }
    expected_question_keys = [
        f'episode:{EPISODE_ID}',
        'graph_edge:edge-2',
        'graph_edge:edge-3',
        f'episode:{second_episode_id}',
    ]
    question_source = refill_sample.metadata['stage_sources']['question']
    assert question_source['prompt_version'] == 'question.refill.v1'
    assert question_source['budget'] == 1
    assert question_source['source_keys'] == expected_question_keys
    assert question_source['source_sha256'] == _evidence_sha256(
        [records[key] for key in expected_question_keys]
    )
    assert (
        refill_sample.provenance.generation_stages['question'].prompt_version
        == 'question.refill.v1'
    )
    answer_source = refill_sample.metadata['stage_sources']['answer']
    assert answer_source['source_keys'] == [
        'graph_edge:edge-2',
        f'episode:{EPISODE_ID}',
    ]
    refill_prompts = [prompt for prompt in prompts if '这是有界补充轮次' in prompt]
    assert len(refill_prompts) == 1
    refill_prompt = refill_prompts[0]
    # The provider saw exactly the refs recorded for the refill question: both
    # uncovered edges and every episode they cite, but no covered edge.
    assert '关系证据乙。' in refill_prompt
    assert '关系证据丙。' in refill_prompt
    assert '关系证据甲。' not in refill_prompt
    assert CHUNK_TEXT in refill_prompt
    assert second_text in refill_prompt
    expected_context = json.dumps(
        [records[key].model_dump(mode='json') for key in expected_question_keys],
        ensure_ascii=False,
    )
    assert f'证据：{expected_context}' in refill_prompt


@pytest.mark.asyncio
async def test_generation_policy_threshold_stops_remaining_batch(app_state):
    repository, samples, snapshot, task = app_state
    edge_facts = {'edge-1': '关系证据甲。', 'edge-2': '关系证据乙。'}
    graphiti = ScriptedCoverageGraph(
        goal_edges={'关系识别': ['edge-1', 'edge-2']},
        answer_edges={},
        edge_facts=edge_facts,
        default_answer_edges=['edge-1'],
    )
    document_store = FakeDocumentStore()
    _save_relation_reviews(repository, graphiti, document_store, edge_facts)
    llm_call, _prompts = _scripted_llm(['["问题甲？", "问题乙？", "问题丙？"]'])
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot,
        question_count=3,
        max_rounds_per_goal=2,
        coverage_threshold=0.5,
    )

    result = await service.generate(str(task.task_id), request)

    # The first admitted sample covers one of two verified units, which meets
    # the configured half threshold; the two queued candidates are dropped.
    assert result.status is TaskStatus.REVIEW
    assert result.question_count == 1
    assert result.question_generation_call_count == 1
    assert result.stop_reason == 'coverage_threshold_met'
    assert result.coverage[0].coverage_threshold_met is True
    assert len(samples.list(task_id=str(task.task_id))) == 1


@pytest.mark.asyncio
async def test_generation_policy_cancellation_after_call_skips_processing(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    cancelled = False
    progress_events: list[tuple[str, int, dict[str, Any] | None]] = []

    async def llm_call(_: str) -> str:
        nonlocal cancelled
        cancelled = True
        return '["问题甲？"]'

    def check_cancelled() -> None:
        if cancelled:
            raise JobCancelledError('job cancellation requested')

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        check_cancelled=check_cancelled,
        on_progress=lambda stage, progress, detail: progress_events.append(
            (stage, progress, detail)
        ),
        defer_task_failure=True,
    )
    request = _iteration_request(
        snapshot, question_count=1, max_rounds_per_goal=2, coverage_threshold=1.0
    )

    with pytest.raises(JobCancelledError, match='job cancellation requested'):
        await service.generate(str(task.task_id), request)

    # Cancellation observed after the provider await is handled before the
    # call is charged or any question progress is published.
    assert [stage for stage, _, _ in progress_events] == ['retrieving_coverage_evidence']
    assert samples.list(task_id=str(task.task_id)) == []
    assert repository.get_task(task.task_id).status is TaskStatus.QUESTION_GENERATION


@pytest.mark.asyncio
async def test_generation_one_pass_keeps_historical_prompt_and_stage_metadata(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    llm_call, prompts = _scripted_llm(['["问题甲？", "问题乙？"]'])
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(snapshot).model_copy(update={'question_count': 2})
    payload = generation_request_identity_payload(request)
    assert 'coverage_iteration' not in payload
    assert 'question_similarity' not in payload
    assert 'output_mode' not in payload
    assert 'multi_turn_assistant_turns' not in payload
    assert 'clarification_enabled' not in payload
    assert 'clarification_triggers' not in payload
    assert payload == {
        key: value
        for key, value in request.model_dump(mode='json').items()
        if key
        not in {
            'coverage_iteration',
            'question_similarity',
            'output_mode',
            'multi_turn_assistant_turns',
            'clarification_enabled',
            'clarification_triggers',
            'multi_turn_steps',
            'multi_turn_tools',
            'decision_chain_id',
            'decision_chain_version',
            'scenario_chain_pair_id',
            'think_template_ref',
            'answer_template_ref',
        }
    }

    result = await service.generate(str(task.task_id), request)

    question_prompts = [prompt for prompt in prompts if '生成训练样本问题' in prompt]
    assert len(question_prompts) == 1
    assert '目标数量：2' in question_prompts[0]
    sample = samples.list(task_id=str(task.task_id))[0]
    question_source = sample.metadata['stage_sources']['question']
    assert question_source['prompt_version'] == 'question.v1'
    assert question_source['budget'] == 2
    assert sample.provenance.generation_stages['question'].prompt_version == 'question.v1'
    assert sample.provenance.prompt_version.startswith('question.v1;')
    assert result.coverage_iteration is None


@pytest.mark.asyncio
async def test_generation_one_pass_advances_progress_even_for_empty_replies(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    llm_call, _ = _scripted_llm(['[]', '[]'])
    progress_events: list[tuple[str, int, dict[str, Any] | None]] = []
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
        on_progress=lambda stage, progress, detail: progress_events.append(
            (stage, progress, detail)
        ),
    )
    request = generation_request(snapshot).model_copy(
        update={'question_count': 2, 'coverage_goals': ['目标甲', '目标乙']}
    )

    result = await service.generate(str(task.task_id), request)

    assert result.stop_reason == 'no_usable_questions'
    assert [
        (progress, detail['completed_goals'])
        for stage, progress, detail in progress_events
        if stage == 'generating_questions' and detail is not None
    ] == [(22, 1), (34, 2)]


@pytest.mark.asyncio
async def test_generation_policy_empty_replies_are_bounded_by_rounds(app_state):
    repository, samples, snapshot, task = app_state
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    llm_call, prompts = _scripted_llm(['[]', '[]'])
    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=cast(DocumentStore, document_store),
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = _iteration_request(
        snapshot, question_count=1, max_rounds_per_goal=2, coverage_threshold=1.0
    )

    result = await service.generate(str(task.task_id), request)

    # Empty replies carry no entries to charge, so the explicit round bound is
    # what ends the refill loop.
    question_prompts = [prompt for prompt in prompts if '生成训练样本问题' in prompt]
    assert len(question_prompts) == 2
    assert result.status is TaskStatus.FAILED
    assert result.stop_reason == 'no_usable_questions'
    assert result.question_generation_call_count == 2
    assert result.candidate_attempt_count == 0
    assert result.candidate_attempt_limit == 2
    assert samples.list(task_id=str(task.task_id)) == []


def test_relation_review_requires_matching_correction_revision() -> None:
    source = _review_source_reference()
    fact = '实体甲与实体乙存在关系。'
    relation_identity: dict[str, Any] = {
        'graph_scope': 'books-graph',
        'edge_uuid': 'edge-1',
        'edge_name': EDGE_NAME,
        'source_node_uuid': SOURCE_NODE_UUID,
        'target_node_uuid': TARGET_NODE_UUID,
    }
    fingerprint = relation_evidence_hash(fact, [source], **relation_identity)
    review = {
        'status': 'supported',
        'reviewer': 'test-reviewer',
        'evidence_sha256': fingerprint,
        'correction_revision': 1,
    }
    assert (
        relation_review_blocks_evidence(
            fact,
            [source],
            review,
            **relation_identity,
            expected_correction_revision=1,
        )
        is False
    )
    assert (
        relation_review_blocks_evidence(
            fact,
            [source],
            review,
            **relation_identity,
            expected_correction_revision=2,
        )
        is True
    )
    for invalid_revision in (None, True, '1', -1, 2):
        invalid_review = {**review, 'correction_revision': invalid_revision}
        assert (
            relation_review_blocks_evidence(
                fact,
                [source],
                invalid_review,
                **relation_identity,
                expected_correction_revision=1,
            )
            is True
        )
    legacy_review = {
        'status': 'supported',
        'reviewer': 'test-reviewer',
        'evidence_sha256': fingerprint,
    }
    assert (
        relation_review_blocks_evidence(
            fact,
            [source],
            legacy_review,
            **relation_identity,
            expected_correction_revision=0,
        )
        is True
    )
