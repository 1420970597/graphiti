from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import pytest
import pytest_asyncio
from business_core.datasets import DatasetSample, DatasetStatus
from business_core.documents import CHUNKING_STRATEGY_VERSION, SourceLocator
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from graph_service.business import generation_router
from graph_service.business import worker as worker_module
from graph_service.business.auth import get_business_user_store
from graph_service.business.auth_router import router as auth_router
from graph_service.business.documents_router import get_document_store
from graph_service.business.evidence_packages import (
    EVIDENCE_PACKAGE_METADATA_ID_KEY,
    EVIDENCE_PACKAGE_METADATA_KEYS,
)
from graph_service.business.generation import (
    DatasetSampleConflictError,
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    generation_request_identity_payload,
)
from graph_service.business.generation_router import (
    get_dataset_sample_repository,
    router,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.jobs_router import get_job_queue
from graph_service.business.model_admission import content_digest
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TaskCreate,
    TemplateStatus,
    utc_now,
)
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.provider_config import PROVIDER_CONFIG_FINGERPRINT_KEY
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.sample_returns import (
    SAMPLE_RETURN_ALREADY_RETURNED_DETAIL,
    SAMPLE_RETURN_KEY_REUSED_DETAIL,
    SAMPLE_RETURN_LINEAGE_DETAIL,
    SAMPLE_RETURN_LINEAGE_METADATA_KEY,
    SAMPLE_RETURN_PROVENANCE_DETAIL,
    SAMPLE_RETURN_STATUS_DETAIL,
    SAMPLE_RETURN_VERSION,
    SampleReturnStore,
    child_sample_id_for_return,
    legacy_sample_return_request_key,
    sample_return_request_key,
)
from graph_service.business.sample_revision import (
    SAMPLE_REVISION_INVALID_DETAIL,
    SAMPLE_REVISION_REQUIRED_DETAIL,
    SAMPLE_REVISION_STALE_DETAIL,
    dataset_sample_revision,
    parse_if_match,
)
from graph_service.business.source_policy import set_source_export_policy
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
REVIEWER_PASSWORD = 'a-strong-reviewer-password'
ADMIN_PASSWORD = 'a-strong-admin-password'
PREPARER_PASSWORD = 'a-strong-preparer-password'
READER_PASSWORD = 'a-strong-reader-password'
GENERATION_KEY = 'seed-generation-key'


@pytest.fixture(autouse=True)
def synthetic_settings(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'test-key')
    monkeypatch.setenv('LLM_BASE_URL', 'https://llm.example/v1')
    monkeypatch.setenv('LLM_MODEL_ID', 'test-model')
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


class FakeGraphiti:
    def __init__(self) -> None:
        self.edge_name = EDGE_NAME
        self.source_node_uuid = SOURCE_NODE_UUID
        self.target_node_uuid = TARGET_NODE_UUID
        self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuids=self.get_edges))
        self.edge_episode_ids = [EPISODE_ID]
        self.search_episode_ids = [EPISODE_ID]
        self.episode_nodes = {EPISODE_ID: self._episode(EPISODE_ID, 'book-1', CHUNK_TEXT)}
        self.nodes = SimpleNamespace(episode=SimpleNamespace(get_by_uuids=self.get_episodes))

    @staticmethod
    def _episode(episode_id, document_id, text):
        return SimpleNamespace(
            uuid=episode_id,
            group_id='books-graph',
            content=text,
            episode_metadata={
                'document_id': document_id,
                'file_sha256': FILE_HASH,
                'chunk_id': CHUNK_ID,
                'page_start': 8,
                'page_end': 8,
                'parser_version': 'test-parser-v1',
                'chunking_strategy_version': CHUNKING_STRATEGY_VERSION,
                'enrichment_model_ids': [],
                'business_ingestion_status': 'completed',
            },
        )

    async def get_episodes(self, uuids, group_id):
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
    def __init__(self) -> None:
        self.book: Any | None = None

    def get(self, document_id):
        if document_id != 'book-1':
            return None
        if self.book is not None:
            return self.book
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
        self.book = SimpleNamespace(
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
        return self.book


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
) -> tuple[ScenarioSnapshot, Any]:
    template = repository.create_template(
        ScenarioTemplateCreate(
            name='Scenario sample',
            initial_situation={'area': 'training-area'},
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


def save_relation_review_for_test(
    repository: BusinessRepository,
    graphiti: FakeGraphiti,
    document_store: Any,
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
    from graph_service.business.graph_review import relation_evidence_hash

    repository.save_graph_relation_review(
        graph_scope='books-graph',
        edge_uuid='edge-1',
        status='supported',
        reviewer='test-reviewer',
        note='Reviewed against the source snapshot.',
        evidence_sha256=relation_evidence_hash(
            '实体甲与实体乙存在关系。',
            references,
            graph_scope='books-graph',
            edge_uuid='edge-1',
            edge_name=graphiti.edge_name,
            source_node_uuid=graphiti.source_node_uuid,
            target_node_uuid=graphiti.target_node_uuid,
        ),
    )


def generation_request(snapshot: ScenarioSnapshot) -> GenerationRequest:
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


@pytest.fixture
def business_env(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    samples = DatasetSampleRepository(repository)
    queue = SQLiteJobQueue(repository.database_path)
    user_store = BusinessUserStore(
        repository.database_path,
        bootstrap_username='bootstrap-admin',
        bootstrap_password='a-strong-bootstrap-password',
        audit_repository=repository,
    )
    user_store.create_user(
        username='reviewer-one',
        password=REVIEWER_PASSWORD,
        roles=['reviewer'],
        corpus_ids={'books'},
        graph_scopes={'books-graph'},
    )
    user_store.create_user(
        username='reviewer-other',
        password=REVIEWER_PASSWORD,
        roles=['reviewer'],
        corpus_ids={'restricted-books'},
        graph_scopes={'other-graph'},
    )
    user_store.create_user(
        username='preparer-one',
        password=PREPARER_PASSWORD,
        roles=['data_preparer'],
        corpus_ids={'books'},
        graph_scopes={'books-graph'},
    )
    user_store.create_user(
        username='reader-one',
        password=READER_PASSWORD,
        roles=['read_only'],
        corpus_ids={'books'},
        graph_scopes={'books-graph'},
    )
    user_store.create_user(
        username='admin-one',
        password=ADMIN_PASSWORD,
        roles=['data_admin'],
        corpus_ids={'books'},
        graph_scopes={'books-graph'},
    )
    user_store.create_user(
        username='sysadmin-one',
        password=ADMIN_PASSWORD,
        roles=['system_admin'],
        corpus_ids={'books'},
        graph_scopes={'books-graph'},
    )
    yield SimpleNamespace(
        repository=repository,
        samples=samples,
        snapshot=snapshot,
        task=task,
        queue=queue,
        user_store=user_store,
    )
    queue.close()
    user_store.close()
    repository.close()


@pytest.fixture
def api_app(business_env):
    api = FastAPI()
    api.include_router(auth_router)
    api.include_router(router)
    api.dependency_overrides[get_business_user_store] = lambda: business_env.user_store
    api.dependency_overrides[get_business_repository] = lambda: business_env.repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: business_env.samples
    api.dependency_overrides[get_document_store] = FakeDocumentStore
    api.dependency_overrides[get_job_queue] = lambda: business_env.queue
    api.dependency_overrides[get_settings] = lambda: FakeSettings()
    api.dependency_overrides[get_graphiti] = lambda: FakeGraphiti()
    return api


@pytest_asyncio.fixture
async def client(api_app):
    async with AsyncClient(transport=ASGITransport(app=api_app), base_url='http://test') as value:
        yield value


async def sign_in(client: AsyncClient, username: str, password: str) -> dict[str, str]:
    response = await client.post(
        '/api/v1/auth/login', json={'username': username, 'password': password}
    )
    assert response.status_code == 200, response.text
    return {'Authorization': f'Bearer {response.json()["access_token"]}'}


async def seed_generated_sample(
    business_env: SimpleNamespace,
) -> tuple[DatasetSample, Any]:
    repository = business_env.repository
    samples = business_env.samples
    snapshot = business_env.snapshot
    task = business_env.task
    queue = business_env.queue
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    request = generation_request(snapshot)
    request_fields = {
        'task_id': str(task.task_id),
        'request': generation_request_identity_payload(request),
        'graph_scope': task.graph_scope,
        'corpus_ids': [],
        'all_scopes': True,
        'generation_parameters': {'temperature': 0.2},
        'actor': 'admin-one',
    }
    payload = {
        **request_fields,
        'model_id': 'test-model',
        'base_url': 'https://llm.example/v1',
    }
    job = queue.enqueue(
        'dataset_generation',
        payload,
        idempotency_key=GENERATION_KEY,
        resource_key=f'dataset-generation:{task.task_id}',
        request_identity_payload={
            **request_fields,
            'model_id': 'test-model',
            'base_url': 'https://llm.example/v1',
        },
    )
    claimed = queue.claim_next('seed-worker')
    assert claimed is not None
    assert claimed.job_id == job.job_id
    outputs = iter(['["种子问题？"]', '分析。', '回答。'])

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=repository,
        sample_repository=samples,
        graphiti=graphiti,
        document_store=document_store,
        allowed_corpus_ids=None,
        llm_call=llm_call,
        model_id='test-model',
        job_id=str(claimed.job_id),
        job_lease_token=claimed.lease_token,
    )
    result = await service.generate(str(task.task_id), request)
    queue.complete(claimed.job_id, claimed.lease_token, result=result.model_dump(mode='json'))
    [sample] = samples.list(task_id=str(task.task_id))
    return sample, queue.get(job.job_id)


async def detail_etag(client: AsyncClient, sample_id: str, headers: dict[str, str]) -> str:
    response = await client.get(f'/api/v1/samples/{sample_id}', headers=headers)
    assert response.status_code == 200, response.text
    return response.headers['etag']


def stored_sample(repository: BusinessRepository, sample_id: str) -> DatasetSample:
    row = repository._connection.execute(
        'SELECT payload FROM dataset_samples WHERE sample_id = ?', (sample_id,)
    ).fetchone()
    return DatasetSample.model_validate_json(row['payload'])


def stored_row(repository: BusinessRepository, sample_id: str) -> tuple[str, str, str]:
    row = repository._connection.execute(
        'SELECT payload, status, updated_at FROM dataset_samples WHERE sample_id = ?',
        (sample_id,),
    ).fetchone()
    return row['payload'], row['status'], row['updated_at']


def rewrite_stored_sample(
    repository: BusinessRepository,
    sample: DatasetSample,
) -> None:
    repository._connection.execute(
        'UPDATE dataset_samples SET payload = ?, updated_at = ? WHERE sample_id = ?',
        (sample.model_dump_json(), utc_now().isoformat(), sample.sample_id),
    )
    repository._connection.commit()


def return_rows(repository: BusinessRepository) -> list[sqlite3.Row]:
    return repository._connection.execute(
        'SELECT * FROM dataset_sample_returns ORDER BY created_at'
    ).fetchall()


def persisted_return_state(repository: BusinessRepository) -> dict[str, list[tuple]]:
    connection = repository._connection
    return {
        'samples': [
            tuple(row)
            for row in connection.execute(
                'SELECT sample_id, task_id, status, payload, created_at, updated_at '
                'FROM dataset_samples ORDER BY sample_id'
            )
        ],
        'returns': [
            tuple(row)
            for row in connection.execute('SELECT * FROM dataset_sample_returns ORDER BY return_id')
        ],
        'audit': [
            tuple(row) for row in connection.execute('SELECT * FROM audit_events ORDER BY event_id')
        ],
    }


def audit_count(repository: BusinessRepository) -> int:
    return repository._connection.execute('SELECT COUNT(*) AS total FROM audit_events').fetchone()[
        'total'
    ]


def gate_graph_verification(monkeypatch) -> tuple[asyncio.Event, asyncio.Event]:
    """Hold the live-edge await open so a test can mutate persisted state inside it."""
    original_verify = generation_router._verify_graph_edges
    started = asyncio.Event()
    release = asyncio.Event()

    async def gated_verify(sample_value, graphiti, business_repository=None):
        started.set()
        await release.wait()
        return await original_verify(sample_value, graphiti, business_repository)

    monkeypatch.setattr(generation_router, '_verify_graph_edges', gated_verify)
    return started, release


def mutate_registered_chunk(document_store: FakeDocumentStore) -> None:
    book = document_store.get('book-1')
    assert book is not None
    chunk = book.chunks[0]
    chunk.text = f'{chunk.text} late change'
    chunk.text_sha256 = hashlib.sha256(chunk.text.encode()).hexdigest()


def mutate_registered_document_scope(document_store: FakeDocumentStore) -> None:
    book = document_store.get('book-1')
    assert book is not None
    book.group_id = 'other-graph'


@pytest.mark.parametrize(
    ('username', 'password', 'expected_status'),
    [
        ('preparer-one', PREPARER_PASSWORD, 403),
        ('reader-one', READER_PASSWORD, 403),
    ],
)
@pytest.mark.asyncio
async def test_return_rejects_roles_that_may_not_review(
    client, business_env, username, password, expected_status
):
    sample, _ = await seed_generated_sample(business_env)
    reader_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, reader_headers)
    headers = await sign_in(client, username, password)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == expected_status
    assert stored_sample(business_env.repository, sample.sample_id).status is (
        DatasetStatus.NEEDS_REVIEW
    )
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_requires_login(client, business_env):
    sample, _ = await seed_generated_sample(business_env)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={'If-Match': '"dsr1_' + '0' * 64 + '"'},
    )

    assert response.status_code == 401


@pytest.mark.parametrize(
    ('username', 'password'),
    [
        ('reviewer-one', REVIEWER_PASSWORD),
        ('admin-one', ADMIN_PASSWORD),
        ('sysadmin-one', ADMIN_PASSWORD),
    ],
)
@pytest.mark.asyncio
async def test_return_authorizes_review_and_admin_roles(client, business_env, username, password):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, username, password)
    etag = await detail_etag(client, sample.sample_id, headers)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == 200, response.text


@pytest.mark.asyncio
async def test_return_requires_the_displayed_strong_revision(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)

    missing = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers=headers,
    )
    malformed = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': 'W/"dsr1_' + '0' * 64 + '"'},
    )
    wildcard = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': '*'},
    )
    etag = await detail_etag(client, sample.sample_id, headers)
    bare = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag.strip('"')},
    )
    repeated = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers=[
            ('Authorization', headers['Authorization']),
            ('If-Match', etag),
            ('If-Match', etag),
        ],
    )
    stale = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': '"dsr1_' + '0' * 64 + '"'},
    )

    assert missing.status_code == 428
    assert missing.json()['detail'] == SAMPLE_REVISION_REQUIRED_DETAIL
    assert malformed.status_code == 400
    assert malformed.json()['detail'] == SAMPLE_REVISION_INVALID_DETAIL
    assert wildcard.status_code == 400
    assert bare.status_code == 400
    assert bare.json()['detail'] == SAMPLE_REVISION_INVALID_DETAIL
    assert repeated.status_code == 400
    assert repeated.json()['detail'] == SAMPLE_REVISION_INVALID_DETAIL
    assert stale.status_code == 409
    assert stale.json()['detail'] == SAMPLE_REVISION_STALE_DETAIL
    assert etag != '"dsr1_' + '0' * 64 + '"'
    assert stored_sample(business_env.repository, sample.sample_id).status is (
        DatasetStatus.NEEDS_REVIEW
    )


@pytest.mark.asyncio
async def test_return_rejects_stale_revision_after_another_writer(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    changed = sample.model_copy(
        update={'metadata': {**sample.metadata, 'synthetic_marker': 'changed'}}
    )
    rewrite_stored_sample(business_env.repository, changed)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_REVISION_STALE_DETAIL
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_happy_path_is_status_only_and_records_private_lineage(client, business_env):
    sample, job = await seed_generated_sample(business_env)
    repository = business_env.repository
    task = business_env.task
    task_before = repository.get_task(task.task_id)
    membership_before = business_env.samples.list_sample_ids(task_id=str(task.task_id))
    result_before = job.result
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    reason = '  需要按同一证据重新生成答案  '

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': reason},
        headers={**headers, 'If-Match': etag, 'Idempotency-Key': 'return-key-1'},
    )

    assert response.status_code == 200, response.text
    receipt = response.json()
    assert receipt['parent_sample_id'] == sample.sample_id
    assert receipt['root_sample_id'] == sample.sample_id
    assert receipt['original_task_id'] == str(task.task_id)
    assert receipt['sample_status'] == 'rejected'
    assert receipt['previous_return_id'] is None
    assert receipt['pre_revision'] == parse_if_match(etag)
    persisted = stored_sample(repository, sample.sample_id)
    payload, status, updated_at = stored_row(repository, sample.sample_id)
    assert status == 'rejected'
    assert persisted.status is DatasetStatus.REJECTED
    assert persisted.model_dump(exclude={'status'}) == sample.model_dump(exclude={'status'})
    assert persisted.review_reason == sample.review_reason
    assert receipt['post_revision'] == dataset_sample_revision(payload, updated_at)
    assert receipt['input_manifest_sha256']
    assert reason.strip() not in payload

    rows = return_rows(repository)
    assert len(rows) == 1
    row = rows[0]
    assert row['reason'] == reason.strip()
    assert row['actor'] == 'reviewer-one'
    assert row['parent_sample_id'] == sample.sample_id
    assert row['root_sample_id'] == sample.sample_id
    assert row['original_task_id'] == str(task.task_id)
    assert row['previous_return_id'] is None
    assert row['generation_job_id'] == str(job.job_id)
    assert row['generation_request_hash'] == job.request_hash
    manifest = json.loads(row['input_manifest_json'])
    assert (
        hashlib.sha256(row['input_manifest_json'].encode()).hexdigest()
        == (row['input_manifest_sha256'])
    )
    assert manifest['generation']['job_id'] == str(job.job_id)
    assert manifest['lineage']['root_sample_id'] == sample.sample_id
    assert reason.strip() not in row['input_manifest_json']

    audit = repository._connection.execute(
        'SELECT action, details_json FROM audit_events WHERE object_ref = ?',
        (sample.sample_id,),
    ).fetchall()
    assert [entry['action'] for entry in audit] == ['dataset_sample_returned']
    details = json.loads(audit[0]['details_json'])
    assert details['return_id'] == receipt['return_id']
    assert reason.strip() not in audit[0]['details_json']

    task_after = repository.get_task(task.task_id)
    assert task_after.status is task_before.status
    assert task_after.updated_at == task_before.updated_at
    assert business_env.samples.list_sample_ids(task_id=str(task.task_id)) == membership_before
    assert business_env.queue.get(job.job_id).result == result_before


@pytest.mark.asyncio
async def test_return_reason_is_bounded_and_never_written_when_invalid(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)

    blank = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': '   '},
        headers={**headers, 'If-Match': etag},
    )
    too_long = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'x' * 501},
        headers={**headers, 'If-Match': etag},
    )
    extra = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'ok', 'note': 'unexpected'},
        headers={**headers, 'If-Match': etag},
    )

    assert blank.status_code == 422
    assert too_long.status_code == 422
    assert extra.status_code == 422
    assert stored_sample(business_env.repository, sample.sample_id).status is (
        DatasetStatus.NEEDS_REVIEW
    )
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_retry_with_same_key_returns_exact_receipt(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    request_headers = {**headers, 'If-Match': etag, 'Idempotency-Key': 'return-retry-key'}

    first = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers=request_headers,
    )
    second = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers=request_headers,
    )
    changed = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'a different synthetic reason'},
        headers=request_headers,
    )
    other_key = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={
            **headers,
            'If-Match': etag,
            'Idempotency-Key': 'return-other-key',
        },
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json() == first.json()
    assert second.content == first.content
    assert changed.status_code == 409
    assert changed.json()['detail'] == SAMPLE_RETURN_KEY_REUSED_DETAIL
    assert other_key.status_code == 409
    assert other_key.json()['detail'] == SAMPLE_RETURN_ALREADY_RETURNED_DETAIL
    assert len(return_rows(business_env.repository)) == 1
    audit = business_env.repository._connection.execute(
        'SELECT COUNT(*) AS total FROM audit_events WHERE action = ?',
        ('dataset_sample_returned',),
    ).fetchone()
    assert audit['total'] == 1


def test_sample_return_request_key_encoding_is_unambiguous():
    # Previously "actor:key" delimiter concatenation collided on these pairs.
    assert sample_return_request_key('c', actor='a:b') != sample_return_request_key(
        'b:c', actor='a'
    )
    assert sample_return_request_key('b', actor='a:c') != sample_return_request_key(
        'c:a', actor='b'
    )
    assert sample_return_request_key('shared', actor='alice') != sample_return_request_key(
        'shared', actor='bob'
    )
    assert sample_return_request_key('shared') != sample_return_request_key('shared', actor='')
    assert (
        legacy_sample_return_request_key('legacy-key')
        == hashlib.sha256(f'{SAMPLE_RETURN_VERSION}:key:legacy-key'.encode()).hexdigest()
    )
    assert legacy_sample_return_request_key('legacy-key') != sample_return_request_key('legacy-key')


@pytest.mark.asyncio
async def test_return_rejects_ordinary_rejected_sample(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    rejected = sample.model_copy(update={'status': DatasetStatus.REJECTED})
    rewrite_stored_sample(business_env.repository, rejected)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_RETURN_STATUS_DETAIL
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_refuses_samples_appended_to_the_original_task(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    appended = sample.model_copy(
        update={
            'sample_id': str(uuid5(NAMESPACE_URL, 'appended-child')),
            'metadata': {
                key: value
                for key, value in sample.metadata.items()
                if key not in EVIDENCE_PACKAGE_METADATA_KEYS
            },
        }
    )
    business_env.samples.create_many([appended])
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_RETURN_PROVENANCE_DETAIL
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_refuses_legacy_sample_without_stage_sources(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    metadata = {
        key: value
        for key, value in sample.metadata.items()
        if key not in {'stage_sources', 'stage_sources_version'}
        and key not in EVIDENCE_PACKAGE_METADATA_KEYS
    }
    package_id = sample.metadata[EVIDENCE_PACKAGE_METADATA_ID_KEY]
    rewrite_stored_sample(business_env.repository, sample.model_copy(update={'metadata': metadata}))
    connection = business_env.repository._connection
    connection.execute('DROP TRIGGER immutable_evidence_packages_delete')
    connection.execute('DELETE FROM evidence_packages WHERE package_id = ?', (package_id,))
    connection.commit()
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_RETURN_PROVENANCE_DETAIL
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_refuses_unfenced_legacy_lineage_marker(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    metadata = {
        **sample.metadata,
        SAMPLE_RETURN_LINEAGE_METADATA_KEY: {'return_id': 'legacy-return'},
    }
    rewrite_stored_sample(business_env.repository, sample.model_copy(update={'metadata': metadata}))
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_RETURN_LINEAGE_DETAIL
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_rejects_retired_source(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    set_source_export_policy(
        business_env.repository,
        'book-1',
        export_enabled=False,
        reason='synthetic retirement',
        actor='admin-one',
    )
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)

    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_RETURN_PROVENANCE_DETAIL
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_rejects_scope_and_tampered_source_evidence(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    other_headers = await sign_in(client, 'reviewer-other', REVIEWER_PASSWORD)
    out_of_scope = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**other_headers, 'If-Match': etag},
    )

    tampered_evidence = [
        reference.model_copy(update={'excerpt': 'tampered synthetic excerpt'})
        if reference.kind == 'episode'
        else reference
        for reference in sample.evidence
    ]
    rewrite_stored_sample(
        business_env.repository, sample.model_copy(update={'evidence': tampered_evidence})
    )
    tampered = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )

    assert out_of_scope.status_code == 403
    assert tampered.status_code == 403
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_rolls_back_sample_and_record_when_audit_fails(
    client, business_env, monkeypatch
):
    sample, _ = await seed_generated_sample(business_env)
    repository = business_env.repository
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    original_record_audit = repository.record_audit

    def fail_audit_write(**kwargs):
        original_record_audit(**kwargs)
        raise RuntimeError('audit store unavailable')

    monkeypatch.setattr(repository, 'record_audit', fail_audit_write)
    with pytest.raises(RuntimeError, match='audit store unavailable'):
        await client.post(
            f'/api/v1/samples/{sample.sample_id}/return',
            json={'reason': 'synthetic return reason'},
            headers={**headers, 'If-Match': etag},
        )

    assert stored_sample(repository, sample.sample_id).status is DatasetStatus.NEEDS_REVIEW
    assert return_rows(repository) == []
    assert (
        repository._connection.execute(
            'SELECT 1 FROM audit_events WHERE object_ref = ?', (sample.sample_id,)
        ).fetchone()
        is None
    )


@pytest.mark.asyncio
async def test_returned_parent_is_denied_to_review_and_score_before_provider(
    client, business_env, monkeypatch
):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    returned = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )
    assert returned.status_code == 200

    review = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
        headers=headers,
    )

    class ForbiddenGenerator:
        def __init__(self, **_kwargs):
            raise AssertionError('provider must not be created for a returned sample')

    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', ForbiddenGenerator)
    admin_headers = await sign_in(client, 'admin-one', ADMIN_PASSWORD)
    score = await client.post(
        f'/api/v1/samples/{sample.sample_id}/score',
        json={
            'rubric': {
                'version': 'rubric-v1',
                'dimensions': {'evidence': 'evidence fidelity'},
                'weights': {'evidence': 1.0},
            },
            'candidates': [
                {'completion_id': 'candidate-a', 'answer': '候选答案甲'},
                {'completion_id': 'candidate-b', 'answer': '候选答案乙'},
            ],
        },
        headers=admin_headers,
    )

    assert review.status_code == 409
    assert review.json()['detail'] == SAMPLE_RETURN_ALREADY_RETURNED_DETAIL
    assert score.status_code == 409
    assert score.json()['detail'] == SAMPLE_RETURN_ALREADY_RETURNED_DETAIL
    assert stored_sample(business_env.repository, sample.sample_id).status is (
        DatasetStatus.REJECTED
    )


@pytest.mark.asyncio
async def test_return_policy_applies_on_a_second_sqlite_connection(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    returned = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )
    assert returned.status_code == 200

    second_repository = BusinessRepository(business_env.repository.database_path)
    try:
        second_samples = DatasetSampleRepository(second_repository)
        current = stored_sample(second_repository, sample.sample_id)
        second_row = second_repository._connection.execute(
            'SELECT updated_at FROM dataset_samples WHERE sample_id = ?',
            (sample.sample_id,),
        ).fetchone()
        with pytest.raises(DatasetSampleConflictError, match=SAMPLE_RETURN_ALREADY_RETURNED_DETAIL):
            second_samples.update_review(
                current.model_copy(update={'status': DatasetStatus.APPROVED}),
                expected_status=DatasetStatus.REJECTED,
                expected_updated_at=second_row['updated_at'],
            )
    finally:
        second_repository.close()


class _EmptyCursor:
    def fetchone(self):
        return None


class _HideCommittedReturnGuard:
    """Delegates to a real connection but hides one committed return from the guard read.

    This reproduces the window between ``update_review``'s early existence check
    and its UPDATE when another connection commits the return in between.
    """

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self.hidden = False

    def execute(self, sql: str, parameters=()):
        if not self.hidden and sql.startswith(
            'SELECT 1 FROM dataset_sample_returns WHERE parent_sample_id = ?'
        ):
            self.hidden = True
            return _EmptyCursor()
        return self._connection.execute(sql, parameters)

    def __getattr__(self, name):
        return getattr(self._connection, name)


@pytest.mark.asyncio
async def test_review_update_rechecks_return_inside_the_update_statement(client, business_env):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    returned = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )
    assert returned.status_code == 200
    row_after_return = stored_row(business_env.repository, sample.sample_id)

    second_repository = BusinessRepository(business_env.repository.database_path)
    try:
        guard = _HideCommittedReturnGuard(second_repository._connection)
        second_samples = DatasetSampleRepository(
            SimpleNamespace(_connection=guard, connection=guard)  # type: ignore[arg-type]
        )
        current = stored_sample(second_repository, sample.sample_id)
        updated_at = second_repository._connection.execute(
            'SELECT updated_at FROM dataset_samples WHERE sample_id = ?',
            (sample.sample_id,),
        ).fetchone()['updated_at']
        with pytest.raises(DatasetSampleConflictError, match=SAMPLE_RETURN_ALREADY_RETURNED_DETAIL):
            second_samples.update_review(
                current.model_copy(update={'status': DatasetStatus.APPROVED}),
                expected_status=DatasetStatus.REJECTED,
                expected_updated_at=updated_at,
            )
        assert guard.hidden is True
    finally:
        second_repository.close()

    assert stored_row(business_env.repository, sample.sample_id) == row_after_return


@pytest.mark.asyncio
async def test_return_and_approval_are_serialized_by_revision(client, business_env, monkeypatch):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    original_verify = generation_router._verify_graph_edges
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def gated_verify(sample_value, graphiti, business_repository=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
        return await original_verify(sample_value, graphiti, business_repository)

    monkeypatch.setattr(generation_router, '_verify_graph_edges', gated_verify)
    return_task = asyncio.create_task(
        client.post(
            f'/api/v1/samples/{sample.sample_id}/return',
            json={'reason': 'synthetic return reason'},
            headers={**headers, 'If-Match': etag},
        )
    )
    await asyncio.wait_for(started.wait(), timeout=10)
    approval = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
        headers=headers,
    )
    release.set()
    returned = await return_task

    assert approval.status_code == 200
    assert returned.status_code == 409
    assert return_rows(business_env.repository) == []


@pytest.mark.asyncio
async def test_return_committed_while_approval_waits_forces_its_cas_to_fail(
    client, business_env, monkeypatch
):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    original_verify = generation_router._verify_graph_edges
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def gated_verify(sample_value, graphiti, business_repository=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            started.set()
            await release.wait()
        return await original_verify(sample_value, graphiti, business_repository)

    monkeypatch.setattr(generation_router, '_verify_graph_edges', gated_verify)
    approval_task = asyncio.create_task(
        client.patch(
            f'/api/v1/samples/{sample.sample_id}/review',
            json={'status': DatasetStatus.APPROVED.value},
            headers=headers,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=10)
    returned = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )
    release.set()
    approval = await approval_task

    assert returned.status_code == 200
    assert approval.status_code == 409
    assert len(return_rows(business_env.repository)) == 1


@pytest.mark.asyncio
async def test_original_generation_request_still_replays_after_return(client, business_env):
    sample, job = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, reviewer_headers)
    returned = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**reviewer_headers, 'If-Match': etag},
    )
    assert returned.status_code == 200

    admin_headers = await sign_in(client, 'admin-one', ADMIN_PASSWORD)
    replay = await client.post(
        f'/api/v1/tasks/{business_env.task.task_id}/generate',
        json=generation_request(business_env.snapshot).model_dump(mode='json'),
        headers={**admin_headers, 'Idempotency-Key': GENERATION_KEY},
    )

    assert replay.status_code == 202
    assert replay.json()['job_id'] == str(job.job_id)


@pytest.mark.asyncio
async def test_signed_in_generation_http_worker_then_other_reviewer_returns(
    client, business_env, monkeypatch
):
    """The return accepts a generation job the signed-in enqueue actually produced.

    The existing seed helper builds the queue payload by hand, so it never proves
    that the signed-in ``actor_user_id`` persisted beside the request identity is
    recognized by ownership verification. This test drives the real login and
    generation HTTP routes, executes the real worker once with synthetic model and
    verified graph doubles, reads the detail ETag, and lets a different authorized
    reviewer return the sample.
    """
    repository = business_env.repository
    task = business_env.task
    graphiti = FakeGraphiti()
    document_store = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, document_store)
    preparer_headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    request = generation_request(business_env.snapshot)

    accepted = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=request.model_dump(mode='json'),
        headers={**preparer_headers, 'Idempotency-Key': 'signed-in-generation-key'},
    )
    assert accepted.status_code == 202, accepted.text
    job_id = accepted.json()['job_id']
    queued = business_env.queue.get(job_id)
    assert queued is not None
    actor_user_id = queued.payload['actor_user_id']
    preparer = business_env.user_store.get_user(actor_user_id)
    assert preparer is not None
    assert preparer['username'] == 'preparer-one'
    # The stable account id is execution authorization, not part of the hashed
    # original request identity.
    identity = {
        key: value
        for key, value in queued.payload.items()
        if key not in {'actor_user_id', PROVIDER_CONFIG_FINGERPRINT_KEY}
    }
    identity_json = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    assert (
        queued.request_hash
        == hashlib.sha256(f'dataset_generation\n{identity_json}'.encode()).hexdigest()
    )

    model_prompts: list[str] = []

    class SyntheticModel:
        def __init__(self, **_kwargs):
            self._outputs = iter(
                ['["实体甲与实体乙是什么关系？"]', '依据公开书籍第 8 页。', '两者存在所述关系。']
            )

        async def __call__(self, prompt: str) -> str:
            model_prompts.append(prompt)
            return next(self._outputs)

    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda *_args, **_kwargs: graphiti
    )
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', SyntheticModel)
    worker = worker_module.BusinessJobWorker(
        queue=business_env.queue,
        business_repository=repository,
        document_store=document_store,  # type: ignore[arg-type]
        settings=FakeSettings(),
        worker_id='signed-in-generation-worker',
        user_store=business_env.user_store,
    )

    assert await worker.run_once() is True
    completed = business_env.queue.get(job_id)
    assert completed is not None
    assert completed.status is JobStatus.SUCCEEDED
    assert completed.result is not None
    assert len(model_prompts) == 3
    [sample] = business_env.samples.list(task_id=str(task.task_id))

    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, reviewer_headers)

    def unexpected_model_boundary(*_args, **_kwargs):
        raise AssertionError('return must not construct a worker, graph or model client')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected_model_boundary)
    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_model_boundary)
    monkeypatch.setattr(generation_router, 'OpenAICompatibleGenerator', unexpected_model_boundary)
    jobs_before = [
        (job.job_id, job.status, job.attempt, job.result)
        for job in business_env.queue.list_jobs(job_type='dataset_generation')
    ]

    returned = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': '  synthetic signed-in return reason  '},
        headers={
            **reviewer_headers,
            'If-Match': etag,
            'Idempotency-Key': 'signed-in-return-key',
        },
    )

    assert returned.status_code == 200, returned.text
    receipt = returned.json()
    assert receipt['parent_sample_id'] == sample.sample_id
    assert stored_sample(repository, sample.sample_id).status is DatasetStatus.REJECTED
    [row] = return_rows(repository)
    assert row['actor'] == 'reviewer-one'
    assert row['generation_job_id'] == str(completed.job_id)
    assert row['generation_request_hash'] == completed.request_hash
    assert row['generation_result_sha256'] == content_digest(completed.result)
    manifest = json.loads(row['input_manifest_json'])
    assert manifest['generation'] == {
        'job_id': str(completed.job_id),
        'request_hash': completed.request_hash,
        'result_sha256': content_digest(completed.result),
    }
    assert manifest['sample']['sample_id'] == sample.sample_id
    jobs_after = [
        (job.job_id, job.status, job.attempt, job.result)
        for job in business_env.queue.list_jobs(job_type='dataset_generation')
    ]
    assert jobs_after == jobs_before
    assert len(model_prompts) == 3

    replay = await client.post(
        f'/api/v1/tasks/{task.task_id}/generate',
        json=request.model_dump(mode='json'),
        headers={**preparer_headers, 'Idempotency-Key': 'signed-in-generation-key'},
    )
    assert replay.status_code == 202, replay.text
    assert replay.json()['job_id'] == job_id


@pytest.mark.parametrize('graph_state', ['removed', 'stale'])
@pytest.mark.asyncio
async def test_return_replay_after_live_edge_change_fails_like_detail_without_writes(
    client, business_env, monkeypatch, graph_state
):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    request_headers = {
        **headers,
        'If-Match': etag,
        'Idempotency-Key': 'return-graph-stability-key',
    }

    first = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers=request_headers,
    )
    assert first.status_code == 200, first.text
    row_before = stored_row(business_env.repository, sample.sample_id)
    returns_before = [dict(row) for row in return_rows(business_env.repository)]
    audit_before = business_env.repository._connection.execute(
        'SELECT COUNT(*) AS total FROM audit_events'
    ).fetchone()['total']

    if graph_state == 'removed':

        async def missing_edges(_self, _uuids, _group_id):
            return []

        monkeypatch.setattr(FakeGraphiti, 'get_edges', missing_edges)
    else:

        async def stale_edges(self, uuids, group_id):
            return [
                SimpleNamespace(
                    uuid=edge_uuid,
                    group_id=group_id,
                    fact='实体甲与实体乙的关系已被改写。',
                    name=self.edge_name,
                    source_node_uuid=self.source_node_uuid,
                    target_node_uuid=self.target_node_uuid,
                    episodes=[EPISODE_ID],
                )
                for edge_uuid in uuids
                if edge_uuid == 'edge-1'
            ]

        monkeypatch.setattr(FakeGraphiti, 'get_edges', stale_edges)

    detail = await client.get(f'/api/v1/samples/{sample.sample_id}', headers=headers)
    replay = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers=request_headers,
    )

    assert detail.status_code == 403
    assert replay.status_code == detail.status_code
    assert replay.json()['detail'] == detail.json()['detail']
    assert stored_row(business_env.repository, sample.sample_id) == row_before
    assert [dict(row) for row in return_rows(business_env.repository)] == returns_before
    assert (
        business_env.repository._connection.execute(
            'SELECT COUNT(*) AS total FROM audit_events'
        ).fetchone()['total']
        == audit_before
    )


@pytest.mark.asyncio
async def test_return_rejects_source_retired_while_graph_verifies(
    client, business_env, monkeypatch
):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    started, release = gate_graph_verification(monkeypatch)

    request_task = asyncio.create_task(
        client.post(
            f'/api/v1/samples/{sample.sample_id}/return',
            json={'reason': 'synthetic return reason'},
            headers={
                **headers,
                'If-Match': etag,
                'Idempotency-Key': 'return-source-retired-race',
            },
        )
    )
    await asyncio.wait_for(started.wait(), timeout=10)
    set_source_export_policy(
        business_env.repository,
        'book-1',
        export_enabled=False,
        reason='retired during graph verification',
        actor='admin-one',
    )
    state_after_mutation = persisted_return_state(business_env.repository)
    return_count_before = len(state_after_mutation['returns'])
    audit_count_before = audit_count(business_env.repository)
    release.set()
    response = await request_task

    assert isinstance(response, Response)
    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_RETURN_PROVENANCE_DETAIL
    assert persisted_return_state(business_env.repository) == state_after_mutation
    assert len(return_rows(business_env.repository)) == return_count_before == 0
    assert audit_count(business_env.repository) == audit_count_before


@pytest.mark.parametrize(
    'mutate',
    [mutate_registered_chunk, mutate_registered_document_scope],
    ids=['changed-chunk-evidence', 'changed-document-scope'],
)
@pytest.mark.asyncio
async def test_return_rejects_source_changed_while_graph_verifies(
    client, business_env, api_app, monkeypatch, mutate
):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    document_store = FakeDocumentStore()
    api_app.dependency_overrides[get_document_store] = lambda: document_store
    started, release = gate_graph_verification(monkeypatch)
    state_before = persisted_return_state(business_env.repository)
    audit_count_before = audit_count(business_env.repository)

    request_task = asyncio.create_task(
        client.post(
            f'/api/v1/samples/{sample.sample_id}/return',
            json={'reason': 'synthetic return reason'},
            headers={
                **headers,
                'If-Match': etag,
                'Idempotency-Key': 'return-source-evidence-race',
            },
        )
    )
    await asyncio.wait_for(started.wait(), timeout=10)
    mutate(document_store)
    release.set()
    response = await request_task

    assert isinstance(response, Response)
    assert response.status_code == 403
    assert persisted_return_state(business_env.repository) == state_before
    assert return_rows(business_env.repository) == []
    assert audit_count(business_env.repository) == audit_count_before


@pytest.mark.parametrize('mutation', ['retired-source', 'changed-evidence'])
@pytest.mark.asyncio
async def test_return_replay_revalidates_source_after_graph_await(
    client, business_env, api_app, monkeypatch, mutation
):
    sample, _ = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    etag = await detail_etag(client, sample.sample_id, headers)
    document_store = FakeDocumentStore()
    api_app.dependency_overrides[get_document_store] = lambda: document_store
    request_headers = {
        **headers,
        'If-Match': etag,
        'Idempotency-Key': 'return-replay-source-race',
    }

    first = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers=request_headers,
    )
    assert first.status_code == 200, first.text

    started, release = gate_graph_verification(monkeypatch)
    replay_task = asyncio.create_task(
        client.post(
            f'/api/v1/samples/{sample.sample_id}/return',
            json={'reason': 'synthetic return reason'},
            headers=request_headers,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=10)
    if mutation == 'retired-source':
        set_source_export_policy(
            business_env.repository,
            'book-1',
            export_enabled=False,
            reason='retired during replay graph verification',
            actor='admin-one',
        )
    else:
        mutate_registered_chunk(document_store)
    state_after_mutation = persisted_return_state(business_env.repository)
    return_count_before = len(state_after_mutation['returns'])
    audit_count_before = audit_count(business_env.repository)
    release.set()
    response = await replay_task

    assert isinstance(response, Response)
    if mutation == 'retired-source':
        assert response.status_code == 409
        assert response.json()['detail'] == SAMPLE_RETURN_PROVENANCE_DETAIL
    else:
        assert response.status_code == 403
    assert response.json() != first.json()
    assert persisted_return_state(business_env.repository) == state_after_mutation
    assert len(return_rows(business_env.repository)) == return_count_before == 1
    assert audit_count(business_env.repository) == audit_count_before


def test_return_record_and_child_binding_are_immutable(business_env):
    repository = business_env.repository
    connection = repository._connection
    connection.execute(
        'INSERT INTO dataset_sample_returns (return_id, request_key, request_sha256, '
        'parent_sample_id, root_sample_id, original_task_id, previous_return_id, '
        'generation_job_id, generation_request_hash, generation_result_sha256, '
        'pre_revision, post_revision, input_manifest_json, input_manifest_sha256, '
        'reason, actor, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            'return-1',
            None,
            'request',
            'sample-1',
            'sample-1',
            'task-1',
            None,
            'job-1',
            'hash',
            'result',
            'pre',
            'post',
            '{}',
            'manifest',
            'private reason',
            'reviewer-1',
            utc_now().isoformat(),
        ),
    )
    connection.commit()
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE dataset_sample_returns SET reason = 'changed' WHERE return_id = 'return-1'"
        )
    connection.rollback()
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("DELETE FROM dataset_sample_returns WHERE return_id = 'return-1'")
    connection.rollback()
    store = SampleReturnStore(connection)
    child_id = child_sample_id_for_return('return-1')
    store.record_regenerated_child(return_id='return-1', child_sample_id=child_id)
    connection.commit()
    # A deterministic same-child retry is a no-op rather than a UNIQUE failure.
    store.record_regenerated_child(return_id='return-1', child_sample_id=child_id)
    connection.commit()
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            'INSERT INTO dataset_sample_return_children '
            '(child_sample_id, return_id, created_at) VALUES (?, ?, ?)',
            ('child-2', 'return-1', utc_now().isoformat()),
        )
    connection.rollback()
    with pytest.raises(ValueError, match='child sample id does not belong'):
        store.record_regenerated_child(
            return_id='return-1', child_sample_id=child_sample_id_for_return('return-2')
        )
    assert store.find_for_child(child_id) is not None


def test_sample_revision_rejects_ambiguous_preconditions():
    with pytest.raises(ValueError, match=SAMPLE_REVISION_REQUIRED_DETAIL):
        parse_if_match(None)
    with pytest.raises(ValueError, match=SAMPLE_REVISION_INVALID_DETAIL):
        parse_if_match('"a", "b"')
    with pytest.raises(ValueError, match=SAMPLE_REVISION_INVALID_DETAIL):
        parse_if_match('*')
    with pytest.raises(ValueError, match=SAMPLE_REVISION_INVALID_DETAIL):
        parse_if_match('dsr1_' + '0' * 64)
    with pytest.raises(ValueError, match=SAMPLE_REVISION_INVALID_DETAIL):
        parse_if_match('W/"dsr1_' + '0' * 64 + '"')
    assert parse_if_match('"dsr1_' + '0' * 64 + '"') == 'dsr1_' + '0' * 64
