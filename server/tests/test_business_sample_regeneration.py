from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx
import pytest
import pytest_asyncio
from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    GenerationProvenance,
    GenerationStageProvenance,
)
from business_core.documents import CHUNKING_STRATEGY_VERSION, EvidenceRef, SourceLocator
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from graph_service.business import worker as worker_module
from graph_service.business.auth import get_business_user_store
from graph_service.business.auth_router import router as auth_router
from graph_service.business.documents_router import get_document_store
from graph_service.business.generation import (
    DatasetSampleRepository,
    GenerationRequest,
    GenerationService,
    _content_digest,
    _evidence_digest,
    _source_key,
    generation_request_identity_payload,
)
from graph_service.business.generation_router import (
    get_dataset_sample_repository,
    router,
)
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import JobStatus, SQLiteJobQueue
from graph_service.business.jobs_router import get_job_queue
from graph_service.business.jobs_router import router as jobs_router
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioSnapshot,
    ScenarioTemplateCreate,
    TaskCreate,
    TemplateStatus,
    utc_now,
)
from graph_service.business.provenance import verified_episode_reference
from graph_service.business.provider_config import bind_provider_config
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business.sample_regeneration import (
    build_regenerated_child,
    plan_regeneration,
    regeneration_result,
    require_regeneration_provider_binding,
)
from graph_service.business.sample_returns import (
    SAMPLE_RETURN_LINEAGE_METADATA_KEY,
    SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL,
    SAMPLE_RETURN_REGENERATION_JOB_CONFLICT_DETAIL,
    SAMPLE_RETURN_REGENERATION_NOT_RETURNED_DETAIL,
    SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL,
    SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL,
    SAMPLE_RETURN_REGENERATION_TASK_TYPE,
    SampleReturnStore,
    child_sample_id_for_return,
    regeneration_task_id,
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
        username='preparer-other',
        password=PREPARER_PASSWORD,
        roles=['data_preparer'],
        corpus_ids={'restricted-books'},
        graph_scopes={'other-graph'},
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
    yield SimpleNamespace(
        repository=repository,
        samples=samples,
        snapshot=snapshot,
        task=task,
        queue=queue,
        user_store=user_store,
        settings=FakeSettings(),
    )
    queue.close()
    user_store.close()
    repository.close()


@pytest.fixture
def api_app(business_env):
    api = FastAPI()
    api.include_router(auth_router)
    api.include_router(jobs_router)
    api.include_router(router)
    api.dependency_overrides[get_business_user_store] = lambda: business_env.user_store
    api.dependency_overrides[get_business_repository] = lambda: business_env.repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: business_env.samples
    api.dependency_overrides[get_document_store] = FakeDocumentStore
    api.dependency_overrides[get_job_queue] = lambda: business_env.queue
    api.dependency_overrides[get_settings] = lambda: business_env.settings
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


async def seed_generated_sample(business_env: SimpleNamespace) -> DatasetSample:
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
    return sample


async def detail_etag(client: AsyncClient, sample_id: str, headers: dict[str, str]) -> str:
    response = await client.get(f'/api/v1/samples/{sample_id}', headers=headers)
    assert response.status_code == 200, response.text
    return response.headers['etag']


async def return_sample(
    client: AsyncClient,
    sample: DatasetSample,
    headers: dict[str, str],
) -> dict[str, Any]:
    etag = await detail_etag(client, sample.sample_id, headers)
    response = await client.post(
        f'/api/v1/samples/{sample.sample_id}/return',
        json={'reason': 'synthetic return reason'},
        headers={**headers, 'If-Match': etag},
    )
    assert response.status_code == 200, response.text
    return response.json()


def stored_sample(repository: BusinessRepository, sample_id: str) -> DatasetSample:
    row = repository._connection.execute(
        'SELECT payload FROM dataset_samples WHERE sample_id = ?', (sample_id,)
    ).fetchone()
    return DatasetSample.model_validate_json(row['payload'])


def rewrite_stored_sample(repository: BusinessRepository, sample: DatasetSample) -> None:
    repository._connection.execute(
        'UPDATE dataset_samples SET payload = ?, updated_at = ? WHERE sample_id = ?',
        (sample.model_dump_json(), utc_now().isoformat(), sample.sample_id),
    )
    repository._connection.commit()


def install_model(monkeypatch, *, outputs: list[str], prompts: list[str]) -> dict[str, Any]:
    """Install a synthetic provider and record prompts and parameters per call."""

    output_iterator = iter(outputs)
    state: dict[str, Any] = {'calls': 0, 'parameters': []}

    class SyntheticModel:
        def __init__(self, **kwargs):
            state['parameters'].append(kwargs.get('parameters'))

        async def __call__(self, prompt: str) -> str:
            state['calls'] += 1
            prompts.append(prompt)
            return next(output_iterator)

    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', SyntheticModel)
    return state


def forbid_graph_client(monkeypatch) -> None:
    def unexpected(*_args, **_kwargs):
        raise AssertionError('regeneration must not construct a graph client')

    monkeypatch.setattr(worker_module, '_create_graphiti_client', unexpected)


def make_worker(business_env: SimpleNamespace) -> worker_module.BusinessJobWorker:
    return worker_module.BusinessJobWorker(
        queue=business_env.queue,
        business_repository=business_env.repository,
        document_store=FakeDocumentStore(),  # type: ignore[arg-type]
        settings=business_env.settings,
        worker_id='regeneration-worker',
        user_store=business_env.user_store,
    )


def regeneration_task_uuid(return_id: str) -> UUID:
    return UUID(regeneration_task_id(return_id))


def rewrite_job_provider_binding(queue: SQLiteJobQueue, job_id: str, binding) -> None:
    """Simulate a queued job admitted under another provider destination."""

    row = queue._connection.execute(
        'SELECT payload FROM business_jobs WHERE job_id = ?', (str(job_id),)
    ).fetchone()
    payload = json.loads(row['payload'])
    payload.update(binding.payload_fields())
    queue._connection.execute(
        'UPDATE business_jobs SET payload = ? WHERE job_id = ?',
        (
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')),
            str(job_id),
        ),
    )
    queue._connection.commit()


@pytest.mark.asyncio
async def test_regenerate_creates_one_deterministic_child_and_preserves_parent(
    client, business_env, monkeypatch
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    parent_after_return = stored_sample(business_env.repository, sample.sample_id)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)

    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert accepted.status_code == 202, accepted.text
    body = accepted.json()
    task_id = body['task_id']
    assert task_id == regeneration_task_id(receipt['return_id'])
    queued = business_env.queue.get(body['job_id'])
    assert queued.status is JobStatus.QUEUED
    assert queued.payload['return_id'] == receipt['return_id']
    assert queued.payload['parent_sample_id'] == sample.sample_id
    dedicated = business_env.repository.get_task(queued.payload['task_id'])
    assert dedicated is not None
    assert dedicated.task_type == SAMPLE_RETURN_REGENERATION_TASK_TYPE
    assert dedicated.graph_scope == sample.metadata['graph_scope']
    assert str(dedicated.scenario_id) == sample.scenario_id
    assert str(dedicated.scenario_snapshot_version) == sample.scenario_version

    prompts: list[str] = []
    state = install_model(
        monkeypatch, outputs=['重新生成的分析。', '重新生成的回答。'], prompts=prompts
    )
    forbid_graph_client(monkeypatch)
    worker = make_worker(business_env)

    assert await worker.run_once() is True

    completed = business_env.queue.get(body['job_id'])
    assert completed.status is JobStatus.SUCCEEDED
    polled = await client.get(f'/api/v1/jobs/{body["job_id"]}', headers=headers)
    assert polled.status_code == 200
    assert polled.json()['status'] == 'succeeded'
    assert polled.json()['task_id'] == task_id
    [child] = business_env.samples.list(task_id=task_id)
    assert child.sample_id == child_sample_id_for_return(receipt['return_id'])
    assert child.task_id == task_id
    assert child.question == sample.question
    assert child.evidence == sample.evidence
    assert child.coverage_units == sample.coverage_units
    assert child.instruction == sample.instruction
    assert child.scenario_context == sample.scenario_context
    assert child.scenario_id == sample.scenario_id
    assert child.scenario_version == sample.scenario_version
    assert child.metadata['graph_scope'] == sample.metadata['graph_scope']
    assert child.think == '重新生成的分析。'
    assert child.answer == '重新生成的回答。'
    assert child.status is DatasetStatus.NEEDS_REVIEW
    lineage = child.metadata[SAMPLE_RETURN_LINEAGE_METADATA_KEY]
    assert lineage['return_id'] == receipt['return_id']
    assert lineage['parent_sample_id'] == sample.sample_id
    assert state['calls'] == 2
    assert len(prompts) == 2
    assert sample.question in prompts[0]
    assert sample.question in prompts[1]
    assert '按步骤整理证据依据。' in prompts[0]
    assert '按训练公文结构生成答案。' in prompts[1]
    assert '重新生成的分析。' in prompts[1]
    assert '实体甲与实体乙存在关系。' in prompts[0]
    assert stored_sample(business_env.repository, sample.sample_id) == parent_after_return
    assert parent_after_return.status is DatasetStatus.REJECTED
    binding = business_env.repository._connection.execute(
        'SELECT child_sample_id FROM dataset_sample_return_children WHERE return_id = ?',
        (receipt['return_id'],),
    ).fetchone()
    assert binding['child_sample_id'] == child.sample_id
    audit = business_env.repository._connection.execute(
        'SELECT action FROM audit_events WHERE object_ref = ?', (child.sample_id,)
    ).fetchall()
    assert [row['action'] for row in audit] == ['dataset_sample_regenerated']


@pytest.mark.asyncio
async def test_regenerate_replays_the_job_and_rejects_a_concurrent_divergent_request(
    client, business_env, monkeypatch
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    first = await client.post(
        f'/api/v1/samples/{sample.sample_id}/regenerate',
        headers={**headers, 'Idempotency-Key': 'regenerate-key-1'},
    )
    assert first.status_code == 202, first.text
    replay = await client.post(
        f'/api/v1/samples/{sample.sample_id}/regenerate',
        headers={**headers, 'Idempotency-Key': 'regenerate-key-1'},
    )
    assert replay.status_code == 202
    assert replay.json()['job_id'] == first.json()['job_id']
    admin_headers = await sign_in(client, 'admin-one', ADMIN_PASSWORD)
    divergent = await client.post(
        f'/api/v1/samples/{sample.sample_id}/regenerate',
        headers={**admin_headers, 'Idempotency-Key': 'regenerate-key-2'},
    )
    assert divergent.status_code == 409
    assert divergent.json()['detail'] == SAMPLE_RETURN_REGENERATION_JOB_CONFLICT_DETAIL

    prompts: list[str] = []
    install_model(monkeypatch, outputs=['分析。', '回答。'], prompts=prompts)
    worker = make_worker(business_env)
    assert await worker.run_once() is True
    after = await client.post(
        f'/api/v1/samples/{sample.sample_id}/regenerate',
        headers={**headers, 'Idempotency-Key': 'regenerate-key-1'},
    )
    assert after.status_code == 202
    assert after.json()['job_id'] == first.json()['job_id']
    assert after.json()['status'] == 'succeeded'
    no_key_after_child = await client.post(
        f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers
    )
    assert no_key_after_child.status_code == 202
    assert no_key_after_child.json()['job_id'] == first.json()['job_id']
    assert len(business_env.samples.list(task_id=first.json()['task_id'])) == 1
    assert await worker.run_once() is False
    children = business_env.repository._connection.execute(
        'SELECT COUNT(*) AS total FROM dataset_sample_return_children WHERE return_id = ?',
        (receipt['return_id'],),
    ).fetchone()['total']
    assert children == 1


@pytest.mark.asyncio
async def test_regenerated_child_can_be_returned_again_with_chained_lineage(
    client, business_env, monkeypatch
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    first_receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    install_model(monkeypatch, outputs=['分析。', '回答。'], prompts=[])
    worker = make_worker(business_env)
    assert await worker.run_once() is True
    [child] = business_env.samples.list(task_id=accepted.json()['task_id'])

    child_receipt = await return_sample(client, child, reviewer_headers)

    assert child_receipt['parent_sample_id'] == child.sample_id
    assert child_receipt['previous_return_id'] == first_receipt['return_id']
    assert child_receipt['root_sample_id'] == sample.sample_id
    assert child_receipt['original_task_id'] == str(business_env.task.task_id)


@pytest.mark.asyncio
async def test_regenerate_requires_a_return(client, business_env):
    sample = await seed_generated_sample(business_env)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)

    response = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert response.status_code == 409
    assert response.json()['detail'] == SAMPLE_RETURN_REGENERATION_NOT_RETURNED_DETAIL


@pytest.mark.parametrize('mutation', ['parent', 'retired-source', 'changed-document'])
@pytest.mark.asyncio
async def test_regenerate_rejects_parent_or_source_change(client, business_env, api_app, mutation):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    document_store = FakeDocumentStore()
    api_app.dependency_overrides[get_document_store] = lambda: document_store
    if mutation == 'parent':
        rewrite_stored_sample(
            business_env.repository,
            stored_sample(business_env.repository, sample.sample_id).model_copy(
                update={'question': '被篡改的问题？'}
            ),
        )
    elif mutation == 'retired-source':
        set_source_export_policy(
            business_env.repository,
            'book-1',
            export_enabled=False,
            reason='synthetic retirement',
            actor='admin-one',
        )
    else:
        book = document_store.get('book-1')
        assert book is not None
        chunk = book.chunks[0]
        chunk.text = f'{chunk.text} late change'
        chunk.text_sha256 = hashlib.sha256(chunk.text.encode()).hexdigest()

    response = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert response.status_code in {403, 409}
    assert business_env.repository.get_task(regeneration_task_uuid(receipt['return_id'])) is None


@pytest.mark.parametrize(
    ('username', 'password', 'expected_status'),
    [
        ('reviewer-one', REVIEWER_PASSWORD, 403),
        ('reader-one', READER_PASSWORD, 403),
        ('preparer-other', PREPARER_PASSWORD, 403),
    ],
)
@pytest.mark.asyncio
async def test_regenerate_rejects_unauthorized_role_and_scope(
    client, business_env, username, password, expected_status
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, username, password)

    response = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert response.status_code == expected_status
    assert business_env.repository.get_task(regeneration_task_uuid(receipt['return_id'])) is None


@pytest.mark.asyncio
async def test_regenerate_quota_and_admission_failures_leave_no_task(client, business_env):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    blocker = business_env.queue.enqueue('synthetic_maintenance', {'graph_scope': 'books-graph'})
    business_env.queue.active_limit = 1

    quota = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert quota.status_code == 503
    assert business_env.repository.get_task(regeneration_task_uuid(receipt['return_id'])) is None
    business_env.queue.active_limit = None
    business_env.queue.request_cancel(blocker.job_id)
    set_source_export_policy(
        business_env.repository,
        'book-1',
        export_enabled=False,
        reason='synthetic retirement',
        actor='admin-one',
    )
    denied = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    assert denied.status_code == 409
    assert denied.json()['detail'] == SAMPLE_RETURN_REGENERATION_SOURCE_DETAIL
    assert business_env.repository.get_task(regeneration_task_uuid(receipt['return_id'])) is None
    assert business_env.queue.list_generation_jobs(regeneration_task_id(receipt['return_id'])) == []


@pytest.mark.asyncio
async def test_regenerate_worker_cancellation_leaves_no_child(client, business_env, monkeypatch):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    job_id = accepted.json()['job_id']
    prompts: list[str] = []
    state: dict[str, Any] = {'calls': 0}

    class CancellingModel:
        def __init__(self, **_kwargs):
            self.outputs = iter(['分析。', '回答。'])

        async def __call__(self, prompt: str) -> str:
            state['calls'] += 1
            prompts.append(prompt)
            business_env.queue.request_cancel(job_id)
            return next(self.outputs)

    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', CancellingModel)
    worker = make_worker(business_env)

    assert await worker.run_once() is True

    cancelled = business_env.queue.get(job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert business_env.samples.list(task_id=accepted.json()['task_id']) == []
    assert (
        business_env.repository._connection.execute(
            'SELECT 1 FROM dataset_sample_return_children WHERE return_id = ?',
            (receipt['return_id'],),
        ).fetchone()
        is None
    )
    assert state['calls'] == 1
    assert len(prompts) == 1


@pytest.mark.asyncio
async def test_regenerate_worker_retry_then_one_child(client, business_env, monkeypatch):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    job_id = accepted.json()['job_id']
    prompts: list[str] = []
    attempts: dict[str, int] = {'count': 0}
    output_iterator = iter(['分析。', '回答。'])

    class FlakyModel:
        def __init__(self, **_kwargs):
            pass

        async def __call__(self, prompt: str) -> str:
            attempts['count'] += 1
            if attempts['count'] == 1:
                raise httpx.ConnectError('synthetic provider outage')
            prompts.append(prompt)
            return next(output_iterator)

    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', FlakyModel)
    monkeypatch.setattr(worker_module, 'BASE_RETRY_DELAY_SECONDS', 0)
    worker = make_worker(business_env)

    assert await worker.run_once() is True
    failed = business_env.queue.get(job_id)
    assert failed.status is JobStatus.RETRY_WAIT
    assert await worker.run_once() is True

    completed = business_env.queue.get(job_id)
    assert completed.status is JobStatus.SUCCEEDED
    [child] = business_env.samples.list(task_id=accepted.json()['task_id'])
    assert child.sample_id == child_sample_id_for_return(receipt['return_id'])
    assert child.answer == '回答。'
    assert len(prompts) == 2


@pytest.mark.asyncio
async def test_regenerate_worker_reauthorizes_the_persisted_actor(
    client, business_env, monkeypatch
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    job = business_env.queue.get(accepted.json()['job_id'])
    business_env.user_store.update_user(job.payload['actor_user_id'], {'roles': ['reviewer']})
    forbid_graph_client(monkeypatch)
    worker = make_worker(business_env)

    assert await worker.run_once() is True

    cancelled = business_env.queue.get(job.job_id)
    assert cancelled.status is JobStatus.CANCELLED
    assert business_env.samples.list(task_id=accepted.json()['task_id']) == []
    assert (
        business_env.repository._connection.execute(
            'SELECT 1 FROM dataset_sample_return_children WHERE return_id = ?',
            (receipt['return_id'],),
        ).fetchone()
        is None
    )


@pytest.mark.asyncio
async def test_regenerate_worker_revalidates_before_provider(client, business_env, monkeypatch):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    rewrite_stored_sample(
        business_env.repository,
        stored_sample(business_env.repository, sample.sample_id).model_copy(
            update={'answer': '在退回后被改写。'}
        ),
    )
    forbid_graph_client(monkeypatch)

    def unexpected_model(*_args, **_kwargs):
        raise AssertionError('a changed parent must fail before any provider call')

    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_model)
    worker = make_worker(business_env)

    assert await worker.run_once() is True

    failed = business_env.queue.get(accepted.json()['job_id'])
    assert failed.status is JobStatus.FAILED
    assert business_env.samples.list(task_id=accepted.json()['task_id']) == []
    assert (
        business_env.repository._connection.execute(
            'SELECT 1 FROM dataset_sample_return_children WHERE return_id = ?',
            (receipt['return_id'],),
        ).fetchone()
        is None
    )


@pytest.mark.asyncio
async def test_regenerate_rejects_provider_endpoint_change_before_admission(
    client, business_env, monkeypatch
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    forbid_graph_client(monkeypatch)

    def unexpected_model(*_args, **_kwargs):
        raise AssertionError('provider must not be constructed after the endpoint changed')

    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_model)
    # Same model ID, different effective base URL: the frozen return binding is A
    # while the current regeneration binding is B.
    business_env.settings.openai_base_url = 'https://other-llm.example/v1'

    denied = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert denied.status_code == 409
    assert denied.json()['detail'] == SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL
    assert business_env.repository.get_task(regeneration_task_uuid(receipt['return_id'])) is None
    assert business_env.queue.list_generation_jobs(regeneration_task_id(receipt['return_id'])) == []


@pytest.mark.asyncio
async def test_regenerate_worker_rejects_changed_provider_binding_before_provider(
    client, business_env, monkeypatch
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    job_id = accepted.json()['job_id']
    business_env.settings.openai_base_url = 'https://other-llm.example/v1'
    rewrite_job_provider_binding(
        business_env.queue, job_id, bind_provider_config(business_env.settings)
    )
    forbid_graph_client(monkeypatch)

    def unexpected_model(*_args, **_kwargs):
        raise AssertionError('provider must not be constructed when the frozen binding changed')

    monkeypatch.setattr(worker_module, 'OpenAICompatibleGenerator', unexpected_model)
    worker = make_worker(business_env)

    assert await worker.run_once() is True

    failed = business_env.queue.get(job_id)
    assert failed.status is JobStatus.FAILED
    assert failed.error == SAMPLE_RETURN_REGENERATION_CONFIGURATION_DETAIL
    assert business_env.samples.list(task_id=accepted.json()['task_id']) == []
    assert (
        business_env.repository._connection.execute(
            'SELECT 1 FROM dataset_sample_return_children WHERE return_id = ?',
            (receipt['return_id'],),
        ).fetchone()
        is None
    )


@pytest.mark.parametrize('mutation', ['missing', 'malformed', 'changed'])
def test_provider_binding_validation_fails_closed_on_tampered_manifest(mutation):
    original = bind_provider_config(
        SimpleNamespace(openai_base_url='https://llm.example/v1', model_name='test-model')
    )
    manifest: dict[str, Any] = {'provider': original.payload_fields()}
    current = original
    if mutation == 'missing':
        del manifest['provider']
    elif mutation == 'malformed':
        manifest['provider']['provider_config_fingerprint'] = '0' * 64
    else:
        current = bind_provider_config(
            SimpleNamespace(openai_base_url='https://other-llm.example/v1', model_name='test-model')
        )

    with pytest.raises(ValueError, match='generation configuration cannot be reproduced'):
        require_regeneration_provider_binding(manifest, current)

    require_regeneration_provider_binding({'provider': original.payload_fields()}, original)


@pytest.mark.asyncio
async def test_regenerate_rejects_a_generation_owner_without_a_provider_binding(
    client, business_env
):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    connection = business_env.repository._connection
    record = SampleReturnStore(connection).find_by_parent(sample.sample_id)
    assert record is not None
    job_row = connection.execute(
        'SELECT payload FROM business_jobs WHERE job_id = ?', (record.generation_job_id,)
    ).fetchone()
    payload = json.loads(job_row['payload'])
    del payload['base_url']
    connection.execute(
        'UPDATE business_jobs SET payload = ? WHERE job_id = ?',
        (
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':')),
            record.generation_job_id,
        ),
    )
    connection.commit()

    denied = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert denied.status_code == 409
    assert denied.json()['detail'] == SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL
    assert business_env.repository.get_task(regeneration_task_uuid(receipt['return_id'])) is None
    assert business_env.queue.list_generation_jobs(regeneration_task_id(receipt['return_id'])) == []


@pytest.mark.asyncio
async def test_regenerate_job_insert_failure_rolls_back_the_task(client, business_env, monkeypatch):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    queue = business_env.queue
    original_append_event = queue._append_event

    def failing_append_event(connection, row, event_type, **kwargs):
        if event_type == 'enqueued':
            raise RuntimeError('synthetic admission failure')
        return original_append_event(connection, row, event_type, **kwargs)

    monkeypatch.setattr(queue, '_append_event', failing_append_event)
    with pytest.raises(RuntimeError, match='synthetic admission failure'):
        await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)

    assert business_env.repository.get_task(regeneration_task_uuid(receipt['return_id'])) is None
    assert queue.list_generation_jobs(regeneration_task_id(receipt['return_id'])) == []


@pytest.mark.asyncio
async def test_persist_regenerated_child_rejects_a_divergent_existing_child(client, business_env):
    sample = await seed_generated_sample(business_env)
    reviewer_headers = await sign_in(client, 'reviewer-one', REVIEWER_PASSWORD)
    receipt = await return_sample(client, sample, reviewer_headers)
    headers = await sign_in(client, 'preparer-one', PREPARER_PASSWORD)
    accepted = await client.post(f'/api/v1/samples/{sample.sample_id}/regenerate', headers=headers)
    job = business_env.queue.claim_next('direct-worker')
    assert job is not None
    assert job.job_id == UUID(accepted.json()['job_id'])
    store = SampleReturnStore(business_env.repository._connection)
    record = store.find_by_id(receipt['return_id'])
    assert record is not None
    parent = stored_sample(business_env.repository, sample.sample_id)
    child = build_regenerated_child(
        parent,
        record=record,
        task_id=str(job.payload['task_id']),
        think='旧分析。',
        answer='旧回答。',
    )
    divergent = child.model_copy(update={'answer': '另一个回答。'})
    connection = business_env.repository._connection
    now = utc_now().isoformat()
    connection.execute(
        'INSERT INTO dataset_samples VALUES (?, ?, ?, ?, ?, ?)',
        (
            divergent.sample_id,
            divergent.task_id,
            divergent.status.value,
            divergent.model_dump_json(),
            now,
            now,
        ),
    )
    connection.execute(
        'INSERT INTO dataset_sample_return_children '
        '(child_sample_id, return_id, created_at) VALUES (?, ?, ?)',
        (divergent.sample_id, receipt['return_id'], now),
    )
    connection.commit()

    with pytest.raises(ValueError, match='conflicts with the deterministic regeneration'):
        business_env.samples.persist_regenerated_child(
            child,
            return_id=receipt['return_id'],
            job_id=str(job.job_id),
            lease_token=job.lease_token,
            result=regeneration_result(child, task_id=str(job.payload['task_id'])),
            before_persist=lambda: None,
        )

    assert stored_sample(business_env.repository, divergent.sample_id) == divergent
    persisted = connection.execute(
        'SELECT COUNT(*) AS total FROM dataset_samples WHERE task_id = ?',
        (job.payload['task_id'],),
    ).fetchone()['total']
    assert persisted == 1


def test_plan_regeneration_rejects_a_changed_template():
    sample = _synthetic_parent()
    tampered = sample.model_copy(
        update={'metadata': {**sample.metadata, 'think_template_snapshot': '改写后的模板。'}}
    )
    with pytest.raises(ValueError, match='generation configuration cannot be reproduced'):
        plan_regeneration(tampered, expected_model_id='test-model')

    plan = plan_regeneration(sample, expected_model_id='test-model')

    assert plan.include_think is True
    assert plan.think is not None
    assert (
        plan.answer.prompt_version
        == 'answer-v1.' + hashlib.sha256('按训练公文结构生成答案。'.encode()).hexdigest()
    )
    assert [reference.source_id for reference in plan.answer.evidence] == [EPISODE_ID]


def _synthetic_parent() -> DatasetSample:
    evidence = [
        EvidenceRef(
            kind='episode',
            source_id=EPISODE_ID,
            document_id='book-1',
            excerpt=CHUNK_TEXT,
            chunk_id=CHUNK_ID,
            chunk_sha256=CHUNK_HASH,
            file_sha256=FILE_HASH,
        )
    ]
    parameters = {'temperature': 0.2}
    answer_template = '按训练公文结构生成答案。'
    think_template = '按步骤整理证据依据。'
    source_keys = [_source_key(reference) for reference in evidence]
    source_sha256 = _evidence_digest(evidence)
    answer_prompt_version = f'answer-v1.{_content_digest(answer_template)}'
    think_prompt_version = f'think-v1.{_content_digest(think_template)}'
    return DatasetSample(
        sample_id='parent-1',
        task_id='task-1',
        scenario_id='scenario-1',
        scenario_version='1',
        question='种子问题？',
        think='旧分析。',
        answer='旧回答。',
        evidence=evidence,
        coverage_units=['关系识别'],
        status=DatasetStatus.REJECTED,
        provenance=GenerationProvenance(
            graph_version='evidence-sha256:' + source_sha256,
            scenario_snapshot_id='scenario-1:1',
            model_id='test-model',
            prompt_version='question.v1;think.1;answer.1',
            generator_version='single-turn.v1',
            schema_version='dataset.sample.v2',
            generation_stages={
                'question': GenerationStageProvenance(
                    model_id='test-model',
                    prompt_version='question.v1',
                    parameters=dict(parameters),
                ),
                'think': GenerationStageProvenance(
                    model_id='test-model',
                    prompt_version=think_prompt_version,
                    parameters=dict(parameters),
                ),
                'answer': GenerationStageProvenance(
                    model_id='test-model',
                    prompt_version=answer_prompt_version,
                    parameters=dict(parameters),
                ),
            },
        ),
        metadata={
            'include_think': True,
            'answer_template_snapshot': answer_template,
            'answer_template_version': 'answer-v1',
            'think_template_snapshot': think_template,
            'think_template_version': 'think-v1',
            'stage_sources': {
                'think': {
                    'prompt_version': think_prompt_version,
                    'source_keys': source_keys,
                    'source_sha256': source_sha256,
                },
                'answer': {
                    'prompt_version': answer_prompt_version,
                    'source_keys': source_keys,
                    'source_sha256': source_sha256,
                },
            },
            'graph_scope': 'books-graph',
        },
    )
