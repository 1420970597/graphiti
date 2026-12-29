from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
import pytest_asyncio
from business_core.datasets import DatasetSample, DatasetStatus, GenerationProvenance
from business_core.documents import CHUNKING_STRATEGY_VERSION, EvidenceRef
from httpx import ASGITransport, AsyncClient

from graph_service.business.auth import get_business_user_store
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.documents_router import get_document_store
from graph_service.business.exports import DatasetExportRepository, new_export_manifest
from graph_service.business.generation import DatasetSampleRepository
from graph_service.business.identity import BusinessUserStore
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.models import (
    ScenarioInstanceCreate,
    ScenarioTemplateCreate,
    TaskCreate,
    TaskStatus,
    TemplateStatus,
)
from graph_service.business.public_errors import JOB_PUBLIC_UNVERIFIED_ERROR
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti

ROOT_USERNAME = 'scope-root-admin'
ROOT_PASSWORD = 'scope-root-admin-password'
USER_PASSWORD = 'scope-test-user-password'
CORPUS_A = 'scope-corpus-a'
CORPUS_B = 'scope-corpus-b'
GRAPH_A = 'scope-graph-a'
GRAPH_B = 'scope-graph-b'
SAMPLE_QUESTION = 'SENSITIVE-SAMPLE-QUESTION-0f905d0d'
SAMPLE_ANSWER = 'SENSITIVE-SAMPLE-ANSWER-88969d1e'
JOB_RESULT = 'SENSITIVE-JOB-RESULT-19b04dc2'
JOB_ERROR = 'SENSITIVE-JOB-ERROR-f43da2e8'
JOB_EVENT = 'SENSITIVE-JOB-EVENT-472fb281'
JOB_PAYLOAD = 'SENSITIVE-JOB-PAYLOAD-14c91b72'
EXPORT_CONTENT = b'{"private":"SENSITIVE-EXPORT-CONTENT-19a4ff36"}\n'


class EmptyScopeGraph:
    def __init__(self) -> None:
        self.search_calls: list[tuple[str, str, int]] = []
        self.edges = SimpleNamespace(entity=SimpleNamespace(get_by_uuids=self.get_edges))

    async def get_edges(self, *_args: Any) -> list[object]:
        return []

    async def search(self, *, query: str, group_ids: list[str], scope: Any, limit: int):
        self.search_calls.append((query, group_ids[0], limit))
        return SimpleNamespace(nodes=[], edges=[])


@dataclass
class ApiHarness:
    client: AsyncClient
    repository: BusinessRepository
    users: BusinessUserStore
    documents: DocumentStore
    queue: SQLiteJobQueue
    graph: EmptyScopeGraph

    async def account(
        self,
        username: str,
        *,
        roles: list[str],
        corpus_ids: set[str] | None,
        graph_scopes: set[str] | None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        response = await self.client.post(
            '/api/v1/users',
            headers=await self.admin_headers(),
            json={
                'username': username,
                'password': USER_PASSWORD,
                'roles': roles,
                'corpus_ids': sorted(corpus_ids) if corpus_ids is not None else None,
                'graph_scopes': sorted(graph_scopes) if graph_scopes is not None else None,
            },
        )
        assert response.status_code == 201, response.text
        return response.json(), await self.headers_for(username)

    async def headers_for(self, username: str, password: str = USER_PASSWORD) -> dict[str, str]:
        response = await self.client.post(
            '/api/v1/auth/login',
            json={'username': username, 'password': password},
        )
        assert response.status_code == 200, response.text
        return {'Authorization': f'Bearer {response.json()["access_token"]}'}

    async def admin_headers(self) -> dict[str, str]:
        return await self.headers_for(ROOT_USERNAME, ROOT_PASSWORD)

    async def update_user(self, user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        payload = {
            key: sorted(value)
            if key in {'corpus_ids', 'graph_scopes'} and value is not None
            else value
            for key, value in updates.items()
        }
        response = await self.client.patch(
            f'/api/v1/users/{user_id}',
            headers=await self.admin_headers(),
            json=payload,
        )
        assert response.status_code == 200, response.text
        return response.json()

    @staticmethod
    def token(headers: dict[str, str]) -> str:
        return headers['Authorization'].removeprefix('Bearer ')

    async def create_document(
        self,
        headers: dict[str, str],
        *,
        corpus_id: str = CORPUS_A,
        graph_scope: str = GRAPH_A,
        text: str = 'Registered evidenceused only by the scope regression fixture.',
    ) -> StoredDocument:
        response = await self.client.post(
            '/api/v1/documents',
            params={
                'corpus_id': corpus_id,
                'group_id': graph_scope,
                'title': 'Scope regression source',
            },
            files={'file': (f'{uuid4()}.md', text.encode(), 'text/markdown')},
            headers=headers,
        )
        assert response.status_code == 201, response.text
        document_id = response.json()['document_id']
        self.documents.set_ingest_status(document_id, 'completed')
        document = self.documents.get(document_id)
        assert document is not None
        return document

    def create_task(self, graph_scope: str = GRAPH_A):
        template = self.repository.create_template(
            ScenarioTemplateCreate(
                name='Scope regression scenario',
                initial_situation={'area': 'scope-fixture'},
                forces=[{'unit': 'scope-fixture-unit'}],
            )
        )
        self.repository.submit_template_for_review(
            template.template_id, template.version, actor='scope-root-admin'
        )
        self.repository.review_template(
            template.template_id,
            template.version,
            approved=True,
            actor='scope-reviewer',
        )
        self.repository.set_template_status(
            template.template_id,
            template.version,
            TemplateStatus.PUBLISHED,
            actor='scope-root-admin',
        )
        snapshot = self.repository.create_snapshot(
            ScenarioInstanceCreate(
                template_id=template.template_id,
                template_version=template.version,
                graph_scope=graph_scope,
            )
        )
        return self.repository.create_task(
            TaskCreate(
                task_type='dataset_generation',
                scenario_id=snapshot.scenario_id,
                scenario_snapshot_version=snapshot.snapshot_version,
                graph_scope=graph_scope,
            )
        )

    def create_sample(self, document: StoredDocument, task) -> DatasetSample:
        chunk = document.chunks[0]
        episode_id = str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk.chunk_id}'))
        sample = DatasetSample(
            sample_id=str(uuid4()),
            task_id=str(task.task_id),
            scenario_id=str(task.scenario_id),
            scenario_version=str(task.scenario_snapshot_version),
            question=SAMPLE_QUESTION,
            answer=SAMPLE_ANSWER,
            evidence=[
                EvidenceRef(
                    kind='episode',
                    source_id=episode_id,
                    document_id=document.document_id,
                    source_title=document.title or document.file_name,
                    excerpt=chunk.text,
                    file_sha256=document.file_sha256,
                    chunk_id=chunk.chunk_id,
                    chunk_sha256=chunk.text_sha256,
                    source_locators=tuple(chunk.source_locators),
                    parser_version=chunk.parser_version,
                    chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
                    enrichment_model_ids=(),
                )
            ],
            status=DatasetStatus.APPROVED,
            provenance=GenerationProvenance(
                graph_version='evidence-sha256:scope-regression',
                scenario_snapshot_id=(f'{task.scenario_id}:{task.scenario_snapshot_version}'),
                model_id='scope-test-model',
                prompt_version='scope-test-prompt-v1',
                generator_version='scope-test-generator-v1',
                schema_version='dataset.sample.v1',
            ),
            metadata={'graph_scope': document.group_id},
        )
        DatasetSampleRepository(self.repository).create_many([sample])
        return sample

    def create_export(self):
        content = EXPORT_CONTENT
        export_repository = DatasetExportRepository(self.repository)
        manifest = new_export_manifest(
            actor='scope-export-owner',
            format='alpaca',
            schema_version='alpaca.single-turn.v3',
            sample_ids=['scope-export-sample'],
            filters={'status': 'approved'},
            graph_scopes={GRAPH_B},
            corpus_ids={CORPUS_B},
            source_document_ids={'scope-export-document'},
            source_document_versions=[],
            scenario_snapshot_versions=set(),
            scenario_snapshot_hashes=[],
            template_versions=set(),
            code_version='scope-regression-test',
            validation={'passed': True},
            file_name='scope-dataset.jsonl',
            media_type='application/x-ndjson',
            content=content,
        )
        export_repository.create(manifest, content)
        return manifest, content


def _synthetic_settings() -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key='test-key',
        openai_base_url=None,
        model_name='test-model',
        embedding_model_id=None,
        embedding_api_key=None,
        embedding_base_url=None,
        graphiti_embedding_model='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
        business_model_call_concurrency=4,
        business_model_call_actor_concurrency=1,
        business_model_call_actor_window_limit=30,
        business_model_call_actor_window_seconds=900,
    )


@pytest_asyncio.fixture
async def harness(tmp_path) -> AsyncIterator[ApiHarness]:
    database_path = str(tmp_path / 'business-auth-scope-regression.db')
    repository = BusinessRepository(database_path)
    users = BusinessUserStore(
        database_path,
        bootstrap_username=ROOT_USERNAME,
        bootstrap_password=ROOT_PASSWORD,
        audit_repository=repository,
    )
    documents = DocumentStore(database_path, str(tmp_path / 'documents'))
    queue = SQLiteJobQueue(database_path)
    graph = EmptyScopeGraph()
    overrides = {
        get_business_user_store: lambda: users,
        get_business_repository: lambda: repository,
        get_document_store: lambda: documents,
        _get_document_store: lambda: documents,
        get_job_queue: lambda: queue,
        get_graphiti: lambda: graph,
        get_settings: _synthetic_settings,
    }
    previous = {
        key: app.dependency_overrides[key] for key in overrides if key in app.dependency_overrides
    }
    app.dependency_overrides.update(overrides)
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url='http://auth-scope.test'
        ) as client:
            yield ApiHarness(client, repository, users, documents, queue, graph)
    finally:
        for key in overrides:
            app.dependency_overrides.pop(key, None)
        app.dependency_overrides.update(previous)
        queue.close()
        documents.close()
        users.close()
        repository.close()


@pytest.mark.asyncio
async def test_authorized_ingest_job_persists_stable_account_id_without_identity_drift(harness):
    user, headers = await harness.account(
        'ingest-job-owner',
        roles=['data_preparer'],
        corpus_ids={CORPUS_A},
        graph_scopes={GRAPH_A},
    )
    document = await harness.create_document(headers)

    response = await harness.client.post(
        f'/api/v1/documents/{document.document_id}/ingest', headers=headers
    )

    assert response.status_code == 202, response.text
    job = harness.queue.list_jobs(job_type='document_ingest')[-1]
    assert job.payload['actor_user_id'] == user['user_id']
    assert job.payload['actor'] == user['username']
    identity = {key: value for key, value in job.payload.items() if key != 'actor_user_id'}
    expected_hash = hashlib.sha256(
        f'document_ingest\n{json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))}'.encode()
    ).hexdigest()
    assert job.request_hash == expected_hash


@pytest.mark.asyncio
async def test_same_token_after_role_demotion_loses_admin_and_document_write_access(harness):
    user, headers = await harness.account(
        'demoted-system-admin',
        roles=['system_admin'],
        corpus_ids=None,
        graph_scopes=None,
    )
    before_users = await harness.client.get('/api/v1/users', headers=headers)
    created = await harness.create_document(headers)

    await harness.update_user(
        user['user_id'],
        {'roles': ['read_only'], 'corpus_ids': {CORPUS_A}, 'graph_scopes': {GRAPH_A}},
    )

    after_users = await harness.client.get('/api/v1/users', headers=headers)
    denied_write = await harness.client.post(
        '/api/v1/documents',
        params={'corpus_id': CORPUS_A, 'group_id': GRAPH_A},
        files={'file': ('after-demotion.md', b'# Must not be registered', 'text/markdown')},
        headers=headers,
    )

    assert before_users.status_code == 200
    assert created.document_id
    assert after_users.status_code == 403
    assert denied_write.status_code == 403
    assert [item.document_id for item in harness.documents.list()] == [created.document_id]
    session_user = harness.users.get_session_user(harness.token(headers))
    assert session_user is not None
    assert session_user['roles'] == ['read_only']


@pytest.mark.asyncio
async def test_same_token_scope_narrowing_denies_old_document_and_graph_access(harness):
    user, headers = await harness.account(
        'narrowed-document-reader',
        roles=['data_preparer'],
        corpus_ids={CORPUS_A, CORPUS_B},
        graph_scopes={GRAPH_A, GRAPH_B},
    )
    old_document = await harness.create_document(headers)
    retained_document = await harness.create_document(
        headers, corpus_id=CORPUS_B, graph_scope=GRAPH_B
    )
    before_graph = await harness.client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_A, 'query': 'scope fixture query'},
        headers=headers,
    )
    assert before_graph.status_code == 200, before_graph.text

    await harness.update_user(
        user['user_id'], {'corpus_ids': [CORPUS_B], 'graph_scopes': [GRAPH_B]}
    )

    old_detail = await harness.client.get(
        f'/api/v1/documents/{old_document.document_id}', headers=headers
    )
    listed = await harness.client.get('/api/v1/documents', headers=headers)
    filtered_old_corpus = await harness.client.get(
        '/api/v1/documents', params={'corpus_id': CORPUS_A}, headers=headers
    )
    old_graph = await harness.client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_A, 'query': 'must not reach graph'},
        headers=headers,
    )
    retained_graph = await harness.client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_B, 'query': 'new scope remains valid'},
        headers=headers,
    )

    assert old_detail.status_code == 403
    assert [item['document_id'] for item in listed.json()] == [retained_document.document_id]
    assert filtered_old_corpus.status_code == 403
    assert old_graph.status_code == 403
    assert retained_graph.status_code == 200, retained_graph.text
    assert harness.graph.search_calls == [
        ('scope fixture query', GRAPH_A, 40),
        ('new scope remains valid', GRAPH_B, 40),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'updates',
    [
        {'corpus_ids': [CORPUS_B], 'graph_scopes': [GRAPH_A]},
        {'corpus_ids': [CORPUS_A], 'graph_scopes': [GRAPH_B]},
    ],
    ids=['corpus-revoked', 'graph-revoked'],
)
async def test_same_token_scope_revocation_denies_sample_and_filters_list(harness, updates):
    user, headers = await harness.account(
        'narrowed-sample-reader',
        roles=['data_preparer'],
        corpus_ids={CORPUS_A, CORPUS_B},
        graph_scopes={GRAPH_A, GRAPH_B},
    )
    document = await harness.create_document(headers)
    task = harness.create_task()
    sample = harness.create_sample(document, task)
    before_detail = await harness.client.get(f'/api/v1/samples/{sample.sample_id}', headers=headers)
    before_list = await harness.client.get('/api/v1/samples', headers=headers)
    assert before_detail.status_code == 200, before_detail.text
    assert [item['sample_id'] for item in before_list.json()] == [sample.sample_id]

    await harness.update_user(user['user_id'], updates)

    after_detail = await harness.client.get(f'/api/v1/samples/{sample.sample_id}', headers=headers)
    after_list = await harness.client.get('/api/v1/samples', headers=headers)

    assert after_detail.status_code == 403
    assert after_list.status_code == 200
    assert after_list.json() == []
    assert SAMPLE_QUESTION not in after_detail.text
    assert SAMPLE_ANSWER not in after_detail.text
    assert SAMPLE_QUESTION not in after_list.text
    assert SAMPLE_ANSWER not in after_list.text


@pytest.mark.asyncio
async def test_cross_scope_job_get_events_and_cancel_hide_markers_and_preserve_state(harness):
    user, headers = await harness.account(
        'cross-scope-job-user',
        roles=['data_preparer'],
        corpus_ids={CORPUS_A, CORPUS_B},
        graph_scopes={GRAPH_A, GRAPH_B},
    )
    task = harness.create_task(GRAPH_B)
    job = harness.queue.enqueue(
        'dataset_generation',
        {
            'task_id': str(task.task_id),
            'graph_scope': GRAPH_B,
            'corpus_ids': [CORPUS_B],
            'all_scopes': False,
            'private_payload_marker': JOB_PAYLOAD,
        },
    )
    claimed = harness.queue.claim_next('scope-regression-worker')
    assert claimed is not None and claimed.job_id == job.job_id
    harness.queue.update_progress(
        job.job_id,
        claimed.lease_token or '',
        stage='restricted-stage',
        progress=25,
        detail={'secret': JOB_EVENT},
    )
    harness.queue._connection.execute(
        'UPDATE business_jobs SET error = ?, result = ? WHERE job_id = ?',
        (JOB_ERROR, json.dumps({'secret': JOB_RESULT}), str(job.job_id)),
    )
    before_get = await harness.client.get(f'/api/v1/jobs/{job.job_id}', headers=headers)
    before_events = await harness.client.get(f'/api/v1/jobs/{job.job_id}/events', headers=headers)
    assert before_get.status_code == 200, before_get.text
    assert before_get.json()['result'] == {'secret': JOB_RESULT}
    # The read projection never publishes an unverified stored error.
    assert before_get.json()['error'] == JOB_PUBLIC_UNVERIFIED_ERROR
    assert harness.queue.get(job.job_id).error == JOB_ERROR
    assert before_events.status_code == 200
    assert before_events.json()[-1]['detail'] == {'secret': JOB_EVENT}
    job_before = harness.queue.get(job.job_id)
    events_before = harness.queue.list_events(job.job_id)
    task_before = harness.repository.get_task(task.task_id)

    await harness.update_user(
        user['user_id'], {'corpus_ids': [CORPUS_A], 'graph_scopes': [GRAPH_A]}
    )

    denied_get = await harness.client.get(f'/api/v1/jobs/{job.job_id}', headers=headers)
    denied_events = await harness.client.get(f'/api/v1/jobs/{job.job_id}/events', headers=headers)
    denied_cancel = await harness.client.post(f'/api/v1/jobs/{job.job_id}/cancel', headers=headers)
    listed = await harness.client.get('/api/v1/jobs', headers=headers)

    for response in (denied_get, denied_events, denied_cancel):
        assert response.status_code == 404
        assert response.json() == {'detail': 'job not found'}
        for marker in (JOB_RESULT, JOB_ERROR, JOB_EVENT, JOB_PAYLOAD, str(task.task_id)):
            assert marker not in response.text
    assert listed.status_code == 200
    assert listed.json() == []
    assert harness.queue.get(job.job_id) == job_before
    assert harness.queue.list_events(job.job_id) == events_before
    assert harness.repository.get_task(task.task_id) == task_before
    assert harness.repository.get_task(task.task_id).status is not TaskStatus.CANCELLED


@pytest.mark.asyncio
async def test_cross_scope_export_revoke_after_demotion_preserves_manifest_and_bytes(harness):
    user, headers = await harness.account(
        'demoted-export-admin',
        roles=['data_admin'],
        corpus_ids=None,
        graph_scopes=None,
    )
    manifest, content = harness.create_export()
    before_download = await harness.client.get(
        f'/api/v1/datasets/exports/{manifest.export_id}/download', headers=headers
    )
    assert before_download.status_code == 200
    assert before_download.content == content
    before = DatasetExportRepository(harness.repository).get(manifest.export_id)

    await harness.update_user(
        user['user_id'],
        {'roles': ['data_preparer'], 'corpus_ids': [CORPUS_A], 'graph_scopes': [GRAPH_A]},
    )

    denied_revoke = await harness.client.post(
        f'/api/v1/datasets/exports/{manifest.export_id}/revoke',
        json={'reason': 'cross-scope revocation must not be applied'},
        headers=headers,
    )
    denied_download = await harness.client.get(
        f'/api/v1/datasets/exports/{manifest.export_id}/download', headers=headers
    )
    history = await harness.client.get('/api/v1/datasets/exports', headers=headers)

    assert denied_revoke.status_code == 403
    assert denied_revoke.json() == {'detail': 'insufficient business role'}
    assert EXPORT_CONTENT.decode() not in denied_revoke.text
    assert denied_download.status_code == 404
    assert denied_download.json() == {'detail': 'dataset export not found'}
    assert history.status_code == 200
    assert history.json() == []
    assert DatasetExportRepository(harness.repository).get(manifest.export_id) == before
    assert (
        harness.repository._connection.execute(
            "SELECT COUNT(*) FROM audit_events WHERE action = 'dataset_export_revoked' "
            'AND object_ref = ?',
            (str(manifest.export_id),),
        ).fetchone()[0]
        == 0
    )


@pytest.mark.asyncio
async def test_admin_created_all_scopes_job_is_hidden_after_role_demotion(harness):
    user, headers = await harness.account(
        'demoted-all-scopes-job-owner',
        roles=['system_admin'],
        corpus_ids=None,
        graph_scopes=None,
    )
    job = harness.queue.enqueue(
        'dataset_generation',
        {
            'graph_scope': GRAPH_A,
            'corpus_ids': [],
            'all_scopes': True,
            'private_payload_marker': JOB_PAYLOAD,
        },
    )
    before = await harness.client.get(f'/api/v1/jobs/{job.job_id}', headers=headers)
    assert before.status_code == 200

    await harness.update_user(
        user['user_id'],
        {'roles': ['data_preparer'], 'corpus_ids': [CORPUS_A], 'graph_scopes': [GRAPH_A]},
    )

    after = await harness.client.get(f'/api/v1/jobs/{job.job_id}', headers=headers)
    events = await harness.client.get(f'/api/v1/jobs/{job.job_id}/events', headers=headers)
    listed = await harness.client.get('/api/v1/jobs', headers=headers)

    assert after.status_code == 404
    assert after.json() == {'detail': 'job not found'}
    assert JOB_PAYLOAD not in after.text
    assert events.status_code == 404
    assert listed.json() == []


@pytest.mark.asyncio
@pytest.mark.parametrize('role', ['data_admin', 'system_admin'])
@pytest.mark.parametrize('scope_values', [None, set()], ids=['null-scopes', 'empty-scopes'])
async def test_all_scope_admin_roles_ignore_null_and_empty_scope_assignments(
    harness, role, scope_values
):
    _, headers = await harness.account(
        f'{role}-all-scope-check',
        roles=[role],
        corpus_ids=scope_values,
        graph_scopes=scope_values,
    )
    document = await harness.create_document(headers)
    task = harness.create_task(GRAPH_B)
    sample = harness.create_sample(
        await harness.create_document(headers, corpus_id=CORPUS_B, graph_scope=GRAPH_B), task
    )
    job = harness.queue.enqueue(
        'dataset_generation',
        {'graph_scope': GRAPH_A, 'corpus_ids': [], 'all_scopes': True},
    )
    manifest, _ = harness.create_export()

    document_detail = await harness.client.get(
        f'/api/v1/documents/{document.document_id}', headers=headers
    )
    documents = await harness.client.get('/api/v1/documents', headers=headers)
    graph = await harness.client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_A, 'query': 'all scope query'},
        headers=headers,
    )
    sample_detail = await harness.client.get(f'/api/v1/samples/{sample.sample_id}', headers=headers)
    job_detail = await harness.client.get(f'/api/v1/jobs/{job.job_id}', headers=headers)
    exports = await harness.client.get('/api/v1/datasets/exports', headers=headers)
    download = await harness.client.get(
        f'/api/v1/datasets/exports/{manifest.export_id}/download', headers=headers
    )

    assert document_detail.status_code == 200
    assert len(documents.json()) == 2
    assert graph.status_code == 200, graph.text
    assert sample_detail.status_code == 200, sample_detail.text
    assert job_detail.status_code == 200
    assert [item['export_id'] for item in exports.json()] == [str(manifest.export_id)]
    assert download.status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize('scope_values', [None, set()], ids=['null-scopes', 'empty-scopes'])
async def test_non_admin_empty_scope_assignments_deny_direct_access_and_filter_lists(
    harness, scope_values
):
    document = await harness.create_document(await harness.admin_headers())
    task = harness.create_task()
    sample = harness.create_sample(document, task)
    job = harness.queue.enqueue(
        'dataset_generation',
        {
            'graph_scope': GRAPH_A,
            'corpus_ids': [CORPUS_A],
            'all_scopes': False,
            'private_payload_marker': JOB_PAYLOAD,
        },
    )
    manifest, _ = harness.create_export()
    _, headers = await harness.account(
        'empty-scope-preparer',
        roles=['data_preparer'],
        corpus_ids=scope_values,
        graph_scopes=scope_values,
    )

    document_detail = await harness.client.get(
        f'/api/v1/documents/{document.document_id}', headers=headers
    )
    documents = await harness.client.get('/api/v1/documents', headers=headers)
    graph = await harness.client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_A, 'query': 'empty scope query'},
        headers=headers,
    )
    sample_detail = await harness.client.get(f'/api/v1/samples/{sample.sample_id}', headers=headers)
    samples = await harness.client.get('/api/v1/samples', headers=headers)
    job_detail = await harness.client.get(f'/api/v1/jobs/{job.job_id}', headers=headers)
    jobs = await harness.client.get('/api/v1/jobs', headers=headers)
    exports = await harness.client.get('/api/v1/datasets/exports', headers=headers)
    export_download = await harness.client.get(
        f'/api/v1/datasets/exports/{manifest.export_id}/download', headers=headers
    )

    assert document_detail.status_code == 403
    assert documents.status_code == 200
    assert documents.json() == []
    assert graph.status_code == 403
    assert sample_detail.status_code == 403
    assert samples.status_code == 200
    assert samples.json() == []
    assert job_detail.status_code == 404
    assert jobs.status_code == 200
    assert jobs.json() == []
    assert exports.status_code == 200
    assert exports.json() == []
    assert export_download.status_code == 404
    assert SAMPLE_QUESTION not in sample_detail.text
    assert JOB_PAYLOAD not in job_detail.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'updates',
    [{'corpus_ids': [CORPUS_A]}, {'graph_scopes': [GRAPH_A]}],
    ids=['corpus-revoked', 'graph-revoked'],
)
async def test_export_scope_checks_require_both_graph_and_corpus_assignments(harness, updates):
    manifest, content = harness.create_export()
    user, headers = await harness.account(
        'partial-scope-export-user',
        roles=['data_preparer'],
        corpus_ids={CORPUS_A, CORPUS_B},
        graph_scopes={GRAPH_A, GRAPH_B},
    )
    before = await harness.client.get(
        f'/api/v1/datasets/exports/{manifest.export_id}/download', headers=headers
    )
    assert before.status_code == 200
    assert before.content == content

    await harness.update_user(user['user_id'], updates)

    after_download = await harness.client.get(
        f'/api/v1/datasets/exports/{manifest.export_id}/download', headers=headers
    )
    history = await harness.client.get('/api/v1/datasets/exports', headers=headers)

    assert after_download.status_code == 404
    assert after_download.json() == {'detail': 'dataset export not found'}
    assert EXPORT_CONTENT.decode() not in after_download.text
    assert history.json() == []
