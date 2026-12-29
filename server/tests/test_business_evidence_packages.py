from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio
from business_core.datasets import DatasetSample, DatasetStatus
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from test_business_generation_api import (
    FakeDocumentStore,
    FakeGraphiti,
    FakeSettings,
    approved_sample,
    create_snapshot_and_task,
    generation_request,
    save_relation_review_for_test,
)

from graph_service.business.auth import BusinessPrincipal, BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.evidence_packages import (
    EVIDENCE_PACKAGE_METADATA_ID_KEY,
    EVIDENCE_PACKAGE_METADATA_KEYS,
    EVIDENCE_PACKAGE_METADATA_SHA256_KEY,
    EVIDENCE_PACKAGE_METADATA_VERSION_KEY,
    EVIDENCE_PACKAGE_MISSING,
    EVIDENCE_PACKAGE_SCHEMA_VERSION,
    EvidencePackageError,
    EvidencePackageIntegrityError,
    attach_evidence_package,
    build_evidence_package,
    decode_evidence_package,
    evidence_digest,
    package_snapshot,
    read_evidence_package_reference,
    sample_evidence_package_errors,
    scenario_snapshot_digest,
    sha256_text,
    validate_evidence_package,
)
from graph_service.business.generation import (
    DatasetSampleRepository,
    ExportRequest,
    GenerationService,
)
from graph_service.business.generation_router import (
    _evidence_package_errors,
    get_dataset_sample_repository,
    preview_dataset_export,
    router,
)
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import get_job_queue
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.config import get_settings
from graph_service.zep_graphiti import get_graphiti


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


@pytest.fixture
def state(tmp_path):
    repository = BusinessRepository(str(tmp_path / 'business.db'))
    snapshot, task = create_snapshot_and_task(repository)
    samples = DatasetSampleRepository(repository)
    graphiti = FakeGraphiti()
    documents = FakeDocumentStore()
    save_relation_review_for_test(repository, graphiti, documents)
    value = SimpleNamespace(
        path=repository.database_path,
        repository=repository,
        samples=samples,
        snapshot=snapshot,
        task=task,
        graphiti=graphiti,
        documents=documents,
    )
    try:
        yield value
    finally:
        value.repository.close()


async def generate_sample(
    state: SimpleNamespace,
    *,
    include_think: bool = True,
) -> DatasetSample:
    outputs = iter(
        ['["实体甲与实体乙有什么关系？"]', '依据图谱证据整理。', '模拟分析结果。']
        if include_think
        else ['["实体甲与实体乙有什么关系？"]', '模拟分析结果。']
    )

    async def llm_call(_: str) -> str:
        return next(outputs)

    service = GenerationService(
        business_repository=state.repository,
        sample_repository=state.samples,
        graphiti=state.graphiti,
        document_store=state.documents,
        allowed_corpus_ids={'books'},
        llm_call=llm_call,
        model_id='test-model',
    )
    request = generation_request(state.snapshot).model_copy(update={'include_think': include_think})
    result = await service.generate(str(state.task.task_id), request)
    sample = state.samples.get(result.sample_ids[0])
    assert sample is not None
    return sample


@pytest.fixture
def api_app(state):
    queue = SQLiteJobQueue(state.repository.database_path)
    api = FastAPI()
    api.include_router(router)
    api.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='reviewer-1',
        roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
        graph_scopes={'books-graph'},
        corpus_ids={'books'},
    )
    api.dependency_overrides[get_business_repository] = lambda: state.repository
    api.dependency_overrides[get_dataset_sample_repository] = lambda: state.samples
    api.dependency_overrides[get_document_store] = lambda: state.documents
    api.dependency_overrides[get_job_queue] = lambda: queue
    api.dependency_overrides[get_settings] = lambda: FakeSettings()
    api.dependency_overrides[get_graphiti] = lambda: state.graphiti
    try:
        yield api, queue
    finally:
        queue.close()


@pytest_asyncio.fixture
async def client(api_app):
    api, _ = api_app
    async with AsyncClient(transport=ASGITransport(app=api), base_url='http://test') as value:
        yield value


@pytest.mark.asyncio
async def test_generation_persists_versioned_immutable_evidence_package_and_reloads(state):
    sample = await generate_sample(state)
    metadata = sample.metadata
    assert metadata[EVIDENCE_PACKAGE_METADATA_VERSION_KEY] == EVIDENCE_PACKAGE_SCHEMA_VERSION
    package_id = metadata[EVIDENCE_PACKAGE_METADATA_ID_KEY]
    package_sha = metadata[EVIDENCE_PACKAGE_METADATA_SHA256_KEY]
    assert isinstance(package_id, str) and package_id
    assert isinstance(package_sha, str) and len(package_sha) == 64

    stored = state.repository.get_evidence_package(package_id)
    assert stored is not None
    assert stored.sha256 == package_sha
    package = stored.package
    assert package.schema_version == 'evidence-package.v1'
    assert package.task_id == sample.task_id
    assert package.sample_id == sample.sample_id
    assert package.graph_scope == 'books-graph'
    assert package.scenario.scenario_id == str(state.snapshot.scenario_id)
    assert package.scenario.snapshot_version == state.snapshot.snapshot_version
    assert package.scenario.snapshot_sha256 == scenario_snapshot_digest(state.snapshot)
    assert package.evidence == sample.evidence
    assert package.evidence_sha256 == evidence_digest(sample.evidence)
    assert package.provenance == sample.provenance
    assert package.stage_sources == metadata['stage_sources']
    assert package.include_think is True
    assert package.output_mode == 'single_turn'
    assert package.coverage_goals == metadata['coverage_goals']
    assert package.answer_template_sha256 == metadata['answer_template_sha256']
    assert package.think_template_sha256 == metadata['think_template_sha256']
    assert (
        validate_evidence_package(
            package,
            sample=sample,
            task=state.task,
            snapshot=state.snapshot,
        )
        == []
    )
    assert (
        sample_evidence_package_errors(
            state.repository._connection,
            sample=sample,
            task=state.task,
            snapshot=state.snapshot,
        )
        == []
    )

    decoded = decode_evidence_package(stored.payload, expected_sha256=package_sha)
    assert decoded == stored
    assert read_evidence_package_reference(sample) is not None

    # Reopen the SQLite file and reload the immutable package with hash validation.
    state.repository.close()
    state.repository = BusinessRepository(state.path)
    reopened = state.repository.get_evidence_package(package_id)
    assert reopened is not None
    assert reopened.payload == stored.payload
    assert reopened.sha256 == package_sha

    # SQLite triggers reject mutation and deletion of the immutable snapshot.
    for statement in (
        'UPDATE evidence_packages SET payload = ? WHERE package_id = ?',
        'DELETE FROM evidence_packages WHERE package_id = ?',
    ):
        arguments = ('{}', package_id) if statement.startswith('UPDATE') else (package_id,)
        with pytest.raises(sqlite3.DatabaseError, match='evidence packages are immutable'):
            state.repository._connection.execute(statement, arguments)


@pytest.mark.asyncio
async def test_generation_persists_package_for_include_think_disabled(state):
    snapshot, task = create_snapshot_and_task(state.repository, graph_scope='books-graph')
    state.snapshot = snapshot
    state.task = task
    state.graphiti = FakeGraphiti()
    state.documents = FakeDocumentStore()
    save_relation_review_for_test(state.repository, state.graphiti, state.documents)

    sample = await generate_sample(state, include_think=False)

    assert sample.think is None
    stored = state.repository.get_evidence_package_for_sample(sample.sample_id)
    assert stored is not None
    assert stored.package.include_think is False
    assert stored.package.think_template_version is None
    assert stored.package.think_template_sha256 is None
    assert (
        sample_evidence_package_errors(
            state.repository._connection,
            sample=sample,
            task=state.task,
            snapshot=state.snapshot,
        )
        == []
    )


@pytest.mark.asyncio
async def test_evidence_package_reload_rejects_tampered_payload(state):
    sample = await generate_sample(state)
    package_id = sample.metadata[EVIDENCE_PACKAGE_METADATA_ID_KEY]
    stored = state.repository.get_evidence_package(package_id)
    assert stored is not None
    tampered_payload = stored.payload.replace(
        EVIDENCE_PACKAGE_SCHEMA_VERSION, EVIDENCE_PACKAGE_SCHEMA_VERSION + ' ', 1
    )
    connection = state.repository._connection
    connection.execute('DROP TRIGGER immutable_evidence_packages_update')
    connection.execute(
        'UPDATE evidence_packages SET payload = ? WHERE package_id = ?',
        (tampered_payload, package_id),
    )
    connection.commit()

    with pytest.raises(EvidencePackageIntegrityError):
        state.repository.get_evidence_package(package_id)

    with pytest.raises(EvidencePackageIntegrityError):
        decode_evidence_package(
            stored.payload.replace(EVIDENCE_PACKAGE_SCHEMA_VERSION, 'evidence-package.v99', 1)
        )
    with pytest.raises(EvidencePackageIntegrityError):
        decode_evidence_package(
            '{"schema_version": "evidence-package.v1", "schema_version": "evidence-package.v1"}'
        )
    with pytest.raises(EvidencePackageIntegrityError):
        decode_evidence_package(stored.payload, expected_sha256='0' * 64)


@pytest.mark.asyncio
async def test_evidence_package_validation_rejects_scenario_task_and_evidence_drift(state):
    sample = await generate_sample(state)
    stored = state.repository.get_evidence_package_for_sample(sample.sample_id)
    assert stored is not None
    package = stored.package

    changed_snapshot = state.snapshot.model_copy(update={'data': {'area': 'changed-area'}})
    assert validate_evidence_package(
        package, sample=sample, task=state.task, snapshot=changed_snapshot
    )
    changed_task = state.task.model_copy(update={'graph_scope': 'other-graph'})
    assert validate_evidence_package(
        package, sample=sample, task=changed_task, snapshot=state.snapshot
    )
    tampered_sample = sample.model_copy(update={'evidence': sample.evidence[:1]})
    assert validate_evidence_package(
        package, sample=tampered_sample, task=state.task, snapshot=state.snapshot
    )
    tampered_metadata = sample.model_copy(
        update={
            'metadata': {
                **sample.metadata,
                EVIDENCE_PACKAGE_METADATA_VERSION_KEY: 'evidence-package.v99',
            }
        }
    )
    with pytest.raises(EvidencePackageError):
        read_evidence_package_reference(tampered_metadata)


@pytest.mark.asyncio
async def test_create_many_rolls_back_tampered_package_without_persisting_sample(state):
    original = await generate_sample(state)
    clone = original.model_copy(
        update={
            'sample_id': 'tampered-package-sample',
            'metadata': {
                key: value
                for key, value in original.metadata.items()
                if key
                not in {
                    EVIDENCE_PACKAGE_METADATA_VERSION_KEY,
                    EVIDENCE_PACKAGE_METADATA_ID_KEY,
                    EVIDENCE_PACKAGE_METADATA_SHA256_KEY,
                }
            },
        }
    )
    package = build_evidence_package(sample=clone, task=state.task, snapshot=state.snapshot)
    clone = attach_evidence_package(clone, package)
    bad = replace(package, sha256='0' * 64)
    with pytest.raises(EvidencePackageError):
        state.samples.create_many([clone], evidence_packages=[bad])

    assert state.samples.get(clone.sample_id) is None
    assert state.repository.get_evidence_package_for_sample(clone.sample_id) is None
    assert state.repository._connection.in_transaction is False

    tampered_clone = clone.model_copy(update={'evidence': original.evidence[:1]})
    with pytest.raises(EvidencePackageError):
        state.samples.create_many([tampered_clone], evidence_packages=[package])
    assert state.samples.get(clone.sample_id) is None
    assert state.repository.get_evidence_package_for_sample(clone.sample_id) is None


@pytest.mark.asyncio
async def test_sample_read_review_and_export_reject_tampered_sample_evidence(client, state):
    sample = await generate_sample(state)
    package = state.repository.get_evidence_package_for_sample(sample.sample_id)
    assert package is not None
    tampered = sample.model_copy(
        update={
            'evidence': sample.evidence[:1],
            'metadata': {
                **sample.metadata,
                EVIDENCE_PACKAGE_METADATA_SHA256_KEY: '0' * 64,
            },
        }
    )
    connection = state.repository._connection
    connection.execute(
        'UPDATE dataset_samples SET payload = ? WHERE sample_id = ?',
        (tampered.model_dump_json(), sample.sample_id),
    )
    connection.commit()

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    assert fetched.status_code == 403
    assert reviewed.status_code == 403
    assert _evidence_package_errors(tampered, state.repository)

    approved = tampered.model_copy(update={'status': DatasetStatus.APPROVED})
    state.samples.update_review(approved)
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_sample_read_review_and_export_reject_tampered_package_row(client, state):
    sample = await generate_sample(state)
    package_id = sample.metadata[EVIDENCE_PACKAGE_METADATA_ID_KEY]
    package = state.repository.get_evidence_package(package_id)
    assert package is not None
    tampered_payload = package.payload.replace('"include_think":true', '"include_think":false', 1)
    connection = state.repository._connection
    connection.execute('DROP TRIGGER immutable_evidence_packages_update')
    connection.execute(
        'UPDATE evidence_packages SET payload = ? WHERE package_id = ?',
        (tampered_payload, package_id),
    )
    connection.commit()

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    assert fetched.status_code == 403
    assert reviewed.status_code == 403

    approved = sample.model_copy(update={'status': DatasetStatus.APPROVED})
    state.samples.update_review(approved)
    preview = await preview_dataset_export(
        _export_request(state),
        state.samples,
        state.repository,
        state.documents,
        BusinessPrincipal(
            subject='reviewer-1',
            roles={BusinessRole.REVIEWER, BusinessRole.DATA_PREPARER},
            graph_scopes={'books-graph'},
            corpus_ids={'books'},
        ),
        state.graphiti,
    )
    assert preview.invalid_sample_count == 1
    assert preview.eligible_sample_count == 0
    assert preview.sample_issues
    assert any(
        'evidence package' in error for issue in preview.sample_issues for error in issue.errors
    )
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_sample_read_and_export_reject_missing_package_row(client, state):
    sample = await generate_sample(state)
    package_id = sample.metadata[EVIDENCE_PACKAGE_METADATA_ID_KEY]
    connection = state.repository._connection
    connection.execute('DROP TRIGGER immutable_evidence_packages_delete')
    connection.execute('DELETE FROM evidence_packages WHERE package_id = ?', (package_id,))
    connection.commit()

    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    assert fetched.status_code == 403

    approved = sample.model_copy(update={'status': DatasetStatus.APPROVED})
    state.samples.update_review(approved)
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


def _export_request(state: SimpleNamespace):
    return ExportRequest(format='alpaca', task_id=str(state.task.task_id))


@pytest.mark.asyncio
async def test_package_metadata_is_reproducible_and_flattened_in_export(state, client):
    sample = await generate_sample(state)
    approved = sample.model_copy(update={'status': DatasetStatus.APPROVED})
    state.samples.update_review(approved)
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 200
    record = json.loads(exported.content)
    metadata = record['metadata']
    assert metadata[EVIDENCE_PACKAGE_METADATA_VERSION_KEY] == EVIDENCE_PACKAGE_SCHEMA_VERSION
    assert (
        metadata[EVIDENCE_PACKAGE_METADATA_ID_KEY]
        == sample.metadata[EVIDENCE_PACKAGE_METADATA_ID_KEY]
    )
    assert (
        metadata[EVIDENCE_PACKAGE_METADATA_SHA256_KEY]
        == sample.metadata[EVIDENCE_PACKAGE_METADATA_SHA256_KEY]
    )


@pytest.mark.asyncio
async def test_marked_sample_missing_stage_sources_is_rejected(client, state):
    sample = await generate_sample(state)
    metadata = {
        key: value
        for key, value in sample.metadata.items()
        if key not in {'stage_sources', 'stage_sources_version'}
    }
    tampered = sample.model_copy(update={'metadata': metadata})
    connection = state.repository._connection
    connection.execute(
        'UPDATE dataset_samples SET payload = ? WHERE sample_id = ?',
        (tampered.model_dump_json(), sample.sample_id),
    )
    connection.commit()

    assert sample_evidence_package_errors(
        connection,
        sample=tampered,
        task=state.task,
        snapshot=state.snapshot,
    )
    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    assert fetched.status_code == 403
    assert reviewed.status_code == 403

    approved = tampered.model_copy(update={'status': DatasetStatus.APPROVED})
    state.samples.update_review(approved)
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_unmarked_sample_with_stored_package_is_rejected(client, state):
    sample = await generate_sample(state)
    metadata = {
        key: value
        for key, value in sample.metadata.items()
        if key not in EVIDENCE_PACKAGE_METADATA_KEYS
    }
    unmarked = sample.model_copy(update={'metadata': metadata})
    connection = state.repository._connection
    connection.execute(
        'UPDATE dataset_samples SET payload = ? WHERE sample_id = ?',
        (unmarked.model_dump_json(), sample.sample_id),
    )
    connection.commit()

    assert sample_evidence_package_errors(
        connection,
        sample=unmarked,
        task=state.task,
        snapshot=state.snapshot,
    ) == [EVIDENCE_PACKAGE_MISSING]
    fetched = await client.get(f'/api/v1/samples/{sample.sample_id}')
    reviewed = await client.patch(
        f'/api/v1/samples/{sample.sample_id}/review',
        json={'status': DatasetStatus.APPROVED.value},
    )
    assert fetched.status_code == 403
    assert reviewed.status_code == 403

    approved = unmarked.model_copy(update={'status': DatasetStatus.APPROVED})
    state.samples.update_review(approved)
    exported = await client.post('/api/v1/datasets/export', json={'format': 'alpaca'})
    assert exported.status_code == 422


@pytest.mark.asyncio
async def test_create_many_rejects_marked_sample_without_package_argument(state):
    original = await generate_sample(state)
    clone = original.model_copy(
        update={
            'sample_id': 'marked-without-package',
            'metadata': {
                key: value
                for key, value in original.metadata.items()
                if key not in EVIDENCE_PACKAGE_METADATA_KEYS
            },
        }
    )
    package = build_evidence_package(
        sample=clone,
        task=state.task,
        snapshot=state.snapshot,
    )
    clone = attach_evidence_package(clone, package)

    with pytest.raises(EvidencePackageError):
        state.samples.create_many([clone])

    assert state.samples.get(clone.sample_id) is None
    assert state.repository.get_evidence_package_for_sample(clone.sample_id) is None
    assert state.repository._connection.in_transaction is False


def test_create_many_rejects_missing_package_for_marked_sample_and_rolls_back(state):
    sample = approved_sample(str(state.task.task_id), snapshot=state.snapshot)
    metadata = {
        **sample.metadata,
        'include_think': True,
        'coverage_goals': ['关系识别'],
        'answer_template_version': 'answer-v1',
        'answer_template_sha256': sha256_text('answer-v1'),
        'think_template_version': 'think-v1',
        'think_template_sha256': sha256_text('think-v1'),
        'stage_sources_version': 'stage-sources.v1',
        'stage_sources': {'answer': {'prompt_version': 'answer-v1'}},
    }
    sample = sample.model_copy(
        update={
            'metadata': metadata,
            'provenance': sample.provenance.model_copy(
                update={
                    'graph_version': 'evidence-sha256:'
                    + evidence_digest(
                        [
                            reference
                            for reference in sample.evidence
                            if reference.kind != 'scenario_field'
                        ]
                    )
                }
            ),
        }
    )
    snapshot = build_evidence_package(
        sample=sample,
        task=state.task,
        snapshot=state.snapshot,
    )
    assert snapshot.package.schema_version == EVIDENCE_PACKAGE_SCHEMA_VERSION
    assert package_snapshot(snapshot.package) == snapshot
    sample = attach_evidence_package(sample, snapshot)
    other = sample.model_copy(update={'sample_id': 'other-sample'})
    with pytest.raises(EvidencePackageError):
        state.samples.create_many([sample, other], evidence_packages=[snapshot])
    assert state.samples.get(sample.sample_id) is None
    assert state.repository.get_evidence_package_for_sample(sample.sample_id) is None
