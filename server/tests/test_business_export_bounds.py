from __future__ import annotations

import gc
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier
from typing import Any

import pytest
from business_core.datasets import (
    MAX_SAMPLE_TEXT_CHARS,
    MAX_STORED_SAMPLE_PAYLOAD_BYTES,
    DatasetStatus,
    DatasetValidationError,
    SftAlpacaExporter,
)
from business_core.documents import CHUNKING_STRATEGY_VERSION
from fastapi import HTTPException
from test_business_export_integrity import (
    export_request,
    export_state,
    formal_export,
    preview,
)
from test_business_generation_api import (
    FILE_HASH,
    FakeDocumentStore,
    approved_sample,
    save_supported_reviews_for_sample,
)

import graph_service.business.exports as exports_module
import graph_service.business.generation_router as generation_router
from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportQuotaExceededError,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.generation import (
    DatasetSamplePayloadTooLarge,
    DatasetSampleRepository,
    ExportRequest,
)
from graph_service.business.generation_router import (
    ExportArtifactTooLarge,
    _serialize_export_samples_bounded,
)
from graph_service.business.models import utc_now
from graph_service.business.repository import BusinessRepository

__all__ = ['export_state']


@pytest.fixture(autouse=True)
def configured_code_version(monkeypatch):
    monkeypatch.setenv('BUSINESS_CODE_VERSION', 'test-code-version')
    monkeypatch.delenv('VCS_REF', raising=False)


def persist_distinct_sample(state, index: int):
    sample = approved_sample(str(state.task.task_id), snapshot=state.snapshot).model_copy(
        update={
            'question': f'模拟问题 {index}？',
            'answer': f'模拟训练答案 {index}。',
        }
    )
    save_supported_reviews_for_sample(state.repository, sample)
    state.samples.create_many([sample])
    return sample


def _manifest_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        'actor': 'exporter-a',
        'format': 'alpaca',
        'schema_version': 'alpaca.single-turn.v3',
        'sample_ids': ['sample-1'],
        'filters': {'status': 'approved'},
        'graph_scopes': {'graph-a'},
        'corpus_ids': {'corpus-a'},
        'source_document_ids': {'document-a'},
        'source_document_versions': [],
        'scenario_snapshot_versions': {'scenario-a:1'},
        'scenario_snapshot_hashes': [],
        'template_versions': {'template-a:1'},
        'code_version': 'test-version',
        'validation': {'passed': True},
        'file_name': 'dataset.jsonl',
        'media_type': 'application/x-ndjson',
        'content': b'{"instruction":"question","output":"answer"}\n',
    }
    kwargs.update(overrides)
    return kwargs


def _manifest(**overrides: Any):
    kwargs = _manifest_kwargs(**overrides)
    return new_export_manifest(**kwargs), kwargs['content']


def test_bounded_jsonl_writer_matches_established_writer_and_enforces_exact_limit(
    export_state,
):
    samples = [
        approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot).model_copy(
            update={'question': f'问题 {index}？', 'answer': f'答案 {index}。'}
        )
        for index in range(2)
    ]
    request = export_request(export_state)
    expected = SftAlpacaExporter.to_jsonl(samples).encode('utf-8')

    assert _serialize_export_samples_bounded(samples, request) == expected
    assert _serialize_export_samples_bounded(samples, request, max_bytes=len(expected)) == expected
    with pytest.raises(ExportArtifactTooLarge, match='exceeds the allowed size'):
        _serialize_export_samples_bounded(samples, request, max_bytes=len(expected) - 1)


@pytest.mark.asyncio
async def test_filterless_export_selection_is_bounded(export_state, monkeypatch):
    for index in range(3):
        persist_distinct_sample(export_state, index)
    monkeypatch.setattr(
        'graph_service.business.generation_router.MAX_EXPORT_SAMPLES',
        2,
    )
    request = ExportRequest(format='alpaca')

    result = await preview(export_state, request)

    assert result.selection_truncated is True
    assert result.matching_approved_sample_count == 2
    assert any('truncated at the export sample limit' in warning for warning in result.warnings)

    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)

    assert error.value.status_code == 413
    assert 'sample count' in str(error.value.detail)
    assert export_state.exports.list() == []


@pytest.mark.asyncio
async def test_export_artifact_bytes_are_bounded_before_persistence(export_state, monkeypatch):
    sample = persist_distinct_sample(export_state, 0)
    request = export_request(export_state)
    content = _serialize_export_samples_bounded([sample], request)

    monkeypatch.setattr(
        'graph_service.business.generation_router.MAX_EXPORT_ARTIFACT_BYTES',
        len(content) - 1,
    )
    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, request)
    assert error.value.status_code == 413
    assert 'allowed size' in str(error.value.detail)
    assert export_state.exports.list() == []

    monkeypatch.setattr(
        'graph_service.business.generation_router.MAX_EXPORT_ARTIFACT_BYTES',
        len(content),
    )
    response = await formal_export(export_state, request)
    assert response.status_code == 200
    assert response.body == content
    assert len(export_state.exports.list()) == 1


@pytest.mark.asyncio
async def test_preview_reports_bounded_explicit_estimate(export_state, monkeypatch):
    sample = persist_distinct_sample(export_state, 0)
    request = export_request(export_state)

    result = await preview(export_state, request)

    content = _serialize_export_samples_bounded([sample], request)
    assert result.artifact_estimate_kind == 'jsonl_exact'
    assert result.estimated_artifact_bytes == len(content)
    assert result.artifact_estimate_exceeds_limit is False
    assert result.artifact_estimate_semantics
    assert result.sample_limit > 0
    assert result.artifact_byte_limit > 0

    monkeypatch.setattr(
        'graph_service.business.generation_router.MAX_EXPORT_ARTIFACT_BYTES',
        len(content) - 1,
    )
    capped = await preview(export_state, request)
    assert capped.artifact_estimate_exceeds_limit is True
    assert capped.estimated_artifact_bytes == len(content) - 1
    assert any('estimated artifact exceeds' in warning for warning in capped.warnings)


@pytest.mark.asyncio
async def test_preview_labels_container_estimate_as_approximation(export_state):
    persist_distinct_sample(export_state, 0)
    request = ExportRequest(format='llamafactory_sft', task_id=str(export_state.task.task_id))

    result = await preview(export_state, request)

    assert result.artifact_estimate_kind == 'container_approximation'
    assert result.estimated_artifact_bytes > 0


def test_export_repository_rejects_oversized_artifacts_and_selections(monkeypatch):
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    manifest, content = _manifest()

    with monkeypatch.context() as patch:
        patch.setattr(exports_module, 'MAX_EXPORT_ARTIFACT_BYTES', len(content) - 1)
        with pytest.raises(ValueError, match='artifact size'):
            exports.create(manifest, content)

    with monkeypatch.context() as patch:
        patch.setattr(exports_module, 'MAX_EXPORT_SAMPLES', 0)
        with pytest.raises(ValueError, match='sample count'):
            exports.create(manifest, content)

    assert exports.list() == []
    repository.close()


def test_export_quota_counts_active_exports_and_free_retries(monkeypatch):
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)
    first, content = _manifest()

    stored = exports.create(first, content)
    retry, retry_content = _manifest()
    assert exports.create(retry, retry_content).export_id == stored.export_id

    second, second_content = _manifest(sample_ids=['sample-2'])
    with pytest.raises(DatasetExportQuotaExceededError, match='active exports'):
        exports.create(second, second_content)

    assert len(exports.list()) == 1
    repository.close()


def test_export_quota_bounds_retained_bytes(monkeypatch):
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    first, content = _manifest()
    monkeypatch.setattr(exports_module, 'MAX_RETAINED_EXPORT_BYTES_PER_ACTOR', len(content) + 1)

    exports.create(first, content)
    second, second_content = _manifest(sample_ids=['sample-2'])
    with pytest.raises(DatasetExportQuotaExceededError, match='retained bytes'):
        exports.create(second, second_content)

    repository.close()


def test_export_quota_releases_revoked_exports(monkeypatch):
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)
    first, content = _manifest()
    stored = exports.create(first, content)
    exports.revoke(stored.export_id, actor='exporter-a', reason='synthetic revoke')

    second, second_content = _manifest(sample_ids=['sample-2'])
    assert exports.create(second, second_content).sample_ids == ['sample-2']

    repository.close()


def test_export_quota_releases_expired_exports(monkeypatch):
    repository = BusinessRepository(':memory:')
    exports = DatasetExportRepository(repository)
    monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)
    first, content = _manifest()
    stored = exports.create(first, content)
    expired = stored.model_copy(update={'expires_at': utc_now() - timedelta(seconds=1)})
    repository._connection.execute(
        'UPDATE dataset_exports SET payload = ? WHERE export_id = ?',
        (expired.model_dump_json(), str(stored.export_id)),
    )
    repository._connection.commit()

    second, second_content = _manifest(sample_ids=['sample-2'])
    assert exports.create(second, second_content).sample_ids == ['sample-2']

    repository.close()


def test_export_quota_admits_atomically_across_concurrent_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)
    database_path = str(tmp_path / 'exports.db')
    repositories = [BusinessRepository(database_path), BusinessRepository(database_path)]
    exporters = [DatasetExportRepository(repository) for repository in repositories]
    requests = [
        _manifest(actor='shared-account', sample_ids=['sample-1']),
        _manifest(actor='shared-account', sample_ids=['sample-2']),
    ]
    barrier = Barrier(2)

    def create(export_repository, request):
        manifest, content = request
        barrier.wait()
        try:
            stored = export_repository.create(manifest, content)
        except DatasetExportQuotaExceededError as error:
            return ('quota', str(error))
        return ('created', str(stored.export_id))

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(create, exporters, requests))

    outcomes = sorted(kind for kind, _ in results)
    assert outcomes == ['created', 'quota']
    assert len(exporters[0].list()) == 1
    for repository in repositories:
        repository.close()


@pytest.mark.asyncio
async def test_export_quota_maps_to_429(export_state, monkeypatch):
    monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)
    filler, filler_content = _manifest(
        actor=export_state.principal.subject, sample_ids=['quota-filler']
    )
    export_state.exports.create(filler, filler_content)
    persist_distinct_sample(export_state, 0)

    with pytest.raises(HTTPException) as error:
        await formal_export(export_state, export_request(export_state))

    assert error.value.status_code == 429
    assert 'quota exceeded' in str(error.value.detail)


@pytest.mark.asyncio
async def test_preview_container_estimate_stays_advisory_when_over_limit(export_state, monkeypatch):
    persist_distinct_sample(export_state, 0)
    request = ExportRequest(format='llamafactory_sft', task_id=str(export_state.task.task_id))
    monkeypatch.setattr('graph_service.business.generation_router.MAX_EXPORT_ARTIFACT_BYTES', 1)

    result = await preview(export_state, request)

    assert result.artifact_estimate_kind == 'container_approximation'
    assert result.artifact_estimate_exceeds_limit is True
    assert result.estimated_artifact_bytes == 1
    assert any('estimated artifact exceeds' in warning for warning in result.warnings)


@pytest.mark.asyncio
async def test_export_selection_pages_stable_across_tiny_batches(export_state, monkeypatch):
    for index in range(5):
        persist_distinct_sample(export_state, index)
    monkeypatch.setattr('graph_service.business.generation_router.EXPORT_SELECTION_BATCH_SIZE', 2)
    monkeypatch.setattr(
        'graph_service.business.generation_router.EXPORT_HYDRATION_BATCH_BYTES',
        8 * 1024 * 1024,
    )

    result = await preview(export_state, ExportRequest(format='alpaca'))

    assert result.matching_approved_sample_count == 5
    assert result.selection_truncated is False
    assert result.eligible_sample_count == 5


def test_export_selection_keyset_is_stable_when_approvals_change(tmp_path, export_state):
    database_path = str(tmp_path / 'samples.db')
    repositories = [BusinessRepository(database_path), BusinessRepository(database_path)]
    for repository in repositories:
        repository._connection.execute('PRAGMA journal_mode=WAL')
    reader = DatasetSampleRepository(repositories[0])
    writer = DatasetSampleRepository(repositories[1])
    samples = [
        approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot).model_copy(
            update={
                'sample_id': f'sample-{index}',
                'question': f'模拟问题 {index}？',
                'answer': f'模拟答案 {index}。',
            }
        )
        for index in range(6)
    ]
    reader.create_many(samples)

    iterator = reader.iter_list(
        status=DatasetStatus.APPROVED, batch_rows=2, batch_bytes=8 * 1024 * 1024
    )
    seen = [next(iterator)[0].sample_id for _ in range(2)]

    writer.update_review(
        samples[0].model_copy(update={'status': DatasetStatus.REJECTED}),
        expected_status=DatasetStatus.APPROVED,
    )
    writer.update_review(
        samples[3].model_copy(update={'status': DatasetStatus.REJECTED}),
        expected_status=DatasetStatus.APPROVED,
    )
    reader.create_many([samples[0].model_copy(update={'sample_id': 'sample-new'})])

    seen.extend(sample.sample_id for sample, _ in iterator)
    assert seen == ['sample-0', 'sample-1', 'sample-2', 'sample-4', 'sample-5', 'sample-new']
    assert len(seen) == len(set(seen))
    for repository in repositories:
        repository.close()


@pytest.mark.asyncio
async def test_export_selection_bounds_payload_and_working_set(export_state, monkeypatch):
    sample = persist_distinct_sample(export_state, 0)
    request = export_request(export_state)

    with monkeypatch.context() as patch:
        patch.setattr('graph_service.business.generation.MAX_STORED_SAMPLE_PAYLOAD_BYTES', 1)
        with pytest.raises(HTTPException) as error:
            await preview(export_state, request)
    assert error.value.status_code == 413
    assert 'working set' in str(error.value.detail)
    assert sample.sample_id not in str(error.value.detail)

    with monkeypatch.context() as patch:
        patch.setattr('graph_service.business.generation_router.MAX_EXPORT_SELECTION_BYTES', 1)
        with pytest.raises(HTTPException) as error:
            await preview(export_state, request)
    assert error.value.status_code == 413
    assert 'narrow the export filters' in str(error.value.detail)
    assert sample.sample_id not in str(error.value.detail)

    legacy_oversized = sample.model_copy(
        update={
            'sample_id': 'sample-legacy-oversized',
            'question': 'q' * (MAX_SAMPLE_TEXT_CHARS + 1),
        }
    )
    export_state.samples.create_many([legacy_oversized])
    with pytest.raises(HTTPException) as error:
        await preview(export_state, request)
    assert error.value.status_code == 413
    assert 'working set' in str(error.value.detail)
    assert legacy_oversized.sample_id not in str(error.value.detail)


def test_sample_repository_rejects_oversized_stored_payload(export_state, monkeypatch):
    sample = persist_distinct_sample(export_state, 0)
    monkeypatch.setattr('graph_service.business.generation.MAX_STORED_SAMPLE_PAYLOAD_BYTES', 1)

    with pytest.raises(DatasetValidationError, match='stored payload size'):
        export_state.samples.create_many([sample.model_copy(update={'sample_id': 'sample-second'})])


@pytest.mark.asyncio
async def test_grpo_export_is_bounded_before_materialization(export_state, monkeypatch):
    sample = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot, with_grpo=True
    )
    save_supported_reviews_for_sample(export_state.repository, sample)
    export_state.samples.create_many([sample])
    request = ExportRequest(format='grpo', task_id=str(export_state.task.task_id))

    with monkeypatch.context() as patch:
        patch.setattr('business_core.datasets.GRPO_MAX_RENDERED_BYTES', 1)
        with pytest.raises(HTTPException) as error:
            await formal_export(export_state, request)
    assert error.value.status_code == 413
    assert 'working set' in str(error.value.detail)
    assert export_state.exports.list() == []

    with monkeypatch.context() as patch:
        patch.setattr('graph_service.business.generation_router.MAX_EXPORT_ARTIFACT_BYTES', 1)
        with pytest.raises(HTTPException) as error:
            await formal_export(export_state, request)
    assert error.value.status_code == 413
    assert export_state.exports.list() == []

    response = await formal_export(export_state, request)
    assert response.status_code == 200
    assert response.body[:4] == b'PAR1'
    assert len(export_state.exports.list()) == 1


class _RecordingCursor:
    """Cursor wrapper that records payloads returned to Python."""

    def __init__(self, cursor: Any, records: list[int]) -> None:
        self._cursor = cursor
        self._records = records

    def fetchone(self) -> Any:
        row = self._cursor.fetchone()
        # sqlite3.Row membership tests values, so the column names are checked
        # explicitly instead of using ``'payload' in row``.
        if row is not None and 'payload' in row.keys():  # noqa: SIM118
            self._records.append(len(row['payload']))
        return row

    def fetchall(self) -> list[Any]:
        rows = self._cursor.fetchall()
        for row in rows:
            if 'payload' in row.keys():  # noqa: SIM118
                self._records.append(len(row['payload']))
        return rows

    def close(self) -> None:
        self._cursor.close()


class _RecordingConnection:
    """Connection wrapper that groups returned payload lengths by statement."""

    def __init__(self, connection: Any) -> None:
        self._connection = connection
        self.payload_statements: list[list[int]] = []

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> _RecordingCursor:
        records: list[int] = []
        self.payload_statements.append(records)
        return _RecordingCursor(self._connection.execute(statement, parameters), records)


def _insert_stored_sample(
    repository: BusinessRepository,
    sample: Any,
    *,
    created_at: str = '9999-12-31T23:59:59+00:00',
) -> None:
    payload = sample.model_dump_json()
    repository._connection.execute(
        'INSERT INTO dataset_samples VALUES (?, ?, ?, ?, ?, ?)',
        (sample.sample_id, sample.task_id, sample.status.value, payload, created_at, created_at),
    )
    repository._connection.commit()


def test_iter_list_never_buffers_more_than_the_exact_batch_budget(export_state, monkeypatch):
    samples = [
        approved_sample(str(export_state.task.task_id), snapshot=export_state.snapshot).model_copy(
            update={
                'sample_id': f'sample-{index}',
                'question': 'q' * length,
                'answer': 'answer',
            }
        )
        for index, length in enumerate((10, 100, 100_000))
    ]
    for sample in samples:
        save_supported_reviews_for_sample(export_state.repository, sample)
        export_state.samples.create_many([sample])
    batch_bytes = max(len(sample.model_dump_json().encode('utf-8')) for sample in samples)
    monkeypatch.setattr(
        'graph_service.business.generation.MAX_STORED_SAMPLE_PAYLOAD_BYTES', batch_bytes
    )
    reader = export_state.samples
    recorder = _RecordingConnection(reader.connection)
    reader.connection = recorder
    try:
        yielded = [
            sample.sample_id
            for sample, _ in reader.iter_list(
                status=DatasetStatus.APPROVED,
                batch_rows=10,
                batch_bytes=batch_bytes,
            )
        ]
    finally:
        reader.connection = recorder._connection

    assert yielded == [sample.sample_id for sample in samples]
    payload_statements = [records for records in recorder.payload_statements if records]
    assert payload_statements
    assert all(sum(records) <= batch_bytes for records in payload_statements)


def test_iter_list_rejects_oversized_payload_before_returning_it(export_state):
    persist_distinct_sample(export_state, 0)
    oversized = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(
        update={
            'sample_id': 'sample-legacy-oversized',
            'question': 'q' * (MAX_STORED_SAMPLE_PAYLOAD_BYTES + 1024),
        }
    )
    _insert_stored_sample(export_state.repository, oversized)

    reader = export_state.samples
    recorder = _RecordingConnection(reader.connection)
    reader.connection = recorder
    try:
        with pytest.raises(DatasetSamplePayloadTooLarge):
            list(
                reader.iter_list(
                    status=DatasetStatus.APPROVED,
                    batch_rows=10,
                    batch_bytes=MAX_STORED_SAMPLE_PAYLOAD_BYTES,
                )
            )
    finally:
        reader.connection = recorder._connection

    returned_payloads = [size for records in recorder.payload_statements for size in records]
    assert max(returned_payloads, default=0) <= MAX_STORED_SAMPLE_PAYLOAD_BYTES


@pytest.mark.parametrize('oversized', [False, True])
def test_iter_list_hydration_rechecks_size_after_a_sample_changes(
    export_state, monkeypatch, oversized
):
    first = persist_distinct_sample(export_state, 0)
    second = persist_distinct_sample(export_state, 1)
    first = first.model_copy(update={'answer': 'x' * 23_000})
    export_state.samples.update_review(first)
    reader = export_state.samples
    cap = 32_000 if oversized else 64_000
    monkeypatch.setattr('graph_service.business.generation.MAX_STORED_SAMPLE_PAYLOAD_BYTES', cap)
    recorder = _RecordingConnection(reader.connection)
    reader.connection = recorder
    batch_bytes = 128_000 if oversized else 64_000
    iterator = reader.iter_list(
        status=DatasetStatus.APPROVED, batch_rows=10, batch_bytes=batch_bytes
    )
    try:
        assert next(iterator)[0].sample_id == first.sample_id
        length = 33_000 if oversized else 44_000
        updated = second.model_copy(update={'answer': 'y' * length})
        recorder._connection.execute(
            'UPDATE dataset_samples SET payload = ? WHERE sample_id = ?',
            (updated.model_dump_json(), second.sample_id),
        )
        recorder._connection.commit()

        if oversized:
            with pytest.raises(DatasetSamplePayloadTooLarge):
                next(iterator)
            assert max(size for query in recorder.payload_statements for size in query) <= cap
        else:
            assert [sample for sample, _ in iterator] == [updated]
    finally:
        iterator.close()
        reader.connection = recorder._connection


def test_legacy_oversized_sample_stays_readable_and_reviewable(export_state):
    sample = persist_distinct_sample(export_state, 0)
    legacy = sample.model_copy(
        update={
            'sample_id': 'sample-legacy-text',
            'question': 'q' * (MAX_SAMPLE_TEXT_CHARS + 1),
        }
    )
    export_state.samples.create_many([legacy])

    assert export_state.samples.get(legacy.sample_id) == legacy
    assert [item.sample_id for item in export_state.samples.list(task_id=legacy.task_id)] == [
        sample.sample_id,
        legacy.sample_id,
    ]
    stored, updated_at = export_state.samples.get_with_updated_at(legacy.sample_id)
    assert stored == legacy
    assert updated_at

    rejected = legacy.model_copy(update={'status': DatasetStatus.REJECTED})
    assert export_state.samples.update_review(rejected) == rejected
    assert export_state.samples.get(legacy.sample_id).status is DatasetStatus.REJECTED


def test_legacy_payload_over_stored_cap_keeps_reads_and_status_changes(export_state):
    oversized = approved_sample(
        str(export_state.task.task_id), snapshot=export_state.snapshot
    ).model_copy(
        update={
            'sample_id': 'sample-legacy-big',
            'question': 'q' * (MAX_STORED_SAMPLE_PAYLOAD_BYTES + 1024),
        }
    )
    assert len(oversized.model_dump_json().encode('utf-8')) > MAX_STORED_SAMPLE_PAYLOAD_BYTES
    _insert_stored_sample(export_state.repository, oversized)

    assert export_state.samples.get(oversized.sample_id) == oversized
    assert [item.sample_id for item in export_state.samples.list()] == [oversized.sample_id]
    stored, updated_at = export_state.samples.get_with_updated_at(oversized.sample_id)
    assert stored == oversized
    assert updated_at

    rejected = oversized.model_copy(update={'status': DatasetStatus.REJECTED})
    export_state.samples.update_review(rejected)
    assert export_state.samples.get(oversized.sample_id).status is DatasetStatus.REJECTED

    with pytest.raises(DatasetValidationError, match='stored payload size'):
        export_state.samples.update_review(
            rejected.model_copy(update={'question': rejected.question + 'grown'})
        )


class _WeakDocument:
    """Attribute-forwarding document wrapper that supports weak references."""

    def __init__(self, document: Any) -> None:
        object.__setattr__(self, '_document', document)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, '_document'), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, '_document'), name, value)


class _TrackingDocumentStore(FakeDocumentStore):
    def __init__(self) -> None:
        self.references: list[weakref.ref[_WeakDocument]] = []

    def live_documents(self) -> int:
        gc.collect()
        return sum(1 for reference in self.references if reference() is not None)

    def get(self, document_id: str) -> Any:
        document = super().get(document_id)
        if document is None:
            return None
        tracked = _WeakDocument(document)
        self.references.append(weakref.ref(tracked))
        return tracked


@pytest.mark.asyncio
async def test_formal_export_builds_manifest_without_retaining_documents(export_state, monkeypatch):
    persist_distinct_sample(export_state, 0)
    documents = _TrackingDocumentStore()
    live_at_manifest: list[int] = []
    original_new_manifest = generation_router.new_export_manifest

    def recording_new_manifest(**kwargs: Any) -> Any:
        live_at_manifest.append(documents.live_documents())
        return original_new_manifest(**kwargs)

    monkeypatch.setattr(generation_router, 'new_export_manifest', recording_new_manifest)

    response = await formal_export(export_state, export_request(export_state), documents=documents)

    assert response.status_code == 200
    assert live_at_manifest == [0]
    manifest = export_state.exports.list()[0]
    assert manifest.source_document_versions == [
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


def _tombstone_export(repository, exports, *, sample_ids=('sample-tomb')):
    """Archive one expired export through retention so its row becomes a tombstone."""

    from pathlib import Path

    from graph_service.business.retention import BusinessRetention

    now = utc_now()
    manifest, content = _manifest(actor='exporter-a', sample_ids=list(sample_ids))
    expired = manifest.model_copy(update={'expires_at': now - timedelta(seconds=1)})
    stored = exports.create(expired, content)
    exports.purge_expired(now=now)
    repository._connection.execute(
        'UPDATE dataset_exports SET archived_at = ? WHERE export_id = ?',
        ((now - timedelta(days=400)).isoformat(), str(stored.export_id)),
    )
    repository._connection.commit()
    retention = BusinessRetention(
        repository, archive_dir=Path(repository.database_path).parent / 'archive'
    )
    result = retention.run(now=now, kinds=('export_manifests',)).results['export_manifests']
    assert result.archived == 1
    assert exports.get(stored.export_id) is None
    return manifest, content


def test_tombstoned_replacement_is_quota_checked_before_insert(tmp_path, monkeypatch):
    repository = BusinessRepository(str(tmp_path / 'exports-tombstone-quota.db'))
    try:
        exports = DatasetExportRepository(repository)
        manifest, content = _tombstone_export(repository, exports)
        monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)
        active, active_content = _manifest(sample_ids=['sample-active'])
        exports.create(active, active_content)

        with pytest.raises(DatasetExportQuotaExceededError, match='active exports'):
            exports.create(manifest, content)

        assert repository._connection.in_transaction is False
        assert exports.list()[0].sample_ids == ['sample-active']
    finally:
        repository.close()


def test_archived_replay_is_quota_checked_before_insert(tmp_path, monkeypatch):
    repository = BusinessRepository(str(tmp_path / 'exports-archived-quota.db'))
    try:
        exports = DatasetExportRepository(repository)
        now = utc_now()
        manifest, content = _manifest(actor='exporter-a', sample_ids=['sample-archived'])
        exports.create(manifest.model_copy(update={'expires_at': now}), content)
        exports.purge_expired(now=now + timedelta(seconds=1))
        monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)
        active, active_content = _manifest(actor='exporter-a', sample_ids=['sample-active'])
        exports.create(active, active_content)

        with pytest.raises(DatasetExportQuotaExceededError, match='active exports'):
            exports.create(manifest, content)

        assert repository._connection.in_transaction is False
        active_rows = repository._connection.execute(
            'SELECT payload FROM dataset_exports WHERE archived_at IS NULL'
        ).fetchall()
        assert [
            DatasetExportManifest.model_validate_json(row['payload']).sample_ids
            for row in active_rows
        ] == [['sample-active']]
    finally:
        repository.close()


def test_tombstoned_repeats_return_the_live_equivalent_without_charging(tmp_path, monkeypatch):
    repository = BusinessRepository(str(tmp_path / 'exports-tombstone-repeat.db'))
    try:
        exports = DatasetExportRepository(repository)
        manifest, content = _tombstone_export(repository, exports)
        monkeypatch.setattr(exports_module, 'MAX_ACTIVE_EXPORTS_PER_ACTOR', 1)

        first = exports.create(manifest, content)
        audits_after_first = repository._connection.execute(
            'SELECT COUNT(*) FROM audit_events'
        ).fetchone()[0]
        second = exports.create(manifest, content)

        assert second.export_id == first.export_id
        assert (
            repository._connection.execute(
                'SELECT COUNT(*) FROM dataset_exports WHERE archived_at IS NULL'
            ).fetchone()[0]
            == 1
        )
        assert (
            repository._connection.execute('SELECT COUNT(*) FROM audit_events').fetchone()[0]
            == audits_after_first
        )
    finally:
        repository.close()
