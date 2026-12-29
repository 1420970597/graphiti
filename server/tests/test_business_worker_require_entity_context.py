"""Worker ingest jobs enable context-gated entity resolution for their graph client."""

from __future__ import annotations

from datetime import UTC, datetime
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from graphiti_core.graphiti_types import GraphitiClients

from graph_service.business import worker as worker_module
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.worker import BusinessJobWorker


class _DocumentStore:
    def get(self, document_id: str):
        if document_id != 'doc-1':
            return None
        return SimpleNamespace(document_id='doc-1', corpus_id='corpus-1', group_id='scope-1')


def _make_worker(tmp_path, monkeypatch, graph, inside_ingest):
    queue = SQLiteJobQueue(str(tmp_path / 'business.db'))
    job = queue.enqueue(
        'document_ingest',
        {
            'document_id': 'doc-1',
            'corpus_id': 'corpus-1',
            'graph_scope': 'scope-1',
            'allow_unresolved_pages': False,
            'base_url': 'https://llm.example/v1',
            'model_id': 'test-model',
        },
        max_attempts=1,
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )
    claimed = queue.claim_next('worker-test', lease_seconds=60)
    assert claimed is not None and claimed.job_id == job.job_id
    worker = BusinessJobWorker(
        queue=queue,
        business_repository=None,  # type: ignore[arg-type]
        document_store=_DocumentStore(),  # type: ignore[arg-type]
        settings=SimpleNamespace(
            openai_api_key='test-key',
            openai_base_url='https://llm.example/v1',
            model_name='test-model',
            business_worker_concurrency=1,
        ),
        worker_id='worker-test',
    )
    monkeypatch.setattr(
        worker_module, '_create_graphiti_client', lambda _settings, **_kwargs: graph
    )

    async def ingest_document_work(document_id, document_store, graphiti, **kwargs):
        assert document_id == 'doc-1'
        assert graphiti is graph
        inside_ingest.append(graphiti)
        return SimpleNamespace(model_dump=lambda **_: {'document_id': document_id})

    monkeypatch.setattr(worker_module, 'ingest_document_work', ingest_document_work)
    return queue, worker, claimed


@pytest.mark.asyncio
async def test_worker_ingest_enables_require_entity_context_for_job_client(tmp_path, monkeypatch):
    clients = GraphitiClients.model_construct(require_entity_context=False)
    graph = SimpleNamespace(clients=clients, close=AsyncMock())
    inside_ingest = []
    queue, worker, claimed = _make_worker(tmp_path, monkeypatch, graph, inside_ingest)
    try:
        result = await worker._ingest(
            claimed,
            Event(),
            worker_module._JobProgressWatch(worker_module.DEFAULT_JOB_TIME_LIMIT),
        )

        assert result == {'document_id': 'doc-1'}
        assert inside_ingest == [graph]
        assert clients.require_entity_context is True
        graph.close.assert_awaited_once()
    finally:
        queue.close()


@pytest.mark.asyncio
async def test_worker_ingest_accepts_client_double_without_clients_attribute(tmp_path, monkeypatch):
    class GraphWithoutClients:
        def __init__(self):
            self.close = AsyncMock()

    graph = GraphWithoutClients()
    inside_ingest = []
    queue, worker, claimed = _make_worker(tmp_path, monkeypatch, graph, inside_ingest)
    try:
        result = await worker._ingest(
            claimed,
            Event(),
            worker_module._JobProgressWatch(worker_module.DEFAULT_JOB_TIME_LIMIT),
        )

        assert result == {'document_id': 'doc-1'}
        assert inside_ingest == [graph]
        graph.close.assert_awaited_once()
    finally:
        queue.close()
