from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest
from graphiti_core.ingestion.config import ConcurrentIngestionConfig
from graphiti_core.ingestion.sqlite_state_store import SQLiteIngestionStateStore
from graphiti_core.ingestion.state_store import CommitTurn, CommitWait

from graph_service import zep_graphiti
from graph_service.config import Settings


class FakeRuntime:
    client = object()

    def set_tracer(self, _tracer):
        return None


class FakeDriver:
    async def close(self):
        return None


def make_settings(tmp_path: Path) -> Settings:
    return Settings.model_construct(
        embedding_model_id='embed-model',
        embedding_api_key='test-key',
        embedding_base_url='https://embedding.example/v1',
        graphiti_embedding_model='unused',
        graphiti_embedding_cache_path=str(tmp_path),
        db_backend='neo4j',
        business_database_path=str(tmp_path / 'business.db'),
        business_graph_ingestion_state_path=None,
        business_graph_ingestion_window=3,
        neo4j_uri='bolt://neo4j.example:7687',
        neo4j_user='neo4j',
        neo4j_password='test-password',
        falkordb_host=None,
        falkordb_port=None,
        falkordb_database=None,
        openai_api_key='test-key',
        openai_base_url='https://llm.example/v1',
        model_name='test-model',
    )


def patch_graphiti_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    class CapturingGraphitiClient:
        def __init__(self, **kwargs):
            self.concurrent_ingestion = kwargs['concurrent_ingestion']

    monkeypatch.setattr(zep_graphiti, 'OpenAICompatibleEmbedder', lambda **_kwargs: object())
    monkeypatch.setattr(zep_graphiti, 'Neo4jDriver', lambda **_kwargs: FakeDriver())
    monkeypatch.setattr(zep_graphiti, 'OpenAIRerankerClient', lambda **_kwargs: object())
    monkeypatch.setattr(
        zep_graphiti, '_create_llm_runtime', lambda _settings, **_kwargs: FakeRuntime()
    )
    monkeypatch.setattr(zep_graphiti, 'ZepGraphiti', CapturingGraphitiClient)


@pytest.mark.asyncio
async def test_graphiti_clients_share_durable_scope_ordering_and_close_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_graphiti_dependencies(monkeypatch)
    settings = make_settings(tmp_path)

    first_client = zep_graphiti._create_graphiti_client(settings)
    second_client = zep_graphiti._create_graphiti_client(settings)

    first_config = first_client.concurrent_ingestion
    second_config = second_client.concurrent_ingestion
    assert isinstance(first_config, ConcurrentIngestionConfig)
    assert isinstance(second_config, ConcurrentIngestionConfig)
    assert first_config.window == second_config.window == 3
    first_store = first_config.get_state_store()
    second_store = second_config.get_state_store()
    assert isinstance(first_store, SQLiteIngestionStateStore)
    assert isinstance(second_store, SQLiteIngestionStateStore)
    assert first_store is not second_store
    assert Path(zep_graphiti._graph_ingestion_state_path(settings)).is_file()

    admission_results = await asyncio.gather(
        first_store.begin_admit('scope-a', 'unit-a1', ttl=60),
        second_store.begin_admit('scope-a', 'unit-a2', ttl=60),
    )
    admitted = [
        (store, admission)
        for store, admission in zip((first_store, second_store), admission_results, strict=True)
        if admission is not None
    ]
    assert len(admitted) == 1
    first_owner_store, first_admission = admitted[0]
    assert first_admission is not None
    assert first_admission.seq == 1
    await first_owner_store.end_admit('scope-a', first_admission.seq)

    second_admission = await second_store.begin_admit('scope-a', 'unit-a-next', ttl=60)
    assert second_admission is not None and second_admission.seq == 2
    await second_store.end_admit('scope-a', second_admission.seq)
    await second_store.save_change_set('scope-a', second_admission.seq, b'scope-a-unit-2')

    blocked_turn = await second_store.begin_commit('scope-a', second_admission.seq, ttl=60)
    assert isinstance(blocked_turn, CommitWait)

    other_scope_admission = await second_store.begin_admit('scope-b', 'unit-b1', ttl=60)
    assert other_scope_admission is not None and other_scope_admission.seq == 1
    await second_store.end_admit('scope-b', other_scope_admission.seq)
    await second_store.save_change_set('scope-b', other_scope_admission.seq, b'scope-b-unit-1')
    other_scope_turn = await second_store.begin_commit('scope-b', other_scope_admission.seq, ttl=60)
    assert isinstance(other_scope_turn, CommitTurn)

    await first_store.close()
    with pytest.raises(sqlite3.ProgrammingError):
        await first_store.begin_admit('scope-c', 'after-close', ttl=60)
    await second_store.close()

    reopened_store = SQLiteIngestionStateStore(zep_graphiti._graph_ingestion_state_path(settings))
    try:
        persisted_admission = await reopened_store.begin_admit('scope-a', 'unit-a3', ttl=60)
        assert persisted_admission is not None and persisted_admission.seq == 3
    finally:
        await reopened_store.close()


def test_graph_ingestion_state_path_requires_durable_separate_database(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    derived_path = str(tmp_path / 'business.db.graphiti-ingestion.sqlite3')
    assert zep_graphiti._graph_ingestion_state_path(settings) == derived_path
    settings.business_graph_ingestion_state_path = ''
    assert zep_graphiti._graph_ingestion_state_path(settings) == derived_path

    settings.business_database_path = ':memory:'
    with pytest.raises(ValueError, match='BUSINESS_GRAPH_INGESTION_STATE_PATH is required'):
        zep_graphiti._graph_ingestion_state_path(settings)

    settings.business_graph_ingestion_state_path = ':memory:'
    with pytest.raises(ValueError, match='persistent SQLite file'):
        zep_graphiti._graph_ingestion_state_path(settings)


def test_graph_ingestion_state_path_cannot_overlap_business_database(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    settings.business_graph_ingestion_state_path = settings.business_database_path

    with pytest.raises(ValueError, match='must be separate'):
        zep_graphiti._graph_ingestion_state_path(settings)
