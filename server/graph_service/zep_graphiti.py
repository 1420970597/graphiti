from pathlib import Path
from typing import Annotated

from fastapi import Depends, HTTPException
from graphiti_core import Graphiti  # type: ignore
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.driver.driver import GraphDriver  # type: ignore
from graphiti_core.driver.neo4j_driver import Neo4jDriver  # type: ignore
from graphiti_core.edges import EntityEdge  # type: ignore
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.errors import EdgeNotFoundError, NodeNotFoundError
from graphiti_core.ingestion.config import ConcurrentIngestionConfig
from graphiti_core.ingestion.sqlite_state_store import SQLiteIngestionStateStore
from graphiti_core.llm_client import (  # type: ignore
    LLMConfig,
    LLMRuntime,
    LLMTransport,
)
from graphiti_core.llm_client.openai_base_client import DEFAULT_MODEL  # type: ignore
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.nodes import EntityNode  # type: ignore

from graph_service.business.embedding import FastEmbedder, OpenAICompatibleEmbedder
from graph_service.business.graph_resolution import record_business_graph_resolution
from graph_service.business.secret_provider import environment_secret_provider
from graph_service.config import ZepEnvDep
from graph_service.dto import FactResult


class ZepGraphiti(Graphiti):
    def __init__(
        self,
        graph_driver: GraphDriver,
        embedder: EmbedderClient,
        **kwargs,
    ):
        super().__init__(graph_driver=graph_driver, embedder=embedder, **kwargs)  # type: ignore

    async def save_entity_node(self, name: str, uuid: str, group_id: str, summary: str = ''):
        new_node = EntityNode(
            name=name,
            uuid=uuid,
            group_id=group_id,
            summary=summary,
        )
        return await self.nodes.entity.save(new_node)

    async def get_entity_edge(self, uuid: str, group_id: str):
        try:
            edge = await self.edges.entity.get_by_uuid(uuid, group_id)
            return edge
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_group(self, group_id: str):
        await self.edges.entity.delete_by_group_id(group_id)
        await self.nodes.entity.delete_by_group_id(group_id)
        await self.nodes.episode.delete_by_group_id(group_id)

    async def delete_entity_edge(self, uuid: str, group_id: str):
        try:
            edge = await self.edges.entity.get_by_uuid(uuid, group_id)
            await self.edges.entity.delete(edge)
        except EdgeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e

    async def delete_episodic_node(self, uuid: str, group_id: str):
        try:
            episode = await self.nodes.episode.get_by_uuid(uuid, group_id)
            await self.nodes.episode.delete(episode)
        except NodeNotFoundError as e:
            raise HTTPException(status_code=404, detail=e.message) from e


def _create_llm_runtime(
    settings: ZepEnvDep,
    *,
    disable_malformed_json_retries: bool = False,
) -> LLMRuntime:
    """Create an OpenAI-compatible chat-completions runtime from service settings."""
    llm_client = OpenAIGenericClient(
        config=LLMConfig(
            api_key=environment_secret_provider(settings).openai_api_key() or '',
            base_url=settings.openai_base_url,
            model=settings.model_name,
        ),
        structured_output_mode='json_object',
    )
    if disable_malformed_json_retries:
        # Document ingestion reports malformed model JSON as a deterministic failure.
        # Keep one model request per queue attempt instead of retrying malformed output
        # inside the client; transient and empty responses still use the client's
        # bounded retry.
        llm_client.retry_malformed_json = False
    return LLMRuntime(model=LLMTransport(llm_client).model(settings.model_name or DEFAULT_MODEL))


def _create_graphiti_client(
    settings: ZepEnvDep,
    *,
    disable_malformed_json_retries: bool = False,
) -> ZepGraphiti:
    """Create a ZepGraphiti client based on the configured database backend."""
    secrets = environment_secret_provider(settings)
    if settings.embedding_model_id:
        embedding_api_key = secrets.embedding_api_key()
        if not embedding_api_key or not settings.embedding_base_url:
            raise ValueError(
                'EMBEDDING_API_KEY and EMBEDDING_BASE_URL are required when '
                'EMBEDDING_MODEL_ID is set'
            )
        embedder: EmbedderClient = OpenAICompatibleEmbedder(
            model_name=settings.embedding_model_id,
            api_key=embedding_api_key,
            base_url=settings.embedding_base_url,
        )
    else:
        embedder = FastEmbedder(
            model_name=settings.graphiti_embedding_model,
            cache_dir=settings.graphiti_embedding_cache_path,
        )
    ingestion_state_path = _graph_ingestion_state_path(settings)
    if settings.db_backend == 'falkordb':
        from graphiti_core.driver.falkordb_driver import FalkorDriver

        driver = FalkorDriver(  # type: ignore
            host=settings.falkordb_host or 'localhost',  # type: ignore
            port=settings.falkordb_port or 6379,  # type: ignore
            database=settings.falkordb_database or 'default_db',  # type: ignore
        )
        return ZepGraphiti(
            graph_driver=driver,
            embedder=embedder,
            cross_encoder=OpenAIRerankerClient(
                config=LLMConfig(
                    api_key=secrets.openai_api_key() or '',
                    base_url=settings.openai_base_url,
                    model=settings.model_name,
                )
            ),
            llm_runtime=_create_llm_runtime(
                settings,
                disable_malformed_json_retries=disable_malformed_json_retries,
            ),
            concurrent_ingestion=ConcurrentIngestionConfig(
                window=settings.business_graph_ingestion_window,
                state_store=SQLiteIngestionStateStore(ingestion_state_path),
                before_commit_write=record_business_graph_resolution,
            ),
        )  # type: ignore
    else:
        # Validate Neo4j settings are present
        neo4j_password = secrets.neo4j_password()
        if not settings.neo4j_uri or not settings.neo4j_user or not neo4j_password:
            raise ValueError(
                'Neo4j configuration (neo4j_uri, neo4j_user, neo4j_password) is required '
                "when db_backend is 'neo4j'"
            )
        return ZepGraphiti(
            graph_driver=Neo4jDriver(
                uri=settings.neo4j_uri,
                user=settings.neo4j_user,
                password=neo4j_password,
            ),
            embedder=embedder,
            cross_encoder=OpenAIRerankerClient(
                config=LLMConfig(
                    api_key=secrets.openai_api_key() or '',
                    base_url=settings.openai_base_url,
                    model=settings.model_name,
                )
            ),
            llm_runtime=_create_llm_runtime(
                settings,
                disable_malformed_json_retries=disable_malformed_json_retries,
            ),
            concurrent_ingestion=ConcurrentIngestionConfig(
                window=settings.business_graph_ingestion_window,
                state_store=SQLiteIngestionStateStore(ingestion_state_path),
                before_commit_write=record_business_graph_resolution,
            ),
        )


def _graph_ingestion_state_path(settings: ZepEnvDep) -> str:
    configured_path = settings.business_graph_ingestion_state_path
    if configured_path is None or not configured_path.strip():
        if settings.business_database_path == ':memory:':
            raise ValueError(
                'BUSINESS_GRAPH_INGESTION_STATE_PATH is required when '
                'BUSINESS_DATABASE_PATH is :memory:'
            )
        database_path = Path(settings.business_database_path)
        state_path = database_path.with_name(f'{database_path.name}.graphiti-ingestion.sqlite3')
    else:
        state_path = Path(configured_path)

    if str(state_path) == ':memory:':
        raise ValueError('Graph ingestion state must use a persistent SQLite file')

    if settings.business_database_path != ':memory:':
        database_path = Path(settings.business_database_path)
        if state_path.resolve() == database_path.resolve():
            raise ValueError(
                'BUSINESS_GRAPH_INGESTION_STATE_PATH must be separate from BUSINESS_DATABASE_PATH'
            )

    state_path.parent.mkdir(parents=True, exist_ok=True)
    return str(state_path)


async def get_graphiti(settings: ZepEnvDep):
    client = _create_graphiti_client(settings)

    try:
        yield client
    finally:
        await client.close()


async def initialize_graphiti(settings: ZepEnvDep):
    client = _create_graphiti_client(settings)
    try:
        await client.build_indices_and_constraints()
    finally:
        await client.close()


def get_fact_result_from_edge(edge: EntityEdge):
    return FactResult(
        uuid=edge.uuid,
        name=edge.name,
        fact=edge.fact,
        valid_at=edge.valid_at,
        invalid_at=edge.invalid_at,
        created_at=edge.created_at,
        expired_at=edge.expired_at,
        source_node_uuid=edge.source_node_uuid,
        target_node_uuid=edge.target_node_uuid,
        episodes=edge.episodes or [],
    )


ZepGraphitiDep = Annotated[ZepGraphiti, Depends(get_graphiti)]
