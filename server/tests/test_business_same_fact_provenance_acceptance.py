"""Repeatable same-fact provenance acceptance across two source documents.

This acceptance drives the normal business ingest and search contracts on a real
Graphiti graph (Neo4j) with a deterministic stand-in for the extraction model and
the embedding model, so it makes no external model call:

- two neutral synthetic documents in one graph scope, each registered in its own
  corpus, are ingested chunk by chunk through ``ingest_document_chunk``;
- the same verifiable fact in both documents coalesces into one entity edge that
  keeps both episode references;
- the business graph search resolves each original document, locator, fragment
  and episode for a fully authorized reader;
- a reader authorized for only one corpus sees its own relation, does not see the
  shared fact that also depends on the other corpus, and learns only an opaque
  count of inaccessible sources;
- replaying the ingestion keeps edge counts, UUIDs, provenance and search
  fingerprints unchanged.

The module is gated on a reachable Neo4j (``NEO4J_URI``/``NEO4J_USER``/
``NEO4J_PASSWORD``) and is marked ``integration``, so the default container test
job skips it and it runs when a disposable database is provided.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
from collections.abc import AsyncIterator, Iterable
from typing import Any
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
import pytest_asyncio
from business_core.documents import DocumentChunk, PageContent, SourceLocator
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.driver.driver import GraphDriver
from graphiti_core.driver.neo4j_driver import Neo4jDriver
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client import LLMModel, LLMRuntime, LLMTransport
from graphiti_core.utils.maintenance.graph_data_operations import clear_data

from graph_service.business.auth import BusinessPrincipal, BusinessRole
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.graph_ingestion import ingest_document_chunk
from graph_service.business.graph_router import _search_verified_relations
from graph_service.business.repository import BusinessRepository
from graph_service.zep_graphiti import ZepGraphiti

pytestmark = [pytest.mark.integration]

NEO4J_URI = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER = os.environ.get('NEO4J_USER', 'neo4j')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'test')

FACT_SHARED = 'The Harbor Office is maintained by the Building Authority.'
FACT_RECORDS = 'The Records Room is inside the Harbor Office.'
QUERY = 'Harbor Office Building Authority Records Room'
ENTITY_NAMES = ('Harbor Office', 'Building Authority', 'Records Room')
EMBEDDING_DIMENSION = 1024
PARSER_VERSION = 'neutral-acceptance-v1'
CHUNKING_STRATEGY_VERSION = 'recursive-boundaries-v2'


def _bolt_reachable(uri: str) -> bool:
    parsed = urlparse(uri)
    host = parsed.hostname or 'localhost'
    port = parsed.port or 7687
    try:
        with socket.create_connection((host, port), timeout=2):
            return True
    except OSError:
        return False


if os.environ.get('DISABLE_NEO4J'):
    pytest.skip(
        'DISABLE_NEO4J is set; skipping real-graph provenance acceptance',
        allow_module_level=True,
    )
if not _bolt_reachable(NEO4J_URI):
    pytest.skip(
        f'Neo4j not reachable at {NEO4J_URI}; '
        'run this acceptance with a disposable Neo4j (see the module docstring)',
        allow_module_level=True,
    )


def _tokens(text: str) -> list[str]:
    return re.findall(r'[a-z0-9]+', text.lower())


def _vector(text: str) -> list[float]:
    """Stable hashed bag-of-words vector: identical text, identical vector."""
    vector = [0.0] * EMBEDDING_DIMENSION
    for token in _tokens(text):
        index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], 'big')
        vector[index % EMBEDDING_DIMENSION] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


class DeterministicEmbedder(EmbedderClient):
    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
        if isinstance(input_data, str):
            text = input_data
        else:
            text = ' '.join(str(item) for item in input_data)
        return _vector(text)

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [_vector(text) for text in input_data_list]


class DeterministicCrossEncoder(CrossEncoderClient):
    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        query_tokens = set(_tokens(query))
        ranked = [
            (passage, float(len(query_tokens.intersection(_tokens(passage)))))
            for passage in passages
        ]
        return sorted(ranked, key=lambda item: (-item[1], item[0]))


def _message_text(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    parts: list[str] = []
    for message in messages or []:
        content = getattr(message, 'content', None)
        if content is None and isinstance(message, dict):
            content = message.get('content')
        if isinstance(content, str):
            parts.append(content)
    return '\n'.join(parts)


def _current_message(text: str) -> str:
    match = re.search(r'<CURRENT[_ ]MESSAGE>(.*?)</CURRENT[_ ]MESSAGE>', text, re.S)
    return match.group(1) if match else text


def _json_section(text: str, tag: str) -> Any:
    match = re.search(rf'<{tag}>\s*(.*?)\s*</{tag}>', text, re.S)
    if match is None:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def _text_section(text: str, tag: str) -> str | None:
    match = re.search(rf'<{tag}>\s*(.*?)\s*</{tag}>', text, re.S)
    return match.group(1) if match else None


class AcceptanceLLM:
    """Prompt-routed deterministic stand-in for the extraction model."""

    max_tokens = 16_384

    def __init__(self) -> None:
        self.prompt_names: list[str] = []

    def set_tracer(self, _tracer: Any) -> None:
        """Accept the runtime's no-op tracer wiring."""

    async def generate_response(
        self,
        messages: Any,
        *,
        prompt_name: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        self.prompt_names.append(prompt_name or '')
        text = _message_text(messages)
        current = _current_message(text)

        if prompt_name in ('extract_nodes.extract_text', 'extract_nodes.extract_message'):
            names = [name for name in ENTITY_NAMES if name in current]
            return {'extracted_entities': [{'name': name, 'entity_type_id': 0} for name in names]}
        if prompt_name == 'extract_edges.edge':
            edges: list[dict[str, Any]] = []
            if 'maintained by' in current:
                edges.append(
                    {
                        'source_entity_name': 'Harbor Office',
                        'target_entity_name': 'Building Authority',
                        'relation_type': 'MAINTAINED_BY',
                        'fact': FACT_SHARED,
                        'valid_at': None,
                        'invalid_at': None,
                    }
                )
            if 'Records Room' in current:
                edges.append(
                    {
                        'source_entity_name': 'Records Room',
                        'target_entity_name': 'Harbor Office',
                        'relation_type': 'LOCATED_IN',
                        'fact': FACT_RECORDS,
                        'valid_at': None,
                        'invalid_at': None,
                    }
                )
            return {'edges': edges}
        if prompt_name == 'dedupe_nodes.nodes':
            return _dedupe_nodes_response(text)
        if prompt_name == 'extract_nodes.extract_summaries_batch':
            entities = _json_section(text, 'ENTITIES') or []
            return {
                'summaries': [
                    {
                        'name': entity['name'],
                        'summary': f'{entity["name"]} appears in the acceptance corpus.',
                    }
                    for entity in entities
                    if isinstance(entity, dict) and entity.get('name')
                ]
            }
        if prompt_name == 'dedupe_edges.resolve_edge':
            existing = _json_section(text, 'EXISTING FACTS') or []
            new_fact = (_text_section(text, 'NEW FACT') or '').strip()
            duplicates = [
                item['idx']
                for item in existing
                if isinstance(item, dict) and item.get('fact') == new_fact
            ]
            return {'duplicate_facts': duplicates, 'contradicted_facts': []}
        if prompt_name == 'extract_edges.extract_timestamps':
            return {'valid_at': None, 'invalid_at': None}
        raise AssertionError(f'unexpected prompt in acceptance stub: {prompt_name!r}')


def _dedupe_nodes_response(text: str) -> dict[str, Any]:
    extracted = _json_section(text, 'ENTITIES') or []
    existing = _json_section(text, 'EXISTING ENTITIES') or []
    candidate_by_name: dict[str, int] = {}
    for candidate in existing:
        if isinstance(candidate, dict) and isinstance(candidate.get('name'), str):
            candidate_by_name.setdefault(candidate['name'], candidate['candidate_id'])
    resolutions = []
    for index, entity in enumerate(extracted):
        if not isinstance(entity, dict):
            continue
        name = entity.get('name')
        if not isinstance(name, str):
            continue
        candidate_id = candidate_by_name.get(name, -1)
        allowed = entity.get('candidate_ids')
        if isinstance(allowed, list) and candidate_id not in allowed:
            candidate_id = -1
        resolutions.append(
            {
                'id': index,
                'name': name,
                'duplicate_candidate_id': candidate_id,
            }
        )
    return {'entity_resolutions': resolutions}


def _llm_runtime(client: Any) -> LLMRuntime:
    transport = object.__new__(LLMTransport)
    transport.client = client
    transport.models = None
    return LLMRuntime(model=LLMModel(id='acceptance-model', transport=transport))


def _principal(scope: str, *, corpora: set[str] | None) -> BusinessPrincipal:
    roles = {BusinessRole.DATA_ADMIN} if corpora is None else {BusinessRole.DATA_PREPARER}
    return BusinessPrincipal(
        subject='acceptance-reader',
        roles=roles,
        corpus_ids=corpora,
        graph_scopes={scope},
    )


def _episode_id(chunk_id: str) -> str:
    return str(uuid5(NAMESPACE_URL, f'graphiti-document-chunk:{chunk_id}'))


def _document(
    *,
    document_id: str,
    corpus_id: str,
    scope: str,
    title: str,
    chunk_texts: list[str],
) -> StoredDocument:
    chunks = [
        DocumentChunk(
            chunk_id=f'{corpus_id}:{document_id}:{sequence}',
            document_id=document_id,
            corpus_id=corpus_id,
            group_id=scope,
            text=text,
            source_locators=(
                SourceLocator(
                    kind='text_block',
                    block_start=sequence,
                    block_end=sequence,
                    char_start=0,
                    char_end=len(text),
                ),
            ),
            sequence=sequence,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
            parser_version=PARSER_VERSION,
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        )
        for sequence, text in enumerate(chunk_texts)
    ]
    return StoredDocument(
        document_id=document_id,
        corpus_id=corpus_id,
        group_id=scope,
        storage_key=f'{document_id}.md',
        file_name=f'{document_id}.md',
        file_sha256=hashlib.sha256(document_id.encode()).hexdigest(),
        title=title,
        source_format='md',
        content_type='text/markdown',
        parser_version=PARSER_VERSION,
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        page_count=1,
        status='parsed',
        ingest_status='completed',
        pages=[
            PageContent(
                document_id=document_id,
                page_number=1,
                text='\n'.join(chunk_texts),
            )
        ],
        chunks=chunks,
    )


async def _edge_snapshot(driver: GraphDriver, scope: str) -> dict[str, tuple[str, tuple[str, ...]]]:
    records, _, _ = await driver.execute_query(
        'MATCH ()-[edge:RELATES_TO {group_id: $group_id}]->() '
        'RETURN edge.uuid AS uuid, edge.fact AS fact, edge.episodes AS episodes '
        'ORDER BY edge.uuid',
        group_id=scope,
    )
    snapshot: dict[str, tuple[str, tuple[str, ...]]] = {}
    for record in records:
        episodes = record['episodes']
        if isinstance(episodes, str):
            episodes = [item for item in episodes.split(',') if item]
        snapshot[record['uuid']] = (record['fact'], tuple(episodes))
    return snapshot


@pytest_asyncio.fixture
async def acceptance_graph(tmp_path: Any) -> AsyncIterator[dict[str, Any]]:
    scope = f'acceptance-{uuid4().hex[:12]}'
    corpus_a = f'{scope}-alpha'
    corpus_b = f'{scope}-beta'
    driver = Neo4jDriver(uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD)
    llm = AcceptanceLLM()
    graphiti = ZepGraphiti(
        graph_driver=driver,
        embedder=DeterministicEmbedder(),
        cross_encoder=DeterministicCrossEncoder(),
        llm_runtime=_llm_runtime(llm),
    )
    # The business worker enables strict entity context for every ingestion.
    graphiti.clients.require_entity_context = True
    document_store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    repository = BusinessRepository(str(tmp_path / 'repository.db'))
    document_a = _document(
        document_id='source-alpha',
        corpus_id=corpus_a,
        scope=scope,
        title='Neutral Source Alpha',
        chunk_texts=[FACT_SHARED, FACT_RECORDS],
    )
    document_b = _document(
        document_id='source-beta',
        corpus_id=corpus_b,
        scope=scope,
        title='Neutral Source Beta',
        chunk_texts=[FACT_SHARED],
    )
    for document in (document_a, document_b):
        saved, created = document_store.save(document)
        assert created is True
        assert saved.document_id == document.document_id

    await graphiti.build_indices_and_constraints()
    try:
        yield {
            'scope': scope,
            'graphiti': graphiti,
            'llm': llm,
            'document_store': document_store,
            'repository': repository,
            'document_a': document_a,
            'document_b': document_b,
            'corpus_a': corpus_a,
            'corpus_b': corpus_b,
        }
    finally:
        await clear_data(driver, [scope])
        repository.close()
        document_store.close()
        await graphiti.close()


async def _ingest_documents(graphiti: ZepGraphiti, documents: Iterable[StoredDocument]) -> None:
    for document in documents:
        for chunk in document.chunks:
            result = await ingest_document_chunk(graphiti, document, chunk)
            assert result is not None, chunk.chunk_id


async def _replay_documents(graphiti: ZepGraphiti, documents: Iterable[StoredDocument]) -> None:
    for document in documents:
        for chunk in document.chunks:
            assert await ingest_document_chunk(graphiti, document, chunk) is None, chunk.chunk_id


async def _search(context: dict[str, Any], *, corpora: set[str] | None) -> dict[str, Any]:
    (
        _results,
        entities,
        relations,
        fingerprints,
        unverified_source_count,
        candidate_limit_reached,
        _candidate_limit,
    ) = await _search_verified_relations(
        graphiti=context['graphiti'],
        document_store=context['document_store'],
        repository=context['repository'],
        principal=_principal(context['scope'], corpora=corpora),
        graph_scope=context['scope'],
        query=QUERY,
        limit=10,
    )
    return {
        'entities': entities,
        'relations': relations,
        'fingerprints': fingerprints,
        'unverified_source_count': unverified_source_count,
        'candidate_limit_reached': candidate_limit_reached,
    }


@pytest.mark.asyncio
async def test_two_documents_share_one_fact_with_full_provenance_and_scope_visibility(
    acceptance_graph: dict[str, Any],
) -> None:
    context = acceptance_graph
    graphiti: ZepGraphiti = context['graphiti']
    scope: str = context['scope']
    document_a: StoredDocument = context['document_a']
    document_b: StoredDocument = context['document_b']
    chunk_shared_a = document_a.chunks[0]
    chunk_records_a = document_a.chunks[1]
    chunk_shared_b = document_b.chunks[0]
    episode_shared_a = _episode_id(chunk_shared_a.chunk_id)
    episode_records_a = _episode_id(chunk_records_a.chunk_id)
    episode_shared_b = _episode_id(chunk_shared_b.chunk_id)

    await _ingest_documents(graphiti, [document_a, document_b])

    snapshot = await _edge_snapshot(graphiti.driver, scope)
    shared_rows = [entry for entry in snapshot.values() if entry[0] == FACT_SHARED]
    records_rows = [entry for entry in snapshot.values() if entry[0] == FACT_RECORDS]
    assert len(shared_rows) == 1, snapshot
    assert len(records_rows) == 1, snapshot
    assert shared_rows[0][1] == (episode_shared_a, episode_shared_b)
    assert records_rows[0][1] == (episode_records_a,)

    admin_search = await _search(context, corpora=None)
    relations_by_fact = {relation.fact: relation for relation in admin_search['relations']}
    assert set(relations_by_fact) == {FACT_SHARED, FACT_RECORDS}
    shared_relation = relations_by_fact[FACT_SHARED]
    assert {evidence.episode_id for evidence in shared_relation.evidence} == {
        episode_shared_a,
        episode_shared_b,
    }
    assert {(evidence.document_id, evidence.chunk_id) for evidence in shared_relation.evidence} == {
        (document_a.document_id, chunk_shared_a.chunk_id),
        (document_b.document_id, chunk_shared_b.chunk_id),
    }
    for evidence in shared_relation.evidence:
        expected_document = (
            document_a if evidence.document_id == document_a.document_id else document_b
        )
        expected_chunk = chunk_shared_a if expected_document is document_a else chunk_shared_b
        assert evidence.source_title == expected_document.title
        assert evidence.source_locators == list(expected_chunk.source_locators)
        assert evidence.chunk_sha256 == expected_chunk.text_sha256
        assert evidence.excerpt == expected_chunk.text
    assert shared_relation.source_name == 'Harbor Office'
    assert shared_relation.target_name == 'Building Authority'
    records_relation = relations_by_fact[FACT_RECORDS]
    assert [evidence.episode_id for evidence in records_relation.evidence] == [episode_records_a]
    assert records_relation.evidence[0].document_id == document_a.document_id
    assert records_relation.evidence[0].chunk_id == chunk_records_a.chunk_id

    subset_search = await _search(context, corpora={context['corpus_a']})
    assert [relation.fact for relation in subset_search['relations']] == [FACT_RECORDS]
    assert subset_search['unverified_source_count'] == 1
    subset_payload = json.dumps(
        [relation.model_dump(mode='json') for relation in subset_search['relations']],
        ensure_ascii=False,
    )
    for inaccessible in (
        document_b.document_id,
        document_b.title,
        chunk_shared_b.chunk_id,
        episode_shared_b,
    ):
        assert inaccessible and inaccessible not in subset_payload

    before_snapshot = await _edge_snapshot(graphiti.driver, scope)
    before_search = await _search(context, corpora=None)
    before_fingerprints = before_search['fingerprints']
    await _replay_documents(graphiti, [document_a, document_b])
    after_snapshot = await _edge_snapshot(graphiti.driver, scope)
    after_search = await _search(context, corpora=None)
    assert after_snapshot == before_snapshot
    assert after_search['fingerprints'] == before_fingerprints
    assert [relation.uuid for relation in after_search['relations']] == [
        relation.uuid for relation in before_search['relations']
    ]
