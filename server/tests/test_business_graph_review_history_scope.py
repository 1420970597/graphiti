from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from test_business_graph_correction_api import (
    CORPUS_ID,
    GRAPH_SCOPE,
    configure_api,
    correction_url,
    make_edge,
    make_entity,
    make_source_fixture,
    merge_payload,
    relation_hash,
    review_url,
    set_principal,
)

from graph_service.business.auth import BusinessRole, get_business_principal
from graph_service.business.documents_router import get_document_store
from graph_service.business.graph_corrections import save_correction
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.zep_graphiti import get_graphiti

RESTRICTED_CORPUS = 'restricted-books'
HISTORY_KEYS = {
    'status',
    'reviewer',
    'note',
    'evidence_sha256',
    'correction_revision',
    'updated_at',
}


@pytest.fixture
def repository() -> Any:
    value = BusinessRepository(':memory:')
    yield value
    value.close()


@pytest_asyncio.fixture
async def client(repository: BusinessRepository) -> AsyncIterator[AsyncClient]:
    app.dependency_overrides[get_business_repository] = lambda: repository
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (
        get_business_repository,
        get_business_principal,
        get_document_store,
        get_graphiti,
    ):
        app.dependency_overrides.pop(dependency, None)


def restore_payload(raw_evidence_sha256: str, *, expected_revision: int) -> dict[str, Any]:
    return {
        'expected_revision': expected_revision,
        'expected_raw_evidence_sha256': raw_evidence_sha256,
        'action': 'restore',
        'endpoint': 'source',
        'reason': 'restore relation endpoint',
    }


def review_payload(
    note: str, evidence_sha256: str, *, expected_revision: int = 0
) -> dict[str, Any]:
    return {
        'status': 'partially_supported',
        'note': note,
        'expected_evidence_sha256': evidence_sha256,
        'expected_correction_revision': expected_revision,
    }


def _relation_fixture() -> tuple[Any, ...]:
    document_a, episode_a = make_source_fixture(
        'document-a', f'{CORPUS_ID}:document-a:0', 'Public A source excerpt'
    )
    document_b, episode_b = make_source_fixture(
        'document-b',
        f'{CORPUS_ID}:document-b:0',
        'Restricted B source excerpt',
        corpus_id=RESTRICTED_CORPUS,
    )
    edge_a = make_edge(
        'edge-a',
        [episode_a.uuid],
        source_node_uuid='entity-a1',
        target_node_uuid='entity-a2',
        fact='Public A relation fact',
    )
    edge_b = make_edge(
        'edge-b',
        [episode_b.uuid],
        source_node_uuid='entity-b1',
        target_node_uuid='entity-b2',
        fact='Restricted B relation fact',
    )
    entities = [
        make_entity('entity-a1', 'Alpha One'),
        make_entity('entity-a2', 'Beta Two'),
        make_entity('entity-b1', 'Gamma B One'),
        make_entity('entity-b2', 'Delta B Two'),
    ]
    return document_a, episode_a, document_b, episode_b, edge_a, edge_b, entities


@pytest.mark.asyncio
async def test_restored_relation_history_hides_restricted_merge_note_from_limited_reader(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document_a, episode_a, document_b, episode_b, edge_a, edge_b, entities = _relation_fixture()
    graphiti, store = configure_api(
        edges=[edge_a, edge_b],
        episodes=[episode_a, episode_b],
        documents=[document_a, document_b],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
        subject='merge-admin',
    )
    raw_a = relation_hash(graphiti, store, edge_a)
    merged = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=merge_payload(
            raw_a,
            target_uuid='entity-b1',
            target_edge_uuid=edge_b.uuid,
            reason='merge A into restricted B endpoint',
        ),
    )
    assert merged.status_code == 200, merged.text
    effective_a = relation_hash(graphiti, store, edge_a, source_node_uuid='entity-b1')

    set_principal(
        {BusinessRole.REVIEWER},
        subject='dual-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID, RESTRICTED_CORPUS},
    )
    secret_note = 'Restricted B note: document-b source detail'
    merged_review = await client.put(
        review_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=review_payload(secret_note, effective_a, expected_revision=1),
    )
    assert merged_review.status_code == 200, merged_review.text
    assert merged_review.json()['history'][0]['note'] == secret_note

    set_principal({BusinessRole.DATA_ADMIN}, subject='restore-admin')
    restore = await client.put(
        correction_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=restore_payload(raw_a, expected_revision=1),
    )
    assert restore.status_code == 200, restore.text
    assert restore.json()['revision'] == 2

    set_principal(
        {BusinessRole.REVIEWER},
        subject='a-only-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    fresh_note = 'A-only fresh review note'
    fresh = await client.put(
        review_url(edge_a.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=review_payload(fresh_note, raw_a, expected_revision=2),
    )
    assert fresh.status_code == 200, fresh.text
    assert [item['note'] for item in fresh.json()['history']] == [fresh_note]
    assert secret_note not in fresh.text
    assert 'document-b' not in fresh.text

    search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'review history scope'},
    )
    assert search.status_code == 200, search.text
    relation_a = next(
        relation for relation in search.json()['relations'] if relation['uuid'] == edge_a.uuid
    )
    assert relation_a['evidence_review']['note'] == fresh_note
    assert [item['note'] for item in relation_a['evidence_review']['history']] == [fresh_note]
    assert secret_note not in search.text
    assert 'document-b' not in search.text

    set_principal(
        {BusinessRole.REVIEWER},
        subject='dual-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID, RESTRICTED_CORPUS},
    )
    full_search = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'review history scope'},
    )
    assert full_search.status_code == 200, full_search.text
    full_relation = next(
        relation for relation in full_search.json()['relations'] if relation['uuid'] == edge_a.uuid
    )
    assert [item['note'] for item in full_relation['evidence_review']['history']] == [
        fresh_note,
        secret_note,
    ]
    review_events = repository._connection.execute(
        "SELECT details_json FROM audit_events WHERE action = 'graph_relation_reviewed' "
        'ORDER BY event_id'
    ).fetchall()
    assert len(review_events) == 2
    assert secret_note in review_events[0]['details_json']
    assert json.loads(review_events[0]['details_json'])['correction_document_ids'] == ['document-b']
    for relation in full_search.json()['relations']:
        evidence_review = relation.get('evidence_review')
        if evidence_review is not None:
            assert set(evidence_review['history'][0]) == HISTORY_KEYS | {'stale'}


@pytest.mark.asyncio
async def test_non_dependency_and_split_review_history_remains_visible(
    client: AsyncClient, repository: BusinessRepository
) -> None:
    document_a, episode_a = make_source_fixture(
        'document-split', f'{CORPUS_ID}:document-split:0', 'Split A source excerpt'
    )
    split_edge = make_edge(
        'edge-split',
        [episode_a.uuid],
        source_node_uuid='split-a1',
        target_node_uuid='split-a2',
        fact='Split relation fact',
    )
    entities = [make_entity('split-a1', 'Split Alpha'), make_entity('split-a2', 'Split Beta')]
    graphiti, store = configure_api(
        edges=[split_edge],
        episodes=[episode_a],
        documents=[document_a],
        entities=entities,
        roles={BusinessRole.DATA_ADMIN},
    )
    raw_split = relation_hash(graphiti, store, split_edge)
    split = await client.put(
        correction_url(split_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json={
            'expected_revision': 0,
            'expected_raw_evidence_sha256': raw_split,
            'action': 'split',
            'endpoint': 'source',
            'reason': 'split without restricted dependency',
        },
    )
    assert split.status_code == 200, split.text
    split_source = split.json()['history'][0]['source_node_uuid']
    split_hash = relation_hash(graphiti, store, split_edge, source_node_uuid=split_source)

    set_principal(
        {BusinessRole.REVIEWER},
        subject='split-reviewer',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    split_review = await client.put(
        review_url(split_edge.uuid),
        params={'graph_scope': GRAPH_SCOPE},
        json=review_payload('Split-only note', split_hash, expected_revision=1),
    )
    assert split_review.status_code == 200, split_review.text
    assert [item['note'] for item in split_review.json()['history']] == ['Split-only note']

    repository.save_graph_relation_review(
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-legacy',
        status='supported',
        reviewer='legacy-reviewer',
        note='Legacy no-dependency note',
        evidence_sha256='a' * 64,
    )
    restricted_history = repository.get_graph_relation_review_history(
        GRAPH_SCOPE,
        ['edge-legacy', split_edge.uuid],
        document_store=store,
        allowed_corpus_ids={CORPUS_ID},
    )
    assert [item['note'] for item in restricted_history['edge-legacy']] == [
        'Legacy no-dependency note'
    ]
    assert [item['note'] for item in restricted_history[split_edge.uuid]] == ['Split-only note']
    assert all(set(item) == HISTORY_KEYS for items in restricted_history.values() for item in items)


def test_review_history_filter_validates_dependencies_in_batch_with_cache(
    repository: BusinessRepository,
) -> None:
    documents = {
        'doc-public': SimpleNamespace(
            document_id='doc-public',
            group_id=GRAPH_SCOPE,
            ingest_status='completed',
            corpus_id=CORPUS_ID,
        ),
        'doc-restricted': SimpleNamespace(
            document_id='doc-restricted',
            group_id=GRAPH_SCOPE,
            ingest_status='completed',
            corpus_id=RESTRICTED_CORPUS,
        ),
        'doc-processing': SimpleNamespace(
            document_id='doc-processing',
            group_id=GRAPH_SCOPE,
            ingest_status='processing',
            corpus_id=CORPUS_ID,
        ),
        'doc-other-scope': SimpleNamespace(
            document_id='doc-other-scope',
            group_id='other-scope',
            ingest_status='completed',
            corpus_id=CORPUS_ID,
        ),
        'doc-unauthorized': SimpleNamespace(
            document_id='doc-unauthorized',
            group_id=GRAPH_SCOPE,
            ingest_status='completed',
            corpus_id='other-corpus',
        ),
    }

    class CountingDocumentStore:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get(self, document_id: str) -> Any:
            self.calls.append(document_id)
            return documents.get(document_id)

    store = CountingDocumentStore()

    def save_review(edge_uuid: str, note: str, dependencies: tuple[str, ...]) -> None:
        repository.save_graph_relation_review(
            graph_scope=GRAPH_SCOPE,
            edge_uuid=edge_uuid,
            status='supported',
            reviewer='reviewer-1',
            note=note,
            evidence_sha256='a' * 64,
            correction_document_ids=dependencies,
        )

    save_review('edge-visible-1', 'Visible one', ('doc-public',))
    save_review('edge-visible-2', 'Visible two', ('doc-public',))
    save_review('edge-restricted', 'Restricted note', ('doc-restricted',))
    save_review('edge-missing', 'Missing note', ('doc-missing',))
    save_review('edge-processing', 'Processing note', ('doc-processing',))
    save_review('edge-other-scope', 'Other scope note', ('doc-other-scope',))
    save_review('edge-unauthorized', 'Unauthorized note', ('doc-unauthorized',))
    repository.record_audit(
        actor='reviewer-1',
        action='graph_relation_reviewed',
        object_ref=f'{GRAPH_SCOPE}:edge-corrupt',
        method='PUT',
        status_code=200,
        details={
            'status': 'supported',
            'note': 'Corrupt note',
            'evidence_sha256': 'a' * 64,
            'correction_document_ids': 'not-a-list',
        },
    )
    repository.save_graph_relation_review(
        graph_scope=GRAPH_SCOPE,
        edge_uuid='edge-legacy',
        status='supported',
        reviewer='legacy-reviewer',
        note='Legacy note',
        evidence_sha256='a' * 64,
    )

    edges = [
        'edge-visible-1',
        'edge-visible-2',
        'edge-restricted',
        'edge-missing',
        'edge-processing',
        'edge-other-scope',
        'edge-unauthorized',
        'edge-corrupt',
        'edge-legacy',
    ]
    restricted = repository.get_graph_relation_review_history(
        GRAPH_SCOPE,
        edges,
        document_store=store,
        allowed_corpus_ids={CORPUS_ID},
    )
    assert {
        edge_uuid: [item['note'] for item in items] for edge_uuid, items in restricted.items()
    } == {
        'edge-visible-1': ['Visible one'],
        'edge-visible-2': ['Visible two'],
        'edge-restricted': [],
        'edge-missing': [],
        'edge-processing': [],
        'edge-other-scope': [],
        'edge-unauthorized': [],
        'edge-corrupt': [],
        'edge-legacy': ['Legacy note'],
    }
    assert store.calls.count('doc-public') == 1
    assert set(store.calls) == {
        'doc-public',
        'doc-restricted',
        'doc-missing',
        'doc-processing',
        'doc-other-scope',
        'doc-unauthorized',
    }
    assert all(set(item) == HISTORY_KEYS for items in restricted.values() for item in items)

    admin = repository.get_graph_relation_review_history(GRAPH_SCOPE, edges)
    assert [item['note'] for item in admin['edge-restricted']] == ['Restricted note']
    assert [item['note'] for item in admin['edge-missing']] == ['Missing note']
    assert [item['note'] for item in admin['edge-corrupt']] == ['Corrupt note']
    assert [item['note'] for item in admin['edge-legacy']] == ['Legacy note']
    assert len(admin['edge-visible-1']) == 1


@pytest.mark.asyncio
async def test_search_omits_concurrently_saved_restricted_current_review(
    client: AsyncClient,
    repository: BusinessRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_a, episode_a, document_b, episode_b, edge_a, edge_b, entities = _relation_fixture()
    graphiti, store = configure_api(
        edges=[edge_a, edge_b],
        episodes=[episode_a, episode_b],
        documents=[document_a, document_b],
        entities=entities,
        roles={BusinessRole.READ_ONLY},
        subject='restricted-reader',
    )
    raw_a = relation_hash(graphiti, store, edge_a)
    effective_a = relation_hash(graphiti, store, edge_a, source_node_uuid='entity-b1')
    set_principal(
        {BusinessRole.READ_ONLY},
        subject='restricted-reader',
        graph_scopes={GRAPH_SCOPE},
        corpus_ids={CORPUS_ID},
    )
    original_get_reviews = repository.get_graph_relation_reviews
    injected = {'done': False}

    def racing_get_reviews(graph_scope: str, edge_uuids: list[str]) -> dict[str, dict[str, str]]:
        if not injected['done']:
            injected['done'] = True
            save_correction(
                repository,
                graph_scope=GRAPH_SCOPE,
                edge_uuid=edge_a.uuid,
                expected_revision=0,
                raw_evidence_sha256=raw_a,
                source_node_uuid='entity-a1',
                target_node_uuid='entity-a2',
                action='merge',
                endpoint='source',
                target_uuid='entity-b1',
                actor='merge-admin',
                reason='concurrent merge',
                target_edge_uuid=edge_b.uuid,
                expected_target_revision=0,
                merge_document_ids=('document-b',),
            )
            repository.save_graph_relation_review(
                graph_scope=GRAPH_SCOPE,
                edge_uuid=edge_a.uuid,
                status='partially_supported',
                reviewer='dual-reviewer',
                note='Concurrent restricted B note',
                evidence_sha256=effective_a,
                expected_correction_revision=1,
                correction_document_ids=('document-b',),
            )
        return original_get_reviews(graph_scope, edge_uuids)

    monkeypatch.setattr(repository, 'get_graph_relation_reviews', racing_get_reviews)
    response = await client.get(
        '/api/v1/graph/search',
        params={'graph_scope': GRAPH_SCOPE, 'query': 'concurrent review scope'},
    )
    assert response.status_code == 200, response.text
    assert injected['done'] is True
    assert 'Concurrent restricted B note' not in response.text
    relation_a = next(
        relation for relation in response.json()['relations'] if relation['uuid'] == edge_a.uuid
    )
    assert relation_a['evidence_review'] is None
