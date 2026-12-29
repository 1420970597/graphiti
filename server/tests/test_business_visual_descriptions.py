from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any, cast

import pymupdf as fitz
import pytest
import pytest_asyncio
from business_core.documents import (
    CHUNKING_STRATEGY_VERSION,
    CorpusScope,
    DocumentManifest,
    PageContent,
    PageRegionLocator,
    PageVisualDescription,
    build_document_integrity_report,
    chunk_source_blocks,
    sha256_bytes,
    source_blocks_from_pages,
)
from httpx import ASGITransport, AsyncClient

from graph_service.business import documents_router as documents_router_module
from graph_service.business import page_enrichment_work as page_enrichment_work_module
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessRole,
    get_business_principal,
)
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.documents_router import get_document_store
from graph_service.business.jobs import SQLiteJobQueue
from graph_service.business.jobs_router import _get_document_store, get_job_queue
from graph_service.business.page_enrichment import (
    PAGE_VISION_MODEL_VERSION,
    VISION_DESCRIPTION_INVALID_ERROR,
    OpenAICompatiblePageEnricher,
    validate_page_enrichment_result,
)
from graph_service.business.page_enrichment_work import enrich_document_pages_work
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import get_business_repository
from graph_service.business_app import app
from graph_service.config import get_settings

_MODEL_ID = 'vision-test-model'
_PAGE_PNG = b'rendered-visual-page'


@pytest.fixture
def document_store(tmp_path):
    store = DocumentStore(str(tmp_path / 'business.db'), str(tmp_path / 'documents'))
    yield store
    store.close()


@pytest.fixture
def repository(document_store):
    value = BusinessRepository(document_store.database_path)
    yield value
    value.close()


@pytest.fixture
def job_queue(document_store):
    queue = SQLiteJobQueue(document_store.database_path)
    yield queue
    queue.close()


def _client_settings() -> SimpleNamespace:
    return SimpleNamespace(
        openai_api_key='test-key',
        openai_base_url=None,
        model_name=_MODEL_ID,
        business_page_enrichment_concurrency=2,
        business_model_call_concurrency=4,
        business_model_call_actor_concurrency=1,
        business_model_call_actor_window_limit=30,
        business_model_call_actor_window_seconds=900,
    )


@pytest_asyncio.fixture
async def client(document_store, repository, job_queue, monkeypatch) -> AsyncIterator[AsyncClient]:
    monkeypatch.setattr(documents_router_module, 'get_settings', _client_settings)
    app.dependency_overrides[get_document_store] = lambda: document_store
    app.dependency_overrides[get_business_repository] = lambda: repository
    app.dependency_overrides[get_job_queue] = lambda: job_queue
    app.dependency_overrides[_get_document_store] = lambda: document_store
    app.dependency_overrides[get_settings] = lambda: _client_settings()
    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='test-admin', roles={BusinessRole.SYSTEM_ADMIN}
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url='http://test') as value:
        yield value
    for dependency in (
        get_document_store,
        get_business_repository,
        get_job_queue,
        _get_document_store,
        get_settings,
        get_business_principal,
    ):
        app.dependency_overrides.pop(dependency, None)


class _FakeCompletions:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def create(self, **_kwargs: Any) -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(self.payload)),
                )
            ]
        )


class _FakeClient:
    def __init__(self, payload: dict[str, object]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(payload))


def _enrich(page_png: bytes = _PAGE_PNG, **payload: object) -> PageContent:
    enricher = OpenAICompatiblePageEnricher(
        api_key='test-key',
        base_url=None,
        model_id=_MODEL_ID,
    )
    cast(Any, enricher).client = _FakeClient(
        {
            'ocr_text': 'Recognized page text.',
            'confidence': 0.93,
            **payload,
        }
    )
    return enricher.enrich(
        document_id='visual-document',
        page_number=1,
        extracted_text='',
        page_png=page_png,
        has_embedded_images=True,
    )


def _region(
    left: float = 0.1,
    top: float = 0.2,
    right: float = 0.9,
    bottom: float = 0.8,
) -> PageRegionLocator:
    return PageRegionLocator(left=left, top=top, right=right, bottom=bottom)


def _description(
    *,
    kind: str = 'chart',
    text: str = 'A labeled chart.',
    source_sha256: str = 'a' * 64,
    model_id: str = _MODEL_ID,
    confidence: float = 0.88,
) -> PageVisualDescription:
    return PageVisualDescription(
        kind=cast(Any, kind),
        description=text,
        region=_region(),
        model_id=model_id,
        model_version=PAGE_VISION_MODEL_VERSION,
        confidence=confidence,
        source_sha256=source_sha256,
    )


def _page_with_descriptions(
    document_id: str,
    *,
    page_number: int = 1,
    descriptions: tuple[PageVisualDescription, ...] | None = None,
    source_sha256: str | None = None,
) -> PageContent:
    values = descriptions or (_description(source_sha256=source_sha256 or 'a' * 64),)
    hash_value = source_sha256 or values[0].source_sha256
    return PageContent(
        document_id=document_id,
        page_number=page_number,
        text='Page text.',
        image_status='completed',
        image_description='\n'.join(item.description for item in values),
        enrichment_model_id=_MODEL_ID,
        enrichment_model_version=PAGE_VISION_MODEL_VERSION,
        image_source_sha256=hash_value,
        visual_descriptions=values,
    )


def _stored_document(
    document_id: str,
    *,
    corpus_id: str = 'corpus-a',
    group_id: str = 'graph-a',
    pages: list[PageContent] | None = None,
) -> StoredDocument:
    page_values = pages or [_page_with_descriptions(document_id)]
    scope = CorpusScope(
        corpus_id=corpus_id,
        group_id=group_id,
        display_name=corpus_id,
    )
    manifest = DocumentManifest(
        document_id=document_id,
        file_name=f'{document_id}.pdf',
        file_sha256=sha256_bytes(document_id.encode()),
        parser_version='visual-description-test-v1',
        chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        page_count=len(page_values),
        status='parsed',
    )
    source_blocks = source_blocks_from_pages(page_values)
    return StoredDocument(
        **manifest.model_dump(),
        corpus_id=scope.corpus_id,
        group_id=scope.group_id,
        storage_key=f'{document_id}.pdf',
        pages=page_values,
        source_blocks=source_blocks,
        chunks=chunk_source_blocks(
            source_blocks,
            scope=scope,
            parser_version=manifest.parser_version,
            max_characters=manifest.chunk_max_characters,
            overlap_characters=manifest.chunk_overlap_characters,
            min_characters=manifest.chunk_min_characters,
            chunking_strategy_version=CHUNKING_STRATEGY_VERSION,
        ),
        integrity_report=build_document_integrity_report(len(page_values), page_values),
    )


def _save_document(store: DocumentStore, document: StoredDocument) -> None:
    saved, created = store.save(document)
    assert created is True
    assert saved.document_id == document.document_id


def _visual_pdf() -> bytes:
    pdf = fitz.open()
    page = pdf.new_page()
    page.draw_rect(fitz.Rect(72, 72, 300, 220), color=(0, 0, 0), width=1)
    content = pdf.tobytes()
    pdf.close()
    return content


async def _upload_pdf(
    client: AsyncClient, *, corpus_id: str = 'corpus-a', group_id: str = 'graph-a'
) -> str:
    uploaded = await client.post(
        '/api/v1/documents',
        params={
            'corpus_id': corpus_id,
            'group_id': group_id,
            'authorization_note': 'Open publication',
        },
        files={'file': ('visual.pdf', _visual_pdf(), 'application/pdf')},
    )
    assert uploaded.status_code == 201, uploaded.text
    return uploaded.json()['document_id']


def test_page_enrichment_accepts_structured_visual_descriptions() -> None:
    page = _enrich(
        visual_descriptions=[
            {
                'kind': 'chart',
                'description': 'A chart shows two labeled axes.',
                'confidence': 0.88,
                'region': {'left': 0.1, 'top': 0.2, 'right': 0.9, 'bottom': 0.8},
            },
            {
                'kind': 'caption',
                'description': 'Figure 2. Northern approach.',
                'confidence': 0.72,
                'region': [0.2, 0.82, 0.95, 0.96],
            },
        ]
    )

    assert page.image_status == 'completed'
    assert page.ocr_status == 'completed'
    assert page.enrichment_model_id == _MODEL_ID
    assert page.enrichment_model_version == PAGE_VISION_MODEL_VERSION
    assert page.image_source_sha256 == sha256_bytes(_PAGE_PNG)
    assert page.image_description == (
        'A chart shows two labeled axes.\nFigure 2. Northern approach.'
    )
    assert [item.kind for item in page.visual_descriptions] == ['chart', 'caption']
    chart, caption = page.visual_descriptions
    assert chart.region == PageRegionLocator(left=0.1, top=0.2, right=0.9, bottom=0.8)
    assert chart.confidence == 0.88
    assert caption.region == PageRegionLocator(left=0.2, top=0.82, right=0.95, bottom=0.96)
    assert caption.confidence == 0.72
    assert all(item.model_id == _MODEL_ID for item in page.visual_descriptions)
    assert all(item.model_version == PAGE_VISION_MODEL_VERSION for item in page.visual_descriptions)
    assert all(item.source_sha256 == sha256_bytes(_PAGE_PNG) for item in page.visual_descriptions)


def test_legacy_visual_response_receives_full_page_region_and_provenance() -> None:
    page = _enrich(image_description='A map shows two marked harbors.')

    assert page.image_description == 'A map shows two marked harbors.'
    assert page.enrichment_model_version == PAGE_VISION_MODEL_VERSION
    assert page.image_source_sha256 == sha256_bytes(_PAGE_PNG)
    assert len(page.visual_descriptions) == 1
    description = page.visual_descriptions[0]
    assert description.kind == 'image'
    assert description.description == 'A map shows two marked harbors.'
    assert description.region == PageRegionLocator(left=0, top=0, right=1, bottom=1)
    assert description.confidence == 0.93
    assert description.model_id == _MODEL_ID
    assert description.model_version == PAGE_VISION_MODEL_VERSION
    assert description.source_sha256 == sha256_bytes(_PAGE_PNG)


@pytest.mark.parametrize(
    'raw_descriptions',
    [
        {'kind': 'chart'},
        'not-a-list',
        ['not-an-object'],
        [
            {
                'kind': 'drawing',
                'description': 'Unsupported kind.',
                'confidence': 0.5,
                'region': {'left': 0, 'top': 0, 'right': 1, 'bottom': 1},
            }
        ],
        [
            {
                'kind': 'chart',
                'description': '   ',
                'confidence': 0.5,
                'region': {'left': 0, 'top': 0, 'right': 1, 'bottom': 1},
            }
        ],
        [
            {
                'kind': 'chart',
                'description': 'Out of range confidence.',
                'confidence': 1.2,
                'region': {'left': 0, 'top': 0, 'right': 1, 'bottom': 1},
            }
        ],
        [
            {
                'kind': 'chart',
                'description': 'Boolean confidence.',
                'confidence': True,
                'region': {'left': 0, 'top': 0, 'right': 1, 'bottom': 1},
            }
        ],
        [
            {
                'kind': 'chart',
                'description': 'Reversed region.',
                'confidence': 0.5,
                'region': {'left': 0.8, 'top': 0, 'right': 0.2, 'bottom': 1},
            }
        ],
        [
            {
                'kind': 'chart',
                'description': 'Out of bounds region.',
                'confidence': 0.5,
                'region': {'left': 0, 'top': 0, 'right': 1.1, 'bottom': 1},
            }
        ],
        [
            {
                'kind': 'chart',
                'description': 'Missing region edge.',
                'confidence': 0.5,
                'region': {'left': 0, 'top': 0, 'right': 1},
            }
        ],
        [
            {
                'kind': 'caption',
                'description': 'Too many descriptions.',
                'confidence': 0.5,
                'region': [0, 0, 1, 1],
            }
        ]
        * 33,
    ],
)
def test_page_enrichment_rejects_invalid_visual_descriptions(raw_descriptions: object) -> None:
    with pytest.raises(ValueError, match=VISION_DESCRIPTION_INVALID_ERROR):
        _enrich(visual_descriptions=raw_descriptions)


def test_page_enrichment_rejects_inconsistent_provenance_result() -> None:
    result = _page_with_descriptions(
        'visual-document',
        descriptions=(_description(source_sha256=sha256_bytes(_PAGE_PNG)),),
    )

    validate_page_enrichment_result(
        result,
        document_id='visual-document',
        page_number=1,
        model_id=_MODEL_ID,
        page_png=_PAGE_PNG,
    )

    wrong_hash = result.model_copy(update={'image_source_sha256': 'f' * 64})
    with pytest.raises(ValueError, match='source hash'):
        validate_page_enrichment_result(
            wrong_hash,
            document_id='visual-document',
            page_number=1,
            model_id=_MODEL_ID,
            page_png=_PAGE_PNG,
        )

    wrong_model = result.model_copy(
        update={
            'visual_descriptions': (
                _description(
                    model_id='other-model',
                    source_sha256=sha256_bytes(_PAGE_PNG),
                ),
            )
        }
    )
    with pytest.raises(ValueError, match='description model'):
        validate_page_enrichment_result(
            wrong_model,
            document_id='visual-document',
            page_number=1,
            model_id=_MODEL_ID,
            page_png=_PAGE_PNG,
        )


def _structured_enricher(*, bad_hash: bool = False) -> type:
    class Enricher:
        def __init__(self, **kwargs: Any) -> None:
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs: Any) -> PageContent:
            source_sha256 = sha256_bytes(kwargs['page_png'])
            if bad_hash:
                source_sha256 = 'f' * 64
            descriptions = (
                PageVisualDescription(
                    kind='chart',
                    description='A chart shows two labeled axes.',
                    region=_region(),
                    model_id=self.model_id,
                    model_version=PAGE_VISION_MODEL_VERSION,
                    confidence=0.88,
                    source_sha256=source_sha256,
                ),
                PageVisualDescription(
                    kind='caption',
                    description='Figure 2. Northern approach.',
                    region=PageRegionLocator(left=0.2, top=0.82, right=0.95, bottom=0.96),
                    model_id=self.model_id,
                    model_version=PAGE_VISION_MODEL_VERSION,
                    confidence=0.72,
                    source_sha256=source_sha256,
                ),
            )
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Recognized page text.',
                ocr_status='completed',
                ocr_confidence=0.9,
                image_status='completed',
                image_description='\n'.join(item.description for item in descriptions),
                enrichment_model_id=self.model_id,
                enrichment_model_version=PAGE_VISION_MODEL_VERSION,
                image_source_sha256=source_sha256,
                visual_descriptions=descriptions,
            )

    return Enricher


@pytest.mark.asyncio
async def test_page_enrichment_api_persists_region_provenance_and_lists_scoped_records(
    client,
    document_store,
    monkeypatch,
):
    monkeypatch.setattr(
        documents_router_module,
        'OpenAICompatiblePageEnricher',
        _structured_enricher(),
    )
    document_id = await _upload_pdf(client)

    response = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')
    assert response.status_code == 200, response.text
    payload = response.json()
    stored = document_store.get(document_id)
    assert stored is not None
    page = stored.pages[0]
    rendered = await client.get(f'/api/v1/documents/{document_id}/pages/1/image')
    assert rendered.status_code == 200, rendered.text
    expected_hash = sha256_bytes(rendered.content)

    assert payload['enrichment_model_id'] == _MODEL_ID
    assert payload['enrichment_model_version'] == PAGE_VISION_MODEL_VERSION
    assert payload['image_source_sha256'] == expected_hash
    assert [item['kind'] for item in payload['visual_descriptions']] == ['chart', 'caption']
    assert payload['visual_descriptions'][0] == {
        'kind': 'chart',
        'description': 'A chart shows two labeled axes.',
        'region': {'left': 0.1, 'top': 0.2, 'right': 0.9, 'bottom': 0.8},
        'model_id': _MODEL_ID,
        'model_version': PAGE_VISION_MODEL_VERSION,
        'confidence': 0.88,
        'source_sha256': expected_hash,
    }
    assert all(item['source_sha256'] == expected_hash for item in payload['visual_descriptions'])
    assert page.image_source_sha256 == expected_hash
    description_text = 'A chart shows two labeled axes. Figure 2. Northern approach.'
    assert description_text in [block.text for block in stored.source_blocks]
    chunk_text = '\n'.join(chunk.text for chunk in stored.chunks)
    assert 'A chart shows two labeled axes.' in chunk_text
    assert 'Northern approach.' in chunk_text

    detail = await client.get(f'/api/v1/documents/{document_id}')
    assert detail.status_code == 200, detail.text
    assert detail.json()['pages'][0]['visual_descriptions'] == payload['visual_descriptions']

    listed = await client.get(
        '/api/v1/visual-descriptions',
        params={'document_id': document_id, 'kind': 'chart', 'page_number': 1},
    )
    assert listed.status_code == 200, listed.text
    records = listed.json()
    assert len(records) == 1
    record = records[0]
    assert record == {
        'document_id': document_id,
        'corpus_id': 'corpus-a',
        'group_id': 'graph-a',
        'page_number': 1,
        'kind': 'chart',
        'description': 'A chart shows two labeled axes.',
        'region': {'left': 0.1, 'top': 0.2, 'right': 0.9, 'bottom': 0.8},
        'model_id': _MODEL_ID,
        'model_version': PAGE_VISION_MODEL_VERSION,
        'confidence': 0.88,
        'source_sha256': expected_hash,
    }
    assert (await client.get('/api/v1/visual-descriptions', params={'page_number': 2})).json() == []

    app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
        subject='other-scope',
        roles={BusinessRole.READ_ONLY},
        corpus_ids={'other-corpus'},
        graph_scopes={'other-graph'},
    )
    hidden = await client.get('/api/v1/visual-descriptions')
    denied_corpus = await client.get(
        '/api/v1/visual-descriptions', params={'corpus_id': 'corpus-a'}
    )
    denied_group = await client.get('/api/v1/visual-descriptions', params={'group_id': 'graph-a'})
    denied_document = await client.get(f'/api/v1/documents/{document_id}')
    assert hidden.status_code == 200
    assert hidden.json() == []
    assert denied_corpus.status_code == 403
    assert denied_group.status_code == 403
    assert denied_document.status_code == 403

    app.dependency_overrides.pop(get_business_principal, None)
    unauthenticated = await client.get('/api/v1/visual-descriptions')
    assert unauthenticated.status_code == 401


@pytest.mark.asyncio
async def test_page_enrichment_api_rejects_mismatched_visual_source_hash(
    client,
    document_store,
    monkeypatch,
):
    monkeypatch.setattr(
        documents_router_module,
        'OpenAICompatiblePageEnricher',
        _structured_enricher(bad_hash=True),
    )
    document_id = await _upload_pdf(client)

    response = await client.post(f'/api/v1/documents/{document_id}/pages/1/enrich')

    assert response.status_code == 502, response.text
    assert response.json()['detail'] == ('page enrichment failed for page 1; retry is available')
    stored = document_store.get(document_id)
    assert stored is not None
    assert stored.pages[0].visual_descriptions == ()
    assert stored.pages[0].image_status == 'failed'
    listed = await client.get('/api/v1/visual-descriptions')
    assert listed.status_code == 200
    assert listed.json() == []


def test_document_store_visual_description_listing_filters_scope_and_validity(
    document_store,
) -> None:
    _save_document(
        document_store,
        _stored_document(
            'doc-a',
            pages=[
                _page_with_descriptions(
                    'doc-a',
                    page_number=1,
                    descriptions=(
                        _description(kind='chart', text='Chart page one.', source_sha256='a' * 64),
                        _description(
                            kind='caption', text='Caption page one.', source_sha256='a' * 64
                        ),
                    ),
                ),
                _page_with_descriptions(
                    'doc-a',
                    page_number=2,
                    descriptions=(
                        _description(kind='image', text='Image page two.', source_sha256='b' * 64),
                    ),
                    source_sha256='b' * 64,
                ),
            ],
        ),
    )
    _save_document(
        document_store,
        _stored_document(
            'doc-b',
            corpus_id='corpus-b',
            group_id='graph-b',
            pages=[
                _page_with_descriptions(
                    'doc-b',
                    descriptions=(
                        _description(
                            kind='chart',
                            text='HIDDEN_SCOPE_DESCRIPTION',
                            source_sha256='c' * 64,
                        ),
                    ),
                    source_sha256='c' * 64,
                )
            ],
        ),
    )

    scoped = document_store.list_visual_descriptions(corpus_ids={'corpus-a'}, group_ids={'graph-a'})
    assert [record['description'] for record in scoped] == [
        'Chart page one.',
        'Caption page one.',
        'Image page two.',
    ]
    assert [record['page_number'] for record in scoped] == [1, 1, 2]

    assert (
        document_store.list_visual_descriptions(corpus_ids={'corpus-a'}, group_ids={'graph-b'})
        == []
    )
    assert (
        document_store.list_visual_descriptions(
            corpus_ids={'corpus-a'},
            group_ids={'graph-a'},
            document_id='doc-b',
        )
        == []
    )
    assert (
        document_store.list_visual_descriptions(
            corpus_ids={'corpus-a'},
            group_ids={'graph-a'},
            group_id='graph-b',
        )
        == []
    )
    assert [
        record['description']
        for record in document_store.list_visual_descriptions(
            corpus_ids={'corpus-a'}, group_ids={'graph-a'}, kind='caption'
        )
    ] == ['Caption page one.']
    assert [
        record['description']
        for record in document_store.list_visual_descriptions(
            corpus_ids={'corpus-a'}, group_ids={'graph-a'}, page_number=2
        )
    ] == ['Image page two.']
    paginated = document_store.list_visual_descriptions(
        corpus_ids={'corpus-a'}, group_ids={'graph-a'}, limit=1, offset=1
    )
    assert [record['description'] for record in paginated] == ['Caption page one.']

    row = document_store._connection.execute(
        'SELECT payload FROM business_documents WHERE document_id = ?', ('doc-a',)
    ).fetchone()
    payload = json.loads(row['payload'])
    payload['pages'][0]['visual_descriptions'][0]['confidence'] = 2.0
    document_store._connection.execute(
        'UPDATE business_documents SET payload = ? WHERE document_id = ?',
        (json.dumps(payload), 'doc-a'),
    )
    document_store._connection.commit()
    remaining = document_store.list_visual_descriptions(
        corpus_ids={'corpus-a'}, group_ids={'graph-a'}
    )
    assert 'Chart page one.' not in [record['description'] for record in remaining]
    assert 'Caption page one.' in [record['description'] for record in remaining]


@pytest.mark.asyncio
async def test_visual_description_listing_does_not_leak_other_scopes(
    client,
    document_store,
) -> None:
    _save_document(
        document_store,
        _stored_document(
            'visible-doc',
            corpus_id='corpus-a',
            group_id='graph-a',
            pages=[
                _page_with_descriptions(
                    'visible-doc',
                    descriptions=(
                        _description(
                            kind='caption',
                            text='VISIBLE_SCOPE_DESCRIPTION',
                            source_sha256='d' * 64,
                        ),
                    ),
                    source_sha256='d' * 64,
                )
            ],
        ),
    )
    _save_document(
        document_store,
        _stored_document(
            'hidden-doc',
            corpus_id='corpus-b',
            group_id='graph-b',
            pages=[
                _page_with_descriptions(
                    'hidden-doc',
                    descriptions=(
                        _description(
                            kind='chart',
                            text='HIDDEN_SCOPE_DESCRIPTION',
                            source_sha256='e' * 64,
                        ),
                    ),
                    source_sha256='e' * 64,
                )
            ],
        ),
    )

    async def restricted_client(corpus_ids: set[str], graph_scopes: set[str]):
        app.dependency_overrides[get_business_principal] = lambda: BusinessPrincipal(
            subject='restricted',
            roles={BusinessRole.READ_ONLY},
            corpus_ids=corpus_ids,
            graph_scopes=graph_scopes,
        )
        return await client.get('/api/v1/visual-descriptions')

    restricted = await restricted_client({'corpus-a'}, {'graph-a'})
    hidden = await restricted_client({'corpus-b'}, {'graph-a'})
    empty_grants = await restricted_client(set(), {'graph-a'})

    assert restricted.status_code == 200
    assert [record['description'] for record in restricted.json()] == ['VISIBLE_SCOPE_DESCRIPTION']
    assert 'HIDDEN_SCOPE_DESCRIPTION' not in restricted.text
    assert hidden.status_code == 200
    assert hidden.json() == []
    assert empty_grants.status_code == 200
    assert empty_grants.json() == []
    denied = await client.get('/api/v1/visual-descriptions', params={'corpus_id': 'corpus-a'})
    assert denied.status_code == 403


@pytest.mark.asyncio
async def test_document_store_visual_description_query_validation(client) -> None:
    assert (
        await client.get('/api/v1/visual-descriptions', params={'page_number': 0})
    ).status_code == 422
    assert (
        await client.get('/api/v1/visual-descriptions', params={'kind': 'table'})
    ).status_code == 422
    assert (
        await client.get('/api/v1/visual-descriptions', params={'limit': 501})
    ).status_code == 422
    assert (
        await client.get('/api/v1/visual-descriptions', params={'offset': -1})
    ).status_code == 422


@pytest.mark.asyncio
async def test_batch_page_enrichment_persists_accepted_region_records(
    document_store,
    job_queue,
    monkeypatch,
):
    document_id = 'batch-visual-document'
    original_page = PageContent(
        document_id=document_id,
        page_number=1,
        ocr_status='pending',
        image_status='unresolved',
    )
    document = _stored_document(document_id, pages=[original_page]).model_copy(
        update={'file_sha256': sha256_bytes(b'%PDF-batch')}
    )
    _save_document(document_store, document)
    (document_store.storage_path / document.storage_key).write_bytes(b'%PDF-batch')

    class Parser:
        def render_page(self, _pdf_bytes: bytes, _page_number: int):
            return '', _PAGE_PNG, True

    class Enricher:
        def __init__(self, **kwargs: Any) -> None:
            self.model_id = kwargs['model_id']

        def enrich(self, **kwargs: Any) -> PageContent:
            source_sha256 = sha256_bytes(kwargs['page_png'])
            description = PageVisualDescription(
                kind='chart',
                description='Batch chart description.',
                region=_region(),
                model_id=self.model_id,
                model_version=PAGE_VISION_MODEL_VERSION,
                confidence=0.84,
                source_sha256=source_sha256,
            )
            return PageContent(
                document_id=kwargs['document_id'],
                page_number=kwargs['page_number'],
                text='Batch OCR text.',
                ocr_status='completed',
                ocr_confidence=0.9,
                image_status='completed',
                image_description='Batch chart description.',
                enrichment_model_id=self.model_id,
                enrichment_model_version=PAGE_VISION_MODEL_VERSION,
                image_source_sha256=source_sha256,
                visual_descriptions=(description,),
            )

    monkeypatch.setattr(page_enrichment_work_module, 'PyMuPdfPageParser', Parser)
    monkeypatch.setattr(page_enrichment_work_module, 'OpenAICompatiblePageEnricher', Enricher)
    job_queue.enqueue(
        'page_enrichment',
        {
            'document_id': document_id,
            'corpus_id': 'corpus-a',
            'graph_scope': 'graph-a',
            'page_numbers': [1],
        },
    )
    claimed = job_queue.claim_next('visual-description-worker')
    assert claimed is not None
    assert claimed.lease_token is not None

    result = await enrich_document_pages_work(
        document_id,
        [1],
        document_store,
        model_id=_MODEL_ID,
        api_key='test-key',
        base_url=None,
        job_id=str(claimed.job_id),
        lease_token=claimed.lease_token,
        page_concurrency=1,
        check_cancelled=lambda: None,
        on_progress=lambda _stage, _value, _detail: None,
    )

    assert result['processed_pages'] == [1]
    stored = document_store.get(document_id)
    assert stored is not None
    page = stored.pages[0]
    assert page.image_source_sha256 == sha256_bytes(_PAGE_PNG)
    assert len(page.visual_descriptions) == 1
    assert page.visual_descriptions[0].source_sha256 == sha256_bytes(_PAGE_PNG)
    assert page.visual_descriptions[0].model_version == PAGE_VISION_MODEL_VERSION
    assert [chunk.text for chunk in stored.chunks] == ['Batch OCR text.\nBatch chart description.']
