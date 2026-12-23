"""Acceptance for the reusable public synthetic business fixtures.

The test drives the fixtures through the real parser, renderer, source-block,
and chunk entry points, and validates the authored scenario requests with the
existing server DTOs. It uses no model, graph, network, or database calls.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import graphiti_core
import pymupdf
import pytest
from business_core.documents import (
    CorpusScope,
    DocumentManifest,
    PageContent,
    build_document_integrity_report,
    chunk_pages,
    sha256_bytes,
    source_blocks_from_pages,
)
from business_core.parsers import PyMuPdfPageParser
from examples.business_public_fixtures import builder, content

from graph_service.business.models import ScenarioInstanceCreate, ScenarioTemplateCreate

PARSER_VERSION = 'public-fixtures-acceptance-v1'
CONTROLLED_OCR_MODEL_ID = 'public-fixture-controlled-ocr-v1'

SCOPE = CorpusScope(
    corpus_id='public-fixtures',
    group_id='public-fixtures-halcyon-ridge',
    display_name='Halcyon Ridge public synthetic fixtures',
)


@pytest.fixture(scope='module')
def built_fixtures(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, dict]]:
    output_dir = tmp_path_factory.mktemp('public-fixtures')
    manifest = builder.build_fixture_set(output_dir)
    yield output_dir, manifest


def _artifact(manifest: dict, artifact_id: str) -> dict[str, Any]:
    return next(item for item in manifest['artifacts'] if item['id'] == artifact_id)


def _artifact_bytes(output_dir: Path, manifest: dict, artifact_id: str) -> bytes:
    return (output_dir / _artifact(manifest, artifact_id)['path']).read_bytes()


def _artifact_json(output_dir: Path, manifest: dict, artifact_id: str) -> dict[str, Any]:
    return json.loads(_artifact_bytes(output_dir, manifest, artifact_id))


def _parse_pdf(data: bytes, document_id: str, enricher: Any = None) -> list[PageContent]:
    return PyMuPdfPageParser(enricher).parse(data, document_id=document_id)


class ControlledRasterEnricher:
    """Test-only vision stand-in; it performs no model, OCR, or network call."""

    def __init__(
        self,
        *,
        expected_page_png_sha256: str,
        transcription: str,
        model_id: str,
    ) -> None:
        self.expected_page_png_sha256 = expected_page_png_sha256
        self.transcription = transcription
        self.model_id = model_id
        self.calls = 0

    def enrich(
        self,
        *,
        document_id: str,
        page_number: int,
        extracted_text: str,
        page_png: bytes,
        has_embedded_images: bool,
    ) -> PageContent:
        self.calls += 1
        assert extracted_text == ''
        assert has_embedded_images is True
        # The controlled transcription is only accepted for the real rendered page.
        assert sha256_bytes(page_png) == self.expected_page_png_sha256
        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=self.transcription,
            ocr_status='completed',
            ocr_confidence=1.0,
            image_status='completed',
            image_description='Accession slip with a typed border.',
            enrichment_model_id=self.model_id,
        )


def test_public_fixture_build_repeats_byte_for_byte(tmp_path: Path) -> None:
    first_output = tmp_path / 'first'
    second_output = tmp_path / 'second'

    first = builder.build_fixture_set(first_output)
    second = builder.build_fixture_set(second_output)

    assert first == second
    assert (first_output / builder.OUTPUT_MANIFEST_NAME).read_bytes() == (
        second_output / builder.OUTPUT_MANIFEST_NAME
    ).read_bytes()
    for artifact in first['artifacts']:
        assert (first_output / artifact['path']).read_bytes() == (
            second_output / artifact['path']
        ).read_bytes()


def test_public_fixture_build_preserves_files_in_existing_directory(tmp_path: Path) -> None:
    existing_manifest = tmp_path / builder.OUTPUT_MANIFEST_NAME
    existing_manifest.write_text('existing user content', encoding='utf-8')

    with pytest.raises(FileExistsError, match='empty fixture output directory'):
        builder.build_fixture_set(tmp_path)

    assert existing_manifest.read_text(encoding='utf-8') == 'existing user content'
    assert list(tmp_path.iterdir()) == [existing_manifest]


def test_public_fixture_build_rejects_symlink_output(tmp_path: Path) -> None:
    destination = tmp_path / 'destination'
    destination.mkdir()
    output = tmp_path / 'output'
    output.symlink_to(destination, target_is_directory=True)

    with pytest.raises(FileExistsError, match='empty fixture output directory'):
        builder.build_fixture_set(output)

    assert not list(destination.iterdir())


def test_public_fixture_manifest_declares_real_digests_and_fixed_metadata(
    built_fixtures: tuple[Path, dict],
) -> None:
    output_dir, manifest = built_fixtures
    artifacts = manifest['artifacts']

    assert (output_dir / builder.OUTPUT_MANIFEST_NAME).read_bytes() == (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    ).encode('utf-8')
    assert len({artifact['stable_id'] for artifact in artifacts}) == len(artifacts)
    assert all(
        artifact['stable_id'].startswith(f'public-fixture:{content.FIXTURE_SET_ID}:')
        for artifact in artifacts
    )

    for artifact in artifacts:
        data = (output_dir / artifact['path']).read_bytes()
        assert artifact['sha256'] == hashlib.sha256(data).hexdigest()
        assert artifact['sha256'] != '0' * 64
        assert artifact['bytes'] == len(data)
        assert artifact['source']['sha256'] != '0' * 64

    pdf_artifacts = [item for item in artifacts if item['media_type'] == 'application/pdf']
    assert len(pdf_artifacts) == 5
    for artifact in pdf_artifacts:
        document = pymupdf.open(
            stream=(output_dir / artifact['path']).read_bytes(),
            filetype='pdf',
        )
        try:
            metadata = document.metadata
        finally:
            document.close()
        assert metadata['author'] == content.PDF_AUTHOR
        assert metadata['creator'] == content.PDF_CREATOR
        assert metadata['creationDate'] == content.PDF_CREATION_DATE
        assert metadata['modDate'] == content.PDF_MOD_DATE
        # The digest is a real hash accepted by the existing business manifest DTO.
        document_manifest = DocumentManifest(
            document_id=artifact['stable_id'],
            file_name=Path(artifact['path']).name,
            file_sha256=artifact['sha256'],
            parser_version=builder.PDF_PARSER_VERSION,
            page_count=artifact['pages'],
            status='parsed',
        )
        assert document_manifest.file_sha256 == artifact['sha256']


def test_public_passages_share_entities_and_preserve_page_locators(
    built_fixtures: tuple[Path, dict],
) -> None:
    output_dir, manifest = built_fixtures
    texts: dict[str, str] = {}

    for artifact_id in ('gallery-plaque', 'archive-note'):
        artifact = _artifact(manifest, artifact_id)
        pages = _parse_pdf(
            _artifact_bytes(output_dir, manifest, artifact_id), artifact['stable_id']
        )
        assert [page.page_number for page in pages] == [1]
        assert pages[0].ocr_status == 'not_required'
        assert pages[0].image_status == 'not_applicable'
        texts[artifact_id] = pages[0].text

    normalized_texts = [' '.join(text.split()) for text in texts.values()]
    for entity in content.SHARED_ENTITIES:
        assert all(entity in text for text in normalized_texts)

    for artifact_id in ('gallery-plaque', 'archive-note'):
        artifact = _artifact(manifest, artifact_id)
        pages = _parse_pdf(
            _artifact_bytes(output_dir, manifest, artifact_id), artifact['stable_id']
        )
        blocks = source_blocks_from_pages(pages)
        assert blocks
        assert all(block.block_type != 'boilerplate' for block in blocks)
        chunks = chunk_pages(pages, scope=SCOPE, parser_version=PARSER_VERSION)
        assert chunks
        assert all(chunk.document_id == artifact['stable_id'] for chunk in chunks)
        assert all(chunk.page_start == chunk.page_end == 1 for chunk in chunks)
        assert all(
            locator.page_start == locator.page_end == 1
            for chunk in chunks
            for locator in chunk.source_locators
        )
        assert all(chunk.text_sha256 == sha256_bytes(chunk.text.encode()) for chunk in chunks)


def test_ruled_table_preserves_table_and_row_locators(
    built_fixtures: tuple[Path, dict],
) -> None:
    output_dir, manifest = built_fixtures
    artifact = _artifact(manifest, 'collection-transfer-ledger')
    pages = _parse_pdf(
        _artifact_bytes(output_dir, manifest, 'collection-transfer-ledger'),
        artifact['stable_id'],
    )

    table_items = [item for item in pages[0].layout_items if item.kind == 'table_row']
    assert len(table_items) == len(content.TABLE_ROWS)
    assert {item.table_index for item in table_items} == {0}
    assert [item.row_index for item in table_items] == list(range(len(content.TABLE_ROWS)))
    assert 'Meridian Prism' in table_items[2].text
    assert 'fragile' in table_items[2].text
    assert not any('Meridian Prism' in text for text in pages[0].text_blocks)

    blocks = source_blocks_from_pages(pages)
    assert blocks
    assert all(block.block_type != 'boilerplate' for block in blocks)
    table_blocks = [block for block in blocks if block.block_type == 'table_row']
    assert len(table_blocks) == len(content.TABLE_ROWS)
    assert all(block.locator.kind == 'table_row' for block in table_blocks)
    assert all(block.locator.page_start == block.locator.page_end == 1 for block in table_blocks)
    assert {block.locator.table_index for block in table_blocks} == {0}
    assert [block.locator.row_index for block in table_blocks] == list(
        range(len(content.TABLE_ROWS))
    )

    chunks = chunk_pages(pages, scope=SCOPE, parser_version=PARSER_VERSION)
    table_chunks = [
        chunk
        for chunk in chunks
        if any(locator.kind == 'table_row' for locator in chunk.source_locators)
    ]
    assert table_chunks
    assert all(
        locator.page_start == locator.page_end == 1
        for chunk in table_chunks
        for locator in chunk.source_locators
        if locator.kind == 'table_row'
    )
    assert all(any(block.text in chunk.text for chunk in chunks) for block in table_blocks)


def test_labeled_chart_keeps_labels_and_detects_visual_content(
    built_fixtures: tuple[Path, dict],
) -> None:
    output_dir, manifest = built_fixtures
    artifact = _artifact(manifest, 'visitor-chart')
    pdf_bytes = _artifact_bytes(output_dir, manifest, 'visitor-chart')
    pages = _parse_pdf(pdf_bytes, artifact['stable_id'])

    assert content.CHART_TITLE in pages[0].text
    for label, value in content.CHART_SERIES:
        assert label in pages[0].text
        assert f'{value:,}' in pages[0].text
    assert pages[0].image_status == 'unresolved'

    text, rendered_page, has_visual_content = PyMuPdfPageParser().render_page(pdf_bytes, 1)
    assert text.strip() == pages[0].text
    assert has_visual_content is True
    assert rendered_page.startswith(b'\x89PNG\r\n\x1a\n')
    blocks = source_blocks_from_pages(pages)
    assert blocks
    assert all(block.block_type != 'boilerplate' for block in blocks)


def test_raster_scan_has_no_selectable_text_and_stays_pending_without_ocr(
    built_fixtures: tuple[Path, dict],
) -> None:
    output_dir, manifest = built_fixtures
    artifact = _artifact(manifest, 'accession-scan')
    assert artifact['raster_only'] is True
    pdf_bytes = _artifact_bytes(output_dir, manifest, 'accession-scan')

    pages = _parse_pdf(pdf_bytes, artifact['stable_id'])
    assert len(pages) == 1
    page = pages[0]
    assert page.text == ''
    assert page.text_blocks == ()
    assert page.layout_items == ()
    assert page.ocr_status == 'pending'
    assert page.image_status == 'unresolved'
    assert page.enrichment_model_id is None

    text, rendered_page, has_visual_content = PyMuPdfPageParser().render_page(pdf_bytes, 1)
    assert text == ''
    assert has_visual_content is True
    assert rendered_page.startswith(b'\x89PNG\r\n\x1a\n')

    document = pymupdf.open(stream=pdf_bytes, filetype='pdf')
    try:
        assert document[0].get_text('text').strip() == ''
        assert document[0].get_fonts() == []
        assert document[0].get_images(full=True)
    finally:
        document.close()

    assert source_blocks_from_pages(pages) == []
    assert chunk_pages(pages, scope=SCOPE, parser_version=PARSER_VERSION) == []
    integrity = build_document_integrity_report(1, pages)
    assert integrity.structure_complete is True
    assert integrity.empty_text_pages == [1]
    assert integrity.unresolved_visual_pages == [1]
    assert integrity.visual_pages == [1]


def test_controlled_raster_response_is_bound_to_real_render_and_attributes_model(
    built_fixtures: tuple[Path, dict],
) -> None:
    output_dir, manifest = built_fixtures
    artifact = _artifact(manifest, 'accession-scan')
    pdf_bytes = _artifact_bytes(output_dir, manifest, 'accession-scan')

    _, rendered_page, _ = PyMuPdfPageParser().render_page(pdf_bytes, 1)
    enricher = ControlledRasterEnricher(
        expected_page_png_sha256=sha256_bytes(rendered_page),
        transcription=content.scan_transcription(),
        model_id=CONTROLLED_OCR_MODEL_ID,
    )
    pages = _parse_pdf(pdf_bytes, artifact['stable_id'], enricher)

    assert enricher.calls == 1
    page = pages[0]
    assert page.text == content.scan_transcription()
    assert page.ocr_status == 'completed'
    assert page.image_status == 'completed'
    assert page.enrichment_model_id == CONTROLLED_OCR_MODEL_ID

    blocks = source_blocks_from_pages(pages)
    assert blocks
    assert all(block.locator.enrichment_model_ids == (CONTROLLED_OCR_MODEL_ID,) for block in blocks)
    assert all(block.locator.page_start == block.locator.page_end == 1 for block in blocks)

    chunks = chunk_pages(pages, scope=SCOPE, parser_version=PARSER_VERSION)
    assert chunks
    assert all(chunk.enrichment_model_ids == (CONTROLLED_OCR_MODEL_ID,) for chunk in chunks)
    assert all(
        locator.page_start == locator.page_end == 1
        for chunk in chunks
        for locator in chunk.source_locators
    )
    assert ''.join(''.join(chunk.text.split()) for chunk in chunks) == ''.join(
        (content.scan_transcription() + '\n' + 'Accession slip with a typed border.').split()
    )


def test_scenario_requests_validate_with_server_dtos_and_reject_dangling_reference(
    built_fixtures: tuple[Path, dict],
) -> None:
    output_dir, manifest = built_fixtures

    template = ScenarioTemplateCreate.model_validate(
        _artifact_json(output_dir, manifest, 'scenario-template')
    )
    assert str(template.template_id) == content.SCENARIO_TEMPLATE_ID
    assert template.initial_situation['active_force_ids'] == [
        'catalog-team',
        'visitor-services',
    ]

    instance = ScenarioInstanceCreate.model_validate(
        _artifact_json(output_dir, manifest, 'scenario-instance')
    )
    assert instance.template_id == template.template_id
    assert instance.template_version == 1
    assert instance.graph_scope == 'public-fixtures-halcyon-ridge'

    rejected_artifact = _artifact(manifest, 'scenario-template-rejected-dangling-reference')
    assert rejected_artifact['expectation'] == 'rejected'
    with pytest.raises(ValueError, match='unknown force ids: restoration-team'):
        ScenarioTemplateCreate.model_validate(
            _artifact_json(output_dir, manifest, 'scenario-template-rejected-dangling-reference')
        )


def test_invented_fixture_facts_are_absent_from_prompt_templates() -> None:
    prompts_root = Path(graphiti_core.__file__).parent / 'prompts'
    invented_phrases = (*content.SHARED_ENTITIES, 'Aurora Clock', 'Tidal Orrery')
    violations = [
        f'{path.relative_to(prompts_root).as_posix()}: {phrase}'
        for path in sorted(prompts_root.rglob('*.py'))
        for phrase in invented_phrases
        if phrase in path.read_text(encoding='utf-8')
    ]
    assert violations == []
