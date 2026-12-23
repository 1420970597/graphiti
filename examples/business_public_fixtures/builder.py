"""Offline deterministic builder for the public synthetic business fixtures.

Every PDF is rendered with PyMuPDF from the authored source in ``content.py``.
Fixed metadata and fixed trailer IDs keep repeated builds byte-identical, and
the manifest declares each artifact's source and SHA-256 digest. The builder
performs no network, model, OCR, graph, or database calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pymupdf

from examples.business_public_fixtures import content

OUTPUT_MANIFEST_NAME = 'manifest.json'
DEFAULT_OUTPUT_DIR = Path('output/business_public_fixtures')
PDF_PARSER_CONTRACT = 'business_core.parsers.PyMuPdfPageParser'
PDF_PARSER_VERSION = 'pymupdf-public-fixtures-v1'
SCAN_RENDER_SCALE = 2

_TABLE_X = 64
_TABLE_TOP = 132
_TABLE_ROW_HEIGHT = 24
_TABLE_COLUMN_WIDTHS = (150, 110, 60, 100)
_CHART_LEFT = 90
_CHART_BASELINE = 520
_CHART_HEIGHT = 300
_CHART_BAR_WIDTH = 60
_CHART_BAR_GAP = 50


def canonical_json(value: Any) -> str:
    """Return the stable JSON encoding used for source declarations."""

    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_sha256(value: Any) -> str:
    return sha256_bytes(canonical_json(value).encode('utf-8'))


def _new_page() -> tuple[pymupdf.Document, pymupdf.Page]:
    document = pymupdf.open()
    page = document.new_page(width=content.PDF_PAGE_WIDTH, height=content.PDF_PAGE_HEIGHT)
    return document, page


def _set_metadata(document: pymupdf.Document, title: str) -> None:
    document.set_metadata(
        {
            'title': title,
            'author': content.PDF_AUTHOR,
            'subject': 'Public synthetic business fixture',
            'keywords': 'synthetic, public fixture, fictional institution',
            'creator': content.PDF_CREATOR,
            'producer': content.PDF_CREATOR,
            'creationDate': content.PDF_CREATION_DATE,
            'modDate': content.PDF_MOD_DATE,
        }
    )


def _save(document: pymupdf.Document) -> bytes:
    # no_new_id keeps the trailer /ID stable; otherwise every build differs.
    data = document.tobytes(garbage=3, deflate=True, no_new_id=True)
    document.close()
    return data


def _insert_lines(
    page: pymupdf.Page,
    lines: tuple[str, ...],
    *,
    x: float,
    y: float,
    fontsize: float = 11,
    line_height: float = 17,
    fontname: str = 'helv',
) -> float:
    for line in lines:
        if line:
            page.insert_text((x, y), line, fontsize=fontsize, fontname=fontname)
        y += line_height
    return y


def _insert_paragraph(
    page: pymupdf.Page,
    paragraph: str,
    *,
    x: float,
    y: float,
    width: float,
    fontsize: float = 11,
) -> float:
    """Wrap one paragraph inside a text box and return the next free baseline."""

    box_height = 400
    rect = pymupdf.Rect(x, y, x + width, y + box_height)
    leftover = page.insert_textbox(rect, paragraph, fontsize=fontsize, fontname='helv')
    if leftover < 0:
        raise ValueError(f'paragraph does not fit on the page at y={y}')
    return y + (box_height - leftover) + 14


def render_passage(title: str, heading: str, paragraphs: tuple[str, ...]) -> bytes:
    document, page = _new_page()
    _set_metadata(document, title)
    page.insert_text((64, 72), 'HALCYON RIDGE OBSERVATORY', fontsize=15, fontname='hebo')
    page.insert_text((64, 96), heading, fontsize=10, fontname='heit')
    y = 128.0
    for paragraph in paragraphs:
        y = _insert_paragraph(page, paragraph, x=64, y=y, width=467)
    page.insert_text(
        (64, content.PDF_PAGE_HEIGHT - 48),
        'Synthetic fixture - the institution and people are invented.',
        fontsize=8,
        fontname='heit',
    )
    return _save(document)


def render_table() -> bytes:
    document, page = _new_page()
    _set_metadata(document, content.TABLE_TITLE)
    page.insert_text((64, 72), content.TABLE_TITLE, fontsize=14, fontname='hebo')
    page.insert_text(
        (64, 100),
        'Fictional collection rows; the grid is drawn as ruled lines.',
        fontsize=9,
        fontname='heit',
    )
    rows = (content.TABLE_HEADER, *content.TABLE_ROWS)
    x_positions = [_TABLE_X]
    for width in _TABLE_COLUMN_WIDTHS:
        x_positions.append(x_positions[-1] + width)
    for row_index, row in enumerate(rows):
        top = _TABLE_TOP + row_index * _TABLE_ROW_HEIGHT
        for column_index, cell in enumerate(row):
            page.insert_text(
                (x_positions[column_index] + 4, top + 16),
                cell,
                fontsize=9,
                fontname='hebo' if row_index == 0 else 'helv',
            )
    table_bottom = _TABLE_TOP + len(rows) * _TABLE_ROW_HEIGHT
    table_right = x_positions[-1]
    for row_index in range(len(rows) + 1):
        y = _TABLE_TOP + row_index * _TABLE_ROW_HEIGHT
        page.draw_line((_TABLE_X, y), (table_right, y))
    for x in x_positions:
        page.draw_line((x, _TABLE_TOP), (x, table_bottom))
    _insert_paragraph(
        page,
        content.TABLE_NOTE,
        x=64,
        y=table_bottom + 36,
        width=467,
        fontsize=10,
    )
    page.insert_text(
        (64, content.PDF_PAGE_HEIGHT - 48),
        'Synthetic fixture - no real collection is described.',
        fontsize=8,
        fontname='heit',
    )
    return _save(document)


def render_chart() -> bytes:
    document, page = _new_page()
    _set_metadata(document, content.CHART_TITLE)
    page.insert_text((64, 72), content.CHART_TITLE, fontsize=13, fontname='hebo')
    max_value = max(value for _, value in content.CHART_SERIES)
    for index, (label, value) in enumerate(content.CHART_SERIES):
        left = _CHART_LEFT + index * (_CHART_BAR_WIDTH + _CHART_BAR_GAP)
        height = round(_CHART_HEIGHT * value / max_value)
        page.draw_rect(
            pymupdf.Rect(left, _CHART_BASELINE - height, left + _CHART_BAR_WIDTH, _CHART_BASELINE),
            color=(0, 0, 0),
            fill=(0.75, 0.83, 0.9),
        )
        page.insert_text((left + 6, _CHART_BASELINE - height - 8), f'{value:,}', fontsize=10)
        page.insert_text((left + 16, _CHART_BASELINE + 18), label, fontsize=11)
    page.draw_line(
        (_CHART_LEFT - 10, _CHART_BASELINE),
        (
            _CHART_LEFT + len(content.CHART_SERIES) * (_CHART_BAR_WIDTH + _CHART_BAR_GAP),
            _CHART_BASELINE,
        ),
    )
    page.insert_text(
        (64, _CHART_BASELINE + 48),
        'Vertical axis: visitors per quarter.',
        fontsize=9,
        fontname='heit',
    )
    _insert_paragraph(
        page,
        content.CHART_CAPTION,
        x=64,
        y=_CHART_BASELINE + 70,
        width=467,
        fontsize=9,
    )
    return _save(document)


def render_scan_raster() -> bytes:
    """Render the authored scan lines to the PNG that becomes the scanned page."""

    document, page = _new_page()
    page.insert_text((60, 80), content.SCAN_LINES[0], fontsize=18, fontname='hebo')
    _insert_lines(page, content.SCAN_LINES[1:], x=60, y=130, fontsize=12, line_height=28)
    pixmap = page.get_pixmap(
        matrix=pymupdf.Matrix(SCAN_RENDER_SCALE, SCAN_RENDER_SCALE),
        alpha=False,
    )
    png = pixmap.tobytes('png')
    document.close()
    return png


def render_raster_scan() -> bytes:
    """Embed the rendered raster as the only page content, with no text layer."""

    png = render_scan_raster()
    document, page = _new_page()
    _set_metadata(document, content.SCAN_TITLE)
    page.insert_image(page.rect, stream=png)
    return _save(document)


def _artifact(
    *,
    artifact_id: str,
    path: str,
    media_type: str,
    data: bytes,
    source_id: str,
    source_value: Any,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    artifact: dict[str, Any] = {
        'id': artifact_id,
        'stable_id': f'public-fixture:{content.FIXTURE_SET_ID}:{artifact_id}',
        'path': path,
        'media_type': media_type,
        'bytes': len(data),
        'sha256': sha256_bytes(data),
        'source': {
            'id': source_id,
            'sha256': source_sha256(source_value),
            'declaration': content.SOURCE_DECLARATION,
        },
    }
    if extra:
        artifact.update(extra)
    return artifact


def _request_entries() -> list[tuple[dict[str, Any], bytes]]:
    requests = (
        (
            'scenario-template',
            'requests/scenario_template.json',
            'graph_service.business.models.ScenarioTemplateCreate',
            'content.SCENARIO_TEMPLATE',
            content.SCENARIO_TEMPLATE,
            'accepted',
        ),
        (
            'scenario-instance',
            'requests/scenario_instance.json',
            'graph_service.business.models.ScenarioInstanceCreate',
            'content.SCENARIO_INSTANCE',
            content.SCENARIO_INSTANCE,
            'accepted',
        ),
        (
            'scenario-template-rejected-dangling-reference',
            'requests/scenario_template_rejected_dangling_reference.json',
            'graph_service.business.models.ScenarioTemplateCreate',
            'content.SCENARIO_TEMPLATE_REJECTED_DANGLING_REFERENCE',
            content.SCENARIO_TEMPLATE_REJECTED_DANGLING_REFERENCE,
            'rejected',
        ),
    )
    entries: list[tuple[dict[str, Any], bytes]] = []
    for artifact_id, path, dto, source_id, request, expectation in requests:
        data = (json.dumps(request, ensure_ascii=False, indent=2, sort_keys=True) + '\n').encode(
            'utf-8'
        )
        entries.append(
            (
                _artifact(
                    artifact_id=artifact_id,
                    path=path,
                    media_type='application/json',
                    data=data,
                    source_id=source_id,
                    source_value=request,
                    extra={'dto': dto, 'expectation': expectation},
                ),
                data,
            )
        )
    return entries


def _write_outputs(destination: Path, payloads: dict[str, bytes]) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    unexpected = sorted(
        path.relative_to(destination).as_posix()
        for path in destination.rglob('*')
        if path.is_file() and path.relative_to(destination).as_posix() not in payloads
    )
    if unexpected:
        raise FileExistsError(
            f'{destination} contains files outside the fixture set: {", ".join(unexpected)}'
        )
    for relative_path in sorted(payloads):
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payloads[relative_path])


def build_fixture_set(output_dir: str | Path) -> dict[str, Any]:
    """Render every artifact into ``output_dir`` and return the manifest."""

    payloads: dict[str, bytes] = {}
    artifacts: list[dict[str, Any]] = []

    pdf_renderers = (
        (
            'gallery-plaque',
            'documents/gallery_plaque.pdf',
            'content.GALLERY_PLAQUE_PARAGRAPHS',
            lambda: render_passage(
                content.GALLERY_PLAQUE_TITLE,
                content.GALLERY_PLAQUE_HEADING,
                content.GALLERY_PLAQUE_PARAGRAPHS,
            ),
            {
                'title': content.GALLERY_PLAQUE_TITLE,
                'heading': content.GALLERY_PLAQUE_HEADING,
                'paragraphs': content.GALLERY_PLAQUE_PARAGRAPHS,
            },
        ),
        (
            'archive-note',
            'documents/archive_note.pdf',
            'content.ARCHIVE_NOTE_PARAGRAPHS',
            lambda: render_passage(
                content.ARCHIVE_NOTE_TITLE,
                content.ARCHIVE_NOTE_HEADING,
                content.ARCHIVE_NOTE_PARAGRAPHS,
            ),
            {
                'title': content.ARCHIVE_NOTE_TITLE,
                'heading': content.ARCHIVE_NOTE_HEADING,
                'paragraphs': content.ARCHIVE_NOTE_PARAGRAPHS,
            },
        ),
        (
            'collection-transfer-ledger',
            'documents/collection_transfer_ledger.pdf',
            'content.TABLE_ROWS',
            render_table,
            {
                'title': content.TABLE_TITLE,
                'header': content.TABLE_HEADER,
                'rows': content.TABLE_ROWS,
                'note': content.TABLE_NOTE,
            },
        ),
        (
            'visitor-chart',
            'documents/visitor_chart.pdf',
            'content.CHART_SERIES',
            render_chart,
            {
                'title': content.CHART_TITLE,
                'series': content.CHART_SERIES,
                'caption': content.CHART_CAPTION,
            },
        ),
        (
            'accession-scan',
            'documents/accession_scan.pdf',
            'content.SCAN_LINES',
            render_raster_scan,
            {
                'title': content.SCAN_TITLE,
                'lines': content.SCAN_LINES,
                'render_scale': SCAN_RENDER_SCALE,
            },
        ),
    )
    for artifact_id, path, source_id, render, source_value in pdf_renderers:
        data = render()
        payloads[path] = data
        extra: dict[str, Any] = {
            'pages': 1,
            'parser_contract': PDF_PARSER_CONTRACT,
            'parser_version': PDF_PARSER_VERSION,
        }
        if artifact_id == 'accession-scan':
            extra['raster_only'] = True
        artifacts.append(
            _artifact(
                artifact_id=artifact_id,
                path=path,
                media_type='application/pdf',
                data=data,
                source_id=source_id,
                source_value=source_value,
                extra=extra,
            )
        )

    for declaration, data in _request_entries():
        payloads[declaration['path']] = data
        artifacts.append(declaration)

    manifest: dict[str, Any] = {
        'fixture_set': {
            'id': content.FIXTURE_SET_ID,
            'title': content.FIXTURE_SET_TITLE,
            'schema_version': content.FIXTURE_SET_SCHEMA_VERSION,
            'source_declaration': content.SOURCE_DECLARATION,
            'shared_entities': list(content.SHARED_ENTITIES),
            'pdf_metadata': {
                'author': content.PDF_AUTHOR,
                'creator': content.PDF_CREATOR,
                'creation_date': content.PDF_CREATION_DATE,
                'modification_date': content.PDF_MOD_DATE,
            },
        },
        'artifacts': artifacts,
    }
    payloads[OUTPUT_MANIFEST_NAME] = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    ).encode('utf-8')
    _write_outputs(Path(output_dir), payloads)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            'Render the public synthetic business fixtures and their manifest '
            'declarations without network or model access.'
        )
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f'Ignored output directory (default: {DEFAULT_OUTPUT_DIR})',
    )
    args = parser.parse_args(argv)
    manifest = build_fixture_set(args.output_dir)
    artifacts = manifest['artifacts']
    print(f'Wrote {len(artifacts)} artifacts and {OUTPUT_MANIFEST_NAME} to {args.output_dir}')
    for artifact in artifacts:
        print(f'  {artifact["sha256"][:16]}  {artifact["path"]}')
    return 0
