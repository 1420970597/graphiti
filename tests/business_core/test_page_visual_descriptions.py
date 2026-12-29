from typing import Any

import pytest
from pydantic import ValidationError

from business_core.documents import (
    MAX_VISUAL_DESCRIPTIONS_PER_PAGE,
    PageContent,
    PageRegionLocator,
    PageVisualDescription,
    sha256_bytes,
)

SOURCE_SHA256 = 'a' * 64


def _description(**overrides: Any) -> PageVisualDescription:
    values: dict[str, Any] = {
        'kind': 'chart',
        'description': '  A chart shows two labeled axes.  ',
        'region': PageRegionLocator(left=0.1, top=0.2, right=0.9, bottom=0.8),
        'model_id': 'vision-test-model',
        'model_version': 'page-vision-regions-v1',
        'confidence': 0.91,
        'source_sha256': SOURCE_SHA256,
    }
    values.update(overrides)
    return PageVisualDescription(**values)


def test_page_region_locator_accepts_bounded_normalized_rectangles() -> None:
    full_page = PageRegionLocator(left=0, top=0, right=1, bottom=1)
    inset = PageRegionLocator(left=0.1, top=0.2, right=0.8, bottom=0.9)

    assert (full_page.left, full_page.top, full_page.right, full_page.bottom) == (0, 0, 1, 1)
    assert (inset.left, inset.top, inset.right, inset.bottom) == (0.1, 0.2, 0.8, 0.9)


@pytest.mark.parametrize(
    'values',
    [
        {'left': -0.1, 'top': 0, 'right': 1, 'bottom': 1},
        {'left': 0, 'top': 0, 'right': 1.1, 'bottom': 1},
        {'left': 0.5, 'top': 0, 'right': 0.5, 'bottom': 1},
        {'left': 0, 'top': 0.5, 'right': 1, 'bottom': 0.5},
        {'left': 0.8, 'top': 0, 'right': 0.2, 'bottom': 1},
        {'left': 0, 'top': 0.8, 'right': 1, 'bottom': 0.2},
        {'left': float('nan'), 'top': 0, 'right': 1, 'bottom': 1},
        {'left': 0, 'top': float('inf'), 'right': 1, 'bottom': 1},
        {'left': True, 'top': 0, 'right': 1, 'bottom': 1},
        {'left': '0', 'top': 0, 'right': 1, 'bottom': 1},
    ],
)
def test_page_region_locator_rejects_invalid_bounds(values: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PageRegionLocator(**values)


def test_page_visual_description_normalizes_text_and_preserves_provenance() -> None:
    description = _description(description='\x00  Labeled figure.  ')

    assert description.description == 'Labeled figure.'
    assert description.kind == 'chart'
    assert description.model_id == 'vision-test-model'
    assert description.model_version == 'page-vision-regions-v1'
    assert description.confidence == 0.91
    assert description.source_sha256 == SOURCE_SHA256


@pytest.mark.parametrize(
    'overrides',
    [
        {'kind': 'table'},
        {'description': '   '},
        {'description': 'x' * 4_001},
        {'model_id': ''},
        {'model_version': '  '},
        {'confidence': True},
        {'confidence': -0.01},
        {'confidence': 1.01},
        {'confidence': float('nan')},
        {'source_sha256': 'A' * 64},
        {'source_sha256': 'a' * 63},
    ],
)
def test_page_visual_description_rejects_invalid_provenance(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _description(**overrides)


def test_legacy_page_content_serialization_omits_new_default_fields() -> None:
    page = PageContent(document_id='book', page_number=1, text='Page text.')

    payload = page.model_dump(mode='json')

    assert 'visual_descriptions' not in payload
    assert 'enrichment_model_version' not in payload
    assert 'image_source_sha256' not in payload


def test_page_content_serializes_accepted_visual_descriptions_and_round_trips() -> None:
    description = _description()
    page = PageContent(
        document_id='book',
        page_number=1,
        text='Page text.',
        image_status='completed',
        image_description=description.description,
        enrichment_model_id='vision-test-model',
        enrichment_model_version='page-vision-regions-v1',
        image_source_sha256=SOURCE_SHA256,
        visual_descriptions=(description,),
    )

    payload = page.model_dump(mode='json')
    restored = PageContent.model_validate(payload)

    assert payload['enrichment_model_version'] == 'page-vision-regions-v1'
    assert payload['image_source_sha256'] == SOURCE_SHA256
    assert payload['visual_descriptions'] == [
        {
            'kind': 'chart',
            'description': 'A chart shows two labeled axes.',
            'region': {'left': 0.1, 'top': 0.2, 'right': 0.9, 'bottom': 0.8},
            'model_id': 'vision-test-model',
            'model_version': 'page-vision-regions-v1',
            'confidence': 0.91,
            'source_sha256': SOURCE_SHA256,
        }
    ]
    assert restored == page


@pytest.mark.parametrize(
    'update',
    [
        {'enrichment_model_id': 'other-model'},
        {'enrichment_model_version': 'other-version'},
        {'image_source_sha256': sha256_bytes(b'other-page')},
    ],
)
def test_page_content_rejects_mismatched_page_and_description_provenance(
    update: dict[str, Any],
) -> None:
    values: dict[str, Any] = {
        'document_id': 'book',
        'page_number': 1,
        'image_description': 'A chart.',
        'enrichment_model_id': 'vision-test-model',
        'enrichment_model_version': 'page-vision-regions-v1',
        'image_source_sha256': SOURCE_SHA256,
        'visual_descriptions': (_description(),),
    }
    values.update(update)
    with pytest.raises(ValidationError):
        PageContent(**values)


def test_page_content_bounds_visual_description_count() -> None:
    descriptions = tuple(_description() for _ in range(MAX_VISUAL_DESCRIPTIONS_PER_PAGE))

    page = PageContent(document_id='book', page_number=1, visual_descriptions=descriptions)
    assert len(page.visual_descriptions) == MAX_VISUAL_DESCRIPTIONS_PER_PAGE

    with pytest.raises(ValidationError):
        PageContent(
            document_id='book',
            page_number=1,
            visual_descriptions=descriptions + (_description(),),
        )
