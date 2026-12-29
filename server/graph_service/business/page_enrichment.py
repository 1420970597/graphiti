from __future__ import annotations

import base64
import json
import math
from functools import lru_cache
from typing import Literal, cast

from business_core.documents import (
    MAX_VISUAL_DESCRIPTIONS_PER_PAGE,
    VISUAL_DESCRIPTION_KINDS,
    PageContent,
    PageRegionLocator,
    PageVisualDescription,
    sha256_bytes,
)
from openai import OpenAI

PAGE_VISION_MODEL_VERSION = 'page-vision-regions-v1'
VISION_DESCRIPTION_INVALID_ERROR = 'vision model returned invalid visual descriptions'


def _parse_visual_description_region(value: object) -> PageRegionLocator:
    if isinstance(value, dict):
        if not all(key in value for key in ('left', 'top', 'right', 'bottom')):
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR)
        try:
            return PageRegionLocator(
                left=value['left'],
                top=value['top'],
                right=value['right'],
                bottom=value['bottom'],
            )
        except (TypeError, ValueError) as error:
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR) from error
    if isinstance(value, list | tuple) and len(value) == 4:
        try:
            return PageRegionLocator(
                left=value[0],
                top=value[1],
                right=value[2],
                bottom=value[3],
            )
        except (TypeError, ValueError) as error:
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR) from error
    raise ValueError(VISION_DESCRIPTION_INVALID_ERROR)


def _parse_visual_descriptions(
    raw: object,
    *,
    model_id: str,
    model_version: str,
    source_sha256: str,
) -> tuple[PageVisualDescription, ...]:
    if not isinstance(raw, list) or len(raw) > MAX_VISUAL_DESCRIPTIONS_PER_PAGE:
        raise ValueError(VISION_DESCRIPTION_INVALID_ERROR)
    descriptions: list[PageVisualDescription] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR)
        kind = item.get('kind')
        description = item.get('description')
        confidence = item.get('confidence')
        if (
            not isinstance(kind, str)
            or kind not in VISUAL_DESCRIPTION_KINDS
            or not isinstance(description, str)
            or isinstance(confidence, bool)
            or not isinstance(confidence, int | float)
        ):
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR)
        try:
            numeric_confidence = float(confidence)
        except OverflowError:
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR) from None
        if not math.isfinite(numeric_confidence) or not 0 <= numeric_confidence <= 1:
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR)
        region = _parse_visual_description_region(item.get('region'))
        try:
            descriptions.append(
                PageVisualDescription(
                    kind=cast(Literal['image', 'chart', 'caption'], kind),
                    description=description,
                    region=region,
                    model_id=model_id,
                    model_version=model_version,
                    confidence=numeric_confidence,
                    source_sha256=source_sha256,
                )
            )
        except (TypeError, ValueError) as error:
            raise ValueError(VISION_DESCRIPTION_INVALID_ERROR) from error
    return tuple(descriptions)


def validate_page_enrichment_result(
    result: PageContent,
    *,
    document_id: str,
    page_number: int,
    model_id: str,
    page_png: bytes,
) -> None:
    """Reject vision results whose configured provenance or source hash is wrong."""

    if result.document_id != document_id or result.page_number != page_number:
        raise ValueError('vision result does not match the requested document page')
    if result.enrichment_model_id != model_id:
        raise ValueError('vision result is missing configured model provenance')
    source_sha256 = sha256_bytes(page_png)
    if result.image_source_sha256 is not None and result.image_source_sha256 != source_sha256:
        raise ValueError('vision result source hash does not match the rendered page image')
    for description in result.visual_descriptions:
        if description.model_id != model_id:
            raise ValueError('vision result description model does not match configured model')
        if description.source_sha256 != source_sha256:
            raise ValueError(
                'vision result description source hash does not match the rendered page image'
            )


@lru_cache(maxsize=2)
def _create_client(api_key: str, base_url: str | None) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url, timeout=90, max_retries=2)


def _normalized_match_sequence(text: str) -> tuple[str, list[int]]:
    """Return a whitespace/case-insensitive sequence and original character positions."""

    characters: list[str] = []
    positions: list[int] = []
    for index, character in enumerate(text):
        if character.isspace():
            continue
        for lowered in character.lower():
            characters.append(lowered)
            positions.append(index)
    return ''.join(characters), positions


def _is_word_character(character: str) -> bool:
    """Treat Latin-like word characters as boundaries while allowing CJK overlaps."""

    code_point = ord(character)
    if (
        0x2E80 <= code_point <= 0x9FFF
        or 0xAC00 <= code_point <= 0xD7AF
        or 0xF900 <= code_point <= 0xFAFF
    ):
        return False
    return character.isalnum() or character == '_'


def _suffix_prefix_overlap_candidates(first: str, second: str) -> list[int]:
    """Return all prefix lengths of second that match a suffix of first, longest first."""

    if not first or not second:
        return []
    combined = f'{second}\x00{first}'
    prefix_lengths = [0] * len(combined)
    for index in range(1, len(combined)):
        matched = prefix_lengths[index - 1]
        while matched and combined[index] != combined[matched]:
            matched = prefix_lengths[matched - 1]
        if combined[index] == combined[matched]:
            matched += 1
        prefix_lengths[index] = matched

    candidates: list[int] = []
    length = min(prefix_lengths[-1], len(first), len(second))
    while length:
        candidates.append(length)
        length = prefix_lengths[length - 1]
    return candidates


def _is_match_boundary(text: str, positions: list[int], index: int) -> bool:
    if index == 0 or index == len(positions):
        return True
    left, right = positions[index - 1], positions[index]
    if left == right:
        return False  # A single character expanded when lowercased.
    if right - left > 1:
        return True  # The normalization removed intervening whitespace.
    before, after = text[left], text[right]
    if _is_word_character(before) and _is_word_character(after):
        return False
    if after.isdecimal() and before in '.,，．+-＋－−':
        return False
    if before.isdecimal():
        if after in '%％‰':
            return False
        if after in '.,，．' and text[right + 1 : right + 2].isdecimal():
            return False
    return True


def _boundary_preserving_occurrence(
    container_text: str,
    container: str,
    container_positions: list[int],
    needle: str,
) -> tuple[int, int] | None:
    start = container.find(needle)
    while start != -1:
        end = start + len(needle)
        if _is_match_boundary(container_text, container_positions, start) and _is_match_boundary(
            container_text, container_positions, end
        ):
            return start, end
        start = container.find(needle, start + 1)
    return None


def _merge_page_text(extracted_text: str, ocr_text: str) -> str:
    """Append OCR text while removing overlap with already extracted selectable text."""

    extracted = extracted_text.strip()
    ocr = ocr_text.strip()
    if not extracted:
        return ocr
    if not ocr or extracted == ocr:
        return extracted

    extracted_normalized, extracted_positions = _normalized_match_sequence(extracted)
    ocr_normalized, ocr_positions = _normalized_match_sequence(ocr)
    if not extracted_normalized:
        return ocr
    if not ocr_normalized:
        return extracted
    if _boundary_preserving_occurrence(
        extracted, extracted_normalized, extracted_positions, ocr_normalized
    ):
        return extracted
    extracted_occurrence = _boundary_preserving_occurrence(
        ocr,
        ocr_normalized,
        ocr_positions,
        extracted_normalized,
    )
    if extracted_occurrence is not None:
        occurrence_start, occurrence_end = extracted_occurrence
        before = ocr[: ocr_positions[occurrence_start]].strip() if occurrence_start > 0 else ''
        after = (
            ocr[ocr_positions[occurrence_end - 1] + 1 :].strip()
            if occurrence_end < len(ocr_positions)
            else ''
        )
        if occurrence_start == 0:
            return f'{extracted}\n{after}' if after else extracted
        extras = '\n'.join(part for part in (before, after) if part)
        return f'{extracted}\n{extras}' if extras else extracted

    for overlap in _suffix_prefix_overlap_candidates(extracted_normalized, ocr_normalized):
        extracted_start = len(extracted_positions) - overlap
        if not (
            _is_match_boundary(extracted, extracted_positions, extracted_start)
            and _is_match_boundary(ocr, ocr_positions, overlap)
        ):
            continue
        if overlap >= len(ocr_positions):
            return extracted
        remainder = ocr[ocr_positions[overlap - 1] + 1 :].lstrip()
        return f'{extracted}\n{remainder}' if remainder else extracted
    return f'{extracted}\n{ocr}'


class OpenAICompatiblePageEnricher:
    """Transcribe and describe one source page using a configured vision-capable model."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None,
        model_id: str,
        model_version: str = PAGE_VISION_MODEL_VERSION,
    ) -> None:
        version = model_version.strip()
        if not version:
            raise ValueError('model_version must not be blank')
        self.client = _create_client(api_key, base_url)
        self.model_id = model_id
        self.model_version = version

    def enrich(
        self,
        *,
        document_id: str,
        page_number: int,
        extracted_text: str,
        page_png: bytes,
        has_embedded_images: bool,
    ) -> PageContent:
        if not page_png:
            raise ValueError('a rendered page image is required')
        image_data = base64.b64encode(page_png).decode('ascii')
        response = self.client.chat.completions.create(
            model=self.model_id,
            temperature=0,
            response_format={'type': 'json_object'},
            messages=[
                {
                    'role': 'system',
                    'content': (
                        'Accurately transcribe visible text and describe only clearly visible '
                        'non-textual information in the supplied public-source book page. '
                        'Preserve names, numbers, units, labels, and uncertainty. Do not infer '
                        'missing content, add advice, or produce operational instructions. '
                        'Return one JSON object with string key ocr_text, numeric confidence '
                        'from 0 to 1, and visual_descriptions as a list of accepted objects for '
                        'clearly visible images, charts, or captions. Each visual description '
                        'object must contain kind ("image", "chart", or "caption"), description, '
                        'numeric confidence from 0 to 1, and region as an object with numeric '
                        'left, top, right, bottom fractions of the displayed page in [0,1] '
                        '(top-left origin, left < right, top < bottom). Use an empty list when '
                        'no visual region qualifies.'
                    ),
                },
                {
                    'role': 'user',
                    'content': [
                        {
                            'type': 'text',
                            'text': (
                                f'Document ID: {document_id}; page: {page_number}; '
                                f'contains image or vector content: {has_embedded_images}.\n'
                                'Selectable text already extracted from this page follows. '
                                'Transcribe missing visible text and retain relevant diagram '
                                f'labels.\n{extracted_text[:12000]}'
                            ),
                        },
                        {
                            'type': 'image_url',
                            'image_url': {'url': f'data:image/png;base64,{image_data}'},
                        },
                    ],
                },
            ],
        )
        content = response.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError('vision model returned an empty response')
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError('vision model response must be a JSON object')
        ocr_text = payload.get('ocr_text')
        structured_present = 'visual_descriptions' in payload
        image_description = payload.get('image_description', '' if structured_present else None)
        confidence = payload.get('confidence')
        if not isinstance(ocr_text, str) or not isinstance(image_description, str):
            raise ValueError('vision model response is missing required text fields')
        if isinstance(confidence, bool) or not isinstance(confidence, int | float):
            raise ValueError('vision model response has an invalid confidence value')
        try:
            numeric_page_confidence = float(confidence)
        except OverflowError:
            raise ValueError('vision model response has an invalid confidence value') from None
        if not math.isfinite(numeric_page_confidence):
            raise ValueError('vision model response has an invalid confidence value')
        if not 0 <= numeric_page_confidence <= 1:
            raise ValueError('vision model confidence must be between 0 and 1')

        source_sha256 = sha256_bytes(page_png)
        descriptions = (
            _parse_visual_descriptions(
                payload.get('visual_descriptions'),
                model_id=self.model_id,
                model_version=self.model_version,
                source_sha256=source_sha256,
            )
            if structured_present
            else ()
        )
        if not descriptions and image_description.strip():
            try:
                legacy_region = PageRegionLocator(left=0, top=0, right=1, bottom=1)
                descriptions = (
                    PageVisualDescription(
                        kind='image',
                        description=image_description,
                        region=legacy_region,
                        model_id=self.model_id,
                        model_version=self.model_version,
                        confidence=numeric_page_confidence,
                        source_sha256=source_sha256,
                    ),
                )
            except (TypeError, ValueError) as error:
                raise ValueError(VISION_DESCRIPTION_INVALID_ERROR) from error

        description = '\n'.join(item.description for item in descriptions)
        if not ocr_text.strip() and not description:
            raise ValueError('vision model returned an empty response')

        combined_text = _merge_page_text(extracted_text, ocr_text)
        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=combined_text,
            # An image-only page with an actual visual description is resolved even when
            # OCR finds no selectable or recognizable text. Without a description, keep
            # the page unresolved/failed so ingestion remains blocked.
            ocr_status='completed' if combined_text or description else 'failed',
            ocr_confidence=numeric_page_confidence,
            image_status=(
                'completed'
                if description
                else 'unresolved'
                if has_embedded_images
                else 'not_applicable'
            ),
            image_description=description,
            enrichment_model_id=self.model_id,
            enrichment_model_version=self.model_version,
            image_source_sha256=source_sha256,
            visual_descriptions=descriptions,
        )
