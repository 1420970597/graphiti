from __future__ import annotations

import base64
import json
from functools import lru_cache

from business_core.documents import PageContent
from openai import OpenAI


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


def _overlap_preserves_boundaries(
    extracted: str,
    extracted_positions: list[int],
    ocr: str,
    ocr_positions: list[int],
    overlap: int,
) -> bool:
    extracted_start_normalized = len(extracted_positions) - overlap
    if extracted_start_normalized < 0 or extracted_start_normalized >= len(extracted_positions):
        return False
    extracted_start = extracted_positions[extracted_start_normalized]
    ocr_end = ocr_positions[overlap - 1]

    if extracted_start > 0:
        previous_character = extracted[extracted_start - 1]
        matched_character = extracted[extracted_start]
        if _is_word_character(previous_character) and _is_word_character(matched_character):
            return False
    if ocr_end + 1 < len(ocr):
        matched_character = ocr[ocr_end]
        next_character = ocr[ocr_end + 1]
        if _is_word_character(matched_character) and _is_word_character(next_character):
            return False
    return True


def _boundary_preserving_occurrence(
    container_text: str,
    container: str,
    container_positions: list[int],
    needle: str,
) -> tuple[int, int] | None:
    """Return a normalized occurrence of needle whose edges keep word boundaries."""

    if not needle:
        return None
    start = container.find(needle)
    while start != -1:
        end = start + len(needle)
        starts_at_boundary = start == 0 or not (
            _is_word_character(container_text[container_positions[start] - 1])
            and _is_word_character(container_text[container_positions[start]])
        )
        ends_at_boundary = end == len(container) or not (
            _is_word_character(container_text[container_positions[end - 1]])
            and _is_word_character(container_text[container_positions[end - 1] + 1])
        )
        if starts_at_boundary and ends_at_boundary:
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
        if not _overlap_preserves_boundaries(
            extracted,
            extracted_positions,
            ocr,
            ocr_positions,
            overlap,
        ):
            continue
        if overlap >= len(ocr_positions):
            return extracted
        remainder = ocr[ocr_positions[overlap - 1] + 1 :].lstrip()
        return f'{extracted}\n{remainder}' if remainder else extracted
    return f'{extracted}\n{ocr}'


class OpenAICompatiblePageEnricher:
    """Transcribe and describe one source page using a configured vision-capable model."""

    def __init__(self, *, api_key: str, base_url: str | None, model_id: str) -> None:
        self.client = _create_client(api_key, base_url)
        self.model_id = model_id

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
                        'Return one JSON object with string keys ocr_text, image_description, '
                        'and numeric confidence from 0 to 1.'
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
        ocr_text = payload.get('ocr_text')
        image_description = payload.get('image_description')
        confidence = payload.get('confidence')
        if not isinstance(ocr_text, str) or not isinstance(image_description, str):
            raise ValueError('vision model response is missing required text fields')
        if isinstance(confidence, bool) or not isinstance(confidence, int | float):
            raise ValueError('vision model response has an invalid confidence value')
        if not 0 <= confidence <= 1:
            raise ValueError('vision model confidence must be between 0 and 1')

        if not ocr_text.strip() and not image_description.strip():
            raise ValueError('vision model returned an empty response')

        combined_text = _merge_page_text(extracted_text, ocr_text)
        description = image_description.strip()
        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=combined_text,
            # An image-only page with an actual visual description is resolved even when
            # OCR finds no selectable or recognizable text. Without a description, keep
            # the page unresolved/failed so ingestion remains blocked.
            ocr_status='completed' if combined_text or description else 'failed',
            ocr_confidence=float(confidence),
            image_status=(
                'completed'
                if description
                else 'unresolved'
                if has_embedded_images
                else 'not_applicable'
            ),
            image_description=description,
            enrichment_model_id=self.model_id,
        )
