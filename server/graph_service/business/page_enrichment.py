from __future__ import annotations

import base64
import json
from functools import lru_cache

from openai import OpenAI

from business_core.documents import PageContent


@lru_cache(maxsize=2)
def _create_client(api_key: str, base_url: str | None) -> OpenAI:
    return OpenAI(api_key=api_key, base_url=base_url, timeout=90, max_retries=2)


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

        combined_text = extracted_text.strip()
        transcribed_text = ocr_text.strip()
        if transcribed_text and transcribed_text not in combined_text:
            combined_text = '\n'.join(part for part in (combined_text, transcribed_text) if part)
        description = image_description.strip()
        return PageContent(
            document_id=document_id,
            page_number=page_number,
            text=combined_text,
            ocr_status='completed' if combined_text else 'failed',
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
