from __future__ import annotations

import hashlib
import json

from business_core.documents import EvidenceRef


def relation_evidence_hash(fact: str, evidence: list[EvidenceRef]) -> str:
    """Fingerprint a relation and its source episodes using the review API contract."""
    sources = sorted(
        (
            {
                'episode_id': reference.source_id,
                'document_id': reference.document_id,
                'file_sha256': reference.file_sha256,
                'chunk_id': reference.chunk_id,
                'chunk_sha256': reference.chunk_sha256,
                'page_start': reference.page_start,
                'page_end': reference.page_end,
                'source_locators': [
                    locator.model_dump(mode='json') for locator in reference.source_locators
                ],
                'parser_version': reference.parser_version,
                'enrichment_model_ids': list(reference.enrichment_model_ids),
            }
            for reference in evidence
        ),
        key=lambda source: json.dumps(source, sort_keys=True, separators=(',', ':')),
    )
    payload = {
        'fact_sha256': hashlib.sha256(fact.encode('utf-8')).hexdigest(),
        'sources': sources,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()


def relation_review_blocks_evidence(
    fact: str,
    source_references: list[EvidenceRef],
    review: dict[str, str] | None,
) -> bool:
    if review is None:
        return False
    return bool(
        review.get('status') != 'supported'
        or review.get('evidence_sha256') != relation_evidence_hash(fact, source_references)
    )
