from __future__ import annotations

import hashlib
import json
from typing import Any

from business_core.documents import EvidenceRef


def relation_evidence_hash(
    fact: str,
    evidence: list[EvidenceRef],
    *,
    graph_scope: str,
    edge_uuid: str,
    edge_name: str,
    source_node_uuid: str,
    target_node_uuid: str,
) -> str:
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
                'chunking_strategy_version': reference.chunking_strategy_version,
                'enrichment_model_ids': list(reference.enrichment_model_ids),
            }
            for reference in evidence
        ),
        key=lambda source: json.dumps(source, sort_keys=True, separators=(',', ':')),
    )
    payload = {
        'relation': {
            'graph_scope': graph_scope,
            'edge_uuid': edge_uuid,
            'edge_name': edge_name,
            'source_node_uuid': source_node_uuid,
            'target_node_uuid': target_node_uuid,
        },
        'fact_sha256': hashlib.sha256(fact.encode('utf-8')).hexdigest(),
        'sources': sources,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()


def relation_review_blocks_evidence(
    fact: str,
    source_references: list[EvidenceRef],
    review: dict[str, Any] | None,
    *,
    graph_scope: str | None,
    edge_uuid: str | None,
    edge_name: str | None,
    source_node_uuid: str | None,
    target_node_uuid: str | None,
    expected_correction_revision: int | None = None,
) -> bool:
    if (
        review is None
        or graph_scope is None
        or not graph_scope.strip()
        or edge_uuid is None
        or edge_name is None
        or source_node_uuid is None
        or target_node_uuid is None
    ):
        return True
    reviewer = review.get('reviewer')
    if not isinstance(reviewer, str) or not reviewer.strip():
        return True
    if expected_correction_revision is not None:
        review_revision = review.get('correction_revision')
        if (
            isinstance(review_revision, bool)
            or not isinstance(review_revision, int)
            or review_revision != expected_correction_revision
        ):
            return True
    return bool(
        review.get('status') != 'supported'
        or review.get('evidence_sha256')
        != relation_evidence_hash(
            fact,
            source_references,
            graph_scope=graph_scope,
            edge_uuid=edge_uuid,
            edge_name=edge_name,
            source_node_uuid=source_node_uuid,
            target_node_uuid=target_node_uuid,
        )
    )
