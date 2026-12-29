from __future__ import annotations

import hashlib
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from business_core.documents import EvidenceRef
from pydantic import BaseModel, Field, model_validator

from graph_service.business.decision_chains import (
    DecisionChainCorrectionDependency,
    DecisionChainCreate,
    DecisionChainStatus,
    DecisionChainStep,
    DecisionChainStepRelation,
    decision_chain_evidence_fingerprint,
)
from graph_service.business.graph_review import relation_evidence_hash


class DecisionChainCandidateStepStatus(StrEnum):
    EXPLICIT = 'explicit'
    INFERRED = 'inferred'
    MISSING = 'missing'
    CONFLICT = 'conflict'


class DecisionChainCandidateReviewState(StrEnum):
    PENDING = 'pending'
    ACCEPTED = 'accepted'
    REJECTED = 'rejected'
    NEEDS_REVIEW = 'needs_review'


class RelationEvidenceReview(BaseModel):
    model_config = {'extra': 'forbid'}

    status: Literal['supported', 'partially_supported', 'unsupported', 'unreviewed'] = (
        'unreviewed'
    )
    reviewer: str | None = Field(default=None, max_length=200)
    evidence_sha256: str | None = Field(default=None, pattern=r'^[0-9a-f]{64}$')
    updated_at: datetime | None = None
    stale: bool = False

    @model_validator(mode='after')
    def validate_reviewer(self) -> RelationEvidenceReview:
        if self.reviewer is not None and not self.reviewer.strip():
            raise ValueError('reviewer must be nonblank when provided')
        return self


class VerifiedGraphRelation(BaseModel):
    model_config = {'extra': 'forbid'}

    graph_scope: str = Field(min_length=1, max_length=200)
    edge_uuid: str = Field(min_length=1, max_length=500)
    name: str = Field(min_length=1, max_length=200)
    fact: str = Field(default='', max_length=10_000)
    source_node_uuid: str = Field(min_length=1, max_length=300)
    target_node_uuid: str = Field(min_length=1, max_length=300)
    source_name: str | None = Field(default=None, max_length=300)
    target_name: str | None = Field(default=None, max_length=300)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=256)
    evidence_review: RelationEvidenceReview | None = None
    correction_revision: int = Field(default=0, ge=0)
    correction_stale: bool = False
    prerequisite_edge_uuids: list[str] = Field(default_factory=list, max_length=256)

    @model_validator(mode='after')
    def validate_relation(self) -> VerifiedGraphRelation:
        if self.source_node_uuid == self.target_node_uuid:
            raise ValueError(
                'self-loop relations are not supported: '
                'source_node_uuid and target_node_uuid must differ'
            )
        if len(set(self.prerequisite_edge_uuids)) != len(self.prerequisite_edge_uuids):
            raise ValueError('prerequisite_edge_uuids must be unique')
        if self.edge_uuid in self.prerequisite_edge_uuids:
            raise ValueError('a relation cannot depend on itself')
        return self


class DecisionChainCandidateStep(DecisionChainStep):
    status: DecisionChainCandidateStepStatus = DecisionChainCandidateStepStatus.EXPLICIT
    source_edge_uuids: list[str] = Field(default_factory=list, max_length=256)
    missing_dependencies: list[str] = Field(default_factory=list, max_length=256)
    conflict_reasons: list[str] = Field(default_factory=list, max_length=256)
    inferred: bool = False

    @model_validator(mode='after')
    def validate_candidate_step(self) -> DecisionChainCandidateStep:
        if len(set(self.source_edge_uuids)) != len(self.source_edge_uuids):
            raise ValueError('source_edge_uuids must be unique')
        if len(set(self.missing_dependencies)) != len(self.missing_dependencies):
            raise ValueError('missing_dependencies must be unique')
        if len(set(self.conflict_reasons)) != len(self.conflict_reasons):
            raise ValueError('conflict_reasons must be unique')
        return self


class DecisionChainExtractionCandidate(DecisionChainCreate):
    steps: list[DecisionChainCandidateStep] = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        default_factory=list, max_length=1024
    )
    review_state: DecisionChainCandidateReviewState = (
        DecisionChainCandidateReviewState.PENDING
    )
    source_relation_edge_uuids: list[str] = Field(default_factory=list, max_length=4096)

    @model_validator(mode='after')
    def validate_candidate(self) -> DecisionChainExtractionCandidate:
        if len(set(self.source_relation_edge_uuids)) != len(self.source_relation_edge_uuids):
            raise ValueError('source_relation_edge_uuids must be unique')
        return self


def _relation_has_verified_evidence(relation: VerifiedGraphRelation) -> bool:
    if not relation.evidence:
        return False
    for ref in relation.evidence:
        if not isinstance(ref, EvidenceRef) or ref.kind not in {'document_chunk', 'episode'}:
            return False
        if not isinstance(ref.source_id, str) or not ref.source_id.strip():
            return False
        if ref.document_id is None or not ref.document_id.strip():
            return False
        if ref.chunk_id is None or not ref.chunk_id.strip():
            return False
        if (
            ref.file_sha256 is None
            or ref.chunk_sha256 is None
            or (ref.page_start is None and not ref.source_locators)
        ):
            return False
    return True


def _relation_accepted(relation: VerifiedGraphRelation, *, graph_scope: str) -> bool:
    review = relation.evidence_review
    if (
        review is None
        or review.status != 'supported'
        or review.stale
        or review.reviewer is None
        or review.updated_at is None
        or review.evidence_sha256 is None
    ):
        return False
    expected = relation_evidence_hash(
        relation.fact,
        relation.evidence,
        graph_scope=graph_scope,
        edge_uuid=relation.edge_uuid,
        edge_name=relation.name,
        source_node_uuid=relation.source_node_uuid,
        target_node_uuid=relation.target_node_uuid,
    )
    return review.evidence_sha256 == expected


_MAX_CANDIDATE_STEP_ID_LENGTH = 64
_STEP_ID_HASH_LENGTH = 32


def _candidate_step_id(index: int, edge_uuid: str) -> str:
    digest = hashlib.sha256(edge_uuid.encode('utf-8')).hexdigest()[:_STEP_ID_HASH_LENGTH]
    step_id = f'step-{index + 1}-{digest}'
    if len(step_id) > _MAX_CANDIDATE_STEP_ID_LENGTH:
        raise ValueError('decision chain candidate step id exceeds 64 characters')
    return step_id


_MAX_STEP_DESCRIPTION_LENGTH = 4000


def extract_decision_chain_candidate(
    *,
    graph_scope: str,
    title: str,
    relations: list[VerifiedGraphRelation],
    extraction_profile_version: int,
    extraction_profile_hash: str,
    description: str = '',
    created_by: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DecisionChainExtractionCandidate:
    resolved_scope = graph_scope.strip() if isinstance(graph_scope, str) else graph_scope
    if not isinstance(resolved_scope, str) or not resolved_scope:
        raise ValueError('graph_scope is required')
    if not isinstance(relations, list):
        raise TypeError('relations must be a list')
    if not relations:
        raise ValueError('relations must not be empty')

    scopes = {item.graph_scope for item in relations}
    if len(scopes) != 1 or resolved_scope not in scopes:
        raise ValueError('relations must all use the same graph_scope as the candidate')
    for relation in relations:
        if relation.graph_scope != resolved_scope:
            raise ValueError('relation graph_scope must match candidate graph_scope')

    for relation in relations:
        if relation.source_node_uuid == relation.target_node_uuid:
            raise ValueError(
                f'relation {relation.edge_uuid} is a self-loop: '
                'source_node_uuid and target_node_uuid must differ'
            )
    for relation in relations:
        if not _relation_has_verified_evidence(relation):
            raise ValueError(
                f'relation {relation.edge_uuid} does not carry verified evidence'
            )

    edge_uuids = [relation.edge_uuid for relation in relations]
    if len(set(edge_uuids)) != len(edge_uuids):
        raise ValueError('relation edge_uuid values must be unique')

    edge_set = set(edge_uuids)
    relation_positions = {relation.edge_uuid: index for index, relation in enumerate(relations)}
    steps: list[DecisionChainCandidateStep] = []
    for index, relation in enumerate(relations):
        missing_dependencies = [
            dep for dep in relation.prerequisite_edge_uuids if dep not in edge_set
        ]
        accepted = _relation_accepted(relation, graph_scope=resolved_scope)
        conflict_reasons: list[str] = []
        if relation.correction_stale:
            conflict_reasons.append('correction_stale')
        out_of_order_dependencies = [
            dependency
            for dependency in relation.prerequisite_edge_uuids
            if dependency in relation_positions
            and relation_positions[dependency] >= relation_positions[relation.edge_uuid]
        ]
        conflict_reasons.extend(
            f'prerequisite_order_conflict:{dependency}'
            for dependency in out_of_order_dependencies
        )
        review_status = (
            relation.evidence_review.status
            if relation.evidence_review is not None
            else 'unreviewed'
        )
        if review_status == 'unsupported':
            conflict_reasons.append('unsupported_evidence')

        if missing_dependencies:
            status = DecisionChainCandidateStepStatus.MISSING
        elif conflict_reasons:
            status = DecisionChainCandidateStepStatus.CONFLICT
        elif accepted:
            status = DecisionChainCandidateStepStatus.EXPLICIT
        elif review_status == 'partially_supported':
            status = DecisionChainCandidateStepStatus.INFERRED
        else:
            status = DecisionChainCandidateStepStatus.INFERRED

        step = DecisionChainCandidateStep(
            step_id=_candidate_step_id(index, relation.edge_uuid),
            order_index=index,
            title=relation.name,
            description=relation.fact[:_MAX_STEP_DESCRIPTION_LENGTH],
            step_type='graph_relation',
            entity_uuids=[relation.source_node_uuid, relation.target_node_uuid],
            edge_uuids=[relation.edge_uuid],
            evidence=list(relation.evidence),
            status=status,
            source_edge_uuids=[relation.edge_uuid],
            missing_dependencies=missing_dependencies,
            conflict_reasons=conflict_reasons,
            inferred=status == DecisionChainCandidateStepStatus.INFERRED,
            correction_dependencies=[
                DecisionChainCorrectionDependency(
                    graph_scope=resolved_scope,
                    edge_uuid=relation.edge_uuid,
                    revision=relation.correction_revision,
                )
            ],
        )
        steps.append(step)

    step_by_edge = {step.source_edge_uuids[0]: step for step in steps}
    step_relations_items = []
    for relation in relations:
        source_step = step_by_edge[relation.edge_uuid]
        for prerequisite in relation.prerequisite_edge_uuids:
            if (
                prerequisite in step_by_edge
                and relation_positions[prerequisite] < relation_positions[relation.edge_uuid]
            ):
                step_relations_items.append(
                    {
                        'source_step_id': step_by_edge[prerequisite].step_id,
                        'target_step_id': source_step.step_id,
                        'relation_type': 'prerequisite',
                        'required': True,
                    }
                )
    step_relations = [
        DecisionChainStepRelation.model_validate(item) for item in step_relations_items
    ]

    entity_uuids: list[str] = []
    for relation in relations:
        for uuid in (relation.source_node_uuid, relation.target_node_uuid):
            if uuid not in entity_uuids:
                entity_uuids.append(uuid)
    edge_uuids_unique: list[str] = []
    for relation in relations:
        if relation.edge_uuid not in edge_uuids_unique:
            edge_uuids_unique.append(relation.edge_uuid)

    evidence_all: list[EvidenceRef] = []
    for relation in relations:
        for ref in relation.evidence:
            if ref not in evidence_all:
                evidence_all.append(ref)

    candidate = DecisionChainExtractionCandidate(
        graph_scope=resolved_scope,
        title=title,
        description=description,
        status=DecisionChainStatus.DRAFT,
        steps=steps,
        step_relations=step_relations,
        entity_uuids=entity_uuids,
        edge_uuids=edge_uuids_unique,
        evidence=evidence_all,
        extraction_profile_version=extraction_profile_version,
        extraction_profile_hash=extraction_profile_hash,
        created_by=created_by,
        metadata=metadata or {},
        review_state=DecisionChainCandidateReviewState.PENDING,
        source_relation_edge_uuids=edge_uuids,
    )
    return candidate


def decision_chain_candidate_relation_evidence_accepted(candidate: Any) -> bool:
    steps = getattr(candidate, 'steps', None) or []
    if not steps:
        return False
    for step in steps:
        if not getattr(step, 'evidence', None):
            return False
        status = getattr(getattr(step, 'status', None), 'value', getattr(step, 'status', None))
        if status != DecisionChainCandidateStepStatus.EXPLICIT.value:
            return False
    return True


def decision_chain_candidate_eligible_for_generation(candidate: Any) -> bool:
    if not decision_chain_candidate_relation_evidence_accepted(candidate):
        return False
    review_state = getattr(candidate, 'review_state', None)
    review_value = getattr(review_state, 'value', review_state)
    if review_value != DecisionChainCandidateReviewState.ACCEPTED.value:
        return False
    status = getattr(getattr(candidate, 'status', None), 'value', getattr(candidate, 'status', None))
    reviewer = getattr(candidate, 'reviewer', None)
    reviewed_at = getattr(candidate, 'reviewed_at', None)
    reviewed_evidence_sha256 = getattr(candidate, 'reviewed_evidence_sha256', None)
    return (
        status == DecisionChainStatus.ACCEPTED.value
        and isinstance(reviewer, str)
        and bool(reviewer.strip())
        and reviewed_at is not None
        and reviewed_evidence_sha256 == decision_chain_evidence_fingerprint(candidate)
    )


def relation_evidence_accepted(relation: VerifiedGraphRelation, *, graph_scope: str) -> bool:
    return _relation_accepted(relation, graph_scope=graph_scope)
