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

_MAX_CANDIDATE_EVIDENCE = 1024
# Each relation copies its evidence (up to 256 references) onto its step. The
# root evidence cap counts only unique references, so also cap aggregate
# relation/step references at four times the unique-evidence limit.
_MAX_CANDIDATE_TOTAL_EVIDENCE_REFERENCES = _MAX_CANDIDATE_EVIDENCE * 4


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


def _is_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in '0123456789abcdef' for character in value)
    )


def _relation_evidence_review_accepted(review: Any) -> bool:
    if not isinstance(review, RelationEvidenceReview):
        return False
    return (
        review.status == 'supported'
        and not review.stale
        and isinstance(review.reviewer, str)
        and bool(review.reviewer.strip())
        and isinstance(review.updated_at, datetime)
        and _is_sha256_hex(review.evidence_sha256)
    )


def _evidence_ref_has_verified_provenance(ref: Any) -> bool:
    if not isinstance(ref, EvidenceRef) or ref.kind not in {'document_chunk', 'episode'}:
        return False
    if not isinstance(ref.source_id, str) or not ref.source_id.strip():
        return False
    if not isinstance(ref.document_id, str) or not ref.document_id.strip():
        return False
    if not isinstance(ref.chunk_id, str) or not ref.chunk_id.strip():
        return False
    if not _is_sha256_hex(ref.file_sha256) or not _is_sha256_hex(ref.chunk_sha256):
        return False
    if ref.page_start is not None:
        return (
            isinstance(ref.page_start, int)
            and ref.page_start >= 1
            and isinstance(ref.page_end, int)
            and ref.page_end >= ref.page_start
        )
    return bool(ref.source_locators)


def _candidate_step_evidence_hash_matches(step: Any, graph_scope: str) -> bool:
    review = getattr(step, 'evidence_review', None)
    source_fact = getattr(step, 'source_fact', None)
    if not _relation_evidence_review_accepted(review) or not isinstance(source_fact, str):
        return False
    source_edges = getattr(step, 'source_edge_uuids', None)
    edge_uuids = getattr(step, 'edge_uuids', None)
    entity_uuids = getattr(step, 'entity_uuids', None)
    evidence = getattr(step, 'evidence', None)
    if (
        not isinstance(source_edges, list)
        or len(source_edges) != 1
        or not isinstance(edge_uuids, list)
        or len(edge_uuids) != 1
        or edge_uuids[0] != source_edges[0]
        or not isinstance(entity_uuids, list)
        or len(entity_uuids) != 2
        or not isinstance(evidence, list)
        or not evidence
        or not all(_evidence_ref_has_verified_provenance(ref) for ref in evidence)
    ):
        return False
    expected = relation_evidence_hash(
        source_fact,
        evidence,
        graph_scope=graph_scope,
        edge_uuid=source_edges[0],
        edge_name=step.title,
        source_node_uuid=entity_uuids[0],
        target_node_uuid=entity_uuids[1],
    )
    return review.evidence_sha256 == expected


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
    source_fact: str | None = Field(default=None, max_length=10_000)
    evidence_review: RelationEvidenceReview | None = None

    @model_validator(mode='after')
    def validate_candidate_step(self) -> DecisionChainCandidateStep:
        if len(set(self.source_edge_uuids)) != len(self.source_edge_uuids):
            raise ValueError('source_edge_uuids must be unique')
        if len(set(self.missing_dependencies)) != len(self.missing_dependencies):
            raise ValueError('missing_dependencies must be unique')
        if len(set(self.conflict_reasons)) != len(self.conflict_reasons):
            raise ValueError('conflict_reasons must be unique')
        for ref in self.evidence:
            if not _evidence_ref_has_verified_provenance(ref):
                raise ValueError(
                    'decision chain candidate step evidence must carry verified provenance'
                )
        if self.status == DecisionChainCandidateStepStatus.EXPLICIT:
            if self.inferred:
                raise ValueError('explicit candidate step cannot be marked inferred')
            if self.missing_dependencies:
                raise ValueError('explicit candidate step cannot have missing dependencies')
            if self.conflict_reasons:
                raise ValueError('explicit candidate step cannot have conflict reasons')
            if not self.evidence:
                raise ValueError('explicit candidate step requires verified evidence')
            if not _relation_evidence_review_accepted(self.evidence_review):
                raise ValueError(
                    'explicit candidate step requires accepted evidence review state'
                )
        elif self.status == DecisionChainCandidateStepStatus.INFERRED:
            if not self.inferred:
                raise ValueError('inferred candidate step must be marked inferred')
            if self.missing_dependencies:
                raise ValueError('inferred candidate step cannot have missing dependencies')
            if self.conflict_reasons:
                raise ValueError('inferred candidate step cannot have conflict reasons')
        elif self.status == DecisionChainCandidateStepStatus.MISSING:
            if self.inferred:
                raise ValueError('missing candidate step cannot be marked inferred')
            if not self.missing_dependencies:
                raise ValueError('missing candidate step requires missing dependencies')
        else:
            if self.inferred:
                raise ValueError('conflict candidate step cannot be marked inferred')
            if self.missing_dependencies:
                raise ValueError('conflict candidate step cannot have missing dependencies')
            if not self.conflict_reasons:
                raise ValueError('conflict candidate step requires conflict reasons')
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
        for ref in self.evidence:
            if not _evidence_ref_has_verified_provenance(ref):
                raise ValueError('decision chain candidate evidence must carry verified provenance')
        if (
            self.status == DecisionChainStatus.ACCEPTED
            and self.review_state != DecisionChainCandidateReviewState.ACCEPTED
        ):
            raise ValueError('accepted candidate status requires accepted review_state')
        if (
            self.review_state == DecisionChainCandidateReviewState.ACCEPTED
            and self.status != DecisionChainStatus.ACCEPTED
        ):
            raise ValueError('accepted review_state requires accepted candidate status')
        if (
            self.status == DecisionChainStatus.REJECTED
            and self.review_state != DecisionChainCandidateReviewState.REJECTED
        ):
            raise ValueError('rejected candidate status requires rejected review_state')
        if (
            self.review_state == DecisionChainCandidateReviewState.REJECTED
            and self.status != DecisionChainStatus.REJECTED
        ):
            raise ValueError('rejected review_state requires rejected candidate status')
        step_evidence_references = sum(len(step.evidence) for step in self.steps)
        if step_evidence_references > _MAX_CANDIDATE_TOTAL_EVIDENCE_REFERENCES:
            raise ValueError(
                'candidate step evidence must contain at most '
                f'{_MAX_CANDIDATE_TOTAL_EVIDENCE_REFERENCES} total references'
            )
        for step in self.steps:
            if (
                step.status == DecisionChainCandidateStepStatus.EXPLICIT
                and step.source_fact is not None
                and not _candidate_step_evidence_hash_matches(step, self.graph_scope)
            ):
                raise ValueError(
                    'explicit candidate step evidence review hash must match relation evidence'
                )
        return self


def _relation_has_verified_evidence(relation: VerifiedGraphRelation) -> bool:
    if not isinstance(relation, VerifiedGraphRelation) or not relation.evidence:
        return False
    return all(_evidence_ref_has_verified_provenance(ref) for ref in relation.evidence)


def _relation_accepted(relation: VerifiedGraphRelation, *, graph_scope: str) -> bool:
    if (
        not isinstance(relation, VerifiedGraphRelation)
        or not isinstance(graph_scope, str)
        or not graph_scope.strip()
        or relation.graph_scope != graph_scope
        or not _relation_has_verified_evidence(relation)
    ):
        return False
    review = relation.evidence_review
    if review is None or not _relation_evidence_review_accepted(review):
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
_MAX_CANDIDATE_RELATIONS = 1024
_MAX_CANDIDATE_STEP_RELATIONS = 4096
_MAX_STEP_DESCRIPTION_LENGTH = 4000
DECISION_CHAIN_CANDIDATE_PROVENANCE_KEY = 'decision_chain_candidate_provenance'
_CANDIDATE_PROVENANCE_SCHEMA_VERSION = 1
_CANDIDATE_STEP_EXTRA_FIELDS = frozenset(
    {
        'status',
        'source_edge_uuids',
        'missing_dependencies',
        'conflict_reasons',
        'inferred',
        'source_fact',
        'evidence_review',
    }
)


def _candidate_step_id(index: int, edge_uuid: str) -> str:
    digest = hashlib.sha256(edge_uuid.encode('utf-8')).hexdigest()[:_STEP_ID_HASH_LENGTH]
    step_id = f'step-{index + 1}-{digest}'
    if len(step_id) > _MAX_CANDIDATE_STEP_ID_LENGTH:
        raise ValueError('decision chain candidate step id exceeds 64 characters')
    return step_id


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
    if len(relations) > _MAX_CANDIDATE_RELATIONS:
        raise ValueError(
            f'relations must contain at most {_MAX_CANDIDATE_RELATIONS} entries'
        )
    for index, relation in enumerate(relations):
        if not isinstance(relation, VerifiedGraphRelation):
            raise TypeError(
                f'relations[{index}] must be a VerifiedGraphRelation instance'
            )
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError('metadata must be a dictionary')
    total_evidence_references = sum(len(relation.evidence) for relation in relations)
    if total_evidence_references > _MAX_CANDIDATE_TOTAL_EVIDENCE_REFERENCES:
        raise ValueError(
            'relations must contain at most '
            f'{_MAX_CANDIDATE_TOTAL_EVIDENCE_REFERENCES} total evidence references'
        )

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
            source_fact=relation.fact,
            evidence_review=(
                relation.evidence_review.model_copy(deep=True)
                if relation.evidence_review is not None
                else None
            ),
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
                if len(step_relations_items) > _MAX_CANDIDATE_STEP_RELATIONS:
                    raise ValueError(
                        'candidate step_relations must contain at most '
                        f'{_MAX_CANDIDATE_STEP_RELATIONS} entries'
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
                if len(evidence_all) > _MAX_CANDIDATE_EVIDENCE:
                    raise ValueError(
                        'candidate evidence must contain at most '
                        f'{_MAX_CANDIDATE_EVIDENCE} unique references'
                    )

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


def decision_chain_candidate_to_create(
    candidate: DecisionChainExtractionCandidate,
) -> DecisionChainCreate:
    """Convert a candidate into a persistable DecisionChainCreate request.

    Candidate-only root and step fields are preserved under
    ``metadata[DECISION_CHAIN_CANDIDATE_PROVENANCE_KEY]``. Accepted or rejected
    candidates are refingerprinted for the persisted DecisionChain shape while
    retaining both the original candidate fingerprint and review hash in the
    provenance metadata.
    """
    if not isinstance(candidate, DecisionChainExtractionCandidate):
        raise TypeError('candidate must be a DecisionChainExtractionCandidate')
    validated = DecisionChainExtractionCandidate.model_validate(
        candidate.model_dump(mode='python')
    )
    metadata = dict(validated.metadata)
    if DECISION_CHAIN_CANDIDATE_PROVENANCE_KEY in metadata:
        raise ValueError(
            'candidate metadata already uses reserved key '
            f'{DECISION_CHAIN_CANDIDATE_PROVENANCE_KEY!r}'
        )
    candidate_fingerprint = decision_chain_evidence_fingerprint(validated)
    provenance = {
        'schema_version': _CANDIDATE_PROVENANCE_SCHEMA_VERSION,
        'review_state': validated.review_state.value,
        'source_relation_edge_uuids': list(validated.source_relation_edge_uuids),
        'candidate_evidence_sha256': candidate_fingerprint,
        'reviewed_evidence_sha256': validated.reviewed_evidence_sha256,
        'steps': [
            {
                'step_id': step.step_id,
                'status': step.status.value,
                'source_edge_uuids': list(step.source_edge_uuids),
                'missing_dependencies': list(step.missing_dependencies),
                'conflict_reasons': list(step.conflict_reasons),
                'inferred': step.inferred,
                'source_fact': step.source_fact,
                'evidence_review': (
                    step.evidence_review.model_dump(mode='json')
                    if step.evidence_review is not None
                    else None
                ),
            }
            for step in validated.steps
        ],
    }
    metadata[DECISION_CHAIN_CANDIDATE_PROVENANCE_KEY] = provenance
    values = validated.model_dump(
        mode='python',
        exclude={
            'steps',
            'review_state',
            'source_relation_edge_uuids',
            'reviewed_evidence_sha256',
        },
    )
    values['steps'] = [
        step.model_dump(mode='python', exclude=set(_CANDIDATE_STEP_EXTRA_FIELDS))
        for step in validated.steps
    ]
    values['metadata'] = metadata
    values['reviewed_evidence_sha256'] = None
    if validated.status in (DecisionChainStatus.ACCEPTED, DecisionChainStatus.REJECTED):
        provisional = DecisionChainCreate.model_validate(
            {**values, 'status': DecisionChainStatus.DRAFT}
        )
        values['status'] = validated.status
        values['reviewed_evidence_sha256'] = decision_chain_evidence_fingerprint(provisional)
    else:
        values['status'] = validated.status
    return DecisionChainCreate.model_validate(values)


def _enum_value(value: Any) -> Any:
    return getattr(value, 'value', value)


def _candidate_step_generation_ready(step: Any, *, graph_scope: str) -> bool:
    if (
        _enum_value(getattr(step, 'status', None))
        != DecisionChainCandidateStepStatus.EXPLICIT.value
    ):
        return False
    if getattr(step, 'inferred', None) is not False:
        return False
    missing_dependencies = getattr(step, 'missing_dependencies', None)
    conflict_reasons = getattr(step, 'conflict_reasons', None)
    if not isinstance(missing_dependencies, list) or missing_dependencies:
        return False
    if not isinstance(conflict_reasons, list) or conflict_reasons:
        return False
    source_edge_uuids = getattr(step, 'source_edge_uuids', None)
    edge_uuids = getattr(step, 'edge_uuids', None)
    if (
        not isinstance(source_edge_uuids, list)
        or len(source_edge_uuids) != 1
        or not isinstance(source_edge_uuids[0], str)
        or not source_edge_uuids[0].strip()
    ):
        return False
    if (
        not isinstance(edge_uuids, list)
        or len(edge_uuids) != 1
        or edge_uuids[0] != source_edge_uuids[0]
    ):
        return False
    evidence = getattr(step, 'evidence', None)
    if not isinstance(evidence, list) or not evidence:
        return False
    if not all(_evidence_ref_has_verified_provenance(ref) for ref in evidence):
        return False
    return _candidate_step_evidence_hash_matches(step, graph_scope)


def decision_chain_candidate_relation_evidence_accepted(candidate: Any) -> bool:
    if not isinstance(candidate, DecisionChainExtractionCandidate):
        return False
    try:
        steps = candidate.steps
        evidence = candidate.evidence
        source_relation_edge_uuids = candidate.source_relation_edge_uuids
        edge_uuids = candidate.edge_uuids
        if not isinstance(steps, list) or not steps:
            return False
        if not isinstance(evidence, list) or not evidence:
            return False
        if not all(_evidence_ref_has_verified_provenance(ref) for ref in evidence):
            return False
        if not isinstance(source_relation_edge_uuids, list) or not source_relation_edge_uuids:
            return False
        if len(set(source_relation_edge_uuids)) != len(source_relation_edge_uuids):
            return False
        if not isinstance(edge_uuids, list) or not edge_uuids:
            return False
        if set(source_relation_edge_uuids) != set(edge_uuids):
            return False
        graph_scope = getattr(candidate, 'graph_scope', None)
        if not isinstance(graph_scope, str) or not graph_scope.strip():
            return False
        step_source_edges: list[str] = []
        for step in steps:
            if not _candidate_step_generation_ready(step, graph_scope=graph_scope):
                return False
            step_source_edges.extend(step.source_edge_uuids)
        return (
            len(step_source_edges) == len(set(step_source_edges))
            and set(step_source_edges) == set(source_relation_edge_uuids)
        )
    except (AttributeError, TypeError, ValueError):
        return False


def decision_chain_candidate_eligible_for_generation(candidate: Any) -> bool:
    if not isinstance(candidate, DecisionChainExtractionCandidate):
        return False
    try:
        validated = DecisionChainExtractionCandidate.model_validate(
            candidate.model_dump(mode='python')
        )
    except (TypeError, ValueError):
        return False
    if not decision_chain_candidate_relation_evidence_accepted(validated):
        return False
    if validated.review_state != DecisionChainCandidateReviewState.ACCEPTED:
        return False
    if validated.status != DecisionChainStatus.ACCEPTED:
        return False
    if not isinstance(validated.reviewer, str) or not validated.reviewer.strip():
        return False
    if validated.reviewed_at is None:
        return False
    if not isinstance(validated.reviewed_evidence_sha256, str):
        return False
    try:
        fingerprint = decision_chain_evidence_fingerprint(validated)
    except (AttributeError, TypeError, ValueError):
        return False
    return validated.reviewed_evidence_sha256 == fingerprint


def relation_evidence_accepted(relation: VerifiedGraphRelation, *, graph_scope: str) -> bool:
    if not isinstance(relation, VerifiedGraphRelation):
        return False
    if not isinstance(graph_scope, str) or not graph_scope.strip():
        return False
    return _relation_accepted(relation, graph_scope=graph_scope.strip())
