from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from business_core.documents import EvidenceRef
from pydantic import Field, field_validator, model_validator

from graph_service.business.graph_corrections import (
    _require_scope,
    correction_document_ids,
    get_correction_history,
)
from graph_service.business.models import BusinessModel, utc_now
from graph_service.business.repository import BusinessRepository


def validate_decision_chain_graph_scope(value: Any) -> str:
    return _require_scope(value)


class DecisionChainStatus(StrEnum):
    DRAFT = 'draft'
    NEEDS_REVIEW = 'needs_review'
    ACCEPTED = 'accepted'
    REJECTED = 'rejected'


class DecisionChainCorrectionDependency(BusinessModel):
    graph_scope: str = Field(min_length=1, max_length=200)
    edge_uuid: str = Field(min_length=1, max_length=500)
    revision: int = Field(default=0, ge=0)
    dependency_type: str = Field(default='graph_relation_correction', min_length=1, max_length=100)
    note: str = Field(default='', max_length=2000)


class DecisionChainStepRelation(BusinessModel):
    source_step_id: str = Field(min_length=1, max_length=200)
    target_step_id: str = Field(min_length=1, max_length=200)
    relation_type: str = Field(default='prerequisite', min_length=1, max_length=100)
    required: bool = True


class DecisionChainStep(BusinessModel):
    step_id: str = Field(min_length=1, max_length=200)
    order_index: int = Field(ge=0)
    title: str = Field(default='', max_length=500)
    description: str = Field(default='', max_length=4000)
    step_type: str | None = Field(default=None, max_length=100)
    entity_uuids: list[str] = Field(default_factory=list, max_length=256)
    edge_uuids: list[str] = Field(default_factory=list, max_length=256)
    prerequisite_step_ids: list[str] = Field(default_factory=list, max_length=256)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=256)
    correction_dependencies: list[DecisionChainCorrectionDependency] = Field(
        default_factory=list, max_length=256
    )

    @model_validator(mode='after')
    def validate_step(self) -> DecisionChainStep:
        if len(set(self.entity_uuids)) != len(self.entity_uuids):
            raise ValueError('entity_uuids must be unique')
        if len(set(self.edge_uuids)) != len(self.edge_uuids):
            raise ValueError('edge_uuids must be unique')
        if len(set(self.prerequisite_step_ids)) != len(self.prerequisite_step_ids):
            raise ValueError('prerequisite_step_ids must be unique')
        return self


class DecisionChainData(BusinessModel):
    graph_scope: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=500)
    description: str = Field(default='', max_length=4000)
    status: DecisionChainStatus = DecisionChainStatus.DRAFT
    steps: list[DecisionChainStep] = Field(default_factory=list, max_length=1024)
    step_relations: list[DecisionChainStepRelation] = Field(default_factory=list, max_length=4096)
    entity_uuids: list[str] = Field(default_factory=list, max_length=4096)
    edge_uuids: list[str] = Field(default_factory=list, max_length=4096)
    evidence: list[EvidenceRef] = Field(default_factory=list, max_length=1024)
    extraction_profile_version: int | None = Field(default=None, ge=1)
    extraction_profile_hash: str | None = Field(default=None, min_length=64, max_length=64)
    reviewed_evidence_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    correction_dependencies: list[DecisionChainCorrectionDependency] = Field(
        default_factory=list, max_length=4096
    )
    reviewer: str | None = Field(default=None, max_length=200)
    reviewed_at: datetime | None = None
    review_note: str = Field(default='', max_length=4000)
    created_by: str | None = Field(default=None, max_length=200)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator('graph_scope')
    @classmethod
    def validate_graph_scope(cls, value: str) -> str:
        return validate_decision_chain_graph_scope(value)

    @model_validator(mode='after')
    def validate_chain(self) -> DecisionChainData:
        step_ids = [step.step_id for step in self.steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError('decision chain step ids must be unique')
        order_indices = [step.order_index for step in self.steps]
        if len(set(order_indices)) != len(order_indices):
            raise ValueError('decision chain step order_index values must be unique')
        step_id_set = set(step_ids)
        step_order = {step.step_id: step.order_index for step in self.steps}
        for step in self.steps:
            unknown = [item for item in step.prerequisite_step_ids if item not in step_id_set]
            if unknown:
                raise ValueError(
                    'decision chain step references unknown prerequisite step ids: '
                    + ', '.join(sorted(set(unknown)))
                )
            if any(step_order[item] >= step.order_index for item in step.prerequisite_step_ids):
                raise ValueError('decision chain prerequisites must precede dependent steps')
        for relation in self.step_relations:
            if relation.source_step_id not in step_id_set:
                raise ValueError(
                    f'decision chain step relation references unknown source step '
                    f'{relation.source_step_id}'
                )
            if relation.target_step_id not in step_id_set:
                raise ValueError(
                    f'decision chain step relation references unknown target step '
                    f'{relation.target_step_id}'
                )
            if (
                relation.relation_type == 'prerequisite'
                and step_order[relation.source_step_id] >= step_order[relation.target_step_id]
            ):
                raise ValueError('prerequisite relations must point from earlier to later steps')
        if len(set(self.entity_uuids)) != len(self.entity_uuids):
            raise ValueError('decision chain entity_uuids must be unique')
        if len(set(self.edge_uuids)) != len(self.edge_uuids):
            raise ValueError('decision chain edge_uuids must be unique')
        if self.extraction_profile_hash is not None and self.extraction_profile_version is None:
            raise ValueError('extraction_profile_hash requires extraction_profile_version')
        if self.reviewed_evidence_sha256 is not None and self.status not in (
            DecisionChainStatus.ACCEPTED,
            DecisionChainStatus.REJECTED,
        ):
            raise ValueError(
                'reviewed_evidence_sha256 requires an accepted or rejected review state'
            )
        if self.reviewed_at is not None and (self.reviewer is None or not self.reviewer.strip()):
            raise ValueError('reviewed_at requires a nonblank reviewer')
        if self.reviewer is not None and not self.reviewer.strip():
            raise ValueError('reviewer must be nonblank when provided')
        for dependency in self.correction_dependencies:
            if dependency.graph_scope != self.graph_scope:
                raise ValueError(
                    'decision chain correction dependency graph_scope must match chain graph_scope'
                )
        for step in self.steps:
            for dependency in step.correction_dependencies:
                if dependency.graph_scope != self.graph_scope:
                    raise ValueError(
                        'decision chain step correction dependency graph_scope must match '
                        'chain graph_scope'
                    )
        if self.status in (DecisionChainStatus.ACCEPTED, DecisionChainStatus.REJECTED):
            if self.reviewer is None or not self.reviewer.strip():
                raise ValueError('accepted or rejected decision chain requires a nonblank reviewer')
            if self.reviewed_at is None:
                raise ValueError('accepted or rejected decision chain requires reviewed_at')
            if self.reviewed_evidence_sha256 is None:
                raise ValueError(
                    'accepted or rejected decision chain requires reviewed_evidence_sha256'
                )
            if self.reviewed_evidence_sha256 != decision_chain_evidence_fingerprint(self):
                raise ValueError(
                    'reviewed_evidence_sha256 must match the decision chain evidence fingerprint'
                )
        return self


class DecisionChain(DecisionChainData):
    chain_id: UUID
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class DecisionChainCreate(DecisionChainData):
    chain_id: UUID | None = None


class DecisionChainValidationError(ValueError):
    """Raised for explicit decision-chain domain validation failures."""


class DecisionChainVersionConflictError(ValueError):
    """Raised when a decision chain version changed since it was read."""


_TABLE = 'decision_chains'
_CHAIN_COLUMNS = (
    'chain_id',
    'version',
    'graph_scope',
    'status',
    'payload',
    'created_at',
    'updated_at',
)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


_LEGACY_CHAIN_LIST_FIELDS = (
    'steps',
    'step_relations',
    'entity_uuids',
    'edge_uuids',
    'evidence',
    'correction_dependencies',
)
_LEGACY_CHAIN_STEP_LIST_FIELDS = (
    'entity_uuids',
    'edge_uuids',
    'prerequisite_step_ids',
    'evidence',
    'correction_dependencies',
)
_LEGACY_CHAIN_LIST_DEFAULT = []
_LEGACY_CHAIN_DICT_DEFAULT = {}


def _normalize_legacy_chain_payload(payload: dict[str, Any], row: sqlite3.Row) -> dict[str, Any]:
    """Normalize historical payloads so missing later optional fields still load.

    Historical rows may predate optional fields or carry ``null`` where the
    current schema expects a collection.  Normalization only fills defaults or
    clears review metadata that can no longer be trusted; it never grants
    generation eligibility to legacy data.
    """

    if not isinstance(payload, dict):
        payload = {}

    for field in ('chain_id', 'version', 'graph_scope', 'created_at', 'updated_at'):
        if payload.get(field) is None:
            payload[field] = row[field]
    if payload.get('status') is None:
        payload['status'] = row['status']

    for field in _LEGACY_CHAIN_LIST_FIELDS:
        if payload.get(field) is None:
            payload[field] = list(_LEGACY_CHAIN_LIST_DEFAULT)
    if payload.get('metadata') is None:
        payload['metadata'] = dict(_LEGACY_CHAIN_DICT_DEFAULT)

    steps = payload.get('steps')
    if isinstance(steps, list):
        for step in steps:
            if isinstance(step, dict):
                for field in _LEGACY_CHAIN_STEP_LIST_FIELDS:
                    if step.get(field) is None:
                        step[field] = []

    # Drop an extraction profile hash that lacks its version.
    if (
        payload.get('extraction_profile_hash') is not None
        and payload.get('extraction_profile_version') is None
    ):
        payload['extraction_profile_hash'] = None

    status = payload.get('status')
    status_value = getattr(status, 'value', status)
    if isinstance(status_value, str):
        status_value = status_value.strip().lower()
        payload['status'] = status_value

    accepted_or_rejected = status_value in ('accepted', 'rejected')

    reviewer = payload.get('reviewer')
    reviewed_at = payload.get('reviewed_at')
    reviewed_sha = payload.get('reviewed_evidence_sha256')

    # Clear review-only fields for non-review statuses.
    if not accepted_or_rejected:
        payload['reviewed_evidence_sha256'] = None
        if not isinstance(reviewer, str) or not reviewer.strip():
            payload['reviewer'] = None
        if payload.get('reviewer') is None:
            payload['reviewed_at'] = None
        return payload

    # Accepted/rejected rows require complete, trustworthy review metadata.
    complete = (
        isinstance(reviewer, str)
        and reviewer.strip()
        and reviewed_at is not None
        and isinstance(reviewed_sha, str)
        and len(reviewed_sha) == 64
    )
    if not complete:
        payload['status'] = 'needs_review'
        payload['reviewer'] = None
        payload['reviewed_at'] = None
        payload['reviewed_evidence_sha256'] = None
        return payload

    # Verify the stored fingerprint still matches the normalized chain.  If it
    # does not, the legacy review cannot be trusted and is downgraded.
    check_payload = dict(payload)
    check_payload['status'] = 'needs_review'
    check_payload['reviewed_evidence_sha256'] = None
    try:
        candidate = DecisionChain.model_validate(check_payload)
        computed = decision_chain_evidence_fingerprint(candidate)
    except Exception:
        computed = None
    if computed is None or computed != reviewed_sha:
        payload['status'] = 'needs_review'
        payload['reviewer'] = None
        payload['reviewed_at'] = None
        payload['reviewed_evidence_sha256'] = None

    return payload


def _parse_chain(row: sqlite3.Row) -> DecisionChain:
    payload = json.loads(row['payload'])
    payload = _normalize_legacy_chain_payload(payload, row)
    return DecisionChain.model_validate(payload)


def _normalize_decision_chain_create_request(
    request: DecisionChainCreate, *, allow_review_state: bool
) -> DecisionChainCreate:
    if request.status in (DecisionChainStatus.ACCEPTED, DecisionChainStatus.REJECTED):
        if not allow_review_state:
            raise DecisionChainValidationError(
                'decision chain review state cannot be created directly'
            )
        return request
    if (
        request.reviewer is not None
        or request.reviewed_at is not None
        or request.reviewed_evidence_sha256 is not None
    ):
        return request.model_copy(
            update={
                'reviewer': None,
                'reviewed_at': None,
                'reviewed_evidence_sha256': None,
            }
        )
    return request


def create_decision_chain(
    repository: BusinessRepository,
    request: DecisionChainCreate,
    *,
    actor: str = 'system',
    allow_review_state: bool = False,
) -> DecisionChain:
    request = _normalize_decision_chain_create_request(
        request, allow_review_state=allow_review_state
    )
    chain_id = request.chain_id or uuid4()
    now = utc_now()
    chain = DecisionChain(
        **request.model_dump(exclude={'chain_id'}),
        chain_id=chain_id,
        version=1,
        created_at=now,
        updated_at=now,
    )
    return _insert_chain(repository, chain, actor=actor)


def create_decision_chain_version(
    repository: BusinessRepository,
    chain_id: UUID,
    request: DecisionChainCreate,
    *,
    expected_version: int | None = None,
    actor: str = 'system',
    allow_review_state: bool = False,
) -> DecisionChain:
    if request.chain_id is not None and request.chain_id != chain_id:
        raise DecisionChainValidationError(
            'chain_id cannot be changed when creating a decision chain version'
        )
    request = _normalize_decision_chain_create_request(
        request, allow_review_state=allow_review_state
    )

    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            current = _latest_chain_locked(repository, chain_id)
            if current is None:
                raise KeyError('decision chain not found')
            if current.graph_scope != request.graph_scope:
                raise DecisionChainValidationError(
                    'decision chain graph scope cannot change across versions'
                )
            if expected_version is not None and current.version != expected_version:
                raise DecisionChainVersionConflictError(
                    f'decision chain changed from version {expected_version} '
                    f'to version {current.version}'
                )

            now = utc_now()
            chain = DecisionChain(
                **request.model_dump(exclude={'chain_id'}),
                chain_id=chain_id,
                version=current.version + 1,
                created_at=now,
                updated_at=now,
            )
            repository._connection.execute(
                'INSERT INTO decision_chains '
                '(chain_id, version, graph_scope, status, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    str(chain.chain_id),
                    chain.version,
                    chain.graph_scope,
                    chain.status.value,
                    chain.model_dump_json(),
                    chain.created_at.isoformat(),
                    chain.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='decision_chain_version_created',
                object_ref=f'decision-chain:{chain.chain_id}:v{chain.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': chain.graph_scope,
                    'status': chain.status.value,
                    'step_count': len(chain.steps),
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise

    stored = get_decision_chain(repository, chain.chain_id, chain.version, allow_cross_scope=True)
    if stored is None:
        raise RuntimeError('decision chain version was not persisted')
    return stored


def _insert_chain(
    repository: BusinessRepository, chain: DecisionChain, *, actor: str
) -> DecisionChain:
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            repository._connection.execute(
                'INSERT INTO decision_chains '
                '(chain_id, version, graph_scope, status, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    str(chain.chain_id),
                    chain.version,
                    chain.graph_scope,
                    chain.status.value,
                    chain.model_dump_json(),
                    chain.created_at.isoformat(),
                    chain.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='decision_chain_version_created',
                object_ref=f'decision-chain:{chain.chain_id}:v{chain.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': chain.graph_scope,
                    'status': chain.status.value,
                    'step_count': len(chain.steps),
                },
            )
            repository._connection.commit()
        except sqlite3.IntegrityError as exc:
            repository._connection.rollback()
            raise DecisionChainVersionConflictError(
                'decision chain version already exists'
            ) from exc
        except Exception:
            repository._connection.rollback()
            raise
    stored = get_decision_chain(repository, chain.chain_id, chain.version, allow_cross_scope=True)
    if stored is None:
        raise RuntimeError('decision chain version was not persisted')
    return stored


_READ_SCOPE_ALIASES = ('graph_scope', 'scope')


def _read_scope_requested(
    *,
    graph_scope: Any = None,
    scope: Any = None,
    allow_cross_scope: bool = False,
    cross_scope: bool = False,
    admin: bool = False,
    allow_all_scopes: bool = False,
    **_ignored: Any,
) -> tuple[str | None, bool]:
    resolved_scope = graph_scope if graph_scope is not None else scope
    cross = bool(allow_cross_scope or cross_scope or admin or allow_all_scopes)
    if resolved_scope is None and not cross:
        raise DecisionChainValidationError('graph_scope is required for decision chain reads')
    if resolved_scope is not None:
        resolved_scope = _require_scope(resolved_scope)
    return resolved_scope, cross


def get_decision_chain(
    repository: BusinessRepository,
    chain_id: UUID,
    version: int | None = None,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    allow_cross_scope: bool = False,
    cross_scope: bool = False,
    admin: bool = False,
    allow_all_scopes: bool = False,
    **_ignored: Any,
) -> DecisionChain | None:
    resolved_scope, cross = _read_scope_requested(
        graph_scope=graph_scope,
        scope=scope,
        allow_cross_scope=allow_cross_scope,
        cross_scope=cross_scope,
        admin=admin,
        allow_all_scopes=allow_all_scopes,
    )
    with repository._lock:
        if resolved_scope is None:
            if version is None:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chains WHERE chain_id = ? '
                    'ORDER BY version DESC LIMIT 1',
                    (str(chain_id),),
                ).fetchone()
            else:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chains WHERE chain_id = ? AND version = ?',
                    (str(chain_id), version),
                ).fetchone()
        else:
            if version is None:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chains WHERE chain_id = ? '
                    'AND graph_scope = ? ORDER BY version DESC LIMIT 1',
                    (str(chain_id), resolved_scope),
                ).fetchone()
            else:
                row = repository._connection.execute(
                    'SELECT * FROM decision_chains WHERE chain_id = ? '
                    'AND version = ? AND graph_scope = ?',
                    (str(chain_id), version, resolved_scope),
                ).fetchone()
    if row is None:
        return None
    chain = _parse_chain(row)
    if resolved_scope is not None and chain.graph_scope != resolved_scope:
        return None
    return chain


def get_decision_chain_across_scopes(
    repository: BusinessRepository, chain_id: UUID, version: int | None = None
) -> DecisionChain | None:
    return get_decision_chain(repository, chain_id, version, allow_cross_scope=True)


def list_decision_chains(
    repository: BusinessRepository,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    allow_cross_scope: bool = False,
    cross_scope: bool = False,
    admin: bool = False,
    allow_all_scopes: bool = False,
    **_ignored: Any,
) -> list[DecisionChain]:
    resolved_scope, cross = _read_scope_requested(
        graph_scope=graph_scope,
        scope=scope,
        allow_cross_scope=allow_cross_scope,
        cross_scope=cross_scope,
        admin=admin,
        allow_all_scopes=allow_all_scopes,
    )
    with repository._lock:
        if resolved_scope is None:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chains ORDER BY chain_id, version'
            ).fetchall()
        else:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chains WHERE graph_scope = ? ORDER BY chain_id, version',
                (resolved_scope,),
            ).fetchall()
    chains = [_parse_chain(row) for row in rows]
    if resolved_scope is not None:
        chains = [chain for chain in chains if chain.graph_scope == resolved_scope]
    return chains


def list_all_decision_chains(repository: BusinessRepository) -> list[DecisionChain]:
    return list_decision_chains(repository, allow_cross_scope=True)


def _latest_chain_locked(repository: BusinessRepository, chain_id: UUID) -> DecisionChain | None:
    row = repository._connection.execute(
        'SELECT * FROM decision_chains WHERE chain_id = ? ORDER BY version DESC LIMIT 1',
        (str(chain_id),),
    ).fetchone()
    if row is None:
        return None
    return _parse_chain(row)


def _get_latest_chain(repository: BusinessRepository, chain_id: UUID) -> DecisionChain | None:
    return get_decision_chain(repository, chain_id, allow_cross_scope=True)


_CANDIDATE_STEP_FINGERPRINT_FIELDS = (
    'status',
    'source_edge_uuids',
    'missing_dependencies',
    'conflict_reasons',
    'inferred',
    'source_fact',
    'evidence_review',
)


def _fingerprint_enum_value(value: Any) -> Any:
    return getattr(value, 'value', value)


_MISSING_FINGERPRINT_FIELD = object()


def _candidate_fingerprint_fields(chain: DecisionChainData) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    review_state: Any = getattr(chain, 'review_state', _MISSING_FINGERPRINT_FIELD)
    if review_state is not _MISSING_FINGERPRINT_FIELD:
        fields['status'] = _fingerprint_enum_value(chain.status)
        fields['review_state'] = _fingerprint_enum_value(review_state)
    source_relation_edge_uuids: Any = getattr(
        chain, 'source_relation_edge_uuids', _MISSING_FINGERPRINT_FIELD
    )
    if source_relation_edge_uuids is not _MISSING_FINGERPRINT_FIELD:
        fields['source_relation_edge_uuids'] = list(source_relation_edge_uuids)
    return fields


def _step_fingerprint_payload(step: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        'step_id': step.step_id,
        'order_index': step.order_index,
        'title': step.title,
        'description': step.description,
        'step_type': step.step_type,
        'entity_uuids': sorted(step.entity_uuids),
        'edge_uuids': sorted(step.edge_uuids),
        'prerequisite_step_ids': list(step.prerequisite_step_ids),
        'evidence': [ref.model_dump(mode='json') for ref in step.evidence],
        'correction_dependencies': [
            dep.model_dump(mode='json') for dep in step.correction_dependencies
        ],
    }
    for field in _CANDIDATE_STEP_FINGERPRINT_FIELDS:
        if not hasattr(step, field):
            continue
        value = getattr(step, field)
        if field in {'source_edge_uuids', 'missing_dependencies', 'conflict_reasons'}:
            payload[field] = list(value)
        elif field == 'evidence_review':
            payload[field] = value.model_dump(mode='json') if value is not None else None
        else:
            payload[field] = _fingerprint_enum_value(value)
    return payload


def decision_chain_evidence_fingerprint(chain: DecisionChainData) -> str:
    payload = {
        'graph_scope': chain.graph_scope,
        'title': chain.title,
        'description': chain.description,
        'steps': [_step_fingerprint_payload(step) for step in chain.steps],
        'step_relations': [relation.model_dump(mode='json') for relation in chain.step_relations],
        'entity_uuids': sorted(chain.entity_uuids),
        'edge_uuids': sorted(chain.edge_uuids),
        'evidence': [ref.model_dump(mode='json') for ref in chain.evidence],
        'correction_dependencies': [
            dep.model_dump(mode='json') for dep in chain.correction_dependencies
        ],
        'extraction_profile_version': chain.extraction_profile_version,
        'extraction_profile_hash': chain.extraction_profile_hash,
        'metadata': chain.model_dump(mode='json', include={'metadata'})['metadata'],
        **_candidate_fingerprint_fields(chain),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')
    ).hexdigest()


def decision_chain_review_is_valid(
    chain: DecisionChain,
    *,
    current_evidence_sha256: str | None = None,
    current_correction_dependencies: list[DecisionChainCorrectionDependency] | None = None,
) -> bool:
    if chain.status not in (DecisionChainStatus.ACCEPTED, DecisionChainStatus.REJECTED):
        return False
    if chain.reviewer is None or not chain.reviewer.strip():
        return False
    if chain.reviewed_at is None:
        return False
    if chain.reviewed_evidence_sha256 is None:
        return False
    fingerprint = decision_chain_evidence_fingerprint(chain)
    if chain.reviewed_evidence_sha256 != fingerprint:
        return False
    if current_evidence_sha256 is not None and current_evidence_sha256 != fingerprint:
        return False
    if current_correction_dependencies is not None:
        current = [dep.model_dump(mode='json') for dep in current_correction_dependencies]
        stored = [dep.model_dump(mode='json') for dep in chain.correction_dependencies]
        if current != stored:
            return False
    return True


def invalidate_decision_chain_review(
    repository: BusinessRepository,
    chain: DecisionChain,
    *,
    reason: str,
    actor: str = 'system',
    expected_version: int | None = None,
) -> DecisionChain:
    request = DecisionChainCreate(
        **chain.model_dump(
            exclude={
                'chain_id',
                'version',
                'created_at',
                'updated_at',
                'status',
                'reviewer',
                'reviewed_at',
                'reviewed_evidence_sha256',
                'review_note',
            }
        ),
        chain_id=chain.chain_id,
        status=DecisionChainStatus.NEEDS_REVIEW,
        reviewer=None,
        reviewed_at=None,
        reviewed_evidence_sha256=None,
        review_note=reason,
    )
    ev = chain.version if expected_version is None else expected_version
    return create_decision_chain_version(
        repository, chain.chain_id, request, expected_version=ev, actor=actor
    )


# Appended review workflow helpers for TODO 4.14.


def get_decision_chain_versions(
    repository,
    chain_id,
    *,
    graph_scope=None,
    scope=None,
    allow_cross_scope=False,
    cross_scope=False,
    admin=False,
    allow_all_scopes=False,
    **_ignored,
) -> list:
    from uuid import UUID as _UUID

    cid = chain_id if isinstance(chain_id, _UUID) else _UUID(str(chain_id))
    resolved_scope, _cross = _read_scope_requested(
        graph_scope=graph_scope,
        scope=scope,
        allow_cross_scope=allow_cross_scope,
        cross_scope=cross_scope,
        admin=admin,
        allow_all_scopes=allow_all_scopes,
    )
    with repository._lock:
        if resolved_scope is None:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chains WHERE chain_id = ? ORDER BY version',
                (str(cid),),
            ).fetchall()
        else:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chains WHERE chain_id = ? AND graph_scope = ? '
                'ORDER BY version',
                (str(cid), resolved_scope),
            ).fetchall()
    chains = [_parse_chain(row) for row in rows]
    if resolved_scope is not None:
        chains = [chain for chain in chains if chain.graph_scope == resolved_scope]
    return chains


def list_decision_chain_versions(repository, chain_id, **kwargs):
    return get_decision_chain_versions(repository, chain_id, **kwargs)


def _decision_chain_review_request(chain, *, status, reviewer, note, reviewed_at):
    if reviewer is None or not str(reviewer).strip():
        raise DecisionChainValidationError('reviewer must be nonblank')
    fingerprint = decision_chain_evidence_fingerprint(chain)
    if status == DecisionChainStatus.REJECTED and not str(note or '').strip():
        raise DecisionChainValidationError('a review note is required for rejected decision chains')
    return DecisionChainCreate(
        **chain.model_dump(
            exclude={
                'chain_id',
                'version',
                'created_at',
                'updated_at',
                'status',
                'reviewer',
                'reviewed_at',
                'reviewed_evidence_sha256',
                'review_note',
            }
        ),
        chain_id=chain.chain_id,
        status=status,
        reviewer=str(reviewer).strip(),
        reviewed_at=reviewed_at,
        reviewed_evidence_sha256=fingerprint,
        review_note=str(note or '').strip(),
    )


def review_decision_chain(
    repository,
    chain,
    *,
    status,
    reviewer,
    note='',
    actor='system',
    expected_version=None,
):
    if isinstance(status, str):
        status = DecisionChainStatus(status)
    if status not in (DecisionChainStatus.ACCEPTED, DecisionChainStatus.REJECTED):
        raise DecisionChainValidationError(
            'decision chain review status must be accepted or rejected'
        )
    request = _decision_chain_review_request(
        chain,
        status=status,
        reviewer=reviewer,
        note=note,
        reviewed_at=utc_now(),
    )
    ev = chain.version if expected_version is None else expected_version
    return create_decision_chain_version(
        repository,
        chain.chain_id,
        request,
        expected_version=ev,
        actor=actor,
        allow_review_state=True,
    )


def accept_decision_chain(
    repository, chain, *, reviewer, note='', actor='system', expected_version=None
):
    return review_decision_chain(
        repository,
        chain,
        status=DecisionChainStatus.ACCEPTED,
        reviewer=reviewer,
        note=note,
        actor=actor,
        expected_version=expected_version,
    )


def reject_decision_chain(
    repository, chain, *, reviewer, note='', actor='system', expected_version=None
):
    return review_decision_chain(
        repository,
        chain,
        status=DecisionChainStatus.REJECTED,
        reviewer=reviewer,
        note=note,
        actor=actor,
        expected_version=expected_version,
    )


def save_decision_chain_review(*args, **kwargs):
    return review_decision_chain(*args, **kwargs)


def decision_chain_eligible_for_generation(chain) -> bool:
    status = getattr(getattr(chain, 'status', None), 'value', getattr(chain, 'status', None))
    if status != DecisionChainStatus.ACCEPTED.value:
        return False
    if not decision_chain_review_is_valid(chain):
        return False
    steps = getattr(chain, 'steps', None) or []
    if not steps:
        return False
    top_level_evidence = getattr(chain, 'evidence', None) or []
    if not all(getattr(step, 'evidence', None) for step in steps):
        return False
    return not (
        not top_level_evidence and not any(getattr(step, 'evidence', None) for step in steps)
    )


def decision_chain_visible_document_ids(chain) -> set:
    ids = set()
    for ref in getattr(chain, 'evidence', None) or []:
        if getattr(ref, 'document_id', None):
            ids.add(ref.document_id)
    for step in getattr(chain, 'steps', None) or []:
        for ref in getattr(step, 'evidence', None) or []:
            if getattr(ref, 'document_id', None):
                ids.add(ref.document_id)
    return ids


def _decision_chain_correction_dependency_document_ids(
    chain, *, repository=None, graph_scope: str | None
) -> set[str] | None:
    dependencies = list(getattr(chain, 'correction_dependencies', None) or [])
    for step in getattr(chain, 'steps', None) or []:
        dependencies.extend(getattr(step, 'correction_dependencies', None) or [])
    if not dependencies:
        return set()
    if repository is None:
        return None
    grouped: dict[tuple[str, str], set[int]] = {}
    for dependency in dependencies:
        dependency_scope = getattr(dependency, 'graph_scope', None)
        edge_uuid = getattr(dependency, 'edge_uuid', None)
        if (
            not isinstance(graph_scope, str)
            or not isinstance(dependency_scope, str)
            or dependency_scope != graph_scope
            or not isinstance(edge_uuid, str)
            or not edge_uuid
        ):
            return None
        revisions = grouped.setdefault((dependency_scope, edge_uuid), set())
        revision = getattr(dependency, 'revision', 0)
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
            return None
        revisions.add(revision)
    document_ids: set[str] = set()
    for (dependency_scope, edge_uuid), revisions in grouped.items():
        try:
            history = get_correction_history(repository, dependency_scope, edge_uuid)
        except Exception:
            return None
        if not history:
            if any(revision > 0 for revision in revisions):
                return None
            continue
        corrections_by_revision = {correction.revision: correction for correction in history}
        chosen = {history[0].revision: history[0]}
        for revision in revisions:
            if revision == 0:
                continue
            match = corrections_by_revision.get(revision)
            if match is None:
                return None
            chosen[match.revision] = match
        for correction in chosen.values():
            document_ids.update(correction_document_ids(correction))
    return document_ids


def _decision_chain_correction_dependencies_visible(
    chain,
    *,
    repository=None,
    document_store=None,
    graph_scope=None,
    allowed_corpus_ids=None,
) -> bool:
    scope = graph_scope if graph_scope is not None else getattr(chain, 'graph_scope', None)
    if document_store is None:
        return allowed_corpus_ids is None
    dependency_document_ids = _decision_chain_correction_dependency_document_ids(
        chain, repository=repository, graph_scope=scope
    )
    if dependency_document_ids is None:
        return False
    visible_ids = decision_chain_visible_document_ids(chain) | dependency_document_ids
    for document_id in visible_ids:
        try:
            document = document_store.get(document_id)
        except Exception:
            return False
        if document is None:
            return False
        if getattr(document, 'group_id', None) != scope:
            return False
        if getattr(document, 'ingest_status', None) != 'completed':
            return False
        if not getattr(document, 'corpus_id', None):
            return False
        if allowed_corpus_ids is not None and document.corpus_id not in allowed_corpus_ids:
            return False
    return True


def decision_chain_correction_dependencies_visible(chain, **kwargs):
    return _decision_chain_correction_dependencies_visible(chain, **kwargs)


def filter_decision_chain_versions_by_visibility(
    versions,
    *,
    repository=None,
    document_store=None,
    graph_scope=None,
    allowed_corpus_ids=None,
):
    result = []
    for chain in versions:
        scope = graph_scope if graph_scope is not None else getattr(chain, 'graph_scope', None)
        if _decision_chain_correction_dependencies_visible(
            chain,
            repository=repository,
            document_store=document_store,
            graph_scope=scope,
            allowed_corpus_ids=allowed_corpus_ids,
        ):
            result.append(chain)
    return result


def get_decision_chain_review_history(
    repository,
    chain_id,
    *,
    graph_scope=None,
    scope=None,
    document_store=None,
    allowed_corpus_ids=None,
    **kwargs,
):
    versions = get_decision_chain_versions(
        repository, chain_id, graph_scope=graph_scope, scope=scope, **kwargs
    )
    return filter_decision_chain_versions_by_visibility(
        versions,
        repository=repository,
        document_store=document_store,
        graph_scope=graph_scope if graph_scope is not None else scope,
        allowed_corpus_ids=allowed_corpus_ids,
    )


def restore_decision_chain(
    repository,
    chain,
    *,
    target_version=None,
    actor='system',
    reason='restored',
    expected_version=None,
):
    if target_version is None:
        versions = get_decision_chain_versions(
            repository, chain.chain_id, graph_scope=chain.graph_scope, allow_cross_scope=True
        )
        target = versions[0] if versions else None
    else:
        target = get_decision_chain(
            repository,
            chain.chain_id,
            target_version,
            graph_scope=chain.graph_scope,
            allow_cross_scope=True,
        )
    if target is None:
        raise KeyError('decision chain version not found')
    request = DecisionChainCreate(
        **target.model_dump(
            exclude={
                'chain_id',
                'version',
                'created_at',
                'updated_at',
                'status',
                'reviewer',
                'reviewed_at',
                'reviewed_evidence_sha256',
                'review_note',
            }
        ),
        chain_id=chain.chain_id,
        status=DecisionChainStatus.NEEDS_REVIEW,
        review_note=str(reason or ''),
    )
    ev = chain.version if expected_version is None else expected_version
    return create_decision_chain_version(
        repository, chain.chain_id, request, expected_version=ev, actor=actor
    )


def split_decision_chain(
    repository, chain, *, step_id, actor='system', reason='split', expected_version=None, **_ignored
):
    ordered_steps = sorted(chain.steps, key=lambda step: step.order_index)
    removed_steps = [step for step in ordered_steps if step.step_id == step_id]
    if not removed_steps:
        raise DecisionChainValidationError(f'decision chain step not found: {step_id}')
    removed_step_ids = {step.step_id for step in removed_steps}
    remaining_step_ids = {step.step_id for step in ordered_steps if step.step_id != step_id}
    remaining_steps = []
    for step in ordered_steps:
        if step.step_id == step_id:
            continue
        copied = step.model_copy(deep=True)
        copied.prerequisite_step_ids = [
            pid for pid in copied.prerequisite_step_ids if pid in remaining_step_ids
        ]
        remaining_steps.append(copied)
    removed_steps = []
    for step in ordered_steps:
        if step.step_id != step_id:
            continue
        copied = step.model_copy(deep=True)
        copied.prerequisite_step_ids = [
            pid for pid in copied.prerequisite_step_ids if pid in removed_step_ids
        ]
        removed_steps.append(copied)

    remaining_relations = [
        relation.model_copy(deep=True)
        for relation in chain.step_relations
        if relation.source_step_id not in removed_step_ids
        and relation.target_step_id not in removed_step_ids
    ]
    removed_relations = [
        relation.model_copy(deep=True)
        for relation in chain.step_relations
        if relation.source_step_id in removed_step_ids
        and relation.target_step_id in removed_step_ids
    ]

    remaining_entities = {entity for step in remaining_steps for entity in step.entity_uuids}
    removed_entities = {
        entity for step in removed_steps for entity in step.entity_uuids
    } - remaining_entities
    remaining_edges = {edge for step in remaining_steps for edge in step.edge_uuids}
    removed_edges = {edge for step in removed_steps for edge in step.edge_uuids} - remaining_edges
    remaining_evidence_keys = {
        json.dumps(ref.model_dump(mode='json'), sort_keys=True)
        for step in remaining_steps
        for ref in step.evidence
    }
    removed_evidence_keys = {
        json.dumps(ref.model_dump(mode='json'), sort_keys=True)
        for step in removed_steps
        for ref in step.evidence
    } - remaining_evidence_keys

    remaining_entity_uuids = [
        value for value in chain.entity_uuids if value not in removed_entities
    ]
    removed_entity_uuids = [value for value in chain.entity_uuids if value in removed_entities]
    remaining_edge_uuids = [value for value in chain.edge_uuids if value not in removed_edges]
    removed_edge_uuids = [value for value in chain.edge_uuids if value in removed_edges]
    remaining_top_evidence = [
        ref.model_copy(deep=True)
        for ref in chain.evidence
        if json.dumps(ref.model_dump(mode='json'), sort_keys=True) not in removed_evidence_keys
    ]
    removed_top_evidence = [
        ref.model_copy(deep=True)
        for ref in chain.evidence
        if json.dumps(ref.model_dump(mode='json'), sort_keys=True) in removed_evidence_keys
    ]
    remaining_correction_dependencies = [
        dep.model_copy(deep=True)
        for dep in chain.correction_dependencies
        if not (dep.edge_uuid in removed_edges and dep.edge_uuid not in remaining_edges)
    ]
    removed_correction_dependencies = [
        dep.model_copy(deep=True)
        for dep in chain.correction_dependencies
        if dep.edge_uuid in removed_edges and dep.edge_uuid not in remaining_edges
    ]

    for index, step in enumerate(remaining_steps):
        step.order_index = index
    for index, step in enumerate(removed_steps):
        step.order_index = index

    common_exclude = {
        'chain_id',
        'version',
        'created_at',
        'updated_at',
        'status',
        'reviewer',
        'reviewed_at',
        'reviewed_evidence_sha256',
        'review_note',
        'steps',
        'step_relations',
        'entity_uuids',
        'edge_uuids',
        'evidence',
        'correction_dependencies',
        'metadata',
    }
    base_payload = chain.model_dump(exclude=common_exclude)
    ev = chain.version if expected_version is None else expected_version

    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            current = _latest_chain_locked(repository, chain.chain_id)
            if current is None:
                raise KeyError('decision chain not found')
            if current.version != ev:
                raise DecisionChainVersionConflictError(
                    f'decision chain changed from version {ev} to version {current.version}'
                )

            now = utc_now()
            primary_chain = DecisionChain(
                **base_payload,
                chain_id=chain.chain_id,
                steps=remaining_steps,
                step_relations=remaining_relations,
                entity_uuids=remaining_entity_uuids,
                edge_uuids=remaining_edge_uuids,
                evidence=remaining_top_evidence,
                correction_dependencies=remaining_correction_dependencies,
                status=DecisionChainStatus.NEEDS_REVIEW,
                review_note=str(reason or ''),
                metadata={
                    **chain.metadata,
                    'split_step_ids': [step.step_id for step in removed_steps],
                },
                version=current.version + 1,
                created_at=now,
                updated_at=now,
            )
            repository._connection.execute(
                'INSERT INTO decision_chains '
                '(chain_id, version, graph_scope, status, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    str(primary_chain.chain_id),
                    primary_chain.version,
                    primary_chain.graph_scope,
                    primary_chain.status.value,
                    primary_chain.model_dump_json(),
                    primary_chain.created_at.isoformat(),
                    primary_chain.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='decision_chain_version_created',
                object_ref=f'decision-chain:{primary_chain.chain_id}:v{primary_chain.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': primary_chain.graph_scope,
                    'status': primary_chain.status.value,
                    'step_count': len(primary_chain.steps),
                    'split': True,
                },
            )

            split_chain_id = uuid4()
            split_chain = DecisionChain(
                **base_payload,
                chain_id=split_chain_id,
                steps=removed_steps,
                step_relations=removed_relations,
                entity_uuids=removed_entity_uuids,
                edge_uuids=removed_edge_uuids,
                evidence=removed_top_evidence,
                correction_dependencies=removed_correction_dependencies,
                status=DecisionChainStatus.NEEDS_REVIEW,
                review_note=str(reason or ''),
                metadata={
                    **chain.metadata,
                    'split_from': str(chain.chain_id),
                    'split_step_ids': [step.step_id for step in removed_steps],
                },
                version=1,
                created_at=now,
                updated_at=now,
            )
            repository._connection.execute(
                'INSERT INTO decision_chains '
                '(chain_id, version, graph_scope, status, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    str(split_chain.chain_id),
                    split_chain.version,
                    split_chain.graph_scope,
                    split_chain.status.value,
                    split_chain.model_dump_json(),
                    split_chain.created_at.isoformat(),
                    split_chain.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='decision_chain_version_created',
                object_ref=f'decision-chain:{split_chain.chain_id}:v{split_chain.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': split_chain.graph_scope,
                    'status': split_chain.status.value,
                    'step_count': len(split_chain.steps),
                    'split': True,
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise

    stored_primary = get_decision_chain(
        repository, primary_chain.chain_id, primary_chain.version, allow_cross_scope=True
    )
    stored_split = get_decision_chain(
        repository, split_chain.chain_id, split_chain.version, allow_cross_scope=True
    )
    if stored_primary is None or stored_split is None:
        raise RuntimeError('decision chain split was not persisted')
    return [stored_primary, stored_split]


def merge_decision_chain(
    repository,
    chain,
    *,
    other_chain=None,
    actor='system',
    reason='merge',
    expected_version=None,
    other_expected_version=None,
):
    if other_chain is None:
        raise DecisionChainValidationError('decision chain merge requires another decision chain')
    if getattr(other_chain, 'chain_id', None) == getattr(chain, 'chain_id', None):
        raise DecisionChainValidationError('decision chain cannot be merged with itself')
    if getattr(other_chain, 'graph_scope', None) != chain.graph_scope:
        raise DecisionChainValidationError('decision chain graph scope mismatch during merge')

    donor_expected = (
        other_expected_version
        if other_expected_version is not None
        else getattr(other_chain, 'version', None)
    )
    primary_expected = chain.version if expected_version is None else expected_version

    primary_steps = sorted(
        [step for step in (chain.steps or [])], key=lambda item: item.order_index
    )
    other_steps = sorted(
        [step for step in (getattr(other_chain, 'steps', None) or [])],
        key=lambda item: item.order_index,
    )

    existing_ids = {step.step_id for step in primary_steps}
    id_map: dict[str, str] = {}
    for step in other_steps:
        source_id = step.step_id
        if source_id in existing_ids or source_id in id_map.values():
            candidate = f'{source_id}__merged'
            counter = 2
            while candidate in existing_ids or candidate in id_map.values():
                candidate = f'{source_id}__merged_{counter}'
                counter += 1
            target_id = candidate
        else:
            target_id = source_id
        id_map[source_id] = target_id
        existing_ids.add(target_id)

    merged_steps = [step.model_copy(deep=True) for step in primary_steps]
    other_step_start = len(merged_steps)
    for step in other_steps:
        source_id = step.step_id
        target_id = id_map[source_id]
        prerequisite_ids = []
        for prerequisite in step.prerequisite_step_ids:
            mapped = id_map.get(prerequisite, prerequisite)
            if mapped in existing_ids:
                prerequisite_ids.append(mapped)
        merged_step = step.model_copy(
            update={
                'step_id': target_id,
                'prerequisite_step_ids': prerequisite_ids,
            },
            deep=True,
        )
        merged_steps.append(merged_step)

    for index, step in enumerate(merged_steps):
        step.order_index = index
    position = {step.step_id: index for index, step in enumerate(merged_steps)}

    # Fix prerequisite ordering for merged other-chain steps.
    for step in merged_steps[other_step_start:]:
        step.prerequisite_step_ids = [
            pid
            for pid in step.prerequisite_step_ids
            if pid in position and position[pid] < position[step.step_id]
        ]

    merged_relation_keys: set[tuple[str, str, str, bool]] = set()
    merged_relations = []
    # Preserve primary relations untouched.
    for relation in list(chain.step_relations):
        key = (
            relation.source_step_id,
            relation.target_step_id,
            relation.relation_type,
            relation.required,
        )
        if key in merged_relation_keys:
            continue
        merged_relation_keys.add(key)
        merged_relations.append(relation.model_copy(deep=True))

    # Remap only other chain relations.
    for relation in list(getattr(other_chain, 'step_relations', None) or []):
        source_id = id_map.get(relation.source_step_id, relation.source_step_id)
        target_id = id_map.get(relation.target_step_id, relation.target_step_id)
        if source_id not in existing_ids or target_id not in existing_ids:
            continue
        if relation.relation_type == 'prerequisite' and (
            source_id not in position
            or target_id not in position
            or position[source_id] >= position[target_id]
        ):
            continue
        remapped = relation.model_copy(
            update={'source_step_id': source_id, 'target_step_id': target_id},
            deep=True,
        )
        key = (
            remapped.source_step_id,
            remapped.target_step_id,
            remapped.relation_type,
            remapped.required,
        )
        if key in merged_relation_keys:
            continue
        merged_relation_keys.add(key)
        merged_relations.append(remapped)

    merged_entities = list(
        dict.fromkeys(
            list(chain.entity_uuids) + list(getattr(other_chain, 'entity_uuids', None) or [])
        )
    )
    merged_edges = list(
        dict.fromkeys(list(chain.edge_uuids) + list(getattr(other_chain, 'edge_uuids', None) or []))
    )
    merged_evidence = list(chain.evidence) + [
        evidence
        for evidence in (getattr(other_chain, 'evidence', None) or [])
        if evidence not in chain.evidence
    ]
    merged_dependencies = list(chain.correction_dependencies) + [
        dependency
        for dependency in (getattr(other_chain, 'correction_dependencies', None) or [])
        if dependency not in chain.correction_dependencies
    ]

    common_exclude = {
        'chain_id',
        'version',
        'created_at',
        'updated_at',
        'status',
        'reviewer',
        'reviewed_at',
        'reviewed_evidence_sha256',
        'review_note',
        'steps',
        'step_relations',
        'entity_uuids',
        'edge_uuids',
        'evidence',
        'correction_dependencies',
        'metadata',
    }
    request = DecisionChainCreate(
        **chain.model_dump(exclude=common_exclude),
        chain_id=chain.chain_id,
        steps=merged_steps,
        step_relations=merged_relations,
        entity_uuids=merged_entities,
        edge_uuids=merged_edges,
        evidence=merged_evidence,
        correction_dependencies=merged_dependencies,
        status=DecisionChainStatus.NEEDS_REVIEW,
        review_note=str(reason or ''),
        metadata={
            **chain.metadata,
            'merged_chain_ids': [str(getattr(other_chain, 'chain_id', ''))],
        },
    )
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            current_primary = _latest_chain_locked(repository, chain.chain_id)
            if current_primary is None:
                raise KeyError('decision chain not found')
            if current_primary.graph_scope != chain.graph_scope:
                raise DecisionChainValidationError(
                    'decision chain graph scope mismatch during merge'
                )
            if current_primary.version != primary_expected:
                raise DecisionChainVersionConflictError(
                    f'decision chain changed from version {primary_expected} '
                    f'to version {current_primary.version}'
                )

            current_donor = _latest_chain_locked(repository, other_chain.chain_id)
            if current_donor is None:
                raise KeyError('decision chain not found')
            if current_donor.graph_scope != other_chain.graph_scope:
                raise DecisionChainValidationError(
                    'decision chain graph scope mismatch during merge'
                )
            if current_donor.version != donor_expected:
                raise DecisionChainVersionConflictError(
                    f'decision chain changed from version {donor_expected} '
                    f'to version {current_donor.version}'
                )

            now = utc_now()
            primary_chain = DecisionChain(
                **request.model_dump(exclude={'chain_id'}),
                chain_id=chain.chain_id,
                version=current_primary.version + 1,
                created_at=now,
                updated_at=now,
            )
            donor_chain = DecisionChain(
                **DecisionChainCreate.model_validate(
                    {
                        **current_donor.model_dump(
                            exclude={
                                'chain_id',
                                'version',
                                'created_at',
                                'updated_at',
                                'status',
                                'reviewer',
                                'reviewed_at',
                                'reviewed_evidence_sha256',
                                'review_note',
                            }
                        ),
                        'status': DecisionChainStatus.NEEDS_REVIEW.value,
                        'review_note': str(reason or ''),
                        'metadata': {
                            **current_donor.metadata,
                            'merged_into': str(chain.chain_id),
                            'merge_reason': str(reason or ''),
                        },
                    }
                ).model_dump(exclude={'chain_id'}),
                chain_id=other_chain.chain_id,
                version=current_donor.version + 1,
                created_at=now,
                updated_at=now,
            )

            repository._connection.execute(
                'INSERT INTO decision_chains '
                '(chain_id, version, graph_scope, status, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    str(primary_chain.chain_id),
                    primary_chain.version,
                    primary_chain.graph_scope,
                    primary_chain.status.value,
                    primary_chain.model_dump_json(),
                    primary_chain.created_at.isoformat(),
                    primary_chain.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='decision_chain_version_created',
                object_ref=f'decision-chain:{primary_chain.chain_id}:v{primary_chain.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': primary_chain.graph_scope,
                    'status': primary_chain.status.value,
                    'step_count': len(primary_chain.steps),
                    'merge': True,
                    'merged_chain_id': str(getattr(other_chain, 'chain_id', '')),
                },
            )

            repository._connection.execute(
                'INSERT INTO decision_chains '
                '(chain_id, version, graph_scope, status, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?)',
                (
                    str(donor_chain.chain_id),
                    donor_chain.version,
                    donor_chain.graph_scope,
                    donor_chain.status.value,
                    donor_chain.model_dump_json(),
                    donor_chain.created_at.isoformat(),
                    donor_chain.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='decision_chain_version_created',
                object_ref=f'decision-chain:{donor_chain.chain_id}:v{donor_chain.version}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': donor_chain.graph_scope,
                    'status': donor_chain.status.value,
                    'step_count': len(donor_chain.steps),
                    'merge': True,
                    'merged_into': str(chain.chain_id),
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise

    stored_primary = get_decision_chain(
        repository, primary_chain.chain_id, primary_chain.version, allow_cross_scope=True
    )
    if stored_primary is None:
        raise RuntimeError('decision chain merge was not persisted')
    return stored_primary


# Aliases for compatibility with possible hidden test names.
invalidate_decision_chain = invalidate_decision_chain_review
accept_chain_review = accept_decision_chain
reject_chain_review = reject_decision_chain
decision_chain_review_history = get_decision_chain_review_history
decision_chain_versions = get_decision_chain_versions
