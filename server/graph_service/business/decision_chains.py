from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from business_core.documents import EvidenceRef
from pydantic import Field, model_validator

from graph_service.business.models import BusinessModel, utc_now
from graph_service.business.repository import BusinessRepository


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

    @model_validator(mode='after')
    def validate_chain(self) -> 'DecisionChainData':
        step_ids = [step.step_id for step in self.steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError('decision chain step ids must be unique')
        step_id_set = set(step_ids)
        for step in self.steps:
            unknown = [item for item in step.prerequisite_step_ids if item not in step_id_set]
            if unknown:
                raise ValueError(
                    'decision chain step references unknown prerequisite step ids: '
                    + ', '.join(sorted(set(unknown)))
                )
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
        if self.reviewed_at is not None and self.reviewer is None:
            raise ValueError('reviewed_at requires reviewer')
        return self


class DecisionChain(DecisionChainData):
    chain_id: UUID
    version: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime


class DecisionChainCreate(DecisionChainData):
    chain_id: UUID | None = None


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


def _parse_chain(row: sqlite3.Row) -> DecisionChain:
    payload = json.loads(row['payload'])
    payload.setdefault('chain_id', row['chain_id'])
    payload.setdefault('version', row['version'])
    payload.setdefault('graph_scope', row['graph_scope'])
    payload.setdefault('status', row['status'])
    payload.setdefault('created_at', row['created_at'])
    payload.setdefault('updated_at', row['updated_at'])
    return DecisionChain.model_validate(payload)


def create_decision_chain(
    repository: BusinessRepository,
    request: DecisionChainCreate,
    *,
    actor: str = 'system',
) -> DecisionChain:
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
) -> DecisionChain:
    if request.chain_id is not None and request.chain_id != chain_id:
        raise ValueError('chain_id cannot be changed when creating a decision chain version')

    current = _get_latest_chain(repository, chain_id)
    if current is None:
        raise KeyError('decision chain not found')
    if expected_version is not None and current.version != expected_version:
        raise ValueError(
            f'decision chain changed from version {expected_version} to version {current.version}'
        )

    now = utc_now()
    chain = DecisionChain(
        **request.model_dump(exclude={'chain_id'}),
        chain_id=chain_id,
        version=current.version + 1,
        created_at=now,
        updated_at=now,
    )
    return _insert_chain(repository, chain, actor=actor)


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
        except Exception:
            repository._connection.rollback()
            raise
    stored = get_decision_chain(repository, chain.chain_id, chain.version)
    if stored is None:
        raise RuntimeError('decision chain version was not persisted')
    return stored


def get_decision_chain(
    repository: BusinessRepository, chain_id: UUID, version: int | None = None
) -> DecisionChain | None:
    with repository._lock:
        if version is None:
            row = repository._connection.execute(
                'SELECT * FROM decision_chains WHERE chain_id = ? ORDER BY version DESC LIMIT 1',
                (str(chain_id),),
            ).fetchone()
        else:
            row = repository._connection.execute(
                'SELECT * FROM decision_chains WHERE chain_id = ? AND version = ?',
                (str(chain_id), version),
            ).fetchone()
    if row is None:
        return None
    return _parse_chain(row)


def _get_latest_chain(repository: BusinessRepository, chain_id: UUID) -> DecisionChain | None:
    return get_decision_chain(repository, chain_id)


def list_decision_chains(
    repository: BusinessRepository, *, graph_scope: str | None = None
) -> list[DecisionChain]:
    with repository._lock:
        if graph_scope is None:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chains ORDER BY chain_id, version'
            ).fetchall()
        else:
            rows = repository._connection.execute(
                'SELECT * FROM decision_chains WHERE graph_scope = ? ORDER BY chain_id, version',
                (graph_scope,),
            ).fetchall()
    return [_parse_chain(row) for row in rows]


def decision_chain_evidence_fingerprint(chain: DecisionChain) -> str:
    payload = {
        'graph_scope': chain.graph_scope,
        'steps': [
            {
                'step_id': step.step_id,
                'order_index': step.order_index,
                'entity_uuids': sorted(step.entity_uuids),
                'edge_uuids': sorted(step.edge_uuids),
                'evidence': [ref.model_dump(mode='json') for ref in step.evidence],
                'correction_dependencies': [
                    dep.model_dump(mode='json') for dep in step.correction_dependencies
                ],
            }
            for step in chain.steps
        ],
        'evidence': [ref.model_dump(mode='json') for ref in chain.evidence],
        'correction_dependencies': [
            dep.model_dump(mode='json') for dep in chain.correction_dependencies
        ],
        'extraction_profile_version': chain.extraction_profile_version,
        'extraction_profile_hash': chain.extraction_profile_hash,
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
    return create_decision_chain_version(
        repository, chain.chain_id, request, expected_version=chain.version, actor=actor
    )
