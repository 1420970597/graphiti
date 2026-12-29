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

from graph_service.business.graph_corrections import (
    correction_document_ids,
    get_correction_history,
)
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

    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            current = _latest_chain_locked(repository, chain_id)
            if current is None:
                raise KeyError('decision chain not found')
            if current.graph_scope != request.graph_scope:
                raise ValueError('decision chain graph scope cannot change across versions')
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
        raise ValueError('graph_scope is required for decision chain reads')
    if resolved_scope is not None:
        # validate
        from graph_service.business.graph_corrections import _require_scope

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


def decision_chain_evidence_fingerprint(chain: DecisionChainData) -> str:
    payload = {
        'graph_scope': chain.graph_scope,
        'title': chain.title,
        'description': chain.description,
        'steps': [
            {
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
            for step in chain.steps
        ],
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


def decision_chain_visible_document_ids(chain: DecisionChain | DecisionChainCreate) -> set[str]:
    ids: set[str] = set()
    for ref in getattr(chain, 'evidence', None) or []:
        if getattr(ref, 'document_id', None):
            ids.add(ref.document_id)
    for step in getattr(chain, 'steps', None) or []:
        for ref in getattr(step, 'evidence', None) or []:
            if getattr(ref, 'document_id', None):
                ids.add(ref.document_id)
    return ids


def _decision_chain_correction_dependency_document_ids(
    chain: DecisionChain | DecisionChainCreate,
    *,
    repository: BusinessRepository | None = None,
    graph_scope: str | None,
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
    chain: DecisionChain | DecisionChainCreate,
    *,
    repository: BusinessRepository | None = None,
    document_store: Any | None = None,
    graph_scope: str | None = None,
    allowed_corpus_ids: set[str] | None = None,
) -> bool:
    scope = graph_scope if graph_scope is not None else getattr(chain, 'graph_scope', None)
    if document_store is None:
        return allowed_corpus_ids is None
    dependency_document_ids = _decision_chain_correction_dependency_document_ids(
        chain, repository=repository, graph_scope=scope
    )
    if dependency_document_ids is None:
        return False
    evidence_refs = [
        *(getattr(chain, 'evidence', None) or []),
        *(
            reference
            for step in (getattr(chain, 'steps', None) or [])
            for reference in (getattr(step, 'evidence', None) or [])
        ),
    ]
    if allowed_corpus_ids is not None:
        # Restricted readers need verifiable corpus provenance. Scenario-field
        # evidence has no corpus, but a chain with no verifiable document still
        # cannot be authorized below.
        for reference in evidence_refs:
            if getattr(reference, 'kind', None) == 'scenario_field':
                continue
            document_id = getattr(reference, 'document_id', None)
            if (
                not isinstance(document_id, str)
                or not document_id.strip()
                or document_id != document_id.strip()
            ):
                return False
    visible_ids = decision_chain_visible_document_ids(chain) | dependency_document_ids
    if allowed_corpus_ids is not None and not visible_ids:
        return False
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


def decision_chain_correction_dependencies_visible(
    chain: DecisionChain | DecisionChainCreate, **kwargs: Any
) -> bool:
    return _decision_chain_correction_dependencies_visible(chain, **kwargs)
