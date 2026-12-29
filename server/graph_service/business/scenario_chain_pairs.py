from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid5

from pydantic import ConfigDict, Field

from graph_service.business.auth import BusinessPrincipal, require_graph_scope
from graph_service.business.decision_chains import (
    DecisionChain,
    DecisionChainStatus,
    decision_chain_correction_dependencies_visible,
    decision_chain_eligible_for_generation,
    decision_chain_evidence_fingerprint,
    get_decision_chain,
)
from graph_service.business.graph_corrections import _require_scope
from graph_service.business.models import BusinessModel, ScenarioSnapshot, utc_now
from graph_service.business.repository import BusinessRepository

NAMESPACE = uuid.UUID('6f9619ff-8b86-d011-b42d-00c04fc964ff')
CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON = (
    'decision chain correction dependencies are not visible'
)


class CombinationStatus(StrEnum):
    ELIGIBLE = 'eligible'
    INELIGIBLE = 'ineligible'
    INVALID = 'invalid'
    BUDGET_TRUNCATED = 'budget_truncated'


class ChainSelection(BusinessModel):
    model_config = ConfigDict(extra='forbid')

    chain_id: UUID
    version: int = Field(ge=1)


class ScenarioSelection(BusinessModel):
    model_config = ConfigDict(extra='forbid')

    scenario_id: UUID
    snapshot_version: int = Field(ge=1)


def scenario_snapshot_content_hash(snapshot: ScenarioSnapshot) -> str:
    payload = {
        'scenario_id': str(snapshot.scenario_id),
        'template_id': str(snapshot.template_id),
        'template_version': snapshot.template_version,
        'snapshot_version': snapshot.snapshot_version,
        'graph_scope': snapshot.graph_scope,
        'data': snapshot.data,
        'has_instantiation': snapshot.has_instantiation,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(',', ':'), default=str).encode('utf-8')
    ).hexdigest()


def stable_combination_id(
    *,
    graph_scope: str,
    chain_id: UUID,
    chain_version: int,
    chain_evidence_fingerprint: str,
    scenario_id: UUID,
    scenario_snapshot_version: int,
    scenario_content_hash: str,
) -> UUID:
    canonical = json.dumps(
        {
            'graph_scope': graph_scope,
            'chain_id': str(chain_id),
            'chain_version': chain_version,
            'chain_evidence_fingerprint': chain_evidence_fingerprint,
            'scenario_id': str(scenario_id),
            'scenario_snapshot_version': scenario_snapshot_version,
            'scenario_content_hash': scenario_content_hash,
        },
        sort_keys=True,
        separators=(',', ':'),
    )
    return uuid5(NAMESPACE, canonical)


class ScenarioChainPair(BusinessModel):
    model_config = ConfigDict(extra='allow')

    pair_id: UUID
    plan_id: UUID
    graph_scope: str = Field(min_length=1, max_length=200)
    chain_id: UUID
    chain_version: int = Field(ge=1)
    chain_evidence_fingerprint: str = Field(min_length=64, max_length=64)
    scenario_id: UUID
    scenario_snapshot_version: int = Field(ge=1)
    scenario_content_hash: str = Field(min_length=64, max_length=64)
    status: CombinationStatus
    blocked_reason: str | None = None
    budget_truncated: bool = False
    scheduled: bool = False
    created_at: datetime


class CombinationPlanCreate(BusinessModel):
    model_config = ConfigDict(extra='forbid')

    graph_scope: str = Field(min_length=1, max_length=200)
    chains: list[ChainSelection] = Field(min_length=1, max_length=10_000)
    scenarios: list[ScenarioSelection] = Field(min_length=1, max_length=10_000)
    budget: int | None = Field(default=None, ge=0)


class CombinationPlan(BusinessModel):
    model_config = ConfigDict(extra='allow')

    plan_id: UUID
    graph_scope: str = Field(min_length=1, max_length=200)
    total_combinations: int = Field(ge=0)
    schedulable_count: int = Field(ge=0)
    budget_truncated: bool = False
    coverage_exhaustive: bool = False
    non_exhaustive: bool = True
    entries: list[ScenarioChainPair] = Field(default_factory=list)
    chains: list[ChainSelection] = Field(default_factory=list)
    scenarios: list[ScenarioSelection] = Field(default_factory=list)
    budget: int | None = None
    request_hash: str | None = None
    created_at: datetime
    created_by: str | None = None
    actor: str | None = None


def _chain_blocked_reason(chain: DecisionChain) -> str | None:
    if not decision_chain_eligible_for_generation(chain):
        status = getattr(chain.status, 'value', chain.status)
        if status != DecisionChainStatus.ACCEPTED.value:
            return 'decision chain is not accepted for generation'
        if not getattr(chain, 'steps', None):
            return 'decision chain has no steps'
        if not all(getattr(step, 'evidence', None) for step in chain.steps):
            return 'decision chain step evidence is missing'
        top_level = getattr(chain, 'evidence', None) or []
        if not top_level and not any(getattr(step, 'evidence', None) for step in chain.steps):
            return 'decision chain evidence is missing'
        return 'decision chain review is invalid'
    return None


def _scenario_snapshot_visible(
    snapshot: ScenarioSnapshot | None,
    *,
    graph_scope: str,
    expected_content_hash: str | None = None,
    principal: BusinessPrincipal | None = None,
) -> bool:
    if snapshot is None or snapshot.graph_scope != graph_scope:
        return False
    if principal is not None and not principal.can_access_all_scopes:
        if not principal.graph_scopes or graph_scope not in principal.graph_scopes:
            return False
    if (
        expected_content_hash is not None
        and scenario_snapshot_content_hash(snapshot) != expected_content_hash
    ):
        return False
    # Scenario-field evidence is derived from this immutable snapshot, so the
    # scope and content-hash check binds the evidence to the visible snapshot.
    return True


def _combination_plan_visible(
    plan: CombinationPlan,
    repository: BusinessRepository,
    document_store: Any,
    principal: BusinessPrincipal | None,
) -> bool:
    # Without a principal, preserve the legacy graph-scope behavior used by
    # service callers that do not perform corpus checks.
    if principal is None:
        return True
    if not principal.can_access_all_scopes:
        if not principal.graph_scopes or plan.graph_scope not in principal.graph_scopes:
            return False
    allowed_corpus_ids = (
        None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    )
    chain_visibility: dict[tuple[UUID, int, str], bool] = {}
    for entry in plan.entries:
        if entry.graph_scope != plan.graph_scope:
            return False
        snapshot = repository.get_snapshot(entry.scenario_id, entry.scenario_snapshot_version)
        if not _scenario_snapshot_visible(
            snapshot,
            graph_scope=plan.graph_scope,
            expected_content_hash=entry.scenario_content_hash,
            principal=principal,
        ):
            return False
        key = (entry.chain_id, entry.chain_version, entry.graph_scope)
        if key not in chain_visibility:
            chain = get_decision_chain(
                repository,
                entry.chain_id,
                entry.chain_version,
                graph_scope=entry.graph_scope,
            )
            if chain is None:
                return False
            chain_visibility[key] = decision_chain_correction_dependencies_visible(
                chain,
                document_store=document_store,
                graph_scope=entry.graph_scope,
                allowed_corpus_ids=allowed_corpus_ids,
            )
        if not chain_visibility[key]:
            # Plans that explicitly record an unavailable chain do not claim
            # access to hidden evidence and remain readable for their caller.
            # Any other outcome (including a previously eligible plan after
            # grant revocation) is hidden until current visibility returns.
            if (
                entry.status == CombinationStatus.INELIGIBLE
                and entry.blocked_reason == CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON
            ):
                continue
            return False
    return True


def create_combination_plan(
    repository: BusinessRepository,
    request: CombinationPlanCreate,
    *,
    document_store: Any = None,
    principal: BusinessPrincipal | None = None,
    actor: str = 'system',
    allowed_corpus_ids: set[str] | None = None,
) -> CombinationPlan:
    graph_scope = _require_scope(request.graph_scope)
    if principal is not None:
        require_graph_scope(principal, graph_scope)
    # Derive corpus visibility from the authenticated principal. Admins may
    # access all corpora; other callers are limited to their assigned corpora.
    # An explicitly supplied allowlist can only narrow that derived scope.
    derived_allowed_corpus_ids: set[str] | None = None
    if principal is not None and not principal.can_access_all_scopes:
        derived_allowed_corpus_ids = set(principal.corpus_ids or set())
    if derived_allowed_corpus_ids is not None:
        if allowed_corpus_ids is None:
            allowed_corpus_ids = derived_allowed_corpus_ids
        else:
            allowed_corpus_ids = set(allowed_corpus_ids) & derived_allowed_corpus_ids

    request_hash = hashlib.sha256(
        json.dumps(
            {
                'graph_scope': graph_scope,
                'chains': [
                    {'chain_id': str(s.chain_id), 'version': s.version} for s in request.chains
                ],
                'scenarios': [
                    {'scenario_id': str(s.scenario_id), 'snapshot_version': s.snapshot_version}
                    for s in request.scenarios
                ],
                'budget': request.budget,
            },
            sort_keys=True,
            separators=(',', ':'),
        ).encode('utf-8')
    ).hexdigest()

    # Resolve inputs first so chain/scenario and current-principal visibility are
    # checked before any request-hash reuse. A plan created by a broader corpus
    # caller must not be reused by a narrower caller with the same request.
    unique_chains: list[ChainSelection] = []
    seen_chains: set[tuple[str, int]] = set()
    for selection in request.chains:
        key = (str(selection.chain_id), int(selection.version))
        if key in seen_chains:
            continue
        seen_chains.add(key)
        unique_chains.append(selection)

    unique_scenarios: list[ScenarioSelection] = []
    seen_scenarios: set[tuple[str, int]] = set()
    for selection in request.scenarios:
        key = (str(selection.scenario_id), int(selection.snapshot_version))
        if key in seen_scenarios:
            continue
        seen_scenarios.add(key)
        unique_scenarios.append(selection)

    # Resolve chains and scenarios with trust-boundary checks.
    resolved_chains: list[tuple[ChainSelection, DecisionChain, str]] = []
    for selection in unique_chains:
        chain = get_decision_chain(
            repository,
            selection.chain_id,
            version=selection.version,
            graph_scope=graph_scope,
        )
        if chain is None:
            raise ValueError('decision chain not found in graph scope')
        if chain.graph_scope != graph_scope:
            raise ValueError('decision chain graph scope mismatch')
        fingerprint = decision_chain_evidence_fingerprint(chain)
        blocked = _chain_blocked_reason(chain)
        # Correction dependency visibility must be checked even when the chain
        # has another blocking reason so a hidden chain never exposes its
        # acceptance/review state to a caller without corpus access.
        if document_store is not None and not decision_chain_correction_dependencies_visible(
            chain,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
        ):
            blocked = CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON
        resolved_chains.append((selection, chain, blocked or ''))

    resolved_scenarios: list[tuple[ScenarioSelection, ScenarioSnapshot, str | None]] = []
    for selection in unique_scenarios:
        snapshot = repository.get_snapshot(selection.scenario_id, selection.snapshot_version)
        if snapshot is None:
            raise ValueError('scenario snapshot not found')
        if snapshot.graph_scope is not None and snapshot.graph_scope != graph_scope:
            raise ValueError('scenario snapshot graph scope mismatch')
        if snapshot.graph_scope is None:
            raise ValueError('scenario snapshot graph scope is missing')
        if not _scenario_snapshot_visible(
            snapshot,
            graph_scope=graph_scope,
            principal=principal,
        ):
            raise ValueError('scenario snapshot graph scope mismatch')
        resolved_scenarios.append((selection, snapshot, None))

    existing_plans = list_combination_plans(
        repository,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
    )
    matching_plans = [
        existing
        for existing in existing_plans
        if getattr(existing, 'request_hash', None) == request_hash
        and _combination_plan_visible(existing, repository, document_store, principal)
    ]
    # Preserve authorized idempotency: prefer the caller's own reusable plan
    # before falling back to another currently visible equivalent plan.
    for existing in matching_plans:
        if existing.created_by == actor:
            return existing
    if matching_plans:
        return matching_plans[0]

    now = utc_now()
    plan_id = uuid.uuid4()
    budget = request.budget

    # First pass: determine eligibility per combination.
    entries: list[ScenarioChainPair] = []
    eligible_entry_indices: list[int] = []
    for _chain_selection, chain, chain_blocked in resolved_chains:
        fingerprint = decision_chain_evidence_fingerprint(chain)
        for _scenario_selection, snapshot, _ in resolved_scenarios:
            content_hash = scenario_snapshot_content_hash(snapshot)
            pair_id = stable_combination_id(
                graph_scope=graph_scope,
                chain_id=chain.chain_id,
                chain_version=chain.version,
                chain_evidence_fingerprint=fingerprint,
                scenario_id=snapshot.scenario_id,
                scenario_snapshot_version=snapshot.snapshot_version,
                scenario_content_hash=content_hash,
            )
            if chain_blocked:
                status = CombinationStatus.INELIGIBLE
                reason = chain_blocked
            else:
                status = CombinationStatus.ELIGIBLE
                reason = None
            entry = ScenarioChainPair(
                pair_id=pair_id,
                plan_id=plan_id,
                graph_scope=graph_scope,
                chain_id=chain.chain_id,
                chain_version=chain.version,
                chain_evidence_fingerprint=fingerprint,
                scenario_id=snapshot.scenario_id,
                scenario_snapshot_version=snapshot.snapshot_version,
                scenario_content_hash=content_hash,
                status=status,
                blocked_reason=reason,
                budget_truncated=False,
                scheduled=False,
                created_at=now,
            )
            if status == CombinationStatus.ELIGIBLE:
                eligible_entry_indices.append(len(entries))
            entries.append(entry)

    # Budget truncation: schedule first `budget` eligible entries in plan order.
    budget_truncated = False
    if budget is not None:
        to_schedule = min(budget, len(eligible_entry_indices))
        scheduled_indices = set(eligible_entry_indices[:to_schedule])
        for idx in eligible_entry_indices:
            if idx in scheduled_indices:
                entries[idx].scheduled = True
                entries[idx].status = CombinationStatus.ELIGIBLE
            else:
                entries[idx].status = CombinationStatus.BUDGET_TRUNCATED
                entries[idx].blocked_reason = 'combination not scheduled due to budget'
                entries[idx].budget_truncated = True
                budget_truncated = True
    else:
        for idx in eligible_entry_indices:
            entries[idx].scheduled = True

    schedulable_count = sum(1 for e in entries if e.scheduled)

    plan = CombinationPlan(
        plan_id=plan_id,
        graph_scope=graph_scope,
        total_combinations=len(entries),
        schedulable_count=schedulable_count,
        budget_truncated=budget_truncated,
        coverage_exhaustive=False,
        non_exhaustive=True,
        entries=entries,
        chains=unique_chains,
        scenarios=unique_scenarios,
        budget=budget,
        request_hash=request_hash,
        created_at=now,
        created_by=actor,
        actor=actor,
    )

    # Persist plan + pairs in one transaction.
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            repository._connection.execute(
                'INSERT INTO combination_plans (plan_id, graph_scope, payload, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?)',
                (
                    str(plan.plan_id),
                    plan.graph_scope,
                    plan.model_dump_json(),
                    plan.created_at.isoformat(),
                    plan.created_at.isoformat(),
                ),
            )
            for entry in entries:
                # A stable combination identity may already have been persisted
                # by an earlier plan (for example one with a different budget).
                # Preserve that immutable record instead of attempting a
                # duplicate insert.
                repository._connection.execute(
                    'INSERT INTO scenario_chain_pairs '
                    '(pair_id, plan_id, graph_scope, chain_id, chain_version, '
                    'scenario_id, scenario_snapshot_version, payload, created_at) '
                    'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) '
                    'ON CONFLICT(plan_id, pair_id) DO NOTHING',
                    (
                        str(entry.pair_id),
                        str(plan.plan_id),
                        entry.graph_scope,
                        str(entry.chain_id),
                        entry.chain_version,
                        str(entry.scenario_id),
                        entry.scenario_snapshot_version,
                        entry.model_dump_json(),
                        entry.created_at.isoformat(),
                    ),
                )
            repository.record_audit(
                actor=actor,
                action='combination_plan_created',
                object_ref=f'combination-plan:{plan.plan_id}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'graph_scope': plan.graph_scope,
                    'total_combinations': plan.total_combinations,
                    'schedulable_count': plan.schedulable_count,
                    'budget_truncated': plan.budget_truncated,
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise

    stored = get_combination_plan(repository, plan.plan_id, graph_scope=graph_scope)
    if stored is None:
        raise RuntimeError('combination plan was not persisted')
    return stored


def get_combination_plan(
    repository: BusinessRepository,
    plan_id: UUID | str,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allow_cross_scope: bool = False,
    admin: bool = False,
) -> CombinationPlan | None:
    from graph_service.business.decision_chains import _read_scope_requested

    pid = plan_id if isinstance(plan_id, UUID) else UUID(str(plan_id))
    resolved_scope, _cross = _read_scope_requested(
        graph_scope=graph_scope,
        scope=scope,
        allow_cross_scope=allow_cross_scope,
        admin=admin,
        allow_all_scopes=(principal is not None and principal.can_access_all_scopes),
    )
    if principal is not None and resolved_scope is not None:
        require_graph_scope(principal, resolved_scope)
    with repository._lock:
        if resolved_scope is None:
            row = repository._connection.execute(
                'SELECT * FROM combination_plans WHERE plan_id = ?',
                (str(pid),),
            ).fetchone()
        else:
            row = repository._connection.execute(
                'SELECT * FROM combination_plans WHERE plan_id = ? AND graph_scope = ?',
                (str(pid), resolved_scope),
            ).fetchone()
    if row is None:
        return None
    plan = CombinationPlan.model_validate(json.loads(row['payload']))
    if resolved_scope is not None and plan.graph_scope != resolved_scope:
        return None
    if not _combination_plan_visible(plan, repository, document_store, principal):
        return None
    return plan


def list_combination_plans(
    repository: BusinessRepository,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    limit: int = 100,
    offset: int = 0,
    allow_cross_scope: bool = False,
    cross_scope: bool = False,
    admin: bool = False,
    allow_all_scopes: bool = False,
) -> list[CombinationPlan]:
    from graph_service.business.decision_chains import _read_scope_requested

    if (
        principal is not None
        and not allow_all_scopes
        and not admin
        and not allow_cross_scope
        and not cross_scope
    ):
        allow_all_scopes = principal.can_access_all_scopes
    resolved_scope, _cross = _read_scope_requested(
        graph_scope=graph_scope,
        scope=scope,
        allow_cross_scope=allow_cross_scope,
        cross_scope=cross_scope,
        admin=admin,
        allow_all_scopes=allow_all_scopes,
    )
    if principal is not None and resolved_scope is not None:
        require_graph_scope(principal, resolved_scope)
    with repository._lock:
        if resolved_scope is None:
            rows = repository._connection.execute(
                'SELECT payload FROM combination_plans ORDER BY created_at DESC, plan_id DESC LIMIT ? OFFSET ?',
                (limit, offset),
            ).fetchall()
        else:
            rows = repository._connection.execute(
                'SELECT payload FROM combination_plans WHERE graph_scope = ? '
                'ORDER BY created_at DESC, plan_id DESC LIMIT ? OFFSET ?',
                (resolved_scope, limit, offset),
            ).fetchall()
    plans = [CombinationPlan.model_validate(json.loads(row['payload'])) for row in rows]
    if resolved_scope is not None:
        plans = [p for p in plans if p.graph_scope == resolved_scope]
    plans = [
        plan
        for plan in plans
        if _combination_plan_visible(plan, repository, document_store, principal)
    ]
    return plans


def get_scenario_chain_pair(
    repository: BusinessRepository,
    pair_id: UUID | str,
    *,
    plan_id: UUID | str | None = None,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allow_cross_scope: bool = False,
    cross_scope: bool = False,
    admin: bool = False,
    allow_all_scopes: bool = False,
) -> ScenarioChainPair | None:
    from graph_service.business.decision_chains import _read_scope_requested

    pid = pair_id if isinstance(pair_id, UUID) else UUID(str(pair_id))
    plan_pid = (
        None
        if plan_id is None
        else (plan_id if isinstance(plan_id, UUID) else UUID(str(plan_id)))
    )
    if (
        principal is not None
        and not allow_all_scopes
        and not admin
        and not allow_cross_scope
        and not cross_scope
    ):
        allow_all_scopes = principal.can_access_all_scopes
    resolved_scope, _cross = _read_scope_requested(
        graph_scope=graph_scope,
        scope=scope,
        allow_cross_scope=allow_cross_scope,
        cross_scope=cross_scope,
        admin=admin,
        allow_all_scopes=allow_all_scopes,
    )
    if principal is not None and resolved_scope is not None:
        require_graph_scope(principal, resolved_scope)
    clauses = ['pair_id = ?']
    parameters: list[str] = [str(pid)]
    if plan_pid is not None:
        clauses.append('plan_id = ?')
        parameters.append(str(plan_pid))
    if resolved_scope is not None:
        clauses.append('graph_scope = ?')
        parameters.append(resolved_scope)
    with repository._lock:
        rows = repository._connection.execute(
            f'SELECT payload FROM scenario_chain_pairs WHERE {" AND ".join(clauses)} '
            'ORDER BY created_at DESC, plan_id DESC',
            parameters,
        ).fetchall()
    candidates: list[tuple[ScenarioChainPair, CombinationPlan | None]] = []
    for row in rows:
        pair = ScenarioChainPair.model_validate(json.loads(row['payload']))
        if resolved_scope is not None and pair.graph_scope != resolved_scope:
            continue
        if principal is not None:
            accessible_plan = get_combination_plan(
                repository,
                pair.plan_id,
                graph_scope=pair.graph_scope,
                principal=principal,
                document_store=document_store,
            )
            if accessible_plan is None:
                continue
            candidates.append((pair, accessible_plan))
        else:
            candidates.append((pair, None))
    if not candidates:
        return None
    if principal is not None:
        for pair, accessible_plan in candidates:
            if (
                accessible_plan is not None
                and accessible_plan.created_by == principal.subject
            ):
                return pair
    return candidates[0][0]
