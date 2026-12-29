from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any, Awaitable, Callable
from uuid import UUID, uuid4

from pydantic import ConfigDict, Field, model_validator

from graph_service.business.auth import BusinessPrincipal, require_graph_scope
from graph_service.business.decision_chains import (
    DecisionChain,
    get_decision_chain,
)
from graph_service.business.models import BusinessModel, ScenarioSnapshot, utc_now
from graph_service.business.repository import BusinessRepository
from graph_service.business.scenario_chain_pairs import (
    CombinationPlan,
    CombinationStatus,
    ScenarioChainPair,
    get_combination_plan,
    get_scenario_chain_pair,
    scenario_snapshot_content_hash,
)

LLMCall = Callable[[str], Awaitable[str]]

QUESTION_PROMPT_VERSION = 'chain-scenario-question.v1'
QUESTION_GENERATION_VERSION = 'chain-scenario-question-generation.v1'


class QuestionGenerationStatus(StrEnum):
    PENDING = 'pending'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'


QuestionGenerationState = QuestionGenerationStatus
QuestionStatus = QuestionGenerationStatus


class QuestionGenerationResult(BusinessModel):
    model_config = ConfigDict(extra='allow')

    generation_id: UUID
    pair_id: UUID
    plan_id: UUID
    graph_scope: str = Field(min_length=1, max_length=200)
    chain_id: UUID
    chain_version: int = Field(ge=1)
    chain_evidence_fingerprint: str = Field(min_length=64, max_length=64)
    scenario_id: UUID
    scenario_snapshot_version: int = Field(ge=1)
    scenario_content_hash: str = Field(min_length=64, max_length=64)
    status: QuestionGenerationStatus
    question: str | None = None
    reason: str | None = None
    blocked_reason: str | None = None
    failure_reason: str | None = None
    evidence: list[Any] = Field(default_factory=list)
    evidence_package: list[Any] = Field(default_factory=list)
    model_id: str | None = None
    prompt_version: str = QUESTION_PROMPT_VERSION
    generation_version: str = QUESTION_GENERATION_VERSION
    chain_snapshot: dict[str, Any] | None = None
    scenario_snapshot: dict[str, Any] | None = None
    scenario_context: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime

    @model_validator(mode='after')
    def _sync_aliases(self) -> 'QuestionGenerationResult':
        if self.blocked_reason is None:
            self.blocked_reason = self.reason
        if self.failure_reason is None:
            self.failure_reason = self.reason
        if self.reason is None:
            self.reason = self.blocked_reason or self.failure_reason
        if not self.evidence_package and self.evidence:
            self.evidence_package = list(self.evidence)
        if not self.evidence and self.evidence_package:
            self.evidence = list(self.evidence_package)
        return self


ChainScenarioQuestion = QuestionGenerationResult
ScenarioChainQuestion = QuestionGenerationResult
QuestionGeneration = QuestionGenerationResult
ChainScenarioQuestionGeneration = QuestionGenerationResult


def _sanitize_reason(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = ' '.join(text.split())
    return text[:500]


def _frozen_scenario(snapshot: ScenarioSnapshot) -> dict[str, Any]:
    return {
        'scenario_id': str(snapshot.scenario_id),
        'template_id': str(snapshot.template_id),
        'template_version': snapshot.template_version,
        'snapshot_version': snapshot.snapshot_version,
        'graph_scope': snapshot.graph_scope,
        'data': snapshot.data,
        'has_instantiation': snapshot.has_instantiation,
        'created_at': snapshot.created_at.isoformat() if snapshot.created_at else None,
    }


def _build_prompt(pair: ScenarioChainPair, scenario: ScenarioSnapshot, chain: DecisionChain) -> str:
    scenario_context = json.dumps(scenario.data, ensure_ascii=False, sort_keys=True)
    evidence = getattr(chain, 'evidence', None) or []
    evidence_text = json.dumps(evidence, ensure_ascii=False, default=str)
    return (
        '仅依据提供的场景信息和图谱证据，生成一个自然语言的业务运营需求问题。'
        '不要输出答案或分析过程，只输出问题本身。'
        '问题应可由证据解释，并保留场景上下文。\n'
        f'场景信息：{scenario_context}\n'
        f'证据：{evidence_text}'
    )


def _row_to_result(row: Any) -> QuestionGenerationResult | None:
    if row is None:
        return None
    try:
        return QuestionGenerationResult.model_validate(json.loads(row['payload']))
    except Exception:
        return None


def get_question_generation(
    repository: BusinessRepository,
    generation_id: UUID | str,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
) -> QuestionGenerationResult | None:
    from graph_service.business.graph_corrections import _require_scope

    gid = generation_id if isinstance(generation_id, UUID) else UUID(str(generation_id))
    resolved_scope = graph_scope if graph_scope is not None else scope
    if resolved_scope is not None:
        resolved_scope = _require_scope(resolved_scope)
    if principal is not None and resolved_scope is not None:
        require_graph_scope(principal, resolved_scope)
    with repository._lock:
        if resolved_scope is None:
            row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations WHERE generation_id = ?',
                (str(gid),),
            ).fetchone()
        else:
            row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations WHERE generation_id = ? AND graph_scope = ?',
                (str(gid), resolved_scope),
            ).fetchone()
    if row is None:
        return None
    result = _row_to_result(row)
    if result is None:
        return None
    if resolved_scope is not None and result.graph_scope != resolved_scope:
        return None
    return result


def get_question_generation_by_pair(
    repository: BusinessRepository,
    pair_id: UUID | str,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
) -> QuestionGenerationResult | None:
    from graph_service.business.graph_corrections import _require_scope

    pid = pair_id if isinstance(pair_id, UUID) else UUID(str(pair_id))
    resolved_scope = graph_scope if graph_scope is not None else scope
    if resolved_scope is not None:
        resolved_scope = _require_scope(resolved_scope)
    if principal is not None and resolved_scope is not None:
        require_graph_scope(principal, resolved_scope)
    with repository._lock:
        if resolved_scope is None:
            row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations WHERE pair_id = ? '
                'ORDER BY updated_at DESC, generation_id DESC LIMIT 1',
                (str(pid),),
            ).fetchone()
        else:
            row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations WHERE pair_id = ? AND graph_scope = ? '
                'ORDER BY updated_at DESC, generation_id DESC LIMIT 1',
                (str(pid), resolved_scope),
            ).fetchone()
    if row is None:
        return None
    result = _row_to_result(row)
    if result is None:
        return None
    if resolved_scope is not None and result.graph_scope != resolved_scope:
        return None
    return result


def list_question_generations(
    repository: BusinessRepository,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    plan_id: UUID | str | None = None,
    pair_id: UUID | str | None = None,
    status: QuestionGenerationStatus | str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[QuestionGenerationResult]:
    from graph_service.business.graph_corrections import _require_scope

    resolved_scope = graph_scope if graph_scope is not None else scope
    if resolved_scope is not None:
        resolved_scope = _require_scope(resolved_scope)
    if principal is not None and resolved_scope is not None:
        require_graph_scope(principal, resolved_scope)
    sql = 'SELECT payload FROM chain_scenario_question_generations'
    params: list[Any] = []
    clauses: list[str] = []
    if resolved_scope is not None:
        clauses.append('graph_scope = ?')
        params.append(resolved_scope)
    if plan_id is not None:
        clauses.append('plan_id = ?')
        params.append(str(plan_id))
    if pair_id is not None:
        clauses.append('pair_id = ?')
        params.append(str(pair_id))
    if status is not None:
        clauses.append('status = ?')
        params.append(str(status))
    if clauses:
        sql += ' WHERE ' + ' AND '.join(clauses)
    sql += ' ORDER BY updated_at DESC, generation_id DESC LIMIT ? OFFSET ?'
    params.extend([limit, offset])
    with repository._lock:
        rows = repository._connection.execute(sql, params).fetchall()
    results: list[QuestionGenerationResult] = []
    for row in rows:
        result = _row_to_result(row)
        if result is not None:
            results.append(result)
    return results


def _persist_result(
    repository: BusinessRepository,
    result: QuestionGenerationResult,
    *,
    actor: str,
) -> QuestionGenerationResult:
    payload = result.model_dump_json()
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            repository._connection.execute(
                'INSERT OR REPLACE INTO chain_scenario_question_generations '
                '(generation_id, pair_id, plan_id, graph_scope, payload, status, created_at, updated_at) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                (
                    str(result.generation_id),
                    str(result.pair_id),
                    str(result.plan_id),
                    result.graph_scope,
                    payload,
                    str(result.status),
                    result.created_at.isoformat(),
                    result.updated_at.isoformat(),
                ),
            )
            repository.record_audit(
                actor=actor,
                action='chain_scenario_question_generation',
                object_ref=f'question-generation:{result.generation_id}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'pair_id': str(result.pair_id),
                    'status': str(result.status),
                    'reason': result.reason,
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise
    return result


def _validate_scope_and_evidence(
    repository: BusinessRepository,
    pair: ScenarioChainPair,
    *,
    graph_scope: str,
    principal: BusinessPrincipal | None,
    document_store: Any,
    allowed_corpus_ids: set[str] | None,
) -> tuple[Any, Any, str | None]:
    if principal is not None:
        try:
            require_graph_scope(principal, graph_scope)
        except Exception as exc:
            return None, None, _sanitize_reason(exc) or 'graph scope denied'
    if pair.graph_scope != graph_scope:
        return None, None, 'combination graph scope mismatch'

    scenario = repository.get_snapshot(pair.scenario_id, pair.scenario_snapshot_version)
    if scenario is None:
        return None, None, 'scenario snapshot not found'
    if scenario.graph_scope is not None and scenario.graph_scope != graph_scope:
        return None, None, 'scenario snapshot graph scope mismatch'
    if scenario.graph_scope is None:
        return None, None, 'scenario snapshot graph scope is missing'
    current_hash = scenario_snapshot_content_hash(scenario)
    if current_hash != pair.scenario_content_hash:
        return None, None, 'scenario snapshot drifted'

    chain = get_decision_chain(
        repository,
        pair.chain_id,
        version=pair.chain_version,
        graph_scope=graph_scope,
    )
    if chain is None:
        return None, None, 'decision chain not found in graph scope'
    if chain.graph_scope != graph_scope:
        return None, None, 'decision chain graph scope mismatch'
    from graph_service.business.decision_chains import decision_chain_evidence_fingerprint

    fp = decision_chain_evidence_fingerprint(chain)
    if fp != pair.chain_evidence_fingerprint:
        return None, None, 'decision chain evidence fingerprint drifted'

    from graph_service.business.scenario_chain_pairs import _chain_blocked_reason

    blocked = _chain_blocked_reason(chain)
    if blocked:
        return chain, scenario, blocked

    if document_store is not None:
        from graph_service.business.decision_chains import decision_chain_correction_dependencies_visible

        visible = decision_chain_correction_dependencies_visible(
            chain,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=allowed_corpus_ids,
        )
        if not visible:
            return chain, scenario, 'decision chain correction dependencies are not visible'

    evidence = getattr(chain, 'evidence', None) or []
    step_evidence = []
    for step in getattr(chain, 'steps', None) or []:
        step_evidence.extend(getattr(step, 'evidence', None) or [])
    if not evidence and not step_evidence:
        return chain, scenario, 'decision chain evidence is missing'

    if not isinstance(scenario.data, dict):
        return chain, scenario, 'scenario snapshot data is invalid'

    return chain, scenario, None


async def generate_question_for_pair(
    repository: BusinessRepository,
    pair: ScenarioChainPair,
    *,
    graph_scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
    llm_call: LLMCall | None = None,
    model_id: str | None = None,
    actor: str = 'system',
    force: bool = False,
) -> QuestionGenerationResult:
    scope = (graph_scope or pair.graph_scope)
    if isinstance(scope, str):
        scope = scope.strip() or pair.graph_scope

    existing = get_question_generation_by_pair(repository, pair.pair_id, graph_scope=scope)
    if existing is not None and existing.status == QuestionGenerationStatus.SUCCEEDED and not force:
        return existing

    now = utc_now()
    generation_id = uuid4()
    running = QuestionGenerationResult(
        generation_id=generation_id,
        pair_id=pair.pair_id,
        plan_id=pair.plan_id,
        graph_scope=scope,
        chain_id=pair.chain_id,
        chain_version=pair.chain_version,
        chain_evidence_fingerprint=pair.chain_evidence_fingerprint,
        scenario_id=pair.scenario_id,
        scenario_snapshot_version=pair.scenario_snapshot_version,
        scenario_content_hash=pair.scenario_content_hash,
        status=QuestionGenerationStatus.RUNNING,
        model_id=model_id,
        created_at=now,
        updated_at=now,
    )
    _persist_result(repository, running, actor=actor)

    chain, scenario, blocked = _validate_scope_and_evidence(
        repository,
        pair,
        graph_scope=scope,
        principal=principal,
        document_store=document_store,
        allowed_corpus_ids=allowed_corpus_ids,
    )
    if blocked is not None:
        failed = running.model_copy(update={
            'status': QuestionGenerationStatus.FAILED,
            'reason': _sanitize_reason(blocked),
            'blocked_reason': _sanitize_reason(blocked),
            'failure_reason': _sanitize_reason(blocked),
            'updated_at': utc_now(),
        })
        _persist_result(repository, failed, actor=actor)
        return failed

    assert chain is not None and scenario is not None

    if llm_call is None:
        reason = 'LLM provider is not configured'
        failed = running.model_copy(update={
            'status': QuestionGenerationStatus.FAILED,
            'reason': reason,
            'blocked_reason': reason,
            'failure_reason': reason,
            'updated_at': utc_now(),
        })
        _persist_result(repository, failed, actor=actor)
        return failed

    evidence = getattr(chain, 'evidence', None) or []
    step_evidence = []
    for step in getattr(chain, 'steps', None) or []:
        step_evidence.extend(getattr(step, 'evidence', None) or [])
    all_evidence = list(evidence) + list(step_evidence)
    if not all_evidence:
        reason = 'evidence insufficient for question generation'
        failed = running.model_copy(update={
            'status': QuestionGenerationStatus.FAILED,
            'reason': reason,
            'blocked_reason': reason,
            'failure_reason': reason,
            'updated_at': utc_now(),
        })
        _persist_result(repository, failed, actor=actor)
        return failed

    prompt = _build_prompt(pair, scenario, chain)
    try:
        response = await llm_call(prompt)
    except Exception as exc:
        reason = _sanitize_reason(exc) or 'question generation failed'
        failed = running.model_copy(update={
            'status': QuestionGenerationStatus.FAILED,
            'reason': reason,
            'blocked_reason': reason,
            'failure_reason': reason,
            'updated_at': utc_now(),
        })
        _persist_result(repository, failed, actor=actor)
        return failed

    question = str(response).strip() if response is not None else ''
    if not question:
        reason = 'LLM returned an empty question'
        failed = running.model_copy(update={
            'status': QuestionGenerationStatus.FAILED,
            'reason': reason,
            'blocked_reason': reason,
            'failure_reason': reason,
            'updated_at': utc_now(),
        })
        _persist_result(repository, failed, actor=actor)
        return failed

    succeeded = running.model_copy(update={
        'status': QuestionGenerationStatus.SUCCEEDED,
        'question': question,
        'reason': None,
        'blocked_reason': None,
        'failure_reason': None,
        'evidence': all_evidence,
        'evidence_package': all_evidence,
        'chain_snapshot': {'chain_id': str(chain.chain_id), 'version': chain.version},
        'scenario_snapshot': _frozen_scenario(scenario),
        'scenario_context': scenario.data,
        'updated_at': utc_now(),
    })
    _persist_result(repository, succeeded, actor=actor)
    return succeeded


async def generate_questions_for_plan(
    repository: BusinessRepository,
    plan_id: UUID | str,
    *,
    graph_scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
    llm_call: LLMCall | None = None,
    model_id: str | None = None,
    actor: str = 'system',
    only_eligible: bool = True,
    force: bool = False,
) -> list[QuestionGenerationResult]:
    plan = get_combination_plan(repository, plan_id, graph_scope=graph_scope, principal=principal)
    if plan is None:
        raise ValueError('combination plan not found')
    scope = graph_scope or plan.graph_scope
    results: list[QuestionGenerationResult] = []
    for pair in plan.entries:
        if pair.status != CombinationStatus.ELIGIBLE:
            continue
        existing = get_question_generation_by_pair(repository, pair.pair_id, graph_scope=scope)
        if existing is not None and existing.status == QuestionGenerationStatus.SUCCEEDED and not force:
            results.append(existing)
            continue
        result = await generate_question_for_pair(
            repository,
            pair,
            graph_scope=scope,
            principal=principal,
            document_store=document_store,
            allowed_corpus_ids=allowed_corpus_ids,
            llm_call=llm_call,
            model_id=model_id,
            actor=actor,
            force=force,
        )
        results.append(result)
    return results


generate_question_for_combination = generate_question_for_pair
generate_questions_for_combinations = generate_questions_for_plan
generate_chain_scenario_question = generate_question_for_pair
generate_chain_scenario_questions = generate_questions_for_plan
generate_scenario_chain_question = generate_question_for_pair
generate_scenario_chain_questions = generate_questions_for_plan
create_question_generation = generate_question_for_pair
create_question_generations = generate_questions_for_plan
