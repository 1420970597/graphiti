from __future__ import annotations

import asyncio
import hashlib
import json
import re
import sqlite3
from collections.abc import Awaitable, Callable, Iterable
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4, uuid5

from pydantic import ConfigDict, Field, field_validator, model_validator

from graph_service.business.auth import BusinessPrincipal, require_graph_scope
from graph_service.business.decision_chains import (
    DecisionChain,
    decision_chain_correction_dependencies_visible,
    decision_chain_eligible_for_generation,
    decision_chain_evidence_fingerprint,
    get_decision_chain,
)
from graph_service.business.generation_diagnostics import (
    GEN_QUESTION_GENERATION_FAILED,
    STAGE_QUESTION_GENERATION,
    classify_generation_failure,
    make_generation_diagnostic,
)
from graph_service.business.models import (
    BusinessModel,
    ScenarioSnapshot,
    ScenarioTemplate,
    TemplateStatus,
    utc_now,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.scenario_chain_pairs import (
    CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON,
    CombinationPlan,
    CombinationStatus,
    ScenarioChainPair,
    _chain_blocked_reason,
    get_combination_plan,
    scenario_snapshot_content_hash,
)

LLMCall = Callable[[str], Awaitable[str]]

QUESTION_PROMPT_VERSION = 'chain-scenario-question.v1'
QUESTION_GENERATION_VERSION = 'chain-scenario-question-generation.v2'
QUESTION_VALIDATION_VERSION = 'question-validation.v1'
QUESTION_PROMPT_TEMPLATE_ID = 'chain-scenario-question'
QUESTION_PROMPT_TEMPLATE_VERSION = 'v1'
QUESTION_GENERATION_NAMESPACE = UUID('c2f8a8de-6b4f-5a1e-9c2d-8c2b7a4f6e11')
QUESTION_GENERATION_WAIT_SECONDS = 5.0
QUESTION_GENERATION_LEASE_SECONDS = 300.0
QUESTION_MIN_LENGTH = 6
QUESTION_MAX_LENGTH = 4000

QUESTION_PROMPT_TEMPLATE = (
    '你是离线训练数据制备的问题生成器。仅依据提供的当前场景信息、决策链路上下文和图谱证据，'
    '生成一个自然语言的业务运营需求问题。\n'
    '规则：\n'
    '1. 只输出问题本身，不要输出答案、分析过程、解释、编号、Markdown 或 JSON。\n'
    '2. 问题须体现当前场景的关键约束或目标，并把决策链路作为隐式结构约束；'
    '不得把链路步骤 ID、步骤标题或内部结构直接拼入问题文本。\n'
    '3. 不得把场景信息或图谱证据未支持的事实表述为已知条件；问题须可由提供的证据解释。\n'
    '4. 只生成一个问题，使用自然语言并以问号结尾。\n'
    '当前场景信息：\n{scenario_context}\n'
    '场景快照与模板来源：\n{scenario_provenance}\n'
    '决策链路隐式上下文（仅供约束，不得直接引用内部标识）：\n{chain_context}\n'
    '证据包：\n{evidence_context}\n'
)

QUESTION_PROMPT_TEMPLATE_SHA256 = hashlib.sha256(
    QUESTION_PROMPT_TEMPLATE.encode('utf-8')
).hexdigest()

_INTERROGATIVE_PATTERN = re.compile(
    r'(\?|？|\b(?:what|how|which|why|when|who|where|whether|should|can|does|do|is|are|will|would|could)\b|'
    r'什么|如何|怎样|怎么|哪些|哪|是否|为什么|为何|谁|何时|多少|能否|可否)',
    re.IGNORECASE,
)
_ANSWER_MARKER_PATTERN = re.compile(
    r'(^\s*(?:答案|回答|分析|answer|analysis|reasoning)\s*[:：]|'
    r'分析过程|最终答案|final answer)',
    re.IGNORECASE,
)


class QuestionGenerationStatus(StrEnum):
    PENDING = 'pending'
    RUNNING = 'running'
    SUCCEEDED = 'succeeded'
    FAILED = 'failed'


class QuestionReviewStatus(StrEnum):
    NEEDS_REVIEW = 'needs_review'
    APPROVED = 'approved'
    REJECTED = 'rejected'
    NOT_GENERATABLE = 'not_generatable'


QuestionGenerationState = QuestionGenerationStatus
QuestionStatus = QuestionGenerationStatus


class QuestionGenerationNotFoundError(ValueError):
    """Raised when a question generation or its plan/pair is not visible."""


class QuestionGenerationConflictError(ValueError):
    """Raised when a review or edit conflicts with the current generation state."""


class QuestionGenerationReviewEvent(BusinessModel):
    decision: QuestionReviewStatus
    actor: str = Field(min_length=1, max_length=200)
    reason: str | None = Field(default=None, max_length=2000)
    previous_question: str | None = None
    new_question: str | None = None
    revision: int = Field(ge=1)
    reviewed_at: datetime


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
    scenario_template_id: UUID | None = None
    scenario_template_version: int | None = None
    scenario_template_sha256: str | None = None
    status: QuestionGenerationStatus
    question: str | None = None
    original_question: str | None = None
    reason: str | None = None
    blocked_reason: str | None = None
    failure_reason: str | None = None
    evidence: list[Any] = Field(default_factory=list)
    evidence_package: list[Any] = Field(default_factory=list)
    model_id: str | None = None
    provider_base_url: str | None = None
    provider_config_fingerprint: str | None = None
    generation_parameters: dict[str, Any] = Field(default_factory=dict)
    prompt_version: str = QUESTION_PROMPT_VERSION
    prompt_template_id: str = QUESTION_PROMPT_TEMPLATE_ID
    prompt_template_version: str = QUESTION_PROMPT_TEMPLATE_VERSION
    prompt_template_sha256: str | None = None
    prompt_template_snapshot: str | None = None
    prompt_sha256: str | None = None
    generation_version: str = QUESTION_GENERATION_VERSION
    validation_version: str = QUESTION_VALIDATION_VERSION
    validation_errors: list[str] = Field(default_factory=list)
    validated: bool = False
    chain_snapshot: dict[str, Any] | None = None
    chain_snapshot_sha256: str | None = None
    scenario_snapshot: dict[str, Any] | None = None
    scenario_snapshot_sha256: str | None = None
    template_snapshot: dict[str, Any] | None = None
    template_snapshot_sha256: str | None = None
    scenario_context: dict[str, Any] | None = None
    coverage_units: list[str] = Field(default_factory=list)
    review_status: QuestionReviewStatus = QuestionReviewStatus.NEEDS_REVIEW
    review_reason: str | None = Field(default=None, max_length=2000)
    reviewed_by: str | None = Field(default=None, max_length=200)
    reviewed_at: datetime | None = None
    revision: int = Field(default=1, ge=1)
    attempt: int = Field(default=1, ge=1)
    attempt_token: str | None = Field(default=None, max_length=128)
    lease_owner: str | None = Field(default=None, max_length=200)
    lease_expires_at: datetime | None = None
    review_history: list[QuestionGenerationReviewEvent] = Field(default_factory=list)
    export_eligible: bool = False
    created_at: datetime
    updated_at: datetime

    @model_validator(mode='after')
    def _sync_aliases(self) -> QuestionGenerationResult:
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
        self.export_eligible = bool(
            self.status is QuestionGenerationStatus.SUCCEEDED
            and self.review_status is QuestionReviewStatus.APPROVED
            and self.question
            and self.question.strip()
            and self.validated
            and not self.validation_errors
            and bool(self.evidence)
            and self.blocked_reason is None
            and self.failure_reason is None
        )
        return self


ChainScenarioQuestion = QuestionGenerationResult
ScenarioChainQuestion = QuestionGenerationResult
QuestionGeneration = QuestionGenerationResult
ChainScenarioQuestionGeneration = QuestionGenerationResult


class QuestionGenerationReviewRequest(BusinessModel):
    model_config = ConfigDict(extra='forbid')

    decision: QuestionReviewStatus
    question: str | None = Field(default=None, max_length=QUESTION_MAX_LENGTH)
    reason: str | None = Field(default=None, max_length=2000)
    expected_revision: int | None = Field(default=None, ge=1)

    @field_validator('decision', mode='before')
    @classmethod
    def _normalize_decision(cls, value: Any) -> Any:
        if isinstance(value, str):
            normalized = value.strip().casefold()
            aliases = {
                'accept': QuestionReviewStatus.APPROVED.value,
                'accepted': QuestionReviewStatus.APPROVED.value,
                'approve': QuestionReviewStatus.APPROVED.value,
                'approved': QuestionReviewStatus.APPROVED.value,
                'reject': QuestionReviewStatus.REJECTED.value,
                'rejected': QuestionReviewStatus.REJECTED.value,
            }
            if normalized in aliases:
                return aliases[normalized]
        return value

    @model_validator(mode='after')
    def _validate_decision(self) -> QuestionGenerationReviewRequest:
        if self.decision not in (QuestionReviewStatus.APPROVED, QuestionReviewStatus.REJECTED):
            raise ValueError('review decision must be approved or rejected')
        if self.decision is QuestionReviewStatus.REJECTED and not str(self.reason or '').strip():
            raise ValueError('rejected questions require a reason')
        return self


class QuestionGenerationPairOutcome(BusinessModel):
    pair_id: UUID
    plan_id: UUID
    graph_scope: str
    combination_status: CombinationStatus
    budget_truncated: bool = False
    schedulable: bool = False
    generation_id: UUID | None = None
    generation_status: QuestionGenerationStatus | None = None
    review_status: QuestionReviewStatus | None = None
    reason: str | None = None
    export_eligible: bool = False


class QuestionGenerationPlanReport(BusinessModel):
    plan_id: UUID
    graph_scope: str
    total_combinations: int = Field(ge=0)
    schedulable_count: int = Field(ge=0)
    eligible_count: int = Field(ge=0)
    succeeded_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    pending_count: int = Field(ge=0)
    running_count: int = Field(ge=0)
    ineligible_count: int = Field(ge=0)
    budget_truncated_count: int = Field(ge=0)
    approved_count: int = Field(ge=0)
    export_eligible_count: int = Field(ge=0)
    failure_reasons: dict[str, int] = Field(default_factory=dict)
    failed_pair_ids: list[UUID] = Field(default_factory=list)
    uncovered_pair_ids: list[UUID] = Field(default_factory=list)
    coverage_exhaustive: bool = False
    non_exhaustive: bool = True
    coverage_scope: str = 'combination_plan_pairs'
    results: list[QuestionGenerationResult] = Field(default_factory=list)
    pair_outcomes: list[QuestionGenerationPairOutcome] = Field(default_factory=list)
    stop_reason: str | None = None


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)


def _content_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode('utf-8')).hexdigest()


def _normalize_review_reason(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = ' '.join(text.split())
    return text[:500]


def _provider_failure_reason(error: BaseException) -> str:
    try:
        diagnostic = classify_generation_failure(error, task_status='question_generation')
        return diagnostic.public_message()
    except Exception:
        return make_generation_diagnostic(
            GEN_QUESTION_GENERATION_FAILED, stage=STAGE_QUESTION_GENERATION
        ).public_message()


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _attempt_lease_expired(
    result: QuestionGenerationResult,
    now: datetime | None = None,
    *,
    persisted_updated_at: str | None = None,
) -> bool:
    current = _as_utc(now or utc_now())
    lease_delta = timedelta(seconds=float(QUESTION_GENERATION_LEASE_SECONDS))
    candidate_expiries = [_as_utc(result.updated_at) + lease_delta]
    if result.lease_expires_at is not None:
        candidate_expiries.append(_as_utc(result.lease_expires_at))
    if persisted_updated_at is not None:
        with suppress(ValueError):
            candidate_expiries.append(
                _as_utc(datetime.fromisoformat(persisted_updated_at)) + lease_delta
            )
    return min(candidate_expiries) <= current


def _resolved_scope(graph_scope: str | None, scope: str | None) -> str | None:
    from graph_service.business.graph_corrections import _require_scope

    resolved = graph_scope if graph_scope is not None else scope
    if resolved is not None:
        resolved = _require_scope(resolved)
    return resolved


def _require_principal_scope(principal: BusinessPrincipal | None, scope: str | None) -> None:
    if principal is not None and scope is not None:
        require_graph_scope(principal, scope)


def _principal_scope_filter(
    principal: BusinessPrincipal | None, resolved_scope: str | None
) -> set[str] | None:
    """Return None for all scopes, otherwise the allowed graph scope set."""

    if principal is None:
        return {resolved_scope} if resolved_scope is not None else None
    if principal.can_access_all_scopes:
        return {resolved_scope} if resolved_scope is not None else None
    allowed = set(principal.graph_scopes or set())
    if resolved_scope is not None:
        return {resolved_scope} if resolved_scope in allowed else set()
    return allowed


def _principal_allows_scope(principal: BusinessPrincipal | None, graph_scope: str) -> bool:
    if principal is None or principal.can_access_all_scopes:
        return True
    return graph_scope in set(principal.graph_scopes or set())


def _derive_allowed_corpus_ids(
    principal: BusinessPrincipal | None, allowed_corpus_ids: set[str] | None
) -> set[str] | None:
    if principal is None:
        return allowed_corpus_ids
    if principal.can_access_all_scopes:
        return allowed_corpus_ids
    derived = set(principal.corpus_ids or set())
    if allowed_corpus_ids is None:
        return derived
    return set(allowed_corpus_ids) & derived


def stable_question_generation_id(
    *,
    graph_scope: str,
    plan_id: UUID,
    pair_id: UUID,
    chain_id: UUID,
    chain_version: int,
    chain_evidence_fingerprint: str,
    scenario_id: UUID,
    scenario_snapshot_version: int,
    scenario_content_hash: str,
) -> UUID:
    """Return the deterministic identity of one plan-scoped combination generation."""

    payload = {
        'graph_scope': graph_scope,
        'plan_id': str(plan_id),
        'pair_id': str(pair_id),
        'chain_id': str(chain_id),
        'chain_version': chain_version,
        'chain_evidence_fingerprint': chain_evidence_fingerprint,
        'scenario_id': str(scenario_id),
        'scenario_snapshot_version': scenario_snapshot_version,
        'scenario_content_hash': scenario_content_hash,
    }
    return uuid5(QUESTION_GENERATION_NAMESPACE, _canonical_json(payload))


def _evidence_reference(item: Any) -> Any | None:
    from business_core.documents import EvidenceRef

    try:
        if isinstance(item, EvidenceRef):
            return item
        if isinstance(item, dict):
            return EvidenceRef.model_validate(item)
        return EvidenceRef.model_validate(item.model_dump(mode='json'))
    except Exception:
        return None


def _scenario_field_reference_matches(reference: Any, scenario: ScenarioSnapshot) -> bool:
    from business_core.documents import EvidenceRef

    from graph_service.business.generation import (
        iter_legacy_scenario_field_values,
        scenario_field_evidence,
        scenario_field_excerpt_matches,
        scenario_field_source_id,
    )

    if (
        not isinstance(reference, EvidenceRef)
        or reference.kind != 'scenario_field'
        or not reference.field_path
    ):
        return False
    try:
        expected_by_path = {
            expected.field_path: expected for expected in scenario_field_evidence(scenario)
        }
        expected = expected_by_path.get(reference.field_path)
        if expected is not None and reference == expected:
            return True
        for field_path, value in iter_legacy_scenario_field_values(scenario.data):
            if field_path != reference.field_path:
                continue
            expected_base = EvidenceRef(
                kind='scenario_field',
                source_id=scenario_field_source_id(scenario, field_path),
                field_path=field_path,
            )
            if reference.model_dump(exclude={'excerpt'}) != expected_base.model_dump(
                exclude={'excerpt'}
            ):
                return False
            return scenario_field_excerpt_matches(value, reference.excerpt)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return False


def _normalized_evidence(raw: Any) -> list[dict[str, Any]]:
    from business_core.documents import EvidenceRef

    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in raw or []:
        if isinstance(item, EvidenceRef):
            payload = item.model_dump(mode='json')
        elif isinstance(item, dict):
            payload = EvidenceRef.model_validate(item).model_dump(mode='json')
        else:
            payload = item.model_dump(mode='json')
            EvidenceRef.model_validate(payload)
        key = _canonical_json(payload)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(payload)
    return normalized


def _step_evidence(chain: DecisionChain) -> list[Any]:
    evidence: list[Any] = []
    for step in getattr(chain, 'steps', None) or []:
        evidence.extend(getattr(step, 'evidence', None) or [])
    return evidence


def _all_chain_evidence(chain: DecisionChain) -> list[dict[str, Any]]:
    raw = list(getattr(chain, 'evidence', None) or [])
    raw.extend(_step_evidence(chain))
    return _normalized_evidence(raw)


def _coverage_units(chain: DecisionChain) -> list[str]:
    units: set[str] = {
        f'chain:{chain.chain_id}:v{chain.version}:{decision_chain_evidence_fingerprint(chain)}'
    }
    for step in chain.steps:
        units.add(f'step:{step.step_id}')
    for reference in _all_chain_evidence(chain):
        units.add(f'evidence:{reference.get("kind")}:{reference.get("source_id")}')
    return sorted(units)


def _frozen_scenario(
    snapshot: ScenarioSnapshot, template: ScenarioTemplate | None
) -> dict[str, Any]:
    frozen: dict[str, Any] = {
        'scenario_id': str(snapshot.scenario_id),
        'template_id': str(snapshot.template_id),
        'template_version': snapshot.template_version,
        'snapshot_version': snapshot.snapshot_version,
        'graph_scope': snapshot.graph_scope,
        'data': snapshot.data,
        'has_instantiation': snapshot.has_instantiation,
        'content_hash': scenario_snapshot_content_hash(snapshot),
        'created_at': snapshot.created_at.isoformat() if snapshot.created_at else None,
    }
    if template is not None:
        frozen['template'] = {
            'template_id': str(template.template_id),
            'version': template.version,
            'status': getattr(template.status, 'value', template.status),
            'name': template.name,
            'description': template.description,
            'initial_situation': template.initial_situation,
            'forces': template.forces,
            'objectives': template.objectives,
            'constraints': template.constraints,
            'parameters': template.parameters,
            'source_reference': template.source_reference,
            'reviewed_by': template.reviewed_by,
            'review_note': template.review_note,
            'published_at': template.published_at.isoformat() if template.published_at else None,
            'created_at': template.created_at.isoformat() if template.created_at else None,
            'updated_at': template.updated_at.isoformat() if template.updated_at else None,
        }
    return frozen


def _chain_context(chain: DecisionChain) -> dict[str, Any]:
    return {
        'title': chain.title,
        'description': chain.description,
        'status': getattr(chain.status, 'value', chain.status),
        'steps': [
            {
                'step_id': step.step_id,
                'order_index': step.order_index,
                'title': step.title,
                'description': step.description,
                'step_type': step.step_type,
                'prerequisite_step_ids': list(step.prerequisite_step_ids),
                'entity_uuids': list(step.entity_uuids),
                'edge_uuids': list(step.edge_uuids),
                'evidence': _normalized_evidence(step.evidence),
            }
            for step in chain.steps
        ],
        'step_relations': [relation.model_dump(mode='json') for relation in chain.step_relations],
        'entity_uuids': list(chain.entity_uuids),
        'edge_uuids': list(chain.edge_uuids),
        'evidence': _normalized_evidence(chain.evidence),
        'extraction_profile_version': chain.extraction_profile_version,
        'extraction_profile_hash': chain.extraction_profile_hash,
        'reviewed_evidence_sha256': chain.reviewed_evidence_sha256,
        'correction_dependencies': [
            dependency.model_dump(mode='json') for dependency in chain.correction_dependencies
        ],
    }


def _render_question_prompt(
    chain: DecisionChain,
    scenario: ScenarioSnapshot,
    template: ScenarioTemplate | None,
    evidence: list[dict[str, Any]],
) -> str:
    scenario_provenance = {
        'scenario_id': str(scenario.scenario_id),
        'template_id': str(scenario.template_id),
        'template_version': scenario.template_version,
        'snapshot_version': scenario.snapshot_version,
        'graph_scope': scenario.graph_scope,
        'content_hash': scenario_snapshot_content_hash(scenario),
    }
    if template is not None:
        scenario_provenance['template_status'] = getattr(template.status, 'value', template.status)
    return QUESTION_PROMPT_TEMPLATE.format(
        scenario_context=json.dumps(scenario.data, ensure_ascii=False, sort_keys=True),
        scenario_provenance=json.dumps(scenario_provenance, ensure_ascii=False, sort_keys=True),
        chain_context=json.dumps(_chain_context(chain), ensure_ascii=False, sort_keys=True),
        evidence_context=json.dumps(evidence, ensure_ascii=False, sort_keys=True),
    )


def question_prompt_template_sha256() -> str:
    return QUESTION_PROMPT_TEMPLATE_SHA256


def _question_text_errors(question: Any) -> list[str]:
    if not isinstance(question, str):
        return ['question must be text']
    text = question.strip()
    if not text:
        return ['question must not be empty']
    errors: list[str] = []
    if len(text) < QUESTION_MIN_LENGTH:
        errors.append(f'question must contain at least {QUESTION_MIN_LENGTH} characters')
    if len(text) > QUESTION_MAX_LENGTH:
        errors.append(f'question must contain at most {QUESTION_MAX_LENGTH} characters')
    if '\n' in text or '\r' in text:
        errors.append('question must be a single line')
    if any(ord(character) < 32 and character != '\t' for character in text):
        errors.append('question must not contain control characters')
    if text.startswith(('```', '{', '[')):
        errors.append('question must be natural language text')
    if not _INTERROGATIVE_PATTERN.search(text):
        errors.append('question must be phrased as a question')
    if _ANSWER_MARKER_PATTERN.search(text):
        errors.append('question must not include an answer or analysis')
    return errors


def _question_duplicates_existing(question: str, existing_questions: Iterable[str]) -> bool:
    from graph_service.business.generation import _question_signature, _questions_duplicate

    signature = _question_signature(question)
    if not signature.text:
        return False
    for existing in existing_questions:
        if not isinstance(existing, str) or not existing.strip():
            continue
        if _questions_duplicate(signature, _question_signature(existing)):
            return True
    return False


def validate_generated_question(
    question: str,
    *,
    pair: ScenarioChainPair | None = None,
    chain: DecisionChain | None = None,
    scenario: ScenarioSnapshot | None = None,
    evidence: Iterable[Any] | None = None,
    existing_questions: Iterable[str] = (),
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
) -> list[str]:
    errors = _question_text_errors(question)
    if errors:
        return errors
    text = question.strip()
    if pair is not None:
        if scenario is not None:
            if scenario.scenario_id != pair.scenario_id:
                errors.append('scenario snapshot identity does not match the combination')
            if scenario.snapshot_version != pair.scenario_snapshot_version:
                errors.append('scenario snapshot version does not match the combination')
            if scenario.graph_scope != pair.graph_scope:
                errors.append('scenario snapshot graph scope does not match the combination')
            if scenario_snapshot_content_hash(scenario) != pair.scenario_content_hash:
                errors.append('scenario snapshot content hash does not match the combination')
        if chain is not None:
            if chain.chain_id != pair.chain_id:
                errors.append('decision chain identity does not match the combination')
            if chain.version != pair.chain_version:
                errors.append('decision chain version does not match the combination')
            if decision_chain_evidence_fingerprint(chain) != pair.chain_evidence_fingerprint:
                errors.append('decision chain evidence fingerprint does not match the combination')
            if not decision_chain_eligible_for_generation(chain):
                errors.append('decision chain is not eligible for generation')
    if evidence is not None:
        raw_evidence = list(evidence)
        try:
            normalized = _normalized_evidence(raw_evidence)
        except Exception:
            errors.append('evidence references are invalid')
            normalized = []
        if not normalized:
            errors.append('evidence is required for a generated question')
        else:
            graph_scope = (
                pair.graph_scope
                if pair is not None
                else (scenario.graph_scope if scenario is not None else None)
            )
            if graph_scope is None:
                errors.append('evidence graph scope cannot be verified')
            else:
                errors.extend(
                    _validate_evidence_visibility(
                        raw_evidence,
                        graph_scope=graph_scope,
                        scenario=scenario,
                        document_store=document_store,
                        allowed_corpus_ids=allowed_corpus_ids,
                    )
                )
    if _question_duplicates_existing(text, existing_questions):
        errors.append('question duplicates an existing question')
    return errors


def _stored_scenario_snapshot(
    repository: BusinessRepository, result: QuestionGenerationResult
) -> ScenarioSnapshot | None:
    snapshot = repository.get_snapshot(result.scenario_id, result.scenario_snapshot_version)
    if snapshot is None or snapshot.graph_scope != result.graph_scope:
        return None
    if scenario_snapshot_content_hash(snapshot) != result.scenario_content_hash:
        return None
    return snapshot


def _stored_result_evidence_errors(
    repository: BusinessRepository,
    result: QuestionGenerationResult,
    *,
    principal: BusinessPrincipal | None,
    document_store: Any,
    allowed_corpus_ids: set[str] | None,
) -> list[str]:
    snapshot = _stored_scenario_snapshot(repository, result)
    if snapshot is None:
        return ['stored scenario snapshot cannot be verified']
    return _validate_evidence_visibility(
        list(result.evidence),
        graph_scope=result.graph_scope,
        scenario=snapshot,
        document_store=document_store,
        allowed_corpus_ids=_derive_allowed_corpus_ids(principal, allowed_corpus_ids),
    )


def _existing_question_texts(
    repository: BusinessRepository,
    *,
    graph_scope: str,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
    exclude_generation_id: UUID | None = None,
) -> list[str]:
    derived_allowed = _derive_allowed_corpus_ids(principal, allowed_corpus_ids)
    with repository._lock:
        rows = repository._connection.execute(
            'SELECT payload FROM chain_scenario_question_generations '
            "WHERE graph_scope = ? AND status = 'succeeded'",
            (graph_scope,),
        ).fetchall()
    questions: list[str] = []
    for row in rows:
        result = _row_to_result(row)
        if result is None:
            continue
        if exclude_generation_id is not None and result.generation_id == exclude_generation_id:
            continue
        # Only compare against questions whose stored evidence is visible to
        # this caller; hidden-corpus or unverifiable rows neither block nor
        # reveal that they exist.
        if not _result_visible(
            repository,
            result,
            principal=principal,
            document_store=document_store,
            allowed_corpus_ids=derived_allowed,
            require_evidence=True,
        ):
            continue
        question = result.question
        if isinstance(question, str) and question.strip():
            questions.append(question)
    return questions


def _row_to_result(row: Any) -> QuestionGenerationResult | None:
    if row is None:
        return None
    try:
        return QuestionGenerationResult.model_validate(json.loads(row['payload']))
    except Exception:
        return None


def _pair_bindings_match(left: ScenarioChainPair, right: ScenarioChainPair) -> bool:
    return (
        left.plan_id == right.plan_id
        and left.pair_id == right.pair_id
        and left.graph_scope == right.graph_scope
        and left.chain_id == right.chain_id
        and left.chain_version == right.chain_version
        and left.chain_evidence_fingerprint == right.chain_evidence_fingerprint
        and left.scenario_id == right.scenario_id
        and left.scenario_snapshot_version == right.scenario_snapshot_version
        and left.scenario_content_hash == right.scenario_content_hash
    )


def _load_plan(
    repository: BusinessRepository,
    plan_id: UUID | str,
    *,
    graph_scope: str | None,
    principal: BusinessPrincipal | None,
    document_store: Any,
) -> CombinationPlan | None:
    resolved_scope = _resolved_scope(graph_scope, None)
    _require_principal_scope(principal, resolved_scope)
    if resolved_scope is None:
        # Resolve the plan's scope first so a non-admin caller cannot bypass
        # graph-scope assignment by omitting graph_scope from the request.
        plan_value = plan_id if isinstance(plan_id, UUID) else UUID(str(plan_id))
        with repository._lock:
            row = repository._connection.execute(
                'SELECT graph_scope FROM combination_plans WHERE plan_id = ?',
                (str(plan_value),),
            ).fetchone()
        if row is None:
            return None
        resolved_scope = _resolved_scope(row['graph_scope'], None)
        if resolved_scope is None:
            return None
        if (
            principal is not None
            and not principal.can_access_all_scopes
            and resolved_scope not in set(principal.graph_scopes or set())
        ):
            return None
    return get_combination_plan(
        repository,
        plan_id,
        graph_scope=resolved_scope,
        principal=principal,
        document_store=document_store,
    )


def _visible_pair(
    repository: BusinessRepository,
    pair: ScenarioChainPair,
    *,
    principal: BusinessPrincipal | None,
    document_store: Any,
) -> ScenarioChainPair | None:
    plan = get_combination_plan(
        repository,
        pair.plan_id,
        graph_scope=pair.graph_scope,
        principal=principal,
        document_store=document_store,
    )
    if plan is None or plan.graph_scope != pair.graph_scope:
        return None
    for entry in plan.entries:
        if _pair_bindings_match(entry, pair):
            return entry
    return None


def _result_visible(
    repository: BusinessRepository,
    result: QuestionGenerationResult,
    *,
    principal: BusinessPrincipal | None,
    document_store: Any,
    allowed_corpus_ids: set[str] | None = None,
    require_evidence: bool = False,
) -> bool:
    if not _principal_allows_scope(principal, result.graph_scope):
        return False
    derived_allowed = _derive_allowed_corpus_ids(principal, allowed_corpus_ids)
    plan = get_combination_plan(
        repository,
        result.plan_id,
        graph_scope=result.graph_scope,
        principal=principal,
        document_store=document_store,
    )
    if plan is None or plan.graph_scope != result.graph_scope:
        return False
    matching_entry = None
    for entry in plan.entries:
        if (
            entry.pair_id == result.pair_id
            and entry.plan_id == result.plan_id
            and entry.graph_scope == result.graph_scope
            and entry.chain_id == result.chain_id
            and entry.chain_version == result.chain_version
            and entry.chain_evidence_fingerprint == result.chain_evidence_fingerprint
            and entry.scenario_id == result.scenario_id
            and entry.scenario_snapshot_version == result.scenario_snapshot_version
            and entry.scenario_content_hash == result.scenario_content_hash
        ):
            matching_entry = entry
            break
    if matching_entry is None:
        return False
    if matching_entry.status is CombinationStatus.ELIGIBLE or result.evidence:
        chain = get_decision_chain(
            repository,
            result.chain_id,
            version=result.chain_version,
            graph_scope=result.graph_scope,
        )
        if chain is None:
            return False
        if document_store is None:
            if derived_allowed is not None:
                return False
        elif not decision_chain_correction_dependencies_visible(
            chain,
            repository=repository,
            document_store=document_store,
            graph_scope=result.graph_scope,
            allowed_corpus_ids=derived_allowed,
        ):
            return False
    if result.evidence:
        if _stored_result_evidence_errors(
            repository,
            result,
            principal=principal,
            document_store=document_store,
            allowed_corpus_ids=derived_allowed,
        ):
            return False
    elif require_evidence:
        return False
    return True


def get_question_generation(
    repository: BusinessRepository,
    generation_id: UUID | str,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
) -> QuestionGenerationResult | None:
    gid = generation_id if isinstance(generation_id, UUID) else UUID(str(generation_id))
    resolved_scope = _resolved_scope(graph_scope, scope)
    _require_principal_scope(principal, resolved_scope)
    scope_filter = _principal_scope_filter(principal, resolved_scope)
    if resolved_scope is not None and scope_filter is not None and not scope_filter:
        return None
    with repository._lock:
        row = repository._connection.execute(
            'SELECT payload FROM chain_scenario_question_generations WHERE generation_id = ?',
            (str(gid),),
        ).fetchone()
    if row is None:
        return None
    result = _row_to_result(row)
    if result is None:
        return None
    if resolved_scope is not None and result.graph_scope != resolved_scope:
        return None
    if scope_filter is not None and result.graph_scope not in scope_filter:
        return None
    if not _result_visible(
        repository,
        result,
        principal=principal,
        document_store=document_store,
        allowed_corpus_ids=_derive_allowed_corpus_ids(principal, allowed_corpus_ids),
    ):
        return None
    return result


def get_question_generation_by_pair(
    repository: BusinessRepository,
    pair_id: UUID | str,
    *,
    plan_id: UUID | str,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
) -> QuestionGenerationResult | None:
    if plan_id is None:
        raise ValueError('plan_id is required for pair question generation lookup')
    pid = pair_id if isinstance(pair_id, UUID) else UUID(str(pair_id))
    plan_pid = plan_id if isinstance(plan_id, UUID) else UUID(str(plan_id))
    resolved_scope = _resolved_scope(graph_scope, scope)
    _require_principal_scope(principal, resolved_scope)
    scope_filter = _principal_scope_filter(principal, resolved_scope)
    if resolved_scope is not None and scope_filter is not None and not scope_filter:
        return None
    clauses = ['plan_id = ?', 'pair_id = ?']
    parameters: list[Any] = [str(plan_pid), str(pid)]
    if resolved_scope is not None:
        clauses.append('graph_scope = ?')
        parameters.append(resolved_scope)
    elif scope_filter is not None:
        if not scope_filter:
            return None
        placeholders = ','.join('?' for _ in scope_filter)
        clauses.append(f'graph_scope IN ({placeholders})')
        parameters.extend(sorted(scope_filter))
    with repository._lock:
        row = repository._connection.execute(
            f'SELECT payload FROM chain_scenario_question_generations WHERE {" AND ".join(clauses)}',
            parameters,
        ).fetchone()
    if row is None:
        return None
    result = _row_to_result(row)
    if result is None:
        return None
    if resolved_scope is not None and result.graph_scope != resolved_scope:
        return None
    if not _result_visible(
        repository,
        result,
        principal=principal,
        document_store=document_store,
        allowed_corpus_ids=_derive_allowed_corpus_ids(principal, allowed_corpus_ids),
    ):
        return None
    return result


def list_question_generations(
    repository: BusinessRepository,
    *,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
    plan_id: UUID | str | None = None,
    pair_id: UUID | str | None = None,
    status: QuestionGenerationStatus | str | None = None,
    review_status: QuestionReviewStatus | str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[QuestionGenerationResult]:
    resolved_scope = _resolved_scope(graph_scope, scope)
    _require_principal_scope(principal, resolved_scope)
    scope_filter = _principal_scope_filter(principal, resolved_scope)
    if scope_filter is not None and not scope_filter:
        return []
    if limit <= 0:
        return []
    offset = max(0, offset)
    plan_pid = None if plan_id is None else str(plan_id)
    pair_pid = None if pair_id is None else str(pair_id)
    status_value = None
    if status is not None:
        status_value = status.value if isinstance(status, QuestionGenerationStatus) else str(status)
    review_value = None
    if review_status is not None:
        review_value = (
            review_status.value
            if isinstance(review_status, QuestionReviewStatus)
            else str(review_status)
        )
    chunk_size = max(200, limit)
    result: list[QuestionGenerationResult] = []
    visible_skipped = 0
    last_updated_at: str | None = None
    last_generation_id: str | None = None
    while len(result) < limit:
        clauses: list[str] = []
        parameters: list[Any] = []
        if resolved_scope is not None:
            clauses.append('graph_scope = ?')
            parameters.append(resolved_scope)
        elif scope_filter is not None:
            placeholders = ','.join('?' for _ in scope_filter)
            clauses.append(f'graph_scope IN ({placeholders})')
            parameters.extend(sorted(scope_filter))
        if plan_pid is not None:
            clauses.append('plan_id = ?')
            parameters.append(plan_pid)
        if pair_pid is not None:
            clauses.append('pair_id = ?')
            parameters.append(pair_pid)
        if status_value is not None:
            clauses.append('status = ?')
            parameters.append(status_value)
        if review_value is not None:
            clauses.append('review_status = ?')
            parameters.append(review_value)
        if last_updated_at is not None and last_generation_id is not None:
            clauses.append('(updated_at < ? OR (updated_at = ? AND generation_id < ?))')
            parameters.extend([last_updated_at, last_updated_at, last_generation_id])
        where = f'WHERE {" AND ".join(clauses)} ' if clauses else ''
        with repository._lock:
            rows = repository._connection.execute(
                f'SELECT updated_at, generation_id, payload FROM chain_scenario_question_generations '
                f'{where}ORDER BY updated_at DESC, generation_id DESC LIMIT ?',
                [*parameters, chunk_size],
            ).fetchall()
        if not rows:
            break
        for row in rows:
            last_updated_at = row['updated_at']
            last_generation_id = row['generation_id']
            parsed = _row_to_result(row)
            if parsed is None:
                continue
            if resolved_scope is not None and parsed.graph_scope != resolved_scope:
                continue
            if not _result_visible(
                repository,
                parsed,
                principal=principal,
                document_store=document_store,
                allowed_corpus_ids=_derive_allowed_corpus_ids(principal, allowed_corpus_ids),
            ):
                continue
            if visible_skipped < offset:
                visible_skipped += 1
                continue
            result.append(parsed)
            if len(result) >= limit:
                break
        if len(rows) < chunk_size:
            break
    return result


def _update_result(result: QuestionGenerationResult, **updates: Any) -> QuestionGenerationResult:
    payload = result.model_dump(mode='json')
    payload.update(updates)
    return QuestionGenerationResult.model_validate(payload)


def _persist_update(
    repository: BusinessRepository,
    result: QuestionGenerationResult,
    *,
    actor: str,
    action: str = 'chain_scenario_question_generation',
) -> QuestionGenerationResult:
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations '
                'WHERE generation_id = ? AND plan_id = ? AND pair_id = ?',
                (str(result.generation_id), str(result.plan_id), str(result.pair_id)),
            ).fetchone()
            current = _row_to_result(row)
            if current is None:
                raise RuntimeError('question generation record disappeared during update')
            if (
                result.attempt_token is None
                or current.status is not QuestionGenerationStatus.RUNNING
                or current.attempt_token != result.attempt_token
                or current.attempt != result.attempt
                or current.revision != result.revision - 1
            ):
                # A stale attempt must never overwrite a newer reclaimed
                # attempt or terminal result.
                repository._connection.rollback()
                return current
            cursor = repository._connection.execute(
                'UPDATE chain_scenario_question_generations '
                'SET payload = ?, status = ?, review_status = ?, updated_at = ? '
                'WHERE generation_id = ? AND plan_id = ? AND pair_id = ?',
                (
                    result.model_dump_json(),
                    result.status.value,
                    result.review_status.value,
                    result.updated_at.isoformat(),
                    str(result.generation_id),
                    str(result.plan_id),
                    str(result.pair_id),
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError('question generation record disappeared during update')
            repository.record_audit(
                actor=actor,
                action=action,
                object_ref=f'question-generation:{result.generation_id}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'plan_id': str(result.plan_id),
                    'pair_id': str(result.pair_id),
                    'status': result.status.value,
                    'review_status': result.review_status.value,
                    'reason': result.reason,
                    'review_reason': result.review_reason,
                    'attempt': result.attempt,
                    'revision': result.revision,
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise
    return result


def _insert_row(
    repository: BusinessRepository,
    result: QuestionGenerationResult,
    *,
    actor: str,
    action: str,
) -> None:
    repository._connection.execute(
        'INSERT INTO chain_scenario_question_generations '
        '(generation_id, plan_id, pair_id, graph_scope, payload, status, review_status, '
        'created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        (
            str(result.generation_id),
            str(result.plan_id),
            str(result.pair_id),
            result.graph_scope,
            result.model_dump_json(),
            result.status.value,
            result.review_status.value,
            result.created_at.isoformat(),
            result.updated_at.isoformat(),
        ),
    )
    repository.record_audit(
        actor=actor,
        action=action,
        object_ref=f'question-generation:{result.generation_id}',
        method='POST',
        status_code=200,
        commit=False,
        details={
            'plan_id': str(result.plan_id),
            'pair_id': str(result.pair_id),
            'status': result.status.value,
            'review_status': result.review_status.value,
            'reason': result.reason,
        },
    )


def _read_row_by_pair(repository: BusinessRepository, plan_id: UUID, pair_id: UUID) -> Any:
    return repository._connection.execute(
        'SELECT payload, updated_at FROM chain_scenario_question_generations '
        'WHERE plan_id = ? AND pair_id = ?',
        (str(plan_id), str(pair_id)),
    ).fetchone()


def _store_failed_atomic(
    repository: BusinessRepository,
    failed_skeleton: QuestionGenerationResult,
    *,
    actor: str,
    force: bool = False,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
) -> QuestionGenerationResult:
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            row = _read_row_by_pair(repository, failed_skeleton.plan_id, failed_skeleton.pair_id)
            existing = _row_to_result(row)
            if existing is not None:
                if existing.status is QuestionGenerationStatus.SUCCEEDED and not force:
                    repository._connection.rollback()
                    try:
                        authorized = _result_visible(
                            repository,
                            existing,
                            principal=principal,
                            document_store=document_store,
                            allowed_corpus_ids=_derive_allowed_corpus_ids(
                                principal, allowed_corpus_ids
                            ),
                        )
                    except Exception:
                        authorized = False
                    if authorized:
                        return existing
                    # Current authorization cannot return the historical
                    # payload: preserve the stored successful row and return
                    # only an unpersisted, safe blocked diagnostic.
                    return failed_skeleton
                recovered_abandoned = False
                if existing.status in (
                    QuestionGenerationStatus.PENDING,
                    QuestionGenerationStatus.RUNNING,
                ):
                    if not _attempt_lease_expired(
                        existing,
                        now=utc_now(),
                        persisted_updated_at=row['updated_at'],
                    ):
                        repository._connection.rollback()
                        return existing
                    recovered_abandoned = True
                failed = _update_result(
                    existing,
                    status=QuestionGenerationStatus.FAILED,
                    question=None,
                    original_question=existing.original_question or existing.question,
                    reason=failed_skeleton.reason,
                    blocked_reason=failed_skeleton.blocked_reason,
                    failure_reason=failed_skeleton.failure_reason,
                    validation_errors=list(failed_skeleton.validation_errors),
                    validated=False,
                    review_status=QuestionReviewStatus.NOT_GENERATABLE,
                    review_reason=None,
                    reviewed_by=None,
                    reviewed_at=None,
                    lease_expires_at=None,
                    lease_owner=None,
                    revision=existing.revision + 1,
                    export_eligible=False,
                    updated_at=failed_skeleton.updated_at,
                )
                cursor = repository._connection.execute(
                    'UPDATE chain_scenario_question_generations '
                    'SET payload = ?, status = ?, review_status = ?, updated_at = ? '
                    'WHERE generation_id = ? AND plan_id = ? AND pair_id = ?',
                    (
                        failed.model_dump_json(),
                        failed.status.value,
                        failed.review_status.value,
                        failed.updated_at.isoformat(),
                        str(failed.generation_id),
                        str(failed.plan_id),
                        str(failed.pair_id),
                    ),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError(
                        'question generation record disappeared during failure update'
                    )
                repository.record_audit(
                    actor=actor,
                    action='chain_scenario_question_generation',
                    object_ref=f'question-generation:{failed.generation_id}',
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={
                        'plan_id': str(failed.plan_id),
                        'pair_id': str(failed.pair_id),
                        'status': failed.status.value,
                        'reason': failed.reason,
                        'attempt': failed.attempt,
                        'revision': failed.revision,
                        'recovered_abandoned': recovered_abandoned,
                    },
                )
                repository._connection.commit()
                return failed
            _insert_row(
                repository,
                failed_skeleton,
                actor=actor,
                action='chain_scenario_question_generation',
            )
            repository._connection.commit()
            return failed_skeleton
        except sqlite3.IntegrityError:
            repository._connection.rollback()
            row = _read_row_by_pair(repository, failed_skeleton.plan_id, failed_skeleton.pair_id)
            existing = _row_to_result(row)
            if existing is not None:
                return existing
            raise
        except Exception:
            repository._connection.rollback()
            raise


def _claim_running_atomic(
    repository: BusinessRepository,
    running_skeleton: QuestionGenerationResult,
    *,
    actor: str,
    force: bool,
) -> tuple[str, QuestionGenerationResult]:
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            now = utc_now()
            attempt_token = uuid4().hex
            lease_owner = (actor or 'system')[:200]
            lease_expires_at = now + timedelta(seconds=float(QUESTION_GENERATION_LEASE_SECONDS))
            skeleton = _update_result(
                running_skeleton,
                attempt_token=attempt_token,
                lease_owner=lease_owner,
                lease_expires_at=lease_expires_at,
                updated_at=now,
            )
            row = _read_row_by_pair(repository, skeleton.plan_id, skeleton.pair_id)
            existing = _row_to_result(row)
            if existing is not None:
                if not force and existing.status is QuestionGenerationStatus.SUCCEEDED:
                    repository._connection.rollback()
                    return 'reuse', existing
                recovered_abandoned = False
                previous_attempt: int | None = None
                if existing.status in (
                    QuestionGenerationStatus.PENDING,
                    QuestionGenerationStatus.RUNNING,
                ):
                    if not _attempt_lease_expired(
                        existing, now=now, persisted_updated_at=row['updated_at']
                    ):
                        repository._connection.rollback()
                        return 'inflight', existing
                    recovered_abandoned = True
                    previous_attempt = existing.attempt
                claimed = _update_result(
                    existing,
                    status=QuestionGenerationStatus.RUNNING,
                    question=None,
                    original_question=existing.original_question or existing.question,
                    reason=None,
                    blocked_reason=None,
                    failure_reason=None,
                    review_status=QuestionReviewStatus.NEEDS_REVIEW,
                    review_reason=None,
                    reviewed_by=None,
                    reviewed_at=None,
                    review_history=list(existing.review_history),
                    revision=existing.revision + 1,
                    attempt=existing.attempt + 1,
                    attempt_token=attempt_token,
                    lease_owner=lease_owner,
                    lease_expires_at=lease_expires_at,
                    model_id=skeleton.model_id,
                    provider_base_url=skeleton.provider_base_url,
                    provider_config_fingerprint=skeleton.provider_config_fingerprint,
                    generation_parameters=skeleton.generation_parameters,
                    prompt_version=skeleton.prompt_version,
                    prompt_template_id=skeleton.prompt_template_id,
                    prompt_template_version=skeleton.prompt_template_version,
                    prompt_template_sha256=skeleton.prompt_template_sha256,
                    prompt_template_snapshot=skeleton.prompt_template_snapshot,
                    prompt_sha256=skeleton.prompt_sha256,
                    generation_version=skeleton.generation_version,
                    validation_errors=[],
                    validated=False,
                    chain_snapshot=skeleton.chain_snapshot,
                    chain_snapshot_sha256=skeleton.chain_snapshot_sha256,
                    scenario_snapshot=skeleton.scenario_snapshot,
                    scenario_snapshot_sha256=skeleton.scenario_snapshot_sha256,
                    scenario_template_id=skeleton.scenario_template_id,
                    scenario_template_version=skeleton.scenario_template_version,
                    scenario_template_sha256=skeleton.scenario_template_sha256,
                    template_snapshot=skeleton.template_snapshot,
                    template_snapshot_sha256=skeleton.template_snapshot_sha256,
                    scenario_context=skeleton.scenario_context,
                    evidence=list(skeleton.evidence),
                    evidence_package=list(skeleton.evidence_package),
                    coverage_units=list(skeleton.coverage_units),
                    export_eligible=False,
                    updated_at=now,
                )
                cursor = repository._connection.execute(
                    'UPDATE chain_scenario_question_generations '
                    'SET payload = ?, status = ?, review_status = ?, updated_at = ? '
                    'WHERE generation_id = ? AND plan_id = ? AND pair_id = ?',
                    (
                        claimed.model_dump_json(),
                        claimed.status.value,
                        claimed.review_status.value,
                        claimed.updated_at.isoformat(),
                        str(claimed.generation_id),
                        str(claimed.plan_id),
                        str(claimed.pair_id),
                    ),
                )
                if cursor.rowcount != 1:
                    raise RuntimeError('question generation record disappeared during claim')
                repository.record_audit(
                    actor=actor,
                    action='chain_scenario_question_generation',
                    object_ref=f'question-generation:{claimed.generation_id}',
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={
                        'plan_id': str(claimed.plan_id),
                        'pair_id': str(claimed.pair_id),
                        'status': claimed.status.value,
                        'attempt': claimed.attempt,
                        'revision': claimed.revision,
                        'previous_attempt': previous_attempt,
                        'recovered_abandoned': recovered_abandoned,
                        'lease_owner': claimed.lease_owner,
                        'lease_expires_at': (
                            claimed.lease_expires_at.isoformat()
                            if claimed.lease_expires_at is not None
                            else None
                        ),
                    },
                )
                repository._connection.commit()
                return 'claimed', claimed
            _insert_row(
                repository,
                skeleton,
                actor=actor,
                action='chain_scenario_question_generation',
            )
            repository._connection.commit()
            return 'claimed', skeleton
        except sqlite3.IntegrityError:
            repository._connection.rollback()
            row = _read_row_by_pair(repository, running_skeleton.plan_id, running_skeleton.pair_id)
            existing = _row_to_result(row)
            if existing is not None:
                return 'inflight', existing
            raise
        except Exception:
            repository._connection.rollback()
            raise


async def _wait_for_inflight(
    repository: BusinessRepository, result: QuestionGenerationResult
) -> QuestionGenerationResult:
    if result.status not in (
        QuestionGenerationStatus.PENDING,
        QuestionGenerationStatus.RUNNING,
    ):
        return result
    loop = asyncio.get_running_loop()
    deadline = loop.time() + QUESTION_GENERATION_WAIT_SECONDS
    current = result
    persisted_updated_at: str | None = None
    while current.status in (
        QuestionGenerationStatus.PENDING,
        QuestionGenerationStatus.RUNNING,
    ):
        if _attempt_lease_expired(current, persisted_updated_at=persisted_updated_at):
            break
        remaining = deadline - loop.time()
        if remaining <= 0:
            break
        await asyncio.sleep(min(0.02, remaining))
        with repository._lock:
            row = _read_row_by_pair(repository, result.plan_id, result.pair_id)
        parsed = _row_to_result(row)
        if parsed is None:
            break
        persisted_updated_at = row['updated_at']
        current = parsed
    return current


def _failed_skeleton(
    *,
    pair: ScenarioChainPair,
    scope: str,
    reason: str,
    generation_id: UUID | None = None,
    validation_errors: list[str] | None = None,
    model_id: str | None = None,
    provider_base_url: str | None = None,
    provider_config_fingerprint: str | None = None,
    generation_parameters: dict[str, Any] | None = None,
    now: datetime | None = None,
) -> QuestionGenerationResult:
    timestamp = now or utc_now()
    gid = generation_id or stable_question_generation_id(
        graph_scope=scope,
        plan_id=pair.plan_id,
        pair_id=pair.pair_id,
        chain_id=pair.chain_id,
        chain_version=pair.chain_version,
        chain_evidence_fingerprint=pair.chain_evidence_fingerprint,
        scenario_id=pair.scenario_id,
        scenario_snapshot_version=pair.scenario_snapshot_version,
        scenario_content_hash=pair.scenario_content_hash,
    )
    return QuestionGenerationResult(
        generation_id=gid,
        pair_id=pair.pair_id,
        plan_id=pair.plan_id,
        graph_scope=scope,
        chain_id=pair.chain_id,
        chain_version=pair.chain_version,
        chain_evidence_fingerprint=pair.chain_evidence_fingerprint,
        scenario_id=pair.scenario_id,
        scenario_snapshot_version=pair.scenario_snapshot_version,
        scenario_content_hash=pair.scenario_content_hash,
        status=QuestionGenerationStatus.FAILED,
        reason=reason,
        blocked_reason=reason,
        failure_reason=reason,
        model_id=model_id,
        provider_base_url=provider_base_url,
        provider_config_fingerprint=provider_config_fingerprint,
        generation_parameters=generation_parameters or {},
        prompt_template_sha256=QUESTION_PROMPT_TEMPLATE_SHA256,
        prompt_template_snapshot=QUESTION_PROMPT_TEMPLATE,
        validation_errors=list(validation_errors or []),
        validated=False,
        review_status=QuestionReviewStatus.NOT_GENERATABLE,
        created_at=timestamp,
        updated_at=timestamp,
    )


def _validate_scope_and_evidence(
    repository: BusinessRepository,
    pair: ScenarioChainPair,
    *,
    graph_scope: str,
    principal: BusinessPrincipal | None,
    document_store: Any,
    allowed_corpus_ids: set[str] | None,
) -> tuple[Any, Any, Any, str | None]:
    if pair.graph_scope != graph_scope:
        return None, None, None, 'combination graph scope mismatch'
    scenario = repository.get_snapshot(pair.scenario_id, pair.scenario_snapshot_version)
    if scenario is None:
        return None, None, None, 'scenario snapshot not found'
    if scenario.graph_scope is None:
        return None, None, None, 'scenario snapshot graph scope is missing'
    if scenario.graph_scope != graph_scope:
        return None, None, None, 'scenario snapshot graph scope mismatch'
    if scenario_snapshot_content_hash(scenario) != pair.scenario_content_hash:
        return None, None, None, 'scenario snapshot drifted'
    template = repository.get_template(scenario.template_id, scenario.template_version)
    if template is None:
        return None, None, None, 'scenario template version not found'
    if template.status is not TemplateStatus.PUBLISHED:
        return None, None, None, 'scenario template version is not published'

    chain = get_decision_chain(
        repository,
        pair.chain_id,
        version=pair.chain_version,
        graph_scope=graph_scope,
    )
    if chain is None:
        return None, scenario, template, 'decision chain not found in graph scope'
    if chain.graph_scope != graph_scope:
        return None, scenario, template, 'decision chain graph scope mismatch'
    fingerprint = decision_chain_evidence_fingerprint(chain)
    if fingerprint != pair.chain_evidence_fingerprint:
        return None, scenario, template, 'decision chain evidence fingerprint drifted'
    blocked = _chain_blocked_reason(chain)
    if blocked:
        return chain, scenario, template, blocked
    derived_corpus_ids = _derive_allowed_corpus_ids(principal, allowed_corpus_ids)
    if not isinstance(scenario.data, dict):
        return chain, scenario, template, 'scenario snapshot data is invalid'
    evidence = _all_chain_evidence(chain)
    if not evidence:
        return chain, scenario, template, 'decision chain evidence is missing'
    evidence_errors = _validate_evidence_visibility(
        evidence,
        graph_scope=graph_scope,
        scenario=scenario,
        document_store=document_store,
        allowed_corpus_ids=derived_corpus_ids,
    )
    if evidence_errors:
        return (
            chain,
            scenario,
            template,
            'evidence validation failed: ' + '; '.join(evidence_errors),
        )
    if document_store is not None:
        visible = decision_chain_correction_dependencies_visible(
            chain,
            repository=repository,
            document_store=document_store,
            graph_scope=graph_scope,
            allowed_corpus_ids=derived_corpus_ids,
        )
        if not visible:
            return chain, scenario, template, CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON
    elif principal is not None and not principal.can_access_all_scopes:
        return chain, scenario, template, CORRECTION_DEPENDENCIES_NOT_VISIBLE_REASON
    return chain, scenario, template, None


def _canonical_pair_for_generation(
    repository: BusinessRepository,
    pair: ScenarioChainPair,
    *,
    graph_scope: str,
    principal: BusinessPrincipal | None,
    document_store: Any,
) -> ScenarioChainPair:
    visible = _visible_pair(repository, pair, principal=principal, document_store=document_store)
    if visible is None:
        raise QuestionGenerationNotFoundError('scenario chain pair not found')
    return visible


def _validate_evidence_visibility(
    evidence: Iterable[Any],
    *,
    graph_scope: str,
    scenario: ScenarioSnapshot | None = None,
    document_store: Any,
    allowed_corpus_ids: set[str] | None,
) -> list[str]:
    evidence_items = list(evidence)
    if not evidence_items:
        return ['evidence is required for a generated question']
    errors: list[str] = []
    for item in evidence_items:
        reference = _evidence_reference(item)
        if reference is None:
            errors.append('evidence reference is invalid')
            continue
        if reference.kind == 'scenario_field':
            if scenario is None:
                errors.append(
                    'scenario_field evidence cannot be verified without the frozen scenario snapshot'
                )
            elif not _scenario_field_reference_matches(reference, scenario):
                errors.append('scenario_field evidence does not match the frozen scenario snapshot')
            continue
        if not reference.document_id:
            errors.append('non-scenario evidence requires a verifiable document_id')
            continue
        if document_store is None:
            errors.append(
                'evidence document visibility cannot be verified without a document store'
            )
            continue
        try:
            document = document_store.get(reference.document_id)
        except Exception:
            errors.append('evidence document could not be retrieved')
            continue
        if document is None or getattr(document, 'document_id', reference.document_id) != (
            reference.document_id
        ):
            errors.append('evidence document is not retrievable')
            continue
        if getattr(document, 'group_id', None) != graph_scope:
            errors.append('evidence document graph scope mismatch')
        if getattr(document, 'ingest_status', None) != 'completed':
            errors.append('evidence document ingestion is incomplete')
        corpus_id = getattr(document, 'corpus_id', None)
        if not corpus_id:
            errors.append('evidence document corpus is missing')
        elif allowed_corpus_ids is not None and corpus_id not in allowed_corpus_ids:
            errors.append('evidence document corpus is not visible')
    return errors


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
    provider_base_url: str | None = None,
    provider_config_fingerprint: str | None = None,
    generation_parameters: dict[str, Any] | None = None,
    actor: str = 'system',
    force: bool = False,
) -> QuestionGenerationResult:
    requested_scope = graph_scope if graph_scope is not None else pair.graph_scope
    scope = _resolved_scope(requested_scope, None)
    assert scope is not None
    _require_principal_scope(principal, scope)
    if scope != pair.graph_scope:
        return _failed_skeleton(
            pair=pair,
            scope=scope,
            reason='combination graph scope mismatch',
            model_id=model_id,
            provider_base_url=provider_base_url,
            provider_config_fingerprint=provider_config_fingerprint,
            generation_parameters=generation_parameters,
        )
    derived_corpus_ids = _derive_allowed_corpus_ids(principal, allowed_corpus_ids)
    canonical_pair = _canonical_pair_for_generation(
        repository,
        pair,
        graph_scope=scope,
        principal=principal,
        document_store=document_store,
    )
    if not _pair_bindings_match(canonical_pair, pair):
        return _failed_skeleton(
            pair=canonical_pair,
            scope=scope,
            reason='combination pair snapshot binding mismatch',
            model_id=model_id,
            provider_base_url=provider_base_url,
            provider_config_fingerprint=provider_config_fingerprint,
            generation_parameters=generation_parameters,
        )
    pair = canonical_pair

    if pair.status is not CombinationStatus.ELIGIBLE:
        reason = pair.blocked_reason
        if not reason:
            if pair.status is CombinationStatus.BUDGET_TRUNCATED:
                reason = 'combination not scheduled due to budget'
            elif pair.status is CombinationStatus.INVALID:
                reason = 'combination is invalid'
            else:
                reason = 'combination is not eligible for question generation'
        failed = _failed_skeleton(
            pair=pair,
            scope=scope,
            reason=reason,
            model_id=model_id,
            provider_base_url=provider_base_url,
            provider_config_fingerprint=provider_config_fingerprint,
            generation_parameters=generation_parameters,
        )
        return _store_failed_atomic(
            repository,
            failed,
            actor=actor,
            force=force,
            principal=principal,
            document_store=document_store,
            allowed_corpus_ids=derived_corpus_ids,
        )

    chain, scenario, template, blocked = _validate_scope_and_evidence(
        repository,
        pair,
        graph_scope=scope,
        principal=principal,
        document_store=document_store,
        allowed_corpus_ids=derived_corpus_ids,
    )
    if blocked is not None:
        failed = _failed_skeleton(
            pair=pair,
            scope=scope,
            reason=blocked,
            model_id=model_id,
            provider_base_url=provider_base_url,
            provider_config_fingerprint=provider_config_fingerprint,
            generation_parameters=generation_parameters,
        )
        return _store_failed_atomic(
            repository,
            failed,
            actor=actor,
            force=force,
            principal=principal,
            document_store=document_store,
            allowed_corpus_ids=derived_corpus_ids,
        )
    assert chain is not None and scenario is not None

    evidence = _all_chain_evidence(chain)
    if not evidence:
        failed = _failed_skeleton(
            pair=pair,
            scope=scope,
            reason='evidence insufficient for question generation',
            model_id=model_id,
            provider_base_url=provider_base_url,
            provider_config_fingerprint=provider_config_fingerprint,
            generation_parameters=generation_parameters,
        )
        return _store_failed_atomic(
            repository,
            failed,
            actor=actor,
            force=force,
            principal=principal,
            document_store=document_store,
            allowed_corpus_ids=derived_corpus_ids,
        )

    chain_snapshot = chain.model_dump(mode='json')
    scenario_snapshot = _frozen_scenario(scenario, template)
    template_snapshot = template.model_dump(mode='json') if template is not None else None
    prompt = _render_question_prompt(chain, scenario, template, evidence)
    now = utc_now()
    generation_id = stable_question_generation_id(
        graph_scope=scope,
        plan_id=pair.plan_id,
        pair_id=pair.pair_id,
        chain_id=pair.chain_id,
        chain_version=pair.chain_version,
        chain_evidence_fingerprint=pair.chain_evidence_fingerprint,
        scenario_id=pair.scenario_id,
        scenario_snapshot_version=pair.scenario_snapshot_version,
        scenario_content_hash=pair.scenario_content_hash,
    )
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
        scenario_template_id=scenario.template_id,
        scenario_template_version=scenario.template_version,
        scenario_template_sha256=(
            _content_sha256(template_snapshot) if template_snapshot is not None else None
        ),
        status=QuestionGenerationStatus.RUNNING,
        model_id=model_id,
        provider_base_url=provider_base_url,
        provider_config_fingerprint=provider_config_fingerprint,
        generation_parameters=generation_parameters or {},
        prompt_template_sha256=QUESTION_PROMPT_TEMPLATE_SHA256,
        prompt_template_snapshot=QUESTION_PROMPT_TEMPLATE,
        prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
        chain_snapshot=chain_snapshot,
        chain_snapshot_sha256=_content_sha256(chain_snapshot),
        scenario_snapshot=scenario_snapshot,
        scenario_snapshot_sha256=_content_sha256(scenario_snapshot),
        template_snapshot=template_snapshot,
        template_snapshot_sha256=(
            _content_sha256(template_snapshot) if template_snapshot is not None else None
        ),
        scenario_context=scenario.data,
        evidence=evidence,
        evidence_package=evidence,
        coverage_units=_coverage_units(chain),
        review_status=QuestionReviewStatus.NEEDS_REVIEW,
        created_at=now,
        updated_at=now,
    )

    while True:
        claim_state, claimed = _claim_running_atomic(
            repository,
            running,
            actor=actor,
            force=force,
        )
        if claim_state == 'reuse':
            return claimed
        if claim_state == 'claimed':
            break
        waited = await _wait_for_inflight(repository, claimed)
        if waited.status in (
            QuestionGenerationStatus.PENDING,
            QuestionGenerationStatus.RUNNING,
        ) and _attempt_lease_expired(waited):
            continue
        return waited

    def _failed_from_claimed(
        reason: str, validation_errors: list[str] | None = None
    ) -> QuestionGenerationResult:
        return _update_result(
            claimed,
            status=QuestionGenerationStatus.FAILED,
            question=None,
            reason=reason,
            blocked_reason=reason,
            failure_reason=reason,
            validation_errors=list(validation_errors or []),
            validated=False,
            review_status=QuestionReviewStatus.NOT_GENERATABLE,
            lease_owner=None,
            lease_expires_at=None,
            revision=claimed.revision + 1,
            export_eligible=False,
            updated_at=utc_now(),
        )

    if llm_call is None:
        final = _failed_from_claimed('LLM provider is not configured')
        return _persist_update(repository, final, actor=actor)

    validation_errors = _validate_evidence_visibility(
        evidence,
        graph_scope=scope,
        scenario=scenario,
        document_store=document_store,
        allowed_corpus_ids=derived_corpus_ids,
    )
    if validation_errors:
        reason = 'generated question validation failed: ' + '; '.join(validation_errors)
        final = _failed_from_claimed(reason, validation_errors)
        return _persist_update(repository, final, actor=actor)

    try:
        response = await llm_call(prompt)
    except asyncio.CancelledError:
        cancelled = _failed_from_claimed('question generation cancelled')
        with suppress(Exception):
            _persist_update(repository, cancelled, actor=actor)
        raise
    except Exception as exc:
        reason = _provider_failure_reason(exc)
        final = _failed_from_claimed(reason)
        return _persist_update(repository, final, actor=actor)

    raw_question = str(response).strip() if response is not None else ''
    existing_questions = _existing_question_texts(
        repository,
        graph_scope=scope,
        principal=principal,
        document_store=document_store,
        allowed_corpus_ids=derived_corpus_ids,
        exclude_generation_id=claimed.generation_id,
    )
    validation_errors = validate_generated_question(
        raw_question,
        pair=pair,
        chain=chain,
        scenario=scenario,
        evidence=evidence,
        existing_questions=existing_questions,
        document_store=document_store,
        allowed_corpus_ids=derived_corpus_ids,
    )
    if validation_errors:
        reason = 'generated question validation failed: ' + '; '.join(validation_errors)
        final = _failed_from_claimed(reason, validation_errors)
        return _persist_update(repository, final, actor=actor)

    succeeded = _update_result(
        claimed,
        status=QuestionGenerationStatus.SUCCEEDED,
        question=raw_question,
        original_question=claimed.original_question or raw_question,
        reason=None,
        blocked_reason=None,
        failure_reason=None,
        validation_errors=[],
        validated=True,
        review_status=QuestionReviewStatus.NEEDS_REVIEW,
        lease_owner=None,
        lease_expires_at=None,
        revision=claimed.revision + 1,
        export_eligible=False,
        updated_at=utc_now(),
    )
    # Re-check duplicates inside the finalize transaction so two different
    # pairs cannot both commit the same question concurrently.
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations '
                'WHERE generation_id = ? AND plan_id = ? AND pair_id = ?',
                (str(succeeded.generation_id), str(succeeded.plan_id), str(succeeded.pair_id)),
            ).fetchone()
            current = _row_to_result(row)
            if (
                current is None
                or current.status is not QuestionGenerationStatus.RUNNING
                or current.attempt_token != claimed.attempt_token
                or current.attempt != claimed.attempt
                or current.revision != claimed.revision
            ):
                repository._connection.rollback()
                if current is not None:
                    return current
                raise RuntimeError('question generation record disappeared during finalize')
            current_questions = _existing_question_texts(
                repository,
                graph_scope=scope,
                principal=principal,
                document_store=document_store,
                allowed_corpus_ids=derived_corpus_ids,
                exclude_generation_id=succeeded.generation_id,
            )
            if _question_duplicates_existing(raw_question, current_questions):
                duplicate_error = 'question duplicates an existing question'
                failed = _failed_from_claimed(
                    'generated question validation failed: ' + duplicate_error,
                    [duplicate_error],
                )
                repository._connection.execute(
                    'UPDATE chain_scenario_question_generations '
                    'SET payload = ?, status = ?, review_status = ?, updated_at = ? '
                    'WHERE generation_id = ? AND plan_id = ? AND pair_id = ?',
                    (
                        failed.model_dump_json(),
                        failed.status.value,
                        failed.review_status.value,
                        failed.updated_at.isoformat(),
                        str(failed.generation_id),
                        str(failed.plan_id),
                        str(failed.pair_id),
                    ),
                )
                repository.record_audit(
                    actor=actor,
                    action='chain_scenario_question_generation',
                    object_ref=f'question-generation:{failed.generation_id}',
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={
                        'plan_id': str(failed.plan_id),
                        'pair_id': str(failed.pair_id),
                        'status': failed.status.value,
                        'reason': failed.reason,
                    },
                )
                repository._connection.commit()
                return failed
            cursor = repository._connection.execute(
                'UPDATE chain_scenario_question_generations '
                'SET payload = ?, status = ?, review_status = ?, updated_at = ? '
                'WHERE generation_id = ? AND plan_id = ? AND pair_id = ?',
                (
                    succeeded.model_dump_json(),
                    succeeded.status.value,
                    succeeded.review_status.value,
                    succeeded.updated_at.isoformat(),
                    str(succeeded.generation_id),
                    str(succeeded.plan_id),
                    str(succeeded.pair_id),
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError('question generation record disappeared during finalize')
            repository.record_audit(
                actor=actor,
                action='chain_scenario_question_generation',
                object_ref=f'question-generation:{succeeded.generation_id}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'plan_id': str(succeeded.plan_id),
                    'pair_id': str(succeeded.pair_id),
                    'status': succeeded.status.value,
                    'review_status': succeeded.review_status.value,
                    'model_id': succeeded.model_id,
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise
    return succeeded


def _normalize_review_decision(value: QuestionReviewStatus | str) -> QuestionReviewStatus:
    if isinstance(value, QuestionReviewStatus):
        decision = value
    else:
        normalized = str(value).strip().casefold()
        aliases = {
            'accept': QuestionReviewStatus.APPROVED,
            'accepted': QuestionReviewStatus.APPROVED,
            'approve': QuestionReviewStatus.APPROVED,
            'approved': QuestionReviewStatus.APPROVED,
            'reject': QuestionReviewStatus.REJECTED,
            'rejected': QuestionReviewStatus.REJECTED,
        }
        if normalized not in aliases:
            raise ValueError('review decision must be approved or rejected')
        decision = aliases[normalized]
    if decision not in (QuestionReviewStatus.APPROVED, QuestionReviewStatus.REJECTED):
        raise ValueError('review decision must be approved or rejected')
    return decision


def review_question_generation(
    repository: BusinessRepository,
    generation_id: UUID | str,
    *,
    decision: QuestionReviewStatus | str,
    actor: str,
    question: str | None = None,
    reason: str | None = None,
    expected_revision: int | None = None,
    graph_scope: str | None = None,
    scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
) -> QuestionGenerationResult:
    resolved_decision = _normalize_review_decision(decision)
    normalized_reason = _normalize_review_reason(reason)
    if resolved_decision is QuestionReviewStatus.REJECTED and not normalized_reason:
        raise ValueError('rejected questions require a reason')
    derived_corpus_ids = _derive_allowed_corpus_ids(principal, allowed_corpus_ids)
    current = get_question_generation(
        repository,
        generation_id,
        graph_scope=graph_scope,
        scope=scope,
        principal=principal,
        document_store=document_store,
        allowed_corpus_ids=derived_corpus_ids,
    )
    if current is None:
        raise QuestionGenerationNotFoundError('question generation not found')
    if expected_revision is not None and expected_revision != current.revision:
        raise QuestionGenerationConflictError(
            'question generation changed since it was read; reload before reviewing'
        )
    if current.status is not QuestionGenerationStatus.SUCCEEDED or not current.question:
        raise QuestionGenerationConflictError(
            'failed or blocked question generation cannot be reviewed'
        )
    with repository._lock:
        repository._connection.execute('BEGIN IMMEDIATE')
        try:
            row = repository._connection.execute(
                'SELECT payload FROM chain_scenario_question_generations WHERE generation_id = ?',
                (str(current.generation_id),),
            ).fetchone()
            latest = _row_to_result(row)
            if latest is None:
                raise QuestionGenerationNotFoundError('question generation not found')
            if expected_revision is not None and latest.revision != expected_revision:
                raise QuestionGenerationConflictError(
                    'question generation changed since it was read; reload before reviewing'
                )
            if latest.revision != current.revision:
                raise QuestionGenerationConflictError(
                    'question generation changed since it was read; reload before reviewing'
                )
            if latest.status is not QuestionGenerationStatus.SUCCEEDED or not latest.question:
                raise QuestionGenerationConflictError(
                    'failed or blocked question generation cannot be reviewed'
                )
            if not _result_visible(
                repository,
                latest,
                principal=principal,
                document_store=document_store,
                allowed_corpus_ids=derived_corpus_ids,
                require_evidence=True,
            ):
                raise QuestionGenerationNotFoundError('question generation not found')
            new_question = latest.question
            previous_question = latest.question
            should_validate = False
            if question is not None and question.strip() != latest.question.strip():
                new_question = question.strip()
                should_validate = True
            elif resolved_decision is QuestionReviewStatus.APPROVED:
                should_validate = True
            if should_validate:
                validation_errors = _question_text_errors(new_question)
                if not validation_errors:
                    existing_questions = _existing_question_texts(
                        repository,
                        graph_scope=latest.graph_scope,
                        principal=principal,
                        document_store=document_store,
                        allowed_corpus_ids=derived_corpus_ids,
                        exclude_generation_id=latest.generation_id,
                    )
                    if _question_duplicates_existing(new_question, existing_questions):
                        validation_errors.append('question duplicates an existing question')
                if not validation_errors:
                    scenario_snapshot = _stored_scenario_snapshot(repository, latest)
                    if scenario_snapshot is None:
                        validation_errors.append('stored scenario snapshot cannot be verified')
                    else:
                        validation_errors.extend(
                            _validate_evidence_visibility(
                                list(latest.evidence),
                                graph_scope=latest.graph_scope,
                                scenario=scenario_snapshot,
                                document_store=document_store,
                                allowed_corpus_ids=derived_corpus_ids,
                            )
                        )
                if validation_errors:
                    raise ValueError('question validation failed: ' + '; '.join(validation_errors))
            now = utc_now()
            new_revision = latest.revision + 1
            event = QuestionGenerationReviewEvent(
                decision=resolved_decision,
                actor=actor,
                reason=normalized_reason,
                previous_question=(
                    previous_question if new_question != previous_question else None
                ),
                new_question=new_question if new_question != previous_question else None,
                revision=new_revision,
                reviewed_at=now,
            )
            updated = _update_result(
                latest,
                question=new_question,
                original_question=latest.original_question or latest.question,
                review_status=resolved_decision,
                review_reason=normalized_reason,
                reviewed_by=actor,
                reviewed_at=now,
                revision=new_revision,
                review_history=[*latest.review_history, event],
                validation_errors=[],
                validated=True,
                export_eligible=resolved_decision is QuestionReviewStatus.APPROVED,
                updated_at=now,
            )
            cursor = repository._connection.execute(
                'UPDATE chain_scenario_question_generations '
                'SET payload = ?, status = ?, review_status = ?, updated_at = ? '
                "WHERE generation_id = ? AND plan_id = ? AND pair_id = ? AND status = 'succeeded'",
                (
                    updated.model_dump_json(),
                    updated.status.value,
                    updated.review_status.value,
                    updated.updated_at.isoformat(),
                    str(updated.generation_id),
                    str(updated.plan_id),
                    str(updated.pair_id),
                ),
            )
            if cursor.rowcount != 1:
                raise QuestionGenerationConflictError('question generation changed during review')
            repository.record_audit(
                actor=actor,
                action='question_generation_reviewed',
                object_ref=f'question-generation:{updated.generation_id}',
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'plan_id': str(updated.plan_id),
                    'pair_id': str(updated.pair_id),
                    'decision': resolved_decision.value,
                    'revision': updated.revision,
                    'edited': new_question != previous_question,
                },
            )
            repository._connection.commit()
        except Exception:
            repository._connection.rollback()
            raise
    return updated


def question_generation_export_eligible(result: QuestionGenerationResult) -> bool:
    return bool(result.export_eligible)


def _report_for_results(
    plan: CombinationPlan,
    results: list[QuestionGenerationResult],
) -> QuestionGenerationPlanReport:
    by_pair = {(result.plan_id, result.pair_id): result for result in results}
    outcomes: list[QuestionGenerationPairOutcome] = []
    failure_reasons: dict[str, int] = {}
    failed_pair_ids: list[UUID] = []
    uncovered_pair_ids: list[UUID] = []
    for entry in plan.entries:
        result = by_pair.get((entry.plan_id, entry.pair_id))
        reason = result.reason if result is not None and result.reason else entry.blocked_reason
        outcomes.append(
            QuestionGenerationPairOutcome(
                pair_id=entry.pair_id,
                plan_id=entry.plan_id,
                graph_scope=entry.graph_scope,
                combination_status=entry.status,
                budget_truncated=entry.budget_truncated,
                schedulable=entry.scheduled,
                generation_id=result.generation_id if result is not None else None,
                generation_status=result.status if result is not None else None,
                review_status=result.review_status if result is not None else None,
                reason=reason,
                export_eligible=bool(result is not None and result.export_eligible),
            )
        )
        if result is not None and result.status is QuestionGenerationStatus.FAILED:
            failed_pair_ids.append(entry.pair_id)
            uncovered_pair_ids.append(entry.pair_id)
            if reason:
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
        elif result is None or result.status is not QuestionGenerationStatus.SUCCEEDED:
            uncovered_pair_ids.append(entry.pair_id)
            if result is None:
                failed_pair_ids.append(entry.pair_id)
                fallback_reason = entry.blocked_reason or 'combination was not processed'
                failure_reasons[fallback_reason] = failure_reasons.get(fallback_reason, 0) + 1
    results_by_status = {
        status: sum(1 for result in results if result.status is status)
        for status in QuestionGenerationStatus
    }
    return QuestionGenerationPlanReport(
        plan_id=plan.plan_id,
        graph_scope=plan.graph_scope,
        total_combinations=plan.total_combinations,
        schedulable_count=plan.schedulable_count,
        eligible_count=sum(
            1 for entry in plan.entries if entry.status is CombinationStatus.ELIGIBLE
        ),
        succeeded_count=results_by_status[QuestionGenerationStatus.SUCCEEDED],
        failed_count=results_by_status[QuestionGenerationStatus.FAILED],
        pending_count=results_by_status[QuestionGenerationStatus.PENDING],
        running_count=results_by_status[QuestionGenerationStatus.RUNNING],
        ineligible_count=sum(
            1 for entry in plan.entries if entry.status is CombinationStatus.INELIGIBLE
        ),
        budget_truncated_count=sum(
            1 for entry in plan.entries if entry.status is CombinationStatus.BUDGET_TRUNCATED
        ),
        approved_count=sum(
            1 for result in results if result.review_status is QuestionReviewStatus.APPROVED
        ),
        export_eligible_count=sum(1 for result in results if result.export_eligible),
        failure_reasons=dict(sorted(failure_reasons.items())),
        failed_pair_ids=failed_pair_ids,
        uncovered_pair_ids=uncovered_pair_ids,
        coverage_exhaustive=False,
        non_exhaustive=True,
        coverage_scope='combination_plan_pairs',
        results=results,
        pair_outcomes=outcomes,
        stop_reason=(
            None
            if all(
                result.status
                in (
                    QuestionGenerationStatus.SUCCEEDED,
                    QuestionGenerationStatus.FAILED,
                )
                for result in results
            )
            else 'in_progress'
        ),
    )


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
    provider_base_url: str | None = None,
    provider_config_fingerprint: str | None = None,
    generation_parameters: dict[str, Any] | None = None,
    actor: str = 'system',
    only_eligible: bool = False,
    force: bool = False,
) -> list[QuestionGenerationResult]:
    resolved_scope = _resolved_scope(graph_scope, None)
    _require_principal_scope(principal, resolved_scope)
    plan = _load_plan(
        repository,
        plan_id,
        graph_scope=resolved_scope,
        principal=principal,
        document_store=document_store,
    )
    if plan is None:
        raise QuestionGenerationNotFoundError('combination plan not found')
    scope = resolved_scope or plan.graph_scope
    _require_principal_scope(principal, scope)
    derived_corpus_ids = _derive_allowed_corpus_ids(principal, allowed_corpus_ids)
    results: list[QuestionGenerationResult] = []
    for pair in plan.entries:
        if only_eligible and pair.status is not CombinationStatus.ELIGIBLE:
            continue
        result = await generate_question_for_pair(
            repository,
            pair,
            graph_scope=scope,
            principal=principal,
            document_store=document_store,
            allowed_corpus_ids=derived_corpus_ids,
            llm_call=llm_call,
            model_id=model_id,
            provider_base_url=provider_base_url,
            provider_config_fingerprint=provider_config_fingerprint,
            generation_parameters=generation_parameters,
            actor=actor,
            force=force,
        )
        results.append(result)
    return results


async def generate_question_plan_report(
    repository: BusinessRepository,
    plan_id: UUID | str,
    *,
    graph_scope: str | None = None,
    principal: BusinessPrincipal | None = None,
    document_store: Any = None,
    allowed_corpus_ids: set[str] | None = None,
    llm_call: LLMCall | None = None,
    model_id: str | None = None,
    provider_base_url: str | None = None,
    provider_config_fingerprint: str | None = None,
    generation_parameters: dict[str, Any] | None = None,
    actor: str = 'system',
    only_eligible: bool = False,
    force: bool = False,
) -> QuestionGenerationPlanReport:
    resolved_scope = _resolved_scope(graph_scope, None)
    plan = _load_plan(
        repository,
        plan_id,
        graph_scope=resolved_scope,
        principal=principal,
        document_store=document_store,
    )
    if plan is None:
        raise QuestionGenerationNotFoundError('combination plan not found')
    results = await generate_questions_for_plan(
        repository,
        plan_id,
        graph_scope=resolved_scope or plan.graph_scope,
        principal=principal,
        document_store=document_store,
        allowed_corpus_ids=allowed_corpus_ids,
        llm_call=llm_call,
        model_id=model_id,
        provider_base_url=provider_base_url,
        provider_config_fingerprint=provider_config_fingerprint,
        generation_parameters=generation_parameters,
        actor=actor,
        only_eligible=only_eligible,
        force=force,
    )
    return _report_for_results(plan, results)


generate_question_for_combination = generate_question_for_pair
generate_questions_for_combinations = generate_questions_for_plan
generate_chain_scenario_question = generate_question_for_pair
generate_chain_scenario_questions = generate_questions_for_plan
generate_scenario_chain_question = generate_question_for_pair
generate_scenario_chain_questions = generate_questions_for_plan
create_question_generation = generate_question_for_pair
create_question_generations = generate_questions_for_plan
generate_question_generation_report = generate_question_plan_report
