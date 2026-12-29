from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from difflib import SequenceMatcher
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

import httpx
from business_core.clarification import (
    CLARIFICATION_CONTRACT_VERSION,
    MAX_CLARIFICATION_TRIGGERS,
    ClarificationEvaluation,
    ClarificationTrigger,
    ClarificationTurnContext,
    UserTurnSource,
    UserTurnSourceKind,
    clarification_context_update,
    evaluate_clarification_trigger,
    resolve_scenario_field_path,
    scenario_field_text,
)
from business_core.datasets import (
    CONVERSATION_SCHEMA_VERSION,
    GRPO_REWARD_STATUS_VALID,
    LLAMAFACTORY_TRAINER_PROJECTION_FORMATS,
    MAX_CONVERSATION_STEPS,
    MAX_CONVERSATION_TOOLS,
    MAX_CONVERSATION_TURNS,
    MAX_MULTI_TURN_CONFIG_BYTES,
    MAX_STORED_SAMPLE_PAYLOAD_BYTES,
    MULTI_TURN_SAMPLE_SCHEMA_VERSION,
    MULTI_TURN_STEP_SCHEMA_VERSION,
    AvailableContext,
    CandidateCompletion,
    ConversationMode,
    ConversationToolCall,
    ConversationToolDefinition,
    ConversationTurnRole,
    DatasetConversation,
    DatasetConversationTurn,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    GenerationProvenance,
    GenerationStageProvenance,
    MultiTurnStep,
    MultiTurnStepKind,
    MultiTurnTool,
    RewardScore,
    Rubric,
    ToolResultSource,
    grpo_prompt_text,
    grpo_rubric_hash,
    validate_teacher_scoring_provenance,
)
from business_core.documents import EvidenceRef
from business_core.tool_schemas import (
    ToolSchemaError,
    canonical_json_text,
    validate_tool_payload,
)
from graphiti_core.errors import NodeNotFoundError
from graphiti_core.search.search_config import SearchScope
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)

from graph_service.business.answer_validation import (
    ANSWER_VALIDATION_MAX_ATTEMPTS,
    ANSWER_VALIDATION_VERSION,
    render_generation_template,
    validate_generated_answer,
    validate_generated_think,
    validate_scenario_binding,
    validation_feedback,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.evidence_packages import (
    EVIDENCE_PACKAGE_MISSING,
    EvidencePackageError,
    EvidencePackageSnapshot,
    EvidencePackageStore,
    attach_evidence_package,
    build_evidence_package,
    content_digest,
    decode_evidence_package,
    evidence_digest,
    read_evidence_package_reference,
    source_key,
    validate_evidence_package_snapshot,
)
from graph_service.business.generation_diagnostics import (
    classify_generation_failure,
    diagnostic_for_failed_result,
)
from graph_service.business.graph_corrections import (
    CorrectionConflict,
    EndpointCorrection,
    correction_document_ids,
    effective_endpoints,
    get_corrections,
)
from graph_service.business.graph_review import (
    relation_evidence_hash,
    relation_review_blocks_evidence,
)
from graph_service.business.jobs import (
    Job,
    JobCancelledError,
    LeaseLostError,
    SQLiteJobQueue,
)
from graph_service.business.models import (
    DatasetTask,
    GenerationTemplate,
    GenerationTemplateKind,
    GenerationTemplateReference,
    ScenarioSnapshot,
    TaskStatus,
    TemplateStatus,
    utc_now,
)
from graph_service.business.provenance import (
    EVIDENCE_DECLARATION_FIELDS,
    normalize_episode_ids,
    verified_episode_reference,
    verified_stored_episode_reference_for_document,
)
from graph_service.business.provider_config import PROVIDER_CONFIG_FINGERPRINT_KEY
from graph_service.business.repository import BusinessRepository
from graph_service.business.request_limits import (
    MAX_COVERAGE_GOAL_LENGTH,
    MAX_COVERAGE_GOALS,
    MAX_COVERAGE_GOALS_BYTES,
    MAX_EXPORT_FILTER_BYTES,
    MAX_EXPORT_FILTER_ENTRY_LENGTH,
    MAX_EXPORT_TASK_ID_LENGTH,
    MAX_RUBRIC_JSON_BYTES,
    MAX_RUBRIC_JSON_DEPTH,
    MAX_RUBRIC_JSON_NODES,
    MAX_RUBRIC_VERSION_LENGTH,
    MAX_SAMPLE_PREFERENCE_LENGTH,
    request_limit_error,
    validate_json_value,
    validate_text_list,
)
from graph_service.business.retrieval import (
    authorization_search_candidate_limits,
    business_query_vector,
)
from graph_service.business.sample_returns import (
    SAMPLE_RETURN_ALREADY_RETURNED_DETAIL,
    SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL,
    child_sample_id_for_return,
)
from graph_service.business.sample_revision import dataset_sample_revision

LLMCall = Callable[[str], Awaitable[str]]
JobCheck = Callable[[], None]
JobProgress = Callable[[str, int, dict[str, Any] | None], None]
QUESTION_PROMPT_VERSION = 'question.v1'
QUESTION_REFILL_PROMPT_VERSION = 'question.refill.v1'
STAGE_SOURCES_VERSION = 'stage-sources.v1'
QUESTION_DUPLICATE_THRESHOLD = 0.92
QUESTION_SIMILARITY_VERSION = 'question-similarity.v1'
QUESTION_SIMILARITY_METHOD = 'char_bigram_sequence_v1'
QUESTION_DUPLICATE_REPORT_VERSION = 'question-duplicate-report.v1'
GENERATION_TERMINATION_VERSION = 'generation-termination.v1'
CORRECTION_DOCUMENT_IDS_METADATA_KEY = 'correction_document_ids'
COVERAGE_ITERATION_VERSION = 'coverage-iteration.v1'
COVERAGE_ITERATION_MAX_ROUNDS = 4
COVERAGE_ITERATION_MAX_CANDIDATE_ATTEMPTS = 200
COVERAGE_THRESHOLD_SCALE = 10_000
_QUESTION_SIMILARITY_METHOD_PATTERN = re.compile(r'^[a-z][a-z0-9_.-]{0,99}$')
_QUESTION_SIMILARITY_SCORERS: dict[str, Callable[[Any, Any], float]] = {}


def register_question_similarity_method(name: str, scorer: Callable[[Any, Any], float]) -> None:
    """Register a deterministic question similarity scorer for request policies.

    Scorers compare two ``_QuestionSignature`` values and must return a finite
    number in ``[0, 1]``. The existing numeric-expression, character-containment,
    and length-ratio duplicate guards still run around the scorer.
    """

    if not isinstance(name, str) or not _QUESTION_SIMILARITY_METHOD_PATTERN.fullmatch(name):
        raise ValueError('question similarity method name is invalid')
    if not callable(scorer):
        raise ValueError('question similarity scorer must be callable')
    if name in _QUESTION_SIMILARITY_SCORERS:
        raise ValueError(f'question similarity method {name!r} is already registered')
    _QUESTION_SIMILARITY_SCORERS[name] = scorer


def _registered_question_similarity_scorer(method: str) -> Callable[[Any, Any], float]:
    scorer = _QUESTION_SIMILARITY_SCORERS.get(method)
    if scorer is None:
        raise ValueError(f'question similarity method {method!r} is not registered')
    return scorer


MULTI_TURN_ORCHESTRATION_VERSION = 'multi-turn.v1'
MULTI_TURN_STEP_ORCHESTRATION_VERSION = 'multi-turn.v2'
MULTI_TURN_MAX_ASSISTANT_TURNS = 8
MULTI_TURN_DEFAULT_ASSISTANT_TURNS = 2
TOOL_CALL_PROMPT_VERSION = 'tool-call.v1'
CONFIGURED_STEP_PROVENANCE_MODEL_ID = 'configured-step'
_EPISODE_SOURCE_LOOKUP_BATCH_SIZE = 25
_GRAPH_EDGE_SOURCE_FIELDS = (
    'document_id',
    'source_title',
    *EVIDENCE_DECLARATION_FIELDS,
    'page_start',
    'page_end',
    'source_locators',
    'file_sha256',
    'chunk_id',
    'chunk_sha256',
    'parser_version',
    'chunking_strategy_version',
    'enrichment_model_ids',
)


def _document_payload_text_sql(expression: str, field: str) -> str:
    return (
        f'CASE WHEN json_valid({expression}) THEN '
        f"CASE WHEN json_type({expression}) = 'object' "
        f"AND json_type({expression}, '$.{field}') = 'text' "
        f"THEN json_extract({expression}, '$.{field}') END END"
    )


def _valid_document_payload_sql(expression: str) -> str:
    return (
        f'CASE WHEN json_valid({expression}) THEN CASE WHEN '
        f"json_type({expression}) = 'object' "
        f"AND json_type({expression}, '$.document_id') = 'text' "
        f"AND json_type({expression}, '$.corpus_id') = 'text' "
        f"AND json_type({expression}, '$.group_id') = 'text' "
        f"AND json_type({expression}, '$.file_sha256') = 'text' "
        'THEN 1 ELSE 0 END ELSE 0 END = 1'
    )


@dataclass(frozen=True)
class _AcceptedRelationSnapshot:
    graph_scope: str
    edge_uuid: str
    revision: int
    document_ids: tuple[str, ...]
    review_fingerprint: str


def _review_supports_fingerprint(
    review: dict[str, Any] | None,
    fingerprint: str,
    *,
    correction_revision: int,
) -> bool:
    if review is None:
        return False
    reviewer = review.get('reviewer')
    review_revision = review.get('correction_revision')
    return (
        review.get('status') == 'supported'
        and isinstance(reviewer, str)
        and bool(reviewer.strip())
        and review.get('evidence_sha256') == fingerprint
        and not isinstance(review_revision, bool)
        and isinstance(review_revision, int)
        and review_revision == correction_revision
    )


def _graph_edge_matches_source(edge: EvidenceRef, source: EvidenceRef) -> bool:
    """Compare a persisted relation reference with one verified source reference."""
    return all(
        getattr(edge, field) == getattr(source, field) for field in _GRAPH_EDGE_SOURCE_FIELDS
    )


def correction_document_ids_for_relations(
    business_repository: BusinessRepository,
    graph_scope: str,
    edge_ids: list[str],
) -> tuple[str, ...]:
    if not edge_ids:
        return ()
    corrections = get_corrections(business_repository, graph_scope, edge_ids)
    return tuple(
        sorted(
            {
                document_id
                for correction in corrections.values()
                for document_id in correction_document_ids(correction)
            }
        )
    )


def sample_correction_document_ids(
    sample: DatasetSample,
    business_repository: BusinessRepository,
) -> tuple[str, ...]:
    graph_scope = sample.metadata.get('graph_scope')
    edge_ids = [
        reference.source_id for reference in sample.evidence if reference.kind == 'graph_edge'
    ]
    if not edge_ids:
        return ()
    if not isinstance(graph_scope, str) or not graph_scope.strip():
        raise ValueError('sample graph scope is not assigned')
    return correction_document_ids_for_relations(business_repository, graph_scope, edge_ids)


def pinned_correction_document_ids(sample: DatasetSample) -> tuple[str, ...] | None:
    if CORRECTION_DOCUMENT_IDS_METADATA_KEY not in sample.metadata:
        return None
    value = sample.metadata.get(CORRECTION_DOCUMENT_IDS_METADATA_KEY)
    if not isinstance(value, list | tuple):
        raise ValueError('sample correction dependencies are invalid')
    document_ids: list[str] = []
    for item in value:
        if (
            not isinstance(item, str)
            or not item
            or item != item.strip()
            or any(character.isspace() for character in item)
        ):
            raise ValueError('sample correction dependencies are invalid')
        document_ids.append(item)
    if len(document_ids) != len(set(document_ids)):
        raise ValueError('sample correction dependencies are invalid')
    return tuple(sorted(document_ids))


def pinned_correction_dependency_errors(
    sample: DatasetSample,
    current_document_ids: tuple[str, ...],
) -> list[str]:
    try:
        pinned = pinned_correction_document_ids(sample)
    except ValueError:
        return ['sample correction dependencies are invalid']
    if pinned is None:
        if current_document_ids:
            return ['sample correction dependencies are not pinned']
        return []
    if pinned != tuple(sorted(current_document_ids)):
        return ['sample correction dependencies do not match current relation corrections']
    return []


def sample_correction_dependency_errors(
    sample: DatasetSample,
    business_repository: BusinessRepository,
) -> list[str]:
    try:
        current = sample_correction_document_ids(sample, business_repository)
    except ValueError:
        return ['sample correction dependencies could not be verified']
    return pinned_correction_dependency_errors(sample, current)


def correction_dependencies_valid(
    correction: EndpointCorrection | None,
    *,
    graph_scope: str,
    document_store: Any,
    allowed_corpus_ids: set[str] | None,
) -> bool:
    for document_id in correction_document_ids(correction):
        document = document_store.get(document_id)
        if (
            document is None
            or getattr(document, 'group_id', None) != graph_scope
            or getattr(document, 'ingest_status', None) != 'completed'
            or not getattr(document, 'corpus_id', None)
            or (allowed_corpus_ids is not None and document.corpus_id not in allowed_corpus_ids)
        ):
            return False
    return True


def document_sources_share_sqlite(
    document_store: Any, business_repository: BusinessRepository
) -> bool:
    """Whether the document store reads the same SQLite file as the repository."""

    if not isinstance(document_store, DocumentStore):
        return False
    repository_path = business_repository.database_path
    document_path = document_store.database_path
    if repository_path == ':memory:' or document_path == ':memory:':
        return False
    try:
        return Path(repository_path).resolve() == Path(document_path).resolve()
    except OSError:
        return repository_path == document_path


class GenerationModelParameters(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    temperature: float = Field(default=0.2, ge=0, le=2)


class DatasetSampleConflictError(ValueError):
    """Raised when a sample changed while a scoring or review action was in flight."""


class GenerationValidationError(ValueError):
    """Raised when generated content fails deterministic validation."""

    def __init__(self, message: str, *, error_code: str) -> None:
        super().__init__(message)
        self.error_code = error_code


class DatasetSamplePayloadTooLarge(ValueError):
    """Raised when a stored sample payload exceeds the supported resource bounds."""


class CoverageIterationPolicy(BaseModel):
    """Opt-in bounded coverage-gap iteration fixed in the queued request.

    ``max_rounds_per_goal`` bounds question-generation provider calls per goal.
    Each call asks for at most the goal's remaining admitted budget, so
    ``question_count`` stays the final admitted-sample bound. Candidate attempts
    are separately bounded by ``max_candidate_attempts`` when set, and otherwise
    by ``question_count * max_rounds_per_goal``. ``coverage_threshold`` is the
    required fraction of a goal's verified candidate graph units covered by
    admitted samples; it is compared at basis-point precision with integer
    arithmetic. Omitting the policy keeps the historical one-pass behavior.

    Budgets apply to one service execution. A queued job that is retried after
    a failure repeats the same bounded work, so the provider-call ceiling
    multiplies by the worker's retry count; no cross-attempt charge ledger is
    kept.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    version: Literal['coverage-iteration.v1'] = COVERAGE_ITERATION_VERSION
    max_rounds_per_goal: int = Field(default=2, ge=1, le=COVERAGE_ITERATION_MAX_ROUNDS)
    max_candidate_attempts: int | None = Field(
        default=None, ge=1, le=COVERAGE_ITERATION_MAX_CANDIDATE_ATTEMPTS
    )
    coverage_threshold: float = Field(default=1.0, ge=0, le=1)


class QuestionSimilarityPolicy(BaseModel):
    """Optional deterministic similarity policy for question deduplication.

    The default method reproduces the historical conservative character-bigram
    and sequence comparison. ``threshold`` is compared after the existing
    numeric-expression, character-containment, and length-ratio guards. Extra
    methods are registered explicitly in process; no model or embedding call is
    implied by selecting a method.
    """

    model_config = ConfigDict(extra='forbid', frozen=True)

    version: Literal['question-similarity.v1'] = QUESTION_SIMILARITY_VERSION
    method: str = Field(default=QUESTION_SIMILARITY_METHOD, min_length=1, max_length=100)
    threshold: float = Field(default=QUESTION_DUPLICATE_THRESHOLD, ge=0.5, le=1.0)

    @field_validator('method')
    @classmethod
    def require_registered_method(cls, value: str) -> str:
        if value not in _QUESTION_SIMILARITY_SCORERS:
            raise ValueError('question similarity method is not registered')
        return value


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    scenario_id: UUID
    scenario_snapshot_version: int = Field(ge=1)
    question_count: int = Field(default=1, ge=1, le=50)
    coverage_goals: list[str] = Field(default_factory=list, max_length=MAX_COVERAGE_GOALS)
    coverage_iteration: CoverageIterationPolicy | None = None
    question_similarity: QuestionSimilarityPolicy | None = None
    think_template_ref: GenerationTemplateReference | None = None
    think_template: str | None = Field(default=None, max_length=10_000)
    think_template_version: str | None = Field(default=None, max_length=100)
    answer_template_ref: GenerationTemplateReference | None = None
    answer_template: str | None = Field(default=None, max_length=10_000)
    answer_template_version: str | None = Field(default=None, max_length=100)
    instruction: str = Field(default='', max_length=5_000)
    include_think: bool = True
    output_mode: Literal['single_turn', 'multi_turn'] = 'single_turn'
    multi_turn_assistant_turns: int = Field(
        default=MULTI_TURN_DEFAULT_ASSISTANT_TURNS,
        ge=1,
        le=MULTI_TURN_MAX_ASSISTANT_TURNS,
    )
    clarification_enabled: bool = False
    clarification_triggers: list[ClarificationTrigger] = Field(
        default_factory=list, max_length=MAX_CLARIFICATION_TRIGGERS
    )
    multi_turn_steps: list[MultiTurnStep] = Field(
        default_factory=list, max_length=MAX_CONVERSATION_STEPS
    )
    multi_turn_tools: list[MultiTurnTool] = Field(
        default_factory=list, max_length=MAX_CONVERSATION_TOOLS
    )
    decision_chain_id: str | None = Field(default=None, max_length=200)
    decision_chain_version: int | None = Field(default=None, ge=1)
    scenario_chain_pair_id: str | None = Field(default=None, max_length=300)

    @field_validator('coverage_goals')
    @classmethod
    def normalize_coverage_goals(cls, value: list[str]) -> list[str]:
        goals = [goal.strip() for goal in value if goal.strip()]
        if len(goals) != len(set(goals)):
            raise ValueError('coverage goals must be unique')
        return goals

    @model_validator(mode='after')
    def validate_templates(self) -> GenerationRequest:
        if self.answer_template_ref is None:
            if self.answer_template is None:
                raise ValueError('answer_template is required when no template reference is used')
            if not self.answer_template.strip():
                raise ValueError('answer_template must not be blank')
            if self.answer_template_version is None:
                raise ValueError(
                    'answer_template_version is required when no template reference is used'
                )
            if not self.answer_template_version.strip():
                raise ValueError('answer_template_version must not be blank')
        elif (self.answer_template is None) != (self.answer_template_version is None):
            raise ValueError('answer template and version must be supplied together')
        elif self.answer_template is not None and (
            not self.answer_template.strip()
            or self.answer_template_version is None
            or not self.answer_template_version.strip()
        ):
            raise ValueError('answer template and version must not be blank')
        if self.output_mode == 'single_turn':
            if self.clarification_enabled or self.clarification_triggers:
                raise ValueError('clarification_enabled requires output_mode multi_turn')
            if self.multi_turn_assistant_turns != MULTI_TURN_DEFAULT_ASSISTANT_TURNS:
                raise ValueError(
                    'multi_turn_assistant_turns only applies when output_mode is multi_turn'
                )
        if self.include_think:
            if self.think_template_ref is None:
                if self.think_template is None:
                    raise ValueError('think_template is required when include_think is enabled')
                if not self.think_template.strip():
                    raise ValueError('think_template must not be blank')
                if self.think_template_version is None:
                    raise ValueError(
                        'think_template_version is required when include_think is enabled'
                    )
                if not self.think_template_version.strip():
                    raise ValueError('think_template_version must not be blank')
            elif (self.think_template is None) != (self.think_template_version is None):
                raise ValueError('think template and version must be supplied together')
            elif self.think_template is not None and (
                not self.think_template.strip()
                or self.think_template_version is None
                or not self.think_template_version.strip()
            ):
                raise ValueError('think template and version must not be blank')
        else:
            if self.think_template_ref is not None:
                raise ValueError('think_template_ref requires include_think enabled')
            if (self.think_template is None) != (self.think_template_version is None):
                raise ValueError('think template and version must be supplied together')
            if self.think_template is not None and not self.think_template.strip():
                raise ValueError('think_template must not be blank')
            if self.think_template_version is not None and not self.think_template_version.strip():
                raise ValueError('think_template_version must not be blank')
        return self

    @model_validator(mode='after')
    def validate_multi_turn_plan(self) -> GenerationRequest:
        if self.output_mode == 'single_turn':
            if self.multi_turn_steps or self.multi_turn_tools:
                raise ValueError(
                    'multi_turn_steps and multi_turn_tools require output_mode multi_turn'
                )
            if (
                self.decision_chain_id is not None
                or self.decision_chain_version is not None
                or self.scenario_chain_pair_id is not None
            ):
                raise ValueError(
                    'decision_chain_id, decision_chain_version, and scenario_chain_pair_id '
                    'require output_mode multi_turn'
                )
            return self

        if (self.decision_chain_id is None) != (self.decision_chain_version is None):
            raise ValueError('decision_chain_id and decision_chain_version must be paired')
        if self.decision_chain_id is not None and not self.decision_chain_id.strip():
            raise ValueError('decision_chain_id must not be blank')
        if self.scenario_chain_pair_id is not None and not self.scenario_chain_pair_id.strip():
            raise ValueError('scenario_chain_pair_id must not be blank')

        trigger_ids = [trigger.trigger_id for trigger in self.clarification_triggers]
        if len(set(trigger_ids)) != len(trigger_ids):
            raise ValueError('clarification_triggers trigger_id values must be unique')
        if self.clarification_triggers and not self.clarification_enabled:
            raise ValueError('clarification_triggers require clarification_enabled')
        tool_names = [tool.name for tool in self.multi_turn_tools]
        if len(set(tool_names)) != len(tool_names):
            raise ValueError('multi_turn_tools names must be unique')
        tools_by_name = {tool.name: tool for tool in self.multi_turn_tools}
        if not self.multi_turn_steps:
            if self.multi_turn_tools:
                raise ValueError('multi_turn_tools require configured multi_turn_steps')
            estimated_turns = (
                1 + 2 * len(self.clarification_triggers) + self.multi_turn_assistant_turns
            )
            if estimated_turns > MAX_CONVERSATION_TURNS:
                raise ValueError('clarification and assistant turns exceed the conversation bound')
            return self
        try:
            config_size = len(
                canonical_json_text(
                    {
                        'tools': [
                            tool.model_dump(
                                mode='json',
                                include={
                                    'name',
                                    'schema_version',
                                    'description',
                                    'parameters_schema',
                                    'response_schema',
                                },
                            )
                            for tool in self.multi_turn_tools
                        ],
                        'steps': [step.model_dump(mode='json') for step in self.multi_turn_steps],
                    },
                    context='multi-turn request configuration',
                ).encode('utf-8')
            )
        except ToolSchemaError as error:
            raise ValueError(str(error)) from error
        if config_size > MAX_MULTI_TURN_CONFIG_BYTES:
            raise ValueError(
                'multi_turn_steps and multi_turn_tools exceed the allowed configuration size of '
                f'{MAX_MULTI_TURN_CONFIG_BYTES} bytes'
            )

        step_ids = [step.step_id for step in self.multi_turn_steps]
        if len(set(step_ids)) != len(step_ids):
            raise ValueError('multi_turn_steps step_id values must be unique')
        system_steps = [
            step for step in self.multi_turn_steps if step.kind is MultiTurnStepKind.SYSTEM
        ]
        if len(system_steps) > 1 or (
            system_steps and self.multi_turn_steps[0].kind is not MultiTurnStepKind.SYSTEM
        ):
            raise ValueError('configured system step is only allowed once at the start')
        if self.multi_turn_steps[-1].kind is not MultiTurnStepKind.ASSISTANT:
            raise ValueError('configured multi_turn_steps must end with an assistant step')
        assistant_count = 0
        estimated_turns = 1 + 2 * len(self.clarification_triggers)
        for step in self.multi_turn_steps:
            if step.kind is MultiTurnStepKind.ASSISTANT:
                assistant_count += 1
                estimated_turns += 1
            elif step.kind is MultiTurnStepKind.SYSTEM:
                estimated_turns += 1
            else:
                tool = tools_by_name.get(step.tool_name or '')
                if tool is None:
                    raise ValueError(
                        f'tool_call step {step.step_id} references undeclared tool '
                        f'{step.tool_name!r}'
                    )
                if step.tool_arguments is not None:
                    try:
                        validate_tool_payload(
                            step.tool_arguments,
                            tool.parameters_schema,
                            context=f'step {step.step_id} tool_arguments',
                        )
                    except ToolSchemaError as error:
                        raise ValueError(str(error)) from error
                estimated_turns += 2
        if assistant_count < 1:
            raise ValueError('configured multi_turn_steps require at least one assistant step')
        if estimated_turns > MAX_CONVERSATION_TURNS:
            raise ValueError('configured multi_turn_steps exceed the conversation turn bound')
        if (
            self.multi_turn_assistant_turns != MULTI_TURN_DEFAULT_ASSISTANT_TURNS
            and self.multi_turn_assistant_turns != assistant_count
        ):
            raise ValueError(
                'multi_turn_assistant_turns must match the configured assistant step count'
            )
        return self


def validate_generation_request_limits(request: GenerationRequest) -> GenerationRequest:
    """Bound the API request without constraining stored-payload hydration."""

    validate_text_list(
        request.coverage_goals,
        field_name='coverage_goals',
        max_entries=MAX_COVERAGE_GOALS,
        max_entry_length=MAX_COVERAGE_GOAL_LENGTH,
        max_bytes=MAX_COVERAGE_GOALS_BYTES,
    )
    return request


BoundedGenerationRequest = Annotated[
    GenerationRequest, AfterValidator(validate_generation_request_limits)
]


def generation_request_identity_payload(request: GenerationRequest) -> dict[str, Any]:
    """Serialize the request exactly as the queue hashes it.

    The coverage iteration policy is optional, and an omitted policy keeps the
    historical one-pass request shape. Dropping the explicit ``null`` preserves
    the stored hash and idempotent replay of requests accepted before the field
    existed; a supplied policy is part of the request identity.
    """

    payload = request.model_dump(mode='json')
    if request.coverage_iteration is None:
        payload.pop('coverage_iteration', None)
    if request.question_similarity is None:
        payload.pop('question_similarity', None)
    # Default single-turn mode keeps the historical request shape and stored hash.
    if request.output_mode == 'single_turn':
        payload.pop('output_mode', None)
    if request.multi_turn_assistant_turns == MULTI_TURN_DEFAULT_ASSISTANT_TURNS:
        payload.pop('multi_turn_assistant_turns', None)
    if not request.clarification_enabled:
        payload.pop('clarification_enabled', None)
    if not request.clarification_triggers:
        payload.pop('clarification_triggers', None)
    if not request.multi_turn_steps:
        payload.pop('multi_turn_steps', None)
    if not request.multi_turn_tools:
        payload.pop('multi_turn_tools', None)
    if request.decision_chain_id is None:
        payload.pop('decision_chain_id', None)
    if request.decision_chain_version is None:
        payload.pop('decision_chain_version', None)
    if request.scenario_chain_pair_id is None:
        payload.pop('scenario_chain_pair_id', None)
    # Registered template references are optional; omitting unset keys keeps
    # historical inline-template request hashes unchanged.
    if request.think_template_ref is None:
        payload.pop('think_template_ref', None)
    if request.answer_template_ref is None:
        payload.pop('answer_template_ref', None)
    return payload


def generation_template_version_label(template_id: UUID, version: int) -> str:
    """Return the stable human-readable label stored for a pinned template version."""

    return f'{template_id}:v{version}'


def _resolve_published_generation_template(
    business_repository: BusinessRepository,
    reference: GenerationTemplateReference,
    *,
    expected_kind: GenerationTemplateKind,
    stage: str,
) -> GenerationTemplate:
    template = business_repository.get_generation_template(reference.template_id, reference.version)
    if template is None:
        raise ValueError(f'{stage} template reference was not found')
    if template.template_kind is not expected_kind:
        raise ValueError(
            f'{stage} template reference must reference a {expected_kind.value} template'
        )
    if template.status is not TemplateStatus.PUBLISHED or not template.enabled:
        raise ValueError(
            f'{stage} template reference must reference a published and enabled template'
        )
    return template


def resolve_generation_request_templates(
    business_repository: BusinessRepository, request: GenerationRequest
) -> GenerationRequest:
    """Resolve optional registry references into an immutable job snapshot.

    Registry templates stay separate from job snapshots: resolution copies the
    exact published version content and pin metadata into the request before it
    is hashed and queued. Later edits or disabling of the registry record cannot
    change the queued job or its generated records.
    """

    updates: dict[str, Any] = {}
    if request.answer_template_ref is not None:
        template = _resolve_published_generation_template(
            business_repository,
            request.answer_template_ref,
            expected_kind=GenerationTemplateKind.ANSWER,
            stage='answer',
        )
        label = generation_template_version_label(template.template_id, template.version)
        if request.answer_template is not None and request.answer_template != template.content:
            raise ValueError('answer template snapshot does not match referenced template version')
        if request.answer_template_version is not None and request.answer_template_version != label:
            raise ValueError('answer template version does not match referenced template version')
        updates['answer_template'] = template.content
        updates['answer_template_version'] = label
    if request.think_template_ref is not None:
        if not request.include_think:
            raise ValueError('think_template_ref requires include_think enabled')
        template = _resolve_published_generation_template(
            business_repository,
            request.think_template_ref,
            expected_kind=GenerationTemplateKind.THINK,
            stage='think',
        )
        label = generation_template_version_label(template.template_id, template.version)
        if request.think_template is not None and request.think_template != template.content:
            raise ValueError('think template snapshot does not match referenced template version')
        if request.think_template_version is not None and request.think_template_version != label:
            raise ValueError('think template version does not match referenced template version')
        updates['think_template'] = template.content
        updates['think_template_version'] = label
    if not updates:
        return request
    payload = request.model_dump(mode='json')
    payload.update(updates)
    return GenerationRequest.model_validate(payload)


class SampleReview(BaseModel):
    model_config = ConfigDict(extra='forbid')

    status: DatasetStatus
    chosen: str | None = None
    rejected: str | None = None
    reason: str | None = Field(default=None, max_length=2_000)

    @field_validator('chosen', 'rejected')
    @classmethod
    def validate_preference_length(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None and len(value) > MAX_SAMPLE_PREFERENCE_LENGTH:
            raise request_limit_error(
                f'{info.field_name} must be at most {MAX_SAMPLE_PREFERENCE_LENGTH} characters'
            )
        return value


class ScoringCandidateInput(BaseModel):
    model_config = ConfigDict(extra='forbid')

    completion_id: str = Field(min_length=1, max_length=200)
    answer: str = Field(min_length=1, max_length=50_000)
    think: str | None = Field(default=None, max_length=50_000)


class ScoreCandidatesRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    rubric: Rubric
    candidates: list[ScoringCandidateInput] = Field(min_length=2, max_length=20)

    @model_validator(mode='after')
    def require_unique_completion_ids(self) -> ScoreCandidatesRequest:
        identifiers = [candidate.completion_id for candidate in self.candidates]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError('completion_id values must be unique')
        return self

    @model_validator(mode='after')
    def validate_payload_limits(self) -> ScoreCandidatesRequest:
        if len(self.rubric.version) > MAX_RUBRIC_VERSION_LENGTH:
            raise request_limit_error(
                f'rubric.version must be at most {MAX_RUBRIC_VERSION_LENGTH} characters'
            )
        validate_json_value(
            self.rubric.model_dump(mode='json'),
            field_name='rubric',
            max_bytes=MAX_RUBRIC_JSON_BYTES,
            max_depth=MAX_RUBRIC_JSON_DEPTH,
            max_nodes=MAX_RUBRIC_JSON_NODES,
        )
        return self


class CoverageResult(BaseModel):
    goal: str
    matched: bool
    evidence_count: int
    generated_question_count: int
    duplicate_question_count: int
    unsupported_question_count: int
    supported_sample_count: int
    status: str
    candidate_coverage_unit_ids: list[str] = Field(default_factory=list)
    covered_coverage_unit_ids: list[str] = Field(default_factory=list)
    uncovered_coverage_unit_ids: list[str] = Field(default_factory=list)
    generation_rounds: int = 0
    candidate_attempt_count: int = 0
    coverage_threshold_met: bool = False


class CoverageUnit(BaseModel):
    unit_id: str
    unit_type: Literal['graph_edge']
    graph_scope: str
    source_id: str
    label: str
    evidence_source_ids: list[str] = Field(default_factory=list)
    evidence_ref_sha256: str


class RelationTypeCoverage(BaseModel):
    relation_type: str
    candidate_unit_ids: list[str] = Field(default_factory=list)
    covered_unit_ids: list[str] = Field(default_factory=list)
    uncovered_unit_ids: list[str] = Field(default_factory=list)
    candidate_unit_count: int = Field(default=0, ge=0)
    covered_unit_count: int = Field(default=0, ge=0)
    uncovered_unit_count: int = Field(default=0, ge=0)


class SourceCoverage(BaseModel):
    document_id: str
    candidate_unit_ids: list[str] = Field(default_factory=list)
    covered_unit_ids: list[str] = Field(default_factory=list)
    uncovered_unit_ids: list[str] = Field(default_factory=list)
    candidate_unit_count: int = Field(default=0, ge=0)
    covered_unit_count: int = Field(default=0, ge=0)
    uncovered_unit_count: int = Field(default=0, ge=0)


class QuestionDuplicateMatch(BaseModel):
    """One rejected duplicate candidate, identified by hashes rather than raw text."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    candidate_index: int = Field(ge=1)
    goal: str
    round: int = Field(ge=1)
    question_sha256: str = Field(min_length=64, max_length=64)
    matched_source: Literal['existing_sample', 'generated_question', 'empty_normalized_text']
    matched_reference: str | None = Field(default=None, max_length=300)
    matched_question_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    similarity: float = Field(ge=0, le=1)
    reason: Literal['exact_text', 'threshold_match', 'normalized_text_empty']


class QuestionFormatRejection(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    candidate_index: int = Field(ge=1)
    goal: str
    round: int = Field(ge=1)
    reason: Literal['non_text', 'blank']


class QuestionUnanswerableMarker(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    candidate_index: int = Field(ge=1)
    goal: str
    round: int = Field(ge=1)
    question_sha256: str = Field(min_length=64, max_length=64)
    reason: Literal['no_retrievable_supporting_evidence'] = 'no_retrievable_supporting_evidence'
    supporting_evidence_count: int = Field(default=0, ge=0)


class QuestionDuplicateReport(BaseModel):
    """Deterministic, content-free summary of question filtering and similarity."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    version: Literal['question-duplicate-report.v1'] = QUESTION_DUPLICATE_REPORT_VERSION
    similarity_version: Literal['question-similarity.v1'] = QUESTION_SIMILARITY_VERSION
    method: str = Field(min_length=1, max_length=100)
    threshold: float = Field(ge=0.5, le=1.0)
    inspected_candidate_count: int = Field(default=0, ge=0)
    admitted_question_count: int = Field(default=0, ge=0)
    truncated_question_count: int = Field(default=0, ge=0)
    duplicate_count: int = Field(default=0, ge=0)
    format_rejected_count: int = Field(default=0, ge=0)
    unanswerable_count: int = Field(default=0, ge=0)
    duplicate_matches: list[QuestionDuplicateMatch] = Field(default_factory=list)
    format_rejections: list[QuestionFormatRejection] = Field(default_factory=list)
    unanswerable_questions: list[QuestionUnanswerableMarker] = Field(default_factory=list)


_TerminationCategory = Literal[
    'budget', 'coverage', 'retry', 'manual_stop', 'quality', 'recovery', 'other'
]
_TERMINATION_CATEGORY_BY_REASON: dict[str, _TerminationCategory] = {
    'question_budget_exhausted': 'budget',
    'goal_question_budget_exhausted': 'budget',
    'candidate_attempt_budget_exhausted': 'budget',
    'retry_budget_exhausted': 'retry',
    'coverage_threshold_met': 'coverage',
    'coverage_goals_unresolved': 'coverage',
    'no_verified_graph_evidence': 'coverage',
    'no_usable_questions': 'quality',
    'no_supported_samples': 'quality',
    'evidence_or_quality_filters': 'quality',
    'model_returned_fewer_questions': 'quality',
    'manual_stop': 'manual_stop',
    'original_result_unavailable': 'recovery',
    'recovered_after_worker_interruption': 'recovery',
}


def _termination_category(stop_reason: str) -> _TerminationCategory:
    return _TERMINATION_CATEGORY_BY_REASON.get(stop_reason, 'other')


class GenerationTermination(BaseModel):
    """Structured stop record for budget, coverage, retry, manual, or failure stops."""

    model_config = ConfigDict(extra='forbid', frozen=True)

    version: Literal['generation-termination.v1'] = GENERATION_TERMINATION_VERSION
    category: _TerminationCategory
    reason: str = Field(min_length=1, max_length=100)
    question_budget: int = Field(default=0, ge=0)
    admitted_question_count: int = Field(default=0, ge=0)
    persisted_sample_count: int = Field(default=0, ge=0)
    duplicate_question_count: int = Field(default=0, ge=0)
    unsupported_question_count: int = Field(default=0, ge=0)
    question_generation_call_count: int = Field(default=0, ge=0)
    candidate_attempt_count: int = Field(default=0, ge=0)
    candidate_attempt_limit: int = Field(default=0, ge=0)
    max_rounds_per_goal: int = Field(default=1, ge=1)
    coverage_iteration_enabled: bool = False
    coverage_threshold: float | None = Field(default=None, ge=0, le=1)
    coverage_threshold_met: bool = False
    covered_coverage_unit_count: int = Field(default=0, ge=0)
    candidate_coverage_unit_count: int = Field(default=0, ge=0)
    uncovered_goal_count: int = Field(default=0, ge=0)
    manual_stop: bool = False
    stage: str | None = Field(default=None, max_length=100)
    progress: int | None = Field(default=None, ge=0, le=100)


def manual_stop_termination(
    *,
    question_budget: int = 0,
    admitted_question_count: int = 0,
    persisted_sample_count: int = 0,
    duplicate_question_count: int = 0,
    unsupported_question_count: int = 0,
    question_generation_call_count: int = 0,
    candidate_attempt_count: int = 0,
    candidate_attempt_limit: int = 0,
    max_rounds_per_goal: int = 1,
    coverage_iteration_enabled: bool = False,
    coverage_threshold: float | None = None,
    coverage_threshold_met: bool = False,
    covered_coverage_unit_count: int = 0,
    candidate_coverage_unit_count: int = 0,
    uncovered_goal_count: int = 0,
    stage: str | None = None,
    progress: int | None = None,
) -> GenerationTermination:
    """Build the termination record persisted when a generation job is stopped."""

    return GenerationTermination(
        category='manual_stop',
        reason='manual_stop',
        question_budget=question_budget,
        admitted_question_count=admitted_question_count,
        persisted_sample_count=persisted_sample_count,
        duplicate_question_count=duplicate_question_count,
        unsupported_question_count=unsupported_question_count,
        question_generation_call_count=question_generation_call_count,
        candidate_attempt_count=candidate_attempt_count,
        candidate_attempt_limit=candidate_attempt_limit,
        max_rounds_per_goal=max_rounds_per_goal,
        coverage_iteration_enabled=coverage_iteration_enabled,
        coverage_threshold=coverage_threshold,
        coverage_threshold_met=coverage_threshold_met,
        covered_coverage_unit_count=covered_coverage_unit_count,
        candidate_coverage_unit_count=candidate_coverage_unit_count,
        uncovered_goal_count=uncovered_goal_count,
        manual_stop=True,
        stage=stage,
        progress=progress,
    )


def manual_stop_termination_for_job_payload(
    payload: Mapping[str, Any],
    *,
    stage: str | None = None,
    progress: int | None = None,
) -> GenerationTermination:
    """Recover bounded request limits for a cancellation recorded outside the service."""

    request_payload = payload.get('request') if isinstance(payload, Mapping) else None
    request_payload = request_payload if isinstance(request_payload, Mapping) else {}
    raw_question_budget = request_payload.get('question_count')
    question_budget = (
        raw_question_budget
        if type(raw_question_budget) is int and 1 <= raw_question_budget <= 50
        else 0
    )
    raw_policy = request_payload.get('coverage_iteration')
    policy_payload = raw_policy if isinstance(raw_policy, Mapping) else None
    coverage_iteration_enabled = policy_payload is not None
    max_rounds_per_goal = 1
    coverage_threshold: float | None = None
    configured_attempts: int | None = None
    if policy_payload is not None:
        raw_rounds = policy_payload.get('max_rounds_per_goal')
        if type(raw_rounds) is int and 1 <= raw_rounds <= COVERAGE_ITERATION_MAX_ROUNDS:
            max_rounds_per_goal = raw_rounds
        else:
            max_rounds_per_goal = 2
        raw_threshold = policy_payload.get('coverage_threshold')
        if isinstance(raw_threshold, int | float) and not isinstance(raw_threshold, bool):
            normalized_threshold: float | None = float(raw_threshold)
        else:
            normalized_threshold = None
        if (
            normalized_threshold is not None
            and math.isfinite(normalized_threshold)
            and 0 <= normalized_threshold <= 1
        ):
            coverage_threshold = normalized_threshold
        else:
            coverage_threshold = 1.0
        raw_attempts = policy_payload.get('max_candidate_attempts')
        if (
            type(raw_attempts) is int
            and 1 <= raw_attempts <= COVERAGE_ITERATION_MAX_CANDIDATE_ATTEMPTS
        ):
            configured_attempts = raw_attempts
    derived_attempt_limit = question_budget * max_rounds_per_goal
    candidate_attempt_limit = (
        min(configured_attempts, derived_attempt_limit)
        if configured_attempts is not None
        else derived_attempt_limit
    )
    return manual_stop_termination(
        question_budget=question_budget,
        candidate_attempt_limit=candidate_attempt_limit,
        max_rounds_per_goal=max_rounds_per_goal,
        coverage_iteration_enabled=coverage_iteration_enabled,
        coverage_threshold=coverage_threshold,
        stage=stage,
        progress=progress,
    )


class GenerationResult(BaseModel):
    task_id: str
    sample_ids: list[str]
    status: TaskStatus
    question_count: int
    retrieved_evidence_count: int
    duplicate_question_count: int
    unsupported_question_count: int
    coverage_goals: list[str]
    coverage: list[CoverageResult]
    uncovered_goals: list[str]
    stop_reason: str
    coverage_note: str
    candidate_coverage_units: list[CoverageUnit] = Field(default_factory=list)
    covered_coverage_unit_ids: list[str] = Field(default_factory=list)
    uncovered_coverage_unit_ids: list[str] = Field(default_factory=list)
    relation_type_coverage: list[RelationTypeCoverage] = Field(default_factory=list)
    source_coverage: list[SourceCoverage] = Field(default_factory=list)
    coverage_scope: str = 'configured_goal_retrieval_results'
    coverage_exhaustive: Literal[False] = False
    coverage_iteration: CoverageIterationPolicy | None = None
    question_generation_call_count: int = 0
    candidate_attempt_count: int = 0
    candidate_attempt_limit: int = 0
    question_similarity: QuestionSimilarityPolicy | None = None
    duplicate_report: QuestionDuplicateReport | None = None
    termination: GenerationTermination | None = None


class StoredGenerationResultError(ValueError):
    """A persisted generation result failed fixed structural validation.

    Messages are authored fixed text: never include stored payload values,
    document text, provider responses, or paths in this error.
    """


def validate_stored_generation_result(
    stored_result: Any,
    *,
    task_id: str,
    sample_ids: list[str],
) -> dict[str, Any]:
    if not isinstance(stored_result, dict):
        raise StoredGenerationResultError('stored generation result is invalid')
    try:
        recovered = GenerationResult.model_validate(stored_result)
    except ValueError as error:
        raise StoredGenerationResultError('stored generation result is invalid') from error
    if recovered.task_id != task_id:
        raise StoredGenerationResultError('stored generation result task id does not match the job')
    if recovered.status != TaskStatus.REVIEW:
        raise StoredGenerationResultError('stored generation result status must be review')
    if recovered.stop_reason in SYNTHESIZED_GENERATION_RESULT_STOP_REASONS:
        raise StoredGenerationResultError('stored generation result is unavailable')
    if recovered.question_count != len(recovered.sample_ids):
        raise StoredGenerationResultError(
            'stored generation result question_count does not match sample_ids'
        )
    if not sample_ids or sorted(recovered.sample_ids) != sorted(sample_ids):
        raise StoredGenerationResultError(
            'stored generation result sample ids do not match persisted samples'
        )
    return recovered.model_dump(mode='json')


GENERATION_REQUEST_MISMATCH_ERROR = (
    'task already has generated samples for a different generation request; '
    'create a new task to generate different samples'
)
GENERATION_REQUEST_UNVERIFIABLE_ERROR = (
    'task already has generated samples whose generation request cannot be verified; '
    'create a new task to generate samples'
)
GENERATION_TASK_NOT_READY_ERROR = (
    'task is not in a generation-ready state; create a new task to generate samples'
)
LEGACY_GENERATION_RESULT_UNAVAILABLE_STOP_REASON = 'original_result_unavailable'
RECOVERED_GENERATION_RESULT_STOP_REASON = 'recovered_after_worker_interruption'
SYNTHESIZED_GENERATION_RESULT_STOP_REASONS = frozenset(
    {
        LEGACY_GENERATION_RESULT_UNAVAILABLE_STOP_REASON,
        RECOVERED_GENERATION_RESULT_STOP_REASON,
    }
)


def has_unverifiable_generation_stop_reason(result: dict[str, Any]) -> bool:
    """Reject malformed stop reasons and markers for results synthesized during recovery."""
    stop_reason = result.get('stop_reason')
    return (
        not isinstance(stop_reason, str)
        or stop_reason in SYNTHESIZED_GENERATION_RESULT_STOP_REASONS
    )


GENERATION_REQUEST_CONFLICT_ERRORS = frozenset(
    {
        GENERATION_REQUEST_MISMATCH_ERROR,
        GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    }
)


def is_generation_request_conflict_error(message: str | None) -> bool:
    return message in GENERATION_REQUEST_CONFLICT_ERRORS


_GENERATION_REQUEST_PAYLOAD_FIELDS = frozenset(
    {
        'task_id',
        'request',
        'graph_scope',
        'corpus_ids',
        'all_scopes',
        'generation_parameters',
        'actor',
        'model_id',
        'base_url',
    }
)
_GENERATION_REQUEST_PAYLOAD_FIELDS_WITH_PROVIDER = _GENERATION_REQUEST_PAYLOAD_FIELDS | {
    PROVIDER_CONFIG_FINGERPRINT_KEY
}
_GENERATION_REQUEST_FIELDS = frozenset(GenerationRequest.model_fields)
# Requests queued before the optional coverage iteration policy and multi-turn
# configuration existed omit those fields and validate with the historical defaults.
_LEGACY_GENERATION_REQUEST_FIELDS = _GENERATION_REQUEST_FIELDS - {
    'coverage_iteration',
    'question_similarity',
}
_OPTIONAL_GENERATION_REQUEST_FIELDS = frozenset(
    {
        'coverage_iteration',
        'question_similarity',
        'output_mode',
        'multi_turn_assistant_turns',
        'clarification_enabled',
        'clarification_triggers',
        'multi_turn_steps',
        'multi_turn_tools',
        'decision_chain_id',
        'decision_chain_version',
        'scenario_chain_pair_id',
        'think_template_ref',
        'answer_template_ref',
    }
)


def _valid_generation_request_field_set(payload: Mapping[str, Any]) -> bool:
    keys = frozenset(payload)
    return (
        keys <= _GENERATION_REQUEST_FIELDS
        and (_GENERATION_REQUEST_FIELDS - keys) <= _OPTIONAL_GENERATION_REQUEST_FIELDS
    )


_GENERATION_PARAMETER_FIELDS = frozenset(GenerationModelParameters.model_fields)
# A return regeneration job is a generation owner too, but it regenerates one
# frozen child instead of running a GenerationRequest. Its payload is the
# dedicated shape below so the same ownership verification can read it.
_RETURN_REGENERATION_PAYLOAD_FIELDS = frozenset(
    {
        'task_id',
        'return_id',
        'parent_sample_id',
        'graph_scope',
        'corpus_ids',
        'all_scopes',
        'actor',
        'model_id',
        'base_url',
    }
)
_RETURN_REGENERATION_PAYLOAD_FIELDS_WITH_PROVIDER = _RETURN_REGENERATION_PAYLOAD_FIELDS | {
    PROVIDER_CONFIG_FINGERPRINT_KEY
}
_GENERATION_SAMPLE_RECOVERY_STATUSES = frozenset(
    {
        TaskStatus.QUEUED,
        TaskStatus.QUESTION_GENERATION,
        TaskStatus.THINK_GENERATION,
        TaskStatus.ANSWER_GENERATION,
        TaskStatus.REVIEW,
        TaskStatus.COMPLETED,
    }
)


class GenerationRequestConflictError(ValueError):
    """A new generation request cannot reuse existing samples for a task."""


def _is_full_request_hash(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in '0123456789abcdef' for character in value)
    )


def _generation_job_identity_verifiable(job: Job) -> bool:
    if not _is_full_request_hash(job.request_hash):
        return False
    payload = job.payload
    if not isinstance(payload, dict):
        return False
    if 'return_id' in payload:
        return _return_regeneration_identity_verifiable(payload)
    request_payload = payload.get('request')
    if not isinstance(request_payload, dict):
        return False
    if not _valid_generation_request_field_set(request_payload):
        return False
    parameters = payload.get('generation_parameters')
    if not isinstance(parameters, dict):
        return False
    if frozenset(parameters) != _GENERATION_PARAMETER_FIELDS:
        return False
    keys = frozenset(payload)
    if 'actor_user_id' in keys:
        # The stable account id is execution authorization persisted beside the
        # request identity, never part of the hashed request. It is recognized
        # only in the non-empty string shape the account store issues; the
        # worker resolves the account separately before any work starts.
        actor_user_id = payload['actor_user_id']
        if not isinstance(actor_user_id, str) or not actor_user_id:
            return False
        keys = keys - {'actor_user_id'}
    if PROVIDER_CONFIG_FINGERPRINT_KEY in keys:
        if keys != _GENERATION_REQUEST_PAYLOAD_FIELDS_WITH_PROVIDER:
            return False
        for field in (
            'task_id',
            'graph_scope',
            'actor',
            'model_id',
            'base_url',
            PROVIDER_CONFIG_FINGERPRINT_KEY,
        ):
            if not isinstance(payload.get(field), str) or not payload[field]:
                return False
    else:
        if keys != _GENERATION_REQUEST_PAYLOAD_FIELDS:
            return False
        for field in ('task_id', 'graph_scope', 'actor', 'model_id'):
            if not isinstance(payload.get(field), str) or not payload[field]:
                return False
        base_url = payload.get('base_url')
        if base_url is not None and not isinstance(base_url, str):
            return False
        if not isinstance(payload.get('all_scopes'), bool):
            return False
        corpus_ids = payload.get('corpus_ids')
        if not isinstance(corpus_ids, list) or any(
            not isinstance(corpus_id, str) for corpus_id in corpus_ids
        ):
            return False
    try:
        GenerationRequest.model_validate(request_payload)
        GenerationModelParameters.model_validate(parameters)
    except ValueError:
        return False
    return True


def _return_regeneration_identity_verifiable(payload: dict[str, Any]) -> bool:
    """Validate the dedicated regeneration payload shape.

    The stable account id is execution authorization stored beside the request
    identity, exactly as for normal generation. Everything else is the bounded
    set the API writes, so a hand-edited payload cannot claim ownership.
    """

    keys = frozenset(payload)
    if 'actor_user_id' in keys:
        actor_user_id = payload['actor_user_id']
        if not isinstance(actor_user_id, str) or not actor_user_id:
            return False
        keys = keys - {'actor_user_id'}
    expected = (
        _RETURN_REGENERATION_PAYLOAD_FIELDS_WITH_PROVIDER
        if PROVIDER_CONFIG_FINGERPRINT_KEY in keys
        else _RETURN_REGENERATION_PAYLOAD_FIELDS
    )
    if keys != expected:
        return False
    for field in (
        'task_id',
        'return_id',
        'parent_sample_id',
        'graph_scope',
        'actor',
        'model_id',
        'base_url',
    ):
        value = payload.get(field)
        if not isinstance(value, str) or not value:
            return False
    if not isinstance(payload.get('all_scopes'), bool):
        return False
    corpus_ids = payload.get('corpus_ids')
    return isinstance(corpus_ids, list) and all(
        isinstance(corpus_id, str) for corpus_id in corpus_ids
    )


def validate_generation_job_identity(job: Job, *, task_id: str) -> None:
    if job.payload.get('task_id') != task_id or not _generation_job_identity_verifiable(job):
        raise GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR)


def validate_generation_result_owner(job: Job, *, task_id: str) -> None:
    if job.payload.get('task_id') != task_id or not _is_full_request_hash(job.request_hash):
        raise GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR)


def _generation_job_result_matches_samples(
    job: Job, *, task_id: str, sample_ids: list[str]
) -> bool:
    if job.payload.get('task_id') != task_id:
        return False
    result = job.result
    if not isinstance(result, dict):
        return False
    if has_unverifiable_generation_stop_reason(result):
        return False
    if result.get('task_id') != task_id:
        return False
    result_sample_ids = result.get('sample_ids')
    if not isinstance(result_sample_ids, list) or any(
        not isinstance(sample_id, str) for sample_id in result_sample_ids
    ):
        return False
    if not sample_ids or sorted(result_sample_ids) != sorted(sample_ids):
        return False
    try:
        validate_stored_generation_result(result, task_id=task_id, sample_ids=sample_ids)
    except ValueError:
        return False
    return True


def _matching_generation_request_jobs(
    jobs: list[Job],
    *,
    task_id: str,
    sample_ids: list[str],
    expected_request_hash: str,
) -> list[Job]:
    anchored = [
        job
        for job in jobs
        if _generation_job_result_matches_samples(job, task_id=task_id, sample_ids=sample_ids)
    ]
    if not anchored:
        raise GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR)
    if any(not _generation_job_identity_verifiable(job) for job in anchored):
        raise GenerationRequestConflictError(GENERATION_REQUEST_UNVERIFIABLE_ERROR)
    if any(job.request_hash != expected_request_hash for job in anchored):
        raise GenerationRequestConflictError(GENERATION_REQUEST_MISMATCH_ERROR)
    return anchored


def validate_generation_enqueue_request(
    *,
    business_repository: BusinessRepository,
    sample_repository: DatasetSampleRepository,
    queue: SQLiteJobQueue,
    task_id: str,
    expected_request_hash: str,
) -> None:
    """Validate task state and existing samples atomically inside queue enqueue."""
    try:
        task_uuid = UUID(task_id)
    except ValueError as error:
        raise GenerationRequestConflictError(GENERATION_TASK_NOT_READY_ERROR) from error
    task = business_repository.get_task(task_uuid)
    if task is None or task.status in {TaskStatus.FAILED, TaskStatus.CANCELLED}:
        raise GenerationRequestConflictError(GENERATION_TASK_NOT_READY_ERROR)
    existing_sample_ids = sample_repository.list_sample_ids(task_id=task_id)
    if not existing_sample_ids:
        if task.status is not TaskStatus.QUEUED:
            raise GenerationRequestConflictError(GENERATION_TASK_NOT_READY_ERROR)
        return
    if task.status not in _GENERATION_SAMPLE_RECOVERY_STATUSES:
        raise GenerationRequestConflictError(GENERATION_TASK_NOT_READY_ERROR)
    jobs = queue.list_generation_jobs(task_id)
    _matching_generation_request_jobs(
        jobs,
        task_id=task_id,
        sample_ids=existing_sample_ids,
        expected_request_hash=expected_request_hash,
    )


def resolve_existing_generation_request(
    *,
    queue: SQLiteJobQueue,
    job: Job,
    task_id: str,
    sample_ids: list[str],
) -> list[Job]:
    """Return jobs whose atomically persisted result owns the current samples."""
    validate_generation_job_identity(job, task_id=task_id)
    jobs = queue.list_generation_jobs(task_id)
    return _matching_generation_request_jobs(
        jobs,
        task_id=task_id,
        sample_ids=sample_ids,
        expected_request_hash=job.request_hash,
    )


def recover_existing_generation_result(
    matched_jobs: list[Job],
    *,
    task_id: str,
    sample_ids: list[str],
) -> dict[str, Any] | None:
    for candidate in matched_jobs:
        if candidate.result is not None:
            return validate_stored_generation_result(
                candidate.result,
                task_id=task_id,
                sample_ids=sample_ids,
            )
    return None


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    format: str = Field(pattern='^(alpaca|sharegpt|grpo|dpo|llamafactory_sft|llamafactory_dpo)$')
    task_id: str | None = None
    include_think: bool = True
    instruction: str | None = Field(default=None, max_length=5_000)
    # Opt-in derived output: the canonical LLaMA-Factory package is still built,
    # validated, and retained, while the response carries a trainer-only copy
    # without the non-training ``metadata_json`` column. Defaults to False so
    # the metadata-rich canonical artifact stays the default.
    trainer_only: bool = False
    sample_ids: list[str] = Field(default_factory=list, max_length=500)
    sample_id_start: str | None = None
    sample_id_end: str | None = None
    # Export is always approved-only. The explicit filter exists so callers can
    # select the effective review status, but any non-approved value is rejected
    # rather than widening the selection to draft, needs_review, or rejected rows.
    review_status: DatasetStatus | None = None
    scenario_id: UUID | None = None
    scenario_snapshot_version: int | None = Field(default=None, ge=1)
    coverage_units: list[str] = Field(default_factory=list, max_length=100)
    corpus_ids: list[str] = Field(default_factory=list, max_length=100)
    graph_scopes: list[str] = Field(default_factory=list, max_length=100)

    @field_validator('instruction')
    @classmethod
    def validate_instruction(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError('instruction must not be blank')
        return value

    @field_validator('review_status')
    @classmethod
    def validate_review_status(cls, value: DatasetStatus | None) -> DatasetStatus | None:
        if value is not None and value is not DatasetStatus.APPROVED:
            raise ValueError(
                'only approved samples can be exported; review_status must be approved'
            )
        return value

    @field_validator('sample_id_start', 'sample_id_end')
    @classmethod
    def normalize_sample_range_endpoint(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        if not normalized:
            raise ValueError(f'{info.field_name} must not be blank')
        return normalized

    @field_validator('sample_ids', 'coverage_units', 'corpus_ids', 'graph_scopes')
    @classmethod
    def normalize_filter_values(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value if item.strip()]
        if len(normalized) != len(set(normalized)):
            raise ValueError('export filter values must be unique')
        # Filter lists are sets of values. Canonical ordering makes the manifest
        # filters and the idempotent export identity independent of input order.
        return sorted(normalized)

    @model_validator(mode='after')
    def validate_filter_limits(self) -> ExportRequest:
        if self.task_id is not None and len(self.task_id) > MAX_EXPORT_TASK_ID_LENGTH:
            raise request_limit_error(
                f'task_id must be at most {MAX_EXPORT_TASK_ID_LENGTH} characters'
            )
        if self.instruction is not None and self.format not in {
            'alpaca',
            'llamafactory_sft',
        }:
            raise ValueError(
                'instruction is only supported for alpaca and llamafactory_sft exports'
            )
        if self.trainer_only and self.format not in LLAMAFACTORY_TRAINER_PROJECTION_FORMATS:
            raise ValueError(
                'trainer_only is only supported for llamafactory_sft and llamafactory_dpo exports'
            )
        max_entries = {
            'sample_ids': 500,
            'coverage_units': 100,
            'corpus_ids': 100,
            'graph_scopes': 100,
        }
        for field_name, entry_limit in max_entries.items():
            validate_text_list(
                getattr(self, field_name),
                field_name=field_name,
                max_entries=entry_limit,
                max_entry_length=MAX_EXPORT_FILTER_ENTRY_LENGTH,
                max_bytes=MAX_EXPORT_FILTER_BYTES,
            )
        for field_name in ('sample_id_start', 'sample_id_end'):
            value = getattr(self, field_name)
            if value is not None:
                validate_text_list(
                    [value],
                    field_name=field_name,
                    max_entries=1,
                    max_entry_length=MAX_EXPORT_FILTER_ENTRY_LENGTH,
                    max_bytes=MAX_EXPORT_FILTER_BYTES,
                )
        if (
            self.sample_id_start is not None
            and self.sample_id_end is not None
            and self.sample_id_start > self.sample_id_end
        ):
            raise ValueError('sample_id_start must not be greater than sample_id_end')
        return self


class OpenAICompatibleGenerator:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str | None,
        model_id: str,
        parameters: GenerationModelParameters | None = None,
    ) -> None:
        self.api_key = api_key
        self.endpoint = f'{(base_url or "https://api.openai.com/v1").rstrip("/")}/chat/completions'
        self.model_id = model_id
        self.parameters = parameters or GenerationModelParameters()

    async def __call__(self, prompt: str) -> str:
        async with httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0)) as client:
            response = await client.post(
                self.endpoint,
                headers={'Authorization': f'Bearer {self.api_key}'},
                json={
                    'model': self.model_id,
                    'messages': [{'role': 'user', 'content': prompt}],
                    **self.parameters.model_dump(mode='json'),
                },
            )
            response.raise_for_status()
            payload = response.json()
        return payload['choices'][0]['message']['content']


class DatasetSampleRepository:
    def __init__(self, business_repository: BusinessRepository) -> None:
        self.business_repository = business_repository
        self.connection = business_repository._connection

    def _validate_packages_for_insert(
        self,
        samples: list[DatasetSample],
        evidence_packages: list[EvidencePackageSnapshot] | None,
    ) -> list[EvidencePackageSnapshot]:
        """Validate sample/package bindings inside the caller's transaction.

        Legacy samples without package markers remain readable and insertable;
        any sample carrying a package reference must have a matching immutable
        snapshot whose canonical payload hash and generation inputs agree with
        the persisted task and scenario snapshot.
        """
        package_by_sample: dict[str, EvidencePackageSnapshot] = {}
        for snapshot in evidence_packages or []:
            if not isinstance(snapshot, EvidencePackageSnapshot):
                raise EvidencePackageError('evidence package snapshot is invalid')
            decoded = decode_evidence_package(
                snapshot.payload,
                expected_sha256=snapshot.sha256,
                schema_version=snapshot.package.schema_version,
            )
            if decoded.package != snapshot.package:
                raise EvidencePackageError('evidence package snapshot is invalid')
            sample_id = snapshot.package.sample_id
            if sample_id in package_by_sample:
                raise EvidencePackageError('evidence package snapshot is duplicated')
            package_by_sample[sample_id] = snapshot
        validated: list[EvidencePackageSnapshot] = []
        store = EvidencePackageStore(self.connection)
        for sample in samples:
            reference = read_evidence_package_reference(sample)
            snapshot = package_by_sample.get(sample.sample_id)
            if reference is None:
                if snapshot is not None:
                    raise EvidencePackageError('evidence package does not match its sample')
                if store.get_for_sample(sample.sample_id) is not None:
                    raise EvidencePackageError('sample evidence package is missing')
                continue
            if snapshot is None:
                raise EvidencePackageError(EVIDENCE_PACKAGE_MISSING)
            if (
                snapshot.package.package_id != reference.package_id
                or snapshot.sha256 != reference.sha256
                or snapshot.package.schema_version != reference.schema_version
            ):
                raise EvidencePackageError('sample evidence package reference is invalid')
            try:
                task_uuid = UUID(sample.task_id)
                scenario_uuid = UUID(sample.scenario_id)
                scenario_version = int(sample.scenario_version)
            except (TypeError, ValueError) as error:
                raise EvidencePackageError('sample evidence package binding is invalid') from error
            task = self.business_repository.get_task(task_uuid)
            scenario_snapshot = self.business_repository.get_snapshot(
                scenario_uuid, scenario_version
            )
            if task is None or scenario_snapshot is None:
                raise EvidencePackageError('sample evidence package binding is invalid')
            errors = validate_evidence_package_snapshot(
                snapshot,
                sample=sample,
                task=task,
                scenario_snapshot=scenario_snapshot,
            )
            if errors:
                raise EvidencePackageError(errors[0])
            validated.append(snapshot)
        extra_samples = set(package_by_sample).difference(sample.sample_id for sample in samples)
        if extra_samples:
            raise EvidencePackageError('evidence package does not match its sample')
        return validated

    def create_many(
        self,
        samples: list[DatasetSample],
        *,
        job_id: str | None = None,
        lease_token: str | None = None,
        result: GenerationResult | dict[str, Any] | None = None,
        before_persist: Callable[[], None] | None = None,
        evidence_packages: list[EvidencePackageSnapshot] | None = None,
    ) -> None:
        if (job_id is None) != (lease_token is None):
            raise ValueError('job_id and lease_token must be supplied together')
        if result is not None and (job_id is None or lease_token is None):
            raise ValueError('generation result requires job_id and lease_token')
        result_payload = (
            result.model_dump(mode='json') if isinstance(result, GenerationResult) else result
        )
        result_json: str | None = None
        if result_payload is not None:
            if not isinstance(result_payload, dict):
                raise ValueError('generation result must be a JSON object')
            try:
                result_json = json.dumps(
                    result_payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(',', ':'),
                    allow_nan=False,
                )
            except (TypeError, ValueError) as error:
                raise ValueError('generation result must contain valid JSON data') from error
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            now = utc_now().isoformat()
            if job_id is not None and lease_token is not None:
                row = self.connection.execute(
                    'SELECT job_type, payload, status, lease_token, lease_expires_at, '
                    'cancellation_requested FROM business_jobs WHERE job_id = ?',
                    (job_id,),
                ).fetchone()
                if row is not None and row['cancellation_requested']:
                    raise JobCancelledError('job cancellation requested')
                if (
                    row is None
                    or row['status'] != 'running'
                    or row['lease_token'] != lease_token
                    or row['lease_expires_at'] is None
                    or row['lease_expires_at'] <= now
                ):
                    raise LeaseLostError('job execution lease was lost before sample persistence')
                if row['job_type'] != 'dataset_generation':
                    raise ValueError('job is not a dataset generation job')
                try:
                    job_payload = json.loads(row['payload'])
                except (TypeError, ValueError) as error:
                    raise ValueError('job payload is invalid') from error
                job_task_id = job_payload.get('task_id') if isinstance(job_payload, dict) else None
                if not isinstance(job_task_id, str) or not job_task_id:
                    raise ValueError('job payload is missing task_id')
                if any(sample.task_id != job_task_id for sample in samples):
                    raise ValueError('samples task_id does not match the job task_id')
                if result_payload is not None:
                    if 'task_id' in result_payload and result_payload['task_id'] != job_task_id:
                        raise ValueError('generation result task_id does not match the job task_id')
                    if 'sample_ids' in result_payload:
                        result_sample_ids = result_payload['sample_ids']
                        if not isinstance(result_sample_ids, list) or any(
                            not isinstance(sample_id, str) for sample_id in result_sample_ids
                        ):
                            raise ValueError('generation result sample_ids must be text')
                        if sorted(result_sample_ids) != sorted(
                            sample.sample_id for sample in samples
                        ):
                            raise ValueError(
                                'generation result sample_ids do not match persisted samples'
                            )
            if before_persist is not None:
                before_persist()
            validated_packages = self._validate_packages_for_insert(
                samples, evidence_packages or []
            )
            package_store = EvidencePackageStore(self.connection)
            for snapshot in validated_packages:
                package_store.insert(snapshot, created_at=now)
            serialized_samples: list[tuple[DatasetSample, str]] = []
            for sample in samples:
                payload = sample.model_dump_json()
                if len(payload.encode('utf-8')) > MAX_STORED_SAMPLE_PAYLOAD_BYTES:
                    raise DatasetValidationError(
                        'dataset sample exceeds the allowed stored payload size of '
                        f'{MAX_STORED_SAMPLE_PAYLOAD_BYTES} bytes'
                    )
                serialized_samples.append((sample, payload))
            self.connection.executemany(
                'INSERT INTO dataset_samples VALUES (?, ?, ?, ?, ?, ?)',
                [
                    (
                        sample.sample_id,
                        sample.task_id,
                        sample.status.value,
                        payload,
                        now,
                        now,
                    )
                    for sample, payload in serialized_samples
                ],
            )
            if result_payload is not None:
                cursor = self.connection.execute(
                    'UPDATE business_jobs SET result = ?, stage = ?, updated_at = ? WHERE job_id = ?',
                    (result_json, 'review', now, job_id),
                )
                if cursor.rowcount != 1:
                    raise LeaseLostError('job execution lease was lost before sample persistence')
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def persist_regenerated_child(
        self,
        child: DatasetSample,
        *,
        return_id: str,
        job_id: str,
        lease_token: str,
        result: GenerationResult | dict[str, Any],
        before_persist: Callable[[], None],
        audit: Callable[[DatasetSample], None] | None = None,
        evidence_package: EvidencePackageSnapshot | None = None,
    ) -> DatasetSample:
        """Commit the one deterministic child of a return in a fenced transaction.

        The job lease and cancellation flag, the caller's manifest
        revalidation, the task transition, the child row, the return-child
        binding, the stored result and the audit all share one
        ``BEGIN IMMEDIATE`` transaction. An exact retry of the same
        deterministic child is a no-op; a different payload for the same
        return fails closed.
        """

        expected_child_id = child_sample_id_for_return(return_id)
        if child.sample_id != expected_child_id:
            raise ValueError(SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL)
        result_payload = (
            result.model_dump(mode='json') if isinstance(result, GenerationResult) else result
        )
        if not isinstance(result_payload, dict):
            raise ValueError('generation result must be a JSON object')
        try:
            result_json = json.dumps(
                result_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(',', ':'),
                allow_nan=False,
            )
        except (TypeError, ValueError) as error:
            raise ValueError('generation result must contain valid JSON data') from error
        self.connection.execute('BEGIN IMMEDIATE')
        try:
            now = utc_now().isoformat()
            job_row = self.connection.execute(
                'SELECT job_type, payload, status, lease_token, lease_expires_at, '
                'cancellation_requested FROM business_jobs WHERE job_id = ?',
                (job_id,),
            ).fetchone()
            if job_row is not None and job_row['cancellation_requested']:
                raise JobCancelledError('job cancellation requested')
            if (
                job_row is None
                or job_row['status'] != 'running'
                or job_row['lease_token'] != lease_token
                or job_row['lease_expires_at'] is None
                or job_row['lease_expires_at'] <= now
            ):
                raise LeaseLostError('job execution lease was lost before sample persistence')
            if job_row['job_type'] != 'dataset_generation':
                raise ValueError('job is not a dataset generation job')
            try:
                job_payload = json.loads(job_row['payload'])
            except (TypeError, ValueError) as error:
                raise ValueError('job payload is invalid') from error
            job_task_id = job_payload.get('task_id') if isinstance(job_payload, dict) else None
            if not isinstance(job_task_id, str) or not job_task_id:
                raise ValueError('job payload is missing task_id')
            if child.task_id != job_task_id:
                raise ValueError('samples task_id does not match the job task_id')
            before_persist()
            existing = self.connection.execute(
                'SELECT child_sample_id FROM dataset_sample_return_children WHERE return_id = ?',
                (return_id,),
            ).fetchone()
            validated_package: EvidencePackageSnapshot | None = None
            if evidence_package is not None:
                reference = read_evidence_package_reference(child)
                if (
                    reference is None
                    or evidence_package.package.package_id != reference.package_id
                    or evidence_package.sha256 != reference.sha256
                    or evidence_package.package.sample_id != child.sample_id
                    or evidence_package.package.task_id != child.task_id
                ):
                    raise ValueError(EVIDENCE_PACKAGE_MISSING)
                try:
                    decoded = decode_evidence_package(
                        evidence_package.payload,
                        expected_sha256=evidence_package.sha256,
                        schema_version=evidence_package.package.schema_version,
                    )
                except EvidencePackageError as error:
                    raise ValueError(str(error)) from error
                if decoded.package != evidence_package.package:
                    raise ValueError('sample evidence package is invalid')
                task = self.business_repository.get_task(UUID(child.task_id))
                scenario_snapshot = self.business_repository.get_snapshot(
                    UUID(child.scenario_id), int(child.scenario_version)
                )
                if task is None or scenario_snapshot is None:
                    raise ValueError('sample evidence package does not match its sample')
                errors = validate_evidence_package_snapshot(
                    evidence_package,
                    sample=child,
                    task=task,
                    scenario_snapshot=scenario_snapshot,
                )
                if errors:
                    raise ValueError(errors[0])
                validated_package = evidence_package
            elif read_evidence_package_reference(child) is not None:
                raise ValueError(EVIDENCE_PACKAGE_MISSING)
            if existing is not None:
                stored = self.connection.execute(
                    'SELECT payload FROM dataset_samples WHERE sample_id = ?',
                    (existing['child_sample_id'],),
                ).fetchone()
                if (
                    existing['child_sample_id'] != expected_child_id
                    or stored is None
                    or stored['payload'] != child.model_dump_json()
                ):
                    raise ValueError(SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL)
                if validated_package is not None:
                    stored_package = EvidencePackageStore(self.connection).get_for_sample(
                        expected_child_id
                    )
                    if (
                        stored_package is None
                        or stored_package.payload != validated_package.payload
                        or stored_package.sha256 != validated_package.sha256
                    ):
                        raise ValueError(SAMPLE_RETURN_REGENERATION_DIVERGENT_DETAIL)
                self.connection.commit()
                return DatasetSample.model_validate_json(stored['payload'])
            payload = child.model_dump_json()
            if len(payload.encode('utf-8')) > MAX_STORED_SAMPLE_PAYLOAD_BYTES:
                raise DatasetValidationError(
                    'dataset sample exceeds the allowed stored payload size of '
                    f'{MAX_STORED_SAMPLE_PAYLOAD_BYTES} bytes'
                )
            owned_statuses = (
                TaskStatus.QUEUED.value,
                TaskStatus.QUESTION_GENERATION.value,
                TaskStatus.THINK_GENERATION.value,
                TaskStatus.ANSWER_GENERATION.value,
            )
            placeholders = ','.join('?' for _ in owned_statuses)
            cursor = self.connection.execute(
                'UPDATE dataset_tasks SET status = ?, progress = 90, error = NULL, updated_at = ? '
                f'WHERE task_id = ? AND status IN ({placeholders})',
                (TaskStatus.REVIEW.value, now, child.task_id, *owned_statuses),
            )
            if cursor.rowcount != 1:
                raise ValueError('sample return regeneration task is not owned by this job')
            self.connection.execute(
                'INSERT INTO dataset_samples VALUES (?, ?, ?, ?, ?, ?)',
                (child.sample_id, child.task_id, child.status.value, payload, now, now),
            )
            if validated_package is not None:
                EvidencePackageStore(self.connection).insert(validated_package, created_at=now)
            self.connection.execute(
                'INSERT INTO dataset_sample_return_children '
                '(child_sample_id, return_id, created_at) VALUES (?, ?, ?)',
                (child.sample_id, return_id, now),
            )
            cursor = self.connection.execute(
                'UPDATE business_jobs SET result = ?, stage = ?, updated_at = ? WHERE job_id = ?',
                (result_json, 'review', now, job_id),
            )
            if cursor.rowcount != 1:
                raise LeaseLostError('job execution lease was lost before sample persistence')
            if audit is not None:
                audit(child)
            self.connection.commit()
            return child
        except BaseException:
            self.connection.rollback()
            raise

    def get(self, sample_id: str) -> DatasetSample | None:
        row = self.connection.execute(
            'SELECT payload FROM dataset_samples WHERE sample_id = ?', (sample_id,)
        ).fetchone()
        return DatasetSample.model_validate_json(row['payload']) if row else None

    def get_with_updated_at(self, sample_id: str) -> tuple[DatasetSample, str] | None:
        row = self.connection.execute(
            'SELECT payload, updated_at FROM dataset_samples WHERE sample_id = ?', (sample_id,)
        ).fetchone()
        if row is None:
            return None
        return DatasetSample.model_validate_json(row['payload']), row['updated_at']

    def get_with_revision(self, sample_id: str) -> tuple[DatasetSample, str, str] | None:
        """Return the sample with the strong revision of the exact stored row."""
        row = self.connection.execute(
            'SELECT payload, updated_at FROM dataset_samples WHERE sample_id = ?', (sample_id,)
        ).fetchone()
        if row is None:
            return None
        return (
            DatasetSample.model_validate_json(row['payload']),
            row['updated_at'],
            dataset_sample_revision(row['payload'], row['updated_at']),
        )

    def list_sample_ids(self, *, task_id: str) -> list[str]:
        if not isinstance(task_id, str) or not task_id:
            return []
        rows = self.connection.execute(
            'SELECT sample_id FROM dataset_samples WHERE task_id = ? ORDER BY sample_id',
            (task_id,),
        ).fetchall()
        return [row['sample_id'] for row in rows]

    def _filter_sql(
        self,
        *,
        task_id: str | None = None,
        status: DatasetStatus | None = None,
        sample_ids: list[str] | None = None,
        sample_id_start: str | None = None,
        sample_id_end: str | None = None,
        scenario_id: str | None = None,
        scenario_version: str | None = None,
        coverage_units: set[str] | None = None,
        graph_scopes: set[str] | None = None,
        allowed_graph_scopes: set[str] | None = None,
        allowed_corpus_ids: set[str] | None = None,
        search: str | None = None,
        filter_document_sources: bool = False,
        require_document_authorization: bool = False,
        require_graph_scope: bool = False,
        require_evidence: bool = False,
        require_document_group_match: bool = False,
        require_authorized_corrections: bool = False,
    ) -> tuple[str, list[Any]]:
        if sample_ids is not None and not sample_ids:
            return ' WHERE 0', []
        if coverage_units is not None and not coverage_units:
            return ' WHERE 0', []
        if graph_scopes is not None and not graph_scopes:
            return ' WHERE 0', []
        if allowed_graph_scopes is not None and not allowed_graph_scopes:
            return ' WHERE 0', []
        if (
            sample_id_start is not None
            and sample_id_end is not None
            and sample_id_start > sample_id_end
        ):
            return ' WHERE 0', []

        clauses: list[str] = []
        values: list[Any] = []
        if task_id is not None:
            clauses.append('task_id = ?')
            values.append(task_id)
        if status is not None:
            clauses.append('status = ?')
            values.append(status.value)
        if sample_ids is not None:
            clauses.append('sample_id IN (SELECT value FROM json_each(?))')
            values.append(json.dumps(sample_ids))
        if sample_id_start is not None:
            clauses.append('sample_id COLLATE BINARY >= ?')
            values.append(sample_id_start)
        if sample_id_end is not None:
            clauses.append('sample_id COLLATE BINARY <= ?')
            values.append(sample_id_end)

        json_conditions: list[str] = []
        json_values: list[Any] = []
        if require_graph_scope:
            json_conditions.append("json_type(payload, '$.metadata.graph_scope') = 'text'")
        if graph_scopes is not None:
            json_conditions.append("json_type(payload, '$.metadata.graph_scope') = 'text'")
            json_conditions.append(
                "json_extract(payload, '$.metadata.graph_scope') IN "
                '(SELECT value FROM json_each(?))'
            )
            json_values.append(json.dumps(sorted(graph_scopes)))
        if allowed_graph_scopes is not None:
            json_conditions.append("json_type(payload, '$.metadata.graph_scope') = 'text'")
            json_conditions.append(
                "json_extract(payload, '$.metadata.graph_scope') IN "
                '(SELECT value FROM json_each(?))'
            )
            json_values.append(json.dumps(sorted(allowed_graph_scopes)))
        if require_evidence:
            json_conditions.append(
                "CASE WHEN json_type(payload, '$.evidence') = 'array' "
                "THEN json_array_length(payload, '$.evidence') > 0 ELSE 0 END = 1"
            )
        if scenario_id is not None:
            json_conditions.append("json_type(payload, '$.scenario_id') = 'text'")
            json_conditions.append("json_extract(payload, '$.scenario_id') = ?")
            json_values.append(scenario_id)
        if scenario_version is not None:
            json_conditions.append("json_type(payload, '$.scenario_version') = 'text'")
            json_conditions.append("json_extract(payload, '$.scenario_version') = ?")
            json_values.append(scenario_version)
        if coverage_units is not None:
            json_conditions.append(
                "CASE WHEN json_type(payload, '$.coverage_units') = 'array' "
                'THEN EXISTS ('
                "SELECT 1 FROM json_each(payload, '$.coverage_units') AS coverage_unit "
                "WHERE coverage_unit.type = 'text' AND coverage_unit.value IN "
                '(SELECT value FROM json_each(?))) ELSE 0 END = 1'
            )
            json_values.append(json.dumps(sorted(coverage_units)))
        if search:
            # Match the workspace search fields over the full authorized set so
            # pagination is not limited to whatever page happens to be loaded.
            searchable = (
                "CASE WHEN json_type(payload, '$.question') = 'text' "
                "THEN json_extract(payload, '$.question') END",
                'sample_id',
                "CASE WHEN json_type(payload, '$.task_id') = 'text' "
                "THEN json_extract(payload, '$.task_id') END",
                "CASE WHEN json_type(payload, '$.scenario_id') = 'text' "
                "THEN json_extract(payload, '$.scenario_id') END",
            )
            json_conditions.append(
                '('
                + ' OR '.join(
                    f"instr(lower(COALESCE({expression}, '')), lower(?)) > 0"
                    for expression in searchable
                )
                + ')'
            )
            json_values.extend([search] * len(searchable))
        documents_table_exists = (
            self.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'business_documents'"
            ).fetchone()
            is not None
        )
        scenario_condition = (
            "CASE WHEN evidence_item.type = 'object' THEN CASE WHEN "
            "json_type(evidence_item.value, '$.kind') = 'text' "
            "AND json_extract(evidence_item.value, '$.kind') = 'scenario_field' "
            'THEN 1 ELSE 0 END ELSE 0 END = 1'
        )
        if filter_document_sources and documents_table_exists:
            evidence_document_id = (
                "CASE WHEN evidence_item.type = 'object' "
                "THEN json_extract(evidence_item.value, '$.document_id') END"
            )
            evidence_document_id_is_text = (
                "CASE WHEN evidence_item.type = 'object' "
                "THEN json_type(evidence_item.value, '$.document_id') = 'text' "
                'ELSE 0 END = 1'
            )
            sample_graph_scope = (
                'CASE WHEN json_valid(sample_record.payload) THEN CASE WHEN '
                "json_type(sample_record.payload, '$.metadata.graph_scope') = 'text' "
                "THEN json_extract(sample_record.payload, '$.metadata.graph_scope') "
                'END END'
            )
            source_payload = 'source_document.payload'
            document_exists = (
                'EXISTS (SELECT 1 FROM business_documents AS source_document WHERE '
                + _valid_document_payload_sql(source_payload)
                + f' AND {evidence_document_id_is_text}'
                + f' AND source_document.document_id = {evidence_document_id}'
            )
            document_values: list[Any] = []
            if require_document_group_match:
                document_exists += (
                    ' AND '
                    + _document_payload_text_sql(source_payload, 'group_id')
                    + ' = '
                    + sample_graph_scope
                )
            if allowed_corpus_ids is not None:
                document_exists += (
                    ' AND '
                    + _document_payload_text_sql(source_payload, 'corpus_id')
                    + ' IN (SELECT value FROM json_each(?))'
                )
                document_values.append(json.dumps(sorted(allowed_corpus_ids)))
            document_exists += ')'
            json_conditions.append(
                'CASE WHEN json_valid(sample_record.payload) THEN '
                "CASE WHEN json_type(sample_record.payload, '$.evidence') = 'array' "
                "AND json_array_length(sample_record.payload, '$.evidence') > 0 "
                'THEN CASE WHEN NOT EXISTS ('
                "SELECT 1 FROM json_each(sample_record.payload, '$.evidence') "
                'AS evidence_item WHERE NOT ('
                + scenario_condition
                + ' OR '
                + document_exists
                + ')) THEN 1 ELSE 0 END ELSE 0 END ELSE 0 END = 1'
            )
            json_values.extend(document_values)
        elif require_document_authorization:
            # The shared document table is unavailable, so a direct document
            # reference cannot be authorized in SQL. Keep only evidence that
            # needs no document as an aggregate candidate; /samples/list still
            # authorizes every returned sample against the document store.
            json_conditions.append(
                'CASE WHEN json_valid(sample_record.payload) THEN '
                "CASE WHEN json_type(sample_record.payload, '$.evidence') = 'array' "
                "AND json_array_length(sample_record.payload, '$.evidence') > 0 "
                'THEN CASE WHEN NOT EXISTS ('
                "SELECT 1 FROM json_each(sample_record.payload, '$.evidence') "
                f'AS evidence_item WHERE NOT ({scenario_condition})) '
                'THEN 1 ELSE 0 END ELSE 0 END ELSE 0 END = 1'
            )
        if json_conditions:
            clauses.append(
                'CASE WHEN json_valid(payload) THEN CASE WHEN '
                + ' AND '.join(f'({condition})' for condition in json_conditions)
                + ' THEN 1 ELSE 0 END ELSE 0 END = 1'
            )
            values.extend(json_values)
        if require_authorized_corrections:
            condition, correction_values = self._authorized_corrections_condition(
                allowed_corpus_ids,
                documents_available=filter_document_sources and documents_table_exists,
            )
            clauses.append(condition)
            values.extend(correction_values)
        return (f' WHERE {" AND ".join(clauses)}' if clauses else ''), values

    def _authorized_corrections_condition(
        self,
        allowed_corpus_ids: set[str] | None,
        *,
        documents_available: bool,
    ) -> tuple[str, list[Any]]:
        """Match only samples whose correction dependencies are provably authorized.

        The predicate mirrors ``sample_correction_dependency_errors`` and the
        per-sample scope check: the pinned list must equal the document ids of the
        current (latest revision) endpoint corrections for the sample's graph edges,
        and every dependency document must exist in the sample graph scope, have
        completed ingestion, and (for a restricted caller) belong to an allowed
        corpus. Legacy samples without a pinned list are eligible only while the
        current corrections carry no document dependencies. When the shared
        document table is unavailable, any dependency is unprovable and excluded.
        """
        sample_graph_scope = (
            'CASE WHEN json_valid(sample_record.payload) THEN '
            "CASE WHEN json_type(sample_record.payload, '$.metadata.graph_scope') = 'text' "
            "THEN json_extract(sample_record.payload, '$.metadata.graph_scope') END END"
        )
        values: list[Any] = []
        # Evidence edge elements are untrusted JSON: every json_extract is
        # guarded by the element type so a scalar element cannot raise, and a
        # non-text source id cannot silently pass as an uncorrected legacy edge.
        edge_kind = (
            "CASE WHEN edge_item.type = 'object' THEN json_extract(edge_item.value, '$.kind') END"
        )
        edge_source_id = (
            "CASE WHEN edge_item.type = 'object' THEN "
            "CASE WHEN json_type(edge_item.value, '$.source_id') = 'text' "
            "THEN json_extract(edge_item.value, '$.source_id') END END"
        )
        # One row per distinct requested edge id, matching get_corrections.
        requested_edges = (
            'SELECT DISTINCT requested_edge.edge_uuid FROM ('
            f'SELECT {edge_source_id} AS edge_uuid '
            "FROM json_each(sample_record.payload, '$.evidence') AS edge_item "
            f"WHERE {edge_kind} = 'graph_edge') AS requested_edge "
            'WHERE requested_edge.edge_uuid IS NOT NULL'
        )
        latest_correction_join = (
            'JOIN graph_relation_endpoint_corrections AS correction '
            'ON correction.edge_uuid = requested_edge.edge_uuid '
            f'AND correction.graph_scope = {sample_graph_scope} '
            'AND correction.revision = ('
            'SELECT MAX(latest_correction.revision) '
            'FROM graph_relation_endpoint_corrections AS latest_correction '
            'WHERE latest_correction.graph_scope = correction.graph_scope '
            'AND latest_correction.edge_uuid = correction.edge_uuid)'
        )
        provenance_join = (
            'JOIN graph_relation_endpoint_provenance AS provenance '
            'ON provenance.graph_scope = correction.graph_scope '
            'AND provenance.edge_uuid = correction.edge_uuid '
            'AND provenance.revision = correction.revision'
        )
        guarded_provenance_ids = (
            'CASE WHEN json_valid(provenance.document_ids_json) THEN '
            "CASE WHEN json_type(provenance.document_ids_json) = 'array' "
            "THEN provenance.document_ids_json ELSE '[]' END ELSE '[]' END"
        )
        # Distinct document ids of the latest correction revision on each
        # distinct requested edge, exactly as get_corrections resolves them.
        current_documents = (
            'SELECT DISTINCT dependency.value AS value, dependency.type AS type '
            f'FROM ({requested_edges}) AS requested_edge '
            f'{latest_correction_join} {provenance_join} '
            f'JOIN json_each({guarded_provenance_ids}) AS dependency'
        )
        # get_corrections rejects an edge whose latest revision has no
        # provenance while an older revision has some.
        latest_provenance_missing = (
            'EXISTS ('
            f'SELECT 1 FROM ({requested_edges}) AS requested_edge '
            f'{latest_correction_join} '
            'WHERE NOT EXISTS ('
            'SELECT 1 FROM graph_relation_endpoint_provenance AS latest_provenance '
            'WHERE latest_provenance.graph_scope = correction.graph_scope '
            'AND latest_provenance.edge_uuid = correction.edge_uuid '
            'AND latest_provenance.revision = correction.revision) '
            'AND EXISTS ('
            'SELECT 1 FROM graph_relation_endpoint_provenance AS prior_provenance '
            'WHERE prior_provenance.graph_scope = correction.graph_scope '
            'AND prior_provenance.edge_uuid = correction.edge_uuid))'
        )
        malformed_edge = (
            'EXISTS ('
            "SELECT 1 FROM json_each(sample_record.payload, '$.evidence') AS edge_item "
            "WHERE CASE WHEN edge_item.type = 'object' THEN "
            "CASE WHEN json_type(edge_item.value, '$.kind') = 'text' "
            "AND json_extract(edge_item.value, '$.kind') = 'graph_edge' THEN "
            "CASE WHEN json_type(edge_item.value, '$.source_id') = 'text' "
            "AND json_extract(edge_item.value, '$.source_id') != '' "
            "AND json_extract(edge_item.value, '$.source_id') = "
            "trim(json_extract(edge_item.value, '$.source_id')) "
            "AND instr(json_extract(edge_item.value, '$.source_id'), ' ') = 0 "
            "AND length(json_extract(edge_item.value, '$.source_id')) <= 500 "
            'THEN 0 ELSE 1 END ELSE 0 END ELSE 0 END = 1)'
        )
        malformed_current = (
            'EXISTS ('
            f'SELECT 1 FROM ({requested_edges}) AS requested_edge '
            f'{latest_correction_join} {provenance_join} '
            'WHERE ('
            'CASE WHEN json_valid(provenance.document_ids_json) '
            "THEN json_type(provenance.document_ids_json) != 'array' "
            'ELSE 1 END = 1 '
            'OR (SELECT COUNT(*) FROM graph_relation_endpoint_provenance AS side '
            'WHERE side.graph_scope = correction.graph_scope '
            'AND side.edge_uuid = correction.edge_uuid '
            'AND side.revision = correction.revision) NOT IN (0, 2) '
            'OR (SELECT COUNT(DISTINCT side.side) '
            'FROM graph_relation_endpoint_provenance AS side '
            'WHERE side.graph_scope = correction.graph_scope '
            'AND side.edge_uuid = correction.edge_uuid '
            'AND side.revision = correction.revision) != ('
            'SELECT COUNT(*) FROM graph_relation_endpoint_provenance AS side '
            'WHERE side.graph_scope = correction.graph_scope '
            'AND side.edge_uuid = correction.edge_uuid '
            'AND side.revision = correction.revision)'
            '))'
            f' OR {latest_provenance_missing}'
            f' OR {malformed_edge}'
        )
        # Requested edge ids are distinct, so a repeated document id can only
        # come from duplicate entries inside one provenance row.
        duplicate_current = (
            'EXISTS ('
            f'SELECT 1 FROM ({requested_edges}) AS requested_edge '
            f'{latest_correction_join} {provenance_join} '
            f'JOIN json_each({guarded_provenance_ids}) AS provenance_item '
            'GROUP BY provenance.edge_uuid, provenance.revision, provenance.side, '
            'provenance_item.value HAVING COUNT(*) > 1)'
        )
        document_authorized = (
            'EXISTS (SELECT 1 FROM business_documents AS dependency_document '
            'WHERE dependency_document.document_id = {document_id}'
            + ' AND '
            + _valid_document_payload_sql('dependency_document.payload')
            + ' AND '
            + _document_payload_text_sql('dependency_document.payload', 'group_id')
            + f' = {sample_graph_scope}'
            + ' AND '
            + _document_payload_text_sql('dependency_document.payload', 'ingest_status')
            + " = 'completed'"
        )
        if documents_available:
            authorized_current = document_authorized.format(document_id='current_document.value')
            authorized_pinned = document_authorized.format(document_id='pinned.value')
            if allowed_corpus_ids is not None:
                corpus_clause = (
                    ' AND '
                    + _document_payload_text_sql('dependency_document.payload', 'corpus_id')
                    + ' IN (SELECT value FROM json_each(?))'
                )
                authorized_current += corpus_clause
                authorized_pinned += corpus_clause
                corpus_values = json.dumps(sorted(allowed_corpus_ids))
                values.extend((corpus_values, corpus_values))
            authorized_current += ')'
            authorized_pinned += ')'
        else:
            # Without the shared document table no dependency can be proven safe.
            authorized_current = '0'
            authorized_pinned = '0'
        pinned_array = (
            'CASE WHEN json_type(sample_record.payload, '
            "'$.metadata.correction_document_ids') = 'array' THEN "
            'json_extract(sample_record.payload, '
            "'$.metadata.correction_document_ids') ELSE '[]' END"
        )
        pinned_documents = f'SELECT pinned.value FROM json_each({pinned_array}) AS pinned'
        current_unauthorized = (
            'EXISTS (SELECT 1 FROM '
            f'({current_documents}) AS current_document '
            "WHERE current_document.type != 'text' "
            "OR current_document.value = '' "
            'OR current_document.value != trim(current_document.value) '
            "OR instr(current_document.value, ' ') > 0 "
            f'OR NOT ({authorized_current}))'
        )
        pinned_invalid = (
            'EXISTS (SELECT 1 FROM json_each('
            f'{pinned_array}) AS pinned_item '
            "WHERE pinned_item.type != 'text' OR pinned_item.value = '' "
            'OR pinned_item.value != trim(pinned_item.value) '
            "OR instr(pinned_item.value, ' ') > 0)"
            ' OR (SELECT COUNT(*) FROM json_each('
            f'{pinned_array}) AS pinned_item) != (SELECT COUNT(DISTINCT pinned_item.value) '
            f'FROM json_each({pinned_array}) AS pinned_item)'
            ' OR (json_type(sample_record.payload, '
            "'$.metadata.correction_document_ids') IS NOT NULL "
            'AND json_type(sample_record.payload, '
            "'$.metadata.correction_document_ids') != 'array')"
        )
        pinned_unauthorized = (
            f'EXISTS (SELECT 1 FROM ({pinned_documents}) AS pinned WHERE NOT ({authorized_pinned}))'
        )
        pinned_missing_current = (
            'EXISTS (SELECT 1 FROM '
            f'({pinned_documents}) AS pinned WHERE pinned.value NOT IN '
            f'(SELECT current_document.value FROM ({current_documents}) AS current_document))'
        )
        current_missing_pinned = (
            'EXISTS (SELECT 1 FROM '
            f'({current_documents}) AS current_document WHERE current_document.value NOT IN '
            f'(SELECT pinned.value FROM ({pinned_documents}) AS pinned))'
        )
        condition = (
            'CASE WHEN json_valid(sample_record.payload) THEN '
            "CASE WHEN json_type(sample_record.payload, '$.metadata.graph_scope') = 'text' THEN "
            'CASE WHEN json_type(sample_record.payload, '
            "'$.metadata.correction_document_ids') IS NULL THEN "
            f'CASE WHEN EXISTS ({current_documents}) OR {malformed_current} '
            'THEN 0 ELSE 1 END '
            f'ELSE CASE WHEN NOT ({pinned_invalid}) AND NOT ({pinned_unauthorized}) '
            f'AND NOT ({pinned_missing_current}) AND NOT ({current_missing_pinned}) '
            f'AND NOT ({current_unauthorized}) AND NOT ({malformed_current}) '
            f'AND NOT ({duplicate_current}) THEN 1 ELSE 0 END '
            'END ELSE 0 END '
            'ELSE 0 END = 1'
        )
        return condition, values

    def list(
        self,
        *,
        task_id: str | None = None,
        status: DatasetStatus | None = None,
        sample_ids: list[str] | None = None,
        sample_id_start: str | None = None,
        sample_id_end: str | None = None,
        scenario_id: str | None = None,
        scenario_version: str | None = None,
        coverage_units: set[str] | None = None,
        graph_scopes: set[str] | None = None,
        allowed_graph_scopes: set[str] | None = None,
        allowed_corpus_ids: set[str] | None = None,
        search: str | None = None,
        filter_document_sources: bool = False,
        require_document_authorization: bool = False,
        require_graph_scope: bool = False,
        require_evidence: bool = False,
        require_document_group_match: bool = False,
        require_authorized_corrections: bool = False,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[DatasetSample]:
        if limit is not None and limit < 1:
            raise ValueError('limit must be positive')
        if offset < 0:
            raise ValueError('offset must be non-negative')
        where, values = self._filter_sql(
            task_id=task_id,
            status=status,
            sample_ids=sample_ids,
            sample_id_start=sample_id_start,
            sample_id_end=sample_id_end,
            scenario_id=scenario_id,
            scenario_version=scenario_version,
            coverage_units=coverage_units,
            graph_scopes=graph_scopes,
            allowed_graph_scopes=allowed_graph_scopes,
            allowed_corpus_ids=allowed_corpus_ids,
            search=search,
            filter_document_sources=filter_document_sources,
            require_document_authorization=require_document_authorization,
            require_graph_scope=require_graph_scope,
            require_evidence=require_evidence,
            require_document_group_match=require_document_group_match,
            require_authorized_corrections=require_authorized_corrections,
        )
        query = (
            'SELECT payload FROM dataset_samples AS sample_record'
            f'{where} ORDER BY created_at, sample_id'
        )
        if limit is not None:
            query += ' LIMIT ? OFFSET ?'
            values.extend((limit, offset))
        elif offset:
            query += ' LIMIT -1 OFFSET ?'
            values.append(offset)
        rows = self.connection.execute(query, values).fetchall()
        return [DatasetSample.model_validate_json(row['payload']) for row in rows]

    def count(self, **filters: Any) -> int:
        """Return the total for the same candidates that list can fetch."""
        where, values = self._filter_sql(**filters)
        return int(
            self.connection.execute(
                f'SELECT COUNT(*) FROM dataset_samples AS sample_record{where}', values
            ).fetchone()[0]
        )

    def counts(
        self,
        *,
        task_id: str | None = None,
        status: DatasetStatus | None = None,
        allowed_graph_scopes: set[str] | None = None,
        allowed_corpus_ids: set[str] | None = None,
        search: str | None = None,
        filter_document_sources: bool = False,
        require_document_authorization: bool = False,
        require_graph_scope: bool = True,
        require_evidence: bool = True,
        require_document_group_match: bool = True,
        require_authorized_corrections: bool = True,
    ) -> list[Any]:
        """Aggregate visible sample counts by status and task without hydrating payloads."""
        where, values = self._filter_sql(
            task_id=task_id,
            status=status,
            allowed_graph_scopes=allowed_graph_scopes,
            allowed_corpus_ids=allowed_corpus_ids,
            search=search,
            filter_document_sources=filter_document_sources,
            require_document_authorization=require_document_authorization,
            require_graph_scope=require_graph_scope,
            require_evidence=require_evidence,
            require_document_group_match=require_document_group_match,
            require_authorized_corrections=require_authorized_corrections,
        )
        return self.connection.execute(
            'SELECT status, task_id, COUNT(*) AS sample_count '
            f'FROM dataset_samples AS sample_record{where} GROUP BY status, task_id',
            values,
        ).fetchall()

    def export_options(
        self,
        *,
        task_id: str | None = None,
        status: DatasetStatus | None = None,
        allowed_graph_scopes: set[str] | None = None,
        allowed_corpus_ids: set[str] | None = None,
        filter_document_sources: bool = False,
        require_document_authorization: bool = False,
        require_graph_scope: bool = True,
        require_evidence: bool = True,
        require_document_group_match: bool = True,
        require_authorized_corrections: bool = True,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Aggregate bounded export-filter options without hydrating sample payloads.

        Every distinct query shares the same SQL authorization predicates as
        :meth:`counts` and :meth:`list`, so hidden, malformed or out-of-scope
        rows can neither appear as options nor inflate the totals.
        """

        if limit < 1:
            raise ValueError('limit must be positive')
        filters = {
            'task_id': task_id,
            'status': status,
            'allowed_graph_scopes': allowed_graph_scopes,
            'allowed_corpus_ids': allowed_corpus_ids,
            'filter_document_sources': filter_document_sources,
            'require_document_authorization': require_document_authorization,
            'require_graph_scope': require_graph_scope,
            'require_evidence': require_evidence,
            'require_document_group_match': require_document_group_match,
            'require_authorized_corrections': require_authorized_corrections,
        }
        where, values = self._filter_sql(**filters)
        filtered = (
            f'SELECT sample_id, task_id, payload FROM dataset_samples AS sample_record{where}'
        )

        def run_distinct(
            select_sql: str,
            order_sql: str,
            where_sql: str = '',
        ) -> tuple[list[Any], int]:
            inner = f'SELECT DISTINCT {select_sql} FROM ({filtered}) AS filtered'
            filtered_inner = f'SELECT * FROM ({inner}) WHERE {where_sql}' if where_sql else inner
            rows = self.connection.execute(
                f'{filtered_inner} ORDER BY {order_sql} LIMIT ?', [*values, limit]
            ).fetchall()
            total_query = (
                f'SELECT COUNT(*) FROM ({inner}) WHERE {where_sql}'
                if where_sql
                else f'SELECT COUNT(*) FROM ({inner})'
            )
            total = int(self.connection.execute(total_query, values).fetchone()[0])
            return rows, total

        tasks_rows, tasks_total = run_distinct(
            'task_id AS value',
            'value',
            "value IS NOT NULL AND TRIM(value) != ''",
        )
        sample_rows, sample_total = run_distinct(
            'sample_id AS value',
            'value',
            "value IS NOT NULL AND TRIM(value) != ''",
        )
        graph_rows, graph_total = run_distinct(
            'CASE WHEN json_valid(filtered.payload) THEN '
            "CASE WHEN json_type(filtered.payload, '$.metadata.graph_scope') = 'text' "
            "THEN json_extract(filtered.payload, '$.metadata.graph_scope') END END AS value",
            'value',
            "value IS NOT NULL AND TRIM(value) != ''",
        )
        snapshot_rows, snapshot_total = run_distinct(
            'CASE WHEN json_valid(filtered.payload) THEN '
            "CASE WHEN json_type(filtered.payload, '$.scenario_id') = 'text' "
            "THEN json_extract(filtered.payload, '$.scenario_id') END END AS scenario_id, "
            'CASE WHEN json_valid(filtered.payload) THEN '
            "CASE WHEN json_type(filtered.payload, '$.scenario_version') = 'text' "
            "THEN json_extract(filtered.payload, '$.scenario_version') END END AS scenario_version",
            'scenario_id, scenario_version',
            "scenario_id IS NOT NULL AND TRIM(scenario_id) != '' "
            "AND scenario_version IS NOT NULL AND TRIM(scenario_version) != ''",
        )
        coverage_inner = (
            f'SELECT DISTINCT coverage_unit.value AS value '
            f'FROM ({filtered}) AS filtered, json_each('
            'CASE WHEN json_valid(filtered.payload) THEN '
            "CASE WHEN json_type(filtered.payload, '$.coverage_units') = 'array' "
            "THEN json_extract(filtered.payload, '$.coverage_units') ELSE '[]' END "
            "ELSE '[]' END"
            ') AS coverage_unit '
            "WHERE coverage_unit.type = 'text' AND TRIM(coverage_unit.value) != ''"
        )
        coverage_rows = self.connection.execute(
            f'SELECT value FROM ({coverage_inner}) ORDER BY value LIMIT ?',
            [*values, limit],
        ).fetchall()
        coverage_total = int(
            self.connection.execute(f'SELECT COUNT(*) FROM ({coverage_inner})', values).fetchone()[
                0
            ]
        )
        return {
            'approved_total': self.count(**filters),
            'tasks': [str(row['value']) for row in tasks_rows],
            'tasks_total': tasks_total,
            'sample_ids': [str(row['value']) for row in sample_rows],
            'sample_ids_total': sample_total,
            'scenario_snapshots': [
                {
                    'scenario_id': str(row['scenario_id']),
                    'scenario_version': str(row['scenario_version']),
                }
                for row in snapshot_rows
            ],
            'scenario_snapshots_total': snapshot_total,
            'coverage_units': [str(row['value']) for row in coverage_rows],
            'coverage_units_total': coverage_total,
            'graph_scopes': [str(row['value']) for row in graph_rows],
            'graph_scopes_total': graph_total,
        }

    def export_graph_scopes(
        self,
        *,
        task_id: str | None = None,
        status: DatasetStatus | None = None,
        allowed_graph_scopes: set[str] | None = None,
        allowed_corpus_ids: set[str] | None = None,
        filter_document_sources: bool = False,
        require_document_authorization: bool = False,
        require_graph_scope: bool = True,
        require_evidence: bool = True,
        require_document_group_match: bool = True,
        require_authorized_corrections: bool = True,
    ) -> list[str]:
        """Return every distinct authorized sample graph scope using SQL only.

        This intentionally has no LIMIT because callers need the exact distinct
        union across samples, documents and assigned scopes before applying the
        response limit. Only scope strings leave SQLite; sample payloads are
        never hydrated.
        """

        where, values = self._filter_sql(
            task_id=task_id,
            status=status,
            allowed_graph_scopes=allowed_graph_scopes,
            allowed_corpus_ids=allowed_corpus_ids,
            filter_document_sources=filter_document_sources,
            require_document_authorization=require_document_authorization,
            require_graph_scope=require_graph_scope,
            require_evidence=require_evidence,
            require_document_group_match=require_document_group_match,
            require_authorized_corrections=require_authorized_corrections,
        )
        filtered = f'SELECT payload FROM dataset_samples AS sample_record{where}'
        query = (
            'SELECT DISTINCT filtered_scope.value AS value FROM ('
            'SELECT CASE WHEN json_valid(filtered.payload) THEN '
            "CASE WHEN json_type(filtered.payload, '$.metadata.graph_scope') = 'text' "
            "THEN json_extract(filtered.payload, '$.metadata.graph_scope') END END AS value "
            f'FROM ({filtered}) AS filtered'
            ') AS filtered_scope '
            "WHERE filtered_scope.value IS NOT NULL AND TRIM(filtered_scope.value) != '' "
            'ORDER BY filtered_scope.value'
        )
        rows = self.connection.execute(query, values).fetchall()
        return [str(row['value']) for row in rows]

    def iter_list(
        self,
        *,
        batch_rows: int,
        batch_bytes: int,
        task_id: str | None = None,
        status: DatasetStatus | None = None,
        sample_ids: list[str] | None = None,
        sample_id_start: str | None = None,
        sample_id_end: str | None = None,
        scenario_id: str | None = None,
        scenario_version: str | None = None,
        coverage_units: set[str] | None = None,
        graph_scopes: set[str] | None = None,
        allowed_graph_scopes: set[str] | None = None,
        allowed_corpus_ids: set[str] | None = None,
        filter_document_sources: bool = False,
        require_graph_scope: bool = False,
        require_evidence: bool = False,
        require_document_group_match: bool = False,
    ) -> Iterator[tuple[DatasetSample, int]]:
        """Yield matching samples in stable order without OFFSET or aggregate copies.

        Rows are read through one ordered keyset ``(created_at, sample_id)``.
        Both columns are immutable for a sample, so approvals that change
        between pages can neither skip nor duplicate the remaining survivors,
        unlike OFFSET over fresh SELECTs. A page selects at most ``batch_rows``
        identities and lengths without returning ``payload``; each payload is
        then hydrated with its own statement bounded by the remaining
        ``batch_bytes`` budget, and every statement is closed before the caller
        processes a row. A page therefore never buffers more than
        ``batch_bytes`` stored payload bytes, and a stored payload larger than
        ``MAX_STORED_SAMPLE_PAYLOAD_BYTES`` is rejected before it is returned to
        Python or parsed. ``batch_bytes`` must be at least
        ``MAX_STORED_SAMPLE_PAYLOAD_BYTES`` so any accepted sample fits one
        empty batch. Yields ``(sample, stored payload bytes)``.
        """

        if batch_rows < 1:
            raise ValueError('batch_rows must be positive')
        if batch_bytes < MAX_STORED_SAMPLE_PAYLOAD_BYTES:
            raise ValueError('batch_bytes must be at least MAX_STORED_SAMPLE_PAYLOAD_BYTES')
        if sample_ids is not None and not sample_ids:
            return
        if coverage_units is not None and not coverage_units:
            return
        if graph_scopes is not None and not graph_scopes:
            return
        if allowed_graph_scopes is not None and not allowed_graph_scopes:
            return
        if (
            sample_id_start is not None
            and sample_id_end is not None
            and sample_id_start > sample_id_end
        ):
            return

        last_created_at: str | None = None
        last_sample_id: str | None = None
        exhausted = False
        while not exhausted:
            where, values = self._filter_sql(
                task_id=task_id,
                status=status,
                sample_ids=sample_ids,
                sample_id_start=sample_id_start,
                sample_id_end=sample_id_end,
                scenario_id=scenario_id,
                scenario_version=scenario_version,
                coverage_units=coverage_units,
                graph_scopes=graph_scopes,
                allowed_graph_scopes=allowed_graph_scopes,
                allowed_corpus_ids=allowed_corpus_ids,
                filter_document_sources=filter_document_sources,
                require_graph_scope=require_graph_scope,
                require_evidence=require_evidence,
                require_document_group_match=require_document_group_match,
            )
            parameters: list[Any] = list(values)
            if last_created_at is not None and last_sample_id is not None:
                keyset = '(created_at > ? OR (created_at = ? AND sample_id > ?))'
                where = f'{where} AND {keyset}' if where else f' WHERE {keyset}'
                parameters.extend((last_created_at, last_created_at, last_sample_id))
            cursor = self.connection.execute(
                'SELECT created_at, sample_id, '
                'LENGTH(CAST(payload AS BLOB)) AS payload_bytes '
                f'FROM dataset_samples AS sample_record{where} '
                'ORDER BY created_at, sample_id',
                parameters,
            )
            page: list[tuple[str, str]] = []
            page_bytes = 0
            try:
                while len(page) < batch_rows:
                    row = cursor.fetchone()
                    if row is None:
                        exhausted = True
                        break
                    payload_bytes = int(row['payload_bytes'])
                    if payload_bytes > MAX_STORED_SAMPLE_PAYLOAD_BYTES:
                        raise DatasetSamplePayloadTooLarge(
                            'stored dataset sample exceeds the supported payload size of '
                            f'{MAX_STORED_SAMPLE_PAYLOAD_BYTES} bytes'
                        )
                    if page and page_bytes + payload_bytes > batch_bytes:
                        # Leave this identity for the next page so the buffered
                        # bytes never exceed the documented batch budget.
                        break
                    page.append((row['created_at'], row['sample_id']))
                    page_bytes += payload_bytes
            finally:
                cursor.close()
            if not page:
                if exhausted:
                    return
                raise ValueError('batch_bytes cannot hold one stored sample')
            buffered_bytes = 0
            for created_at, sample_id in page:
                read_limit = min(batch_bytes - buffered_bytes, MAX_STORED_SAMPLE_PAYLOAD_BYTES)
                cursor = self.connection.execute(
                    'SELECT payload, LENGTH(CAST(payload AS BLOB)) AS payload_bytes '
                    'FROM dataset_samples WHERE sample_id = ? '
                    'AND LENGTH(CAST(payload AS BLOB)) <= ?',
                    (sample_id, read_limit),
                )
                try:
                    row = cursor.fetchone()
                finally:
                    cursor.close()
                if row is None:
                    current = self.connection.execute(
                        'SELECT LENGTH(CAST(payload AS BLOB)) AS payload_bytes '
                        'FROM dataset_samples WHERE sample_id = ?',
                        (sample_id,),
                    ).fetchone()
                    if current is None:
                        # The sample was removed after the page was read; the
                        # keyset moves past it so it is never selected twice.
                        last_created_at, last_sample_id = created_at, sample_id
                        continue
                    if int(current['payload_bytes']) > MAX_STORED_SAMPLE_PAYLOAD_BYTES:
                        raise DatasetSamplePayloadTooLarge(
                            'stored dataset sample exceeds the supported payload size of '
                            f'{MAX_STORED_SAMPLE_PAYLOAD_BYTES} bytes'
                        )
                    # The payload grew past this page's remaining budget;
                    # retry it on a new page even if the keyset read reached EOF.
                    exhausted = False
                    break
                payload = row['payload']
                payload_bytes = int(row['payload_bytes'])
                buffered_bytes += payload_bytes
                last_created_at, last_sample_id = created_at, sample_id
                try:
                    sample = DatasetSample.model_validate_json(payload)
                except ValidationError as error:
                    raise DatasetSamplePayloadTooLarge(
                        'stored dataset sample is invalid or exceeds the supported resource bounds'
                    ) from error
                yield sample, payload_bytes
            # A row that no longer fits the remaining budget stays unread for
            # the next page, which starts from the last accepted keyset entry.

    def _sample_was_returned(self, sample_id: str) -> bool:
        return (
            self.connection.execute(
                'SELECT 1 FROM dataset_sample_returns WHERE parent_sample_id = ? LIMIT 1',
                (sample_id,),
            ).fetchone()
            is not None
        )

    def update_review(
        self,
        sample: DatasetSample,
        *,
        expected_status: DatasetStatus | None = None,
        expected_updated_at: str | None = None,
        commit: bool = True,
    ) -> DatasetSample:
        # A returned parent is a frozen lineage anchor. Every writer that can
        # change a sample goes through this CAS, so the policy is enforced on
        # the same connection and transaction as the write, and it survives
        # concurrent writers on other SQLite connections.
        if self._sample_was_returned(sample.sample_id):
            raise DatasetSampleConflictError(SAMPLE_RETURN_ALREADY_RETURNED_DETAIL)
        conditions = [
            'sample_id = ?',
            # Re-check inside the write itself: the early read above and this
            # UPDATE are not one atomic step for direct callers on another
            # connection, so a return committed in between must still block.
            'NOT EXISTS (SELECT 1 FROM dataset_sample_returns WHERE parent_sample_id = ?)',
        ]
        payload = sample.model_dump_json()
        payload_bytes = len(payload.encode('utf-8'))
        if payload_bytes > MAX_STORED_SAMPLE_PAYLOAD_BYTES:
            # Legacy rows stored before the payload cap stay reviewable: a
            # status-only change rewrites the same oversized payload instead of
            # being rejected, while any other edit still has to fit the cap.
            existing = self.connection.execute(
                'SELECT payload FROM dataset_samples WHERE sample_id = ?',
                (sample.sample_id,),
            ).fetchone()
            existing_payload = existing['payload'] if existing is not None else ''
            status_only_legacy_update = False
            if len(existing_payload.encode('utf-8')) > MAX_STORED_SAMPLE_PAYLOAD_BYTES:
                try:
                    stored = DatasetSample.model_validate_json(existing_payload)
                except ValidationError:
                    stored = None
                status_only_legacy_update = stored is not None and sample.model_dump(
                    exclude={'status'}
                ) == stored.model_dump(exclude={'status'})
            if not status_only_legacy_update:
                raise DatasetValidationError(
                    'dataset sample exceeds the allowed stored payload size of '
                    f'{MAX_STORED_SAMPLE_PAYLOAD_BYTES} bytes'
                )
        values: list[str] = [
            sample.status.value,
            payload,
            utc_now().isoformat(),
            sample.sample_id,
            sample.sample_id,
        ]
        if expected_status is not None:
            conditions.append('status = ?')
            values.append(expected_status.value)
        if expected_updated_at is not None:
            conditions.append('updated_at = ?')
            values.append(expected_updated_at)
        cursor = self.connection.execute(
            'UPDATE dataset_samples SET status = ?, payload = ?, updated_at = ? '
            f'WHERE {" AND ".join(conditions)}',
            values,
        )
        if cursor.rowcount != 1:
            # Keep the return policy's error ahead of the generic stale copy so
            # a caller that raced a return sees the actionable reason.
            if self._sample_was_returned(sample.sample_id):
                raise DatasetSampleConflictError(SAMPLE_RETURN_ALREADY_RETURNED_DETAIL)
            if expected_status is not None or expected_updated_at is not None:
                raise DatasetSampleConflictError('dataset sample changed during review or scoring')
            raise KeyError('dataset sample not found')
        if commit:
            self.connection.commit()
        return sample

    def recover_interrupted_tasks(self, business_repository: BusinessRepository) -> int:
        active_statuses = {
            TaskStatus.QUESTION_GENERATION,
            TaskStatus.THINK_GENERATION,
            TaskStatus.ANSWER_GENERATION,
        }
        recovered = 0
        for task in business_repository.list_tasks():
            if task.status not in active_statuses:
                continue
            if self.list(task_id=str(task.task_id)):
                business_repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
            else:
                business_repository.update_task(
                    task.task_id,
                    TaskStatus.FAILED,
                    task.progress,
                    'Generation interrupted by service restart; create a new task to retry',
                )
            recovered += 1
        return recovered


class GenerationService:
    def __init__(
        self,
        *,
        business_repository: BusinessRepository,
        sample_repository: DatasetSampleRepository,
        graphiti: Any,
        document_store: Any,
        allowed_corpus_ids: set[str] | None,
        llm_call: LLMCall,
        model_id: str,
        generation_parameters: GenerationModelParameters | None = None,
        generator_version: str | None = None,
        check_cancelled: JobCheck | None = None,
        on_progress: JobProgress | None = None,
        on_termination: Callable[[dict[str, Any]], None] | None = None,
        defer_task_failure: bool = False,
        job_id: str | None = None,
        job_lease_token: str | None = None,
    ) -> None:
        self.business_repository = business_repository
        self.sample_repository = sample_repository
        self.graphiti = graphiti
        self.document_store = document_store
        self.allowed_corpus_ids = allowed_corpus_ids
        self.llm_call = llm_call
        self.model_id = model_id
        self.generation_parameters = generation_parameters or GenerationModelParameters()
        self.generator_version = generator_version
        self.check_cancelled = check_cancelled
        self.on_progress = on_progress
        self.on_termination = on_termination
        self.defer_task_failure = defer_task_failure
        self.job_id = job_id
        self.job_lease_token = job_lease_token
        self.last_termination: GenerationTermination | None = None
        self._current_stage: str | None = None
        self._current_progress: int | None = None
        self._accepted_relation_snapshots: dict[str, _AcceptedRelationSnapshot] = {}
        self._conflicting_relation_edges: set[str] = set()

    def _reset_relation_evidence_snapshots(self) -> None:
        self._accepted_relation_snapshots = {}
        self._conflicting_relation_edges = set()

    def _record_relation_evidence_snapshot(self, snapshot: _AcceptedRelationSnapshot) -> None:
        existing = self._accepted_relation_snapshots.get(snapshot.edge_uuid)
        if existing is None:
            self._accepted_relation_snapshots[snapshot.edge_uuid] = snapshot
        elif existing != snapshot:
            self._conflicting_relation_edges.add(snapshot.edge_uuid)

    def _relation_snapshot(self, graph_scope: str, edge_uuid: str) -> _AcceptedRelationSnapshot:
        if edge_uuid in self._conflicting_relation_edges:
            raise CorrectionConflict(
                f'relation {edge_uuid} corrections changed during evidence retrieval'
            )
        snapshot = self._accepted_relation_snapshots.get(edge_uuid)
        if snapshot is None or snapshot.graph_scope != graph_scope:
            raise CorrectionConflict(
                f'relation {edge_uuid} evidence was not validated for generation scope'
            )
        return snapshot

    def _sample_dependency_document_ids(
        self, graph_scope: str, evidence: list[EvidenceRef]
    ) -> tuple[str, ...]:
        document_ids: set[str] = set()
        for reference in evidence:
            if reference.kind != 'graph_edge':
                continue
            snapshot = self._relation_snapshot(graph_scope, reference.source_id)
            document_ids.update(snapshot.document_ids)
        return tuple(sorted(document_ids))

    def _sample_relation_snapshots(
        self, graph_scope: str, samples: list[DatasetSample]
    ) -> dict[str, _AcceptedRelationSnapshot]:
        snapshots: dict[str, _AcceptedRelationSnapshot] = {}
        for sample in samples:
            sample_document_ids: set[str] = set()
            for reference in sample.evidence:
                if reference.kind != 'graph_edge':
                    continue
                snapshot = self._relation_snapshot(graph_scope, reference.source_id)
                existing = snapshots.get(reference.source_id)
                if existing is not None and existing != snapshot:
                    raise CorrectionConflict(
                        f'relation {reference.source_id} evidence state was mixed in samples'
                    )
                snapshots[reference.source_id] = snapshot
                sample_document_ids.update(snapshot.document_ids)
            try:
                pinned = pinned_correction_document_ids(sample)
            except ValueError as error:
                raise CorrectionConflict('sample correction dependencies are invalid') from error
            expected_document_ids = tuple(sorted(sample_document_ids))
            if pinned != expected_document_ids and (pinned is not None or expected_document_ids):
                raise CorrectionConflict(
                    'sample correction dependencies do not match validated evidence'
                )
        return snapshots

    def _sample_persistence_guard(
        self, graph_scope: str, samples: list[DatasetSample]
    ) -> Callable[[], None]:
        expected_snapshots = self._sample_relation_snapshots(graph_scope, samples)

        def before_persist() -> None:
            if expected_snapshots:
                edge_ids = list(expected_snapshots)
                corrections = get_corrections(self.business_repository, graph_scope, edge_ids)
                reviews = self.business_repository.get_graph_relation_reviews(graph_scope, edge_ids)
                for edge_id, snapshot in expected_snapshots.items():
                    correction = corrections.get(edge_id)
                    current_revision = correction.revision if correction is not None else 0
                    if current_revision != snapshot.revision:
                        raise CorrectionConflict(
                            f'relation {edge_id} endpoint correction changed during generation'
                        )
                    if correction_document_ids(correction) != snapshot.document_ids:
                        raise CorrectionConflict(
                            f'relation {edge_id} correction dependencies changed during generation'
                        )
                    if not correction_dependencies_valid(
                        correction,
                        graph_scope=graph_scope,
                        document_store=self.document_store,
                        allowed_corpus_ids=self.allowed_corpus_ids,
                    ):
                        raise ValueError(
                            f'relation {edge_id} correction dependencies are no longer accessible'
                        )
                    if not _review_supports_fingerprint(
                        reviews.get(edge_id),
                        snapshot.review_fingerprint,
                        correction_revision=snapshot.revision,
                    ):
                        raise ValueError(
                            f'relation {edge_id} no longer has a current supporting review'
                        )
            if self.document_store is not None:
                references_by_document: dict[str, list[EvidenceRef]] = {}
                for sample in samples:
                    for reference in sample.evidence:
                        if reference.document_id is not None:
                            references_by_document.setdefault(reference.document_id, []).append(
                                reference
                            )
                validated_references: set[EvidenceRef] = set()
                for document_id in sorted(references_by_document):
                    document = self.document_store.get(document_id)
                    try:
                        if (
                            document is None
                            or getattr(document, 'group_id', None) != graph_scope
                            or getattr(document, 'ingest_status', None) != 'completed'
                            or not getattr(document, 'corpus_id', None)
                            or (
                                self.allowed_corpus_ids is not None
                                and document.corpus_id not in self.allowed_corpus_ids
                            )
                        ):
                            raise ValueError(
                                'sample source document is no longer valid for generation scope'
                            )
                        for reference in references_by_document[document_id]:
                            if (
                                reference.kind not in {'episode', 'document_chunk'}
                                or reference in validated_references
                            ):
                                continue
                            if not verified_stored_episode_reference_for_document(
                                reference,
                                document,
                                graph_scope=graph_scope,
                                allowed_corpus_ids=self.allowed_corpus_ids,
                                strict_locators=True,
                            ):
                                raise ValueError(
                                    'sample source evidence is no longer valid for generation scope'
                                )
                            validated_references.add(reference)
                    finally:
                        document = None
                for sample in samples:
                    source_references = {
                        reference.source_id: reference
                        for reference in sample.evidence
                        if reference.kind == 'episode' and reference in validated_references
                    }
                    for edge in sample.evidence:
                        if edge.kind != 'graph_edge' or edge.document_id is None:
                            continue
                        linked_sources = [
                            source_references.get(source_id)
                            for source_id in edge.episode_source_ids
                        ]
                        if (
                            not edge.episode_source_ids
                            or any(source is None for source in linked_sources)
                            or not any(
                                _graph_edge_matches_source(edge, source)
                                for source in linked_sources
                                if source is not None
                            )
                        ):
                            raise ValueError(
                                'sample source evidence is no longer valid for generation scope'
                            )

        return before_persist

    def _check_cancelled(self) -> None:
        if self.check_cancelled:
            self.check_cancelled()

    def _progress(self, stage: str, progress: int, detail: dict[str, Any] | None = None) -> None:
        self._current_stage = stage
        self._current_progress = progress
        if self.on_progress:
            self.on_progress(stage, progress, detail)

    def _mark_generation_failed(self, task_id: UUID, error: str) -> None:
        current = self.business_repository.get_task(task_id)
        progress = current.progress if current is not None else 10
        self.business_repository.update_task(task_id, TaskStatus.FAILED, progress, error)

    async def generate(self, task_id: str, request: GenerationRequest) -> GenerationResult:
        task = self.business_repository.get_task(UUID(task_id))
        if task is None:
            raise KeyError('dataset task not found')
        if request.answer_template is None or (
            request.include_think and request.think_template is None
        ):
            request = resolve_generation_request_templates(self.business_repository, request)
        answer_template = request.answer_template
        answer_template_version = request.answer_template_version
        if answer_template is None or answer_template_version is None:
            raise ValueError('answer_template and answer_template_version are required')
        snapshot, scope = self._validate_scope(task, request)
        if self.sample_repository.list(task_id=task_id):
            raise ValueError('task already has generated samples')

        goals = request.coverage_goals or ['scenario-relevant graph evidence']
        if request.question_count < len(goals):
            raise ValueError('question_count must be at least the number of coverage goals')
        effective_similarity_policy = request.question_similarity or QuestionSimilarityPolicy()
        existing_scope_entries = self._existing_scope_sample_questions(scope)
        question_deduplicator = _QuestionDeduplicator(
            [question for _, question in existing_scope_entries],
            existing_references=[
                ('existing_sample', sample_id) for sample_id, _ in existing_scope_entries
            ],
            policy=effective_similarity_policy,
        )
        goal_evidence: dict[str, list[EvidenceRef]] = {goal: [] for goal in goals}
        goal_units: dict[str, list[CoverageUnit]] = {goal: [] for goal in goals}
        candidate_units_by_id: dict[str, CoverageUnit] = {}
        covered_goals: list[str] = []
        goal_questions: dict[str, list[str]] = {}
        evidence_count = 0
        duplicate_counts = dict.fromkeys(goals, 0)
        supported_counts = dict.fromkeys(goals, 0)
        unsupported_counts = dict.fromkeys(goals, 0)
        covered_units_by_goal = {goal: set() for goal in goals}
        question_call_counts = dict.fromkeys(goals, 0)
        attempt_counts_by_goal = dict.fromkeys(goals, 0)
        candidate_attempt_count = 0
        attempt_limit = _candidate_attempt_limit(request)
        goal_stop_reasons: dict[str, set[str]] = {goal: set() for goal in goals}
        prepared: list[DatasetSample] = []
        prepared_packages: list[EvidencePackageSnapshot] = []
        report_inspected_candidate_count = 0
        report_truncated_question_count = 0
        candidate_index = 0
        duplicate_matches: list[QuestionDuplicateMatch] = []
        format_rejections: list[QuestionFormatRejection] = []
        unanswerable_questions: list[QuestionUnanswerableMarker] = []
        self.last_termination = None

        self.business_repository.update_task(task.task_id, TaskStatus.QUESTION_GENERATION, 10)
        try:
            self._reset_relation_evidence_snapshots()
            self._check_cancelled()
            self._progress('retrieving_coverage_evidence', 10)
            scenario_context = _scenario_context(snapshot)
            scenario_binding_errors = validate_scenario_binding(
                scenario_id=str(snapshot.scenario_id),
                scenario_version=str(snapshot.snapshot_version),
                scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
                scenario_context=scenario_context,
                snapshot_data=snapshot.data,
                scenario_evidence_version=SCENARIO_EVIDENCE_VERSION,
            )
            if scenario_binding_errors:
                raise ValueError(scenario_binding_errors[0])
            scenario_evidence = scenario_field_evidence(snapshot)
            goal_evidence = {
                goal: await self._retrieve(
                    scope,
                    f'{goal}\n{scenario_context}',
                    limit=max(4, min(12, request.question_count)),
                )
                for goal in goals
            }
            goal_units = {goal: _coverage_units(scope, goal_evidence[goal]) for goal in goals}
            candidate_units_by_id = {
                unit.unit_id: unit for goal in goals for unit in goal_units[goal]
            }
            covered_goals = [goal for goal in goals if goal_evidence[goal]]
            goal_stop_reasons = {goal: set() for goal in covered_goals}

            def record_goal_stop(goal: str, reason: str) -> None:
                goal_stop_reasons[goal].add(reason)

            def aggregate_iteration_stop() -> str | None:
                reasons = set().union(*goal_stop_reasons.values())
                return next(
                    (reason for reason in _ITERATION_STOP_PRECEDENCE if reason in reasons),
                    None,
                )

            def finalize_result(
                *,
                status: TaskStatus,
                sample_ids: list[str],
                stop_reason: str | None = None,
                retrieved_evidence_count: int = 0,
                failure: tuple[str, str] | None = None,
            ) -> GenerationResult:
                coverage = [
                    CoverageResult(
                        goal=goal,
                        matched=bool(goal_evidence[goal]),
                        evidence_count=len(goal_evidence[goal]),
                        generated_question_count=len(goal_questions.get(goal, [])),
                        duplicate_question_count=duplicate_counts[goal],
                        unsupported_question_count=unsupported_counts[goal],
                        supported_sample_count=supported_counts[goal],
                        candidate_coverage_unit_ids=[unit.unit_id for unit in goal_units[goal]],
                        covered_coverage_unit_ids=sorted(covered_units_by_goal[goal]),
                        uncovered_coverage_unit_ids=sorted(
                            {unit.unit_id for unit in goal_units[goal]}.difference(
                                covered_units_by_goal[goal]
                            )
                        ),
                        status=(
                            'no_evidence'
                            if not goal_evidence[goal]
                            else 'no_questions'
                            if not goal_questions.get(goal)
                            else 'no_supported_samples'
                            if not supported_counts[goal]
                            else 'covered'
                        ),
                        generation_rounds=question_call_counts[goal],
                        candidate_attempt_count=attempt_counts_by_goal[goal],
                        coverage_threshold_met=(
                            bool(goal_evidence[goal])
                            and request.coverage_iteration is not None
                            and _coverage_meets_threshold(
                                len(covered_units_by_goal[goal]),
                                len(goal_units[goal]),
                                request.coverage_iteration.coverage_threshold,
                            )
                        ),
                    )
                    for goal in goals
                ]
                uncovered_goals = [item.goal for item in coverage if item.status != 'covered']
                covered_unit_ids = sorted(
                    set().union(*covered_units_by_goal.values()) if covered_units_by_goal else set()
                )
                uncovered_unit_ids = sorted(set(candidate_units_by_id).difference(covered_unit_ids))
                relation_type_coverage, source_coverage = _coverage_dimension_inventories(
                    goals,
                    goal_evidence,
                    candidate_units_by_id,
                    set(covered_unit_ids),
                )
                candidate_units = [
                    candidate_units_by_id[unit_id] for unit_id in sorted(candidate_units_by_id)
                ]
                if failure is None:
                    if stop_reason is None:
                        iteration_stop = (
                            aggregate_iteration_stop()
                            if request.coverage_iteration is not None
                            else None
                        )
                        if any(item.status == 'no_evidence' for item in coverage):
                            stop_reason = 'coverage_goals_unresolved'
                        elif request.coverage_iteration is not None and all(
                            item.coverage_threshold_met for item in coverage if item.matched
                        ):
                            stop_reason = 'coverage_threshold_met'
                        elif request.coverage_iteration is not None and iteration_stop is not None:
                            stop_reason = iteration_stop
                        elif uncovered_goals:
                            stop_reason = 'coverage_goals_unresolved'
                        elif len(sample_ids) >= request.question_count:
                            stop_reason = 'question_budget_exhausted'
                        elif sum(unsupported_counts.values()) or sum(duplicate_counts.values()):
                            stop_reason = 'evidence_or_quality_filters'
                        else:
                            stop_reason = 'model_returned_fewer_questions'
                    iteration_note = (
                        'Bounded coverage iteration: '
                        f'{sum(question_call_counts.values())} question-generation calls, '
                        f'{candidate_attempt_count}/{attempt_limit} candidate attempts. '
                        if request.coverage_iteration is not None
                        else ''
                    )
                    coverage_note = (
                        'Coverage reports configured-goal retrieval, duplicate questions, and '
                        'questions without supporting evidence. Candidate relationship units are '
                        'limited to verified edges returned by configured-goal retrieval, and '
                        'covered units require edge evidence on a persisted sample. '
                        f'{iteration_note}'
                        'Relation-type and source inventories are derived only from these '
                        'candidate units (verified edge relation names and primary verified '
                        'document IDs), bounded by the configured-goal candidate set; units '
                        'without those identities are omitted, and neither inventory is '
                        'exhaustive. '
                        f'Relationship units: {len(covered_unit_ids)}/'
                        f'{len(candidate_units)} covered. '
                        f'Stop reason: {stop_reason}. '
                        f'Uncovered configured goals: '
                        f'{json.dumps(uncovered_goals, ensure_ascii=False)}. '
                        'This report does not enumerate all graph entities or relationships and '
                        'does not assert exhaustive graph coverage.'
                    )
                else:
                    if stop_reason is None:
                        raise ValueError('failure result requires a stop reason')
                    candidate_units = [
                        unit.model_copy(update={'label': ''}) for unit in candidate_units
                    ]
                    error, summary = failure
                    coverage_note = (
                        f'{error} {summary} '
                        f'Stop reason: {stop_reason}. '
                        'This report covers configured goals only and does not assert '
                        'exhaustive graph coverage. Relation-type and source inventories are '
                        'limited to configured-goal candidate units and are not exhaustive.'
                    )
                if stop_reason is None:
                    raise ValueError('generation result requires a stop reason')
                coverage_threshold_met = (
                    request.coverage_iteration is not None
                    and any(item.matched for item in coverage)
                    and all(item.coverage_threshold_met for item in coverage if item.matched)
                )
                admitted_question_count = sum(len(items) for items in goal_questions.values())
                duplicate_report = QuestionDuplicateReport(
                    version=QUESTION_DUPLICATE_REPORT_VERSION,
                    similarity_version=effective_similarity_policy.version,
                    method=effective_similarity_policy.method,
                    threshold=effective_similarity_policy.threshold,
                    inspected_candidate_count=report_inspected_candidate_count,
                    admitted_question_count=admitted_question_count,
                    truncated_question_count=report_truncated_question_count,
                    duplicate_count=sum(duplicate_counts.values()),
                    format_rejected_count=len(format_rejections),
                    unanswerable_count=len(unanswerable_questions),
                    duplicate_matches=list(duplicate_matches),
                    format_rejections=list(format_rejections),
                    unanswerable_questions=list(unanswerable_questions),
                )
                termination = GenerationTermination(
                    category=_termination_category(stop_reason),
                    reason=stop_reason,
                    question_budget=request.question_count,
                    admitted_question_count=admitted_question_count,
                    persisted_sample_count=len(sample_ids),
                    duplicate_question_count=sum(duplicate_counts.values()),
                    unsupported_question_count=sum(unsupported_counts.values()),
                    question_generation_call_count=sum(question_call_counts.values()),
                    candidate_attempt_count=candidate_attempt_count,
                    candidate_attempt_limit=attempt_limit,
                    max_rounds_per_goal=(
                        request.coverage_iteration.max_rounds_per_goal
                        if request.coverage_iteration is not None
                        else 1
                    ),
                    coverage_iteration_enabled=request.coverage_iteration is not None,
                    coverage_threshold=(
                        request.coverage_iteration.coverage_threshold
                        if request.coverage_iteration is not None
                        else None
                    ),
                    coverage_threshold_met=coverage_threshold_met,
                    covered_coverage_unit_count=len(covered_unit_ids),
                    candidate_coverage_unit_count=len(candidate_units_by_id),
                    uncovered_goal_count=len(uncovered_goals),
                    manual_stop=False,
                )
                return GenerationResult(
                    task_id=task_id,
                    sample_ids=sample_ids,
                    status=status,
                    question_count=len(sample_ids),
                    retrieved_evidence_count=retrieved_evidence_count,
                    duplicate_question_count=sum(duplicate_counts.values()),
                    unsupported_question_count=sum(unsupported_counts.values()),
                    coverage_goals=goals,
                    coverage=coverage,
                    uncovered_goals=uncovered_goals,
                    stop_reason=stop_reason,
                    coverage_note=coverage_note,
                    candidate_coverage_units=candidate_units,
                    covered_coverage_unit_ids=covered_unit_ids,
                    uncovered_coverage_unit_ids=uncovered_unit_ids,
                    relation_type_coverage=relation_type_coverage,
                    source_coverage=source_coverage,
                    coverage_scope='configured_goal_retrieval_results',
                    coverage_exhaustive=False,
                    coverage_iteration=request.coverage_iteration,
                    question_generation_call_count=sum(question_call_counts.values()),
                    candidate_attempt_count=candidate_attempt_count,
                    candidate_attempt_limit=attempt_limit,
                    question_similarity=request.question_similarity,
                    duplicate_report=duplicate_report,
                    termination=termination,
                )

            def failed_result(stop_reason: str, error: str, summary: str) -> GenerationResult:
                self._check_cancelled()
                diagnostic = diagnostic_for_failed_result(stop_reason, task_id=str(task.task_id))
                self._mark_generation_failed(task.task_id, diagnostic.public_message())
                return finalize_result(
                    status=TaskStatus.FAILED,
                    sample_ids=[],
                    stop_reason=stop_reason,
                    retrieved_evidence_count=evidence_count,
                    failure=(error, summary),
                )

            if not covered_goals:
                return failed_result(
                    stop_reason='no_verified_graph_evidence',
                    error='No verified graph evidence was retrieved for any coverage goal.',
                    summary='No questions were generated and no samples were stored.',
                )
            budgets = _allocate_question_budget(request.question_count, covered_goals)
            policy = request.coverage_iteration
            max_rounds = policy.max_rounds_per_goal if policy is not None else 1
            pending_questions: dict[str, list[_QueuedQuestion]] = {
                goal: [] for goal in covered_goals
            }

            def goal_threshold_met(goal: str) -> bool:
                return policy is not None and _coverage_meets_threshold(
                    len(covered_units_by_goal[goal]),
                    len(goal_units[goal]),
                    policy.coverage_threshold,
                )

            def uncovered_goal_evidence(
                goal: str,
            ) -> tuple[list[EvidenceRef], list[CoverageUnit]]:
                """Return verified refs and units not yet covered by admitted samples.

                Only uncovered relation units are targeted, but every target
                edge keeps all of its verified source episodes. Sample access,
                review, and export verify each edge against the episode
                references carried by the sample, so an edge without them is
                unusable even when its own relation reference is present.
                References keep the canonical goal-retrieval order, and
                unrelated references (covered edges and their episodes) are
                omitted.
                """

                units = [
                    unit
                    for unit in goal_units[goal]
                    if unit.unit_id not in covered_units_by_goal[goal]
                ]
                if not units:
                    return [], []
                uncovered_edge_ids = {unit.source_id for unit in units}
                linked_episode_ids = {
                    episode_id
                    for reference in goal_evidence[goal]
                    if reference.kind == 'graph_edge' and reference.source_id in uncovered_edge_ids
                    for episode_id in reference.episode_source_ids
                }
                references = [
                    reference
                    for reference in goal_evidence[goal]
                    if (
                        reference.kind == 'graph_edge' and reference.source_id in uncovered_edge_ids
                    )
                    or (reference.kind == 'episode' and reference.source_id in linked_episode_ids)
                ]
                return references, units

            async def fill_goal_questions(goal: str, *, attempt_cap: int | None = None) -> None:
                """Make one bounded provider call and queue its admitted candidates.

                The call asks for at most the goal's remaining admitted budget,
                the remaining question budget, and the remaining candidate
                attempt budget, so refills cannot exceed any of those bounds.

                With a configured policy, every raw entry inside that request
                bound is charged to the attempt budget before blank, invalid,
                duplicate, or later support filtering, and entries beyond the
                bound are neither charged nor remembered. Without a policy the
                historical parser, near-duplicate transitions, and admitted
                prefix memory are preserved.

                The percentage tracks goals with a completed first call. The
                worker counts completed provider calls so refills at the
                same percentage still advance the idle deadline.
                """

                nonlocal candidate_attempt_count, candidate_index
                nonlocal report_inspected_candidate_count, report_truncated_question_count
                self._check_cancelled()
                remaining_goal = budgets[goal] - supported_counts[goal]
                remaining_global = request.question_count - len(prepared)
                attempt_room = attempt_limit - candidate_attempt_count
                if attempt_cap is not None:
                    attempt_room = min(attempt_room, attempt_cap)
                if remaining_goal <= 0 or remaining_global <= 0 or attempt_room <= 0:
                    return
                ask = min(remaining_goal, remaining_global, attempt_room)
                refill = policy is not None and question_call_counts[goal] > 0
                if refill:
                    uncovered_references, uncovered_units = uncovered_goal_evidence(goal)
                    prompt_version = QUESTION_REFILL_PROMPT_VERSION
                    question_evidence = uncovered_references or goal_evidence[goal]
                    question_prompt = _question_refill_prompt(
                        scenario_context,
                        goal,
                        ask,
                        question_evidence,
                        uncovered_units,
                    )
                else:
                    prompt_version = QUESTION_PROMPT_VERSION
                    question_evidence = goal_evidence[goal]
                    question_prompt = _question_prompt(
                        scenario_context,
                        [goal],
                        ask,
                        question_evidence,
                    )
                response = await self.llm_call(question_prompt)
                self._check_cancelled()
                question_call_counts[goal] += 1
                round_number = question_call_counts[goal]
                if policy is not None:
                    inspected = _parse_question_entries(response)[:ask]
                    attempt_counts_by_goal[goal] += len(inspected)
                    candidate_attempt_count += len(inspected)
                    raw_entries = inspected
                    candidate_budget = ask
                else:
                    raw_entries = _parse_question_entries(response)
                    candidate_budget = budgets[goal]
                working_deduplicator = question_deduplicator._clone()
                unique_with_indices: list[tuple[str, int]] = []
                for entry in raw_entries:
                    candidate_index += 1
                    report_inspected_candidate_count += 1
                    if not isinstance(entry, str):
                        if policy is None:
                            raise ValueError('question-generation model questions must be text')
                        format_rejections.append(
                            QuestionFormatRejection(
                                candidate_index=candidate_index,
                                goal=goal,
                                round=round_number,
                                reason='non_text',
                            )
                        )
                        continue
                    question = entry.strip()
                    if not question:
                        format_rejections.append(
                            QuestionFormatRejection(
                                candidate_index=candidate_index,
                                goal=goal,
                                round=round_number,
                                reason='blank',
                            )
                        )
                        continue
                    match = working_deduplicator.find_duplicate(
                        question,
                        candidate_index=candidate_index,
                        goal=goal,
                        round_number=round_number,
                    )
                    if match is not None:
                        duplicate_counts[goal] += 1
                        duplicate_matches.append(match)
                        continue
                    working_deduplicator.remember(
                        [question], references=[f'candidate:{candidate_index}']
                    )
                    unique_with_indices.append((question, candidate_index))
                admitted_entries = unique_with_indices[:ask]
                report_truncated_question_count += len(unique_with_indices) - len(admitted_entries)
                admitted = [question for question, _ in admitted_entries]
                question_deduplicator.remember(
                    admitted,
                    references=[f'candidate:{index}' for _, index in admitted_entries],
                )
                if policy is None:
                    attempt_counts_by_goal[goal] += len(admitted)
                    candidate_attempt_count += len(admitted)
                queued = [
                    _QueuedQuestion(
                        question=question,
                        evidence=question_evidence,
                        prompt_version=prompt_version,
                        budget=candidate_budget,
                        candidate_index=index,
                        round=round_number,
                        question_sha256=_content_digest(question),
                    )
                    for question, index in admitted_entries
                ]
                if queued:
                    goal_questions[goal] = [
                        *goal_questions.get(goal, []),
                        *(item.question for item in queued),
                    ]
                    pending_questions[goal].extend(queued)
                completed_goals = sum(count > 0 for count in question_call_counts.values())
                self._progress(
                    'generating_questions',
                    min(
                        34,
                        10 + int(24 * completed_goals / max(1, len(covered_goals))),
                    ),
                    {
                        'completed_goals': completed_goals,
                        'total_goals': len(covered_goals),
                        'question_generation_calls': sum(question_call_counts.values()),
                    },
                )

            async def iter_goal_questions(goal: str) -> AsyncIterator[_QueuedQuestion]:
                """Drain queued candidates and refill coverage gaps within bounds.

                The first call for every goal is made before any sample is
                admitted, preserving the historical one-pass provider order.
                Later refills happen only for an opt-in policy, after the
                previous candidates were checked against answer evidence.
                """

                while True:
                    while pending_questions[goal]:
                        yield pending_questions[goal].pop(0)
                    if supported_counts[goal] >= budgets[goal]:
                        if policy is not None:
                            if not goal_threshold_met(goal) and any(
                                unit.unit_id not in covered_units_by_goal[goal]
                                for unit in goal_units[goal]
                            ):
                                record_goal_stop(goal, 'goal_question_budget_exhausted')
                            if len(prepared) >= request.question_count:
                                record_goal_stop(goal, 'question_budget_exhausted')
                        return
                    if len(prepared) >= request.question_count:
                        if policy is not None:
                            record_goal_stop(goal, 'question_budget_exhausted')
                        return
                    if goal_threshold_met(goal):
                        return
                    if question_call_counts[goal] >= max_rounds:
                        if policy is not None:
                            record_goal_stop(goal, 'retry_budget_exhausted')
                        return
                    if attempt_limit - candidate_attempt_count <= 0:
                        if policy is not None:
                            record_goal_stop(goal, 'candidate_attempt_budget_exhausted')
                        return
                    calls_before = question_call_counts[goal]
                    await fill_goal_questions(goal)
                    if question_call_counts[goal] == calls_before:
                        return

            # Spread the first attempts across matched goals instead of letting
            # the first goal consume a narrow global attempt bound. Allocation
            # is deterministic: when the bound is smaller than the goal count,
            # the leading goals receive one attempt each and the rest none.
            initial_attempt_shares = (
                _allocate_question_budget(attempt_limit, covered_goals)
                if policy is not None
                else None
            )
            for goal in covered_goals:
                self._check_cancelled()
                await fill_goal_questions(
                    goal,
                    attempt_cap=(
                        initial_attempt_shares[goal] if initial_attempt_shares is not None else None
                    ),
                )
            next_status = (
                TaskStatus.THINK_GENERATION
                if request.include_think
                else TaskStatus.ANSWER_GENERATION
            )
            if any(goal_questions.values()):
                self.business_repository.update_task(task.task_id, next_status, 35)

            stage_parameters = self.generation_parameters.model_dump(mode='json')
            think_template: str | None = None
            think_template_version: str | None = None
            think_prompt_version: str | None = None
            if request.include_think:
                think_template, think_template_version = _enabled_think_template_values(request)
                think_prompt_version = f'{think_template_version}.{_content_digest(think_template)}'
            answer_prompt_version = f'{answer_template_version}.{_content_digest(answer_template)}'
            generator_version = self.generator_version or (
                (
                    MULTI_TURN_STEP_ORCHESTRATION_VERSION
                    if request.multi_turn_steps
                    else MULTI_TURN_ORCHESTRATION_VERSION
                )
                if request.output_mode == 'multi_turn'
                else 'single-turn.v1'
            )
            for goal in covered_goals:
                async for queued_question in iter_goal_questions(goal):
                    self._check_cancelled()
                    question = queued_question.question
                    question_evidence = queued_question.evidence
                    answer_evidence = await self._retrieve(scope, question, limit=12)
                    if not answer_evidence:
                        unsupported_counts[goal] += 1
                        unanswerable_questions.append(
                            QuestionUnanswerableMarker(
                                candidate_index=queued_question.candidate_index,
                                goal=goal,
                                round=queued_question.round,
                                question_sha256=queued_question.question_sha256,
                                reason='no_retrievable_supporting_evidence',
                                supporting_evidence_count=0,
                            )
                        )
                        continue
                    evidence_count += len(answer_evidence)
                    graph_evidence = _merge_evidence_sources(question_evidence, answer_evidence)
                    conversation: DatasetConversation | None = None
                    dialogue: _MultiTurnDialogue | None = None
                    if request.output_mode == 'multi_turn':
                        self.business_repository.update_task(
                            task.task_id, TaskStatus.ANSWER_GENERATION, 65
                        )
                        dialogue = await self._generate_multi_turn_dialogue(
                            request=request,
                            scope=scope,
                            question=question,
                            question_evidence=question_evidence,
                            answer_evidence=answer_evidence,
                            scenario_context=scenario_context,
                            scenario_data=snapshot.data,
                            scenario_snapshot_id=(
                                f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
                            ),
                            scenario_evidence=scenario_evidence,
                            think_template=think_template,
                            think_prompt_version=think_prompt_version,
                            answer_prompt_version=answer_prompt_version,
                            stage_parameters=stage_parameters,
                        )
                        self._check_cancelled()
                        graph_evidence = dialogue.graph_evidence
                        evidence_count += dialogue.retrieved_evidence_count
                        think = dialogue.final_think
                        answer = dialogue.final_answer
                        conversation = DatasetConversation(
                            schema_version=CONVERSATION_SCHEMA_VERSION,
                            conversation_id=str(uuid4()),
                            mode=ConversationMode.MULTI_TURN,
                            scenario_id=str(snapshot.scenario_id),
                            scenario_version=str(snapshot.snapshot_version),
                            scenario_snapshot_id=(
                                f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
                            ),
                            graph_scope=scope,
                            include_think=request.include_think,
                            clarification_enabled=request.clarification_enabled,
                            decision_chain_id=request.decision_chain_id,
                            decision_chain_version=request.decision_chain_version,
                            scenario_chain_pair_id=request.scenario_chain_pair_id,
                            tools=[
                                ConversationToolDefinition(
                                    name=tool.name,
                                    schema_version=tool.schema_version,
                                    description=tool.description,
                                    parameters_schema=tool.parameters_schema,
                                    response_schema=tool.response_schema,
                                )
                                for tool in request.multi_turn_tools
                            ],
                            steps=list(request.multi_turn_steps),
                            turns=dialogue.turns,
                        )
                        sample_evidence = _merge_evidence_sources(graph_evidence, scenario_evidence)
                        final_turn_index = dialogue.turns[-1].turn_index
                        final_turn_validation = next(
                            (
                                record
                                for record in dialogue.turn_validations
                                if record.get('turn_index') == final_turn_index
                            ),
                            None,
                        )
                        if final_turn_validation is None or not isinstance(
                            final_turn_validation.get('answer'), Mapping
                        ):
                            raise ValueError('multi-turn final answer validation is missing')
                        answer_validation = dict(final_turn_validation['answer'])
                        if isinstance(answer_validation.get('think'), Mapping):
                            answer_validation['think'] = dict(answer_validation['think'])
                        answer_validation['turns'] = [
                            {
                                'turn_index': record['turn_index'],
                                'turn_id': record['turn_id'],
                                'think': (
                                    dict(record['think'])
                                    if isinstance(record.get('think'), Mapping)
                                    else record.get('think')
                                ),
                                'answer': (
                                    dict(record['answer'])
                                    if isinstance(record.get('answer'), Mapping)
                                    else record.get('answer')
                                ),
                            }
                            for record in dialogue.turn_validations
                        ]
                    else:
                        sample_evidence = _merge_evidence_sources(graph_evidence, scenario_evidence)
                        evidence_context = _evidence_context(answer_evidence)
                        think = None
                        think_validation: dict[str, Any] | None = None
                        if request.include_think:
                            if think_template is None or think_template_version is None:
                                raise ValueError(
                                    'think_template is required when include_think is enabled'
                                )
                            think_attempts = 0
                            for attempt in range(1, ANSWER_VALIDATION_MAX_ATTEMPTS + 1):
                                think_attempts = attempt
                                think_prompt = _template_prompt(
                                    think_template,
                                    question,
                                    scenario_context,
                                    evidence_context,
                                )
                                if think_validation is not None and attempt > 1:
                                    think_prompt += validation_feedback(
                                        think_validation, stage='think'
                                    )
                                think = (await self.llm_call(think_prompt)).strip()
                                if not think:
                                    raise ValueError(
                                        'think-generation model returned empty content'
                                    )
                                self._check_cancelled()
                                think_validation = validate_generated_think(
                                    think=think,
                                    template=think_template,
                                    template_version=think_template_version,
                                    evidence=sample_evidence,
                                    scenario_id=str(snapshot.scenario_id),
                                    scenario_version=str(snapshot.snapshot_version),
                                    scenario_snapshot_id=(
                                        f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
                                    ),
                                    scenario_context=scenario_context,
                                    scenario_evidence_version=SCENARIO_EVIDENCE_VERSION,
                                )
                                if think_validation['status'] == 'passed':
                                    break
                                self._check_cancelled()
                            if think_validation is None:
                                raise GenerationValidationError(
                                    'think-generation output failed validation',
                                    error_code='GEN_THINK_VALIDATION_FAILED',
                                )
                            think_validation['attempts'] = think_attempts
                            if think_validation['status'] != 'passed':
                                raise GenerationValidationError(
                                    'think-generation output failed validation',
                                    error_code='GEN_THINK_VALIDATION_FAILED',
                                )
                        self._check_cancelled()
                        self.business_repository.update_task(
                            task.task_id, TaskStatus.ANSWER_GENERATION, 65
                        )
                        answer_validation = None
                        answer_attempts = 0
                        answer = ''
                        for attempt in range(1, ANSWER_VALIDATION_MAX_ATTEMPTS + 1):
                            answer_attempts = attempt
                            answer_prompt = _template_prompt(
                                answer_template,
                                question,
                                scenario_context,
                                evidence_context,
                                think=think,
                            )
                            if answer_validation is not None and attempt > 1:
                                answer_prompt += validation_feedback(
                                    answer_validation, stage='answer'
                                )
                            answer = (await self.llm_call(answer_prompt)).strip()
                            if not answer:
                                raise ValueError('answer-generation model returned empty content')
                            self._check_cancelled()
                            answer_validation = validate_generated_answer(
                                answer=answer,
                                template=answer_template,
                                template_version=answer_template_version,
                                question=question,
                                scenario_context=scenario_context,
                                scenario_evidence_version=SCENARIO_EVIDENCE_VERSION,
                                evidence=sample_evidence,
                                think_validation=think_validation,
                                scenario_id=str(snapshot.scenario_id),
                                scenario_version=str(snapshot.snapshot_version),
                                scenario_snapshot_id=(
                                    f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
                                ),
                            )
                            if answer_validation['status'] == 'passed':
                                break
                            self._check_cancelled()
                        if answer_validation is None:
                            raise GenerationValidationError(
                                'answer-generation output failed validation',
                                error_code='GEN_ANSWER_VALIDATION_FAILED',
                            )
                        answer_validation['attempts'] = answer_attempts
                        if request.include_think and think_validation is not None:
                            answer_validation['think']['attempts'] = think_validation.get(
                                'attempts'
                            )
                    stage_answer_evidence = (
                        graph_evidence if request.output_mode == 'multi_turn' else answer_evidence
                    )
                    sample_units = _coverage_units(scope, stage_answer_evidence)
                    sample_unit_ids = [unit.unit_id for unit in sample_units]
                    candidate_unit_ids = {unit.unit_id for unit in goal_units[goal]}
                    covered_units_by_goal[goal].update(
                        candidate_unit_ids.intersection(sample_unit_ids)
                    )
                    prompt_version = f'{queued_question.prompt_version};'
                    generation_stages: dict[
                        Literal['question', 'think', 'answer'], GenerationStageProvenance
                    ] = {
                        'question': GenerationStageProvenance(
                            model_id=self.model_id,
                            prompt_version=queued_question.prompt_version,
                            parameters=dict(stage_parameters),
                        )
                    }
                    stage_sources: dict[str, dict[str, Any]] = {
                        'question': _stage_source_record(
                            question_evidence,
                            prompt_version=queued_question.prompt_version,
                            goal=goal,
                            budget=queued_question.budget,
                        )
                    }
                    if request.include_think:
                        if think_prompt_version is None:
                            raise ValueError(
                                'think_prompt_version is required when include_think is enabled'
                            )
                        prompt_version += f'think.{think_prompt_version};'
                        generation_stages['think'] = GenerationStageProvenance(
                            model_id=self.model_id,
                            prompt_version=think_prompt_version,
                            parameters=dict(stage_parameters),
                        )
                        stage_sources['think'] = _stage_source_record(
                            stage_answer_evidence,
                            prompt_version=think_prompt_version,
                        )
                    prompt_version += f'answer.{answer_prompt_version}'
                    generation_stages['answer'] = GenerationStageProvenance(
                        model_id=self.model_id,
                        prompt_version=answer_prompt_version,
                        parameters=dict(stage_parameters),
                    )
                    stage_sources['answer'] = _stage_source_record(
                        stage_answer_evidence,
                        prompt_version=answer_prompt_version,
                    )
                    dependency_document_ids = self._sample_dependency_document_ids(
                        scope, graph_evidence
                    )
                    sample_metadata: dict[str, Any] = {
                        'include_think': request.include_think,
                        'answer_template_version': answer_template_version,
                        'answer_template_snapshot': answer_template,
                        'answer_template_sha256': _content_digest(answer_template),
                        'coverage_goals': request.coverage_goals,
                        'graph_scope': scope,
                        'generated_at': utc_now().isoformat(),
                        'scenario_evidence_version': SCENARIO_EVIDENCE_VERSION,
                        'stage_sources_version': STAGE_SOURCES_VERSION,
                        'stage_sources': stage_sources,
                        'answer_validation_version': ANSWER_VALIDATION_VERSION,
                        'answer_validation': answer_validation,
                    }
                    if request.answer_template_ref is not None:
                        sample_metadata['answer_template_id'] = str(
                            request.answer_template_ref.template_id
                        )
                        sample_metadata['answer_template_registry_version'] = (
                            request.answer_template_ref.version
                        )
                        sample_metadata['answer_template_ref'] = (
                            request.answer_template_ref.model_dump(mode='json')
                        )
                    if request.output_mode == 'multi_turn':
                        assistant_step_count = sum(
                            1
                            for step in request.multi_turn_steps
                            if step.kind is MultiTurnStepKind.ASSISTANT
                        )
                        clarification_request_turns = (
                            sum(
                                1
                                for turn in dialogue.turns
                                if turn.role is ConversationTurnRole.ASSISTANT
                                and turn.clarification_trigger_id is not None
                            )
                            if dialogue is not None
                            else 0
                        )
                        sample_metadata.update(
                            {
                                'output_mode': request.output_mode,
                                'clarification_enabled': request.clarification_enabled,
                                'conversation_schema_version': CONVERSATION_SCHEMA_VERSION,
                                'multi_turn_assistant_turns': (
                                    assistant_step_count
                                    if request.multi_turn_steps
                                    else request.multi_turn_assistant_turns
                                )
                                + clarification_request_turns,
                                'multi_turn_orchestration_version': (
                                    MULTI_TURN_STEP_ORCHESTRATION_VERSION
                                    if request.multi_turn_steps
                                    else MULTI_TURN_ORCHESTRATION_VERSION
                                ),
                            }
                        )
                        if request.multi_turn_steps:
                            sample_metadata['multi_turn_step_schema_version'] = (
                                MULTI_TURN_STEP_SCHEMA_VERSION
                            )
                            sample_metadata['multi_turn_steps'] = [
                                step.model_dump(mode='json') for step in request.multi_turn_steps
                            ]
                        if request.multi_turn_tools:
                            sample_metadata['multi_turn_tool_schemas'] = [
                                tool.model_dump(
                                    mode='json',
                                    include={
                                        'name',
                                        'schema_version',
                                        'description',
                                        'parameters_schema',
                                        'response_schema',
                                    },
                                )
                                for tool in request.multi_turn_tools
                            ]
                        if request.clarification_triggers:
                            if dialogue is None:
                                raise ValueError(
                                    'multi-turn dialogue is required for clarification triggers'
                                )
                            sample_metadata['clarification_contract_version'] = (
                                CLARIFICATION_CONTRACT_VERSION
                            )
                            sample_metadata['clarification_triggers'] = [
                                trigger.model_dump(mode='json')
                                for trigger in request.clarification_triggers
                            ]
                            sample_metadata['clarification_evaluations'] = [
                                evaluation.model_dump(mode='json')
                                for evaluation in dialogue.clarification_evaluations
                            ]
                        if request.decision_chain_id is not None:
                            sample_metadata['decision_chain_id'] = request.decision_chain_id
                            sample_metadata['decision_chain_version'] = (
                                request.decision_chain_version
                            )
                        if request.scenario_chain_pair_id is not None:
                            sample_metadata['scenario_chain_pair_id'] = (
                                request.scenario_chain_pair_id
                            )
                    if dependency_document_ids:
                        sample_metadata[CORRECTION_DOCUMENT_IDS_METADATA_KEY] = list(
                            dependency_document_ids
                        )
                    if request.include_think:
                        if think_template is None or think_template_version is None:
                            raise ValueError(
                                'think template and version are required when '
                                'include_think is enabled'
                            )
                        sample_metadata['think_template_version'] = think_template_version
                        sample_metadata['think_template_snapshot'] = think_template
                        sample_metadata['think_template_sha256'] = _content_digest(think_template)
                        if request.think_template_ref is not None:
                            sample_metadata['think_template_id'] = str(
                                request.think_template_ref.template_id
                            )
                            sample_metadata['think_template_registry_version'] = (
                                request.think_template_ref.version
                            )
                            sample_metadata['think_template_ref'] = (
                                request.think_template_ref.model_dump(mode='json')
                            )
                    sample = DatasetSample(
                        sample_id=str(uuid4()),
                        task_id=task_id,
                        scenario_id=str(snapshot.scenario_id),
                        scenario_version=str(snapshot.snapshot_version),
                        question=question,
                        think=think,
                        answer=answer,
                        instruction=request.instruction,
                        scenario_context=scenario_context,
                        evidence=sample_evidence,
                        coverage_units=[goal, *sample_unit_ids],
                        status=DatasetStatus.NEEDS_REVIEW,
                        output_mode=ConversationMode(request.output_mode),
                        conversation=conversation,
                        provenance=GenerationProvenance(
                            graph_version=f'evidence-sha256:{_evidence_digest(graph_evidence)}',
                            scenario_snapshot_id=f'{snapshot.scenario_id}:{snapshot.snapshot_version}',
                            model_id=self.model_id,
                            prompt_version=prompt_version,
                            generator_version=generator_version,
                            schema_version=(
                                MULTI_TURN_SAMPLE_SCHEMA_VERSION
                                if request.output_mode == 'multi_turn'
                                else 'dataset.sample.v2'
                            ),
                            generation_stages=generation_stages,
                        ),
                        metadata=sample_metadata,
                    )
                    package_snapshot = build_evidence_package(
                        sample=sample,
                        task=task,
                        snapshot=snapshot,
                    )
                    sample = attach_evidence_package(sample, package_snapshot)
                    prepared.append(sample)
                    prepared_packages.append(package_snapshot)
                    supported_counts[goal] += 1
                    self._progress(
                        'generating_answers',
                        min(89, 65 + int(24 * len(prepared) / max(1, request.question_count))),
                        {
                            'completed_samples': len(prepared),
                            'target_samples': request.question_count,
                        },
                    )
                    # The configured threshold stops this goal's batch as soon
                    # as admitted samples satisfy it; unprocessed queued
                    # candidates are dropped instead of forcing more calls.
                    if goal_threshold_met(goal):
                        break

            if not any(goal_questions.values()):
                return failed_result(
                    stop_reason='no_usable_questions',
                    error='No usable questions were generated for any matched coverage goal.',
                    summary='No samples were stored.',
                )
            if not prepared:
                return failed_result(
                    stop_reason='no_supported_samples',
                    error='No generated question had retrievable evidence for answer generation.',
                    summary='No samples were stored.',
                )
            result = finalize_result(
                status=TaskStatus.REVIEW,
                sample_ids=[sample.sample_id for sample in prepared],
                retrieved_evidence_count=evidence_count,
            )
            self._check_cancelled()
            before_persist = self._sample_persistence_guard(scope, prepared)
            self.sample_repository.create_many(
                prepared,
                job_id=self.job_id,
                lease_token=self.job_lease_token,
                result=(
                    result.model_dump(mode='json')
                    if self.job_id is not None and self.job_lease_token is not None
                    else None
                ),
                before_persist=before_persist,
                evidence_packages=prepared_packages,
            )
            self.business_repository.update_task(task.task_id, TaskStatus.REVIEW, 90)
            self._progress(
                'review',
                95,
                {'completed_samples': len(prepared), 'target_samples': request.question_count},
            )
            return result
        except JobCancelledError:
            covered_unit_ids = sorted(
                set().union(*covered_units_by_goal.values()) if covered_units_by_goal else set()
            )
            termination = manual_stop_termination(
                question_budget=request.question_count,
                admitted_question_count=sum(len(items) for items in goal_questions.values()),
                persisted_sample_count=0,
                duplicate_question_count=sum(duplicate_counts.values()),
                unsupported_question_count=sum(unsupported_counts.values()),
                question_generation_call_count=sum(question_call_counts.values()),
                candidate_attempt_count=candidate_attempt_count,
                candidate_attempt_limit=attempt_limit,
                max_rounds_per_goal=(
                    request.coverage_iteration.max_rounds_per_goal
                    if request.coverage_iteration is not None
                    else 1
                ),
                coverage_iteration_enabled=request.coverage_iteration is not None,
                coverage_threshold=(
                    request.coverage_iteration.coverage_threshold
                    if request.coverage_iteration is not None
                    else None
                ),
                coverage_threshold_met=False,
                covered_coverage_unit_count=len(covered_unit_ids),
                candidate_coverage_unit_count=len(candidate_units_by_id),
                uncovered_goal_count=sum(1 for goal in goals if supported_counts[goal] == 0),
                stage=self._current_stage,
                progress=self._current_progress,
            )
            self.last_termination = termination
            if self.on_termination is not None:
                with suppress(Exception):
                    self.on_termination(termination.model_dump(mode='json'))
            raise
        except Exception as error:
            current = self.business_repository.get_task(task.task_id)
            if (
                not self.defer_task_failure
                and current
                and current.status not in {TaskStatus.FAILED, TaskStatus.CANCELLED}
            ):
                self.business_repository.update_task(
                    task.task_id, TaskStatus.FAILED, current.progress, _safe_error(error)
                )
            raise

    def _multi_turn_validation_config(
        self,
        *,
        request: GenerationRequest,
        scenario_context: str,
        scenario_snapshot_id: str,
        think_template: str | None,
    ) -> _MultiTurnValidationConfig:
        return _MultiTurnValidationConfig(
            answer_template=_answer_template_text(request),
            answer_template_version=request.answer_template_version or 'legacy-answer-template',
            think_template=think_template if request.include_think else None,
            think_template_version=(
                request.think_template_version if request.include_think else None
            ),
            include_think=request.include_think,
            scenario_id=str(request.scenario_id),
            scenario_version=str(request.scenario_snapshot_version),
            scenario_snapshot_id=scenario_snapshot_id,
            scenario_context=scenario_context,
            scenario_evidence_version=SCENARIO_EVIDENCE_VERSION,
        )

    async def _validated_multi_turn_think(
        self,
        *,
        prompt: str,
        evidence: list[EvidenceRef],
        config: _MultiTurnValidationConfig,
    ) -> tuple[str, dict[str, Any]]:
        if config.think_template is None or config.think_template_version is None:
            raise ValueError('think template and version are required when enabled')
        think_validation: dict[str, Any] | None = None
        think = ''
        think_attempts = 0
        for attempt in range(1, ANSWER_VALIDATION_MAX_ATTEMPTS + 1):
            think_attempts = attempt
            attempt_prompt = prompt
            if think_validation is not None and attempt > 1:
                attempt_prompt += validation_feedback(think_validation, stage='think')
            think = (await self.llm_call(attempt_prompt)).strip()
            if not think:
                raise ValueError('multi-turn think-generation model returned empty content')
            self._check_cancelled()
            think_validation = validate_generated_think(
                think=think,
                template=config.think_template,
                template_version=config.think_template_version,
                evidence=evidence,
                scenario_id=config.scenario_id,
                scenario_version=config.scenario_version,
                scenario_snapshot_id=config.scenario_snapshot_id,
                scenario_context=config.scenario_context,
                scenario_evidence_version=config.scenario_evidence_version,
            )
            if think_validation['status'] == 'passed':
                break
            self._check_cancelled()
        if think_validation is None:
            raise GenerationValidationError(
                'think-generation output failed validation',
                error_code='GEN_THINK_VALIDATION_FAILED',
            )
        think_validation['attempts'] = think_attempts
        if think_validation['status'] != 'passed':
            raise GenerationValidationError(
                'think-generation output failed validation',
                error_code='GEN_THINK_VALIDATION_FAILED',
            )
        return think, think_validation

    async def _validated_multi_turn_answer(
        self,
        *,
        prompt: str,
        question: str,
        evidence: list[EvidenceRef],
        think_validation: Mapping[str, Any] | None,
        config: _MultiTurnValidationConfig,
    ) -> tuple[str, dict[str, Any]]:
        answer_validation: dict[str, Any] | None = None
        answer = ''
        answer_attempts = 0
        for attempt in range(1, ANSWER_VALIDATION_MAX_ATTEMPTS + 1):
            answer_attempts = attempt
            attempt_prompt = prompt
            if answer_validation is not None and attempt > 1:
                attempt_prompt += validation_feedback(answer_validation, stage='answer')
            answer = (await self.llm_call(attempt_prompt)).strip()
            if not answer:
                raise ValueError('multi-turn answer-generation model returned empty content')
            self._check_cancelled()
            answer_validation = validate_generated_answer(
                answer=answer,
                template=config.answer_template,
                template_version=config.answer_template_version,
                question=question,
                scenario_context=config.scenario_context,
                scenario_evidence_version=config.scenario_evidence_version,
                evidence=evidence,
                think_validation=think_validation,
                scenario_id=config.scenario_id,
                scenario_version=config.scenario_version,
                scenario_snapshot_id=config.scenario_snapshot_id,
            )
            if answer_validation['status'] == 'passed':
                break
            self._check_cancelled()
        if answer_validation is None:
            raise GenerationValidationError(
                'answer-generation output failed validation',
                error_code='GEN_ANSWER_VALIDATION_FAILED',
            )
        answer_validation['attempts'] = answer_attempts
        if think_validation is not None and 'think' in answer_validation:
            answer_validation['think']['attempts'] = think_validation.get('attempts')
        return answer, answer_validation

    async def _append_clarification_prelude(
        self,
        *,
        request: GenerationRequest,
        scope: str,
        turns: list[DatasetConversationTurn],
        question: str,
        scenario_context: str,
        scenario_data: Mapping[str, Any] | None,
        scenario_snapshot_id: str,
        scenario_evidence: list[EvidenceRef],
        cumulative_graph_evidence: list[EvidenceRef],
        think_template: str | None,
        think_prompt_version: str | None,
        answer_prompt_version: str,
        stage_parameters: dict[str, Any],
    ) -> tuple[list[ClarificationEvaluation], list[EvidenceRef], int, list[dict[str, Any]]]:
        if not request.clarification_enabled or not request.clarification_triggers:
            return [], cumulative_graph_evidence, 0, []
        if scenario_data is None:
            raise ValueError('clarification triggers require a scenario snapshot')
        validation_config = self._multi_turn_validation_config(
            request=request,
            scenario_context=scenario_context,
            scenario_snapshot_id=scenario_snapshot_id,
            think_template=think_template,
        )
        evaluations: list[ClarificationEvaluation] = []
        response_contents: list[str] = []
        turn_validations: list[dict[str, Any]] = []
        for trigger in request.clarification_triggers:
            evaluation = evaluate_clarification_trigger(
                trigger, question=question, scenario_data=scenario_data
            )
            evaluations.append(evaluation)
            if not evaluation.matched:
                continue
            if len(turns) + 2 > MAX_CONVERSATION_TURNS:
                raise ValueError('clarification turns exceed the conversation bound')
            request_turn_index = len(turns)
            turn_evidence = _merge_evidence_sources(cumulative_graph_evidence, scenario_evidence)
            evidence_context = _evidence_context(cumulative_graph_evidence)
            think: str | None = None
            think_provenance: GenerationStageProvenance | None = None
            think_validation: dict[str, Any] | None = None
            if request.include_think:
                if think_template is None or think_prompt_version is None:
                    raise ValueError('think template and version are required when enabled')
                think_prompt = _multi_turn_turn_prompt(
                    think_template,
                    question=question,
                    scenario=scenario_context,
                    evidence=evidence_context,
                    previous_turns=turns,
                    turn_index=request_turn_index,
                    phase='clarification',
                    clarification=trigger,
                )
                think, think_validation = await self._validated_multi_turn_think(
                    prompt=think_prompt,
                    evidence=turn_evidence,
                    config=validation_config,
                )
                think_provenance = GenerationStageProvenance(
                    model_id=self.model_id,
                    prompt_version=think_prompt_version,
                    parameters=dict(stage_parameters),
                )
            answer_prompt = _multi_turn_turn_prompt(
                _answer_template_text(request),
                question=question,
                scenario=scenario_context,
                evidence=evidence_context,
                previous_turns=turns,
                turn_index=request_turn_index,
                phase='clarification',
                clarification=trigger,
                think=think,
            )
            clarification_question, answer_validation = await self._validated_multi_turn_answer(
                prompt=answer_prompt,
                question=question,
                evidence=turn_evidence,
                think_validation=think_validation,
                config=validation_config,
            )
            turns.append(
                DatasetConversationTurn(
                    turn_index=request_turn_index,
                    turn_id=f'turn-{request_turn_index}',
                    role=ConversationTurnRole.ASSISTANT,
                    think=think,
                    answer=clarification_question,
                    evidence=turn_evidence,
                    depends_on=list(range(request_turn_index)),
                    think_provenance=think_provenance,
                    answer_provenance=GenerationStageProvenance(
                        model_id=self.model_id,
                        prompt_version=answer_prompt_version,
                        parameters=dict(stage_parameters),
                    ),
                    clarification_trigger_id=trigger.trigger_id,
                )
            )
            turn_validations.append(
                {
                    'turn_index': request_turn_index,
                    'turn_id': f'turn-{request_turn_index}',
                    'think': think_validation,
                    'answer': answer_validation,
                }
            )
            response_config = trigger.response
            user_turn_index = len(turns)
            if response_config.kind is UserTurnSourceKind.USER_PROVIDED:
                response_content = (response_config.content or '').strip()
                if not response_content:
                    raise ValueError('user_provided clarification response is blank')
                source_ref = response_config.source_ref
                if source_ref is None or not source_ref.strip():
                    raise ValueError('user_provided clarification response requires source_ref')
                source = UserTurnSource(
                    kind=UserTurnSourceKind.USER_PROVIDED,
                    source_ref=source_ref,
                    note=response_config.note,
                )
            elif response_config.kind is UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR:
                source_ref = response_config.source_ref
                if source_ref is None or not source_ref.strip():
                    raise ValueError('synthetic_user_simulator requires source_ref')
                simulator_prompt = _clarification_simulator_prompt(
                    response_config.simulator_prompt or '',
                    trigger=trigger,
                    question=question,
                    scenario=scenario_context,
                    evidence=evidence_context,
                    previous_turns=turns,
                )
                response_content = (await self.llm_call(simulator_prompt)).strip()
                if not response_content:
                    raise ValueError(
                        'multi-turn clarification user simulation returned empty content'
                    )
                self._check_cancelled()
                simulator_version = response_config.simulator_prompt_version or ''
                source = UserTurnSource(
                    kind=UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR,
                    source_ref=source_ref,
                    note=response_config.note,
                    model_id=self.model_id,
                    prompt_version=f'{simulator_version}.{_content_digest(simulator_prompt)}',
                    parameters=dict(stage_parameters),
                )
            else:
                path = response_config.scenario_field_path or ''
                found, value = resolve_scenario_field_path(scenario_data, path)
                if not found:
                    raise ValueError(f'clarification scenario field {path!r} is missing')
                rendered_value = scenario_field_text(value)
                if not rendered_value.strip():
                    raise ValueError(f'clarification scenario field {path!r} is blank')
                response_content = rendered_value
                scenario_reference = next(
                    (
                        reference
                        for reference in scenario_evidence
                        if reference.kind == 'scenario_field' and reference.field_path == path
                    ),
                    None,
                )
                if scenario_reference is None:
                    raise ValueError(
                        f'clarification scenario field {path!r} has no scenario evidence reference'
                    )
                source = UserTurnSource(
                    kind=UserTurnSourceKind.SCENARIO_FIELD,
                    source_ref=scenario_reference.source_id,
                    note=response_config.note,
                    scenario_field_path=path,
                )
            context = ClarificationTurnContext(
                trigger_id=trigger.trigger_id,
                kind=trigger.kind,
                reason=trigger.reason,
                pending_fields=list(trigger.pending_fields),
                predicate=trigger.predicate,
                field_path=trigger.field_path,
                matched_terms=list(evaluation.matched_terms),
                context_update=clarification_context_update(trigger, source.kind),
            )
            turns.append(
                DatasetConversationTurn(
                    turn_index=user_turn_index,
                    turn_id=f'turn-{user_turn_index}',
                    role=ConversationTurnRole.USER,
                    question=response_content,
                    evidence=_merge_evidence_sources(cumulative_graph_evidence, scenario_evidence),
                    depends_on=list(range(user_turn_index)),
                    clarification_trigger_id=trigger.trigger_id,
                    clarification=context,
                    user_source=source,
                )
            )
            response_contents.append(response_content)
        if not response_contents:
            return evaluations, cumulative_graph_evidence, 0, turn_validations
        retrieval_query = f'{question}\n' + '\n'.join(response_contents)
        retrieved = await self._retrieve(scope, retrieval_query, limit=12)
        self._check_cancelled()
        cumulative_graph_evidence = _merge_evidence_sources(cumulative_graph_evidence, retrieved)
        return evaluations, cumulative_graph_evidence, len(retrieved), turn_validations

    async def _generate_multi_turn_dialogue(
        self,
        *,
        request: GenerationRequest,
        scope: str,
        question: str,
        question_evidence: list[EvidenceRef],
        answer_evidence: list[EvidenceRef],
        scenario_context: str,
        scenario_data: Mapping[str, Any] | None = None,
        scenario_snapshot_id: str,
        scenario_evidence: list[EvidenceRef],
        think_template: str | None,
        think_prompt_version: str | None,
        answer_prompt_version: str,
        stage_parameters: dict[str, Any],
    ) -> _MultiTurnDialogue:
        """Build the ordered multi-turn dialogue for the requested configuration.

        Without configured steps the historical default agent-style mode emits
        the initial user question followed by ``multi_turn_assistant_turns``
        assistant turns. With configured steps the ordered plan drives system,
        assistant, and tool-call/result turns. Tool
        results always come from declared controlled simulation/user-provided/
        approved-read-only snapshots; the application never executes a tool.
        """

        if request.multi_turn_steps:
            return await self._generate_configured_multi_turn_dialogue(
                request=request,
                scope=scope,
                question=question,
                question_evidence=question_evidence,
                answer_evidence=answer_evidence,
                scenario_context=scenario_context,
                scenario_data=scenario_data,
                scenario_snapshot_id=scenario_snapshot_id,
                scenario_evidence=scenario_evidence,
                think_template=think_template,
                think_prompt_version=think_prompt_version,
                answer_prompt_version=answer_prompt_version,
                stage_parameters=stage_parameters,
            )

        cumulative_graph_evidence = _merge_evidence_sources(question_evidence, answer_evidence)
        turns: list[DatasetConversationTurn] = [
            DatasetConversationTurn(
                turn_index=0,
                turn_id='turn-0',
                role=ConversationTurnRole.USER,
                question=question,
                evidence=_merge_evidence_sources(question_evidence, scenario_evidence),
                depends_on=[],
            )
        ]
        retrieved_evidence_count = 0
        validation_config = self._multi_turn_validation_config(
            request=request,
            scenario_context=scenario_context,
            scenario_snapshot_id=scenario_snapshot_id,
            think_template=think_template,
        )
        (
            clarification_evaluations,
            cumulative_graph_evidence,
            clarification_retrieved,
            turn_validations,
        ) = await self._append_clarification_prelude(
            request=request,
            scope=scope,
            turns=turns,
            question=question,
            scenario_context=scenario_context,
            scenario_data=scenario_data,
            scenario_snapshot_id=scenario_snapshot_id,
            scenario_evidence=scenario_evidence,
            cumulative_graph_evidence=cumulative_graph_evidence,
            think_template=think_template,
            think_prompt_version=think_prompt_version,
            answer_prompt_version=answer_prompt_version,
            stage_parameters=stage_parameters,
        )
        retrieved_evidence_count += clarification_retrieved
        total_turns = request.multi_turn_assistant_turns
        for assistant_number in range(1, total_turns + 1):
            self._check_cancelled()
            turn_index = len(turns)
            is_final = assistant_number == total_turns
            phase: Literal['intermediate', 'final'] = 'final' if is_final else 'intermediate'
            if assistant_number > 1:
                previous_answer = turns[-1].answer
                if previous_answer is None:
                    raise ValueError('multi-turn previous assistant answer is missing')
                retrieval_query = f'{question}\n{previous_answer}'
                retrieved = await self._retrieve(scope, retrieval_query, limit=12)
                self._check_cancelled()
                retrieved_evidence_count += len(retrieved)
                cumulative_graph_evidence = _merge_evidence_sources(
                    cumulative_graph_evidence, retrieved
                )
            turn_evidence = _merge_evidence_sources(cumulative_graph_evidence, scenario_evidence)
            evidence_context = _evidence_context(cumulative_graph_evidence)
            think: str | None = None
            think_provenance: GenerationStageProvenance | None = None
            think_validation: dict[str, Any] | None = None
            if request.include_think:
                if think_template is None or think_prompt_version is None:
                    raise ValueError('think template and version are required when enabled')
                think_prompt = _multi_turn_turn_prompt(
                    think_template,
                    question=question,
                    scenario=scenario_context,
                    evidence=evidence_context,
                    previous_turns=turns,
                    turn_index=turn_index,
                    phase=phase,
                )
                think, think_validation = await self._validated_multi_turn_think(
                    prompt=think_prompt,
                    evidence=turn_evidence,
                    config=validation_config,
                )
                think_provenance = GenerationStageProvenance(
                    model_id=self.model_id,
                    prompt_version=think_prompt_version,
                    parameters=dict(stage_parameters),
                )
            answer_prompt = _multi_turn_turn_prompt(
                _answer_template_text(request),
                question=question,
                scenario=scenario_context,
                evidence=evidence_context,
                previous_turns=turns,
                turn_index=turn_index,
                phase=phase,
                think=think,
            )
            answer, answer_validation = await self._validated_multi_turn_answer(
                prompt=answer_prompt,
                question=question,
                evidence=turn_evidence,
                think_validation=think_validation,
                config=validation_config,
            )
            turns.append(
                DatasetConversationTurn(
                    turn_index=turn_index,
                    turn_id=f'turn-{turn_index}',
                    role=ConversationTurnRole.ASSISTANT,
                    think=think,
                    answer=answer,
                    evidence=turn_evidence,
                    depends_on=list(range(turn_index)),
                    think_provenance=think_provenance,
                    answer_provenance=GenerationStageProvenance(
                        model_id=self.model_id,
                        prompt_version=answer_prompt_version,
                        parameters=dict(stage_parameters),
                    ),
                )
            )
            turn_validations.append(
                {
                    'turn_index': turn_index,
                    'turn_id': f'turn-{turn_index}',
                    'think': think_validation,
                    'answer': answer_validation,
                }
            )
        final_turn = turns[-1]
        if final_turn.answer is None:
            raise ValueError('multi-turn final answer is missing')
        return _MultiTurnDialogue(
            turns=turns,
            graph_evidence=cumulative_graph_evidence,
            retrieved_evidence_count=retrieved_evidence_count,
            final_think=final_turn.think,
            final_answer=final_turn.answer,
            clarification_evaluations=clarification_evaluations,
            turn_validations=turn_validations,
        )

    async def _generate_configured_multi_turn_dialogue(
        self,
        *,
        request: GenerationRequest,
        scope: str,
        question: str,
        question_evidence: list[EvidenceRef],
        answer_evidence: list[EvidenceRef],
        scenario_context: str,
        scenario_data: Mapping[str, Any] | None = None,
        scenario_snapshot_id: str,
        scenario_evidence: list[EvidenceRef],
        think_template: str | None,
        think_prompt_version: str | None,
        answer_prompt_version: str,
        stage_parameters: dict[str, Any],
    ) -> _MultiTurnDialogue:
        cumulative_graph_evidence = _merge_evidence_sources(question_evidence, answer_evidence)
        retrieved_evidence_count = 0
        turns: list[DatasetConversationTurn] = []
        steps = request.multi_turn_steps
        tools_by_name = {tool.name: tool for tool in request.multi_turn_tools}
        tool_executor = LocalSimulatedToolExecutor(
            request.multi_turn_tools,
            graph_scope=scope,
            scenario_snapshot_id=scenario_snapshot_id,
        )
        validation_config = self._multi_turn_validation_config(
            request=request,
            scenario_context=scenario_context,
            scenario_snapshot_id=scenario_snapshot_id,
            think_template=think_template,
        )
        call_count = 0
        step_start = 0
        if steps and steps[0].kind is MultiTurnStepKind.SYSTEM:
            system_step = steps[0]
            system_evidence = _merge_evidence_sources(question_evidence, scenario_evidence)
            _require_configured_step_evidence(system_step, system_evidence)
            turns.append(
                DatasetConversationTurn(
                    turn_index=0,
                    turn_id='turn-0',
                    role=ConversationTurnRole.SYSTEM,
                    content=system_step.system_content or '',
                    evidence=system_evidence,
                    depends_on=[],
                    step_id=system_step.step_id,
                    decision_chain_step_ids=list(system_step.decision_chain_step_ids),
                )
            )
            step_start = 1
        initial_turn_index = len(turns)
        turns.append(
            DatasetConversationTurn(
                turn_index=initial_turn_index,
                turn_id=f'turn-{initial_turn_index}',
                role=ConversationTurnRole.USER,
                question=question,
                evidence=_merge_evidence_sources(question_evidence, scenario_evidence),
                depends_on=list(range(initial_turn_index)),
            )
        )
        (
            clarification_evaluations,
            cumulative_graph_evidence,
            clarification_retrieved,
            turn_validations,
        ) = await self._append_clarification_prelude(
            request=request,
            scope=scope,
            turns=turns,
            question=question,
            scenario_context=scenario_context,
            scenario_data=scenario_data,
            scenario_snapshot_id=scenario_snapshot_id,
            scenario_evidence=scenario_evidence,
            cumulative_graph_evidence=cumulative_graph_evidence,
            think_template=think_template,
            think_prompt_version=think_prompt_version,
            answer_prompt_version=answer_prompt_version,
            stage_parameters=stage_parameters,
        )
        retrieved_evidence_count += clarification_retrieved
        latest_context: str | None = None
        for step_index in range(step_start, len(steps)):
            step = steps[step_index]
            self._check_cancelled()
            if step.kind is MultiTurnStepKind.SYSTEM:
                raise ValueError('configured system step must be the first step')
            evidence_context = _evidence_context(cumulative_graph_evidence)
            if step.kind is MultiTurnStepKind.ASSISTANT:
                if (
                    latest_context is not None
                    and AvailableContext.EVIDENCE in step.available_context
                ):
                    retrieval_query = f'{question}\n{latest_context}'
                    retrieved = await self._retrieve(scope, retrieval_query, limit=12)
                    self._check_cancelled()
                    retrieved_evidence_count += len(retrieved)
                    cumulative_graph_evidence = _merge_evidence_sources(
                        cumulative_graph_evidence, retrieved
                    )
                    evidence_context = _evidence_context(cumulative_graph_evidence)
                turn_index = len(turns)
                is_final = step_index == len(steps) - 1
                phase: Literal['intermediate', 'final'] = 'final' if is_final else 'intermediate'
                turn_evidence = _merge_evidence_sources(
                    cumulative_graph_evidence, scenario_evidence
                )
                _require_configured_step_evidence(step, turn_evidence)
                think, think_provenance, think_validation = await self._configured_multi_turn_think(
                    request=request,
                    step=step,
                    question=question,
                    scenario_context=scenario_context,
                    evidence_context=evidence_context,
                    evidence=turn_evidence,
                    previous_turns=turns,
                    turn_index=turn_index,
                    phase=phase,
                    think_template=think_template,
                    think_prompt_version=think_prompt_version,
                    stage_parameters=stage_parameters,
                    validation_config=validation_config,
                )
                answer_prompt = _configured_multi_turn_turn_prompt(
                    _answer_template_text(request),
                    step=step,
                    question=question,
                    scenario=scenario_context,
                    evidence=evidence_context,
                    previous_turns=turns,
                    turn_index=turn_index,
                    phase=phase,
                    think=think,
                )
                answer, answer_validation = await self._validated_multi_turn_answer(
                    prompt=answer_prompt,
                    question=question,
                    evidence=turn_evidence,
                    think_validation=think_validation,
                    config=validation_config,
                )
                turns.append(
                    DatasetConversationTurn(
                        turn_index=turn_index,
                        turn_id=f'turn-{turn_index}',
                        role=ConversationTurnRole.ASSISTANT,
                        think=think,
                        answer=answer,
                        evidence=turn_evidence,
                        depends_on=list(range(turn_index)),
                        think_provenance=think_provenance,
                        answer_provenance=GenerationStageProvenance(
                            model_id=self.model_id,
                            prompt_version=answer_prompt_version,
                            parameters=dict(stage_parameters),
                        ),
                        step_id=step.step_id,
                        decision_chain_step_ids=list(step.decision_chain_step_ids),
                    )
                )
                turn_validations.append(
                    {
                        'turn_index': turn_index,
                        'turn_id': f'turn-{turn_index}',
                        'think': think_validation,
                        'answer': answer_validation,
                    }
                )
                latest_context = answer
                continue

            if step.kind is MultiTurnStepKind.TOOL_CALL:
                tool = tools_by_name.get(step.tool_name or '')
                if tool is None:
                    raise ValueError(
                        f'multi-turn tool_call step references unknown tool {step.tool_name!r}'
                    )
                turn_index = len(turns)
                turn_evidence = _merge_evidence_sources(
                    cumulative_graph_evidence, scenario_evidence
                )
                _require_configured_step_evidence(step, turn_evidence)
                think, think_provenance, think_validation = await self._configured_multi_turn_think(
                    request=request,
                    step=step,
                    question=question,
                    scenario_context=scenario_context,
                    evidence_context=evidence_context,
                    evidence=turn_evidence,
                    previous_turns=turns,
                    turn_index=turn_index,
                    phase='intermediate',
                    think_template=think_template,
                    think_prompt_version=think_prompt_version,
                    stage_parameters=stage_parameters,
                    validation_config=validation_config,
                )
                if step.tool_arguments is not None:
                    arguments = dict(step.tool_arguments)
                    answer_provenance = GenerationStageProvenance(
                        model_id=CONFIGURED_STEP_PROVENANCE_MODEL_ID,
                        prompt_version=(
                            f'tool-call-config.{MULTI_TURN_STEP_SCHEMA_VERSION}.'
                            f'{_content_digest(canonical_json_text(arguments, context="tool arguments"))}'
                        ),
                        parameters={'step_id': step.step_id},
                    )
                else:
                    tool_prompt = _multi_turn_tool_call_prompt(
                        _answer_template_text(request),
                        tool=tool,
                        step=step,
                        question=question,
                        scenario=scenario_context,
                        evidence=evidence_context,
                        previous_turns=turns,
                        turn_index=turn_index,
                    )
                    raw_tool_call = (await self.llm_call(tool_prompt)).strip()
                    if not raw_tool_call:
                        raise ValueError('multi-turn tool-call model returned empty content')
                    self._check_cancelled()
                    arguments = _parse_tool_call_response(raw_tool_call, expected_tool=tool.name)
                    answer_provenance = GenerationStageProvenance(
                        model_id=self.model_id,
                        prompt_version=(
                            f'{TOOL_CALL_PROMPT_VERSION}.{MULTI_TURN_STEP_SCHEMA_VERSION}.'
                            f'{_content_digest(_tool_schema_signature(tool))}'
                        ),
                        parameters=dict(stage_parameters),
                    )
                execution = tool_executor.execute(
                    tool_name=tool.name,
                    call_index=call_count,
                    arguments=arguments,
                    schema_version=tool.schema_version,
                )
                call_id = f'call-{call_count}'
                call = ConversationToolCall(
                    tool_call_id=call_id,
                    tool_name=execution.tool_name,
                    schema_version=execution.schema_version,
                    arguments=execution.arguments,
                    call_index=call_count,
                    step_id=step.step_id,
                    decision_chain_step_ids=list(step.decision_chain_step_ids),
                )
                turns.append(
                    DatasetConversationTurn(
                        turn_index=turn_index,
                        turn_id=f'turn-{turn_index}',
                        role=ConversationTurnRole.ASSISTANT,
                        think=think,
                        answer=None,
                        tool_calls=[call],
                        evidence=turn_evidence,
                        depends_on=list(range(turn_index)),
                        think_provenance=think_provenance,
                        answer_provenance=answer_provenance,
                        step_id=step.step_id,
                        decision_chain_step_ids=list(step.decision_chain_step_ids),
                    )
                )
                turn_validations.append(
                    {
                        'turn_index': turn_index,
                        'turn_id': f'turn-{turn_index}',
                        'think': think_validation,
                        'answer': None,
                    }
                )
                result_turn_index = len(turns)
                turns.append(
                    DatasetConversationTurn(
                        turn_index=result_turn_index,
                        turn_id=f'turn-{result_turn_index}',
                        role=ConversationTurnRole.TOOL,
                        content=execution.content,
                        evidence=turn_evidence,
                        depends_on=list(range(result_turn_index)),
                        tool_call_id=call_id,
                        tool_name=execution.tool_name,
                        schema_version=execution.schema_version,
                        call_index=call_count,
                        tool_result_source=execution.response_source,
                        step_id=step.step_id,
                        decision_chain_step_ids=list(step.decision_chain_step_ids),
                    )
                )
                call_count += 1
                latest_context = (
                    f'{tool.name} '
                    f'{canonical_json_text(arguments, context="tool arguments")}\n'
                    f'{execution.content}'
                )
                continue

            raise ValueError(f'unsupported configured step kind {step.kind.value!r}')

        final_turn = turns[-1]
        if (
            final_turn.role is not ConversationTurnRole.ASSISTANT
            or final_turn.tool_calls
            or final_turn.answer is None
        ):
            raise ValueError('multi-turn final answer is missing')
        return _MultiTurnDialogue(
            turns=turns,
            graph_evidence=cumulative_graph_evidence,
            retrieved_evidence_count=retrieved_evidence_count,
            final_think=final_turn.think,
            final_answer=final_turn.answer,
            clarification_evaluations=clarification_evaluations,
            turn_validations=turn_validations,
        )

    async def _configured_multi_turn_think(
        self,
        *,
        request: GenerationRequest,
        step: MultiTurnStep,
        question: str,
        scenario_context: str,
        evidence_context: str,
        evidence: list[EvidenceRef],
        previous_turns: list[DatasetConversationTurn],
        turn_index: int,
        phase: Literal['intermediate', 'final'],
        think_template: str | None,
        think_prompt_version: str | None,
        stage_parameters: dict[str, Any],
        validation_config: _MultiTurnValidationConfig,
    ) -> tuple[str | None, GenerationStageProvenance | None, dict[str, Any] | None]:
        if not request.include_think:
            return None, None, None
        if think_template is None or think_prompt_version is None:
            raise ValueError('think template and version are required when enabled')
        think_prompt = _configured_multi_turn_turn_prompt(
            think_template,
            step=step,
            question=question,
            scenario=scenario_context,
            evidence=evidence_context,
            previous_turns=previous_turns,
            turn_index=turn_index,
            phase=phase,
        )
        think, think_validation = await self._validated_multi_turn_think(
            prompt=think_prompt,
            evidence=evidence,
            config=validation_config,
        )
        return (
            think,
            GenerationStageProvenance(
                model_id=self.model_id,
                prompt_version=think_prompt_version,
                parameters=dict(stage_parameters),
            ),
            think_validation,
        )

    async def _retrieve(self, group_id: str, query: str, *, limit: int) -> list[EvidenceRef]:
        evidence: list[EvidenceRef] = []
        episode_references: dict[str, EvidenceRef | None] = {}
        looked_up_episode_ids: set[str] = set()
        connected_episode_ids: set[str] = set()
        self._check_cancelled()
        query_vector = await business_query_vector(
            self.graphiti,
            group_id,
            query,
            allowed_corpus_ids=self.allowed_corpus_ids,
        )
        self._check_cancelled()
        for candidate_limit in authorization_search_candidate_limits(limit):
            evidence, saturated = await self._retrieve_candidates(
                group_id,
                query,
                limit=limit,
                candidate_limit=candidate_limit,
                episode_references=episode_references,
                looked_up_episode_ids=looked_up_episode_ids,
                connected_episode_ids=connected_episode_ids,
                query_vector=query_vector,
            )
            if not saturated:
                break
        return evidence

    async def _retrieve_candidates(
        self,
        group_id: str,
        query: str,
        *,
        limit: int,
        candidate_limit: int,
        query_vector: list[float] | None = None,
        episode_references: dict[str, EvidenceRef | None] | None = None,
        looked_up_episode_ids: set[str] | None = None,
        connected_episode_ids: set[str] | None = None,
    ) -> tuple[list[EvidenceRef], bool]:
        if episode_references is None:
            episode_references = {}
        if looked_up_episode_ids is None:
            looked_up_episode_ids = set()
        if connected_episode_ids is None:
            connected_episode_ids = set()
        self._check_cancelled()
        search_kwargs: dict[str, Any] = {
            'group_ids': [group_id],
            'query': query,
            'scope': [SearchScope.edges, SearchScope.episodes],
            'limit': candidate_limit,
        }
        if query_vector is not None:
            search_kwargs['query_vector'] = query_vector
        result = await self.graphiti.search(**search_kwargs)
        self._check_cancelled()
        scoped_edges = [edge for edge in result.edges if edge.group_id == group_id]
        episodes_by_id = {episode.uuid: episode for episode in result.episodes}
        for episode_id, episode in episodes_by_id.items():
            if episode_id not in episode_references:
                episode_references[episode_id] = self._verified_episode_reference(episode, group_id)
        relation_episode_ids = list(
            dict.fromkeys(
                episode_id
                for edge in scoped_edges
                for episode_id in normalize_episode_ids(edge.episodes)
            )
        )
        missing_episode_ids = [
            episode_id
            for episode_id in relation_episode_ids
            if episode_id not in episodes_by_id
            and episode_id not in episode_references
            and episode_id not in looked_up_episode_ids
        ]
        if missing_episode_ids:
            loaded = await self._load_missing_episodes(group_id, missing_episode_ids)
            looked_up_episode_ids.update(missing_episode_ids)
            for episode_id in missing_episode_ids:
                episode = loaded.get(episode_id)
                if episode is not None:
                    episode_references[episode_id] = self._verified_episode_reference(
                        episode, group_id
                    )
        self._check_cancelled()
        verified = {
            episode_id: reference
            for episode_id, reference in episode_references.items()
            if reference is not None
        }
        evidence: list[EvidenceRef] = []
        edge_ids = [edge.uuid for edge in scoped_edges]
        reviews = self.business_repository.get_graph_relation_reviews(group_id, edge_ids)
        corrections = get_corrections(self.business_repository, group_id, edge_ids)
        accepted_edge_ids: set[str] = set()
        for edge in scoped_edges:
            if len(accepted_edge_ids) >= limit:
                break
            episode_ids = normalize_episode_ids(edge.episodes)
            if not episode_ids or any(episode_id not in verified for episode_id in episode_ids):
                continue
            source_refs = [verified[episode_id] for episode_id in episode_ids]
            correction = corrections.get(edge.uuid)
            raw_evidence_sha256 = relation_evidence_hash(
                edge.fact,
                source_refs,
                graph_scope=group_id,
                edge_uuid=edge.uuid,
                edge_name=edge.name,
                source_node_uuid=edge.source_node_uuid,
                target_node_uuid=edge.target_node_uuid,
            )
            try:
                source_node_uuid, target_node_uuid = effective_endpoints(
                    correction,
                    raw_evidence_sha256=raw_evidence_sha256,
                    source_node_uuid=edge.source_node_uuid,
                    target_node_uuid=edge.target_node_uuid,
                )
            except CorrectionConflict:
                continue
            if not correction_dependencies_valid(
                correction,
                graph_scope=group_id,
                document_store=self.document_store,
                allowed_corpus_ids=self.allowed_corpus_ids,
            ):
                continue
            review = reviews.get(edge.uuid)
            correction_revision = correction.revision if correction is not None else 0
            if relation_review_blocks_evidence(
                edge.fact,
                source_refs,
                review,
                graph_scope=group_id,
                edge_uuid=edge.uuid,
                edge_name=edge.name,
                source_node_uuid=source_node_uuid,
                target_node_uuid=target_node_uuid,
                expected_correction_revision=correction_revision,
            ):
                continue
            self._record_relation_evidence_snapshot(
                _AcceptedRelationSnapshot(
                    graph_scope=group_id,
                    edge_uuid=edge.uuid,
                    revision=correction_revision,
                    document_ids=correction_document_ids(correction),
                    review_fingerprint=relation_evidence_hash(
                        edge.fact,
                        source_refs,
                        graph_scope=group_id,
                        edge_uuid=edge.uuid,
                        edge_name=edge.name,
                        source_node_uuid=source_node_uuid,
                        target_node_uuid=target_node_uuid,
                    ),
                )
            )
            source = source_refs[0]
            evidence.append(
                EvidenceRef(
                    kind='graph_edge',
                    source_id=edge.uuid,
                    document_id=source.document_id,
                    source_title=source.source_title,
                    author=source.author,
                    source_url=source.source_url,
                    authorization_note=source.authorization_note,
                    usage_note=source.usage_note,
                    page_start=source.page_start,
                    page_end=source.page_end,
                    source_locators=source.source_locators,
                    excerpt=edge.fact[:10_000],
                    file_sha256=source.file_sha256,
                    chunk_id=source.chunk_id,
                    chunk_sha256=source.chunk_sha256,
                    parser_version=source.parser_version,
                    chunking_strategy_version=source.chunking_strategy_version,
                    enrichment_model_ids=source.enrichment_model_ids,
                    episode_source_ids=tuple(reference.source_id for reference in source_refs),
                    relation_name=edge.name,
                    source_node_uuid=source_node_uuid,
                    target_node_uuid=target_node_uuid,
                )
            )
            evidence.extend(source_refs)
            accepted_edge_ids.add(edge.uuid)
        connected_episode_ids.update(
            episode_id
            for edge in scoped_edges
            for episode_id in normalize_episode_ids(edge.episodes)
        )
        standalone_episode_count = 0
        seen_standalone_episode_ids: set[str] = set()
        for episode in result.episodes:
            episode_id = episode.uuid
            if episode_id in seen_standalone_episode_ids:
                continue
            seen_standalone_episode_ids.add(episode_id)
            reference = verified.get(episode_id)
            if reference is None or episode_id in connected_episode_ids:
                continue
            evidence.append(reference)
            standalone_episode_count += 1
            if standalone_episode_count >= limit:
                break
        unique: dict[tuple[str, str], EvidenceRef] = {}
        for ref in evidence:
            unique[(ref.kind, ref.source_id)] = ref
        returned_episode_ids = {episode.uuid for episode in result.episodes}
        returned_edge_ids = {edge.uuid for edge in scoped_edges}
        edge_saturated = (
            len(returned_edge_ids) >= candidate_limit and len(accepted_edge_ids) < limit
        )
        episode_saturated = (
            len(returned_episode_ids) >= candidate_limit
            and standalone_episode_count < limit
            and len(accepted_edge_ids) < limit
        )
        saturated = edge_saturated or episode_saturated
        return list(unique.values()), saturated

    async def _load_missing_episodes(self, group_id: str, episode_ids: list[str]) -> dict[str, Any]:
        loaded: dict[str, Any] = {}
        ordered_ids = list(dict.fromkeys(episode_ids))
        for batch_start in range(0, len(ordered_ids), _EPISODE_SOURCE_LOOKUP_BATCH_SIZE):
            batch_ids = ordered_ids[batch_start : batch_start + _EPISODE_SOURCE_LOOKUP_BATCH_SIZE]
            self._check_cancelled()
            try:
                episodes: list[Any] = await self.graphiti.nodes.episode.get_by_uuids(
                    batch_ids, group_id=group_id
                )
            except NodeNotFoundError:
                episodes = []
            self._check_cancelled()
            requested_ids = set(batch_ids)
            for episode in episodes or []:
                episode_id = getattr(episode, 'uuid', None)
                if episode_id not in requested_ids:
                    continue
                if getattr(episode, 'group_id', None) != group_id:
                    continue
                loaded[episode_id] = episode
        return loaded

    def _verified_episode_reference(self, episode: Any, group_id: str) -> EvidenceRef | None:
        return verified_episode_reference(
            episode,
            document_store=self.document_store,
            graph_scope=group_id,
            allowed_corpus_ids=self.allowed_corpus_ids,
        )

    def _existing_scope_sample_questions(self, graph_scope: str) -> list[tuple[str, str]]:
        """Collect existing scoped sample questions with stable sample references.

        Every status is compared because a question that already exists in the
        dataset is a duplicate regardless of its review outcome. Only samples with
        a persisted graph scope and evidence are considered, so legacy rows whose
        scope cannot be verified are skipped rather than compared across scopes.

        When the caller is corpus-restricted, the minimum authorization boundary
        is the same one the sample list and export visibility use: every direct
        evidence document plus every current and pinned relation correction
        dependency must resolve to an allowed corpus in the document store before
        its question is used. Samples whose corpus cannot be verified are skipped.
        Scenario-field evidence carries no corpus, so such samples are scoped by
        graph only. Samples from other graph scopes or corpora therefore neither
        block a generated question nor reveal that they exist.

        When the document store shares the business SQLite database, the sample
        query prefilters direct document sources so out-of-scope rows are never
        hydrated; correction dependencies are still verified in Python. Custom
        document stores keep the fail-closed in-memory verification path.
        """

        if self.allowed_corpus_ids is None:
            samples = self.sample_repository.list(
                graph_scopes={graph_scope},
                require_graph_scope=True,
                require_evidence=True,
            )
            return [(sample.sample_id, sample.question) for sample in samples]
        samples = self.sample_repository.list(
            graph_scopes={graph_scope},
            allowed_corpus_ids=self.allowed_corpus_ids,
            filter_document_sources=document_sources_share_sqlite(
                self.document_store, self.business_repository
            ),
            require_document_group_match=True,
            require_graph_scope=True,
            require_evidence=True,
        )
        document_corpora: dict[str, tuple[str | None, str | None]] = {}
        return [
            (sample.sample_id, sample.question)
            for sample in samples
            if self._sample_corpus_authorized(sample, graph_scope, document_corpora)
        ]

    def _existing_scope_questions(self, graph_scope: str) -> list[str]:
        return [question for _, question in self._existing_scope_sample_questions(graph_scope)]

    def _sample_corpus_authorized(
        self,
        sample: DatasetSample,
        graph_scope: str,
        document_corpora: dict[str, tuple[str | None, str | None]],
    ) -> bool:
        if self.allowed_corpus_ids is None:
            return True
        document_ids: list[str] = []
        for reference in sample.evidence:
            if reference.kind == 'scenario_field':
                continue
            if reference.document_id is None:
                return False
            document_ids.append(reference.document_id)
        try:
            document_ids.extend(sample_correction_document_ids(sample, self.business_repository))
            pinned = pinned_correction_document_ids(sample)
        except ValueError:
            return False
        if pinned:
            document_ids.extend(pinned)
        for document_id in document_ids:
            cached = document_corpora.get(document_id)
            if cached is None:
                document = self.document_store.get(document_id)
                cached = (
                    (None, None)
                    if document is None
                    else (
                        getattr(document, 'group_id', None),
                        getattr(document, 'corpus_id', None),
                    )
                )
                document_corpora[document_id] = cached
            group_id, corpus_id = cached
            if group_id != graph_scope or corpus_id not in self.allowed_corpus_ids:
                return False
        return True

    def _validate_scope(
        self, task: DatasetTask, request: GenerationRequest
    ) -> tuple[ScenarioSnapshot, str]:
        if task.status is not TaskStatus.QUEUED:
            raise ValueError('task is not in a generation-ready state')
        if task.scenario_id != request.scenario_id:
            raise ValueError('scenario id does not match the task snapshot')
        if task.scenario_snapshot_version != request.scenario_snapshot_version:
            raise ValueError('scenario snapshot does not match the task')
        snapshot = self.business_repository.get_snapshot(
            task.scenario_id, task.scenario_snapshot_version
        )
        if snapshot is None:
            raise ValueError('task must reference an existing scenario snapshot')
        if snapshot.graph_scope != task.graph_scope:
            raise ValueError('scenario snapshot graph scope must match task graph scope')
        return snapshot, task.graph_scope


async def score_candidates(
    *,
    sample: DatasetSample,
    request: ScoreCandidatesRequest,
    llm_call: LLMCall,
    reward_model_version: str,
    teacher_scoring: Mapping[str, Any],
) -> DatasetSample:
    """Score candidates and persist exact reward, rubric, and teacher provenance links."""
    if sample.status in {DatasetStatus.APPROVED, DatasetStatus.REJECTED}:
        raise ValueError('approved or rejected samples cannot be rescored')
    dimension_names = list(request.rubric.dimensions)
    expected_dimensions = set(dimension_names)
    weights = request.rubric.weights or {name: 1.0 for name in dimension_names}
    if set(weights) != expected_dimensions:
        raise ValueError('rubric weights must match all rubric dimensions')
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError('rubric weights must be finite and non-negative')
    total_weight = sum(weights.values())
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError('rubric weights must have a positive total')
    normalized_weights = {name: weights[name] / total_weight for name in dimension_names}
    completion_ids = [candidate.completion_id for candidate in request.candidates]
    if len(completion_ids) != len(set(completion_ids)):
        raise ValueError('completion_id values must be unique')
    normalized_teacher_scoring = validate_teacher_scoring_provenance(
        teacher_scoring,
        rubric_version=request.rubric.version,
        context=sample.sample_id,
        label='teacher_scoring',
        expected_model_id=reward_model_version,
        string_map=True,
    )
    scored_rubric = request.rubric.model_copy(update={'weights': normalized_weights})
    rubric_payload = scored_rubric.model_dump(mode='json')
    rubric_id = scored_rubric.rubric_id or scored_rubric.version
    rubric_hash = grpo_rubric_hash(rubric_payload)
    if scored_rubric.rubric_hash is not None and scored_rubric.rubric_hash != rubric_hash:
        raise ValueError('rubric_hash does not match the rubric content')
    prompt_text = grpo_prompt_text(sample)
    scored: list[CandidateCompletion] = []
    for candidate in request.candidates:
        result = _parse_score(
            await llm_call(_scoring_prompt(sample, request.rubric, candidate)), expected_dimensions
        )
        total = sum(
            result['dimensions'][name] * normalized_weights[name] for name in dimension_names
        )
        scored.append(
            CandidateCompletion(
                completion_id=candidate.completion_id,
                answer=candidate.answer,
                think=candidate.think,
                reward=RewardScore(
                    total=total,
                    dimensions=result['dimensions'],
                    rationale=result['rationale'],
                    reward_model_version=reward_model_version,
                    completion_id=candidate.completion_id,
                    prompt=prompt_text,
                    prompt_id=sample.sample_id,
                    rubric_id=rubric_id,
                    rubric_version=scored_rubric.version,
                    rubric_hash=rubric_hash,
                    teacher_scoring=normalized_teacher_scoring,
                    status=GRPO_REWARD_STATUS_VALID,
                ),
                reward_status=GRPO_REWARD_STATUS_VALID,
            )
        )
    return sample.model_copy(
        update={
            'rubric': scored_rubric,
            'completions': scored,
            'chosen': None,
            'rejected': None,
        }
    )


SCENARIO_FIELD_MAX_DEPTH = 64
SCENARIO_FIELD_MAX_PATH_LENGTH = 500
SCENARIO_FIELD_EXCERPT_LIMIT = 2_000
SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK = '…[truncated]'
SCENARIO_EVIDENCE_VERSION_V1 = 'snapshot-fields.v1'
SCENARIO_EVIDENCE_VERSION_V2 = 'snapshot-fields.v2'
SCENARIO_EVIDENCE_VERSION = SCENARIO_EVIDENCE_VERSION_V2
SCENARIO_EVIDENCE_VERSIONS = frozenset({SCENARIO_EVIDENCE_VERSION_V1, SCENARIO_EVIDENCE_VERSION_V2})
# '#' is the JSON Pointer URI fragment of the empty pointer, so it names the
# root value unambiguously. A child whose key is empty is '/', never '#'.
SCENARIO_ROOT_FIELD_PATH = '#'
_EXACT_JSON_STRING_CHUNK = 4_096


def _iter_exact_json_string(value: str) -> Iterator[str]:
    """Yield one JSON string literal exactly as ``json.dumps`` would, in bounded pieces.

    Escaping is context-free per character, so encoding fixed-size chunks and
    concatenating them is byte-identical to encoding the whole string while a
    caller that stops early never materializes the full literal.
    """

    yield '"'
    for start in range(0, len(value), _EXACT_JSON_STRING_CHUNK):
        chunk = value[start : start + _EXACT_JSON_STRING_CHUNK]
        yield json.dumps(chunk, ensure_ascii=False)[1:-1]
    yield '"'


def _iter_bounded_json_string(value: str) -> Iterator[str]:
    yield json.dumps(value[:SCENARIO_FIELD_EXCERPT_LIMIT], ensure_ascii=False)


def _iter_json_text(
    value: Any, *, encode_string: Callable[[str], Iterator[str]] = _iter_exact_json_string
) -> Iterator[str]:
    """Yield ``json.dumps(value, ensure_ascii=False)`` text piece by piece.

    The walk is an explicit stack machine: container children are pulled one at
    a time and strings are handed to ``encode_string``, so a consumer that stops
    early never materializes the full serialization of an arbitrarily large
    value and never recurses on nesting depth.
    """

    # Frames are ('raw', text), ('key', key), ('value', item),
    # ('dict_items', iterator, is_first) or ('list_items', iterator, is_first).
    stack: list[tuple[Any, ...]] = [('value', value)]
    while stack:
        frame = stack.pop()
        kind = frame[0]
        if kind == 'raw':
            yield frame[1]
        elif kind == 'key':
            yield from encode_string(str(frame[1]))
        elif kind == 'value':
            item = frame[1]
            if isinstance(item, dict):
                if not item:
                    yield '{}'
                    continue
                yield '{'
                stack.append(('raw', '}'))
                stack.append(
                    (
                        'dict_items',
                        iter(sorted(item.items(), key=lambda entry: str(entry[0]))),
                        True,
                    )
                )
            elif isinstance(item, list | tuple):
                if not item:
                    yield '[]'
                    continue
                yield '['
                stack.append(('raw', ']'))
                stack.append(('list_items', iter(item), True))
            elif isinstance(item, str):
                yield from encode_string(item)
            else:
                yield json.dumps(item, ensure_ascii=False)
        elif kind == 'dict_items':
            iterator, is_first = frame[1], frame[2]
            try:
                key, child = next(iterator)
            except StopIteration:
                continue
            if not is_first:
                yield ', '
            stack.append(('dict_items', iterator, False))
            stack.append(('value', child))
            stack.append(('raw', ': '))
            stack.append(('key', key))
        else:
            iterator, is_first = frame[1], frame[2]
            try:
                item = next(iterator)
            except StopIteration:
                continue
            if not is_first:
                yield ', '
            stack.append(('list_items', iterator, False))
            stack.append(('value', item))


def _bounded_scenario_excerpt(value: Any) -> str:
    """Serialize a scenario value up to the excerpt limit with a truncation mark."""

    limit = SCENARIO_FIELD_EXCERPT_LIMIT
    marker = SCENARIO_FIELD_EXCERPT_TRUNCATION_MARK
    pieces: list[str] = []
    size = 0
    for piece in _iter_json_text(value, encode_string=_iter_bounded_json_string):
        remaining = limit - size
        if len(piece) > remaining:
            pieces.append(piece[:remaining])
            return ''.join(pieces)[: limit - len(marker)] + marker
        pieces.append(piece)
        size += len(piece)
    return ''.join(pieces)


def scenario_field_source_id(snapshot: ScenarioSnapshot, field_path: str) -> str:
    """Return the stable identity of one scenario-field reference."""

    return (
        f'scenario-field:{snapshot.scenario_id}:{snapshot.snapshot_version}:'
        f'{_content_digest(field_path)}'
    )


def scenario_field_evidence(snapshot: ScenarioSnapshot) -> list[EvidenceRef]:
    """Return stable, exact references for every value supplied from a scenario snapshot.

    This is the ``snapshot-fields.v2`` writer. Traversal is iterative depth-first
    in sorted key order, so nested input cannot exhaust the Python stack. It
    stops descending at ``SCENARIO_FIELD_MAX_DEPTH`` or when a child field path
    would exceed the EvidenceRef path bound; the remaining subtree is then
    represented by one reference at the deepest exact path with a bounded,
    marked excerpt. Values that fit the excerpt limit serialize exactly as
    before. The root value is identified by ``SCENARIO_ROOT_FIELD_PATH`` ('#'),
    which is distinct from the '/' path of a child with an empty key.
    """

    references: list[EvidenceRef] = []
    pending: list[tuple[Any, str, int]] = [(snapshot.data, '', 0)]
    while pending:
        value, path, depth = pending.pop()
        if isinstance(value, dict) and value and depth < SCENARIO_FIELD_MAX_DEPTH:
            children = sorted(value.items(), key=lambda item: str(item[0]))
            child_paths = [
                (child, f'{path}/{str(key).replace("~", "~0").replace("/", "~1")}')
                for key, child in children
            ]
            if all(
                len(child_path) <= SCENARIO_FIELD_MAX_PATH_LENGTH for _, child_path in child_paths
            ):
                for child, child_path in reversed(child_paths):
                    pending.append((child, child_path, depth + 1))
                continue
        elif isinstance(value, list) and value and depth < SCENARIO_FIELD_MAX_DEPTH:
            last_path = f'{path}/{len(value) - 1}'
            if len(last_path) <= SCENARIO_FIELD_MAX_PATH_LENGTH:
                for index in range(len(value) - 1, -1, -1):
                    pending.append((value[index], f'{path}/{index}', depth + 1))
                continue

        field_path = path or SCENARIO_ROOT_FIELD_PATH
        references.append(
            EvidenceRef(
                kind='scenario_field',
                source_id=scenario_field_source_id(snapshot, field_path),
                field_path=field_path,
                excerpt=_bounded_scenario_excerpt(value),
            )
        )
    return references


def iter_legacy_scenario_field_values(data: Any) -> Iterator[tuple[str, Any]]:
    """Yield ``(field_path, value)`` exactly as the original ``snapshot-fields.v1`` writer.

    The root value is '/', every other path is the escaped JSON Pointer built by
    the original recursive walk, and a path longer than the evidence bound raises
    ``ValueError`` just as v1 did. Traversal is iterative so deep input cannot
    exhaust the stack; the caller turns the error into a validation failure
    instead of letting it escape.
    """

    pending: list[tuple[Any, str]] = [(data, '')]
    while pending:
        value, path = pending.pop()
        if isinstance(value, dict) and value:
            children = sorted(value.items(), key=lambda item: str(item[0]))
            for key, child in reversed(children):
                escaped = str(key).replace('~', '~0').replace('/', '~1')
                pending.append((child, f'{path}/{escaped}'))
            continue
        if isinstance(value, list) and value:
            for index in range(len(value) - 1, -1, -1):
                pending.append((value[index], f'{path}/{index}'))
            continue
        field_path = path or '/'
        if len(field_path) > SCENARIO_FIELD_MAX_PATH_LENGTH:
            raise ValueError('scenario snapshot contains a field path exceeding 500 characters')
        yield field_path, value


def scenario_field_excerpt_matches(value: Any, excerpt: str) -> bool:
    """Compare a stored v1 excerpt with the exact serialization, bounded by its length.

    The exact text is streamed and matched against the stored excerpt, stopping
    as soon as the two differ or the stored excerpt would be exceeded, so a
    mismatching huge value is never fully materialized.
    """

    size = 0
    limit = len(excerpt)
    for piece in _iter_json_text(value):
        if size + len(piece) > limit or not excerpt.startswith(piece, size):
            return False
        size += len(piece)
    return size == limit


def _scoring_prompt(sample: DatasetSample, rubric: Rubric, candidate: ScoringCandidateInput) -> str:
    return (
        '你是离线训练数据的教师评分模型。只根据给定 rubric、问题、场景信息和证据评价候选答案。'
        '每项维度输出 0 到 1 的数值，1 表示完全符合 rubric。不得补写答案或给出操作建议。'
        '仅返回 JSON 对象，包含 dimensions 对象和简短 rationale 字符串。\n'
        f'Rubric: {rubric.model_dump_json()}\n'
        f'Question: {sample.question}\n'
        f'Scenario: {sample.scenario_context}\n'
        f'Evidence: {_evidence_context(sample.evidence)}\n'
        f'Candidate answer: {candidate.answer}\n'
        f'Candidate think: {candidate.think or "(omitted)"}'
    )


def _parse_score(response: str, dimensions: set[str]) -> dict[str, Any]:
    content = re.sub(r'^```(?:json)?\s*|\s*```$', '', response.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError('teacher model returned invalid JSON') from error
    scores = parsed.get('dimensions') if isinstance(parsed, dict) else None
    rationale = parsed.get('rationale') if isinstance(parsed, dict) else None
    if not isinstance(scores, dict) or set(scores) != dimensions:
        raise ValueError('teacher model scores must match every rubric dimension')
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError('teacher model rationale must be non-empty text')
    normalized: dict[str, float] = {}
    for name, value in scores.items():
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError('teacher model dimension scores must be numeric')
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('teacher model dimension scores must be between 0 and 1')
        normalized[name] = float(value)
    return {'dimensions': normalized, 'rationale': rationale.strip()[:2_000]}


def _scenario_context(snapshot: ScenarioSnapshot) -> str:
    return json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True)


def _question_prompt(
    scenario: str, coverage_goals: list[str], question_count: int, evidence: list[EvidenceRef]
) -> str:
    return (
        '仅依据提供的场景信息和图谱证据，为当前覆盖目标生成训练样本问题。不要给出计划答案。'
        '将结果输出为 JSON 数组，每项为一个 question 字符串。问题必须可由证据解释。'
        '用户要求的是覆盖目标，不代表图谱覆盖已经穷尽。\n'
        f'目标数量：{question_count}\n覆盖目标：{json.dumps(coverage_goals, ensure_ascii=False)}\n'
        f'场景信息：{scenario}\n证据：{_evidence_context(evidence)}'
    )


def _question_refill_prompt(
    scenario: str,
    coverage_goal: str,
    question_count: int,
    evidence: list[EvidenceRef],
    uncovered_units: list[CoverageUnit],
) -> str:
    """Ask a bounded refill round to target uncovered verified relation units."""

    return (
        '仅依据提供的场景信息和图谱证据，为当前覆盖目标补充生成训练样本问题。不要给出计划答案。'
        '将结果输出为 JSON 数组，每项为一个 question 字符串。问题必须可由证据解释。'
        '这是有界补充轮次：只针对下列尚未覆盖的关系单元，生成与已覆盖内容不同的问题。\n'
        f'目标数量：{question_count}\n'
        f'覆盖目标：{json.dumps([coverage_goal], ensure_ascii=False)}\n'
        f'未覆盖关系单元：'
        f'{json.dumps([unit.label for unit in uncovered_units], ensure_ascii=False)}\n'
        f'场景信息：{scenario}\n证据：{_evidence_context(evidence)}'
    )


def _allocate_question_budget(question_count: int, goals: list[str]) -> dict[str, int]:
    base, remainder = divmod(question_count, len(goals))
    return {goal: base + int(index < remainder) for index, goal in enumerate(goals)}


# Fixed precedence for aggregate iteration stop reasons. A reached question
# budget describes a completed run first, then the hard provider bounds, and
# finally a goal allocation that ran out while relation units stayed
# uncovered. Per-goal reasons are recorded in a set, so this order, not goal
# processing order, decides the reported aggregate.
_ITERATION_STOP_PRECEDENCE = (
    'question_budget_exhausted',
    'candidate_attempt_budget_exhausted',
    'retry_budget_exhausted',
    'goal_question_budget_exhausted',
)


def _candidate_attempt_limit(request: GenerationRequest) -> int:
    """Return the explicit candidate attempt bound for one generation run.

    A policy without ``max_candidate_attempts`` is still bounded: every goal
    round asks for at most the remaining admitted budget, so
    ``question_count * max_rounds_per_goal`` is the natural ceiling. One-pass
    requests without a policy are bounded by ``question_count`` alone.
    """

    policy = request.coverage_iteration
    rounds = policy.max_rounds_per_goal if policy is not None else 1
    derived = request.question_count * rounds
    configured = policy.max_candidate_attempts if policy is not None else None
    return min(configured, derived) if configured is not None else derived


def _coverage_threshold_basis_points(threshold: float) -> int:
    # Thresholds are compared at 1/10000 precision with integer arithmetic, so a
    # ratio exactly on the configured threshold counts as met without float slop.
    # The decimal spelling of the configured value is rounded half up once.
    return int(
        (Decimal(str(threshold)) * COVERAGE_THRESHOLD_SCALE).quantize(
            Decimal(1), rounding=ROUND_HALF_UP
        )
    )


def _coverage_meets_threshold(covered: int, candidates: int, threshold: float) -> bool:
    if covered < 0 or candidates < 0:
        raise ValueError('coverage counts must be non-negative')
    if candidates == 0:
        return threshold <= 0
    return covered * COVERAGE_THRESHOLD_SCALE >= (
        _coverage_threshold_basis_points(threshold) * candidates
    )


@dataclass(frozen=True)
class _QueuedQuestion:
    """One admitted question bound to the provider call that produced it.

    ``evidence`` is the exact question-stage evidence sent to the provider,
    ``prompt_version`` is the prompt that produced the question, ``budget`` is
    that call's request bound (the historical goal budget for one-pass requests
    and the actual ask for bounded iteration rounds), and ``candidate_index``,
    ``round`` and ``question_sha256`` identify the candidate without storing its
    text in the report.
    """

    question: str
    evidence: list[EvidenceRef]
    prompt_version: str
    budget: int
    candidate_index: int
    round: int
    question_sha256: str


@dataclass(frozen=True)
class _QuestionSignature:
    text: str
    bigrams: frozenset[str]
    characters: Counter[str]
    numeric_expressions: tuple[tuple[str, ...], ...]


_QuestionSource = Literal['existing_sample', 'generated_question']


@dataclass(frozen=True)
class _KnownQuestion:
    signature: _QuestionSignature
    question_sha256: str
    source: _QuestionSource
    reference: str


_QUESTION_NUMERIC_SPAN = re.compile(r'[\d+\-*/×÷^=<>≤≥≠±%(). \t]+')
_QUESTION_EXPRESSION_TOKEN = re.compile(r'\d+(?:\.\d+)?|\.\d+|[+\-*/×÷^=<>≤≥≠±%()]')


def _question_signature(question: str) -> _QuestionSignature:
    normalized = unicodedata.normalize('NFKC', question).casefold().replace('−', '-')
    text = ''.join(character for character in normalized if character.isalnum())
    # Extract tokens before dropping whitespace and punctuation from the prose.
    # Adjacent tokens retain their order and grouping without joining spaced numbers.
    expressions = []
    for span in _QUESTION_NUMERIC_SPAN.finditer(normalized):
        tokens = _QUESTION_EXPRESSION_TOKEN.findall(span[0])
        if any(token[-1].isdecimal() for token in tokens):
            expressions.append(tuple(tokens))
    return _QuestionSignature(
        text=text,
        bigrams=frozenset(text[index : index + 2] for index in range(len(text) - 1)),
        characters=Counter(text),
        numeric_expressions=tuple(expressions),
    )


class _QuestionDeduplicator:
    """Compare generated questions against a history whose signatures are kept once.

    ``generate`` calls this for every coverage goal, so recomputing signatures
    for the whole history on each goal would grow quadratically with the number
    of existing and accepted questions. The policy selects a registered
    deterministic similarity scorer; the existing conservative guards remain.
    """

    def __init__(
        self,
        existing_questions: list[str] | None = None,
        *,
        existing_references: list[tuple[_QuestionSource, str]] | None = None,
        policy: QuestionSimilarityPolicy | None = None,
    ) -> None:
        existing = list(existing_questions or [])
        if existing_references is not None and len(existing_references) != len(existing):
            raise ValueError('existing question references must match existing questions')
        self.policy = policy or QuestionSimilarityPolicy()
        self._scorer = _registered_question_similarity_scorer(self.policy.method)
        references: list[tuple[_QuestionSource, str]] = (
            existing_references
            if existing_references is not None
            else [('existing_sample', f'existing:{index + 1}') for index in range(len(existing))]
        )
        self._seen = [
            _KnownQuestion(
                signature=_question_signature(question),
                question_sha256=_content_digest(question),
                source=source,
                reference=reference,
            )
            for question, (source, reference) in zip(existing, references, strict=True)
        ]

    def _clone(self) -> _QuestionDeduplicator:
        clone = _QuestionDeduplicator.__new__(_QuestionDeduplicator)
        clone.policy = self.policy
        clone._scorer = self._scorer
        clone._seen = list(self._seen)
        return clone

    def _match_known(
        self, signature: _QuestionSignature, history: list[_KnownQuestion]
    ) -> tuple[float, _KnownQuestion, Literal['exact_text', 'threshold_match']] | None:
        if not signature.text:
            return None
        for prior in history:
            similarity = _duplicate_similarity(
                signature,
                prior.signature,
                scorer=self._scorer,
                threshold=self.policy.threshold,
            )
            if similarity is None:
                continue
            reason: Literal['exact_text', 'threshold_match'] = (
                'exact_text' if signature.text == prior.signature.text else 'threshold_match'
            )
            return similarity, prior, reason
        return None

    def find_duplicate(
        self,
        question: str,
        *,
        candidate_index: int,
        goal: str,
        round_number: int,
    ) -> QuestionDuplicateMatch | None:
        signature = _question_signature(question)
        question_sha256 = _content_digest(question)
        if not signature.text:
            return QuestionDuplicateMatch(
                candidate_index=candidate_index,
                goal=goal,
                round=round_number,
                question_sha256=question_sha256,
                matched_source='empty_normalized_text',
                matched_reference=None,
                matched_question_sha256=None,
                similarity=0.0,
                reason='normalized_text_empty',
            )
        matched = self._match_known(signature, self._seen)
        if matched is None:
            return None
        similarity, prior, reason = matched
        return QuestionDuplicateMatch(
            candidate_index=candidate_index,
            goal=goal,
            round=round_number,
            question_sha256=question_sha256,
            matched_source=prior.source,
            matched_reference=prior.reference,
            matched_question_sha256=prior.question_sha256,
            similarity=round(similarity, 6),
            reason=reason,
        )

    def deduplicate(self, questions: list[str]) -> tuple[list[str], int]:
        working = self._clone()
        unique: list[str] = []
        duplicate_count = 0
        for question in questions:
            signature = _question_signature(question)
            if not signature.text or working._match_known(signature, working._seen) is not None:
                duplicate_count += 1
                continue
            working._seen.append(
                _KnownQuestion(
                    signature=signature,
                    question_sha256=_content_digest(question),
                    source='generated_question',
                    reference=f'raw:{len(working._seen) + 1}',
                )
            )
            unique.append(question)
        return unique, duplicate_count

    def remember(
        self,
        questions: list[str],
        *,
        references: list[str] | None = None,
    ) -> None:
        if references is not None and len(references) != len(questions):
            raise ValueError('question references must match remembered questions')
        for index, question in enumerate(questions):
            self._seen.append(
                _KnownQuestion(
                    signature=_question_signature(question),
                    question_sha256=_content_digest(question),
                    source='generated_question',
                    reference=(
                        references[index]
                        if references is not None
                        else f'generated:{len(self._seen) + 1}'
                    ),
                )
            )


def _unique_questions(
    questions: list[str],
    *,
    existing_questions: list[str] | None = None,
    policy: QuestionSimilarityPolicy | None = None,
) -> tuple[list[str], int]:
    return _QuestionDeduplicator(existing_questions, policy=policy).deduplicate(questions)


def _duplicate_similarity(
    left: _QuestionSignature,
    right: _QuestionSignature,
    *,
    scorer: Callable[[Any, Any], float],
    threshold: float,
) -> float | None:
    """Apply the conservative guards and return a matching similarity score."""

    if not left.text or not right.text:
        return None
    if left.numeric_expressions != right.numeric_expressions:
        return None
    if left.text == right.text:
        return 1.0
    if sum(left.characters.values()) <= sum(right.characters.values()):
        shorter, longer = left.characters, right.characters
    else:
        shorter, longer = right.characters, left.characters
    if any(count > longer[character] for character, count in shorter.items()):
        return None
    shorter_length = min(len(left.text), len(right.text))
    longer_length = max(len(left.text), len(right.text))
    # Require comparable lengths even when repeated bigrams make the sets similar.
    if 2 * shorter_length / (shorter_length + longer_length) < threshold:
        return None
    score = scorer(left, right)
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise ValueError('question similarity method returned an invalid score')
    normalized_score = float(score)
    if not math.isfinite(normalized_score) or not 0 <= normalized_score <= 1:
        raise ValueError('question similarity method returned an invalid score')
    return normalized_score if normalized_score >= threshold else None


def _questions_duplicate(
    left: _QuestionSignature,
    right: _QuestionSignature,
    *,
    method: str = QUESTION_SIMILARITY_METHOD,
    threshold: float = QUESTION_DUPLICATE_THRESHOLD,
) -> bool:
    """Decide whether two questions express the same request.

    Matches must preserve numeric expressions. Near matches may only add
    characters to the shorter question. Paraphrases with different wording may
    be missed, while filler variants above the similarity threshold are merged.
    """

    if not left.text or not right.text:
        return left.text == right.text
    return (
        _duplicate_similarity(
            left,
            right,
            scorer=_registered_question_similarity_scorer(method),
            threshold=threshold,
        )
        is not None
    )


def _char_bigram_sequence_similarity(left: _QuestionSignature, right: _QuestionSignature) -> float:
    if left.text == right.text:
        return 1.0
    if left.bigrams and right.bigrams:
        bigram_overlap = len(left.bigrams & right.bigrams) / len(left.bigrams | right.bigrams)
    else:
        bigram_overlap = 0.0
    if bigram_overlap >= QUESTION_DUPLICATE_THRESHOLD:
        return bigram_overlap
    # SequenceMatcher stays meaningful for very short questions where bigram
    # overlap collapses, while the caller's guards keep distinct facts apart.
    sequence_overlap = SequenceMatcher(None, left.text, right.text, autojunk=False).ratio()
    return max(bigram_overlap, sequence_overlap)


def _question_similarity(
    left: _QuestionSignature,
    right: _QuestionSignature,
    *,
    method: str = QUESTION_SIMILARITY_METHOD,
) -> float:
    if left.text == right.text:
        return 1.0
    shorter_length = min(len(left.text), len(right.text))
    longer_length = max(len(left.text), len(right.text))
    # Require comparable lengths even when repeated bigrams make the sets similar.
    if 2 * shorter_length / (shorter_length + longer_length) < QUESTION_DUPLICATE_THRESHOLD:
        return 0.0
    scorer = _registered_question_similarity_scorer(method)
    score = scorer(left, right)
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise ValueError('question similarity method returned an invalid score')
    normalized_score = float(score)
    if not math.isfinite(normalized_score) or not 0 <= normalized_score <= 1:
        raise ValueError('question similarity method returned an invalid score')
    return normalized_score


_QUESTION_SIMILARITY_SCORERS[QUESTION_SIMILARITY_METHOD] = _char_bigram_sequence_similarity


@dataclass(frozen=True)
class _MultiTurnDialogue:
    turns: list[DatasetConversationTurn]
    graph_evidence: list[EvidenceRef]
    retrieved_evidence_count: int
    final_think: str | None
    final_answer: str
    clarification_evaluations: list[ClarificationEvaluation]
    turn_validations: list[dict[str, Any]]


@dataclass(frozen=True)
class _MultiTurnValidationConfig:
    answer_template: str
    answer_template_version: str
    think_template: str | None
    think_template_version: str | None
    include_think: bool
    scenario_id: str
    scenario_version: str
    scenario_snapshot_id: str
    scenario_context: str
    scenario_evidence_version: str


def _clarification_trigger_prompt_payload(trigger: ClarificationTrigger) -> dict[str, Any]:
    return {
        'trigger_id': trigger.trigger_id,
        'kind': trigger.kind.value,
        'reason': trigger.reason,
        'pending_fields': list(trigger.pending_fields),
        'predicate': trigger.predicate.value,
        'field_path': trigger.field_path,
        'match_terms': list(trigger.match_terms),
    }


def _multi_turn_previous_message(turn: DatasetConversationTurn) -> dict[str, Any]:
    message: dict[str, Any] = {
        'turn_index': turn.turn_index,
        'role': turn.role.value,
    }
    if turn.question is not None:
        message['question'] = turn.question
    if turn.think is not None:
        message['think'] = turn.think
    if turn.answer is not None:
        message['answer'] = turn.answer
    if turn.content is not None:
        message['content'] = turn.content
    return message


def _multi_turn_turn_prompt(
    template: str,
    *,
    question: str,
    scenario: str,
    evidence: str,
    previous_turns: list[DatasetConversationTurn],
    turn_index: int,
    phase: Literal['intermediate', 'final', 'clarification'],
    think: str | None = None,
    clarification: ClarificationTrigger | None = None,
) -> str:
    prompt = _template_prompt(template, question, scenario, evidence, think=think)
    previous_messages = [_multi_turn_previous_message(turn) for turn in previous_turns]
    if previous_messages:
        prompt += '\n先前对话（按顺序）：\n' + json.dumps(previous_messages, ensure_ascii=False)
    if phase == 'clarification':
        if clarification is None:
            raise ValueError('clarification prompt requires a clarification trigger')
        prompt += (
            f'\n多轮任务：当前为第 {turn_index} 轮 assistant 澄清/确认提问。'
            '待澄清字段：'
            + json.dumps(_clarification_trigger_prompt_payload(clarification), ensure_ascii=False)
            + '。请仅向用户提出澄清或确认问题，不要给出最终回答。'
        )
    elif phase == 'final':
        prompt += f'\n多轮任务：当前为第 {turn_index} 轮最终 assistant 回答。请给出最终回答。'
    else:
        prompt += (
            f'\n多轮任务：当前为第 {turn_index} 轮 assistant 中间回应。'
            '请给出阶段性回应，不要结束任务。'
        )
    return prompt


def _clarification_simulator_prompt(
    template: str,
    *,
    trigger: ClarificationTrigger,
    question: str,
    scenario: str,
    evidence: str,
    previous_turns: list[DatasetConversationTurn],
) -> str:
    prompt = (
        '你是离线训练数据中的合成用户模拟器，仅用于构造受控训练对话；你不是实际用户。'
        '只能依据给定触发条件、场景和证据给出简短澄清或确认响应，不得补造事实。\n'
        f'模拟器模板内容：\n{template}\n'
        '澄清触发条件：'
        + json.dumps(_clarification_trigger_prompt_payload(trigger), ensure_ascii=False)
        + f'\n问题：\n{question}\n场景信息：\n{scenario}\n图谱证据：\n{evidence}'
    )
    previous_messages = [_multi_turn_previous_message(turn) for turn in previous_turns]
    if previous_messages:
        prompt += '\n先前对话（按顺序）：\n' + json.dumps(previous_messages, ensure_ascii=False)
    return prompt


def _is_nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _require_configured_step_evidence(step: MultiTurnStep, evidence: list[EvidenceRef]) -> None:
    if step.evidence_required and not evidence:
        raise ValueError(
            f'configured multi-turn step {step.step_id!r} requires at least one evidence reference'
        )


def _configured_previous_message(turn: DatasetConversationTurn) -> dict[str, Any]:
    message: dict[str, Any] = {
        'turn_index': turn.turn_index,
        'role': turn.role.value,
    }
    if turn.step_id is not None:
        message['step_id'] = turn.step_id
    if turn.question is not None:
        message['question'] = turn.question
    if turn.think is not None:
        message['think'] = turn.think
    if turn.answer is not None:
        message['answer'] = turn.answer
    if turn.content is not None:
        message['content'] = turn.content
    if turn.tool_calls:
        message['tool_calls'] = [call.model_dump(mode='json') for call in turn.tool_calls]
    if turn.tool_call_id is not None:
        message['tool_call_id'] = turn.tool_call_id
        message['tool_name'] = turn.tool_name
        message['schema_version'] = turn.schema_version
        message['call_index'] = turn.call_index
        if turn.tool_result_source is not None:
            message['tool_result_source'] = turn.tool_result_source.model_dump(mode='json')
    return message


def _configured_previous_messages(
    turns: list[DatasetConversationTurn], available_context: list[AvailableContext]
) -> list[dict[str, Any]]:
    contexts = set(available_context)
    if AvailableContext.HISTORY in contexts:
        return [
            _configured_previous_message(turn)
            for turn in turns
            if turn.role is not ConversationTurnRole.SYSTEM
        ]
    messages: list[dict[str, Any]] = []
    for turn in turns:
        if turn.role is ConversationTurnRole.TOOL and AvailableContext.TOOL_RESULTS in contexts:
            messages.append(_configured_previous_message(turn))
    return messages


def _configured_step_payload(step: MultiTurnStep) -> dict[str, Any]:
    return {
        'step_id': step.step_id,
        'kind': step.kind.value,
        'purpose': step.purpose,
        'available_context': [context.value for context in step.available_context],
        'evidence_required': step.evidence_required,
        'allowed_roles': [role.value for role in step.allowed_roles],
        'continue_condition': step.continue_condition,
        'stop_condition': step.stop_condition,
        'tool_name': step.tool_name,
        'decision_chain_step_ids': list(step.decision_chain_step_ids),
    }


def _configured_multi_turn_turn_prompt(
    template: str,
    *,
    step: MultiTurnStep,
    question: str,
    scenario: str,
    evidence: str,
    previous_turns: list[DatasetConversationTurn],
    turn_index: int,
    phase: Literal['intermediate', 'final'],
    think: str | None = None,
) -> str:
    contexts = set(step.available_context)
    if step.evidence_required:
        prompt = (
            '输出内容用于离线训练数据制备。只能使用提供的证据与场景信息，不得补造事实。'
            '本步骤要求使用提供的证据。\n'
        )
    else:
        prompt = (
            '输出内容用于离线训练数据制备。不得补造事实；如提供证据与场景信息，'
            '只能使用提供的证据与场景信息。本步骤不要求提供证据。\n'
        )
    prompt += f'模板版本内容：\n{template}\n'
    if AvailableContext.QUESTION in contexts:
        prompt += f'问题：\n{question}\n'
    if AvailableContext.SCENARIO in contexts:
        prompt += f'场景信息：\n{scenario}\n'
    if AvailableContext.EVIDENCE in contexts:
        prompt += f'图谱证据：\n{evidence}'
    prompt += '\n配置步骤：' + json.dumps(_configured_step_payload(step), ensure_ascii=False)
    system_messages: list[str] = []
    for turn in previous_turns:
        if (
            turn.role is ConversationTurnRole.SYSTEM
            and isinstance(turn.content, str)
            and _is_nonblank(turn.content)
        ):
            system_messages.append(turn.content)
    if system_messages:
        prompt += '\n系统配置（必须遵守）：\n' + '\n'.join(system_messages)
    previous_messages = _configured_previous_messages(previous_turns, step.available_context)
    if previous_messages:
        prompt += '\n先前对话（按顺序）：\n' + json.dumps(previous_messages, ensure_ascii=False)
    if step.kind is MultiTurnStepKind.TOOL_CALL:
        prompt += (
            f'\n多轮任务：当前为第 {turn_index} 轮 assistant 工具调用步骤。'
            f'步骤目的：{step.purpose}。继续条件：{step.continue_condition}。'
            f'终止条件：{step.stop_condition}。'
        )
    elif phase == 'final':
        prompt += (
            f'\n多轮任务：当前为第 {turn_index} 轮最终 assistant 回答。'
            f'步骤目的：{step.purpose}。'
            f'终止条件：{step.stop_condition}。请给出最终回答。'
        )
    else:
        prompt += (
            f'\n多轮任务：当前为第 {turn_index} 轮 assistant 中间回应。'
            f'步骤目的：{step.purpose}。'
            f'继续条件：{step.continue_condition}。请给出阶段性回应，不要结束任务。'
        )
    if think is not None:
        prompt += f'\n思维过程字段：\n{think}'
    return prompt


def _multi_turn_tool_call_prompt(
    template: str,
    *,
    tool: MultiTurnTool,
    step: MultiTurnStep,
    question: str,
    scenario: str,
    evidence: str,
    previous_turns: list[DatasetConversationTurn],
    turn_index: int,
) -> str:
    prompt = _configured_multi_turn_turn_prompt(
        template,
        step=step,
        question=question,
        scenario=scenario,
        evidence=evidence,
        previous_turns=previous_turns,
        turn_index=turn_index,
        phase='intermediate',
    )
    schema_payload = {
        'name': tool.name,
        'schema_version': tool.schema_version,
        'description': tool.description,
        'parameters_schema': tool.parameters_schema,
        'response_schema': tool.response_schema,
    }
    prompt += (
        '\n工具调用输出要求：仅返回一个 JSON 对象，格式为 {"arguments": <符合参数 schema 的 JSON 对象>}，'
        '不得输出额外说明文本。该调用仅用于离线训练数据，不会执行任何外部工具。\n'
        '工具声明：' + json.dumps(schema_payload, ensure_ascii=False, sort_keys=True)
    )
    return prompt


def _parse_tool_call_response(content: str, *, expected_tool: str) -> dict[str, Any]:
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', content.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError('multi-turn tool-call model returned invalid JSON') from error
    if not isinstance(parsed, dict):
        raise ValueError('multi-turn tool-call model must return a JSON object')
    unknown = set(parsed) - {'arguments', 'parameters', 'tool_name', 'name'}
    if unknown:
        raise ValueError(
            f'multi-turn tool-call model returned unexpected field {sorted(unknown)[0]!r}'
        )
    if 'tool_name' in parsed and 'name' in parsed and parsed['tool_name'] != parsed['name']:
        raise ValueError('multi-turn tool-call model returned conflicting tool names')
    if (
        'arguments' in parsed
        and 'parameters' in parsed
        and parsed['arguments'] != parsed['parameters']
    ):
        raise ValueError('multi-turn tool-call model returned conflicting arguments')
    tool_name = parsed.get('tool_name', parsed.get('name'))
    if tool_name is not None and tool_name != expected_tool:
        raise ValueError('multi-turn tool-call model returned unexpected tool_name')
    arguments = parsed.get('arguments', parsed.get('parameters'))
    if not isinstance(arguments, dict):
        raise ValueError('multi-turn tool-call model arguments must be a JSON object')
    return arguments


def _tool_schema_signature(tool: ConversationToolDefinition) -> str:
    return json.dumps(
        {
            'name': tool.name,
            'schema_version': tool.schema_version,
            'description': tool.description,
            'parameters_schema': tool.parameters_schema,
            'response_schema': tool.response_schema,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )


@dataclass(frozen=True)
class _SimulatedToolExecution:
    tool_name: str
    schema_version: str
    arguments: dict[str, Any]
    content: str
    response_source: ToolResultSource
    graph_scope: str
    scenario_snapshot_id: str


class LocalSimulatedToolExecutor:
    """Deterministic local executor for declared training tool snapshots.

    The executor only reads the tool declarations bound to the current request
    and returns each declaration's controlled ``simulated_response`` and
    ``response_source``. It performs no network, subprocess, filesystem, or
    external business-system calls and refuses undeclared tools, mismatched
    schema versions, malformed arguments, and malformed responses.
    """

    def __init__(
        self,
        tools: list[MultiTurnTool],
        *,
        graph_scope: str,
        scenario_snapshot_id: str,
    ) -> None:
        if not _is_nonblank(graph_scope):
            raise ValueError('local simulated tool executor requires graph_scope')
        if not _is_nonblank(scenario_snapshot_id):
            raise ValueError('local simulated tool executor requires scenario_snapshot_id')
        names = [tool.name for tool in tools]
        if len(set(names)) != len(names):
            raise ValueError('local simulated tool executor tool names must be unique')
        self.graph_scope = graph_scope
        self.scenario_snapshot_id = scenario_snapshot_id
        self._tools = {tool.name: tool for tool in tools}

    def declared_tool(self, name: str) -> MultiTurnTool | None:
        return self._tools.get(name)

    def execute(
        self,
        *,
        tool_name: str,
        call_index: int,
        arguments: dict[str, Any],
        schema_version: str | None = None,
    ) -> _SimulatedToolExecution:
        if isinstance(call_index, bool) or not isinstance(call_index, int) or call_index < 0:
            raise ValueError('local simulated tool call_index must be a non-negative integer')
        tool = self._tools.get(tool_name)
        if tool is None:
            raise ValueError(
                f'multi-turn tool call references undeclared local simulated tool {tool_name!r}'
            )
        if schema_version is not None and schema_version != tool.schema_version:
            raise ValueError('multi-turn tool call schema_version does not match the declaration')
        try:
            validate_tool_payload(
                arguments,
                tool.parameters_schema,
                context=f'tool {tool.name} call arguments',
            )
        except ToolSchemaError as error:
            raise ValueError(f'multi-turn tool call arguments are invalid: {error}') from error
        try:
            validate_tool_payload(
                tool.simulated_response,
                tool.response_schema,
                context=f'tool {tool.name} simulated response',
            )
        except ToolSchemaError as error:
            raise ValueError(f'multi-turn tool simulated response is invalid: {error}') from error
        return _SimulatedToolExecution(
            tool_name=tool.name,
            schema_version=tool.schema_version,
            arguments=dict(arguments),
            content=canonical_json_text(
                tool.simulated_response,
                context=f'tool {tool.name} simulated response',
            ),
            response_source=tool.response_source,
            graph_scope=self.graph_scope,
            scenario_snapshot_id=self.scenario_snapshot_id,
        )


def _enabled_think_template_values(request: GenerationRequest) -> tuple[str, str]:
    if request.think_template is None or request.think_template_version is None:
        raise ValueError('think template and version are required when include_think is enabled')
    return request.think_template, request.think_template_version


def _answer_template_text(request: GenerationRequest) -> str:
    if request.answer_template is None:
        raise ValueError('answer_template is required')
    return request.answer_template


def _template_prompt(
    template: str,
    question: str,
    scenario: str,
    evidence: str,
    *,
    think: str | None = None,
) -> str:
    rendered_template = render_generation_template(
        template,
        question=question,
        scenario=scenario,
        evidence=evidence,
        think=think,
    )
    prompt = (
        '输出内容用于离线训练数据制备。'
        '只能使用提供的证据与场景信息，不得补造事实。\n'
        f'模板版本内容：\n{rendered_template}\n问题：\n{question}\n'
        f'场景信息：\n{scenario}\n图谱证据：\n{evidence}'
    )
    if think is not None:
        prompt += f'\n思维过程字段：\n{think}'
    return prompt


def _evidence_context(evidence: list[EvidenceRef]) -> str:
    return json.dumps([item.model_dump(mode='json') for item in evidence], ensure_ascii=False)


def _content_digest(content: str) -> str:
    return content_digest(content)


def _evidence_digest(evidence: list[EvidenceRef]) -> str:
    return evidence_digest(evidence)


def _source_key(reference: EvidenceRef) -> str:
    return source_key(reference)


def _merge_evidence_sources(*groups: list[EvidenceRef]) -> list[EvidenceRef]:
    """Return an ordered union keyed by kind/source_id, rejecting conflicts."""
    merged: list[EvidenceRef] = []
    seen: dict[tuple[str, str], EvidenceRef] = {}
    for group in groups:
        for reference in group:
            key = (reference.kind, reference.source_id)
            existing = seen.get(key)
            if existing is None:
                seen[key] = reference
                merged.append(reference)
            elif existing != reference:
                raise ValueError(
                    f'conflicting evidence content for source {_source_key(reference)}'
                )
    return merged


def _stage_source_record(
    evidence: list[EvidenceRef],
    *,
    prompt_version: str,
    goal: str | None = None,
    budget: int | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        'prompt_version': prompt_version,
        'source_keys': [_source_key(reference) for reference in evidence],
        'source_sha256': _evidence_digest(evidence),
    }
    if goal is not None:
        record['goal'] = goal
    if budget is not None:
        record['budget'] = budget
    return record


def _coverage_units(graph_scope: str, evidence: list[EvidenceRef]) -> list[CoverageUnit]:
    units: dict[str, CoverageUnit] = {}
    for reference in evidence:
        if reference.kind != 'graph_edge':
            continue
        unit_id = f'graph_edge:{reference.source_id}'
        units[unit_id] = CoverageUnit(
            unit_id=unit_id,
            unit_type='graph_edge',
            graph_scope=graph_scope,
            source_id=reference.source_id,
            label=reference.excerpt,
            evidence_source_ids=sorted(set(reference.episode_source_ids)),
            evidence_ref_sha256=_evidence_digest([reference]),
        )
    return [units[unit_id] for unit_id in sorted(units)]


def _coverage_dimension_inventories(
    goals: list[str],
    goal_evidence: dict[str, list[EvidenceRef]],
    candidate_units_by_id: dict[str, CoverageUnit],
    covered_unit_ids: set[str],
) -> tuple[list[RelationTypeCoverage], list[SourceCoverage]]:
    """Summarize only the existing authorized configured-goal candidate units.

    Relation types come from verified edge ``relation_name`` values and sources
    come from the primary verified ``document_id`` already present on candidate
    evidence. Missing identities are omitted rather than inferred, and both
    inventories are bounded by the existing candidate unit set.
    """

    metadata: dict[str, tuple[str | None, str | None]] = {}
    for goal in goals:
        for reference in goal_evidence[goal]:
            if reference.kind != 'graph_edge':
                continue
            unit_id = f'graph_edge:{reference.source_id}'
            if unit_id not in candidate_units_by_id:
                continue
            metadata[unit_id] = (reference.relation_name, reference.document_id)

    relation_buckets: dict[str, set[str]] = {}
    source_buckets: dict[str, set[str]] = {}
    for unit_id in sorted(candidate_units_by_id):
        relation_name, document_id = metadata.get(unit_id, (None, None))
        if isinstance(relation_name, str) and relation_name.strip():
            relation_buckets.setdefault(relation_name, set()).add(unit_id)
        if isinstance(document_id, str) and document_id.strip():
            source_buckets.setdefault(document_id, set()).add(unit_id)

    def build_entries(
        buckets: dict[str, set[str]],
    ) -> list[tuple[str, list[str], list[str], list[str]]]:
        entries: list[tuple[str, list[str], list[str], list[str]]] = []
        for key in sorted(buckets):
            candidate_ids = sorted(buckets[key])
            covered_ids = sorted(set(candidate_ids).intersection(covered_unit_ids))
            uncovered_ids = sorted(set(candidate_ids).difference(covered_unit_ids))
            entries.append((key, candidate_ids, covered_ids, uncovered_ids))
        return entries

    relation_type_coverage = [
        RelationTypeCoverage(
            relation_type=key,
            candidate_unit_ids=candidate_ids,
            covered_unit_ids=covered_ids,
            uncovered_unit_ids=uncovered_ids,
            candidate_unit_count=len(candidate_ids),
            covered_unit_count=len(covered_ids),
            uncovered_unit_count=len(uncovered_ids),
        )
        for key, candidate_ids, covered_ids, uncovered_ids in build_entries(relation_buckets)
    ]
    source_coverage = [
        SourceCoverage(
            document_id=key,
            candidate_unit_ids=candidate_ids,
            covered_unit_ids=covered_ids,
            uncovered_unit_ids=uncovered_ids,
            candidate_unit_count=len(candidate_ids),
            covered_unit_count=len(covered_ids),
            uncovered_unit_count=len(uncovered_ids),
        )
        for key, candidate_ids, covered_ids, uncovered_ids in build_entries(source_buckets)
    ]
    return relation_type_coverage, source_coverage


def _parse_question_entries(response: str) -> list[Any]:
    """Return raw question entries without type validation or blank filtering.

    The bounded iteration path charges every inspected entry to its attempt
    budget before filtering, so blanks and non-text entries must stay visible.
    Malformed JSON and non-array replies remain provider errors.
    """

    content = response.strip()
    content = re.sub(r'^```(?:json)?\s*|\s*```$', '', content, flags=re.IGNORECASE)
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError('question-generation model returned invalid JSON') from error
    if isinstance(parsed, dict):
        parsed = parsed.get('questions')
    if not isinstance(parsed, list):
        raise ValueError('question-generation model must return a JSON array of questions')
    return parsed


def _parse_questions(response: str) -> list[str]:
    questions: list[str] = []
    for value in _parse_question_entries(response):
        if not isinstance(value, str):
            raise ValueError('question-generation model questions must be text')
        question = value.strip()
        if question:
            questions.append(question)
    return questions


def _safe_error(error: Exception) -> str:
    return classify_generation_failure(error).public_message()
