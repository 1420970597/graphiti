from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from collections.abc import Mapping
from contextlib import suppress
from typing import Annotated, Any, Literal, TypeGuard
from uuid import UUID

from business_core.clarification import (
    CLARIFICATION_CONTRACT_VERSION,
    ClarificationEvaluation,
    ClarificationTrigger,
    UserTurnSourceKind,
    clarification_context_update,
    evaluate_clarification_trigger,
    resolve_scenario_field_path,
    scenario_field_text,
)
from business_core.datasets import (
    LLAMAFACTORY_TRAINER_PROJECTION_SCHEMA_VERSION,
    MULTI_TURN_STEP_SCHEMA_VERSION,
    ConversationTurnRole,
    DatasetBudgetExceeded,
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    DpoExporter,
    GrpoExporter,
    LlamaFactoryDpoExporter,
    LlamaFactorySftExporter,
    SftAlpacaExporter,
    SftShareGptExporter,
    conversation_metadata_validation_errors,
    dataset_export_schema_version,
    duplicate_training_content_groups,
    duplicate_training_content_message,
    export_selection_mode_error,
    iter_jsonl_export_records,
    project_llamafactory_trainer_zip,
    validate_dpo_preference,
    validate_export_content,
    validate_export_sample_format,
    validate_export_sample_limits,
    validate_export_selection_format,
    validate_sample,
)
from business_core.documents import EvidenceRef
from business_core.tool_schemas import ToolSchemaError, canonical_json_text
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from graph_service.business.answer_validation import answer_validation_errors
from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    BusinessRole,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import DocumentStore, StoredDocument
from graph_service.business.documents_router import DocumentStoreDep, ModelCallAdmissionDep
from graph_service.business.evidence_packages import (
    EVIDENCE_PACKAGE_BINDING_INVALID,
    EVIDENCE_PACKAGE_MISSING,
    EvidencePackageError,
    EvidencePackageStore,
    read_evidence_package_reference,
    sample_evidence_package_errors,
)
from graph_service.business.export_limits import (
    EXPORT_HYDRATION_BATCH_BYTES,
    EXPORT_SELECTION_BATCH_SIZE,
    MAX_EXPORT_ARTIFACT_BYTES,
    MAX_EXPORT_SAMPLES,
    MAX_EXPORT_SELECTION_BYTES,
)
from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportQuotaExceededError,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.generation import (
    CONFIGURED_STEP_PROVENANCE_MODEL_ID,
    GENERATION_REQUEST_UNVERIFIABLE_ERROR,
    QUESTION_PROMPT_VERSION,
    QUESTION_REFILL_PROMPT_VERSION,
    SCENARIO_EVIDENCE_VERSION_V1,
    SCENARIO_EVIDENCE_VERSION_V2,
    SCENARIO_EVIDENCE_VERSIONS,
    STAGE_SOURCES_VERSION,
    TOOL_CALL_PROMPT_VERSION,
    BoundedGenerationRequest,
    DatasetSampleConflictError,
    DatasetSamplePayloadTooLarge,
    DatasetSampleRepository,
    ExportRequest,
    GenerationModelParameters,
    GenerationRequestConflictError,
    OpenAICompatibleGenerator,
    SampleReview,
    ScoreCandidatesRequest,
    _content_digest,
    _evidence_digest,
    _source_key,
    _tool_schema_signature,
    document_sources_share_sqlite,
    generation_request_identity_payload,
    has_unverifiable_generation_stop_reason,
    iter_legacy_scenario_field_values,
    pinned_correction_dependency_errors,
    pinned_correction_document_ids,
    resolve_generation_request_templates,
    sample_correction_dependency_errors,
    sample_correction_document_ids,
    scenario_field_evidence,
    scenario_field_excerpt_matches,
    scenario_field_source_id,
    score_candidates,
    validate_generation_enqueue_request,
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
    ActiveResourceConflictError,
    ActorQuotaExceededError,
    IdempotencyConflictError,
    QueueCapacityExceededError,
    SQLiteJobQueue,
)
from graph_service.business.jobs_router import (
    JobQueueDep,
    JobResponse,
    job_response,
    validate_idempotency_key_header,
)
from graph_service.business.model_admission import (
    MODEL_CALL_STALE_DETAIL,
    ModelCallAdmissionError,
    ModelCallReplay,
    admission_rejection,
    content_digest,
    model_request_hash,
)
from graph_service.business.models import DatasetTask, ScenarioSnapshot, utc_now
from graph_service.business.provenance import (
    EVIDENCE_DECLARATION_FIELDS,
    normalize_episode_ids,
    verified_stored_episode_reference,
)
from graph_service.business.provider_config import (
    PROVIDER_CONFIG_INVALID_ERROR,
    ProviderConfigInvalidError,
    bind_provider_config,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import BusinessRepositoryDep
from graph_service.business.sample_regeneration import (
    SampleRegenerationError,
    create_regeneration_task,
    plan_regeneration,
    require_regeneration_provider_binding,
    verified_generation_ownership,
    verify_return_for_regeneration,
)
from graph_service.business.sample_returns import (
    SAMPLE_RETURN_ALREADY_RETURNED_DETAIL,
    SAMPLE_RETURN_KEY_REUSED_DETAIL,
    SAMPLE_RETURN_LINEAGE_DETAIL,
    SAMPLE_RETURN_LINEAGE_METADATA_KEY,
    SAMPLE_RETURN_PROVENANCE_DETAIL,
    SAMPLE_RETURN_REASON_DETAIL,
    SAMPLE_RETURN_REASON_MAX_LENGTH,
    SAMPLE_RETURN_REGENERATION_CHILD_EXISTS_DETAIL,
    SAMPLE_RETURN_REGENERATION_JOB_CONFLICT_DETAIL,
    SAMPLE_RETURN_REGENERATION_NOT_RETURNED_DETAIL,
    SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL,
    SAMPLE_RETURN_STATUS_DETAIL,
    GenerationOwnership,
    SampleReturnReceipt,
    SampleReturnRecord,
    SampleReturnStore,
    build_return_input_manifest,
    freeze_return_manifest,
    legacy_sample_return_request_key,
    new_sample_return_id,
    regeneration_idempotency_key,
    regeneration_task_id,
    sample_return_request_key,
    sample_return_request_sha256,
)
from graph_service.business.sample_revision import (
    SAMPLE_REVISION_INVALID_DETAIL,
    SAMPLE_REVISION_REQUIRED_DETAIL,
    SAMPLE_REVISION_STALE_DETAIL,
    SampleRevisionInvalid,
    SampleRevisionRequired,
    dataset_sample_revision,
    parse_if_match,
    sample_revision_etag,
)
from graph_service.business.secret_provider import environment_secret_provider
from graph_service.business.source_policy import disabled_export_sources
from graph_service.config import ZepEnvDep
from graph_service.zep_graphiti import ZepGraphitiDep

router = APIRouter(
    prefix='/api/v1', tags=['generation'], dependencies=[Depends(get_business_principal)]
)


def get_dataset_sample_repository(
    business_repository: BusinessRepositoryDep,
) -> DatasetSampleRepository:
    return DatasetSampleRepository(business_repository)


DatasetSampleRepositoryDep = Annotated[
    DatasetSampleRepository, Depends(get_dataset_sample_repository)
]


def get_dataset_export_repository(
    business_repository: BusinessRepositoryDep,
) -> DatasetExportRepository:
    return DatasetExportRepository(business_repository)


DatasetExportRepositoryDep = Annotated[
    DatasetExportRepository, Depends(get_dataset_export_repository)
]

SAMPLE_READ_ROLES = ('reviewer', 'data_preparer', 'data_admin', 'system_admin', 'read_only')
MAX_EXPORT_PREVIEW_ISSUES = 100
EXPORT_ESTIMATE_SEMANTICS = (
    'Bytes are estimated from each eligible sample serialized on its own, plus JSONL '
    'line separators. JSONL estimates equal the artifact size; ZIP and Parquet estimates '
    'sum per-sample containers, so they differ from one shared container. The value is '
    'capped at the artifact byte limit and the formal export re-measures the real artifact.'
)


class DatasetExportSampleIssue(BaseModel):
    sample_id: str
    errors: list[str] = Field(default_factory=list, max_length=20)
    warnings: list[str] = Field(default_factory=list, max_length=20)


class ExportScenarioSnapshotOption(BaseModel):
    model_config = ConfigDict(frozen=True)

    scenario_id: str
    scenario_version: str


class DatasetExportOptions(BaseModel):
    model_config = ConfigDict(frozen=True)

    approved_total: int = Field(ge=0)
    tasks: list[str] = Field(default_factory=list)
    tasks_total: int = Field(ge=0)
    tasks_truncated: bool = False
    sample_ids: list[str] = Field(default_factory=list)
    sample_ids_total: int = Field(ge=0)
    sample_ids_truncated: bool = False
    scenario_snapshots: list[ExportScenarioSnapshotOption] = Field(default_factory=list)
    scenario_snapshots_total: int = Field(ge=0)
    scenario_snapshots_truncated: bool = False
    coverage_units: list[str] = Field(default_factory=list)
    coverage_units_total: int = Field(ge=0)
    coverage_units_truncated: bool = False
    corpus_ids: list[str] = Field(default_factory=list)
    corpus_ids_total: int = Field(ge=0)
    corpus_ids_truncated: bool = False
    graph_scopes: list[str] = Field(default_factory=list)
    graph_scopes_total: int = Field(ge=0)
    graph_scopes_truncated: bool = False
    limit: int = Field(ge=1)
    any_truncated: bool = False


class DatasetExportPreview(BaseModel):
    format: str
    schema_version: str
    trainer_only: bool = False
    matching_approved_sample_count: int
    eligible_sample_count: int
    invalid_sample_count: int
    sample_issues: list[DatasetExportSampleIssue] = Field(default_factory=list, max_length=100)
    sample_issues_truncated: bool = False
    warnings: list[str] = Field(default_factory=list, max_length=20)
    sample_limit: int = MAX_EXPORT_SAMPLES
    artifact_byte_limit: int = MAX_EXPORT_ARTIFACT_BYTES
    selection_truncated: bool = False
    estimated_artifact_bytes: int = 0
    artifact_estimate_exceeds_limit: bool = False
    artifact_estimate_kind: Literal['jsonl_exact', 'container_approximation'] = 'jsonl_exact'
    artifact_estimate_semantics: str = EXPORT_ESTIMATE_SEMANTICS


class ExportPreflightUnavailable(RuntimeError):
    pass


class ExportArtifactTooLarge(RuntimeError):
    pass


def _dataset_schema_version(
    format_name: str, samples: list[DatasetSample] | tuple[DatasetSample, ...] = ()
) -> str:
    return dataset_export_schema_version(format_name, samples)


def _required_correction_document_ids(
    sample: DatasetSample,
    business_repository: BusinessRepository,
) -> tuple[str, ...] | None:
    try:
        current = sample_correction_document_ids(sample, business_repository)
        pinned = pinned_correction_document_ids(sample)
    except ValueError:
        return None
    document_ids = set(current)
    if pinned:
        document_ids.update(pinned)
    return tuple(sorted(document_ids))


def _sample_source_documents(
    sample: DatasetSample,
    document_store: DocumentStore,
    business_repository: BusinessRepository | None = None,
) -> dict[str, StoredDocument] | None:
    documents: dict[str, StoredDocument] = {}
    for reference in sample.evidence:
        if reference.kind == 'scenario_field':
            continue
        if reference.document_id is None:
            return None
        document = document_store.get(reference.document_id)
        if document is None:
            return None
        documents[reference.document_id] = document
    if business_repository is not None:
        dependency_document_ids = _required_correction_document_ids(sample, business_repository)
        if dependency_document_ids is None:
            return None
        for document_id in dependency_document_ids:
            if document_id in documents:
                continue
            document = document_store.get(document_id)
            if document is None:
                return None
            documents[document_id] = document
    return documents


def _source_document_manifest_metadata(
    document_store: DocumentStore, document_id: str
) -> dict[str, str] | None:
    """Project one source document onto the manifest fields an export records.

    The stored document can carry pages, chunks, and integrity details that are
    far larger than the manifest. Returning only this projection keeps the full
    document alive for one lookup instead of for the whole export.
    """

    document = document_store.get(document_id)
    if document is None:
        return None
    return {
        'document_id': document.document_id,
        'corpus_id': document.corpus_id,
        'graph_scope': document.group_id,
        'title': document.title,
        'author': getattr(document, 'author', ''),
        'source_url': getattr(document, 'source_url', ''),
        'authorization_note': getattr(document, 'authorization_note', ''),
        'usage_note': getattr(document, 'usage_note', ''),
        'file_sha256': document.file_sha256,
        'parser_version': document.parser_version,
        'chunking_strategy_version': document.chunking_strategy_version,
    }


def _sample_export_visible(
    sample: DatasetSample,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepository,
) -> bool:
    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str) or not graph_scope.strip():
        return False
    if not principal.can_access_all_scopes and (
        not principal.graph_scopes or graph_scope not in principal.graph_scopes
    ):
        return False
    if not sample.evidence:
        return False
    documents = _sample_source_documents(sample, document_store, business_repository)
    if documents is None:
        return False
    return principal.can_access_all_scopes or not any(
        principal.corpus_ids is None or document.corpus_id not in principal.corpus_ids
        for document in documents.values()
    )


def _sample_matches_corpora(
    sample: DatasetSample,
    requested_corpora: set[str],
    document_store: DocumentStore,
    business_repository: BusinessRepository,
) -> bool:
    if not requested_corpora:
        return True
    documents = _sample_source_documents(sample, document_store, business_repository)
    if not documents:
        return False
    return all(document.corpus_id in requested_corpora for document in documents.values())


async def _matching_export_samples(
    request: ExportRequest,
    *,
    repository: DatasetSampleRepository,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStore,
    principal: BusinessPrincipal,
    graphiti: ZepGraphitiDep,
    max_samples: int | None = None,
) -> tuple[list[DatasetSample], bool]:
    """Select authorized approved samples in bounded hydration batches.

    Returns the visible samples, at most ``max_samples`` of them, and whether
    more matching samples were left out. Selection walks one stable ordered
    keyset of the sample table instead of OFFSET across fresh SELECTs, so
    approvals that change between pages can neither skip nor duplicate the
    remaining survivors. Stored payloads are hydrated one at a time from a
    byte-bounded buffer, and the selected working set is capped by
    ``MAX_EXPORT_SELECTION_BYTES`` so the 1,000-row bound is not the only
    limit on memory.
    """

    if max_samples is not None and max_samples < 1:
        raise ValueError('max_samples must be positive')
    del graphiti
    if request.review_status is not None and request.review_status is not DatasetStatus.APPROVED:
        raise HTTPException(
            status_code=422,
            detail='only approved samples can be exported; review_status must be approved',
        )
    sample_ids = set(request.sample_ids)
    requested_corpora = set(request.corpus_ids)
    for corpus_id in requested_corpora:
        require_corpus_scope(principal, corpus_id)
    requested_graph_scopes = set(request.graph_scopes)
    for graph_scope in requested_graph_scopes:
        require_graph_scope(principal, graph_scope)
    can_access_all_scopes = principal.can_access_all_scopes
    allowed_graph_scopes = None if can_access_all_scopes else set(principal.graph_scopes or set())
    allowed_corpus_ids = None if can_access_all_scopes else set(principal.corpus_ids or set())
    document_corpus_ids = allowed_corpus_ids
    if requested_corpora:
        document_corpus_ids = (
            set(requested_corpora)
            if document_corpus_ids is None
            else document_corpus_ids.intersection(requested_corpora)
        )
    requested_units = set(request.coverage_units)
    filter_document_sources = document_sources_share_sqlite(document_store, business_repository)

    def matches_post_filters(sample: DatasetSample) -> bool:
        if sample.status is not DatasetStatus.APPROVED:
            return False
        if sample_ids and sample.sample_id not in sample_ids:
            return False
        if request.sample_id_start is not None and sample.sample_id < request.sample_id_start:
            return False
        if request.sample_id_end is not None and sample.sample_id > request.sample_id_end:
            return False
        if requested_graph_scopes and sample.metadata.get('graph_scope') not in (
            requested_graph_scopes
        ):
            return False
        if request.scenario_id is not None and sample.scenario_id != str(request.scenario_id):
            return False
        if request.scenario_snapshot_version is not None and sample.scenario_version != str(
            request.scenario_snapshot_version
        ):
            return False
        if requested_units and not requested_units.intersection(sample.coverage_units):
            return False
        if not _sample_export_visible(sample, principal, document_store, business_repository):
            return False
        return _sample_matches_corpora(
            sample, requested_corpora, document_store, business_repository
        )

    selected: list[DatasetSample] = []
    selected_bytes = 0
    truncated = False
    try:
        for sample, payload_bytes in repository.iter_list(
            task_id=request.task_id,
            status=DatasetStatus.APPROVED,
            sample_ids=request.sample_ids or None,
            sample_id_start=request.sample_id_start,
            sample_id_end=request.sample_id_end,
            scenario_id=str(request.scenario_id) if request.scenario_id is not None else None,
            scenario_version=(
                str(request.scenario_snapshot_version)
                if request.scenario_snapshot_version is not None
                else None
            ),
            coverage_units=set(request.coverage_units) if request.coverage_units else None,
            graph_scopes=requested_graph_scopes or None,
            allowed_graph_scopes=allowed_graph_scopes,
            allowed_corpus_ids=document_corpus_ids,
            filter_document_sources=filter_document_sources,
            require_graph_scope=True,
            require_evidence=True,
            batch_rows=EXPORT_SELECTION_BATCH_SIZE,
            batch_bytes=EXPORT_HYDRATION_BATCH_BYTES,
        ):
            if not matches_post_filters(sample):
                continue
            try:
                validate_export_sample_limits(sample)
            except DatasetValidationError as error:
                raise DatasetSamplePayloadTooLarge(
                    'stored dataset sample exceeds the supported export resource bounds'
                ) from error
            if max_samples is not None and len(selected) >= max_samples:
                truncated = True
                break
            selected_bytes += payload_bytes
            if selected_bytes > MAX_EXPORT_SELECTION_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        'matching approved samples exceed the export working set; '
                        'narrow the export filters'
                    ),
                )
            selected.append(sample)
    except DatasetSamplePayloadTooLarge as error:
        raise HTTPException(
            status_code=413,
            detail='stored dataset samples exceed the export working set; contact an administrator',
        ) from error
    return selected, truncated


def _production_code_version() -> tuple[str | None, str | None]:
    configured = os.getenv('BUSINESS_CODE_VERSION') or os.getenv('VCS_REF')
    version = configured.strip() if configured else None
    if not version or version.casefold() == 'unknown':
        return None, 'production code version must be explicitly configured and cannot be unknown'
    return version, None


GenerationStageName = Literal['question', 'think', 'answer']


def _is_nonblank_text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _is_generation_stage_name(value: object) -> TypeGuard[GenerationStageName]:
    return value in ('question', 'think', 'answer')


DEFAULT_COVERAGE_GOAL = 'scenario-relevant graph evidence'


def _stage_source_validation_errors(
    sample: DatasetSample, *, include_answer_validation: bool = True
) -> list[str]:
    metadata = sample.metadata
    answer_errors = answer_validation_errors(sample) if include_answer_validation else []
    has_version = 'stage_sources_version' in metadata
    has_sources = 'stage_sources' in metadata
    if not has_version and not has_sources:
        return answer_errors
    if has_version != has_sources:
        return ['stage source provenance marker is incomplete', *answer_errors][:20]
    if metadata.get('stage_sources_version') != STAGE_SOURCES_VERSION:
        return ['stage_sources_version is unknown or unsupported', *answer_errors][:20]
    stage_sources_payload = metadata.get('stage_sources')
    if not isinstance(stage_sources_payload, Mapping):
        return ['stage_sources metadata must be an object', *answer_errors][:20]
    stage_sources = dict(stage_sources_payload)

    errors: list[str] = []
    scenario_evidence_version = metadata.get('scenario_evidence_version')
    if not isinstance(scenario_evidence_version, str) or (
        scenario_evidence_version not in SCENARIO_EVIDENCE_VERSIONS
    ):
        errors.append('stage source sample must bind supported scenario evidence')
    include_think = metadata.get('include_think')
    include_think_valid = isinstance(include_think, bool)
    if not include_think_valid:
        errors.append('stage source metadata must declare a boolean include_think')

    expected_stage_prompt_versions: dict[str, frozenset[str]] = {
        'question': frozenset({QUESTION_PROMPT_VERSION, QUESTION_REFILL_PROMPT_VERSION}),
    }
    for stage, version_field, snapshot_field in (
        ('think', 'think_template_version', 'think_template_snapshot'),
        ('answer', 'answer_template_version', 'answer_template_snapshot'),
    ):
        version = metadata.get(version_field)
        snapshot = metadata.get(snapshot_field)
        if (
            stage == 'think'
            and include_think is False
            and version_field not in metadata
            and snapshot_field not in metadata
        ):
            continue
        if version_field not in metadata or not _is_nonblank_text(version):
            errors.append(f'stage source metadata {version_field} is missing or invalid')
            continue
        if snapshot_field not in metadata or not _is_nonblank_text(snapshot):
            errors.append(f'stage source metadata {snapshot_field} is missing or invalid')
            continue
        # Legacy include_think=false samples may retain both template fields; validate them.
        if stage == 'think' and include_think is False:
            continue
        expected_stage_prompt_versions[stage] = frozenset(
            {f'{version}.{hashlib.sha256(snapshot.encode()).hexdigest()}'}
        )

    expected_stages: set[str] | None = None
    if include_think_valid:
        expected_stages = (
            {'question', 'think', 'answer'} if include_think else {'question', 'answer'}
        )
        if set(stage_sources) != expected_stages:
            errors.append('stage_sources keys must match the configured generation stages')
        if set(sample.provenance.generation_stages) != expected_stages:
            errors.append('generation stages must match the include_think policy')
    elif set(stage_sources) != set(sample.provenance.generation_stages):
        errors.append('stage_sources keys must match generation stages')

    def stage_fields(stage_name: GenerationStageName) -> tuple[object, object]:
        stage_value = sample.provenance.generation_stages.get(stage_name)
        if isinstance(stage_value, Mapping):
            return stage_value.get('prompt_version'), stage_value.get('model_id')
        return (
            getattr(stage_value, 'prompt_version', None),
            getattr(stage_value, 'model_id', None),
        )

    for stage in sample.provenance.generation_stages:
        stage_prompt_version, stage_model_id = stage_fields(stage)
        expected_prompt_versions = expected_stage_prompt_versions.get(stage)
        if expected_prompt_versions is None:
            errors.append(f'generation stage {stage} is unsupported')
            continue
        if stage_prompt_version not in expected_prompt_versions:
            errors.append(f'{stage} generation stage prompt_version does not match metadata')
        if stage_model_id != sample.provenance.model_id:
            errors.append(f'{stage} generation stage model_id does not match provenance')

    if include_think_valid and all(
        stage in expected_stage_prompt_versions
        for stage in (('question', 'think', 'answer') if include_think else ('question', 'answer'))
    ):
        question_stage_prompt, _ = stage_fields('question')
        expected_prompt_version = (
            question_stage_prompt
            if isinstance(question_stage_prompt, str)
            else QUESTION_PROMPT_VERSION
        )
        if include_think:
            think_stage_prompt, _ = stage_fields('think')
            expected_prompt_version += f';think.{think_stage_prompt}'
        answer_stage_prompt, _ = stage_fields('answer')
        expected_prompt_version += f';answer.{answer_stage_prompt}'
        if sample.provenance.prompt_version != expected_prompt_version:
            errors.append('sample prompt_version does not match generation metadata')

    if include_think_valid:
        if include_think:
            if not _is_nonblank_text(sample.think):
                errors.append('sample think field is required when include_think is enabled')
        elif sample.think is not None:
            errors.append('sample think field must be omitted when include_think is disabled')

    coverage_goals = metadata.get('coverage_goals')
    coverage_goals_valid = (
        isinstance(coverage_goals, list)
        and all(_is_nonblank_text(goal) for goal in coverage_goals)
        and len(coverage_goals) == len(set(coverage_goals))
    )
    if not coverage_goals_valid:
        errors.append('stage source metadata coverage_goals is missing or invalid')

    graph_evidence = [
        reference for reference in sample.evidence if reference.kind != 'scenario_field'
    ]
    records_by_key: dict[str, EvidenceRef] = {}
    for reference in graph_evidence:
        key = _source_key(reference)
        if key in records_by_key:
            errors.append(f'graph evidence contains duplicate source key {key}')
            continue
        records_by_key[key] = reference

    allowed_stage_fields: dict[GenerationStageName, set[str]] = {
        'question': {'prompt_version', 'source_keys', 'source_sha256', 'goal', 'budget'},
        'think': {'prompt_version', 'source_keys', 'source_sha256'},
        'answer': {'prompt_version', 'source_keys', 'source_sha256'},
    }
    parsed_stage_keys: dict[str, list[str]] = {}
    for stage, record in stage_sources.items():
        if not _is_generation_stage_name(stage):
            errors.append(f'stage_sources contains unsupported stage {stage}')
            continue
        if not isinstance(record, Mapping):
            errors.append(f'stage_sources.{stage} must be an object')
            continue
        if set(record) != allowed_stage_fields[stage]:
            errors.append(f'stage_sources.{stage} has missing or unexpected fields')
            continue
        prompt_version = record.get('prompt_version')
        if not _is_nonblank_text(prompt_version):
            errors.append(f'stage_sources.{stage}.prompt_version is missing or invalid')
        else:
            expected_prompt_versions = expected_stage_prompt_versions.get(stage)
            if (
                expected_prompt_versions is not None
                and prompt_version not in expected_prompt_versions
            ):
                errors.append(f'stage_sources.{stage}.prompt_version does not match metadata')
            stage_prompt, _ = stage_fields(stage)
            if stage_prompt is not None and prompt_version != stage_prompt:
                errors.append(
                    f'stage_sources.{stage}.prompt_version does not match generation stage'
                )

        source_keys = record.get('source_keys')
        if (
            not isinstance(source_keys, list)
            or not source_keys
            or any(not _is_nonblank_text(key) for key in source_keys)
        ):
            errors.append(f'stage_sources.{stage}.source_keys are missing or invalid')
        elif len(source_keys) != len(set(source_keys)):
            errors.append(f'stage_sources.{stage}.source_keys contain duplicates')
        else:
            parsed_stage_keys[stage] = source_keys
            if any(key not in records_by_key for key in source_keys):
                errors.append(
                    f'stage_sources.{stage}.source_keys reference undeclared graph evidence'
                )
            else:
                restored = [records_by_key[key] for key in source_keys]
                source_sha256 = record.get('source_sha256')
                if not _is_nonblank_text(source_sha256) or source_sha256 != _evidence_digest(
                    restored
                ):
                    errors.append(
                        f'stage_sources.{stage}.source_sha256 does not match its evidence'
                    )

        if stage == 'question':
            goal = record.get('goal')
            if not _is_nonblank_text(goal):
                errors.append('stage_sources.question.goal is missing or invalid')
            elif coverage_goals_valid:
                if coverage_goals:
                    if goal not in coverage_goals:
                        errors.append(
                            'stage_sources.question.goal is not in configured coverage_goals'
                        )
                elif goal != DEFAULT_COVERAGE_GOAL:
                    errors.append(
                        'stage_sources.question.goal does not match the default coverage goal'
                    )
            budget = record.get('budget')
            if isinstance(budget, bool) or not isinstance(budget, int) or not 1 <= budget <= 50:
                errors.append('stage_sources.question.budget is invalid')

    if (
        include_think is True
        and 'think' in parsed_stage_keys
        and 'answer' in parsed_stage_keys
        and parsed_stage_keys['think'] != parsed_stage_keys['answer']
    ):
        errors.append('stage_sources.think must match stage_sources.answer sources')

    if 'question' in parsed_stage_keys and 'answer' in parsed_stage_keys:
        merged_keys = list(
            dict.fromkeys([*parsed_stage_keys['question'], *parsed_stage_keys['answer']])
        )
        actual_graph_keys = [_source_key(reference) for reference in graph_evidence]
        if set(merged_keys) != set(actual_graph_keys):
            errors.append('stage sources must cover every graph evidence source')
        elif merged_keys != actual_graph_keys:
            errors.append('stage sources must preserve the ordered graph evidence union')

    expected_graph_version = f'evidence-sha256:{_evidence_digest(graph_evidence)}'
    if sample.provenance.graph_version != expected_graph_version:
        errors.append('sample graph_version does not match the ordered graph evidence union')

    if 'teacher_scoring' in metadata:
        teacher_scoring = metadata.get('teacher_scoring')
        if not isinstance(teacher_scoring, Mapping):
            errors.append('teacher_scoring metadata must be an object')
        else:
            evidence_sha256 = teacher_scoring.get('evidence_sha256')
            if not _is_nonblank_text(evidence_sha256) or evidence_sha256 != _evidence_digest(
                sample.evidence
            ):
                errors.append('teacher_scoring evidence_sha256 does not match full sample evidence')

    if sample.conversation is not None:
        errors.extend(_conversation_turn_validation_errors(sample))
    errors.extend(answer_errors)
    return errors[:20]


def _conversation_turn_validation_errors(sample: DatasetSample) -> list[str]:
    conversation = sample.conversation
    if conversation is None:
        return []
    errors: list[str] = []
    metadata = sample.metadata
    include_think = metadata.get('include_think')
    answer_version = metadata.get('answer_template_version')
    answer_snapshot = metadata.get('answer_template_snapshot')
    expected_answer_prompt: str | None = None
    if _is_nonblank_text(answer_version) and _is_nonblank_text(answer_snapshot):
        expected_answer_prompt = (
            f'{answer_version}.{hashlib.sha256(answer_snapshot.encode()).hexdigest()}'
        )
    think_version = metadata.get('think_template_version')
    think_snapshot = metadata.get('think_template_snapshot')
    expected_think_prompt: str | None = None
    if _is_nonblank_text(think_version) and _is_nonblank_text(think_snapshot):
        expected_think_prompt = (
            f'{think_version}.{hashlib.sha256(think_snapshot.encode()).hexdigest()}'
        )
    errors.extend(conversation_metadata_validation_errors(sample))
    step_by_id = {step.step_id: step for step in conversation.steps} if conversation.steps else {}
    stored_triggers: dict[str, ClarificationTrigger] = {}
    stored_evaluations: dict[str, ClarificationEvaluation] = {}
    raw_triggers = metadata.get('clarification_triggers')
    if raw_triggers is not None:
        if not isinstance(raw_triggers, list):
            errors.append('clarification_triggers metadata must be a list')
        else:
            try:
                parsed_triggers = [
                    ClarificationTrigger.model_validate(item) for item in raw_triggers
                ]
            except ValidationError:
                errors.append('clarification_triggers metadata is invalid')
            else:
                trigger_ids = [trigger.trigger_id for trigger in parsed_triggers]
                if len(set(trigger_ids)) != len(trigger_ids):
                    errors.append('clarification_triggers metadata ids must be unique')
                stored_triggers = {trigger.trigger_id: trigger for trigger in parsed_triggers}
    if 'clarification_contract_version' in metadata and (
        metadata.get('clarification_contract_version') != CLARIFICATION_CONTRACT_VERSION
    ):
        errors.append('clarification_contract_version metadata is unsupported')
    raw_evaluations = metadata.get('clarification_evaluations')
    if raw_evaluations is not None:
        if not isinstance(raw_evaluations, list):
            errors.append('clarification_evaluations metadata must be a list')
        else:
            try:
                parsed_evaluations = [
                    ClarificationEvaluation.model_validate(item) for item in raw_evaluations
                ]
            except ValidationError:
                errors.append('clarification_evaluations metadata is invalid')
            else:
                evaluation_ids = [evaluation.trigger_id for evaluation in parsed_evaluations]
                if stored_triggers and evaluation_ids != list(stored_triggers):
                    errors.append(
                        'clarification_evaluations metadata must match configured triggers in order'
                    )
                stored_evaluations = {
                    evaluation.trigger_id: evaluation for evaluation in parsed_evaluations
                }
                if parsed_evaluations and not stored_triggers:
                    errors.append(
                        'clarification_evaluations require stored clarification_triggers metadata'
                    )
                if any(
                    evaluation.trigger_id not in stored_triggers and stored_triggers
                    for evaluation in parsed_evaluations
                ):
                    errors.append('clarification_evaluations references an unknown trigger')
    recomputed_evaluations: dict[str, ClarificationEvaluation] = {}
    clarification_scenario_data: Any = None
    clarification_scenario_ready = False
    if stored_triggers:
        try:
            clarification_scenario_data = json.loads(sample.scenario_context)
            clarification_scenario_ready = True
        except (TypeError, ValueError):
            errors.append('clarification scenario context must be valid JSON')
        if clarification_scenario_ready:
            try:
                recomputed_evaluations = {
                    trigger_id: evaluate_clarification_trigger(
                        trigger,
                        question=sample.question,
                        scenario_data=clarification_scenario_data,
                    )
                    for trigger_id, trigger in stored_triggers.items()
                }
            except ValueError:
                errors.append('clarification trigger evaluation could not be verified')
    if stored_triggers:
        for trigger_id in stored_triggers:
            recomputed_evaluation = recomputed_evaluations.get(trigger_id)
            evaluation = stored_evaluations.get(trigger_id)
            if evaluation is None:
                errors.append(
                    f'clarification_evaluations metadata is missing trigger {trigger_id!r}'
                )
                continue
            if recomputed_evaluation is not None and (
                evaluation.trigger_id != recomputed_evaluation.trigger_id
                or evaluation.kind is not recomputed_evaluation.kind
                or evaluation.matched is not recomputed_evaluation.matched
                or evaluation.predicate is not recomputed_evaluation.predicate
                or evaluation.field_path != recomputed_evaluation.field_path
                or evaluation.matched_terms != recomputed_evaluation.matched_terms
            ):
                errors.append(
                    f'clarification_evaluations metadata for {trigger_id!r} does not match '
                    'deterministic evaluation'
                )
        expected_matched_triggers = [
            trigger_id
            for trigger_id in stored_triggers
            if (
                recomputed_evaluations.get(trigger_id) is not None
                and recomputed_evaluations[trigger_id].matched
            )
        ]
        actual_request_triggers = [
            turn.clarification_trigger_id
            for turn in conversation.turns
            if turn.role is ConversationTurnRole.ASSISTANT
            and turn.clarification_trigger_id is not None
        ]
        actual_user_triggers = [
            turn.clarification_trigger_id
            for turn in conversation.turns
            if turn.role is ConversationTurnRole.USER and turn.clarification is not None
        ]
        if (
            actual_request_triggers != expected_matched_triggers
            or actual_user_triggers != expected_matched_triggers
        ):
            errors.append('clarification turns must match matched deterministic triggers in order')
        for position, turn in enumerate(conversation.turns):
            if (
                turn.role is ConversationTurnRole.ASSISTANT
                and turn.clarification_trigger_id is not None
            ):
                next_turn = (
                    conversation.turns[position + 1]
                    if position + 1 < len(conversation.turns)
                    else None
                )
                if (
                    next_turn is None
                    or next_turn.role is not ConversationTurnRole.USER
                    or next_turn.clarification is None
                    or next_turn.clarification_trigger_id != turn.clarification_trigger_id
                ):
                    errors.append(
                        'matched clarification trigger requires an assistant request and '
                        'matching user clarification turn pair'
                    )
    if conversation.clarification_enabled and conversation.turns:
        has_extra_user_turn = any(
            turn.role is ConversationTurnRole.USER and turn.clarification is not None
            for turn in conversation.turns[1:]
        )
        if has_extra_user_turn and not stored_triggers:
            errors.append('clarification user turn requires stored clarification_triggers metadata')
    for turn in conversation.turns:
        if turn.role is ConversationTurnRole.USER and turn.clarification is not None:
            context = turn.clarification
            trigger = stored_triggers.get(context.trigger_id)
            evaluation = stored_evaluations.get(context.trigger_id)
            if trigger is None:
                errors.append(
                    f'clarification user turn {turn.turn_id} references an unknown trigger'
                )
            else:
                if (
                    context.kind is not trigger.kind
                    or context.reason != trigger.reason
                    or context.pending_fields != trigger.pending_fields
                    or context.predicate is not trigger.predicate
                    or context.field_path != trigger.field_path
                ):
                    errors.append(
                        f'clarification user turn {turn.turn_id} does not match its stored trigger'
                    )
                if turn.user_source is None:
                    errors.append(f'clarification user turn {turn.turn_id} is missing user source')
                else:
                    source = turn.user_source
                    response = trigger.response
                    if source.kind is not response.kind or (
                        source.kind is not UserTurnSourceKind.SCENARIO_FIELD
                        and source.source_ref != response.source_ref
                    ):
                        errors.append(
                            f'clarification user turn {turn.turn_id} source does not match its trigger'
                        )
                    elif source.kind is UserTurnSourceKind.USER_PROVIDED:
                        if turn.question != (response.content or '').strip():
                            errors.append(
                                f'clarification user turn {turn.turn_id} does not match '
                                'user_provided content'
                            )
                    elif source.kind is UserTurnSourceKind.SCENARIO_FIELD:
                        source_path = source.scenario_field_path
                        if not source_path or source_path != response.scenario_field_path:
                            errors.append(
                                f'clarification user turn {turn.turn_id} scenario field path '
                                'does not match its trigger'
                            )
                        else:
                            evidence_matches = any(
                                reference.kind == 'scenario_field'
                                and reference.source_id == source.source_ref
                                and reference.field_path == source_path
                                for reference in turn.evidence
                            )
                            if not evidence_matches:
                                errors.append(
                                    f'clarification user turn {turn.turn_id} scenario field '
                                    'evidence binding is missing'
                                )
                            found = False
                            rendered = ''
                            try:
                                if clarification_scenario_data is None:
                                    clarification_scenario_data = json.loads(
                                        sample.scenario_context
                                    )
                                found, value = resolve_scenario_field_path(
                                    clarification_scenario_data, source_path
                                )
                                rendered = scenario_field_text(value) if found else ''
                            except (TypeError, ValueError):
                                pass
                            if not found or rendered != turn.question:
                                errors.append(
                                    f'clarification user turn {turn.turn_id} does not match '
                                    'its scenario field value'
                                )
                    elif source.kind is UserTurnSourceKind.SYNTHETIC_USER_SIMULATOR:
                        simulator_version = response.simulator_prompt_version or ''
                        if (
                            source.model_id != sample.provenance.model_id
                            or not source.prompt_version
                            or not source.prompt_version.startswith(f'{simulator_version}.')
                            or source.prompt_version == f'{simulator_version}.'
                        ):
                            errors.append(
                                f'clarification user turn {turn.turn_id} synthetic simulator '
                                'provenance is invalid'
                            )
                        authoritative_stage = sample.provenance.generation_stages.get('answer')
                        if (
                            authoritative_stage is None
                            or source.parameters != authoritative_stage.parameters
                        ):
                            errors.append(
                                f'clarification user turn {turn.turn_id} synthetic simulator '
                                'parameters do not match generation provenance'
                            )
                    if context.context_update != clarification_context_update(trigger, source.kind):
                        errors.append(
                            f'clarification user turn {turn.turn_id} context_update does not match '
                            'its deterministic trigger and source'
                        )
            recomputed_evaluation = recomputed_evaluations.get(context.trigger_id)
            if recomputed_evaluation is None or not recomputed_evaluation.matched:
                errors.append(
                    f'clarification user turn {turn.turn_id} lacks a matched deterministic trigger'
                )
            elif (
                context.kind is not recomputed_evaluation.kind
                or context.predicate is not recomputed_evaluation.predicate
                or context.field_path != recomputed_evaluation.field_path
                or context.matched_terms != recomputed_evaluation.matched_terms
            ):
                errors.append(
                    f'clarification user turn {turn.turn_id} does not match deterministic '
                    'trigger evaluation'
                )
            if evaluation is None:
                errors.append(
                    f'clarification user turn {turn.turn_id} lacks a matched deterministic trigger'
                )
            elif not evaluation.matched or (
                evaluation.kind is not context.kind
                or evaluation.predicate is not context.predicate
                or evaluation.field_path != context.field_path
                or evaluation.matched_terms != context.matched_terms
            ):
                errors.append(
                    f'clarification user turn {turn.turn_id} does not match trigger evaluation'
                )
        elif turn.role is ConversationTurnRole.ASSISTANT and (
            turn.clarification_trigger_id is not None
        ):
            trigger = stored_triggers.get(turn.clarification_trigger_id)
            evaluation = stored_evaluations.get(turn.clarification_trigger_id)
            recomputed_evaluation = recomputed_evaluations.get(turn.clarification_trigger_id)
            if trigger is None:
                errors.append(
                    f'clarification request turn {turn.turn_id} references an unknown trigger'
                )
            if recomputed_evaluation is None or not recomputed_evaluation.matched:
                errors.append(
                    f'clarification request turn {turn.turn_id} lacks a matched deterministic trigger'
                )
            if evaluation is None or not evaluation.matched:
                errors.append(
                    f'clarification request turn {turn.turn_id} lacks a matched deterministic trigger'
                )
    tools_by_name = {tool.name: tool for tool in conversation.tools}
    for turn in conversation.turns:
        step = step_by_id.get(turn.step_id or '')
        if step is not None and step.evidence_required and not turn.evidence:
            errors.append(
                f'turn {turn.turn_id} for configured step {step.step_id} requires evidence'
            )
    for turn in conversation.turns:
        if turn.role is ConversationTurnRole.ASSISTANT:
            answer_provenance = turn.answer_provenance
            if answer_provenance is None:
                errors.append('assistant turn is missing answer provenance')
                continue
            step = step_by_id.get(turn.step_id or '')
            if step is not None and step.kind.value == 'tool_call':
                if not turn.tool_calls:
                    errors.append(
                        f'assistant turn {turn.turn_id} tool-call step requires tool_calls'
                    )
                    continue
                tool = tools_by_name.get(turn.tool_calls[0].tool_name)
                if tool is None:
                    errors.append(
                        f'assistant turn {turn.turn_id} references undeclared tool '
                        f'{turn.tool_calls[0].tool_name!r}'
                    )
                else:
                    expected_model_id = sample.provenance.model_id
                    expected_prompt_version: str | None = None
                    if step.tool_arguments is not None:
                        try:
                            arguments_text = canonical_json_text(
                                step.tool_arguments, context='configured step tool_arguments'
                            )
                        except ToolSchemaError:
                            errors.append(
                                f'assistant turn {turn.turn_id} configured tool_arguments '
                                'cannot serialize'
                            )
                        else:
                            expected_model_id = CONFIGURED_STEP_PROVENANCE_MODEL_ID
                            expected_prompt_version = (
                                f'tool-call-config.{MULTI_TURN_STEP_SCHEMA_VERSION}.'
                                f'{_content_digest(arguments_text)}'
                            )
                    else:
                        expected_prompt_version = (
                            f'{TOOL_CALL_PROMPT_VERSION}.{MULTI_TURN_STEP_SCHEMA_VERSION}.'
                            f'{_content_digest(_tool_schema_signature(tool))}'
                        )
                    if expected_prompt_version is not None and (
                        answer_provenance.model_id != expected_model_id
                        or answer_provenance.prompt_version != expected_prompt_version
                    ):
                        errors.append(
                            f'assistant turn {turn.turn_id} has invalid tool-call provenance'
                        )
            else:
                if answer_provenance.model_id != sample.provenance.model_id:
                    errors.append(
                        f'assistant turn {turn.turn_id} answer provenance model_id mismatch'
                    )
                if (
                    expected_answer_prompt is not None
                    and answer_provenance.prompt_version != expected_answer_prompt
                ):
                    errors.append(
                        f'assistant turn {turn.turn_id} answer provenance prompt mismatch'
                    )
            if turn.think is not None:
                if turn.think_provenance is None:
                    errors.append(f'assistant turn {turn.turn_id} is missing think provenance')
                else:
                    if turn.think_provenance.model_id != sample.provenance.model_id:
                        errors.append(
                            f'assistant turn {turn.turn_id} think provenance model_id mismatch'
                        )
                    if (
                        expected_think_prompt is not None
                        and turn.think_provenance.prompt_version != expected_think_prompt
                    ):
                        errors.append(
                            f'assistant turn {turn.turn_id} think provenance prompt mismatch'
                        )
            elif include_think is True:
                errors.append(f'assistant turn {turn.turn_id} think is required')
        elif turn.role is ConversationTurnRole.TOOL:
            if turn.tool_result_source is None:
                errors.append(f'tool turn {turn.turn_id} is missing result source')
            step = step_by_id.get(turn.step_id or '')
            if (step is None or step.evidence_required) and not turn.evidence:
                errors.append(f'tool turn {turn.turn_id} is missing evidence')
    return errors


def _scenario_evidence_version(sample: DatasetSample) -> str | None:
    version = sample.metadata.get('scenario_evidence_version')
    return version if isinstance(version, str) else None


def _scenario_evidence_version_errors(sample: DatasetSample) -> list[str]:
    version = sample.metadata.get('scenario_evidence_version')
    if version is None:
        return []
    if not isinstance(version, str) or version not in SCENARIO_EVIDENCE_VERSIONS:
        return ['sample scenario evidence version is unknown or unsupported']
    return []


def _scenario_reference_matches_legacy(
    reference: EvidenceRef, *, source_id: str, field_path: str, value: Any
) -> bool:
    expected = EvidenceRef(kind='scenario_field', source_id=source_id, field_path=field_path)
    if reference.model_dump(exclude={'excerpt'}) != expected.model_dump(exclude={'excerpt'}):
        return False
    return scenario_field_excerpt_matches(value, reference.excerpt)


def _scenario_field_errors(sample: DatasetSample, snapshot: ScenarioSnapshot) -> list[str]:
    """Validate scenario-field evidence under the sample's own version contract.

    ``snapshot-fields.v2`` samples are compared with the bounded writer. Version
    ``snapshot-fields.v1`` and unmarked legacy samples are compared with the
    original exact, unbounded walk: v1 still requires the complete reference
    set, while unmarked samples keep the historical subset allowance. Unknown
    marked versions and unverifiable legacy expectations become ordinary
    validation errors instead of escaping as exceptions.
    """

    version_errors = _scenario_evidence_version_errors(sample)
    if version_errors:
        return version_errors
    version = _scenario_evidence_version(sample)
    references = [reference for reference in sample.evidence if reference.kind == 'scenario_field']
    if version is None and not references:
        return []
    try:
        if version == SCENARIO_EVIDENCE_VERSION_V2:
            expected_by_path = {
                reference.field_path: reference for reference in scenario_field_evidence(snapshot)
            }
            if any(
                expected_by_path.get(reference.field_path) != reference for reference in references
            ):
                return ['sample scenario field provenance is invalid']
            if len(references) != len(expected_by_path) or {
                reference.field_path for reference in references
            } != set(expected_by_path):
                return ['sample scenario field provenance is incomplete']
            return []
        expected_by_path = {
            field_path: (scenario_field_source_id(snapshot, field_path), value)
            for field_path, value in iter_legacy_scenario_field_values(snapshot.data)
        }
        if any(
            reference.field_path not in expected_by_path
            or not _scenario_reference_matches_legacy(
                reference,
                source_id=expected_by_path[reference.field_path][0],
                field_path=reference.field_path,
                value=expected_by_path[reference.field_path][1],
            )
            for reference in references
        ):
            return ['sample scenario field provenance is invalid']
    except (TypeError, ValueError, OverflowError, RecursionError):
        return ['sample scenario field provenance could not be verified']
    if version == SCENARIO_EVIDENCE_VERSION_V1 and (
        len(references) != len(expected_by_path)
        or {reference.field_path for reference in references} != set(expected_by_path)
    ):
        return ['sample scenario field provenance is incomplete']
    return []


def _evidence_package_errors(
    sample: DatasetSample,
    business_repository: BusinessRepository,
    *,
    task: DatasetTask | None = None,
    snapshot: ScenarioSnapshot | None = None,
) -> list[str]:
    """Reload and verify the immutable package bound to one sample."""
    try:
        reference = read_evidence_package_reference(sample)
        stored = EvidencePackageStore(business_repository._connection).get_for_sample(
            sample.sample_id
        )
    except EvidencePackageError as error:
        return [str(error)]
    if stored is None and reference is None:
        return []
    if stored is None or reference is None:
        return [EVIDENCE_PACKAGE_MISSING]
    if task is None:
        try:
            task = business_repository.get_task(UUID(sample.task_id))
        except (TypeError, ValueError):
            task = None
    if snapshot is None:
        try:
            snapshot = business_repository.get_snapshot(
                UUID(sample.scenario_id), int(sample.scenario_version)
            )
        except (TypeError, ValueError):
            snapshot = None
    if task is None or snapshot is None:
        return [EVIDENCE_PACKAGE_BINDING_INVALID]
    return sample_evidence_package_errors(
        business_repository._connection,
        sample=sample,
        task=task,
        snapshot=snapshot,
    )


def _export_sample_binding_errors(
    sample: DatasetSample,
    business_repository: BusinessRepository,
) -> list[str]:
    errors: list[str] = []
    try:
        task = business_repository.get_task(UUID(sample.task_id))
    except (TypeError, ValueError):
        task = None
    if task is None:
        errors.append('sample task binding could not be verified')
        return errors

    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str) or not graph_scope or graph_scope != task.graph_scope:
        errors.append('sample graph scope does not match its task')
    if sample.scenario_id != str(task.scenario_id) or sample.scenario_version != str(
        task.scenario_snapshot_version
    ):
        errors.append('sample scenario snapshot does not match its task')

    try:
        snapshot = business_repository.get_snapshot(
            UUID(sample.scenario_id), int(sample.scenario_version)
        )
    except (TypeError, ValueError):
        snapshot = None
    if snapshot is None:
        errors.append('sample scenario snapshot does not exist')
        return errors
    expected_snapshot_id = f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
    if sample.provenance.scenario_snapshot_id != expected_snapshot_id:
        errors.append('sample scenario snapshot provenance is invalid')
    if snapshot.graph_scope != task.graph_scope:
        errors.append('scenario snapshot graph scope does not match its task')
    expected_context = json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True)
    if sample.scenario_context != expected_context:
        errors.append('sample scenario context does not match its snapshot')

    errors.extend(_scenario_field_errors(sample, snapshot))
    errors.extend(
        _evidence_package_errors(sample, business_repository, task=task, snapshot=snapshot)
    )
    document_ids = {
        reference.document_id for reference in sample.evidence if reference.document_id is not None
    }
    dependency_document_ids = _required_correction_document_ids(sample, business_repository)
    if dependency_document_ids is None:
        errors.append('sample correction dependencies could not be verified')
    else:
        document_ids.update(dependency_document_ids)
    disabled_sources = disabled_export_sources(business_repository, document_ids)
    if disabled_sources:
        errors.append('disabled export source documents: ' + ', '.join(sorted(disabled_sources)))
    return errors


def _sample_scope_errors(
    sample: DatasetSample,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepository,
) -> list[str]:
    try:
        _require_sample_scope(sample, principal, document_store, business_repository)
    except HTTPException as error:
        return [str(error.detail)[:500]]
    return []


async def _graph_edge_errors(
    sample: DatasetSample,
    graphiti: ZepGraphitiDep,
    business_repository: BusinessRepository | None = None,
) -> list[str]:
    try:
        await _verify_graph_edges(sample, graphiti, business_repository)
    except HTTPException as error:
        return [str(error.detail)[:500]]
    return []


def _sample_export_filter_errors(
    sample: DatasetSample,
    request: ExportRequest,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepository,
) -> list[str]:
    errors: list[str] = []
    if sample.status is not DatasetStatus.APPROVED:
        errors.append('sample status is no longer approved')
    if request.review_status is not None and request.review_status is not DatasetStatus.APPROVED:
        errors.append('requested review status is not exportable')
    if request.task_id is not None and sample.task_id != request.task_id:
        errors.append('sample task no longer matches the export filter')
    if request.sample_ids and sample.sample_id not in request.sample_ids:
        errors.append('sample is no longer selected by the sample_ids filter')
    if request.sample_id_start is not None and sample.sample_id < request.sample_id_start:
        errors.append('sample is below the requested sample_id_start filter')
    if request.sample_id_end is not None and sample.sample_id > request.sample_id_end:
        errors.append('sample is above the requested sample_id_end filter')
    requested_graph_scopes = set(request.graph_scopes)
    if requested_graph_scopes and sample.metadata.get('graph_scope') not in requested_graph_scopes:
        errors.append('sample graph scope no longer matches the export filter')
    if request.scenario_id is not None and sample.scenario_id != str(request.scenario_id):
        errors.append('sample scenario no longer matches the export filter')
    if request.scenario_snapshot_version is not None and sample.scenario_version != str(
        request.scenario_snapshot_version
    ):
        errors.append('sample scenario snapshot no longer matches the export filter')
    if request.coverage_units and not set(request.coverage_units).intersection(
        sample.coverage_units
    ):
        errors.append('sample coverage units no longer match the export filter')
    if not _sample_export_visible(sample, principal, document_store, business_repository):
        errors.append('sample is no longer visible within the caller export scopes')
    elif not _sample_matches_corpora(
        sample, set(request.corpus_ids), document_store, business_repository
    ):
        errors.append('sample sources no longer match the requested corpora')
    return errors


_JSONL_EXPORTERS = {
    'alpaca': SftAlpacaExporter,
    'sharegpt': SftShareGptExporter,
    'dpo': DpoExporter,
}


def _ensure_unique_training_content(samples: list[DatasetSample], request: ExportRequest) -> None:
    validate_export_selection_format(samples, format_name=request.format)
    duplicates = duplicate_training_content_groups(
        samples,
        format_name=request.format,
        include_think=request.include_think,
        instruction=request.instruction,
    )
    if duplicates:
        raise DatasetValidationError(duplicate_training_content_message(duplicates))


def _serialize_export_samples(
    samples: list[DatasetSample], request: ExportRequest, *, max_bytes: int | None = None
) -> bytes:
    if request.format == 'alpaca':
        content: str | bytes = SftAlpacaExporter.to_jsonl(
            samples, include_think=request.include_think, instruction=request.instruction
        )
    elif request.format == 'sharegpt':
        content = SftShareGptExporter.to_jsonl(samples, include_think=request.include_think)
    elif request.format == 'grpo':
        content = GrpoExporter.to_parquet_bytes(
            samples, include_think=request.include_think, max_bytes=max_bytes
        )
    elif request.format == 'llamafactory_sft':
        content = LlamaFactorySftExporter.to_zip_bytes(
            samples, include_think=request.include_think, instruction=request.instruction
        )
    elif request.format == 'llamafactory_dpo':
        content = LlamaFactoryDpoExporter.to_zip_bytes(samples, include_think=request.include_think)
    else:
        content = DpoExporter.to_jsonl(samples, include_think=request.include_think)
    return content.encode('utf-8') if isinstance(content, str) else content


def _serialize_export_samples_bounded(
    samples: list[DatasetSample],
    request: ExportRequest,
    *,
    max_bytes: int | None = None,
) -> bytes:
    """Serialize one export and enforce the artifact byte budget while writing.

    JSONL formats are written one record at a time into a single buffer capped
    at ``max_bytes``, so an oversized export fails before the whole artifact
    exists. GRPO rows are measured against their rendered-content budget and
    its Parquet sink is capped at ``max_bytes`` while writing. LLaMA-Factory ZIP
    formats reuse their established writers, whose member budgets already
    bound the package, and every finished artifact is checked against
    ``max_bytes`` before it can be retained or returned.
    """

    limit = MAX_EXPORT_ARTIFACT_BYTES if max_bytes is None else max_bytes
    _ensure_unique_training_content(samples, request)
    exporter = _JSONL_EXPORTERS.get(request.format)
    if exporter is not None:
        buffer = bytearray()
        for index, record in enumerate(
            iter_jsonl_export_records(
                exporter,
                samples,
                include_think=request.include_think,
                instruction=request.instruction,
            )
        ):
            encoded = record.encode('utf-8')
            required = len(encoded) + (1 if index else 0)
            if len(buffer) + required > limit:
                raise ExportArtifactTooLarge(
                    f'export artifact exceeds the allowed size of {limit} bytes'
                )
            if index:
                buffer += b'\n'
            buffer += encoded
        return bytes(buffer)
    try:
        content = _serialize_export_samples(samples, request, max_bytes=limit)
    except DatasetBudgetExceeded as error:
        raise ExportArtifactTooLarge(str(error)) from error
    if len(content) > limit:
        raise ExportArtifactTooLarge(f'export artifact exceeds the allowed size of {limit} bytes')
    return content


def _validate_export_sample_for_preview(
    sample: DatasetSample, request: ExportRequest
) -> tuple[list[str], int]:
    """Validate one sample for preview and report its serialized size.

    Returns the bounded error list and the number of bytes the sample's own
    artifact occupies. The size is zero when serialization could not complete.
    """

    errors: list[str] = []
    serialized_bytes = 0
    try:
        validate_sample(sample)
        content = _serialize_export_samples([sample], request)
        validate_export_content(request.format, content)
        serialized_bytes = len(content)
    except DatasetValidationError as error:
        errors.append(str(error)[:500])
    except ImportError as error:
        raise ExportPreflightUnavailable('Parquet validation dependency is unavailable') from error
    except RuntimeError as error:
        if 'optional pyarrow dependency' in str(error):
            raise ExportPreflightUnavailable(str(error)) from error
        raise
    errors.extend(_stage_source_validation_errors(sample))
    return errors[:20], serialized_bytes


def _export_sample_validation_errors(sample: DatasetSample, format_name: str) -> list[str]:
    """Validate one sample before its artifact is written.

    Format correctness is validated once on the finished artifact by the target
    reader, so this only runs the shared sample checks, the format's multi-turn
    support gate, and the stage source provenance checks the reader cannot see.
    """

    errors: list[str] = []
    try:
        validate_sample(sample)
        validate_export_sample_format(sample, format_name=format_name)
    except DatasetValidationError as error:
        errors.append(str(error)[:500])
    errors.extend(_stage_source_validation_errors(sample))
    return errors[:20]


def _relation_endpoint_validation_error(
    relation: EvidenceRef,
    verified_sources: list[EvidenceRef],
    *,
    graph_scope: str,
    correction: EndpointCorrection | None,
) -> str | None:
    if (
        relation.relation_name is None
        or relation.source_node_uuid is None
        or relation.target_node_uuid is None
    ):
        return f'graph relation {relation.source_id} lacks a current supporting review'
    original_source_node_uuid = (
        correction.original_source_node_uuid
        if correction is not None
        else relation.source_node_uuid
    )
    original_target_node_uuid = (
        correction.original_target_node_uuid
        if correction is not None
        else relation.target_node_uuid
    )
    raw_evidence_sha256 = relation_evidence_hash(
        relation.excerpt,
        verified_sources,
        graph_scope=graph_scope,
        edge_uuid=relation.source_id,
        edge_name=relation.relation_name,
        source_node_uuid=original_source_node_uuid,
        target_node_uuid=original_target_node_uuid,
    )
    try:
        source_node_uuid, target_node_uuid = effective_endpoints(
            correction,
            raw_evidence_sha256=raw_evidence_sha256,
            source_node_uuid=original_source_node_uuid,
            target_node_uuid=original_target_node_uuid,
        )
    except CorrectionConflict:
        return f'graph relation {relation.source_id} lacks a current supporting review'
    if (
        relation.source_node_uuid != source_node_uuid
        or relation.target_node_uuid != target_node_uuid
    ):
        return f'graph relation {relation.source_id} lacks a current supporting review'
    return None


def _correction_dependency_pin_errors(
    sample: DatasetSample,
    corrections: dict[str, EndpointCorrection],
) -> list[str]:
    current = tuple(
        sorted(
            {
                document_id
                for correction in corrections.values()
                for document_id in correction_document_ids(correction)
            }
        )
    )
    return pinned_correction_dependency_errors(sample, current)


def _correction_dependency_document_errors(
    dependency_document_ids: tuple[str, ...],
    *,
    graph_scope: str,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
) -> list[str]:
    errors: list[str] = []
    for document_id in dependency_document_ids:
        document = document_store.get(document_id)
        if (
            document is None
            or getattr(document, 'group_id', None) != graph_scope
            or getattr(document, 'ingest_status', None) != 'completed'
        ):
            errors.append('sample correction dependency is invalid')
            continue
        corpus_id = getattr(document, 'corpus_id', None)
        if not corpus_id:
            errors.append('sample correction dependency is invalid')
            continue
        if not principal.can_access_all_scopes and (
            principal.corpus_ids is None or corpus_id not in principal.corpus_ids
        ):
            errors.append('sample correction dependency corpus scope is not assigned')
    return errors


def _correction_endpoint_errors(
    sample: DatasetSample,
    business_repository: BusinessRepository,
    *,
    document_store: DocumentStore | None = None,
    principal: BusinessPrincipal | None = None,
) -> list[str]:
    graph_scope = sample.metadata.get('graph_scope')
    relations = [reference for reference in sample.evidence if reference.kind == 'graph_edge']
    if not relations:
        return []
    if not isinstance(graph_scope, str) or not graph_scope.strip():
        return [
            f'graph relation {relation.source_id} lacks a current supporting review'
            for relation in relations
        ]
    episode_references = {
        reference.source_id: reference
        for reference in sample.evidence
        if reference.kind == 'episode'
    }
    edge_ids = [reference.source_id for reference in relations]
    try:
        corrections = get_corrections(business_repository, graph_scope, edge_ids)
    except ValueError:
        return [
            f'graph relation {relation.source_id} lacks a current supporting review'
            for relation in relations
        ]
    dependency_errors = _correction_dependency_pin_errors(sample, corrections)
    if dependency_errors:
        return dependency_errors
    if document_store is not None and principal is not None:
        dependency_errors = _correction_dependency_document_errors(
            tuple(
                sorted(
                    {
                        document_id
                        for correction in corrections.values()
                        for document_id in correction_document_ids(correction)
                    }
                )
            ),
            graph_scope=graph_scope,
            principal=principal,
            document_store=document_store,
        )
        if dependency_errors:
            return dependency_errors
    if not corrections:
        return []
    errors: list[str] = []
    for relation in relations:
        correction = corrections.get(relation.source_id)
        if correction is None:
            continue
        sources = [episode_references.get(source_id) for source_id in relation.episode_source_ids]
        if not relation.episode_source_ids or any(source is None for source in sources):
            errors.append(f'graph relation {relation.source_id} source evidence is incomplete')
            continue
        verified_sources = [source for source in sources if source is not None]
        endpoint_error = _relation_endpoint_validation_error(
            relation,
            verified_sources,
            graph_scope=graph_scope,
            correction=correction,
        )
        if endpoint_error is not None:
            errors.append(endpoint_error)
    return errors


def _relation_review_errors(
    sample: DatasetSample,
    business_repository: BusinessRepository,
    *,
    document_store: DocumentStore | None = None,
    principal: BusinessPrincipal | None = None,
) -> list[str]:
    graph_scope = sample.metadata.get('graph_scope')
    relations = [reference for reference in sample.evidence if reference.kind == 'graph_edge']
    if not relations:
        return []
    if not isinstance(graph_scope, str) or not graph_scope.strip():
        return [
            f'graph relation {relation.source_id} lacks a current supporting review'
            for relation in relations
        ]
    episode_references = {
        reference.source_id: reference
        for reference in sample.evidence
        if reference.kind == 'episode'
    }
    edge_ids = [reference.source_id for reference in relations]
    reviews = business_repository.get_graph_relation_reviews(graph_scope, edge_ids)
    try:
        corrections = get_corrections(business_repository, graph_scope, edge_ids)
    except ValueError:
        return [
            f'graph relation {relation.source_id} lacks a current supporting review'
            for relation in relations
        ]
    dependency_errors = _correction_dependency_pin_errors(sample, corrections)
    if dependency_errors:
        return dependency_errors
    if document_store is not None and principal is not None:
        dependency_errors = _correction_dependency_document_errors(
            tuple(
                sorted(
                    {
                        document_id
                        for correction in corrections.values()
                        for document_id in correction_document_ids(correction)
                    }
                )
            ),
            graph_scope=graph_scope,
            principal=principal,
            document_store=document_store,
        )
        if dependency_errors:
            return dependency_errors
    errors: list[str] = []
    for relation in relations:
        sources = [episode_references.get(source_id) for source_id in relation.episode_source_ids]
        if not relation.episode_source_ids or any(source is None for source in sources):
            errors.append(f'graph relation {relation.source_id} source evidence is incomplete')
            continue
        verified_sources = [source for source in sources if source is not None]
        correction = corrections.get(relation.source_id)
        endpoint_error = _relation_endpoint_validation_error(
            relation,
            verified_sources,
            graph_scope=graph_scope,
            correction=correction,
        )
        if endpoint_error is not None:
            errors.append(endpoint_error)
            continue
        if relation_review_blocks_evidence(
            relation.excerpt,
            verified_sources,
            reviews.get(relation.source_id),
            graph_scope=graph_scope,
            edge_uuid=relation.source_id,
            edge_name=relation.relation_name,
            source_node_uuid=relation.source_node_uuid,
            target_node_uuid=relation.target_node_uuid,
            expected_correction_revision=correction.revision if correction is not None else 0,
        ):
            errors.append(f'graph relation {relation.source_id} lacks a current supporting review')
    return errors


@router.get(
    '/datasets/export/options',
    response_model=DatasetExportOptions,
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def get_dataset_export_options(
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    limit: int = Query(default=100, ge=1, le=500),
) -> DatasetExportOptions:
    """Return bounded, scope-filtered options for the export filter form.

    All option lists are aggregated in SQL over the same authorized candidate
    set as the sample counts/page endpoints. Values beyond ``limit`` are not
    hydrated or returned; callers receive explicit totals and truncation flags.
    """

    filters = _sample_list_access(
        principal,
        document_store,
        business_repository,
        DatasetStatus.APPROVED,
        require_document_authorization=True,
    )
    if filters is None:
        sample_options: dict[str, Any] = {
            'approved_total': 0,
            'tasks': [],
            'tasks_total': 0,
            'sample_ids': [],
            'sample_ids_total': 0,
            'scenario_snapshots': [],
            'scenario_snapshots_total': 0,
            'coverage_units': [],
            'coverage_units_total': 0,
            'graph_scopes': [],
            'graph_scopes_total': 0,
        }
        sample_graph_scopes: list[str] = []
    else:
        option_filters = {key: value for key, value in filters.items() if key != 'search'}
        sample_options = repository.export_options(
            **option_filters,
            require_authorized_corrections=True,
            limit=limit,
        )
        # Fetch all distinct sample graph scopes from SQL (no payload hydration)
        # so the union total across samples and documents is exact rather than a
        # maximum of individually capped lists.
        sample_graph_scopes = repository.export_graph_scopes(
            **option_filters,
            require_authorized_corrections=True,
        )

    if principal.can_access_all_scopes:
        document_options = document_store.filter_options(limit=limit)
        document_graph_scopes = document_store.graph_scope_options()
    else:
        allowed_corpora = set(principal.corpus_ids or set())
        allowed_graph_scopes = set(principal.graph_scopes or set())
        if not allowed_corpora or not allowed_graph_scopes:
            document_options = {
                'corpus_ids': [],
                'corpus_ids_total': 0,
                'graph_scopes': [],
                'graph_scopes_total': 0,
            }
            document_graph_scopes = []
        else:
            document_options = document_store.filter_options(
                corpus_ids=allowed_corpora,
                group_ids=allowed_graph_scopes,
                limit=limit,
            )
            document_graph_scopes = document_store.graph_scope_options(
                corpus_ids=allowed_corpora,
                group_ids=allowed_graph_scopes,
            )

    combined_graph_scopes: list[str] = []
    seen_graph_scopes: set[str] = set()
    authorized_scopes = sorted(principal.graph_scopes) if principal.graph_scopes is not None else []
    for scope in [
        *authorized_scopes,
        *sample_graph_scopes,
        *document_graph_scopes,
    ]:
        if not isinstance(scope, str) or not scope.strip() or scope in seen_graph_scopes:
            continue
        seen_graph_scopes.add(scope)
        combined_graph_scopes.append(scope)
    combined_graph_scopes.sort()
    graph_scopes_returned = combined_graph_scopes[:limit]
    graph_scopes_total = len(combined_graph_scopes)
    graph_scopes_truncated = graph_scopes_total > len(graph_scopes_returned)

    tasks = list(sample_options['tasks'])[:limit]
    sample_ids = list(sample_options['sample_ids'])[:limit]
    scenario_snapshots = list(sample_options['scenario_snapshots'])[:limit]
    coverage_units = list(sample_options['coverage_units'])[:limit]
    corpus_ids = list(document_options['corpus_ids'])[:limit]
    flags = {
        'tasks_truncated': int(sample_options['tasks_total']) > len(tasks),
        'sample_ids_truncated': int(sample_options['sample_ids_total']) > len(sample_ids),
        'scenario_snapshots_truncated': int(sample_options['scenario_snapshots_total'])
        > len(scenario_snapshots),
        'coverage_units_truncated': int(sample_options['coverage_units_total'])
        > len(coverage_units),
        'corpus_ids_truncated': int(document_options['corpus_ids_total']) > len(corpus_ids),
        'graph_scopes_truncated': graph_scopes_truncated,
    }
    return DatasetExportOptions(
        approved_total=int(sample_options['approved_total']),
        tasks=tasks,
        tasks_total=int(sample_options['tasks_total']),
        sample_ids=sample_ids,
        sample_ids_total=int(sample_options['sample_ids_total']),
        scenario_snapshots=[
            ExportScenarioSnapshotOption.model_validate(item) for item in scenario_snapshots
        ],
        scenario_snapshots_total=int(sample_options['scenario_snapshots_total']),
        coverage_units=coverage_units,
        coverage_units_total=int(sample_options['coverage_units_total']),
        corpus_ids=corpus_ids,
        corpus_ids_total=int(document_options['corpus_ids_total']),
        graph_scopes=graph_scopes_returned,
        graph_scopes_total=graph_scopes_total,
        limit=limit,
        any_truncated=any(flags.values()),
        **flags,
    )


@router.post(
    '/datasets/export/preview',
    response_model=DatasetExportPreview,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def preview_dataset_export(
    request: ExportRequest,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
) -> DatasetExportPreview:
    samples, selection_truncated = await _matching_export_samples(
        request,
        repository=repository,
        business_repository=business_repository,
        document_store=document_store,
        principal=principal,
        graphiti=graphiti,
        max_samples=MAX_EXPORT_SAMPLES,
    )
    issues_by_sample: dict[str, DatasetExportSampleIssue] = {}
    eligible_samples: list[DatasetSample] = []
    eligible_serialized_bytes: list[int] = []
    invalid_count = 0
    mixed_mode_error = export_selection_mode_error(samples, format_name=request.format)
    for sample in samples:
        try:
            errors, serialized_bytes = _validate_export_sample_for_preview(sample, request)
        except ExportPreflightUnavailable as error:
            raise HTTPException(status_code=501, detail=str(error)) from error
        if mixed_mode_error is not None:
            errors.append(mixed_mode_error[:500])
        errors.extend(_export_sample_binding_errors(sample, business_repository))
        errors.extend(_sample_scope_errors(sample, principal, document_store, business_repository))
        errors.extend(_relation_review_errors(sample, business_repository))
        errors.extend(await _graph_edge_errors(sample, graphiti, business_repository))
        errors = errors[:20]
        sample_warnings = []
        if not request.include_think and sample.think:
            sample_warnings.append('Configured output omits this sample’s think field.')
        if errors:
            invalid_count += 1
        else:
            eligible_samples.append(sample)
            eligible_serialized_bytes.append(serialized_bytes)
        if errors or sample_warnings:
            issues_by_sample[sample.sample_id] = DatasetExportSampleIssue(
                sample_id=sample.sample_id,
                errors=errors,
                warnings=sample_warnings,
            )
    duplicated_sample_ids: set[str] = set()
    for digest, duplicate_ids in duplicate_training_content_groups(
        eligible_samples,
        format_name=request.format,
        include_think=request.include_think,
        instruction=request.instruction,
    ):
        first_sample_id = duplicate_ids[0]
        for sample_id in duplicate_ids[1:]:
            invalid_count += 1
            duplicated_sample_ids.add(sample_id)
            issue = issues_by_sample.get(sample_id)
            if issue is None:
                issue = DatasetExportSampleIssue(sample_id=sample_id)
                issues_by_sample[sample_id] = issue
            if len(issue.errors) < 20:
                issue.errors.append(
                    f'duplicate training content with sample {first_sample_id!r} (sha256 {digest})'
                )
    eligible_count = len(samples) - invalid_count
    estimated_bytes = sum(
        size
        for sample, size in zip(eligible_samples, eligible_serialized_bytes, strict=True)
        if sample.sample_id not in duplicated_sample_ids
    )
    if request.format in _JSONL_EXPORTERS and eligible_count > 0:
        # JSONL joins records with one newline, so the estimate is the exact
        # artifact size unless a later reader check rejects the content.
        estimated_bytes += eligible_count - 1
    estimate_exceeds_limit = estimated_bytes > MAX_EXPORT_ARTIFACT_BYTES
    issues = [
        issues_by_sample[sample.sample_id]
        for sample in samples
        if sample.sample_id in issues_by_sample
    ]
    issues_truncated = len(issues) > MAX_EXPORT_PREVIEW_ISSUES
    issues = issues[:MAX_EXPORT_PREVIEW_ISSUES]
    _, code_version_issue = _production_code_version()
    warnings = ['Only approved samples within the caller’s accessible scopes are considered.']
    if request.trainer_only:
        warnings.append(
            'The trainer-only copy removes the non-training metadata_json column. '
            'Sizes and validation here describe the canonical package; the canonical '
            'package is still retained in export history.'
        )
    if selection_truncated:
        warnings.append(
            'Matching samples were truncated at the export sample limit '
            f'({MAX_EXPORT_SAMPLES}); narrow the filters to preview every match.'
        )
    if estimate_exceeds_limit:
        warnings.append(
            'The estimated artifact exceeds the export byte limit '
            f'({MAX_EXPORT_ARTIFACT_BYTES}); narrow the filters or choose a smaller format.'
        )
    if code_version_issue:
        warnings.append(code_version_issue)
    return DatasetExportPreview(
        format=request.format,
        schema_version=_dataset_schema_version(request.format, samples),
        trainer_only=request.trainer_only,
        matching_approved_sample_count=len(samples),
        eligible_sample_count=eligible_count,
        invalid_sample_count=invalid_count,
        sample_issues=issues[:MAX_EXPORT_PREVIEW_ISSUES],
        sample_issues_truncated=issues_truncated,
        warnings=warnings,
        sample_limit=MAX_EXPORT_SAMPLES,
        artifact_byte_limit=MAX_EXPORT_ARTIFACT_BYTES,
        selection_truncated=selection_truncated,
        estimated_artifact_bytes=min(estimated_bytes, MAX_EXPORT_ARTIFACT_BYTES),
        artifact_estimate_exceeds_limit=estimate_exceeds_limit,
        artifact_estimate_kind=(
            'jsonl_exact' if request.format in _JSONL_EXPORTERS else 'container_approximation'
        ),
    )


@router.post(
    '/tasks/{task_id}/generate',
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def generate_task_samples(
    task_id: UUID,
    request: BoundedGenerationRequest,
    business_repository: BusinessRepositoryDep,
    settings: ZepEnvDep,
    principal: BusinessPrincipalDep,
    queue: JobQueueDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> JobResponse:
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for generation')
    task = business_repository.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail='dataset task not found')
    require_graph_scope(principal, task.graph_scope)
    snapshot = business_repository.get_snapshot(task.scenario_id, task.scenario_snapshot_version)
    if snapshot is None:
        raise HTTPException(
            status_code=422, detail='task must reference an existing scenario snapshot'
        )
    if snapshot.graph_scope != task.graph_scope:
        raise HTTPException(
            status_code=422,
            detail='scenario snapshot graph scope must match task graph scope',
        )
    try:
        request = resolve_generation_request_templates(business_repository, request)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    validate_idempotency_key_header(idempotency_key)
    try:
        provider_config = bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise HTTPException(status_code=503, detail=PROVIDER_CONFIG_INVALID_ERROR) from error
    request_fields = {
        'task_id': str(task_id),
        'request': generation_request_identity_payload(request),
        'graph_scope': task.graph_scope,
        'corpus_ids': sorted(principal.corpus_ids or [])
        if not principal.can_access_all_scopes
        else [],
        'all_scopes': principal.can_access_all_scopes,
        'generation_parameters': GenerationModelParameters().model_dump(mode='json'),
        'actor': principal.subject,
    }
    payload = {**request_fields, **provider_config.payload_fields()}
    if principal.user_id is not None:
        payload['actor_user_id'] = principal.user_id
    request_identity_payload = {
        **request_fields,
        'model_id': settings.model_name,
        'base_url': settings.openai_base_url,
    }

    def validate_request_state(connection: sqlite3.Connection, request_hash: str) -> None:
        validate_generation_enqueue_request(
            business_repository=business_repository,
            sample_repository=DatasetSampleRepository(business_repository),
            queue=queue,
            task_id=str(task_id),
            expected_request_hash=request_hash,
        )

    try:
        job = queue.enqueue(
            'dataset_generation',
            payload,
            idempotency_key=idempotency_key,
            resource_key=f'dataset-generation:{task_id}',
            quota_actor=principal.subject,
            request_identity_payload=request_identity_payload,
            pre_insert_guard=validate_request_state,
        )
    except ActiveResourceConflictError as error:
        detail: dict[str, str] = {
            'message': 'a different generation request is already active for this task'
        }
        if error.actor_subject == principal.subject:
            detail['active_job_id'] = str(error.job_id)
        raise HTTPException(status_code=409, detail=detail) from error
    except GenerationRequestConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except QueueCapacityExceededError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ActorQuotaExceededError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    # Legacy exact-request replays can lack generation result metadata.
    if (
        job.result is not None
        and 'stop_reason' in job.result
        and has_unverifiable_generation_stop_reason(job.result)
    ):
        raise HTTPException(
            status_code=409,
            detail=GENERATION_REQUEST_UNVERIFIABLE_ERROR,
        )
    return job_response(job, task_id=str(task_id))


class DatasetSampleCounts(BaseModel):
    model_config = ConfigDict(frozen=True)

    total: int = Field(ge=0)
    by_status: dict[str, int] = Field(default_factory=dict)
    by_task: dict[str, int] = Field(default_factory=dict)


class DatasetSamplePage(BaseModel):
    model_config = ConfigDict(frozen=True)

    items: list[DatasetSample]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    next_offset: int | None = Field(default=None, ge=0)
    # Content revision tokens for rendered rows that the caller may batch
    # review. Clients echo one back as a strong If-Match precondition so a
    # review cannot silently overwrite content they never saw. The map stays
    # optional for older clients and other list consumers.
    review_tokens: dict[str, str] = Field(default_factory=dict)


DATASET_SAMPLE_STALE_REVIEW_DETAIL = 'dataset sample changed; reload before reviewing'


def _sample_review_token(sample: DatasetSample) -> str:
    """Return the strong content revision token for one persisted sample."""

    return content_digest(sample.model_dump(mode='json'))


def _batch_review_tokens(items: list[DatasetSample]) -> dict[str, str]:
    """Token only the visible authorized rows that are eligible for batch review."""

    return {
        sample.sample_id: _sample_review_token(sample)
        for sample in items
        if sample.status is DatasetStatus.NEEDS_REVIEW
    }


def _if_match_entity_tags(value: str) -> list[str] | None:
    """Split an ``If-Match`` field into entity tags without breaking quoted tags.

    A comma is legal inside an opaque tag, so splitting the raw field on commas
    would turn one quoted tag into a list (and could make a fragment look like
    the ``*`` wildcard). This scanner follows the RFC 9110 list grammar and
    returns ``None`` for a malformed field instead of guessing.
    """

    tags: list[str] = []
    index = 0
    length = len(value)
    while index < length:
        while index < length and value[index] in ' \t':
            index += 1
        if index >= length:
            return None
        start = index
        if value.startswith('W/', index):
            index += 2
        if index >= length or value[index] != '"':
            return None
        index += 1
        while index < length and value[index] != '"':
            code = ord(value[index])
            # etagc = %x21 / %x23-7E / obs-text
            if not (code == 0x21 or 0x23 <= code <= 0x7E or 0x80 <= code <= 0xFF):
                return None
            index += 1
        if index >= length:
            return None
        index += 1
        tags.append(value[start:index])
        while index < length and value[index] in ' \t':
            index += 1
        if index >= length:
            return tags
        if value[index] != ',':
            return None
        index += 1
    return None


def _require_sample_review_precondition(sample: DatasetSample, if_match: str | None) -> None:
    """Reject anything but this feature's exact strong revision with a fixed 412.

    Omitted ``If-Match`` keeps the legacy behavior. When present, only one
    strong entity tag that exactly equals the quoted content revision emitted
    by the sample page satisfies it: ``*``, tag lists, weak tags, and malformed
    fields all fail. The normal repository CAS on ``updated_at`` still guards
    the write after this check.
    """

    if if_match is None:
        return
    revision = _sample_review_token(sample)
    tags = _if_match_entity_tags(if_match)
    if tags == [f'"{revision}"']:
        return
    raise HTTPException(status_code=412, detail=DATASET_SAMPLE_STALE_REVIEW_DETAIL)


def _sample_list_access(
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepository,
    sample_status: DatasetStatus | None,
    task_id: str | None = None,
    search: str | None = None,
    *,
    require_document_authorization: bool = False,
) -> dict[str, Any] | None:
    """Return the shared list predicates for the caller, or None when nothing is visible."""
    if not _can_read_unapproved_samples(principal):
        if sample_status not in (None, DatasetStatus.APPROVED):
            return None
        sample_status = DatasetStatus.APPROVED
    can_access_all_scopes = principal.can_access_all_scopes
    allowed_graph_scopes = None if can_access_all_scopes else set(principal.graph_scopes or set())
    allowed_corpus_ids = None if can_access_all_scopes else set(principal.corpus_ids or set())
    if not can_access_all_scopes and not allowed_graph_scopes:
        return None
    return {
        'task_id': task_id,
        'status': sample_status,
        'allowed_graph_scopes': allowed_graph_scopes,
        'allowed_corpus_ids': allowed_corpus_ids,
        'search': search.strip() if search else None,
        'filter_document_sources': document_sources_share_sqlite(
            document_store, business_repository
        ),
        'require_document_authorization': require_document_authorization,
        'require_graph_scope': True,
        'require_evidence': True,
        'require_document_group_match': True,
    }


@router.get(
    '/samples',
    response_model=list[DatasetSample],
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def list_samples(
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    task_id: str | None = Query(default=None, max_length=200),
    sample_status: Annotated[DatasetStatus | None, Query(alias='status')] = None,
    search: str | None = Query(default=None, max_length=500),
) -> list[DatasetSample]:
    filters = _sample_list_access(
        principal, document_store, business_repository, sample_status, task_id, search
    )
    if filters is None:
        return []
    samples = repository.list(**filters)
    visible: list[DatasetSample] = []
    for sample in samples:
        if await _sample_visible(sample, principal, document_store, business_repository, graphiti):
            visible.append(sample)
    return visible


@router.get(
    '/samples/counts',
    response_model=DatasetSampleCounts,
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def count_samples(
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    task_id: str | None = Query(default=None, max_length=200),
    sample_status: Annotated[DatasetStatus | None, Query(alias='status')] = None,
    search: str | None = Query(default=None, max_length=500),
) -> DatasetSampleCounts:
    filters = _sample_list_access(
        principal,
        document_store,
        business_repository,
        sample_status,
        task_id,
        search,
        require_document_authorization=True,
    )
    if filters is None:
        return DatasetSampleCounts(total=0)
    by_status: dict[str, int] = {}
    by_task: dict[str, int] = {}
    total = 0
    for row in repository.counts(**filters):
        count = int(row['sample_count'])
        total += count
        by_status[row['status']] = by_status.get(row['status'], 0) + count
        by_task[row['task_id']] = by_task.get(row['task_id'], 0) + count
    return DatasetSampleCounts(total=total, by_status=by_status, by_task=by_task)


@router.get(
    '/samples/page',
    response_model=DatasetSamplePage,
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def list_sample_page(
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    task_id: str | None = Query(default=None, max_length=200),
    sample_status: Annotated[DatasetStatus | None, Query(alias='status')] = None,
    search: str | None = Query(default=None, max_length=500),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> DatasetSamplePage:
    """Return one bounded page of authorized sample candidates.

    ``total`` counts the SQL-authorized candidate set, which shares every
    predicate with the page scan. Each returned item is still fully verified
    against the live graph and stored evidence before it is returned, so a
    candidate that fails that verification is simply not rendered. When the
    documents table is not shared with the sample repository, direct document
    references cannot be authorized in SQL and are excluded from the candidate
    set; the full list endpoint still authorizes each row against the document
    store.
    """
    filters = _sample_list_access(
        principal,
        document_store,
        business_repository,
        sample_status,
        task_id,
        search,
        require_document_authorization=True,
    )
    if filters is None:
        return DatasetSamplePage(items=[], total=0, limit=limit, offset=offset)
    # Counts and the scan share the same SQL candidate predicates, so an offset
    # always addresses the same ordered candidate set in both queries.
    total = repository.count(**filters, require_authorized_corrections=True)
    items: list[DatasetSample] = []
    scan_offset = offset
    scanned = 0
    # Bound how many authorized rows a single page may inspect, so rows hidden by
    # per-sample verification cannot turn a page request into an unbounded scan.
    scan_budget = limit * 8
    while len(items) < limit and scan_offset < total and scanned < scan_budget:
        batch = repository.list(
            **filters,
            require_authorized_corrections=True,
            limit=min(limit - len(items), scan_budget - scanned),
            offset=scan_offset,
        )
        if not batch:
            scan_offset = total
            break
        for sample in batch:
            if await _sample_visible(
                sample, principal, document_store, business_repository, graphiti
            ):
                items.append(sample)
        scan_offset += len(batch)
        scanned += len(batch)
    return DatasetSamplePage(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
        next_offset=scan_offset if scan_offset < total else None,
        review_tokens=_batch_review_tokens(items),
    )


@router.get(
    '/samples/{sample_id}',
    response_model=DatasetSample,
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def get_sample(
    sample_id: str,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    response: Response,
) -> DatasetSample:
    versioned_sample = repository.get_with_revision(sample_id)
    if versioned_sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    sample, _, revision = versioned_sample
    if not _can_read_unapproved_samples(principal) and sample.status is not DatasetStatus.APPROVED:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    _require_sample_scope(sample, principal, document_store, business_repository)
    await _verify_graph_edges(sample, graphiti, business_repository)
    # The strong validator is derived from the same stored row this response
    # displays, so a return decision can name exactly what the reviewer saw.
    response.headers['ETag'] = sample_revision_etag(revision)
    return sample


@router.post(
    '/samples/{sample_id}/score',
    response_model=DatasetSample,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def score_sample(
    sample_id: str,
    request: ScoreCandidatesRequest,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    settings: ZepEnvDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    admission: ModelCallAdmissionDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> DatasetSample:
    versioned_sample = repository.get_with_updated_at(sample_id)
    if versioned_sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    sample, sample_updated_at = versioned_sample
    _require_sample_scope(sample, principal, document_store, business_repository)
    _require_sample_not_returned(sample.sample_id, business_repository)
    await _verify_graph_edges(sample, graphiti, business_repository)
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for teacher scoring')
    validate_idempotency_key_header(idempotency_key)
    try:
        provider_config = bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise HTTPException(status_code=503, detail=PROVIDER_CONFIG_INVALID_ERROR) from error
    request_hash = model_request_hash(
        'teacher_scoring',
        {
            'sample_id': sample.sample_id,
            'sample_question': sample.question,
            'sample_scenario_context': sample.scenario_context,
            'sample_evidence': [reference.model_dump(mode='json') for reference in sample.evidence],
            'request': request.model_dump(mode='json'),
            'prompt_version': 'teacher-score.v1',
            'model_id': provider_config.model_id,
            'provider_fingerprint': provider_config.fingerprint,
        },
    )
    try:
        ticket = admission.admit(
            actor_subject=principal.subject,
            operation='teacher_scoring',
            request_hash=request_hash,
            resource_ref=f'sample:{sample.sample_id}',
            idempotency_key=idempotency_key,
        )
    except ModelCallAdmissionError as error:
        status_code, detail, headers = admission_rejection(error)
        raise HTTPException(status_code=status_code, detail=detail, headers=headers) from error

    if isinstance(ticket, ModelCallReplay):
        current = repository.get_with_updated_at(sample_id)
        if current is None or content_digest(current[0].model_dump(mode='json')) != ticket.outcome:
            raise HTTPException(status_code=409, detail=MODEL_CALL_STALE_DETAIL)
        return current[0]

    try:
        async with admission.hold_lease(ticket):
            evidence_payload = json.dumps(
                [reference.model_dump(mode='json') for reference in sample.evidence],
                ensure_ascii=False,
                sort_keys=True,
                separators=(',', ':'),
            )
            evidence_sha256 = hashlib.sha256(evidence_payload.encode()).hexdigest()
            scoring_recorded_at = utc_now().isoformat()
            teacher_scoring = {
                'actor': principal.subject,
                'model_id': settings.model_name,
                'prompt_version': 'teacher-score.v1',
                'rubric_version': request.rubric.version,
                'evidence_sha256': evidence_sha256,
                'scored_at': scoring_recorded_at,
            }
            updated = await score_candidates(
                sample=sample,
                request=request,
                llm_call=OpenAICompatibleGenerator(
                    api_key=environment_secret_provider(settings).openai_api_key() or '',
                    base_url=settings.openai_base_url,
                    model_id=settings.model_name,
                ),
                reward_model_version=settings.model_name,
                teacher_scoring=teacher_scoring,
            )
            updated.metadata = {
                **updated.metadata,
                'teacher_scoring': teacher_scoring,
            }
            database = business_repository._connection
            with business_repository._lock, database:
                database.execute('BEGIN IMMEDIATE')
                correction_errors = _correction_endpoint_errors(
                    updated,
                    business_repository,
                    document_store=document_store,
                    principal=principal,
                )
                if correction_errors:
                    raise DatasetSampleConflictError('; '.join(correction_errors))
                persisted = repository.update_review(
                    updated,
                    expected_status=sample.status,
                    expected_updated_at=sample_updated_at,
                    commit=False,
                )
                # The replay receipt commits with the scored sample and its audit
                # event, and the lease check is part of that same write: a stale
                # owner can never persist a score or a receipt for a newer lease.
                if not admission.complete(
                    ticket,
                    outcome=content_digest(persisted.model_dump(mode='json')),
                    connection=database,
                ):
                    raise DatasetSampleConflictError(MODEL_CALL_STALE_DETAIL)
                business_repository.record_audit(
                    actor=principal.subject,
                    action='dataset_sample_scored',
                    object_ref=sample.sample_id,
                    method='POST',
                    status_code=200,
                    commit=False,
                    details={
                        'model_id': settings.model_name,
                        'prompt_version': 'teacher-score.v1',
                        'rubric_version': request.rubric.version,
                        'completion_ids': [
                            candidate.completion_id for candidate in updated.completions
                        ],
                        'evidence_sha256': evidence_sha256,
                    },
                )
            return persisted
    except DatasetSampleConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=502, detail='teacher reward model scoring failed'
        ) from error
    finally:
        # No-op after a committed completion; releases the key after any
        # failure, cancellation or rolled-back partial write.
        with suppress(Exception):
            admission.fail(ticket)


@router.patch(
    '/samples/{sample_id}/review',
    response_model=DatasetSample,
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
async def review_sample(
    sample_id: str,
    review: SampleReview,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    if_match: Annotated[str | None, Header(alias='If-Match')] = None,
) -> DatasetSample:
    versioned_sample = repository.get_with_updated_at(sample_id)
    if versioned_sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    sample, sample_updated_at = versioned_sample
    _require_sample_scope(sample, principal, document_store, business_repository)
    _require_sample_not_returned(sample.sample_id, business_repository)
    await _verify_graph_edges(sample, graphiti, business_repository)
    # The precondition is checked only after the caller is authorized to see
    # the row, so a stale token can never distinguish hidden samples.
    _require_sample_review_precondition(sample, if_match)
    try:
        values = sample.model_dump()
        values.update(review.model_dump(exclude_unset=True))
        reason = review.reason.strip() if review.reason is not None else None
        values.pop('reason', None)
        if review.status is DatasetStatus.REJECTED and not reason:
            raise DatasetValidationError('rejected samples require a review reason')
        values['review_reason'] = (
            reason if review.status is DatasetStatus.REJECTED else sample.review_reason
        )
        updated = DatasetSample.model_validate(values)
        if updated.status is DatasetStatus.APPROVED and updated.chosen is not None and not reason:
            raise DatasetValidationError('approved preference samples require a review reason')
        if updated.status is DatasetStatus.APPROVED:
            validate_sample(updated)
            answer_errors = answer_validation_errors(updated)
            if answer_errors:
                raise DatasetValidationError('; '.join(answer_errors))
            relation_errors = _relation_review_errors(updated, business_repository)
            if relation_errors:
                raise DatasetValidationError('; '.join(relation_errors))
        if updated.chosen is not None:
            _set_preference_provenance(
                updated,
                reviewer=principal.subject,
                decided_at=utc_now().isoformat(),
                reason=reason,
            )
        if updated.status is DatasetStatus.APPROVED and updated.chosen is not None:
            validate_dpo_preference(updated)
        database = business_repository._connection
        with business_repository._lock, database:
            database.execute('BEGIN IMMEDIATE')
            if updated.status is DatasetStatus.APPROVED:
                relation_errors = _relation_review_errors(
                    updated,
                    business_repository,
                    document_store=document_store,
                    principal=principal,
                )
            else:
                relation_errors = _correction_endpoint_errors(
                    updated,
                    business_repository,
                    document_store=document_store,
                    principal=principal,
                )
            if relation_errors:
                raise DatasetSampleConflictError('; '.join(relation_errors))
            persisted = repository.update_review(
                updated,
                expected_status=sample.status,
                expected_updated_at=sample_updated_at,
                commit=False,
            )
            audit_details: dict[str, object] = {
                'status': updated.status.value,
                'reason': reason if updated.status is DatasetStatus.REJECTED else None,
            }
            if updated.status is DatasetStatus.APPROVED and updated.chosen is not None:
                audit_details.update(
                    {
                        'preference_source': updated.metadata.get('preference_source'),
                        'chosen_completion_id': updated.metadata.get('chosen_completion_id'),
                        'rejected_completion_id': updated.metadata.get('rejected_completion_id'),
                        'preference_reviewer': updated.metadata.get('preference_reviewer'),
                        'preference_decided_at': updated.metadata.get('preference_decided_at'),
                        'preference_reason': updated.metadata.get('preference_reason'),
                    }
                )
            business_repository.record_audit(
                actor=principal.subject,
                action=f'dataset_sample_review_{updated.status.value}',
                object_ref=updated.sample_id,
                method='PATCH',
                status_code=200,
                commit=False,
                details=audit_details,
            )
        return persisted
    except (ValidationError, DatasetValidationError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


class SampleReturnRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    reason: str

    @field_validator('reason')
    @classmethod
    def validate_reason(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed or len(trimmed) > SAMPLE_RETURN_REASON_MAX_LENGTH:
            raise ValueError(SAMPLE_RETURN_REASON_DETAIL)
        return trimmed


@router.post(
    '/samples/{sample_id}/return',
    response_model=SampleReturnReceipt,
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
async def return_sample_for_regeneration(
    sample_id: str,
    request: SampleReturnRequest,
    http_request: Request,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    queue: JobQueueDep,
    if_match: Annotated[str | None, Header(alias='If-Match')] = None,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> SampleReturnReceipt:
    """Return one eligible ``needs_review`` sample for later regeneration.

    This layer records the authorized point-in-time decision and its lineage
    anchor only. It does not enqueue preparation, generate a child, or append to
    the original task.
    """
    validate_idempotency_key_header(idempotency_key)
    # One wire-format header value only: repeated If-Match fields are ambiguous
    # even when each one is individually strong.
    if len(http_request.headers.getlist('if-match')) > 1:
        raise HTTPException(status_code=400, detail=SAMPLE_REVISION_INVALID_DETAIL)
    try:
        expected_revision = parse_if_match(if_match)
    except SampleRevisionRequired as error:
        raise HTTPException(status_code=428, detail=SAMPLE_REVISION_REQUIRED_DETAIL) from error
    except SampleRevisionInvalid as error:
        raise HTTPException(status_code=400, detail=SAMPLE_REVISION_INVALID_DETAIL) from error

    versioned_sample = repository.get_with_revision(sample_id)
    if versioned_sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    sample = versioned_sample[0]
    # Normal per-sample detail guard: hidden, out-of-scope or unverifiable
    # sources fail exactly like the detail read, before any return state leaks.
    _require_sample_scope(sample, principal, document_store, business_repository)
    # The live graph is part of that detail guard. Verify it before a receipt,
    # replay, return state or precondition can answer, so a parent whose
    # referenced edge changed fails exactly like GET /samples/{sample_id} even
    # when the SQLite rows and idempotency record are unchanged.
    await _verify_graph_edges(sample, graphiti, business_repository)

    request_key = (
        sample_return_request_key(idempotency_key, actor=principal.subject)
        if idempotency_key
        else None
    )
    legacy_request_key = (
        legacy_sample_return_request_key(idempotency_key) if idempotency_key else None
    )

    database = business_repository._connection
    with business_repository._lock:
        database.execute('BEGIN IMMEDIATE')
        try:
            row = database.execute(
                'SELECT payload, updated_at FROM dataset_samples WHERE sample_id = ?',
                (sample_id,),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail='dataset sample not found')
            stored_sample = DatasetSample.model_validate_json(row['payload'])
            stored_revision = dataset_sample_revision(row['payload'], row['updated_at'])
            request_sha256 = sample_return_request_sha256(
                sample_id=stored_sample.sample_id,
                pre_revision=expected_revision,
                reason=request.reason,
                actor=principal.subject,
            )
            return_store = SampleReturnStore(database)
            # The graph await above runs outside SQLite, so source access,
            # status or evidence may have changed since the early guard. Re-read
            # the persisted sample and revalidate its source under the write
            # transaction, where no other connection can commit, before a
            # replay receipt or any return state, manifest or audit can answer.
            _require_sample_scope(stored_sample, principal, document_store, business_repository)

            # A concurrent identical retry may have committed while this
            # request waited for the write lock; replay it instead of writing.
            replay = return_store.find_by_request_key(request_key)
            if (
                replay is None
                and legacy_request_key is not None
                and legacy_request_key != request_key
            ):
                legacy_replay = return_store.find_by_request_key(legacy_request_key)
                if legacy_replay is not None and legacy_replay.actor == principal.subject:
                    replay = legacy_replay
            if replay is not None:
                if replay.request_sha256 != request_sha256:
                    raise HTTPException(status_code=409, detail=SAMPLE_RETURN_KEY_REUSED_DETAIL)
                if _export_sample_binding_errors(stored_sample, business_repository):
                    raise HTTPException(status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL)
                database.rollback()
                return replay.receipt()
            if return_store.find_by_parent(sample_id) is not None:
                raise HTTPException(status_code=409, detail=SAMPLE_RETURN_ALREADY_RETURNED_DETAIL)
            if stored_sample.status is not DatasetStatus.NEEDS_REVIEW:
                raise HTTPException(status_code=409, detail=SAMPLE_RETURN_STATUS_DETAIL)
            if stored_revision != expected_revision:
                raise HTTPException(status_code=409, detail=SAMPLE_REVISION_STALE_DETAIL)

            if (
                'stage_sources_version' not in stored_sample.metadata
                or 'stage_sources' not in stored_sample.metadata
            ):
                raise HTTPException(status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL)
            if _stage_source_validation_errors(stored_sample, include_answer_validation=False):
                raise HTTPException(status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL)
            try:
                validate_sample(stored_sample, require_approved=False)
            except DatasetValidationError as error:
                raise HTTPException(
                    status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL
                ) from error
            if _export_sample_binding_errors(stored_sample, business_repository):
                raise HTTPException(status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL)

            try:
                task = business_repository.get_task(UUID(stored_sample.task_id))
                snapshot = business_repository.get_snapshot(
                    UUID(stored_sample.scenario_id), int(stored_sample.scenario_version)
                )
            except (TypeError, ValueError):
                task, snapshot = None, None
            if task is None or snapshot is None:
                raise HTTPException(status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL)

            sample_ids = repository.list_sample_ids(task_id=stored_sample.task_id)
            if stored_sample.sample_id not in sample_ids:
                raise HTTPException(status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL)
            ownership = _verified_generation_ownership(
                queue, task_id=stored_sample.task_id, sample_ids=sample_ids
            )

            # Root provenance comes only from the fenced child table a
            # regeneration transaction writes. A lineage marker without that
            # row fails closed.
            previous = return_store.find_for_child(sample_id)
            lineage_marker = stored_sample.metadata.get(SAMPLE_RETURN_LINEAGE_METADATA_KEY)
            if previous is None:
                if lineage_marker is not None:
                    raise HTTPException(status_code=409, detail=SAMPLE_RETURN_LINEAGE_DETAIL)
                root_sample_id = sample_id
                original_task_id = stored_sample.task_id
                previous_return_id = None
            else:
                marker_return_id = (
                    lineage_marker.get('return_id')
                    if isinstance(lineage_marker, Mapping)
                    else lineage_marker
                )
                if lineage_marker is not None and marker_return_id != previous.return_id:
                    raise HTTPException(status_code=409, detail=SAMPLE_RETURN_LINEAGE_DETAIL)
                root_sample_id = previous.root_sample_id
                original_task_id = previous.original_task_id
                previous_return_id = previous.return_id

            manifest = build_return_input_manifest(
                sample=stored_sample,
                task=task,
                snapshot=snapshot,
                ownership=ownership,
                root_sample_id=root_sample_id,
                original_task_id=original_task_id,
                previous_return_id=previous_return_id,
            )
            try:
                manifest_json, manifest_sha256 = freeze_return_manifest(manifest)
            except ValueError as error:
                raise HTTPException(
                    status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL
                ) from error
            return_id = new_sample_return_id(sample_id, expected_revision)
            updated = stored_sample.model_copy(update={'status': DatasetStatus.REJECTED})
            repository.update_review(
                updated,
                expected_status=DatasetStatus.NEEDS_REVIEW,
                expected_updated_at=row['updated_at'],
                commit=False,
            )
            post_row = database.execute(
                'SELECT payload, updated_at FROM dataset_samples WHERE sample_id = ?',
                (sample_id,),
            ).fetchone()
            post_revision = dataset_sample_revision(post_row['payload'], post_row['updated_at'])
            record = SampleReturnRecord(
                return_id=return_id,
                request_key=request_key,
                request_sha256=request_sha256,
                parent_sample_id=sample_id,
                root_sample_id=root_sample_id,
                original_task_id=original_task_id,
                previous_return_id=previous_return_id,
                generation_job_id=ownership.job_id,
                generation_request_hash=ownership.request_hash,
                generation_result_sha256=ownership.result_sha256,
                pre_revision=expected_revision,
                post_revision=post_revision,
                input_manifest_json=manifest_json,
                input_manifest_sha256=manifest_sha256,
                reason=request.reason,
                actor=principal.subject,
                created_at=utc_now().isoformat(),
            )
            return_store.insert(record)
            business_repository.record_audit(
                actor=principal.subject,
                action='dataset_sample_returned',
                object_ref=sample_id,
                method='POST',
                status_code=200,
                commit=False,
                details={
                    'return_id': return_id,
                    'pre_revision': expected_revision,
                    'post_revision': post_revision,
                    'input_manifest_sha256': manifest_sha256,
                    'root_sample_id': root_sample_id,
                    'original_task_id': original_task_id,
                    'previous_return_id': previous_return_id,
                    'generation_job_id': ownership.job_id,
                },
            )
            database.commit()
            return record.receipt()
        except BaseException:
            if database.in_transaction:
                database.rollback()
            raise


def _latest_regeneration_job(queue: SQLiteJobQueue, task_id: str):
    jobs = queue.list_generation_jobs(task_id)
    return jobs[-1] if jobs else None


@router.post(
    '/samples/{sample_id}/regenerate',
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def regenerate_returned_sample(
    sample_id: str,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    queue: JobQueueDep,
    settings: ZepEnvDep,
    graphiti: ZepGraphitiDep,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> JobResponse:
    """Queue the one bounded child regeneration for a returned sample.

    The return record, not the caller, fixes the parent revision, templates,
    model parameters and evidence. This endpoint authorizes the caller,
    revalidates the frozen manifest and admits one dedicated task and job in a
    single SQLite transaction; the worker performs the provider calls.
    """
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for generation')
    validate_idempotency_key_header(idempotency_key)
    try:
        provider_config = bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise HTTPException(status_code=503, detail=PROVIDER_CONFIG_INVALID_ERROR) from error
    repository = DatasetSampleRepository(business_repository)
    sample = repository.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    _require_sample_scope(sample, principal, document_store, business_repository)
    await _verify_graph_edges(sample, graphiti, business_repository)
    return_store = SampleReturnStore(business_repository._connection)
    record = return_store.find_by_parent(sample_id)
    if record is None:
        raise HTTPException(status_code=409, detail=SAMPLE_RETURN_REGENERATION_NOT_RETURNED_DETAIL)
    task_id = regeneration_task_id(record.return_id)
    existing_child = return_store.find_child(record.return_id)
    if existing_child is not None:
        existing_job = _latest_regeneration_job(queue, task_id)
        if existing_job is None:
            raise HTTPException(
                status_code=409, detail=SAMPLE_RETURN_REGENERATION_CHILD_EXISTS_DETAIL
            )
        return job_response(existing_job, task_id=task_id)
    allowed_corpus_ids = (
        None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    )
    try:
        plan_regeneration(sample, expected_model_id=provider_config.model_id)
        verified = verify_return_for_regeneration(
            business_repository=business_repository,
            queue=queue,
            document_store=document_store,
            allowed_corpus_ids=allowed_corpus_ids,
            return_id=record.return_id,
            parent_sample_id=sample_id,
        )
        require_regeneration_provider_binding(verified.manifest, provider_config)
    except SampleRegenerationError as error:
        raise HTTPException(status_code=409, detail=error.detail) from error
    request_fields = {
        'task_id': task_id,
        'return_id': record.return_id,
        'parent_sample_id': sample_id,
        'graph_scope': sample.metadata.get('graph_scope'),
        'corpus_ids': sorted(principal.corpus_ids or [])
        if not principal.can_access_all_scopes
        else [],
        'all_scopes': principal.can_access_all_scopes,
        'actor': principal.subject,
    }
    payload = {**request_fields, **provider_config.payload_fields()}
    if principal.user_id is not None:
        payload['actor_user_id'] = principal.user_id
    request_identity_payload = {
        **request_fields,
        'model_id': settings.model_name,
        'base_url': settings.openai_base_url,
    }

    def admit_regeneration(connection: sqlite3.Connection, _request_hash: str) -> None:
        """Revalidate and insert the dedicated task in the queue transaction.

        The guard runs after admission limits but before the job row, and the
        task insert is its last step. Any failure rolls the whole enqueue back,
        so a denied request can never leave an orphan task.
        """
        verified = verify_return_for_regeneration(
            business_repository=business_repository,
            queue=queue,
            document_store=document_store,
            allowed_corpus_ids=allowed_corpus_ids,
            return_id=record.return_id,
            parent_sample_id=sample_id,
        )
        require_regeneration_provider_binding(verified.manifest, provider_config)
        current = repository.get(sample_id)
        if current is None or current.status is not DatasetStatus.REJECTED:
            raise HTTPException(
                status_code=409, detail=SAMPLE_RETURN_REGENERATION_PROVENANCE_DETAIL
            )
        plan_regeneration(current, expected_model_id=provider_config.model_id)
        current_store = SampleReturnStore(connection)
        if current_store.find_child(record.return_id) is not None:
            raise HTTPException(
                status_code=409, detail=SAMPLE_RETURN_REGENERATION_CHILD_EXISTS_DETAIL
            )
        if queue.list_generation_jobs(task_id):
            raise HTTPException(
                status_code=409, detail=SAMPLE_RETURN_REGENERATION_JOB_CONFLICT_DETAIL
            )
        create_regeneration_task(connection, verified=verified)

    try:
        job = queue.enqueue(
            'dataset_generation',
            payload,
            idempotency_key=idempotency_key or regeneration_idempotency_key(record.return_id),
            quota_actor=principal.subject,
            request_identity_payload=request_identity_payload,
            pre_insert_guard=admit_regeneration,
        )
    except ActiveResourceConflictError as error:
        raise HTTPException(
            status_code=409, detail=SAMPLE_RETURN_REGENERATION_JOB_CONFLICT_DETAIL
        ) from error
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except QueueCapacityExceededError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ActorQuotaExceededError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except SampleRegenerationError as error:
        raise HTTPException(status_code=409, detail=error.detail) from error
    return job_response(job, task_id=task_id)


@router.post(
    '/datasets/export',
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def export_dataset(
    request: ExportRequest,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    export_repository: DatasetExportRepositoryDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    settings: ZepEnvDep = None,  # type: ignore[assignment]
) -> Response:
    code_version, code_version_issue = _production_code_version()
    if code_version_issue:
        raise HTTPException(status_code=422, detail=code_version_issue)
    samples, selection_truncated = await _matching_export_samples(
        request,
        repository=repository,
        business_repository=business_repository,
        document_store=document_store,
        principal=principal,
        graphiti=graphiti,
        max_samples=MAX_EXPORT_SAMPLES,
    )
    if selection_truncated:
        raise HTTPException(
            status_code=413,
            detail=(
                'export selection exceeds the allowed sample count of '
                f'{MAX_EXPORT_SAMPLES}; narrow the export filters'
            ),
        )
    if not samples:
        raise HTTPException(status_code=422, detail='no approved samples match the export filter')
    sample_failures = []
    export_samples: list[DatasetSample] = []
    for sample in samples:
        failures = _export_sample_validation_errors(sample, request.format)
        failures.extend(_export_sample_binding_errors(sample, business_repository))
        failures.extend(
            _sample_scope_errors(sample, principal, document_store, business_repository)
        )
        failures.extend(_relation_review_errors(sample, business_repository))
        failures.extend(await _graph_edge_errors(sample, graphiti, business_repository))
        if failures:
            sample_failures.append((sample.sample_id, failures))
        else:
            export_samples.append(sample)
    if sample_failures:
        raise HTTPException(
            status_code=422,
            detail='export sample validation failed: '
            + '; '.join(
                f'{sample_id}: {failures[0]}' for sample_id, failures in sample_failures[:10]
            ),
        )
    media_type, extension = {
        'alpaca': ('application/x-ndjson', 'jsonl'),
        'sharegpt': ('application/x-ndjson', 'jsonl'),
        'grpo': ('application/vnd.apache.parquet', 'parquet'),
        'dpo': ('application/x-ndjson', 'jsonl'),
        'llamafactory_sft': ('application/zip', 'zip'),
        'llamafactory_dpo': ('application/zip', 'zip'),
    }[request.format]
    schema_version = _dataset_schema_version(request.format, export_samples)
    try:
        content = _serialize_export_samples_bounded(export_samples, request)
    except ExportArtifactTooLarge as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except DatasetValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        if 'requires the optional pyarrow dependency' in str(error):
            raise HTTPException(
                status_code=501, detail='Parquet export dependencies are unavailable'
            ) from error
        raise

    try:
        validate_export_content(request.format, content)
    except DatasetValidationError as error:
        raise HTTPException(
            status_code=500, detail=f'generated export failed validation: {error}'
        ) from error
    except RuntimeError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    # The canonical package above is the artifact that gets retained. When the
    # caller opts in, derive the trainer-only copy from those same validated
    # bytes; the projection is never a substitute for the canonical archive.
    trainer_projection: bytes | None = None
    if request.trainer_only:
        try:
            trainer_projection = project_llamafactory_trainer_zip(
                content, format_name=request.format
            )
        except DatasetValidationError as error:
            raise HTTPException(
                status_code=422, detail=f'trainer-only projection failed: {error}'
            ) from error
        if len(trainer_projection) > MAX_EXPORT_ARTIFACT_BYTES:
            raise HTTPException(
                status_code=413,
                detail='trainer-only projection exceeds the allowed artifact size',
            )
    sample_source_document_ids: dict[str, set[str]] = {}
    for sample in export_samples:
        document_ids = {
            reference.document_id
            for reference in sample.evidence
            if reference.document_id is not None
        }
        dependency_document_ids = _required_correction_document_ids(sample, business_repository)
        if dependency_document_ids is None:
            raise HTTPException(
                status_code=422,
                detail='export source provenance bindings could not be verified',
            )
        document_ids.update(dependency_document_ids)
        sample_source_document_ids[sample.sample_id] = document_ids
    source_document_ids = {
        document_id
        for document_ids in sample_source_document_ids.values()
        for document_id in document_ids
    }
    source_document_metadata: dict[str, dict[str, str]] = {}
    for document_id in sorted(source_document_ids):
        document_metadata = _source_document_manifest_metadata(document_store, document_id)
        if document_metadata is not None:
            source_document_metadata[document_id] = document_metadata
    corpus_ids = {metadata['corpus_id'] for metadata in source_document_metadata.values()}
    source_document_versions = [
        source_document_metadata[document_id] for document_id in sorted(source_document_metadata)
    ]
    scenario_snapshot_versions: set[str] = set()
    scenario_snapshot_hashes: list[dict[str, str]] = []
    template_versions: set[str] = set()
    for sample in export_samples:
        snapshot_key = f'{sample.scenario_id}:{sample.scenario_version}'
        scenario_snapshot_versions.add(snapshot_key)
        try:
            snapshot = business_repository.get_snapshot(
                UUID(sample.scenario_id), int(sample.scenario_version)
            )
        except (TypeError, ValueError):
            snapshot = None
        if snapshot is not None:
            template_versions.add(f'{snapshot.template_id}:{snapshot.template_version}')
            snapshot_json = json.dumps(
                snapshot.data, ensure_ascii=False, sort_keys=True, separators=(',', ':')
            )
            scenario_snapshot_hashes.append(
                {
                    'snapshot': snapshot_key,
                    'sha256': hashlib.sha256(snapshot_json.encode()).hexdigest(),
                }
            )
    source_provenance_verified = (
        bool(source_document_ids)
        and source_document_ids == set(source_document_metadata)
        and all(
            metadata['graph_scope'] == sample.metadata.get('graph_scope')
            for sample in export_samples
            for document_id in sample_source_document_ids[sample.sample_id]
            for metadata in [source_document_metadata.get(document_id)]
            if metadata is not None
        )
    )
    if not source_provenance_verified:
        raise HTTPException(
            status_code=422, detail='export source provenance bindings could not be verified'
        )
    file_name = f'dataset.{extension}'
    # The retained manifest always describes the canonical artifact. The
    # projection is a derived response with its own hash recorded in the
    # manifest validation block.
    response_file_name = (
        f'dataset-trainer-only.{extension}' if trainer_projection is not None else file_name
    )
    export_filters = {
        'task_id': request.task_id,
        'format': request.format,
        'include_think': request.include_think,
        'status': DatasetStatus.APPROVED.value,
        'review_status': (
            request.review_status.value if request.review_status is not None else None
        ),
        'sample_ids': request.sample_ids,
        'sample_id_start': request.sample_id_start,
        'sample_id_end': request.sample_id_end,
        'scenario_id': str(request.scenario_id) if request.scenario_id else None,
        'scenario_snapshot_version': request.scenario_snapshot_version,
        'coverage_units': request.coverage_units,
        'corpus_ids': request.corpus_ids,
        'graph_scopes': request.graph_scopes,
    }
    if request.instruction is not None:
        export_filters['instruction'] = request.instruction
    if request.trainer_only:
        export_filters['trainer_only'] = True
    canonical_sha256 = hashlib.sha256(content).hexdigest()
    validation: dict[str, Any] = {
        'passed': True,
        'approved_only': True,
        'source_provenance_verified': source_provenance_verified,
        'schema_validated': True,
    }
    if trainer_projection is not None:
        validation['trainer_only_projection'] = {
            'schema_version': LLAMAFACTORY_TRAINER_PROJECTION_SCHEMA_VERSION,
            'source_schema_version': schema_version,
            'source_file_sha256': canonical_sha256,
            'file_sha256': hashlib.sha256(trainer_projection).hexdigest(),
            'removed_columns': ['metadata_json'],
            'canonical_artifact_retained': True,
        }
    manifest = new_export_manifest(
        actor=principal.subject,
        format=request.format,
        schema_version=schema_version,
        sample_ids=[sample.sample_id for sample in export_samples],
        filters=export_filters,
        graph_scopes={
            scope
            for sample in export_samples
            if isinstance((scope := sample.metadata.get('graph_scope')), str)
        },
        corpus_ids=corpus_ids,
        source_document_ids=source_document_ids,
        source_document_versions=source_document_versions,
        scenario_snapshot_versions=scenario_snapshot_versions,
        scenario_snapshot_hashes=sorted(
            scenario_snapshot_hashes, key=lambda item: item['snapshot']
        ),
        template_versions=template_versions,
        code_version=code_version,
        validation=validation,
        file_name=file_name,
        media_type=media_type,
        content=content,
        export_download_validity_days=business_repository.export_download_validity_days,
        settings=settings,
    )

    def before_persist() -> None:
        for expected in export_samples:
            current = repository.get(expected.sample_id)
            if current is None or current.status is not DatasetStatus.APPROVED:
                raise ValueError('dataset sample changed during export; retry export')
            validation_errors = _export_sample_validation_errors(current, request.format)
            if validation_errors:
                raise ValueError(validation_errors[0])
            if current.model_dump() != expected.model_dump():
                raise ValueError('dataset sample changed during export; retry export')
            binding_errors = _export_sample_binding_errors(current, business_repository)
            if binding_errors:
                raise ValueError(binding_errors[0])
            filter_errors = _sample_export_filter_errors(
                current, request, principal, document_store, business_repository
            )
            if filter_errors:
                raise ValueError(filter_errors[0])
            scope_errors = _sample_scope_errors(
                current, principal, document_store, business_repository
            )
            if scope_errors:
                raise ValueError(scope_errors[0])
            relation_errors = _relation_review_errors(
                current,
                business_repository,
                document_store=document_store,
                principal=principal,
            )
            if relation_errors:
                raise ValueError(relation_errors[0])
        disabled_sources = disabled_export_sources(business_repository, source_document_ids)
        if disabled_sources:
            raise ValueError(
                'disabled export source documents: ' + ', '.join(sorted(disabled_sources))
            )

    try:
        stored_manifest = export_repository.create(manifest, content, before_persist=before_persist)
    except DatasetExportQuotaExceededError as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    response_content = trainer_projection if trainer_projection is not None else content
    headers = {
        'Content-Disposition': f'attachment; filename="{response_file_name}"',
        'X-Dataset-Schema-Version': schema_version,
        'X-Dataset-Export-ID': str(stored_manifest.export_id),
        'X-Dataset-Artifact-Kind': (
            'trainer-only-projection' if trainer_projection is not None else 'canonical'
        ),
    }
    if trainer_projection is not None:
        headers['X-Dataset-Projection-Schema-Version'] = (
            LLAMAFACTORY_TRAINER_PROJECTION_SCHEMA_VERSION
        )
        headers['X-Dataset-Projection-Of'] = canonical_sha256
        headers['X-Dataset-Projection-File-SHA256'] = hashlib.sha256(trainer_projection).hexdigest()
    return Response(
        content=response_content,
        media_type=media_type,
        headers=headers,
    )


@router.get(
    '/datasets/exports',
    response_model=list[DatasetExportManifest],
    dependencies=[
        Depends(
            require_roles('reviewer', 'data_preparer', 'data_admin', 'system_admin', 'read_only')
        )
    ],
)
async def list_dataset_exports(
    export_repository: DatasetExportRepositoryDep,
    principal: BusinessPrincipalDep,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[DatasetExportManifest]:
    return export_repository.list(
        can_access_all_scopes=principal.can_access_all_scopes,
        graph_scopes=principal.graph_scopes,
        corpus_ids=principal.corpus_ids,
        limit=limit,
        offset=offset,
    )


@router.get(
    '/datasets/exports/{export_id}/download',
    dependencies=[Depends(require_roles('data_preparer', 'data_admin', 'system_admin'))],
)
async def download_dataset_export(
    export_id: UUID,
    export_repository: DatasetExportRepositoryDep,
    business_repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> Response:
    stored = export_repository.get(export_id)
    if stored is None:
        raise HTTPException(status_code=404, detail='dataset export not found')
    manifest, content = stored
    _require_dataset_export_access(manifest, principal)
    disabled_sources = disabled_export_sources(
        business_repository, set(manifest.source_document_ids)
    )
    if disabled_sources:
        raise HTTPException(
            status_code=409,
            detail='dataset export references disabled source documents: '
            + ', '.join(sorted(disabled_sources)),
        )
    now = utc_now()
    if manifest.revoked_at is not None:
        raise HTTPException(status_code=410, detail='dataset export has been revoked')
    if manifest.expires_at <= now:
        raise HTTPException(status_code=410, detail='dataset export has expired')
    if hashlib.sha256(content).hexdigest() != manifest.file_sha256:
        raise HTTPException(status_code=500, detail='dataset export integrity check failed')
    business_repository.record_audit(
        actor=principal.subject,
        action='dataset_export_downloaded',
        object_ref=str(manifest.export_id),
        method='GET',
        status_code=200,
    )
    return Response(
        content=content,
        media_type=manifest.media_type,
        headers={
            'Content-Disposition': f'attachment; filename="{manifest.file_name}"',
            'X-Dataset-Schema-Version': manifest.schema_version,
            'X-Dataset-Export-ID': str(manifest.export_id),
        },
    )


class DatasetExportRevokeRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    reason: str = Field(min_length=1, max_length=500)


@router.post(
    '/datasets/exports/{export_id}/revoke',
    response_model=DatasetExportManifest,
    dependencies=[Depends(require_roles('data_admin', 'system_admin'))],
)
async def revoke_dataset_export(
    export_id: UUID,
    request: DatasetExportRevokeRequest,
    export_repository: DatasetExportRepositoryDep,
    business_repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
) -> DatasetExportManifest:
    stored = export_repository.get(export_id)
    if stored is None:
        raise HTTPException(status_code=404, detail='dataset export not found')
    manifest, _ = stored
    _require_dataset_export_access(manifest, principal)
    if manifest.revoked_at is not None:
        raise HTTPException(status_code=409, detail='dataset export is already revoked')
    try:
        revoked = export_repository.revoke(
            export_id, actor=principal.subject, reason=request.reason
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if revoked is None:
        raise HTTPException(status_code=404, detail='dataset export not found')
    return revoked


def _dataset_export_visible(manifest: DatasetExportManifest, principal: BusinessPrincipal) -> bool:
    if principal.can_access_all_scopes:
        return True
    return bool(
        manifest.graph_scopes
        and principal.graph_scopes is not None
        and set(manifest.graph_scopes).issubset(principal.graph_scopes)
        and manifest.corpus_ids
        and principal.corpus_ids is not None
        and set(manifest.corpus_ids).issubset(principal.corpus_ids)
    )


def _can_read_unapproved_samples(principal: BusinessPrincipal) -> bool:
    return bool(
        principal.roles.intersection(
            {
                BusinessRole.DATA_ADMIN,
                BusinessRole.DATA_PREPARER,
                BusinessRole.REVIEWER,
                BusinessRole.SYSTEM_ADMIN,
            }
        )
    )


def _require_dataset_export_access(
    manifest: DatasetExportManifest, principal: BusinessPrincipal
) -> None:
    if not _dataset_export_visible(manifest, principal):
        raise HTTPException(status_code=404, detail='dataset export not found')


def _require_sample_not_returned(sample_id: str, business_repository: BusinessRepository) -> None:
    """Deny review and scoring before they do work on a returned parent."""
    if SampleReturnStore(business_repository._connection).find_by_parent(sample_id) is not None:
        raise HTTPException(status_code=409, detail=SAMPLE_RETURN_ALREADY_RETURNED_DETAIL)


def _verified_generation_ownership(
    queue: SQLiteJobQueue,
    *,
    task_id: str,
    sample_ids: list[str],
) -> GenerationOwnership:
    """Require one verifiable generation request whose stored result owns samples."""
    ownership = verified_generation_ownership(queue, task_id=task_id, sample_ids=sample_ids)
    if ownership is None:
        raise HTTPException(status_code=409, detail=SAMPLE_RETURN_PROVENANCE_DETAIL)
    return ownership


def _require_sample_scope(
    sample: DatasetSample,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepositoryDep,
    *,
    verify_scenario: bool = True,
) -> None:
    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str):
        raise HTTPException(status_code=403, detail='sample graph scope is not assigned')
    require_graph_scope(principal, graph_scope)
    scenario_references = [ref for ref in sample.evidence if ref.kind == 'scenario_field']
    if verify_scenario and (
        scenario_references
        or sample.scenario_context
        or 'scenario_evidence_version' in sample.metadata
    ):
        try:
            scenario_id = UUID(sample.scenario_id)
            scenario_version = int(sample.scenario_version)
        except (TypeError, ValueError) as error:
            raise HTTPException(
                status_code=403, detail='sample scenario reference is invalid'
            ) from error
        snapshot = business_repository.get_snapshot(scenario_id, scenario_version)
        if (
            snapshot is None
            or sample.provenance.scenario_snapshot_id
            != f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
        ):
            raise HTTPException(status_code=403, detail='sample scenario snapshot is invalid')
        expected_context = json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True)
        if sample.scenario_context and sample.scenario_context != expected_context:
            raise HTTPException(status_code=403, detail='sample scenario context is invalid')
        scenario_errors = _scenario_field_errors(sample, snapshot)
        if scenario_errors:
            raise HTTPException(status_code=403, detail=scenario_errors[0])
    package_errors = _evidence_package_errors(sample, business_repository)
    if package_errors:
        raise HTTPException(status_code=403, detail=package_errors[0])
    source_references: dict[str, EvidenceRef] = {}
    graph_edges = []
    for evidence in sample.evidence:
        if evidence.kind == 'scenario_field' and evidence.field_path:
            continue
        if evidence.document_id is None:
            raise HTTPException(status_code=403, detail='sample source provenance is incomplete')
        document = document_store.get(evidence.document_id)
        if document is None or document.group_id != graph_scope:
            raise HTTPException(status_code=403, detail='sample source is outside its graph scope')
        if any(
            (getattr(evidence, field, '') or '') != (getattr(document, field, '') or '')
            for field in EVIDENCE_DECLARATION_FIELDS
        ):
            raise HTTPException(
                status_code=403, detail='sample source declarations do not match its document'
            )
        if not principal.can_access_all_scopes and (
            principal.corpus_ids is None or document.corpus_id not in principal.corpus_ids
        ):
            raise HTTPException(status_code=403, detail='sample corpus scope is not assigned')
        if document.source_format == 'pdf':
            if (
                evidence.page_start is None
                or evidence.page_end is None
                or evidence.page_end > document.page_count
            ):
                raise HTTPException(status_code=403, detail='sample source page range is invalid')
        elif not evidence.source_locators:
            raise HTTPException(
                status_code=403, detail='sample source block location is incomplete'
            )
        if evidence.kind in {'episode', 'document_chunk'}:
            if not verified_stored_episode_reference(
                evidence,
                document_store=document_store,
                graph_scope=graph_scope,
                allowed_corpus_ids=(
                    None if principal.can_access_all_scopes else principal.corpus_ids or set()
                ),
            ):
                raise HTTPException(status_code=403, detail='sample source evidence is invalid')
            if evidence.kind == 'episode':
                source_references[evidence.source_id] = evidence
        elif evidence.kind == 'graph_edge':
            graph_edges.append(evidence)
        else:
            raise HTTPException(status_code=403, detail='sample source evidence is unsupported')

    for evidence in graph_edges:
        if not evidence.episode_source_ids:
            raise HTTPException(status_code=403, detail='sample graph edge has no verified source')
        source_refs = [
            source_references.get(source_id) for source_id in evidence.episode_source_ids
        ]
        matching_sources = [
            reference
            for reference in source_refs
            if reference is not None
            and reference.document_id == evidence.document_id
            and reference.source_title == evidence.source_title
            and reference.page_start == evidence.page_start
            and reference.page_end == evidence.page_end
            and reference.source_locators == evidence.source_locators
            and reference.file_sha256 == evidence.file_sha256
            and reference.chunk_id == evidence.chunk_id
            and reference.chunk_sha256 == evidence.chunk_sha256
            and reference.parser_version == evidence.parser_version
            and reference.chunking_strategy_version == evidence.chunking_strategy_version
            and reference.enrichment_model_ids == evidence.enrichment_model_ids
        ]
        if (
            len([reference for reference in source_refs if reference is not None])
            != len(evidence.episode_source_ids)
            or not matching_sources
        ):
            raise HTTPException(
                status_code=403, detail='sample graph edge source evidence is invalid'
            )
    if not source_references:
        raise HTTPException(status_code=403, detail='sample has no verified graph source evidence')
    dependency_errors = sample_correction_dependency_errors(sample, business_repository)
    if dependency_errors:
        raise HTTPException(status_code=403, detail=dependency_errors[0])
    try:
        dependency_document_ids = sample_correction_document_ids(sample, business_repository)
    except ValueError as error:
        raise HTTPException(
            status_code=403, detail='sample correction dependencies could not be verified'
        ) from error
    dependency_errors = _correction_dependency_document_errors(
        dependency_document_ids,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
    )
    if dependency_errors:
        raise HTTPException(status_code=403, detail=dependency_errors[0])


async def _verify_graph_edges(
    sample: DatasetSample,
    graphiti: ZepGraphitiDep,
    business_repository: BusinessRepository | None = None,
) -> None:
    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str) or not graph_scope.strip():
        raise HTTPException(status_code=403, detail='sample graph scope is not assigned')
    edge_references = [reference for reference in sample.evidence if reference.kind == 'graph_edge']
    if not edge_references:
        return
    edge_ids = [reference.source_id for reference in edge_references]
    try:
        edges = await graphiti.edges.entity.get_by_uuids(edge_ids, graph_scope)
    except Exception as error:
        raise HTTPException(
            status_code=403, detail='sample graph edge verification failed'
        ) from error
    edges_by_id = {edge.uuid: edge for edge in edges}
    corrections: dict[str, EndpointCorrection] = {}
    if business_repository is not None:
        try:
            corrections = get_corrections(business_repository, graph_scope, edge_ids)
        except ValueError as error:
            raise HTTPException(
                status_code=403, detail='sample graph edge verification failed'
            ) from error
        dependency_errors = _correction_dependency_pin_errors(sample, corrections)
        if dependency_errors:
            raise HTTPException(status_code=403, detail='sample graph edge verification failed')
    episode_references = {
        reference.source_id: reference
        for reference in sample.evidence
        if reference.kind == 'episode'
    }
    for reference in edge_references:
        edge = edges_by_id.get(reference.source_id)
        if (
            edge is None
            or edge.group_id != graph_scope
            or edge.fact[:10_000] != reference.excerpt
            or normalize_episode_ids(edge.episodes) != reference.episode_source_ids
            or (reference.relation_name is not None and reference.relation_name != edge.name)
        ):
            raise HTTPException(status_code=403, detail='sample graph edge verification failed')
        correction = corrections.get(reference.source_id)
        if reference.relation_name is None:
            if correction is not None:
                raise HTTPException(status_code=403, detail='sample graph edge verification failed')
            continue
        sources = [episode_references.get(source_id) for source_id in reference.episode_source_ids]
        if not sources or any(source is None for source in sources):
            raise HTTPException(status_code=403, detail='sample graph edge verification failed')
        source_refs = [source for source in sources if source is not None]
        raw_evidence_sha256 = relation_evidence_hash(
            edge.fact,
            source_refs,
            graph_scope=graph_scope,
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
            raise HTTPException(
                status_code=403, detail='sample graph edge verification failed'
            ) from None
        if (
            reference.source_node_uuid != source_node_uuid
            or reference.target_node_uuid != target_node_uuid
        ):
            raise HTTPException(status_code=403, detail='sample graph edge verification failed')


async def _sample_visible(
    sample: DatasetSample,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepositoryDep,
    graphiti: ZepGraphitiDep,
    *,
    verify_scenario: bool = True,
) -> bool:
    try:
        _require_sample_scope(
            sample,
            principal,
            document_store,
            business_repository,
            verify_scenario=verify_scenario,
        )
        await _verify_graph_edges(sample, graphiti, business_repository)
    except HTTPException:
        return False
    return bool(sample.evidence)


def _set_preference_provenance(
    sample: DatasetSample,
    *,
    reviewer: str,
    decided_at: str,
    reason: str | None,
) -> None:
    if sample.chosen is None or sample.rejected is None:
        raise DatasetValidationError('chosen and rejected must be selected together')
    if sample.chosen == sample.rejected or sample.rubric is None or not sample.completions:
        raise DatasetValidationError(
            'DPO preference must select distinct teacher-scored candidates'
        )
    chosen = [item for item in sample.completions if item.answer == sample.chosen]
    rejected = [item for item in sample.completions if item.answer == sample.rejected]
    if len(chosen) != 1 or len(rejected) != 1:
        raise DatasetValidationError(
            'chosen and rejected must identify unique teacher-scored completions'
        )
    completion_ids = [item.completion_id for item in sample.completions]
    if len(completion_ids) != len(set(completion_ids)):
        raise DatasetValidationError('teacher-scored completion identifiers must be distinct')
    if chosen[0].completion_id == rejected[0].completion_id:
        raise DatasetValidationError(
            'chosen and rejected must identify distinct teacher-scored completions'
        )
    trimmed_reviewer = reviewer.strip()
    trimmed_reason = reason.strip() if reason is not None else ''
    if not trimmed_reviewer or not decided_at or not trimmed_reason:
        raise DatasetValidationError(
            'DPO preference selection requires a reviewer, decision time, and review reason'
        )
    sample.metadata = {
        **sample.metadata,
        'preference_source': 'teacher_scored_candidates_human_selected',
        'chosen_completion_id': chosen[0].completion_id,
        'rejected_completion_id': rejected[0].completion_id,
        'preference_reviewer': trimmed_reviewer,
        'preference_decided_at': decided_at,
        'preference_reason': trimmed_reason,
    }
