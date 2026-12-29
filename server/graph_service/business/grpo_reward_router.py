from __future__ import annotations

from contextlib import suppress
from typing import Annotated
from uuid import UUID

from business_core.datasets import DatasetSample, DatasetStatus
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.decision_chain_router import GraphScopeQuery
from graph_service.business.decision_chains import (
    decision_chain_correction_dependencies_visible,
)
from graph_service.business.documents_router import DocumentStoreDep, ModelCallAdmissionDep
from graph_service.business.generation import (
    DatasetSampleRepository,
    OpenAICompatibleGenerator,
)
from graph_service.business.generation_router import (
    SAMPLE_READ_ROLES,
    DatasetSampleRepositoryDep,
    _can_read_unapproved_samples,
    _require_sample_not_returned,
    _require_sample_scope,
    _verify_graph_edges,
)
from graph_service.business.grpo_rewards import (
    GRPO_TEACHER_PROMPT_VERSION,
    GrpoRewardArtifact,
    GrpoRewardConflictError,
    GrpoRewardNotFoundError,
    GrpoRewardRequest,
    GrpoRewardValidationError,
    GrpoRewardVersionConflictError,
    evaluate_grpo_candidates,
    get_grpo_reward_artifact,
    get_grpo_reward_versions,
    grpo_reward_request_sha256,
    list_grpo_rewards_for_sample,
    load_accepted_reward_rubric,
    persist_grpo_reward_artifact,
    review_grpo_reward_artifact,
    rubric_snapshot_from_chain_rubric,
    validate_sample_reward_binding,
)
from graph_service.business.jobs_router import validate_idempotency_key_header
from graph_service.business.model_admission import (
    MODEL_CALL_STALE_DETAIL,
    ModelCallAdmissionError,
    ModelCallReplay,
    admission_rejection,
    model_request_hash,
)
from graph_service.business.models import ScenarioSnapshot, utc_now
from graph_service.business.provider_config import (
    PROVIDER_CONFIG_INVALID_ERROR,
    ProviderConfigInvalidError,
    bind_provider_config,
)
from graph_service.business.repository import BusinessRepository
from graph_service.business.router import BusinessRepositoryDep
from graph_service.config import ZepEnvDep
from graph_service.zep_graphiti import ZepGraphitiDep

router = APIRouter(
    prefix='/api/v1', tags=['grpo-rewards'], dependencies=[Depends(get_business_principal)]
)

GRPO_REWARD_NOT_FOUND_DETAIL = 'GRPO reward artifact not found'
GRPO_REWARD_BINDING_INVALID_DETAIL = 'GRPO reward binding is invalid'
GRPO_REWARD_STATE_CONFLICT_DETAIL = 'GRPO reward state conflict'
GRPO_REWARD_VERSION_CONFLICT_DETAIL = 'GRPO reward changed; reload before retrying'
GRPO_REWARD_REVIEW_INVALID_DETAIL = 'GRPO reward review request is invalid'
GRPO_REWARD_SCORING_FAILED_DETAIL = 'teacher reward model scoring failed'
GRPO_REWARD_MODEL_REQUIRED_DETAIL = 'LLM_MODEL_ID is required for teacher scoring'


class GrpoRewardReviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    action: str = Field(pattern=r'^(accept|reject)$')
    note: str = Field(default='', max_length=4000)
    expected_version: int = Field(ge=1)

    @model_validator(mode='after')
    def validate_review_note(self) -> GrpoRewardReviewRequest:
        if self.action == 'reject' and not self.note.strip():
            raise ValueError('a review note is required for rejection')
        return self


def _sample_scope(sample: DatasetSample, graph_scope: str) -> str:
    sample_scope = sample.metadata.get('graph_scope')
    if not isinstance(sample_scope, str) or not sample_scope.strip():
        raise HTTPException(status_code=403, detail='sample graph scope is not assigned')
    if sample_scope != graph_scope:
        raise HTTPException(
            status_code=409,
            detail=GRPO_REWARD_STATE_CONFLICT_DETAIL,
        )
    return sample_scope


def _load_visible_sample(
    *,
    sample_id: str,
    repository: DatasetSampleRepository,
    business_repository: BusinessRepository,
    principal: BusinessPrincipal,
    document_store,
    graph_scope: str,
) -> DatasetSample:
    sample = repository.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    if not _can_read_unapproved_samples(principal) and sample.status is not DatasetStatus.APPROVED:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    _sample_scope(sample, graph_scope)
    _require_sample_scope(sample, principal, document_store, business_repository)
    return sample


def _load_sample_snapshot(
    business_repository: BusinessRepository,
    sample: DatasetSample,
    graph_scope: str,
) -> ScenarioSnapshot:
    try:
        scenario_id = UUID(sample.scenario_id)
        scenario_version = int(sample.scenario_version)
    except (TypeError, ValueError) as error:
        raise GrpoRewardValidationError('sample scenario reference is invalid') from error
    snapshot = business_repository.get_snapshot(scenario_id, scenario_version)
    if snapshot is None:
        raise GrpoRewardValidationError('sample scenario snapshot is unavailable')
    if snapshot.graph_scope != graph_scope:
        raise GrpoRewardValidationError(
            'scenario snapshot graph scope does not match request graph scope'
        )
    return snapshot


def _sample_corpus_ids(sample: DatasetSample, graph_scope: str, document_store) -> set[str]:
    corpus_ids: set[str] = set()
    for reference in sample.evidence:
        if reference.kind == 'scenario_field':
            continue
        if reference.document_id is None:
            raise GrpoRewardValidationError('sample evidence source is incomplete')
        document = document_store.get(reference.document_id)
        if document is None or getattr(document, 'group_id', None) != graph_scope:
            raise GrpoRewardValidationError('sample evidence is outside the request graph scope')
        corpus_id = getattr(document, 'corpus_id', None)
        if not isinstance(corpus_id, str) or not corpus_id.strip():
            raise GrpoRewardValidationError('sample evidence has no corpus scope')
        corpus_ids.add(corpus_id)
    return corpus_ids


def _visible_rubric(
    *,
    repository: BusinessRepository,
    document_store,
    principal: BusinessPrincipal,
    graph_scope: str,
    rubric_id: UUID,
    rubric_version: int,
):
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    rubric, chain = load_accepted_reward_rubric(
        repository,
        rubric_id=rubric_id,
        rubric_version=rubric_version,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )
    if not decision_chain_correction_dependencies_visible(
        chain,
        repository=repository,
        document_store=document_store,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    ):
        raise GrpoRewardNotFoundError('accepted chain rubric version not found')
    return rubric, chain


def _visible_reward_for_sample(
    *,
    artifact: GrpoRewardArtifact,
    sample: DatasetSample,
    principal: BusinessPrincipal,
    document_store,
    business_repository: BusinessRepository,
    graph_scope: str,
) -> None:
    if artifact.graph_scope != graph_scope:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    if sample.metadata.get('graph_scope') != graph_scope:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    if not principal.can_access_all_scopes:
        allowed = set(principal.corpus_ids or set())
        if not set(artifact.rubric.corpus_scope).issubset(allowed):
            raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    if not _can_read_unapproved_samples(principal) and sample.status is not DatasetStatus.APPROVED:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    _require_sample_scope(sample, principal, document_store, business_repository)


@router.post(
    '/samples/{sample_id}/grpo-rewards',
    response_model=GrpoRewardArtifact,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def create_sample_grpo_reward_endpoint(
    sample_id: str,
    request: GrpoRewardRequest,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    settings: ZepEnvDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    admission: ModelCallAdmissionDep,
    graph_scope: GraphScopeQuery,
    idempotency_key: Annotated[str | None, Header(alias='Idempotency-Key')] = None,
) -> GrpoRewardArtifact:
    require_graph_scope(principal, graph_scope)
    versioned_sample = repository.get_with_updated_at(sample_id)
    if versioned_sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    sample, sample_updated_at = versioned_sample
    if not _can_read_unapproved_samples(principal) and sample.status is not DatasetStatus.APPROVED:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    _sample_scope(sample, graph_scope)
    _require_sample_scope(sample, principal, document_store, business_repository)
    _require_sample_not_returned(sample.sample_id, business_repository)
    await _verify_graph_edges(sample, graphiti, business_repository)
    if sample.status in {DatasetStatus.APPROVED, DatasetStatus.REJECTED}:
        raise HTTPException(status_code=409, detail=GRPO_REWARD_STATE_CONFLICT_DETAIL)
    if not settings.model_name:
        raise HTTPException(status_code=503, detail=GRPO_REWARD_MODEL_REQUIRED_DETAIL)
    validate_idempotency_key_header(idempotency_key)
    try:
        provider_config = bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise HTTPException(status_code=503, detail=PROVIDER_CONFIG_INVALID_ERROR) from error
    try:
        snapshot = _load_sample_snapshot(business_repository, sample, graph_scope)
        rubric, _chain = _visible_rubric(
            repository=business_repository,
            document_store=document_store,
            principal=principal,
            graph_scope=graph_scope,
            rubric_id=request.rubric_id,
            rubric_version=request.rubric_version,
        )
        rubric_snapshot = rubric_snapshot_from_chain_rubric(rubric)
        validate_sample_reward_binding(
            sample=sample,
            snapshot=snapshot,
            rubric=rubric_snapshot,
            graph_scope=graph_scope,
            expected_prompt_sha256=request.expected_prompt_sha256,
            expected_scenario_snapshot_id=request.expected_scenario_snapshot_id,
            expected_evidence_sha256=request.expected_evidence_sha256,
            sample_corpus_ids=_sample_corpus_ids(sample, graph_scope, document_store),
        )
    except GrpoRewardNotFoundError as error:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL) from error
    except GrpoRewardConflictError as error:
        raise HTTPException(status_code=409, detail=GRPO_REWARD_STATE_CONFLICT_DETAIL) from error
    except GrpoRewardValidationError as error:
        raise HTTPException(status_code=422, detail=GRPO_REWARD_BINDING_INVALID_DETAIL) from error
    binding_sha256 = grpo_reward_request_sha256(
        sample=sample,
        snapshot=snapshot,
        rubric=rubric_snapshot,
        request=request,
        graph_scope=graph_scope,
        teacher_model_id=settings.model_name,
        teacher_prompt_version=GRPO_TEACHER_PROMPT_VERSION,
        provider_fingerprint=provider_config.fingerprint,
        sample_updated_at=sample_updated_at,
    )
    request_hash = model_request_hash(
        'grpo_reward_scoring',
        {
            'binding_sha256': binding_sha256,
            'model_id': provider_config.model_id,
            'provider_fingerprint': provider_config.fingerprint,
        },
    )
    try:
        ticket = admission.admit(
            actor_subject=principal.subject,
            operation='grpo_reward_scoring',
            request_hash=request_hash,
            resource_ref=f'sample:{sample.sample_id}',
            idempotency_key=idempotency_key,
        )
    except ModelCallAdmissionError as error:
        status_code, detail, headers = admission_rejection(error)
        raise HTTPException(status_code=status_code, detail=detail, headers=headers) from error
    if isinstance(ticket, ModelCallReplay):
        try:
            reward_id = UUID(ticket.outcome)
        except ValueError as error:
            raise HTTPException(status_code=409, detail=MODEL_CALL_STALE_DETAIL) from error
        replayed = get_grpo_reward_artifact(
            business_repository,
            reward_id,
            version=1,
            graph_scope=graph_scope,
        )
        current = repository.get_with_updated_at(sample_id)
        if (
            replayed is None
            or replayed.request_sha256 != request_hash
            or current is None
            or current[1] != replayed.sample_updated_at
        ):
            raise HTTPException(status_code=409, detail=MODEL_CALL_STALE_DETAIL)
        return replayed
    try:
        async with admission.hold_lease(ticket):
            scored_at = utc_now()
            artifact = await evaluate_grpo_candidates(
                sample=sample,
                snapshot=snapshot,
                rubric=rubric,
                chain=_chain,
                request=request,
                graph_scope=graph_scope,
                llm_call=OpenAICompatibleGenerator(
                    api_key=settings.openai_api_key,
                    base_url=settings.openai_base_url,
                    model_id=settings.model_name,
                ),
                teacher_model_id=settings.model_name,
                teacher_prompt_version=GRPO_TEACHER_PROMPT_VERSION,
                actor=principal.subject,
                scored_at=scored_at,
                sample_updated_at=sample_updated_at,
                sample_corpus_ids=_sample_corpus_ids(sample, graph_scope, document_store),
                provider_fingerprint=provider_config.fingerprint,
                request_sha256=request_hash,
            )
            database = business_repository._connection
            with business_repository._lock, database:
                database.execute('BEGIN IMMEDIATE')
                persisted = persist_grpo_reward_artifact(
                    business_repository,
                    artifact,
                    actor=principal.subject,
                    commit=False,
                )
                if not admission.complete(
                    ticket,
                    outcome=str(persisted.reward_id),
                    connection=database,
                ):
                    raise GrpoRewardConflictError(MODEL_CALL_STALE_DETAIL)
            return persisted
    except GrpoRewardVersionConflictError as error:
        raise HTTPException(status_code=409, detail=GRPO_REWARD_VERSION_CONFLICT_DETAIL) from error
    except GrpoRewardConflictError as error:
        raise HTTPException(status_code=409, detail=GRPO_REWARD_STATE_CONFLICT_DETAIL) from error
    except GrpoRewardNotFoundError as error:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL) from error
    except GrpoRewardValidationError as error:
        raise HTTPException(status_code=422, detail=GRPO_REWARD_BINDING_INVALID_DETAIL) from error
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=502, detail=GRPO_REWARD_SCORING_FAILED_DETAIL) from error
    finally:
        with suppress(Exception):
            admission.fail(ticket)


@router.get(
    '/samples/{sample_id}/grpo-rewards',
    response_model=list[GrpoRewardArtifact],
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def list_sample_grpo_rewards_endpoint(
    sample_id: str,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    graph_scope: GraphScopeQuery,
) -> list[GrpoRewardArtifact]:
    require_graph_scope(principal, graph_scope)
    sample = _load_visible_sample(
        sample_id=sample_id,
        repository=repository,
        business_repository=business_repository,
        principal=principal,
        document_store=document_store,
        graph_scope=graph_scope,
    )
    await _verify_graph_edges(sample, graphiti, business_repository)
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    return list_grpo_rewards_for_sample(
        business_repository,
        sample_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )


@router.get(
    '/grpo-rewards/{reward_id}',
    response_model=GrpoRewardArtifact,
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def get_grpo_reward_endpoint(
    reward_id: UUID,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    graph_scope: GraphScopeQuery,
    version: Annotated[int | None, Query(ge=1)] = None,
) -> GrpoRewardArtifact:
    require_graph_scope(principal, graph_scope)
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    artifact = get_grpo_reward_artifact(
        business_repository,
        reward_id,
        version,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )
    if artifact is None:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    sample = repository.get(artifact.sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    _visible_reward_for_sample(
        artifact=artifact,
        sample=sample,
        principal=principal,
        document_store=document_store,
        business_repository=business_repository,
        graph_scope=graph_scope,
    )
    await _verify_graph_edges(sample, graphiti, business_repository)
    return artifact


@router.get(
    '/grpo-rewards/{reward_id}/versions',
    response_model=list[GrpoRewardArtifact],
    dependencies=[Depends(require_roles(*SAMPLE_READ_ROLES))],
)
async def list_grpo_reward_versions_endpoint(
    reward_id: UUID,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    graph_scope: GraphScopeQuery,
) -> list[GrpoRewardArtifact]:
    require_graph_scope(principal, graph_scope)
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    versions = get_grpo_reward_versions(
        business_repository,
        reward_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )
    if not versions:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    sample = repository.get(versions[0].sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    _visible_reward_for_sample(
        artifact=versions[0],
        sample=sample,
        principal=principal,
        document_store=document_store,
        business_repository=business_repository,
        graph_scope=graph_scope,
    )
    await _verify_graph_edges(sample, graphiti, business_repository)
    return versions


@router.post(
    '/grpo-rewards/{reward_id}/review',
    response_model=GrpoRewardArtifact,
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
async def review_grpo_reward_endpoint(
    reward_id: UUID,
    request: GrpoRewardReviewRequest,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    graph_scope: GraphScopeQuery,
) -> GrpoRewardArtifact:
    require_graph_scope(principal, graph_scope)
    allowed = None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    artifact = get_grpo_reward_artifact(
        business_repository,
        reward_id,
        graph_scope=graph_scope,
        allowed_corpus_ids=allowed,
    )
    if artifact is None:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    sample = repository.get(artifact.sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL)
    _visible_reward_for_sample(
        artifact=artifact,
        sample=sample,
        principal=principal,
        document_store=document_store,
        business_repository=business_repository,
        graph_scope=graph_scope,
    )
    await _verify_graph_edges(sample, graphiti, business_repository)
    try:
        return review_grpo_reward_artifact(
            business_repository,
            artifact,
            action=request.action,
            reviewer=principal.subject,
            note=request.note,
            actor=principal.subject,
            expected_version=request.expected_version,
        )
    except GrpoRewardVersionConflictError as error:
        raise HTTPException(status_code=409, detail=GRPO_REWARD_VERSION_CONFLICT_DETAIL) from error
    except GrpoRewardNotFoundError as error:
        raise HTTPException(status_code=404, detail=GRPO_REWARD_NOT_FOUND_DETAIL) from error
    except GrpoRewardConflictError as error:
        raise HTTPException(status_code=409, detail=GRPO_REWARD_STATE_CONFLICT_DETAIL) from error
    except GrpoRewardValidationError as error:
        raise HTTPException(status_code=422, detail=GRPO_REWARD_REVIEW_INVALID_DETAIL) from error
