from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from graph_service.business.auth import (
    BusinessPrincipalDep,
    get_business_principal,
    require_roles,
)
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.generation import (
    GenerationModelParameters,
    OpenAICompatibleGenerator,
)
from graph_service.business.graph_corrections import _require_scope
from graph_service.business.provider_config import (
    PROVIDER_CONFIG_INVALID_ERROR,
    ProviderConfigInvalidError,
    bind_provider_config,
)
from graph_service.business.router import BusinessRepositoryDep
from graph_service.business.scenario_chain_pairs import (
    get_scenario_chain_pair,
)
from graph_service.business.scenario_chain_question_generation import (
    QuestionGenerationConflictError,
    QuestionGenerationNotFoundError,
    QuestionGenerationPlanReport,
    QuestionGenerationResult,
    QuestionGenerationReviewRequest,
    QuestionGenerationStatus,
    QuestionReviewStatus,
    generate_question_for_pair,
    generate_question_plan_report,
    get_question_generation,
    get_question_generation_by_pair,
    list_question_generations,
    review_question_generation,
)
from graph_service.config import ZepEnvDep

router = APIRouter(
    prefix='/api/v1', tags=['question-generation'], dependencies=[Depends(get_business_principal)]
)


def _validate_optional_graph_scope_query(
    graph_scope: Annotated[str | None, Query(min_length=1, max_length=200)] = None,
) -> str | None:
    if graph_scope is None:
        return None
    try:
        return _require_scope(graph_scope)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


OptionalGraphScopeQuery = Annotated[str | None, Depends(_validate_optional_graph_scope_query)]


_INTERNAL_RESULT_FIELDS = frozenset({'attempt_token', 'lease_owner'})


def _to_dict(result: QuestionGenerationResult) -> dict[str, Any]:
    return result.model_dump(mode='json', exclude=_INTERNAL_RESULT_FIELDS)


def _report_to_dict(report: QuestionGenerationPlanReport) -> dict[str, Any]:
    payload = report.model_dump(mode='json', exclude={'results'})
    payload['results'] = [_to_dict(result) for result in report.results]
    return payload


def _configured_generator(settings: Any) -> tuple[OpenAICompatibleGenerator, Any, dict[str, Any]]:
    if not getattr(settings, 'model_name', None):
        raise HTTPException(
            status_code=503, detail='LLM_MODEL_ID is required for question generation'
        )
    try:
        provider_config = bind_provider_config(settings)
    except ProviderConfigInvalidError as error:
        raise HTTPException(status_code=503, detail=PROVIDER_CONFIG_INVALID_ERROR) from error
    parameters = GenerationModelParameters().model_dump(mode='json')
    generator = OpenAICompatibleGenerator(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        model_id=provider_config.model_id,
    )
    return generator, provider_config, parameters


@router.post(
    '/chain-scenario-question-generations',
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
@router.post(
    '/scenario-chain-question-generations',
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
@router.post(
    '/question-generations',
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def generate_questions_endpoint(
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    settings: ZepEnvDep,
    principal: BusinessPrincipalDep,
    graph_scope: OptionalGraphScopeQuery,
    plan_id: Annotated[UUID | None, Query()] = None,
    pair_id: Annotated[UUID | None, Query()] = None,
    force: Annotated[bool, Query()] = False,
) -> Any:
    if plan_id is None and pair_id is None:
        raise HTTPException(status_code=400, detail='plan_id or pair_id is required')
    if plan_id is not None and pair_id is not None:
        raise HTTPException(
            status_code=400, detail='plan_id and pair_id cannot be provided together'
        )
    llm_call = None
    provider_config = None
    model_parameters: dict[str, Any] = {}
    try:
        if plan_id is not None:
            llm_call, provider_config, model_parameters = _configured_generator(settings)
            report = await generate_question_plan_report(
                repository,
                plan_id,
                graph_scope=graph_scope,
                principal=principal,
                document_store=document_store,
                llm_call=llm_call,
                model_id=provider_config.model_id,
                provider_base_url=provider_config.base_url,
                provider_config_fingerprint=provider_config.fingerprint,
                generation_parameters=model_parameters,
                actor=getattr(principal, 'subject', 'system'),
                force=force,
            )
            return _report_to_dict(report)
        assert pair_id is not None
        pair = get_scenario_chain_pair(
            repository,
            pair_id,
            plan_id=plan_id,
            graph_scope=graph_scope,
            principal=principal,
            document_store=document_store,
            allow_all_scopes=graph_scope is None,
        )
        if pair is None:
            raise HTTPException(status_code=404, detail='scenario chain pair not found')
        llm_call, provider_config, model_parameters = _configured_generator(settings)
        result = await generate_question_for_pair(
            repository,
            pair,
            graph_scope=graph_scope or pair.graph_scope,
            principal=principal,
            document_store=document_store,
            llm_call=llm_call,
            model_id=provider_config.model_id,
            provider_base_url=provider_config.base_url,
            provider_config_fingerprint=provider_config.fingerprint,
            generation_parameters=model_parameters,
            actor=getattr(principal, 'subject', 'system'),
            force=force,
        )
        return _to_dict(result)
    except QuestionGenerationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except QuestionGenerationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get('/chain-scenario-question-generations/{generation_id}')
@router.get('/scenario-chain-question-generations/{generation_id}')
@router.get('/question-generations/{generation_id}')
async def get_question_generation_endpoint(
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    generation_id: Annotated[UUID, Path(...)],
    graph_scope: OptionalGraphScopeQuery,
) -> dict[str, Any]:
    result = get_question_generation(
        repository,
        generation_id,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
    )
    if result is None:
        raise HTTPException(status_code=404, detail='question generation not found')
    return _to_dict(result)


@router.get('/chain-scenario-question-generations')
@router.get('/scenario-chain-question-generations')
@router.get('/question-generations')
async def list_question_generations_endpoint(
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graph_scope: OptionalGraphScopeQuery,
    plan_id: Annotated[UUID | None, Query()] = None,
    pair_id: Annotated[UUID | None, Query()] = None,
    status: Annotated[str | None, Query()] = None,
    review_status: Annotated[str | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[dict[str, Any]]:
    st = None
    if status is not None:
        try:
            st = QuestionGenerationStatus(status)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail='invalid status') from exc
    review_st = None
    if review_status is not None:
        try:
            review_st = QuestionReviewStatus(review_status)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail='invalid review_status') from exc
    results = list_question_generations(
        repository,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
        plan_id=plan_id,
        pair_id=pair_id,
        status=st,
        review_status=review_st,
        limit=limit,
        offset=offset,
    )
    return [_to_dict(result) for result in results]


@router.get('/scenario-chain-pairs/{pair_id}/question-generation')
async def get_pair_question_generation_endpoint(
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    pair_id: Annotated[UUID, Path(...)],
    graph_scope: OptionalGraphScopeQuery,
    plan_id: Annotated[UUID | None, Query()] = None,
) -> dict[str, Any]:
    if plan_id is None:
        pair = get_scenario_chain_pair(
            repository,
            pair_id,
            graph_scope=graph_scope,
            principal=principal,
            document_store=document_store,
            allow_all_scopes=graph_scope is None,
        )
        if pair is None:
            raise HTTPException(status_code=404, detail='question generation not found')
        plan_id = pair.plan_id
        graph_scope = graph_scope or pair.graph_scope
    result = get_question_generation_by_pair(
        repository,
        pair_id,
        plan_id=plan_id,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
    )
    if result is None:
        raise HTTPException(status_code=404, detail='question generation not found')
    return _to_dict(result)


@router.post(
    '/chain-scenario-question-generations/{generation_id}/review',
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
@router.post(
    '/scenario-chain-question-generations/{generation_id}/review',
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
@router.post(
    '/question-generations/{generation_id}/review',
    dependencies=[Depends(require_roles('reviewer', 'data_admin', 'system_admin'))],
)
async def review_question_generation_endpoint(
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    generation_id: Annotated[UUID, Path(...)],
    request: QuestionGenerationReviewRequest,
    graph_scope: OptionalGraphScopeQuery,
) -> dict[str, Any]:
    try:
        updated = review_question_generation(
            repository,
            generation_id,
            decision=request.decision,
            actor=principal.subject,
            question=request.question,
            reason=request.reason,
            expected_revision=request.expected_revision,
            graph_scope=graph_scope,
            principal=principal,
            document_store=document_store,
        )
    except QuestionGenerationNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except QuestionGenerationConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _to_dict(updated)
