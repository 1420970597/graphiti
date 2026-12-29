from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from graph_service.business.auth import BusinessPrincipalDep, get_business_principal
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.router import BusinessRepositoryDep
from graph_service.business.scenario_chain_question_generation import (
    QuestionGenerationResult,
    QuestionGenerationStatus,
    generate_question_for_pair,
    generate_questions_for_plan,
    get_question_generation,
    get_question_generation_by_pair,
    list_question_generations,
)
from graph_service.business.scenario_chain_pairs import (
    ScenarioChainPair,
    get_scenario_chain_pair,
)

router = APIRouter(
    prefix='/api/v1', tags=['question-generation'], dependencies=[Depends(get_business_principal)]
)


def _to_dict(result: QuestionGenerationResult) -> dict[str, Any]:
    return result.model_dump(mode='json')


class QuestionGenerationRequest:
    pass


@router.post('/chain-scenario-question-generations')
@router.post('/scenario-chain-question-generations')
@router.post('/question-generations')
async def generate_questions_endpoint(
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    plan_id: Annotated[UUID | None, Query(default=None)] = None,
    pair_id: Annotated[UUID | None, Query(default=None)] = None,
    graph_scope: Annotated[str | None, Query(default=None)] = None,
) -> Any:
    llm_call = None
    model_id = None
    try:
        from graph_service.zep_graphiti import get_settings

        settings = get_settings()
        model_id = getattr(settings, 'model_name', None)
    except Exception:
        pass
    try:
        if plan_id is not None:
            results = await generate_questions_for_plan(
                repository,
                plan_id,
                graph_scope=graph_scope,
                principal=principal,
                document_store=document_store,
                llm_call=llm_call,
                model_id=model_id,
                actor=getattr(principal, 'subject', 'system'),
            )
            return [_to_dict(r) for r in results]
        if pair_id is not None:
            pair = get_scenario_chain_pair(repository, pair_id, graph_scope=graph_scope, principal=principal)
            if pair is None:
                raise HTTPException(status_code=404, detail='scenario chain pair not found')
            result = await generate_question_for_pair(
                repository,
                pair,
                graph_scope=graph_scope or pair.graph_scope,
                principal=principal,
                document_store=document_store,
                llm_call=llm_call,
                model_id=model_id,
                actor=getattr(principal, 'subject', 'system'),
            )
            return _to_dict(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise HTTPException(status_code=400, detail='plan_id or pair_id is required')


@router.get('/chain-scenario-question-generations/{generation_id}')
@router.get('/scenario-chain-question-generations/{generation_id}')
@router.get('/question-generations/{generation_id}')
async def get_question_generation_endpoint(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    generation_id: Annotated[UUID, Path(...)],
    graph_scope: Annotated[str | None, Query(default=None)] = None,
) -> dict[str, Any]:
    result = get_question_generation(repository, generation_id, graph_scope=graph_scope, principal=principal)
    if result is None:
        raise HTTPException(status_code=404, detail='question generation not found')
    return _to_dict(result)


@router.get('/chain-scenario-question-generations')
@router.get('/scenario-chain-question-generations')
@router.get('/question-generations')
async def list_question_generations_endpoint(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    graph_scope: Annotated[str | None, Query(default=None)] = None,
    plan_id: Annotated[UUID | None, Query(default=None)] = None,
    pair_id: Annotated[UUID | None, Query(default=None)] = None,
    status: Annotated[str | None, Query(default=None)] = None,
    limit: Annotated[int, Query(default=100, ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(default=0, ge=0)] = 0,
) -> list[dict[str, Any]]:
    st = None
    if status is not None:
        try:
            st = QuestionGenerationStatus(status)
        except ValueError:
            raise HTTPException(status_code=400, detail='invalid status')
    results = list_question_generations(
        repository,
        graph_scope=graph_scope,
        principal=principal,
        plan_id=plan_id,
        pair_id=pair_id,
        status=st,
        limit=limit,
        offset=offset,
    )
    return [_to_dict(r) for r in results]


@router.get('/scenario-chain-pairs/{pair_id}/question-generation')
async def get_pair_question_generation_endpoint(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    pair_id: Annotated[UUID, Path(...)],
    graph_scope: Annotated[str | None, Query(default=None)] = None,
) -> dict[str, Any]:
    result = get_question_generation_by_pair(repository, pair_id, graph_scope=graph_scope, principal=principal)
    if result is None:
        raise HTTPException(status_code=404, detail='question generation not found')
    return _to_dict(result)
