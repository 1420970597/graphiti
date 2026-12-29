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
from graph_service.business.graph_corrections import _require_scope
from graph_service.business.router import BusinessRepositoryDep
from graph_service.business.scenario_chain_pairs import (
    CombinationPlan,
    CombinationPlanCreate,
    ScenarioChainPair,
    create_combination_plan,
    get_combination_plan,
    get_scenario_chain_pair,
    list_combination_plans,
)

router = APIRouter(
    prefix='/api/v1', tags=['combination-planning'], dependencies=[Depends(get_business_principal)]
)


def _validate_graph_scope_query(
    graph_scope: Annotated[str, Query(min_length=1, max_length=200)],
) -> str:
    try:
        return _require_scope(graph_scope)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


GraphScopeQuery = Annotated[str, Depends(_validate_graph_scope_query)]


def _plan_to_dict(plan: CombinationPlan) -> dict[str, Any]:
    return plan.model_dump(mode='json')


def _pair_to_dict(pair: ScenarioChainPair) -> dict[str, Any]:
    return pair.model_dump(mode='json')


@router.post(
    '/combination-plans',
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def create_combination_plan_endpoint(
    request: CombinationPlanCreate,
    repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
) -> dict[str, Any]:
    allowed_corpus_ids = (
        None if principal.can_access_all_scopes else set(principal.corpus_ids or set())
    )
    try:
        plan = create_combination_plan(
            repository,
            request,
            document_store=document_store,
            principal=principal,
            actor=getattr(principal, 'subject', 'system'),
            allowed_corpus_ids=allowed_corpus_ids,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _plan_to_dict(plan)


@router.get('/combination-plans/{plan_id}')
async def get_combination_plan_endpoint(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    plan_id: Annotated[UUID, Path(...)],
    graph_scope: GraphScopeQuery,
) -> dict[str, Any]:
    plan = get_combination_plan(
        repository,
        plan_id,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
    )
    if plan is None:
        raise HTTPException(status_code=404, detail='combination plan not found')
    return _plan_to_dict(plan)


@router.get('/combination-plans')
async def list_combination_plans_endpoint(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    graph_scope: GraphScopeQuery,
    limit: Annotated[int, Query(ge=1, le=1000)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[dict[str, Any]]:
    plans = list_combination_plans(
        repository,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
        limit=limit,
        offset=offset,
    )
    return [_plan_to_dict(plan) for plan in plans]


@router.get('/scenario-chain-pairs/{pair_id}')
async def get_scenario_chain_pair_endpoint(
    repository: BusinessRepositoryDep,
    principal: BusinessPrincipalDep,
    document_store: DocumentStoreDep,
    pair_id: Annotated[UUID, Path(...)],
    graph_scope: GraphScopeQuery,
    plan_id: Annotated[UUID | None, Query()] = None,
) -> dict[str, Any]:
    pair = get_scenario_chain_pair(
        repository,
        pair_id,
        plan_id=plan_id,
        graph_scope=graph_scope,
        principal=principal,
        document_store=document_store,
    )
    if pair is None:
        raise HTTPException(status_code=404, detail='scenario chain pair not found')
    return _pair_to_dict(pair)
