from __future__ import annotations

import json
from typing import Annotated
from uuid import UUID

from business_core.datasets import (
    DatasetSample,
    DatasetStatus,
    DatasetValidationError,
    DpoExporter,
    GrpoExporter,
    SftAlpacaExporter,
    SftShareGptExporter,
    validate_dpo_preference,
    validate_sample,
)
from business_core.documents import EvidenceRef
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from pydantic import ValidationError

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    get_business_principal,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.generation import (
    DatasetSampleRepository,
    ExportRequest,
    GenerationRequest,
    OpenAICompatibleGenerator,
    SampleReview,
    ScoreCandidatesRequest,
    scenario_field_evidence,
    score_candidates,
)
from graph_service.business.jobs import IdempotencyConflictError
from graph_service.business.jobs_router import JobQueueDep, JobResponse
from graph_service.business.provenance import verified_stored_episode_reference
from graph_service.business.router import BusinessRepositoryDep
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


@router.post(
    '/tasks/{task_id}/generate',
    response_model=JobResponse,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def generate_task_samples(
    task_id: UUID,
    request: GenerationRequest,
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
    if snapshot is None or not snapshot.simulated:
        raise HTTPException(status_code=422, detail='task must reference a simulated scenario')
    payload = {
        'task_id': str(task_id),
        'request': request.model_dump(mode='json'),
        'graph_scope': task.graph_scope,
        'corpus_ids': sorted(principal.corpus_ids or [])
        if not principal.can_access_all_scopes
        else [],
        'all_scopes': principal.can_access_all_scopes,
        'model_id': settings.model_name,
        'base_url': settings.openai_base_url,
        'actor': principal.subject,
    }
    try:
        job = queue.enqueue(
            'dataset_generation',
            payload,
            idempotency_key=idempotency_key,
        )
    except IdempotencyConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return JobResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        task_id=str(task_id),
        status=job.status.value,
        progress=job.progress,
        stage=job.stage,
        error=job.error,
        result=job.result,
    )


@router.get('/samples', response_model=list[DatasetSample])
async def list_samples(
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
    task_id: str | None = Query(default=None, max_length=200),
    sample_status: Annotated[DatasetStatus | None, Query(alias='status')] = None,
) -> list[DatasetSample]:
    samples = repository.list(task_id=task_id, status=sample_status)
    visible: list[DatasetSample] = []
    for sample in samples:
        if await _sample_visible(sample, principal, document_store, business_repository, graphiti):
            visible.append(sample)
    return visible


@router.get('/samples/{sample_id}', response_model=DatasetSample)
async def get_sample(
    sample_id: str,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
) -> DatasetSample:
    sample = repository.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    _require_sample_scope(sample, principal, document_store, business_repository)
    await _verify_graph_edges(sample, graphiti)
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
) -> DatasetSample:
    sample = repository.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    _require_sample_scope(sample, principal, document_store, business_repository)
    await _verify_graph_edges(sample, graphiti)
    if not settings.model_name:
        raise HTTPException(status_code=503, detail='LLM_MODEL_ID is required for teacher scoring')
    try:
        updated = await score_candidates(
            sample=sample,
            request=request,
            llm_call=OpenAICompatibleGenerator(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url,
                model_id=settings.model_name,
            ),
            reward_model_version=settings.model_name,
        )
        return repository.update_review(updated)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=502, detail='teacher reward model scoring failed'
        ) from error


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
) -> DatasetSample:
    sample = repository.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    _require_sample_scope(sample, principal, document_store, business_repository)
    await _verify_graph_edges(sample, graphiti)
    try:
        values = sample.model_dump()
        values.update(review.model_dump(exclude_unset=True))
        updated = DatasetSample.model_validate(values)
        if updated.status is DatasetStatus.APPROVED:
            if updated.metadata.get('simulated') is not True:
                raise DatasetValidationError('approved samples must reference simulated data')
            validate_sample(updated)
        if updated.chosen is not None:
            _set_preference_provenance(updated)
        if updated.status is DatasetStatus.APPROVED and updated.chosen is not None:
            validate_dpo_preference(updated)
        return repository.update_review(updated)
    except (ValidationError, DatasetValidationError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.post(
    '/datasets/export',
    dependencies=[Depends(require_roles('data_admin', 'data_preparer', 'system_admin'))],
)
async def export_dataset(
    request: ExportRequest,
    repository: DatasetSampleRepositoryDep,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStoreDep,
    principal: BusinessPrincipalDep,
    graphiti: ZepGraphitiDep,
) -> Response:
    samples = repository.list(task_id=request.task_id, status=DatasetStatus.APPROVED)
    visible: list[DatasetSample] = []
    for sample in samples:
        if await _sample_visible(sample, principal, document_store, business_repository, graphiti):
            visible.append(sample)
    samples = visible
    if not samples:
        raise HTTPException(status_code=422, detail='no approved samples match the export filter')
    if any(sample.metadata.get('simulated') is not True for sample in samples):
        raise HTTPException(
            status_code=422, detail='export contains a sample without simulated-data provenance'
        )
    try:
        for sample in samples:
            validate_sample(sample)
    except DatasetValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    try:
        if request.format == 'alpaca':
            content = SftAlpacaExporter.to_jsonl(samples, include_think=request.include_think)
            media_type = 'application/x-ndjson'
            schema_version = SftAlpacaExporter.schema_version
            extension = 'jsonl'
        elif request.format == 'sharegpt':
            content = SftShareGptExporter.to_jsonl(samples, include_think=request.include_think)
            media_type = 'application/x-ndjson'
            schema_version = SftShareGptExporter.schema_version
            extension = 'jsonl'
        elif request.format == 'grpo':
            content = GrpoExporter.to_parquet_bytes(samples)
            media_type = 'application/vnd.apache.parquet'
            schema_version = GrpoExporter.schema_version
            extension = 'parquet'
        else:
            content = DpoExporter.to_jsonl(samples)
            media_type = 'application/x-ndjson'
            schema_version = DpoExporter.schema_version
            extension = 'jsonl'
    except DatasetValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except RuntimeError as error:
        if 'requires the optional pyarrow dependency' in str(error):
            raise HTTPException(
                status_code=501, detail='Parquet export dependencies are unavailable'
            ) from error
        raise

    if isinstance(content, str):
        content = content.encode('utf-8')
    return Response(
        content=content,
        media_type=media_type,
        headers={
            'Content-Disposition': f'attachment; filename="dataset.{extension}"',
            'X-Dataset-Schema-Version': schema_version,
        },
    )


def _require_sample_scope(
    sample: DatasetSample,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepositoryDep,
) -> None:
    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str):
        raise HTTPException(status_code=403, detail='sample graph scope is not assigned')
    require_graph_scope(principal, graph_scope)
    scenario_references = [ref for ref in sample.evidence if ref.kind == 'scenario_field']
    if (
        scenario_references
        or sample.scenario_context
        or sample.metadata.get('scenario_evidence_version')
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
            or not snapshot.simulated
            or sample.provenance.scenario_snapshot_id
            != f'{snapshot.scenario_id}:{snapshot.snapshot_version}'
        ):
            raise HTTPException(status_code=403, detail='sample scenario snapshot is invalid')
        expected_context = json.dumps(snapshot.data, ensure_ascii=False, sort_keys=True)
        if sample.scenario_context and sample.scenario_context != expected_context:
            raise HTTPException(status_code=403, detail='sample scenario context is invalid')
        expected = scenario_field_evidence(snapshot)
        expected_by_path = {reference.field_path: reference for reference in expected}
        for reference in scenario_references:
            if expected_by_path.get(reference.field_path) != reference:
                raise HTTPException(
                    status_code=403, detail='sample scenario field provenance is invalid'
                )
        if sample.metadata.get('scenario_evidence_version') == 'snapshot-fields.v1' and {
            reference.field_path for reference in scenario_references
        } != set(expected_by_path):
            raise HTTPException(
                status_code=403, detail='sample scenario field provenance is incomplete'
            )
    source_references: dict[str, EvidenceRef] = {}
    graph_edges = []
    for evidence in sample.evidence:
        if evidence.kind == 'scenario_field' and evidence.field_path:
            continue
        if evidence.document_id is None or evidence.page_start is None or evidence.page_end is None:
            raise HTTPException(status_code=403, detail='sample source provenance is incomplete')
        document = document_store.get(evidence.document_id)
        if document is None or document.group_id != graph_scope:
            raise HTTPException(status_code=403, detail='sample source is outside its graph scope')
        if not principal.can_access_all_scopes and (
            principal.corpus_ids is None or document.corpus_id not in principal.corpus_ids
        ):
            raise HTTPException(status_code=403, detail='sample corpus scope is not assigned')
        if evidence.page_end > document.page_count:
            raise HTTPException(status_code=403, detail='sample source page range is invalid')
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
            and reference.file_sha256 == evidence.file_sha256
            and reference.chunk_id == evidence.chunk_id
            and reference.chunk_sha256 == evidence.chunk_sha256
            and reference.parser_version == evidence.parser_version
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


async def _verify_graph_edges(sample: DatasetSample, graphiti: ZepGraphitiDep) -> None:
    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str):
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
    for reference in edge_references:
        edge = edges_by_id.get(reference.source_id)
        if (
            edge is None
            or edge.group_id != graph_scope
            or edge.fact[:10_000] != reference.excerpt
            or tuple(edge.episodes or []) != reference.episode_source_ids
        ):
            raise HTTPException(status_code=403, detail='sample graph edge verification failed')


async def _sample_visible(
    sample: DatasetSample,
    principal: BusinessPrincipal,
    document_store: DocumentStore,
    business_repository: BusinessRepositoryDep,
    graphiti: ZepGraphitiDep,
) -> bool:
    try:
        _require_sample_scope(sample, principal, document_store, business_repository)
        await _verify_graph_edges(sample, graphiti)
    except HTTPException:
        return False
    return bool(sample.evidence)


def _set_preference_provenance(sample: DatasetSample) -> None:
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
    sample.metadata = {
        **sample.metadata,
        'preference_source': 'teacher_scored_candidates_human_selected',
        'chosen_completion_id': chosen[0].completion_id,
        'rejected_completion_id': rejected[0].completion_id,
    }
