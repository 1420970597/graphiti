from __future__ import annotations

import hashlib
import json
import os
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
    validate_export_content,
    validate_sample,
)
from business_core.documents import EvidenceRef
from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from graph_service.business.auth import (
    BusinessPrincipal,
    BusinessPrincipalDep,
    BusinessRole,
    get_business_principal,
    require_corpus_scope,
    require_graph_scope,
    require_roles,
)
from graph_service.business.document_store import DocumentStore
from graph_service.business.documents_router import DocumentStoreDep
from graph_service.business.exports import (
    DatasetExportManifest,
    DatasetExportRepository,
    new_export_manifest,
)
from graph_service.business.generation import (
    DatasetSampleConflictError,
    DatasetSampleRepository,
    ExportRequest,
    GenerationModelParameters,
    GenerationRequest,
    OpenAICompatibleGenerator,
    SampleReview,
    ScoreCandidatesRequest,
    scenario_field_evidence,
    score_candidates,
)
from graph_service.business.graph_review import relation_review_blocks_evidence
from graph_service.business.jobs import IdempotencyConflictError
from graph_service.business.jobs_router import JobQueueDep, JobResponse
from graph_service.business.models import utc_now
from graph_service.business.provenance import verified_stored_episode_reference
from graph_service.business.repository import BusinessRepository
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


def get_dataset_export_repository(
    business_repository: BusinessRepositoryDep,
) -> DatasetExportRepository:
    return DatasetExportRepository(business_repository)


DatasetExportRepositoryDep = Annotated[
    DatasetExportRepository, Depends(get_dataset_export_repository)
]

SAMPLE_READ_ROLES = ('reviewer', 'data_preparer', 'data_admin', 'system_admin', 'read_only')
MAX_EXPORT_PREVIEW_ISSUES = 100


class DatasetExportSampleIssue(BaseModel):
    sample_id: str
    errors: list[str] = Field(default_factory=list, max_length=20)
    warnings: list[str] = Field(default_factory=list, max_length=20)


class DatasetExportPreview(BaseModel):
    format: str
    schema_version: str
    matching_approved_sample_count: int
    eligible_sample_count: int
    invalid_sample_count: int
    sample_issues: list[DatasetExportSampleIssue] = Field(default_factory=list, max_length=100)
    sample_issues_truncated: bool = False
    warnings: list[str] = Field(default_factory=list, max_length=20)


class ExportPreflightUnavailable(RuntimeError):
    pass


def _dataset_schema_version(format_name: str) -> str:
    return {
        'alpaca': SftAlpacaExporter.schema_version,
        'sharegpt': SftShareGptExporter.schema_version,
        'grpo': GrpoExporter.schema_version,
        'dpo': DpoExporter.schema_version,
    }[format_name]


async def _matching_export_samples(
    request: ExportRequest,
    *,
    repository: DatasetSampleRepository,
    business_repository: BusinessRepositoryDep,
    document_store: DocumentStore,
    principal: BusinessPrincipal,
    graphiti: ZepGraphitiDep,
) -> list[DatasetSample]:
    samples = repository.list(task_id=request.task_id, status=DatasetStatus.APPROVED)
    sample_ids = set(request.sample_ids)
    requested_corpora = set(request.corpus_ids)
    for corpus_id in requested_corpora:
        require_corpus_scope(principal, corpus_id)
    if sample_ids:
        samples = [sample for sample in samples if sample.sample_id in sample_ids]
    if request.scenario_id is not None:
        samples = [sample for sample in samples if sample.scenario_id == str(request.scenario_id)]
    if request.scenario_snapshot_version is not None:
        samples = [
            sample
            for sample in samples
            if sample.scenario_version == str(request.scenario_snapshot_version)
        ]
    if request.coverage_units:
        requested_units = set(request.coverage_units)
        samples = [
            sample for sample in samples if requested_units.intersection(sample.coverage_units)
        ]
    visible: list[DatasetSample] = []
    for sample in samples:
        if not await _sample_visible(
            sample, principal, document_store, business_repository, graphiti
        ):
            continue
        if requested_corpora:
            sample_corpora = {
                document.corpus_id
                for evidence in sample.evidence
                if evidence.document_id is not None
                and (document := document_store.get(evidence.document_id)) is not None
            }
            if not requested_corpora.intersection(sample_corpora):
                continue
        visible.append(sample)
    return visible


def _validate_export_sample_for_preview(sample: DatasetSample, request: ExportRequest) -> list[str]:
    try:
        validate_sample(sample)
        if request.format == 'alpaca':
            records = SftAlpacaExporter.to_records([sample], include_think=request.include_think)
            record = records[0]
            if not {'instruction', 'input', 'output', 'metadata'} <= record.keys():
                raise DatasetValidationError('Alpaca output fields are incomplete')
        elif request.format == 'sharegpt':
            records = SftShareGptExporter.to_records([sample], include_think=request.include_think)
            record = records[0]
            if not isinstance(record.get('conversations'), list):
                raise DatasetValidationError('ShareGPT conversation schema is invalid')
        elif request.format == 'grpo':
            rows = GrpoExporter.to_rows([sample])
            import pyarrow as pa

            pa.Table.from_pylist(rows, schema=GrpoExporter.arrow_schema(pa))
        else:
            records = DpoExporter.to_records([sample])
            record = records[0]
            if not {'prompt', 'chosen', 'rejected', 'metadata'} <= record.keys():
                raise DatasetValidationError('DPO preference fields are incomplete')
    except DatasetValidationError as error:
        return [str(error)[:500]]
    except ImportError as error:
        raise ExportPreflightUnavailable('Parquet validation dependency is unavailable') from error
    return []


def _relation_review_errors(
    sample: DatasetSample, business_repository: BusinessRepository
) -> list[str]:
    graph_scope = sample.metadata.get('graph_scope')
    if not isinstance(graph_scope, str):
        return []
    episode_references = {
        reference.source_id: reference
        for reference in sample.evidence
        if reference.kind == 'episode'
    }
    relations = [reference for reference in sample.evidence if reference.kind == 'graph_edge']
    reviews = business_repository.get_graph_relation_reviews(
        graph_scope, [reference.source_id for reference in relations]
    )
    errors: list[str] = []
    for relation in relations:
        sources = [
            episode_references[source_id]
            for source_id in relation.episode_source_ids
            if source_id in episode_references
        ]
        if relation_review_blocks_evidence(
            relation.excerpt,
            sources,
            reviews.get(relation.source_id),
            edge_uuid=relation.source_id,
            edge_name=relation.relation_name,
            source_node_uuid=relation.source_node_uuid,
            target_node_uuid=relation.target_node_uuid,
        ):
            errors.append(
                f'graph relation {relation.source_id} lacks a current supporting review'
            )
    return errors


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
    samples = await _matching_export_samples(
        request,
        repository=repository,
        business_repository=business_repository,
        document_store=document_store,
        principal=principal,
        graphiti=graphiti,
    )
    issues: list[DatasetExportSampleIssue] = []
    eligible_count = 0
    invalid_count = 0
    issues_truncated = False
    for sample in samples:
        try:
            errors = _validate_export_sample_for_preview(sample, request)
        except ExportPreflightUnavailable as error:
            raise HTTPException(status_code=501, detail=str(error)) from error
        errors.extend(_relation_review_errors(sample, business_repository))
        sample_warnings = []
        if request.format in {'alpaca', 'sharegpt'} and not request.include_think and sample.think:
            sample_warnings.append('Configured output omits this sample’s think field.')
        if errors:
            invalid_count += 1
        else:
            eligible_count += 1
        if errors or sample_warnings:
            if len(issues) < MAX_EXPORT_PREVIEW_ISSUES:
                issues.append(
                    DatasetExportSampleIssue(
                        sample_id=sample.sample_id,
                        errors=errors,
                        warnings=sample_warnings,
                    )
                )
            else:
                issues_truncated = True
    return DatasetExportPreview(
        format=request.format,
        schema_version=_dataset_schema_version(request.format),
        matching_approved_sample_count=len(samples),
        eligible_sample_count=eligible_count,
        invalid_sample_count=invalid_count,
        sample_issues=issues[:MAX_EXPORT_PREVIEW_ISSUES],
        sample_issues_truncated=issues_truncated,
        warnings=['Only approved samples within the caller’s accessible scopes are considered.'],
    )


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
    if snapshot is None:
        raise HTTPException(
            status_code=422, detail='task must reference an existing scenario snapshot'
        )
    payload = {
        'task_id': str(task_id),
        'request': request.model_dump(mode='json'),
        'graph_scope': task.graph_scope,
        'corpus_ids': sorted(principal.corpus_ids or [])
        if not principal.can_access_all_scopes
        else [],
        'all_scopes': principal.can_access_all_scopes,
        'model_id': settings.model_name,
        'generation_parameters': GenerationModelParameters().model_dump(mode='json'),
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
) -> list[DatasetSample]:
    if not _can_read_unapproved_samples(principal):
        if sample_status not in (None, DatasetStatus.APPROVED):
            return []
        sample_status = DatasetStatus.APPROVED
    samples = repository.list(task_id=task_id, status=sample_status)
    visible: list[DatasetSample] = []
    for sample in samples:
        if await _sample_visible(sample, principal, document_store, business_repository, graphiti):
            visible.append(sample)
    return visible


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
) -> DatasetSample:
    sample = repository.get(sample_id)
    if sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    if not _can_read_unapproved_samples(principal) and sample.status is not DatasetStatus.APPROVED:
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
    versioned_sample = repository.get_with_updated_at(sample_id)
    if versioned_sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    sample, sample_updated_at = versioned_sample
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
        evidence_payload = json.dumps(
            [reference.model_dump(mode='json') for reference in sample.evidence],
            ensure_ascii=False,
            sort_keys=True,
            separators=(',', ':'),
        )
        evidence_sha256 = hashlib.sha256(evidence_payload.encode()).hexdigest()
        scoring_recorded_at = utc_now().isoformat()
        updated.metadata = {
            **updated.metadata,
            'teacher_scoring': {
                'actor': principal.subject,
                'model_id': settings.model_name,
                'prompt_version': 'teacher-score.v1',
                'rubric_version': request.rubric.version,
                'evidence_sha256': evidence_sha256,
                'scored_at': scoring_recorded_at,
            },
        }
        database = business_repository._connection
        database.execute('BEGIN IMMEDIATE')
        try:
            persisted = repository.update_review(
                updated,
                expected_status=sample.status,
                expected_updated_at=sample_updated_at,
                commit=False,
            )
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
            database.commit()
        except BaseException:
            database.rollback()
            raise
        return persisted
    except DatasetSampleConflictError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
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
    versioned_sample = repository.get_with_updated_at(sample_id)
    if versioned_sample is None:
        raise HTTPException(status_code=404, detail='dataset sample not found')
    sample, sample_updated_at = versioned_sample
    _require_sample_scope(sample, principal, document_store, business_repository)
    await _verify_graph_edges(sample, graphiti)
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
        if updated.status is DatasetStatus.APPROVED:
            validate_sample(updated)
            relation_errors = _relation_review_errors(updated, business_repository)
            if relation_errors:
                raise DatasetValidationError('; '.join(relation_errors))
        if updated.chosen is not None:
            _set_preference_provenance(updated)
        if updated.status is DatasetStatus.APPROVED and updated.chosen is not None:
            validate_dpo_preference(updated)
        database = business_repository._connection
        database.execute('BEGIN IMMEDIATE')
        try:
            persisted = repository.update_review(
                updated,
                expected_status=sample.status,
                expected_updated_at=sample_updated_at,
                commit=False,
            )
            business_repository.record_audit(
                actor=principal.subject,
                action=f'dataset_sample_review_{updated.status.value}',
                object_ref=updated.sample_id,
                method='PATCH',
                status_code=200,
                commit=False,
                details={
                    'status': updated.status.value,
                    'reason': reason if updated.status is DatasetStatus.REJECTED else None,
                },
            )
            database.commit()
        except BaseException:
            database.rollback()
            raise
        return persisted
    except (ValidationError, DatasetValidationError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error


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
) -> Response:
    samples = await _matching_export_samples(
        request,
        repository=repository,
        business_repository=business_repository,
        document_store=document_store,
        principal=principal,
        graphiti=graphiti,
    )
    if not samples:
        raise HTTPException(status_code=422, detail='no approved samples match the export filter')
    sample_failures = []
    for sample in samples:
        try:
            failures = _validate_export_sample_for_preview(sample, request)
        except ExportPreflightUnavailable as error:
            raise HTTPException(status_code=501, detail=str(error)) from error
        failures.extend(_relation_review_errors(sample, business_repository))
        if failures:
            sample_failures.append((sample.sample_id, failures))
    if sample_failures:
        raise HTTPException(
            status_code=422,
            detail='export sample validation failed: '
            + '; '.join(
                f'{sample_id}: {failures[0]}' for sample_id, failures in sample_failures[:10]
            ),
        )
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
    try:
        validate_export_content(request.format, content)
    except DatasetValidationError as error:
        raise HTTPException(
            status_code=500, detail=f'generated export failed validation: {error}'
        ) from error
    except RuntimeError as error:
        raise HTTPException(status_code=501, detail=str(error)) from error
    source_document_ids = {
        reference.document_id
        for sample in samples
        for reference in sample.evidence
        if reference.kind != 'scenario_field' and reference.document_id is not None
    }
    source_documents = {
        document_id: document
        for document_id in source_document_ids
        if (document := document_store.get(document_id)) is not None
    }
    corpus_ids = {document.corpus_id for document in source_documents.values()}
    source_document_versions = [
        {
            'document_id': document.document_id,
            'corpus_id': document.corpus_id,
            'graph_scope': document.group_id,
            'file_sha256': document.file_sha256,
            'parser_version': document.parser_version,
            'chunking_strategy_version': document.chunking_strategy_version,
        }
        for document in sorted(source_documents.values(), key=lambda item: item.document_id)
    ]
    scenario_snapshot_versions: set[str] = set()
    scenario_snapshot_hashes: list[dict[str, str]] = []
    template_versions: set[str] = set()
    for sample in samples:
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
    file_name = f'dataset.{extension}'
    manifest = new_export_manifest(
        actor=principal.subject,
        format=request.format,
        schema_version=schema_version,
        sample_ids=[sample.sample_id for sample in samples],
        filters={
            'task_id': request.task_id,
            'format': request.format,
            'include_think': request.include_think,
            'status': DatasetStatus.APPROVED.value,
            'sample_ids': request.sample_ids,
            'scenario_id': str(request.scenario_id) if request.scenario_id else None,
            'scenario_snapshot_version': request.scenario_snapshot_version,
            'coverage_units': request.coverage_units,
            'corpus_ids': request.corpus_ids,
        },
        graph_scopes={
            scope
            for sample in samples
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
        code_version=(os.getenv('BUSINESS_CODE_VERSION') or os.getenv('VCS_REF') or None),
        validation={
            'passed': True,
            'approved_only': True,
            'source_provenance_verified': True,
            'schema_validated': True,
        },
        file_name=file_name,
        media_type=media_type,
        content=content,
    )
    export_repository.create(manifest, content)
    business_repository.record_audit(
        actor=principal.subject,
        action='dataset_export_created',
        object_ref=str(manifest.export_id),
        method='POST',
        status_code=200,
    )
    business_repository.record_audit(
        actor=principal.subject,
        action='dataset_export_downloaded',
        object_ref=str(manifest.export_id),
        method='POST',
        status_code=200,
    )
    return Response(
        content=content,
        media_type=media_type,
        headers={
            'Content-Disposition': f'attachment; filename="{file_name}"',
            'X-Dataset-Schema-Version': schema_version,
            'X-Dataset-Export-ID': str(manifest.export_id),
        },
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
    visible = [
        manifest
        for manifest in export_repository.list()
        if _dataset_export_visible(manifest, principal)
    ]
    return visible[offset : offset + limit]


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
    try:
        revoked = export_repository.revoke(
            export_id, actor=principal.subject, reason=request.reason
        )
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    if revoked is None:
        raise HTTPException(status_code=404, detail='dataset export not found')
    business_repository.record_audit(
        actor=principal.subject,
        action='dataset_export_revoked',
        object_ref=str(export_id),
        method='POST',
        status_code=200,
    )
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
        if evidence.document_id is None:
            raise HTTPException(status_code=403, detail='sample source provenance is incomplete')
        document = document_store.get(evidence.document_id)
        if document is None or document.group_id != graph_scope:
            raise HTTPException(status_code=403, detail='sample source is outside its graph scope')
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
            or (
                reference.relation_name is not None
                and (
                    reference.relation_name != edge.name
                    or reference.source_node_uuid != edge.source_node_uuid
                    or reference.target_node_uuid != edge.target_node_uuid
                )
            )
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
