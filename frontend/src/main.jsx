import React, { useEffect, useId, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import * as DialogPrimitive from '@radix-ui/react-dialog'
import { AlertCircle, ArrowRight, BookOpenText, Check, ChevronLeft, ChevronRight, CircleHelp, ClipboardCheck, FileText, KeyRound, LayoutDashboard, LogOut, Map as MapIcon, PackageOpen, Plus, RefreshCw, ScanEye, Settings, Sparkles, UserRound, X } from 'lucide-react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Input } from '@openuidev/react-ui/Input'
import { Label } from '@openuidev/react-ui/Label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@openuidev/react-ui/Select'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@openuidev/react-ui/Table'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@openuidev/react-ui/Tabs'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import '@openuidev/react-ui/styles/index.css'
import './styles.css'
import { accountApi, authApi, datasetsApi, documentsApi, generationApi, generationTemplatesApi, graphApi, isAbortError, jobsApi, registerIdentityRefreshHandler, registerSessionExpiryHandler, samplesApi, scenariosApi, systemSettingsApi, usersApi } from './api.js'
import { DocumentExportPolicy } from './DocumentExportPolicy.jsx'
import { DocumentDeletionRequest } from './DocumentDeletionRequest.jsx'
import { formatDisplayDate, formatDisplayDateTime, formatDisplayTime } from './date-format.js'
import { formatDetailPageNumbers } from './detail-page-numbers.js'

import { GraphEvidenceSourceMeta } from './GraphEvidenceSource.jsx'
import { isRelationCorrectionStale, relationCorrectionState, selectGraphRelationAfterSearch } from './GraphEndpointCorrection.jsx'
import { loadGraphReviewEvidence } from './graph-review-evidence.js'

import { GRAPH_SEARCH_DEFAULT_LIMIT, deriveGraphScopeOptions, formatGraphSearchError, graphFilterOptionsFromResult, graphRelationMutationId, graphSearchFilterDraft, graphSearchSnapshotKey, isCurrentGraphSearchRequest, normalizeGraphRelation, normalizeGraphSearchFilters, normalizeGraphSearchLimit, normalizeGraphSearchResult, selectGraphScope, withGraphSearchFilters, withGraphSearchLimit } from './graph-search-state.js'
import { documentSourceFormatLabel, isVerifiedSessionIdentity, normalizeIdentity, normalizeRecordList, normalizeRoleList, normalizeSample, normalizeSampleList, normalizeSessionList, normalizeSystemSettings, normalizeUserList, readUserScopeField } from './api-data.js'
import { describeRecentJob } from './recent-job-display.js'
import { createLazyPageLoader, resolveLazyPageView } from './page-loading.js'
import { newUserDialogRoles, userRoleValidationError } from './user-role-state.js'
import { AccountIdentityScopes, UserAccountIdentity } from './UserScopeDisplay.jsx'
import { describeScopeAssignment } from './user-scope-display.js'
import { IngestionFailureDiagnostics } from './IngestionFailureDiagnostics.jsx'
import { GenerationFailureDiagnostics } from './GenerationFailureDiagnostics.jsx'
import { resolveGenerationDiagnostic } from './generation-diagnostics.js'
import { beginDialogOperation, createDialogOperationState, invalidateDialogOperation, isCurrentDialogOperation, settleDialogOperation } from './dialog-operation-state.js'
import { stableIdempotencyKey } from './idempotency-key.js'
import { beginRequest, createRequestState, invalidateRequest, isCurrentRequest, settleRequest } from './request-state.js'
import { batchReviewTargets, classifyBatchReviewError, createEmptyBatchReviewState, mergeReviewTokens, pruneBatchReviewSelection, summarizeBatchReviewOutcomes, upsertSampleRows } from './batch-review.js'
import { resolveIngestionDiagnostic } from './ingestion-diagnostics.js'
import { formatExportFailure, formatExportPreparationFailure, formatExportPreviewWarnings, formatExportSampleIssue, formatIngestionFailureToast, formatIngestionSubmitFailure, formatLoginFailure, formatSessionVerificationFailure, formatUserFacingError, formatUserFacingStage, formatUserFacingStatus, isSessionCredentialRejection } from './user-facing-errors.js'
import { clearLegacyJobStorage, clearSessionBrowserData, createJobSession, isActiveJob, isCurrentSessionEpoch, isCurrentSessionRequest } from './job-session-state.js'
import { bindExtractionProfileResponse, copyExtractionProfileHash, createEmptyExtractionProfileDraft, extractionProfileCopyContextKey, finishExtractionProfileSave, getExtractionProfileSave, isCurrentExtractionProfileRequest, isExtractionProfileMetaCurrent, parseExtractionProfileDraft, prepareExtractionProfileSubmit, resolveExtractionProfileSaveSettlement, shortenExtractionProfileHash, summarizeExtractionProfile, withExtractionProfileError } from './graph-extraction-profile.js'
import { CHUNK_STRATEGY_OPTIONS, DEFAULT_CHUNK_STRATEGY_VERSION, buildChunkProfileApplyPayload, chunkProfileRequestKey, createChunkPreviewContext, isCurrentChunkProfileRequest, normalizeChunkStrategyVersion, parseChunkProfileForm, preserveChunkProfileWrite, resolveInitialChunkStrategyVersion } from './chunkProfileState.js'
import { ChunkLengthStatus, ChunkPreviewSummary, buildChunkPreviewModel, chunkPageSlice, filterChunkEntries, formatChunkStrategyLabel, formatChunkTargetLabel, truncateUnicode } from './ChunkPreviewSummary.jsx'
import { PageRegionControls } from './PageRegionControls.jsx'
import { usePageImagePreview } from './usePageImagePreview.js'
import { DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES, formatDocumentFileSize, isSupportedDocumentFileName, normalizeDocumentMaxBytes, normalizeSupportedExtensions } from './document-formats.js'
import { preserveReviewSampleSelection } from './review-sample-selection.js'

import { SCENARIO_NAME_MAX_LENGTH, SCENARIO_NAME_REQUIRED_ERROR, SCENARIO_NAME_TOO_LONG_ERROR, isJsonObject, jsonValueType, parseScenarioNumberDraft, parseScenarioEditorJson, removeArrayItem, removeObjectField, renameObjectField, replaceArrayItem, replaceObjectField, scenarioEditorStructuredView, validateScenarioName } from './scenario-editor-state.js'
import { DOCUMENT_SEARCH_MAX_LENGTH, EXTRACTION_INSTRUCTIONS_MAX_LENGTH, GRAPH_SEARCH_QUERY_MAX_LENGTH, GRAPH_SCOPE_MAX_LENGTH, PASSWORD_MAX_LENGTH, PASSWORD_MIN_LENGTH, SAMPLE_SEARCH_MAX_LENGTH, SCENARIO_FORCES_MAX_BYTES, SCENARIO_JSON_MAX_BYTES, SCENARIO_JSON_MAX_DEPTH, SCENARIO_JSON_MAX_NODES, SCENARIO_SEARCH_MAX_LENGTH, SCENARIO_STAGES_MAX_BYTES, USERNAME_MAX_LENGTH, USERNAME_MIN_LENGTH, USER_SCOPE_INPUT_MAX_LENGTH, extractionProfileJsonHints, extractionProfileLimitError, nativeMaxLength, rubricHint, rubricLimitError, scenarioJsonLimitError, scoringCandidatesLimitError, textLimitError, unicodeLength, userScopeHint, userScopeLimitError } from './input-limits.js'

import { WorkspacePageContent, WorkspacePageErrorBoundary, WorkspaceRootErrorBoundary } from './WorkspaceErrorBoundary.jsx'
import { WorkspaceToast } from './WorkspaceToast.jsx'
import { dismissWorkspaceToast, workspaceToastAutoDismissMs } from './workspace-toast.js'
import {
  DEFAULT_WORKSPACE_DOCUMENT_TAB,
  WORKSPACE_DOCUMENT_TABS,
  createWorkspaceFocusRequest,
  focusWorkspaceMain,
  focusWorkspacePage,
  handleWorkspaceLinkClick,
  navigateWorkspaceRoute,
  pushWorkspaceLocation,
  workspaceDocumentTabFromParams,
  workspaceDocumentTabHash,
  workspaceDocumentTabParams,
  workspaceDocumentTitle,
  workspaceLocationFromHash,
  workspaceRouteHash,
} from './workspace-history.js'
import { buildScenarioInstanceRequest, canInstantiateScenario, createScenarioInstanceFormState, createScenarioInstantiationTarget, describeScenarioInstantiationResult, diffScenarioInstance, scenarioTemplateKey, syncScenarioInstanceFormState, updateScenarioInstanceFormDraft, validateScenarioInstantiationScope } from './scenario-instance-state.js'
import { canIngestDocument, countPendingReviewStatusCounts, documentDisplayStatus, isActionableIngestFailure, summarizeOverviewWork } from './overview-work-queue.js'
import { DEFAULT_PAGE_SIZE, EXPORT_HISTORY_PAGE_SIZE, EXPORT_OPTION_LIMIT, OVERVIEW_DOCUMENT_WINDOW_SIZE, TEMPLATE_LIBRARY_LIMIT, USERS_PAGE_SIZE, mergeTaskSampleCounts, pageRangeLabel, pageRequestKey, previousPageOffset, probePageSize, readListMetadata, splitProbedPage } from './pagination.js'
import { emptyExportOptions, exportOptionTruncationSummary, normalizeExportFilterOptions } from './export-options.js'
import { JOB_EVENTS_PAGE_SIZE, JOB_HISTORY_PAGE_SIZE, mergeJobEvents, readJobEventsMetadata, readJobListMetadata } from './job-pagination.js'
import { GENERATION_UNAVAILABLE_TEXT, buildCoverageIterationRequest, buildGenerationTaskRequest, describeGenerationCoverageInventory, describeGenerationUncoveredCoverageUnits, parseMultiTurnJsonField, resolveGenerationRestoreAction, shouldLoadGenerationInstantiation } from './generation-results-state.js'
import { emptyGenerationTemplateForm, generationTemplateFormFromVersion, generationTemplateKey as generationTemplateKeyOf, publishedGenerationTemplates as selectPublishedGenerationTemplates, validateGenerationTemplateForm } from './generation-template-state.js'

export { clearSessionBrowserData }
export { createJobSession }
export {
  formatExportFailure,
  formatExportPreparationFailure,
  formatExportPreviewWarnings,
  formatExportSampleIssue,
  formatIngestionFailureToast,
  formatIngestionSubmitFailure,
  formatLoginFailure,
  formatSessionVerificationFailure,
  formatUserFacingError,
  formatUserFacingStage,
  formatUserFacingStatus,
  isSessionCredentialRejection,
}

const navigation = [
  { id: 'overview', label: '工作台', icon: LayoutDashboard },
  { id: 'scenarios', label: '场景库', icon: MapIcon },
  { id: 'documents', label: '文档与图谱', icon: BookOpenText },
  { id: 'generation', label: '数据生成', icon: Sparkles },
  { id: 'review', label: '审核与评分', icon: ClipboardCheck },
  { id: 'exports', label: '数据集导出', icon: PackageOpen },
  { id: 'account', label: '账户', icon: UserRound },
  { id: 'settings', label: '系统设置', icon: Settings },
  { id: 'help', label: '帮助手册', icon: CircleHelp },
]

const lazyPageLoader = createLazyPageLoader({
  documents: () => import('./pages/documents-page.jsx'),
  generation: () => import('./pages/generation-page.jsx'),
  exports: () => import('./pages/exports-page.jsx'),
  scenarios: () => import('./pages/scenarios-page.jsx'),
  review: () => import('./pages/review-page.jsx'),
})

// Test and future prefetch seam: resolve a page module before it is rendered.
export function preloadWorkspacePage(route) {
  return lazyPageLoader.load(route)
}

const statusVariants = {
  draft: 'warning',
  in_review: 'warning',
  needs_review: 'warning',
  approved: 'success',
  rejected: 'danger',
  supported: 'success',
  partially_supported: 'warning',
  unsupported: 'danger',
  stale_review: 'warning',
  queued: 'neutral',
  retry_wait: 'warning',
  running: 'info',
  succeeded: 'success',
  question_generation: 'info',
  think_generation: 'info',
  answer_generation: 'info',
  scoring: 'info',
  review: 'warning',
  parsing: 'info',
  ingesting: 'info',
  cancelled: 'neutral',
  published: 'success',
  inactive: 'neutral',
  completed: 'success',
  processing: 'info',
  failed: 'danger',
  parsed: 'neutral',
  not_started: 'neutral',
  not_required: 'neutral',
  pending: 'warning',
  unresolved: 'warning',
  not_applicable: 'neutral',
}

const PAGE_ENRICHMENT_JOB_TYPE = 'page_enrichment'
const MAX_PAGE_ENRICHMENT_BATCH = 500
const JOB_POLL_INTERVAL_MS = 5000
const GRAPH_SCOPE_OPTIONS_ID = 'graph-scope-options'
const GRAPH_ENTITY_FILTER_OPTIONS_ID = 'graph-entity-filter-options'
const GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID = 'graph-relation-type-filter-options'
const GRAPH_FILTER_MAX_LENGTH = 500
const USER_ROLES = [
  ['data_admin', '数据管理员'],
  ['data_preparer', '数据制备'],
  ['reviewer', '审核员'],
  ['read_only', '只读'],
  ['system_admin', '系统管理员'],
]
const SESSION_TOKEN_KEY = 'graphitiBusinessToken'
const DOCUMENT_WRITE_ROLES = ['data_admin', 'data_preparer', 'system_admin']
const SAMPLE_REVIEW_ROLES = ['reviewer', 'data_admin', 'system_admin']
const GRAPH_PROFILE_WRITE_ROLES = ['data_admin', 'system_admin']
const SYSTEM_SETTINGS_ROLES = ['system_admin']

function includesAnyRole(roles, allowedRoles) {
  // A malformed identity must not gain a role through coercion or substring
  // matching: only exact strings inside a real array are considered.
  const safeRoles = normalizeRoleList(roles)
  return allowedRoles.some((role) => safeRoles.includes(role))
}

export function getWorkspaceCapabilities(roles = []) {
  const safeRoles = Array.isArray(roles) ? roles : []
  const documentWrites = includesAnyRole(safeRoles, DOCUMENT_WRITE_ROLES)
  return {
    documentWrites,
    teacherScoring: documentWrites,
    sampleReview: includesAnyRole(safeRoles, SAMPLE_REVIEW_ROLES),
    graphReview: includesAnyRole(safeRoles, SAMPLE_REVIEW_ROLES),
    graphProfileWrites: includesAnyRole(safeRoles, GRAPH_PROFILE_WRITE_ROLES),
    exportPreview: documentWrites,
    exportDownload: documentWrites,
    exportRevoke: includesAnyRole(safeRoles, GRAPH_PROFILE_WRITE_ROLES),
    deletionRequest: includesAnyRole(safeRoles, GRAPH_PROFILE_WRITE_ROLES),
    generationTemplateWrite: includesAnyRole(safeRoles, GRAPH_PROFILE_WRITE_ROLES),
    generationTemplateReview: includesAnyRole(safeRoles, ['reviewer', 'system_admin']),
    systemSettings: includesAnyRole(safeRoles, SYSTEM_SETTINGS_ROLES),
  }
}

export function getVisibleNavigation(roles = []) {
  const { systemSettings } = getWorkspaceCapabilities(roles)
  return navigation.filter((item) => item.id !== 'settings' || systemSettings)
}

export function overviewIngestFailureHint(capabilities = {}) {
  return capabilities.documentWrites ? '打开文档处理并重试' : '查看失败详情'
}

export function resolveSettingsAccess(identity) {
  if (!identity || typeof identity !== 'object') return 'pending'
  return getWorkspaceCapabilities(identity.roles).systemSettings ? 'granted' : 'denied'
}

export function shouldLoadSettingsUsers({ page, tokenPresent, identity }) {
  return page === 'settings'
    && Boolean(tokenPresent)
    && resolveSettingsAccess(identity) === 'granted'
}

// Self-service account data belongs to every authenticated role; it must not
// inherit the administrator-only settings gate.
export function shouldLoadAccountSessions({ page, tokenPresent }) {
  return page === 'account' && Boolean(tokenPresent)
}

export function resolveAuthView({
  authChecking = false,
  tokenPresent = false,
  identity = null,
  verificationError = '',
} = {}) {
  if (tokenPresent && identity) return 'workspace'
  if (authChecking || tokenPresent) return 'loading'
  if (verificationError) return 'verification-error'
  return 'login'
}

function isWorkspaceRoute(route) {
  return navigation.some((item) => item.id === route) || route === 'settings'
}

export function workspaceRouteFromHash(hash = '') {
  const { route } = workspaceLocationFromHash(hash)
  return isWorkspaceRoute(route) ? route : 'overview'
}

export function workspaceDocumentTabFromHash(hash = '') {
  const { params } = workspaceLocationFromHash(hash)
  return workspaceDocumentTabFromParams(params, workspaceRouteFromHash(hash))
}

export function createEmptyPreferenceSelection() {
  return { chosen: '', rejected: '' }
}

export function buildSampleReviewUpdate({ status, reason, chosen, rejected, completions }) {
  const trimmedReason = String(reason ?? '').trim()
  if (status === 'rejected') {
    if (!trimmedReason) throw new Error('拒绝样本必须填写原因。')
    return { status, reason: trimmedReason }
  }
  const values = { status }
  if (!chosen && !rejected) {
    // A non-DPO approval keeps no reason: the server ignores one here, so
    // sending it would imply an audit record that is never stored.
    return values
  }
  const chosenId = typeof chosen === 'string' ? chosen.trim() : ''
  const rejectedId = typeof rejected === 'string' ? rejected.trim() : ''
  if (!chosenId || !rejectedId) throw new Error('DPO 偏好对必须同时选择 chosen 和 rejected 两个候选。')
  if (chosenId === rejectedId) throw new Error('DPO 偏好对必须选择两个不同的已评分候选答案。')
  const candidates = Array.isArray(completions)
    ? completions.filter((item) => (
      item
      && typeof item.completion_id === 'string'
      && item.completion_id
      && typeof item.answer === 'string'
      && item.answer
    ))
    : []
  const chosenCandidate = candidates.find((item) => item.completion_id === chosenId)
  const rejectedCandidate = candidates.find((item) => item.completion_id === rejectedId)
  if (!chosenCandidate || !rejectedCandidate || chosenCandidate.answer === rejectedCandidate.answer) {
    throw new Error('DPO 偏好对必须选择两个不同的已评分候选答案。')
  }
  if (!trimmedReason) throw new Error('设置 DPO 偏好对并批准样本时必须填写审核原因。')
  return {
    status,
    reason: trimmedReason,
    chosen: chosenCandidate.answer,
    rejected: rejectedCandidate.answer,
  }
}

export function isSelectedSampleDetailReady(sample, selectedSampleId, detailState = {}) {
  return Boolean(
    sample
    && sample.sample_id === selectedSampleId
    && !detailState.loading
    && !detailState.error
  )
}

export function shouldRenderGraphReviewDialog(currentPage, graphReviewDialog) {
  return currentPage === 'documents' && Boolean(graphReviewDialog)
}

export const GRAPH_REVIEW_PAGE_RANGE_LIMIT = 10000

const GRAPH_REVIEW_INVALID_PAGE_RANGE_MESSAGE =
  '来源证据包含无效或不安全的页码，无法加载原始页面进行核对。请按来源定位核对完整分块。'
const GRAPH_REVIEW_MISSING_DOCUMENT_MESSAGE =
  '来源证据缺少文档标识，无法加载原始页面进行核对。'
const GRAPH_REVIEW_INVALID_EVIDENCE_MESSAGE =
  '来源证据格式无效，无法加载原始页面进行核对。'

export function graphReviewPageRange(
  evidence = {},
  limit = GRAPH_REVIEW_PAGE_RANGE_LIMIT,
) {
  if (!evidence || typeof evidence !== 'object' || Array.isArray(evidence)) {
    return {
      status: 'invalid',
      pageNumbers: [],
      message: GRAPH_REVIEW_INVALID_EVIDENCE_MESSAGE,
    }
  }
  const hasPageStart = evidence.page_start != null
  const hasPageEnd = evidence.page_end != null
  if (!hasPageStart && !hasPageEnd) {
    return { status: 'none', pageNumbers: [], message: '' }
  }
  if (!evidence.document_id) {
    return {
      status: 'invalid',
      pageNumbers: [],
      message: GRAPH_REVIEW_MISSING_DOCUMENT_MESSAGE,
    }
  }
  if (!Number.isSafeInteger(evidence.page_start) || evidence.page_start < 1) {
    return {
      status: 'invalid',
      pageNumbers: [],
      message: GRAPH_REVIEW_INVALID_PAGE_RANGE_MESSAGE,
    }
  }
  const lastPage = hasPageEnd ? evidence.page_end : evidence.page_start
  if (!Number.isSafeInteger(lastPage) || lastPage < evidence.page_start) {
    return {
      status: 'invalid',
      pageNumbers: [],
      message: GRAPH_REVIEW_INVALID_PAGE_RANGE_MESSAGE,
    }
  }
  const maxPages = Number.isSafeInteger(limit) && limit > 0
    ? limit
    : GRAPH_REVIEW_PAGE_RANGE_LIMIT
  const pageCount = lastPage - evidence.page_start + 1
  if (pageCount > maxPages) {
    return {
      status: 'exceeded',
      pageNumbers: [],
      message: `来源证据页码范围超过支持上限（最多 ${maxPages} 页），无法加载原始页面进行核对。请按来源定位核对完整分块。`,
    }
  }
  return {
    status: 'ready',
    pageNumbers: Array.from(
      { length: pageCount },
      (_, index) => evidence.page_start + index,
    ),
    message: '',
  }
}

export function pageNumbersForEvidence(
  evidence = {},
  limit = GRAPH_REVIEW_PAGE_RANGE_LIMIT,
) {
  return graphReviewPageRange(evidence, limit).pageNumbers
}

export function canSubmitGraphReview({
  saving,
  evidenceState = {},
  sourceStates = {},
  evidence = [],
  correctionStale = false,
}) {
  if (correctionStale) return false
  if (saving || evidenceState.loading || evidenceState.error) return false
  return evidence.every((item) => {
    const pageRange = graphReviewPageRange(item)
    if (pageRange.status === 'none') return true
    if (pageRange.status !== 'ready') return false
    const sourceState = sourceStates[item.episode_id]
    return Boolean(sourceState && !sourceState.loading && !sourceState.error)
  })
}

export function generationTemplatePanelState(templateState = {}, publishedTemplates = []) {
  if (templateState.loading) return 'loading'
  if (templateState.error) return 'error'
  return publishedTemplates.length ? 'ready' : 'empty'
}

export function generationSnapshotPanelState(result, snapshotState = {}) {
  if (result?.snapshot) return 'ready'
  if (snapshotState.loading) return 'loading'
  if (snapshotState.error) return 'error'
  return 'idle'
}

function sortedUniqueValues(values) {
  return [...new Set(values.filter((value) => typeof value === 'string' && value))]
    .sort((left, right) => left.localeCompare(right))
}

export function makeExportScenarioSnapshotKey(scenarioId, scenarioVersion) {
  return JSON.stringify([scenarioId, String(scenarioVersion)])
}

export function deriveExportFilterOptions(samples, documents, authorizedGraphScopes) {
  const approvedSamples = samples.filter((sample) => sample.status === 'approved')
  const snapshots = approvedSamples
    .filter((sample) => sample.scenario_id && sample.scenario_version)
    .map((sample) => ({
      value: makeExportScenarioSnapshotKey(sample.scenario_id, sample.scenario_version),
      label: `${sample.scenario_id} · v${sample.scenario_version}`,
    }))
  const uniqueSnapshots = [...new Map(snapshots.map((snapshot) => [snapshot.value, snapshot])).values()]
    .sort((left, right) => left.value.localeCompare(right.value))
  const observedGraphScopes = [
    ...approvedSamples.map((sample) => sample.metadata?.graph_scope ?? sample.graph_scope),
    ...documents.map((document) => document.group_id ?? document.graph_scope),
  ]
  const graphScopes = sortedUniqueValues(
    Array.isArray(authorizedGraphScopes)
      ? [...authorizedGraphScopes, ...observedGraphScopes]
      : observedGraphScopes,
  )

  const options = {
    tasks: sortedUniqueValues(approvedSamples.map((sample) => sample.task_id)),
    sampleIds: sortedUniqueValues(approvedSamples.map((sample) => sample.sample_id)),
    scenarioSnapshots: uniqueSnapshots,
    coverageUnits: sortedUniqueValues(approvedSamples.flatMap((sample) => sample.coverage_units ?? [])),
    corpusIds: sortedUniqueValues(documents.map((document) => document.corpus_id)),
  }
  if (authorizedGraphScopes !== undefined || graphScopes.length) {
    options.graphScopes = graphScopes
  }
  return options
}

export function buildDatasetExportRequest({
  format,
  includeThink,
  instruction,
  trainerOnly,
  taskId,
  sampleIds,
  scenarioSnapshotKey,
  coverageUnits,
  corpusIds,
  graphScopes,
}) {
  let scenarioId = null
  let scenarioSnapshotVersion = null
  if (scenarioSnapshotKey) {
    const parsed = JSON.parse(scenarioSnapshotKey)
    if (!Array.isArray(parsed) || parsed.length !== 2 || typeof parsed[0] !== 'string' || !parsed[0]) {
      throw new Error('场景快照筛选值无效')
    }
    const version = Number(parsed[1])
    if (!Number.isInteger(version) || version < 1) throw new Error('场景快照版本无效')
    scenarioId = parsed[0]
    scenarioSnapshotVersion = version
  }

  const request = {
    format,
    task_id: taskId || null,
    include_think: includeThink,
    sample_ids: [...sampleIds],
    scenario_id: scenarioId,
    scenario_snapshot_version: scenarioSnapshotVersion,
    coverage_units: [...coverageUnits],
    corpus_ids: [...corpusIds],
  }
  if (graphScopes !== undefined) request.graph_scopes = [...graphScopes]
  const trimmedInstruction = typeof instruction === 'string' ? instruction.trim() : ''
  // Only the Alpaca-family formats consume an instruction; the server rejects
  // the field for every other format, and an empty value means "no override".
  if (['alpaca', 'llamafactory_sft'].includes(format) && trimmedInstruction) {
    request.instruction = trimmedInstruction
  }
  // The trainer-only copy is a LLaMA-Factory-only, opt-in derived output. The
  // canonical metadata-rich package stays the default and is still retained.
  if (['llamafactory_sft', 'llamafactory_dpo'].includes(format) && trainerOnly === true) {
    request.trainer_only = true
  }
  return request
}

export const CORRECTION_DOCUMENT_IDS_METADATA_KEY = 'correction_document_ids'

// Mirrors the server's pinned correction dependency parser: the field being
// absent means no pins, while a present field must be a unique list of
// nonblank, whitespace-free document ids.
function pinnedCorrectionDocumentIds(sample) {
  const metadata = sample?.metadata
  if (metadata == null || typeof metadata !== 'object') return null
  if (!(CORRECTION_DOCUMENT_IDS_METADATA_KEY in metadata)) return null
  const value = metadata[CORRECTION_DOCUMENT_IDS_METADATA_KEY]
  if (!Array.isArray(value)) throw new Error('sample correction dependencies are invalid')
  const documentIds = value.map((item) => {
    if (typeof item !== 'string' || !item || item !== item.trim() || /\s/.test(item)) {
      throw new Error('sample correction dependencies are invalid')
    }
    return item
  })
  if (new Set(documentIds).size !== documentIds.length) {
    throw new Error('sample correction dependencies are invalid')
  }
  return documentIds
}

// Approximates the server corpus scope for the local estimate. The server
// resolves current relation corrections itself; the loaded sample metadata
// only carries the pinned dependencies, so this filter can only fail closed
// on what the client can see.
function sampleMatchesSelectedCorpora(sample, selectedCorpusIds, corpusByDocumentId) {
  const sourceDocumentIds = new Set()
  for (const reference of sample.evidence ?? []) {
    if (reference?.kind === 'scenario_field') continue
    const documentId = reference?.document_id
    if (documentId == null || !corpusByDocumentId.has(documentId)) return false
    sourceDocumentIds.add(documentId)
  }
  let pinned
  try {
    pinned = pinnedCorrectionDocumentIds(sample)
  } catch {
    return false
  }
  for (const documentId of pinned ?? []) {
    if (!corpusByDocumentId.has(documentId)) return false
    sourceDocumentIds.add(documentId)
  }
  if (!sourceDocumentIds.size) return false
  return [...sourceDocumentIds].every((documentId) => (
    selectedCorpusIds.has(corpusByDocumentId.get(documentId))
  ))
}

export function filterApprovedExportSamples(samples, request, documents) {
  const corpusByDocumentId = new Map(documents.map((document) => [document.document_id, document.corpus_id]))
  const selectedCorpusIds = new Set(request.corpus_ids ?? [])
  return samples.filter((sample) => {
    if (sample.status !== 'approved') return false
    if (request.task_id && sample.task_id !== request.task_id) return false
    if (request.sample_ids.length && !request.sample_ids.includes(sample.sample_id)) return false
    if (request.scenario_id && sample.scenario_id !== request.scenario_id) return false
    if (
      request.scenario_snapshot_version !== null
      && sample.scenario_version !== String(request.scenario_snapshot_version)
    ) return false
    if (
      request.coverage_units.length
      && !request.coverage_units.some((unit) => sample.coverage_units?.includes(unit))
    ) return false
    if (
      request.graph_scopes?.length
      && !request.graph_scopes.includes(sample.metadata?.graph_scope ?? sample.graph_scope)
    ) return false
    if (selectedCorpusIds.size && !sampleMatchesSelectedCorpora(sample, selectedCorpusIds, corpusByDocumentId)) {
      return false
    }
    return true
  })
}

export function filterScopedDocuments(documents, identity, corpusId = '') {
  const requestedCorpus = String(corpusId ?? '').trim()
  const roles = Array.isArray(identity?.roles) ? identity.roles : []
  const canAccessAllScopes = roles.some((role) => ['data_admin', 'system_admin'].includes(role))
  const assignedCorpora = Array.isArray(identity?.corpus_ids) ? identity.corpus_ids : []
  const assignedGraphScopes = Array.isArray(identity?.graph_scopes) ? identity.graph_scopes : []
  return documents.filter((document) => {
    if (requestedCorpus && document.corpus_id !== requestedCorpus) return false
    if (!identity || canAccessAllScopes) return true
    return assignedCorpora.includes(document.corpus_id)
      && assignedGraphScopes.includes(document.group_id)
  })
}

export const DOCUMENT_UPLOAD_METADATA_FIELDS = [
  'title',
  'author',
  'source_url',
  'authorization_note',
  'usage_note',
  'corpus_id',
  'group_id',
  'chunk_min_characters',
  'chunk_max_characters',
  'chunk_overlap_characters',
  'chunking_strategy_version',
]

export function buildDocumentUploadMetadata(formData) {
  return Object.fromEntries(
    DOCUMENT_UPLOAD_METADATA_FIELDS.map((key) => {
      if (key === 'chunking_strategy_version') {
        return [key, normalizeChunkStrategyVersion(formData.get(key))]
      }
      return [key, String(formData.get(key) ?? '').trim()]
    }),
  )
}

export const DOCUMENT_CORPUS_ID_REQUIRED_ERROR = '请填写语料库 ID 后再上传，不能为空或只包含空格。'
export const DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR = '请填写图谱范围 ID 后再上传，不能为空或只包含空格。'

export function validateDocumentUploadScopes(metadata = {}) {
  const corpusId = String(metadata?.corpus_id ?? '').trim()
  const groupId = String(metadata?.group_id ?? '').trim()
  const errors = {}
  if (!corpusId) errors.corpus_id = DOCUMENT_CORPUS_ID_REQUIRED_ERROR
  else {
    const error = textLimitError(corpusId, { label: '语料库 ID', max: GRAPH_SCOPE_MAX_LENGTH })
    if (error) errors.corpus_id = error
  }
  if (!groupId) errors.group_id = DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR
  else {
    const error = textLimitError(groupId, { label: '图谱范围 ID', max: GRAPH_SCOPE_MAX_LENGTH })
    if (error) errors.group_id = error
  }
  return errors
}

export function documentFileSizeError(file, maxBytes = DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES) {
  const size = file?.size
  if (typeof size !== 'number' || !Number.isFinite(size) || size < 0) return ''
  const limit = normalizeDocumentMaxBytes(maxBytes)
  if (size <= limit) return ''
  return `文件大小 ${formatDocumentFileSize(size)} 超过上限 ${formatDocumentFileSize(limit)}，请拆分或压缩后再上传。`
}

export function documentUploadPercent(progress) {
  if (!progress || progress.phase !== 'upload') return null
  if (!progress.total || progress.total <= 0) return null
  const loaded = Math.min(Math.max(progress.loaded ?? 0, 0), progress.total)
  return Math.floor((loaded / progress.total) * 100)
}

export function documentUploadProgressLabel(progress) {
  if (!progress) return ''
  if (progress.phase === 'processing') {
    return '文件已发送，服务器正在解析与登记。取消只会停止等待，不会回滚服务器已完成的登记；可刷新文档列表确认。'
  }
  const percent = documentUploadPercent(progress)
  return percent === null ? '正在发送文件…' : `正在发送文件… ${percent}%`
}

export function documentUploadButtonLabel(progress) {
  if (!progress) return '上传中…'
  if (progress.phase === 'processing') return '服务器处理中…'
  const percent = documentUploadPercent(progress)
  return percent === null ? '上传中…' : `上传中 ${percent}%…`
}

export function selectCurrentExportPreview(preview, request) {
  return preview?.requestKey === JSON.stringify(request) ? preview : null
}

export function resolveDatasetExportAvailability(preview) {
  if (!preview) {
    return {
      canDownload: false,
      title: '',
      description: '请先对当前筛选运行服务端预检。',
    }
  }
  const eligible = preview.eligible_sample_count
  const invalid = preview.invalid_sample_count
  if (!Number.isInteger(eligible) || !Number.isInteger(invalid) || eligible < 0 || invalid < 0) {
    return {
      canDownload: false,
      title: '预检结果无效',
      description: '服务端预检结果缺少有效的样本计数，无法确认并下载。请重新运行预检或调整筛选范围。',
    }
  }
  if (preview.selection_truncated) {
    return {
      canDownload: false,
      title: '匹配样本超出导出上限',
      description: `当前筛选匹配的样本超过单次导出上限（${preview.sample_limit ?? '服务端配置'} 条），服务端只会检查其中一部分。请收窄筛选范围后重新预检。`,
    }
  }
  // Only an exact, measured estimate can prove the artifact is oversized.
  // Container estimates sum one-sample ZIP/Parquet containers, so they can
  // exceed the cap while one shared container fits; they stay advisory and the
  // formal export re-measures the real artifact.
  const estimateIsExact = preview.artifact_estimate_kind !== 'container_approximation'
  if (preview.artifact_estimate_exceeds_limit && estimateIsExact) {
    return {
      canDownload: false,
      title: '预计产物超出上限',
      description: `预计产物体积超过单次导出上限（${preview.artifact_byte_limit ?? '服务端配置'} 字节）。请减少样本、调整 think 策略或更换格式后重新预检。`,
    }
  }
  if (eligible === 0) {
    if (preview.matching_approved_sample_count === 0) {
      return {
        canDownload: false,
        title: '缺少已批准样本',
        description: '当前筛选范围内没有已批准样本，无法确认并下载。请先完成样本审核批准，或调整筛选范围。',
      }
    }
    return {
      canDownload: false,
      title: '预检没有通过的样本',
      description: '当前筛选没有通过预检的已批准样本，无法确认并下载。请先完成样本审核批准并修复未通过的预检问题，或调整筛选范围。',
    }
  }
  if (invalid > 0) {
    return {
      canDownload: false,
      title: '预检存在未通过样本',
      description: '当前筛选的已批准样本中存在未通过预检的样本，无法确认并下载。请根据上方校验结果修复问题或调整筛选范围。',
    }
  }
  return { canDownload: true, title: '', description: '' }
}

function describeJobStage(job) {
  const rawStage = typeof job.stage === 'string' ? job.stage.trim() : ''
  if (rawStage) return formatUserFacingStage(rawStage)
  if (job.status === 'queued') return '等待工作进程领取'
  if (job.status === 'retry_wait') return '等待自动重试'
  if (job.status === 'running') return '正在处理'
  return ''
}

function documentContentCount(document) {
  return document.page_count > 0
    ? `${document.page_count} 页`
    : `${document.source_block_count ?? 0} 个结构块`
}

function makeIdempotencyKey(prefix) {
  const randomId = globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random().toString(16).slice(2)}`
  return `${prefix}:${randomId}`
}

function StatusTag({ status, label }) {
  const key = typeof status === 'string' ? status.trim() : ''
  const text = formatUserFacingStatus(key)
  const variant = key && Object.prototype.hasOwnProperty.call(statusVariants, key)
    ? statusVariants[key]
    : 'neutral'
  return <Tag size="sm" variant={variant} text={label ?? text} />
}

function describeJobEvent(event) {
  const detail = event.detail ?? {}
  const pageRange = detail.page_start && detail.page_end
    ? `第 ${detail.page_start}-${detail.page_end} 页`
    : detail.page_number
      ? `第 ${detail.page_number} 页`
      : ''
  const failureLabel = detail.error_code
    ? ` · ${detail.error_code} · ${formatUserFacingStage(detail.failure_stage, '入图处理')}`
    : ''

  if (detail.chunk_status) {
    const counts = detail.chunk_entity_count !== undefined
      ? ` · ${detail.chunk_entity_count} 实体 / ${detail.chunk_relationship_count ?? 0} 关系`
      : ''
    return `${formatUserFacingStatus(detail.chunk_status)}${pageRange ? ` · ${pageRange}` : ''}${counts}${detail.chunk_status === 'failed' ? failureLabel : ''}`
  }
  if (detail.page_status) {
    return `${formatUserFacingStatus(detail.page_status)}${pageRange ? ` · ${pageRange}` : ''}`
  }
  if (detail.completed_chunks !== undefined) {
    return `${detail.completed_chunks}/${detail.total_chunks ?? '?'} 分块 · ${detail.entity_count ?? 0} 实体 / ${detail.relationship_count ?? 0} 关系（本次尝试）`
  }
  const eventTypeKey = typeof event.event_type === 'string' ? event.event_type.trim() : ''
  const eventTypeLabel = eventTypeKey ? formatUserFacingStatus(eventTypeKey, '') : ''
  const stageKey = typeof event.stage === 'string' ? event.stage.trim() : ''
  const eventLabel = eventTypeLabel || (stageKey ? formatUserFacingStage(stageKey) : '') || '处理记录'
  return `${eventLabel}${failureLabel}`
}

export function JobEventDetails({ job }) {
  const [isOpen, setIsOpen] = useState(false)
  const [events, setEvents] = useState([])
  const [page, setPage] = useState({ total: null, hasMore: false, nextBeforeEventId: null })
  const [loading, setLoading] = useState(false)
  const [loadingOlder, setLoadingOlder] = useState(false)
  const [error, setError] = useState('')
  const loadedOlderRef = useRef(false)
  const jobIdRef = useRef(job.job_id)
  jobIdRef.current = job.job_id

  useEffect(() => {
    loadedOlderRef.current = false
    setEvents([])
    setPage({ total: null, hasMore: false, nextBeforeEventId: null })
    setError('')
  }, [job.job_id])

  useEffect(() => {
    if (!isOpen) return undefined
    let active = true
    let requestPending = false
    let timer

    async function refreshEvents() {
      if (requestPending) return
      requestPending = true
      try {
        const result = await jobsApi.events(job.job_id, JOB_EVENTS_PAGE_SIZE)
        if (active) {
          setEvents((current) => mergeJobEvents(current, result))
          const metadata = readJobEventsMetadata(result)
          if (metadata && !loadedOlderRef.current) {
            setPage({
              total: metadata.total,
              hasMore: metadata.hasMore,
              nextBeforeEventId: metadata.nextBeforeEventId,
            })
          } else if (metadata && metadata.total !== null) {
            setPage((current) => ({ ...current, total: metadata.total }))
          }
          setError('')
        }
      } catch (requestError) {
        if (active) setError(formatUserFacingError(requestError))
      } finally {
        requestPending = false
        if (active) {
          setLoading(false)
          if (isActiveJob(job)) timer = setTimeout(refreshEvents, 10000)
        }
      }
    }

    setLoading(true)
    refreshEvents()
    return () => {
      active = false
      clearTimeout(timer)
    }
  }, [isOpen, job.job_id, job.status])

  async function loadOlderEvents() {
    if (loadingOlder || !page.hasMore || page.nextBeforeEventId === null) return
    const jobId = job.job_id
    setLoadingOlder(true)
    try {
      const result = await jobsApi.events(jobId, JOB_EVENTS_PAGE_SIZE, {
        beforeEventId: page.nextBeforeEventId,
      })
      if (jobIdRef.current !== jobId) return
      const metadata = readJobEventsMetadata(result)
      loadedOlderRef.current = true
      setEvents((current) => mergeJobEvents(current, result))
      setPage((current) => (
        metadata
          ? {
              total: metadata.total ?? current.total,
              hasMore: metadata.hasMore,
              nextBeforeEventId: metadata.nextBeforeEventId,
            }
          : { ...current, hasMore: false, nextBeforeEventId: null }
      ))
      setError('')
    } catch (requestError) {
      if (jobIdRef.current === jobId) setError(formatUserFacingError(requestError))
    } finally {
      if (jobIdRef.current === jobId) setLoadingOlder(false)
    }
  }

  const total = typeof page.total === 'number' ? page.total : null
  const truncated = page.hasMore || (total !== null && events.length < total)
  return <details className="job-event-details" onToggle={(event) => setIsOpen(event.currentTarget.open)}>
    <summary>查看处理记录 / 查看日志</summary>
    {loading && events.length === 0 && <div className="job-event-state">正在读取…</div>}
    {error && <div className="job-event-state job-event-error">读取失败：{error}</div>}
    {!loading && !error && events.length === 0 && <div className="job-event-state">暂无记录</div>}
    {events.length > 0 && <ol className="job-event-list">
      {events.map((event) => <li key={event.event_id}>
        <time dateTime={event.occurred_at}>
          <span>{formatDisplayDate(event.occurred_at)}</span>
          <span>{formatDisplayTime(event.occurred_at)}</span>
        </time>
        <span>{describeJobEvent(event)}</span>
      </li>)}
    </ol>}
    {(total !== null || truncated) && <div className="job-event-state job-event-page">
      <span>{total !== null ? `已显示 ${events.length} / 共 ${total} 条记录` : `已显示 ${events.length} 条记录`}{truncated ? '，仅显示部分历史' : ''}</span>
      {page.hasMore && page.nextBeforeEventId !== null && <Button variant="tertiary" size="small" disabled={loadingOlder} onClick={loadOlderEvents}>{loadingOlder ? '正在读取…' : '加载更早记录'}</Button>}
    </div>}
  </details>
}

function JobProgress({ job, document = null, onCancel, canCancel = true }) {
  const ingestionDiagnostic = job.job_type === 'document_ingest' && job.error
    ? resolveIngestionDiagnostic({ document, job })
    : null
  const generationDiagnostic = job.job_type === 'dataset_generation' && job.error
    ? resolveGenerationDiagnostic({ job })
    : null
  return <div className="job-progress">
    <div className="job-progress-heading">
      <div><StatusTag status={job.status} /><span>{describeJobStage(job)}</span></div>
      <strong>{Math.max(0, Math.min(100, job.progress ?? 0))}%</strong>
    </div>
    <progress max="100" value={Math.max(0, Math.min(100, job.progress ?? 0))} />
    {ingestionDiagnostic && <IngestionFailureDiagnostics
      diagnostic={ingestionDiagnostic}
      documentId={job.document_id || document?.document_id || ''}
      jobId={job.job_id}
      compact
    />}
    {generationDiagnostic && <GenerationFailureDiagnostics
      diagnostic={generationDiagnostic}
      taskId={job.task_id}
      jobId={job.job_id}
      compact
    />}
    {!ingestionDiagnostic && !generationDiagnostic && (job.error || job.pollError) && <div className="error-note">{formatUserFacingError(job.error || job.pollError, { fallback: '后台任务处理失败，请刷新任务列表查看状态；如持续失败，请联系管理员。' })}</div>}
    {['document_ingest', PAGE_ENRICHMENT_JOB_TYPE].includes(job.job_type) && <JobEventDetails job={job} />}
    {isActiveJob(job) && canCancel && <div className="job-progress-actions"><Button variant="secondary" size="small" iconLeft={<X size={14} />} disabled={job.cancellationSaving || job.cancellation_requested} onClick={() => onCancel(job)}>{job.cancellation_requested ? '等待取消…' : job.cancellationSaving ? '正在取消…' : '取消任务'}</Button></div>}
  </div>
}

function PageHeader({ eyebrow, title, description, action }) {
  return (
    <div className="page-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1 data-workspace-page-title tabIndex={-1}>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {action && <div className="page-actions">{action}</div>}
    </div>
  )
}

export function dataTableScrollRegionAttributes({
  scrollable = false,
  scrollLabel = '',
  scrollHintId = '',
} = {}) {
  if (!scrollable || !scrollLabel) return null
  return {
    tabindex: '0',
    role: 'region',
    'aria-label': scrollLabel,
    ...(scrollHintId ? { 'aria-describedby': scrollHintId } : {}),
  }
}

function DataTable({
  headers,
  children,
  className = '',
  scrollLabel = '',
  scrollHint = '',
}) {
  const containerRef = useRef(null)
  const scrollHintId = useId()
  const [scrollable, setScrollable] = useState(false)

  useEffect(() => {
    const container = containerRef.current
    if (!container || !scrollLabel) return undefined
    const attributeNames = ['tabindex', 'role', 'aria-label', 'aria-describedby']
    const syncScrollRegion = () => {
      const canScroll = container.scrollWidth > container.clientWidth + 1
      setScrollable(canScroll)
      for (const name of attributeNames) container.removeAttribute(name)
      const regionAttributes = dataTableScrollRegionAttributes({
        scrollable: canScroll,
        scrollLabel,
        scrollHintId: scrollHint ? scrollHintId : '',
      })
      if (regionAttributes) {
        for (const [name, value] of Object.entries(regionAttributes)) {
          container.setAttribute(name, value)
        }
      }
    }
    syncScrollRegion()
    window.addEventListener('resize', syncScrollRegion)
    const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(syncScrollRegion) : null
    observer?.observe(container)
    return () => {
      window.removeEventListener('resize', syncScrollRegion)
      observer?.disconnect()
      for (const name of attributeNames) container.removeAttribute(name)
    }
  }, [scrollLabel, scrollHint, scrollHintId])

  return <>
    {scrollHint && scrollable && <p id={scrollHintId} className="table-scroll-hint">{scrollHint}</p>}
    <div className={`table-wrap ${className}`}>
      <Table className="ops-table" containerRef={containerRef}>
        <TableHeader>
          <TableRow>{headers.map((header) => <TableHead key={header}>{header}</TableHead>)}</TableRow>
        </TableHeader>
        <TableBody>{children}</TableBody>
      </Table>
    </div>
  </>
}

function EmptyRow({ colSpan, children }) {
  return <TableRow><TableCell colSpan={colSpan} className="empty-cell">{children}</TableCell></TableRow>
}

export function DocumentListRow({
  document,
  jobs = [],
  canWrite = false,
  submitting = false,
  onOpenDetails,
  onIngest,
  onCancelJob,
}) {
  const unresolved = document.unresolved_pages ?? []
  const documentJobs = (Array.isArray(jobs) ? jobs : []).filter((job) => (
    job?.job_type === 'document_ingest' && job.document_id === document.document_id
  ))
  const activeIngestJob = documentJobs.find(isActiveJob)
  const terminalIngestJob = documentJobs.find((job) => !isActiveJob(job))
  const terminalJobDiagnosticApplies = !activeIngestJob
    && document.ingest_status !== 'completed'
    && document.ingest_status !== 'failed'
  const ingestionDiagnostic = !activeIngestJob && document.ingest_status !== 'completed'
    ? resolveIngestionDiagnostic({
        document,
        job: terminalJobDiagnosticApplies ? terminalIngestJob : null,
      })
    : null
  const ingestionDiagnosticJob = terminalJobDiagnosticApplies ? terminalIngestJob : null
  const status = documentDisplayStatus(document, jobs)
  const title = String(document.title ?? '').trim()
  const fileName = String(document.file_name ?? '')
  const showFileName = Boolean(title) && title !== fileName
  const canIngest = canWrite && canIngestDocument(document, jobs)
  return <TableRow>
    <TableCell><div className="document-name"><FileText size={16} /><div><strong>{title || fileName}</strong><div className="secondary-text">{showFileName ? `${fileName} · ` : ''}SHA-256 {String(document.file_sha256 ?? '').slice(0, 12)}…</div></div></div></TableCell>
    <TableCell>{document.corpus_id}<div className="secondary-text">{document.group_id}</div></TableCell>
    <TableCell>{documentSourceFormatLabel(document.source_format)}<div className="secondary-text">{documentContentCount(document)}</div></TableCell>
    <TableCell>{document.chunk_count}</TableCell>
    <TableCell>{!activeIngestJob && <StatusTag status={status} />}{unresolved.length > 0 && <div className="secondary-text">{unresolved.length} 页待识别</div>}{activeIngestJob && <JobProgress job={activeIngestJob} document={document} onCancel={onCancelJob} canCancel={canWrite} />}{!activeIngestJob && terminalIngestJob && <JobEventDetails job={terminalIngestJob} />}{ingestionDiagnostic
      ? <IngestionFailureDiagnostics diagnostic={ingestionDiagnostic} documentId={document.document_id} jobId={ingestionDiagnosticJob?.job_id} />
      : document.ingest_error && <div className="error-note">{formatUserFacingError(document.ingest_error, { fallback: '图谱入库失败，请查看文档详情或处理记录中的诊断。' })}</div>}</TableCell>
    <TableCell className="row-actions">
      <Button variant="secondary" size="small" iconLeft={<FileText size={14} />} onClick={() => onOpenDetails(document.document_id)}>查看详情</Button>
      {canIngest && <Button variant="primary" size="small" disabled={submitting} onClick={() => onIngest(document)}>{submitting ? '正在提交…' : '写入图谱'}</Button>}
    </TableCell>
  </TableRow>
}

export function OverviewRecentDocuments({
  documents = [],
  jobs = [],
  canWrite = false,
  submittingIds,
  loading = false,
  onRetry,
}) {
  const recentDocuments = (Array.isArray(documents) ? documents : []).slice(0, 4)
  return <DataTable
    headers={['文档', '语料范围', '格式', '状态', '操作']}
    className="overview-recent-documents"
    scrollLabel="最近文档表格，可横向滚动查看格式、状态和操作"
    scrollHint="左右滑动，或聚焦表格后用方向键查看格式、状态与操作"
  >
    {recentDocuments.map((item) => {
      const submitting = Boolean(submittingIds?.has?.(item.document_id))
      const canRetry = canWrite && isActionableIngestFailure(item, jobs)
      return <TableRow key={item.document_id}>
        <TableCell><strong>{item.title || item.file_name}</strong><div className="secondary-text">{item.file_name}</div></TableCell>
        <TableCell>{item.corpus_id}</TableCell>
        <TableCell>{documentSourceFormatLabel(item.source_format)} · {documentContentCount(item)}</TableCell>
        <TableCell><StatusTag status={documentDisplayStatus(item, jobs)} /></TableCell>
        <TableCell className="row-actions">
          {canRetry && <Button variant="primary" size="small" disabled={submitting} onClick={() => onRetry?.(item)}>{submitting ? '正在提交…' : '重试写入图谱'}</Button>}
        </TableCell>
      </TableRow>
    })}
    {!recentDocuments.length && <EmptyRow colSpan={5}>{loading ? '正在读取登记信息…' : '尚无已登记文档'}</EmptyRow>}
  </DataTable>
}

export function WorkspaceIdentityMark() {
  return <div className="workspace-mark"><span>研</span><div><strong>业务工作区</strong><small>Graphiti Studio</small></div></div>
}

function emptyGenerationTaskDetail() {
  return {
    open: false,
    loading: false,
    error: '',
    taskId: '',
    task: null,
    samples: [],
    total: null,
    nextOffset: null,
    loadingMore: false,
  }
}

export function TopbarSessionAction({ tokenPresent, onLogout, onLogin }) {
  const label = tokenPresent ? '退出登录' : '登录'
  return <Button
    type="button"
    className="topbar-session-action"
    variant="tertiary"
    size="small"
    aria-label={label}
    title={label}
    iconLeft={tokenPresent ? <LogOut size={15} aria-hidden="true" /> : <KeyRound size={15} aria-hidden="true" />}
    onClick={tokenPresent ? onLogout : onLogin}
  >{label}</Button>
}

export function AppContent({ sessionEpoch }) {
  const [page, setPage] = useState(() => workspaceRouteFromHash(window.location.hash))
  const pageRef = useRef(page)
  const pageFocusRequest = useRef(null)
  if (pageFocusRequest.current === null) {
    pageFocusRequest.current = createWorkspaceFocusRequest()
  }
  pageRef.current = page
  const [tokenPresent, setTokenPresent] = useState(false)
  const [authChecking, setAuthChecking] = useState(true)
  const [authVerificationError, setAuthVerificationError] = useState('')
  const [identity, setIdentity] = useState(null)
  const [loginOpen, setLoginOpen] = useState(false)
  const [toast, setToast] = useState(null)
  const toastSequence = useRef(0)
  const [scenarios, setScenarios] = useState([])
  const [scenarioSearch, setScenarioSearch] = useState('')
  const scenarioSearchRef = useRef(scenarioSearch)
  scenarioSearchRef.current = scenarioSearch
  const scenarioListRequest = useRef(createRequestState())
  const [scenarioState, setScenarioState] = useState({ loading: false, error: '' })
  const [scenarioPage, setScenarioPage] = useState({ offset: 0, hasMore: false, total: 0 })
  const [scenarioDialog, setScenarioDialog] = useState(null)
  const [scenarioSaving, setScenarioSaving] = useState(false)
  const scenarioSaveOperation = useRef(createDialogOperationState())
  const scenarioActionOperation = useRef(createDialogOperationState())
  const scenarioReviewOperation = useRef(createDialogOperationState())
  const [scenarioError, setScenarioError] = useState('')
  const [scenarioNameError, setScenarioNameError] = useState('')
  const scenarioNameInput = useRef(null)
  const [scenarioAction, setScenarioAction] = useState('')
  const [scenarioDeactivateTarget, setScenarioDeactivateTarget] = useState(null)
  const scenarioDeactivateReturnFocus = useRef(null)
  const scenarioDeactivateInFlight = useRef(false)
  // The instantiation dialog is owned by one published template version.
  // Reopening or closing supersedes the previous request id so a late
  // response can never settle into a different dialog owner.
  const [scenarioInstantiateTarget, setScenarioInstantiateTarget] = useState(null)
  const scenarioInstantiateOperation = useRef(createDialogOperationState())
  const assignedScenarioScopes = Array.isArray(identity?.graph_scopes) ? identity.graph_scopes : []
  const scenarioInstantiationScopes = includesAnyRole(identity?.roles, ['data_admin', 'system_admin'])
    ? null
    : assignedScenarioScopes
  const [scenarioReviewDialog, setScenarioReviewDialog] = useState(null)
  const [scenarioReviewNote, setScenarioReviewNote] = useState('')
  const [scenarioReviewError, setScenarioReviewError] = useState('')
  const [scenarioReviewSaving, setScenarioReviewSaving] = useState(false)
  const [scenarioDiff, setScenarioDiff] = useState(null)
  // Bounded recent-document window for overview rows and job labels. The
  // overview metrics come from the server document stats aggregation.
  const [documents, setDocuments] = useState([])
  const [documentPageItems, setDocumentPageItems] = useState([])
  const [documentState, setDocumentState] = useState({ loading: false, error: '' })
  const [documentPage, setDocumentPage] = useState({ offset: 0, hasMore: false, total: null })
  const documentListRequest = useRef(createRequestState())
  const documentAllRequest = useRef(createRequestState())
  const documentStatsRequest = useRef(createRequestState())
  const [documentStatsState, setDocumentStatsState] = useState({ loading: false, error: '', stats: null })
  const [overviewStats, setOverviewStats] = useState({ loading: false, error: '', pendingReviewCount: null })
  const [documentSearch, setDocumentSearch] = useState('')
  const [documentCorpus, setDocumentCorpus] = useState('')
  const [documentCorpusInput, setDocumentCorpusInput] = useState('')
  const [documentTab, setDocumentTab] = useState(() => workspaceDocumentTabFromHash(window.location.hash))
  const documentTabRef = useRef(documentTab)
  documentTabRef.current = documentTab
  const [documentDetailOpen, setDocumentDetailOpen] = useState(false)
  const [documentDetailId, setDocumentDetailId] = useState('')
  const [documentDetail, setDocumentDetail] = useState(null)
  const [documentDetailState, setDocumentDetailState] = useState({ loading: false, error: '' })
  const [detailPageOffset, setDetailPageOffset] = useState(0)
  const [selectedDetailPageNumber, setSelectedDetailPageNumber] = useState(1)
  const [graphScope, setGraphScope] = useState('')
  const [extractionProfileDraft, setExtractionProfileDraft] = useState(() => createEmptyExtractionProfileDraft())
  const [extractionProfileMeta, setExtractionProfileMeta] = useState(null)
  const [extractionProfileState, setExtractionProfileState] = useState({ scope: '', loading: false, error: '' })
  const [extractionProfileSavingScopes, setExtractionProfileSavingScopes] = useState(() => new Map())
  const [extractionProfileErrors, setExtractionProfileErrors] = useState(() => new Map())
  const extractionProfileRequest = useRef(0)
  const extractionProfileController = useRef(null)
  const extractionProfileSaveRequest = useRef(0)
  const extractionProfileSavingRef = useRef(new Map())
  const extractionProfileMetaRef = useRef(extractionProfileMeta)
  extractionProfileMetaRef.current = extractionProfileMeta
  const extractionProfileScope = useRef(graphScope)
  extractionProfileScope.current = graphScope
  const [graphQuery, setGraphQuery] = useState('')
  const [graphEntityFilter, setGraphEntityFilter] = useState('')
  const [graphRelationTypeFilter, setGraphRelationTypeFilter] = useState('')
  const [graphFilterCatalog, setGraphFilterCatalog] = useState({ entities: [], relationTypes: [] })
  const [graphResults, setGraphResults] = useState(null)
  const [graphSearchLimit, setGraphSearchLimit] = useState(GRAPH_SEARCH_DEFAULT_LIMIT)
  const [graphSearchEpoch, setGraphSearchEpoch] = useState(0)
  const [graphState, setGraphState] = useState({ loading: false, error: '' })
  const [selectedGraphRelationId, setSelectedGraphRelationId] = useState('')
  const [graphReviewDialog, setGraphReviewDialog] = useState(null)
  const [graphReviewStatus, setGraphReviewStatus] = useState('supported')
  const [graphReviewNote, setGraphReviewNote] = useState('')
  const [graphReviewSaving, setGraphReviewSaving] = useState(false)
  const [graphReviewError, setGraphReviewError] = useState('')
  const [graphReviewEvidenceState, setGraphReviewEvidenceState] = useState({ loading: false, error: '' })
  const [graphReviewSourceStates, setGraphReviewSourceStates] = useState({})
  const graphReviewRequest = useRef(0)
  const graphReviewOperation = useRef(createDialogOperationState())
  const graphSearchRequest = useRef(0)
  const graphSearchController = useRef(null)
  const graphSearchKey = useRef('')
  const graphScopeManual = useRef(false)
  const autoGraphScope = useRef('')
  const previousGraphScope = useRef(graphScope)
  const identityKey = identity?.user_id ?? identity?.subject ?? ''
  const previousIdentityKey = useRef(identityKey)
  const identityRef = useRef(identity)
  identityRef.current = identity
  const [documentDialogOpen, setDocumentDialogOpen] = useState(false)
  const [documentChunkStrategy, setDocumentChunkStrategy] = useState(DEFAULT_CHUNK_STRATEGY_VERSION)
  const [documentSaving, setDocumentSaving] = useState(false)
  const [documentMaxBytes, setDocumentMaxBytes] = useState(DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
  const [documentUploadProgress, setDocumentUploadProgress] = useState(null)
  const documentUploadController = useRef(null)
  const documentUploadRequest = useRef(0)
  const [documentFormats, setDocumentFormats] = useState([])
  const [documentFormatsLoading, setDocumentFormatsLoading] = useState(false)
  const [documentFormatsError, setDocumentFormatsError] = useState('')
  const [ingestSubmittingIds, setIngestSubmittingIds] = useState(() => new Set())
  const ingestSubmittingRef = useRef(new Set())
  const [documentError, setDocumentError] = useState('')
  const [documentCorpusIdError, setDocumentCorpusIdError] = useState('')
  const [documentGraphScopeIdError, setDocumentGraphScopeIdError] = useState('')
  const documentCorpusIdInput = useRef(null)
  const documentGraphScopeIdInput = useRef(null)
  const loginUsernameInput = useRef(null)
  const retrySessionVerificationButton = useRef(null)
  const retrySessionVerificationRef = useRef(() => {})
  const [loginSaving, setLoginSaving] = useState(false)
  const [loginError, setLoginError] = useState('')
  const [users, setUsers] = useState([])
  const [usersState, setUsersState] = useState({ loading: false, error: '' })
  const [usersPage, setUsersPage] = useState({ offset: 0, total: null, nextOffset: null, hasMore: false })
  const usersRequest = useRef(createRequestState())
  const [userDialog, setUserDialog] = useState(null)
  const [userSaving, setUserSaving] = useState(false)
  const userSaveOperation = useRef(createDialogOperationState())
  const userToggleOperation = useRef(createDialogOperationState())
  const [userError, setUserError] = useState('')
  const [systemSettings, setSystemSettings] = useState(null)
  const [systemSettingsState, setSystemSettingsState] = useState({ loading: false, error: '' })
  const systemSettingsRequest = useRef(createRequestState())
  const [systemSettingsSaving, setSystemSettingsSaving] = useState(false)
  const systemSettingsOperation = useRef(createDialogOperationState())
  const [systemSettingsError, setSystemSettingsError] = useState('')
  const [systemSettingsSuccess, setSystemSettingsSuccess] = useState('')
  const [sessions, setSessions] = useState([])
  const [sessionsState, setSessionsState] = useState({ loading: false, error: '' })
  const [sessionAction, setSessionAction] = useState('')
  const [passwordState, setPasswordState] = useState({ saving: false, error: '', success: '' })
  const [publishedTemplates, setPublishedTemplates] = useState([])
  const [generationTemplateKey, setGenerationTemplateKey] = useState('')
  const [templateState, setTemplateState] = useState({ loading: false, error: '' })
  const [generationTemplates, setGenerationTemplates] = useState([])
  const [generationTemplateRegistryState, setGenerationTemplateRegistryState] = useState({ loading: false, error: '' })
  const [generationThinkTemplateKey, setGenerationThinkTemplateKey] = useState('custom')
  const [generationAnswerTemplateKey, setGenerationAnswerTemplateKey] = useState('custom')
  const [generationTemplateDialog, setGenerationTemplateDialog] = useState(null)
  const [generationTemplateForm, setGenerationTemplateForm] = useState(() => emptyGenerationTemplateForm())
  const [generationTemplateSaving, setGenerationTemplateSaving] = useState(false)
  const generationTemplateSaveOperation = useRef(createDialogOperationState())
  const generationTemplateActionOperation = useRef(createDialogOperationState())
  const generationTemplateReviewOperation = useRef(createDialogOperationState())
  const [generationTemplateError, setGenerationTemplateError] = useState('')
  const [generationTemplateAction, setGenerationTemplateAction] = useState('')
  const [generationTemplateReviewNote, setGenerationTemplateReviewNote] = useState('')
  const [generationTemplateNotice, setGenerationTemplateNotice] = useState('')
  const [generationTasks, setGenerationTasks] = useState([])
  const [generationTaskState, setGenerationTaskState] = useState({ loading: false, error: '' })
  const [generationTaskPage, setGenerationTaskPage] = useState({ offset: 0, total: null, nextOffset: null, hasMore: false })
  const [generationTaskDetail, setGenerationTaskDetail] = useState(emptyGenerationTaskDetail)
  const generationTasksRequest = useRef(createRequestState())
  const generationTaskDetailRequest = useRef(createRequestState())
  const [generationSaving, setGenerationSaving] = useState(false)
  const generationOperation = useRef(createDialogOperationState())
  const generationSnapshots = useRef(new Map())
  const [generationError, setGenerationError] = useState('')
  const [generationFailure, setGenerationFailure] = useState(null)
  const [generationResult, setGenerationResult] = useState(null)
  const [generationSnapshotState, setGenerationSnapshotState] = useState({ loading: false, error: '' })
  const [generationInstantiationState, setGenerationInstantiationState] = useState({ loading: false, error: '' })
  const [generationIncludeThink, setGenerationIncludeThink] = useState(true)
  const [generationCoverageIteration, setGenerationCoverageIteration] = useState(false)
  const [generationMultiTurn, setGenerationMultiTurn] = useState(false)
  const [generationClarification, setGenerationClarification] = useState(false)
  const [scenarioInstanceFormState, setScenarioInstanceFormState] = useState(() => createScenarioInstanceFormState())
  const [generationTab, setGenerationTab] = useState('configure')
  const [jobs, setJobs] = useState([])
  const [jobsPage, setJobsPage] = useState({ total: null, limit: 100, offset: 0, nextOffset: null, hasMore: false })
  const [jobHistoryOpen, setJobHistoryOpen] = useState(false)
  const [jobHistory, setJobHistory] = useState([])
  const [jobHistoryPage, setJobHistoryPage] = useState({ offset: 0, total: null, nextOffset: null })
  const [jobHistoryState, setJobHistoryState] = useState({ loading: false, error: '' })
  const jobHistoryRequest = useRef(createRequestState())
  // Authoritative job store for this session: it applies every server response
  // synchronously (so late list snapshots reconcile against newer poll/enqueue
  // records) and owns the one terminal side effect per tracked job.
  const jobSessionCallbacks = React.useRef({})
  const jobSession = useMemo(() => createJobSession({
    onChange: (nextJobs) => setJobs(nextJobs),
    onTerminal: (job) => jobSessionCallbacks.current.onTerminal?.(job),
    onGenerationJob: (job) => jobSessionCallbacks.current.onGenerationJob?.(job),
  }), [])
  const [sampleFilter, setSampleFilter] = useState('')
  const [sampleSearch, setSampleSearch] = useState('')
  // Full sample list used by the export filters; the review queue pages into
  // its own window so neither view can overwrite the other.
  const [samples, setSamples] = useState([])
  const [reviewSamples, setReviewSamples] = useState([])
  const [sampleState, setSampleState] = useState({ loading: false, error: '' })
  const [samplePage, setSamplePage] = useState({ offset: 0, hasMore: false, total: null })
  const sampleListRequest = useRef(createRequestState())
  const [selectedSampleId, setSelectedSampleId] = useState('')
  const [selectedSample, setSelectedSample] = useState(null)
  const [sampleDetailState, setSampleDetailState] = useState({ loading: false, error: '' })
  const [sampleDetailReload, setSampleDetailReload] = useState(0)
  const [scoreSaving, setScoreSaving] = useState(false)
  const [scoreError, setScoreError] = useState('')
  const [reviewSaving, setReviewSaving] = useState(false)
  const [reviewError, setReviewError] = useState('')
  const [reviewReason, setReviewReason] = useState('')
  // Bounded batch review: the page envelope's revision tokens, the explicit
  // selection captured with those tokens, and one synchronous run owner.
  const [reviewTokens, setReviewTokens] = useState({})
  const [batchReviewSelection, setBatchReviewSelection] = useState(() => new Map())
  const [batchReviewReason, setBatchReviewReason] = useState('')
  const [batchReviewState, setBatchReviewState] = useState(createEmptyBatchReviewState)
  const batchReviewRun = useRef(null)
  // The loaded window the visible rows and tokens belong to. A filter, search
  // or page read in progress never authorizes a write from older rows.
  const [reviewWindow, setReviewWindow] = useState({ key: '', ready: false })
  const reviewWindowRef = useRef({ key: '', ready: false })
  const selectedSampleIdRef = useRef('')
  const [preferenceSelection, setPreferenceSelection] = useState(createEmptyPreferenceSelection)
  const [candidateInputs, setCandidateInputs] = useState([
    { completion_id: 'candidate-a', answer: '', think: '' },
    { completion_id: 'candidate-b', answer: '', think: '' },
  ])
  const [exportFormat, setExportFormat] = useState('alpaca')
  const [exportTaskId, setExportTaskId] = useState('')
  const [exportSampleIds, setExportSampleIds] = useState([])
  const [exportScenarioSnapshotKey, setExportScenarioSnapshotKey] = useState('')
  const [exportCoverageUnits, setExportCoverageUnits] = useState([])
  const [exportCorpusIds, setExportCorpusIds] = useState([])
  const [exportGraphScopes, setExportGraphScopes] = useState([])
  const [exportInstruction, setExportInstruction] = useState('')
  const [exportTrainerOnly, setExportTrainerOnly] = useState(false)
  const [includeThink, setIncludeThink] = useState(true)
  const [exportState, setExportState] = useState({ loading: false, error: '', fileName: '', schemaVersion: '', cancelled: false })
  const [exportPreview, setExportPreview] = useState(null)
  const [exportPreviewState, setExportPreviewState] = useState({ loading: false, error: '', cancelled: false })
  const [exportOptions, setExportOptions] = useState(emptyExportOptions)
  const [exportOptionsState, setExportOptionsState] = useState({ loading: false, error: '' })
  const [exportHistory, setExportHistory] = useState([])
  const [exportHistoryState, setExportHistoryState] = useState({
    loading: false,
    error: '',
    refreshError: '',
    actionId: '',
  })
  const [exportHistoryPage, setExportHistoryPage] = useState({ offset: 0, hasMore: false })
  const exportHistoryRequest = useRef(createRequestState())
  const exportHistoryAction = useRef(createRequestState())
  const [selectedExportManifest, setSelectedExportManifest] = useState(null)
  const [exportRevokeTarget, setExportRevokeTarget] = useState(null)
  const [exportRevokeReason, setExportRevokeReason] = useState('')
  const [exportRevokeError, setExportRevokeError] = useState('')
  const [exportRevokeSaving, setExportRevokeSaving] = useState(false)
  const exportRevokeOperation = useRef(createDialogOperationState())
  const documentDetailRequest = React.useRef(0)
  const authVerificationRequest = useRef(0)
  const generationResultRef = React.useRef(generationResult)
  const sampleDetailRequest = React.useRef(0)
  const sampleScoreRequest = React.useRef(0)
  const sampleScoreController = React.useRef(null)
  const sampleScoreIdempotency = React.useRef({ signature: '', key: '' })
  const sampleScoreOperation = useRef(createDialogOperationState())
  const sampleReviewOperation = useRef(createDialogOperationState())
  const exportPreviewRequest = React.useRef(0)
  const exportPreviewController = React.useRef(null)
  const exportController = React.useRef(null)
  const exportOperation = useRef(createDialogOperationState())
  const [scoreCancelled, setScoreCancelled] = useState(false)
  const generationTemplateRequest = React.useRef(0)
  const generationTemplateController = React.useRef(null)
  const generationSnapshotRequest = React.useRef(0)
  const generationInstantiationRequest = React.useRef(0)
  // Self-service account reads share one latest-request slot, and each write
  // owns at most one operation per session epoch. A settle from an older read,
  // operation or account can then neither overwrite the newer state nor end
  // the session that a new login established.
  const sessionsRequest = useRef(createRequestState())
  const sessionActionOperation = useRef(createDialogOperationState())
  const passwordOperation = useRef(createDialogOperationState())
  const selectedGenerationTemplate = publishedTemplates.find((item) => `${item.template_id}:${item.version}` === generationTemplateKey) ?? null
  const selectedGenerationTemplateKey = scenarioTemplateKey(selectedGenerationTemplate)
  const publishedGenerationTemplates = useMemo(
    () => selectPublishedGenerationTemplates(generationTemplates),
    [generationTemplates],
  )
  const selectedGenerationThinkTemplate = publishedGenerationTemplates.find(
    (item) => item.template_kind === 'think' && generationTemplateKeyOf(item) === generationThinkTemplateKey,
  ) ?? null
  const selectedGenerationAnswerTemplate = publishedGenerationTemplates.find(
    (item) => item.template_kind === 'answer' && generationTemplateKeyOf(item) === generationAnswerTemplateKey,
  ) ?? null
  const graphScopeOptions = useMemo(() => {
    const byId = new Map()
    for (const document of [...documents, ...documentPageItems]) {
      const documentId = document?.document_id
      if (documentId && !byId.has(documentId)) byId.set(documentId, document)
    }
    return deriveGraphScopeOptions([...byId.values()], identity)
  }, [documents, documentPageItems, identity])

  generationResultRef.current = generationResult
  // Read the live detail selection when a batch settles; a value captured when
  // the batch started may already point at a different open sample.
  selectedSampleIdRef.current = selectedSampleId
  jobSessionCallbacks.current = {
    onTerminal: handleTerminalJob,
    onGenerationJob: restoreGenerationResult,
  }

  useEffect(() => {
    setScenarioInstanceFormState((current) => syncScenarioInstanceFormState(current, selectedGenerationTemplateKey))
  }, [selectedGenerationTemplateKey])

  useEffect(() => {
    if (previousIdentityKey.current === identityKey) return
    previousIdentityKey.current = identityKey
    graphScopeManual.current = false
    autoGraphScope.current = ''
    clearGraphFilters()
    clearGraphSearchState()
    updateGraphScope('')
  }, [identityKey])

  useEffect(() => {
    if (previousGraphScope.current === graphScope) return
    previousGraphScope.current = graphScope
    clearGraphFilters()
    clearGraphSearchState()
  }, [graphScope])

  useEffect(() => {
    if (page !== 'documents' || documentTab !== 'entities' || !tokenPresent) return undefined
    return () => {
      const controller = graphSearchController.current
      graphSearchController.current = null
      graphSearchRequest.current += 1
      if (controller && !controller.signal.aborted) {
        try { controller.abort() } catch { /* best effort */ }
      }
      if (controller) {
        setGraphState((current) => current.loading
          ? { loading: false, error: '', cancelled: false }
          : current)
      }
    }
  }, [page, documentTab, tokenPresent])

  useEffect(() => {
    if (page !== 'documents' || !tokenPresent) return undefined
    return () => {
      if (graphReviewOperation.current.active) {
        invalidateDialogOperation(graphReviewOperation.current)
        setGraphReviewSaving(false)
      }
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (!tokenPresent || graphScopeManual.current) return
    const current = graphScope.trim()
    if (current && current !== autoGraphScope.current) return
    const nextScope = selectGraphScope({
      currentScope: '',
      options: graphScopeOptions,
      documentsLoading: documentState.loading,
    })
    if (!nextScope || nextScope === graphScope) {
      if (nextScope) autoGraphScope.current = nextScope
      return
    }
    autoGraphScope.current = nextScope
    updateGraphScope(nextScope)
  }, [documentState.loading, graphScope, graphScopeOptions, tokenPresent])

  const currentNav = navigation.find((item) => item.id === page)
  const visibleNavigation = getVisibleNavigation(identity?.roles ?? [])
  const settingsAccess = resolveSettingsAccess(identity)
  const authView = resolveAuthView({
    authChecking,
    tokenPresent,
    identity,
    verificationError: authVerificationError,
  })
  const activeNavigationLabel = currentNav?.label ?? '系统设置'

  useEffect(() => {
    const titleTarget = globalThis.document
    if (!titleTarget) return
    titleTarget.title = authView === 'workspace'
      ? workspaceDocumentTitle(activeNavigationLabel)
      : workspaceDocumentTitle()
  }, [authView, activeNavigationLabel])

  useEffect(() => {
    if (authView !== 'login' || !loginOpen) return
    loginUsernameInput.current?.focus()
  }, [authView, loginOpen, loginSaving, loginError])

  useEffect(() => {
    if (authView !== 'verification-error') return
    retrySessionVerificationButton.current?.focus()
  }, [authView, authVerificationError])

  useEffect(() => {
    clearLegacyJobStorage()
    clearSessionBrowserData(undefined, sessionStorage)
    let active = true
    const epoch = sessionEpoch.current
    const verify = () => {
      if (!active || sessionEpoch.current !== epoch) return
      const requestId = authVerificationRequest.current + 1
      authVerificationRequest.current = requestId
      setAuthChecking(true)
      setAuthVerificationError('')
      authApi.me().then((result) => {
        if (!active || sessionEpoch.current !== epoch) return
        if (authVerificationRequest.current !== requestId) return
        if (!isVerifiedSessionIdentity(result)) {
          setAuthChecking(false)
          setTokenPresent(false)
          setAuthVerificationError(formatSessionVerificationFailure(null))
          setLoginOpen(false)
          setLoginError('')
          return
        }
        retrySessionVerificationRef.current = () => {}
        setIdentity(normalizeIdentity(result))
        setTokenPresent(true)
        setAuthChecking(false)
        setAuthVerificationError('')
      }).catch((error) => {
        if (!active || sessionEpoch.current !== epoch) return
        if (authVerificationRequest.current !== requestId) return
        setAuthChecking(false)
        if (isSessionCredentialRejection(error)) {
          resetPrivateWorkspaceState()
          retrySessionVerificationRef.current = () => {}
          setTokenPresent(false)
          setLoginOpen(true)
          setLoginError('登录状态已失效，请重新登录')
          setAuthVerificationError('')
        } else {
          setTokenPresent(false)
          setAuthVerificationError(formatSessionVerificationFailure(error))
          setLoginOpen(false)
          setLoginError('')
        }
      })
    }
    retrySessionVerificationRef.current = verify
    verify()
    return () => {
      active = false
      authVerificationRequest.current += 1
      retrySessionVerificationRef.current = () => {}
    }
  }, [])

  // A mid-session 401 ends the same private workspace as an explicit logout,
  // but keeps the login form open with a localized recovery message. The API
  // layer only calls this for the session the failed request started under.
  useEffect(() => registerSessionExpiryHandler(() => {
    clearSessionBrowserData(undefined, sessionStorage)
    resetPrivateWorkspaceState()
    retrySessionVerificationRef.current = () => {}
    setTokenPresent(false)
    setAuthChecking(false)
    setAuthVerificationError('')
    setLoginOpen(true)
    setLoginError('登录状态已失效，请重新登录')
    setLoginSaving(false)
  }), [])

  // The API layer revalidates /me once after a 403 and publishes the complete
  // verified identity here. Menus and capabilities update immediately after a
  // role or scope change; a different account also discards old private state.
  useEffect(() => registerIdentityRefreshHandler((result) => {
    if (!isVerifiedSessionIdentity(result)) return
    const nextIdentity = normalizeIdentity(result)
    if (!nextIdentity) return
    const currentIdentity = identityRef.current
    const currentKey = currentIdentity?.user_id ?? currentIdentity?.subject ?? ''
    const nextKey = nextIdentity.user_id ?? nextIdentity.subject ?? ''
    if (currentIdentity && currentKey !== nextKey) resetPrivateWorkspaceState()
    setIdentity(nextIdentity)
  }), [])

  useEffect(() => {
    if (!tokenPresent || !identity) return undefined
    let active = true
    const epoch = sessionEpoch.current
    // Request order breaks ties when job records have no distinct server time.
    const snapshotSeq = jobSession.beginList()
    jobsApi.list({ limit: 100 }).then((remoteJobs) => {
      if (!isCurrentSessionRequest(active, epoch, sessionEpoch.current)) return
      if (!Array.isArray(remoteJobs)) return
      const metadata = readJobListMetadata(remoteJobs)
      setJobsPage(metadata
        ? {
            total: metadata.total,
            limit: metadata.limit,
            offset: metadata.offset,
            nextOffset: metadata.nextOffset,
            hasMore: metadata.hasMore,
          }
        : { total: null, limit: 100, offset: 0, nextOffset: null, hasMore: false })
      jobSession.applyList(remoteJobs, {
        hasGenerationResult: Boolean(generationResultRef.current),
        snapshotSeq,
      })
    }).catch(() => {
      if (!isCurrentSessionRequest(active, epoch, sessionEpoch.current)) return
      // In-memory tracked jobs still support polling when the recovery endpoint is unavailable.
    })
    return () => { active = false }
  }, [tokenPresent, identityKey])

  const activeJobKey = jobs.filter(isActiveJob).map((job) => job.job_id).join(',')

  useEffect(() => {
    if (!tokenPresent || !activeJobKey) return undefined
    let active = true
    let polling = false
    const epoch = sessionEpoch.current
    const isCurrent = () => isCurrentSessionRequest(active, epoch, sessionEpoch.current)

    async function pollJobs() {
      if (polling || !isCurrent()) return
      polling = true
      try {
        const pending = jobSession.getJobs().filter(isActiveJob)
        await Promise.all(pending.map(async (tracked) => {
          const pollRequest = jobSession.beginPoll(tracked.job_id)
          try {
            const latest = await jobsApi.get(tracked.job_id)
            if (!isCurrent()) return
            jobSession.applyPollResponse(tracked.job_id, latest, pollRequest.seq)
          } catch (error) {
            if (!isCurrent()) return
            jobSession.applyPollError(pollRequest, formatUserFacingError(error))
          }
        }))
      } finally {
        polling = false
      }
    }

    pollJobs()
    const timer = window.setInterval(pollJobs, JOB_POLL_INTERVAL_MS)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [tokenPresent, activeJobKey])

  useEffect(() => {
    if (authView !== 'workspace') return undefined
    const handleHash = () => {
      const { route, params } = workspaceLocationFromHash(window.location.hash)
      if (!isWorkspaceRoute(route)) return
      const nextTab = workspaceDocumentTabFromParams(params, route)
      if (route === pageRef.current && nextTab === documentTabRef.current) return
      const pageChanged = route !== pageRef.current
      pageRef.current = route
      documentTabRef.current = nextTab
      if (pageChanged) pageFocusRequest.current.request(route)
      setPage(route)
      setDocumentTab(nextTab)
    }
    window.addEventListener('hashchange', handleHash)
    window.addEventListener('popstate', handleHash)
    const initialRoute = workspaceRouteFromHash(window.location.hash)
    const initialTab = workspaceDocumentTabFromHash(window.location.hash)
    pageRef.current = initialRoute
    documentTabRef.current = initialTab
    pageFocusRequest.current.request(initialRoute)
    setPage(initialRoute)
    setDocumentTab(initialTab)
    window.history.replaceState(null, '', workspaceRouteHash(
      initialRoute,
      initialRoute === 'documents' ? workspaceDocumentTabParams(initialTab) : null,
    ))
    return () => {
      window.removeEventListener('hashchange', handleHash)
      window.removeEventListener('popstate', handleHash)
    }
  }, [authView])

  useEffect(() => {
    if (authView !== 'workspace') {
      pageFocusRequest.current.clear()
      return
    }
    if (!pageFocusRequest.current.consume(page)) return
    focusWorkspacePage()
  }, [authView, page])

  useEffect(() => {
    if (page !== 'scenarios' || !tokenPresent) return undefined
    return () => {
      if (scenarioSaveOperation.current.active) {
        invalidateDialogOperation(scenarioSaveOperation.current)
        setScenarioSaving(false)
      }
      if (scenarioActionOperation.current.active) {
        invalidateDialogOperation(scenarioActionOperation.current)
        setScenarioAction('')
      }
      if (scenarioReviewOperation.current.active) {
        invalidateDialogOperation(scenarioReviewOperation.current)
        setScenarioReviewSaving(false)
      }
      if (scenarioInstantiateOperation.current.active) {
        invalidateDialogOperation(scenarioInstantiateOperation.current)
        setScenarioInstantiateTarget((current) => current ? { ...current, saving: false } : current)
      }
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'scenarios' || !tokenPresent) return undefined
    let active = true
    setScenarioState({ loading: true, error: '' })
    const timer = window.setTimeout(() => {
      loadScenarios({
        query: scenarioSearch.trim(),
        offset: 0,
        markLoading: false,
        isCancelled: () => !active,
      })
    }, scenarioSearch ? 250 : 0)
    return () => {
      active = false
      window.clearTimeout(timer)
      invalidateRequest(scenarioListRequest.current)
    }
  }, [page, scenarioSearch, tokenPresent])

  useEffect(() => {
    if (page !== 'overview' || !tokenPresent) return undefined
    let active = true
    setOverviewStats({ loading: true, error: '', pendingReviewCount: null })
    const controller = new AbortController()
    samplesApi.counts({}, { signal: controller.signal }).then((counts) => {
      if (active && !controller.signal.aborted) {
        setOverviewStats({
          loading: false,
          error: '',
          pendingReviewCount: countPendingReviewStatusCounts(counts?.by_status),
        })
      }
    }).catch((error) => {
      if (active && !controller.signal.aborted && !isAbortError(error)) {
        setOverviewStats({ loading: false, error: formatUserFacingError(error), pendingReviewCount: null })
      }
    })
    return () => {
      active = false
      controller.abort()
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'overview' || !tokenPresent) return undefined
    reloadDocumentStats()
    return () => { invalidateRequest(documentStatsRequest.current) }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'generation' || !tokenPresent) return undefined
    reloadGenerationTemplates()
    return () => {
      generationTemplateRequest.current += 1
      const controller = generationTemplateController.current
      generationTemplateController.current = null
      if (controller && !controller.signal.aborted) {
        try { controller.abort() } catch { /* best effort */ }
      }
      if (generationOperation.current.active) {
        invalidateDialogOperation(generationOperation.current)
        setGenerationSaving(false)
      }
      if (generationTemplateSaveOperation.current.active) {
        invalidateDialogOperation(generationTemplateSaveOperation.current)
        setGenerationTemplateSaving(false)
      }
      if (generationTemplateActionOperation.current.active) {
        invalidateDialogOperation(generationTemplateActionOperation.current)
        setGenerationTemplateAction('')
      }
      if (generationTemplateReviewOperation.current.active) {
        invalidateDialogOperation(generationTemplateReviewOperation.current)
        setGenerationTemplateSaving(false)
      }
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'generation' || !tokenPresent) return undefined
    void refreshGenerationTasks()
    return () => {
      invalidateRequest(generationTasksRequest.current)
      invalidateRequest(generationTaskDetailRequest.current)
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'review' || !tokenPresent) return undefined
    // A filter, search or page switch starts a new window. Stop unsent batch
    // writes, but keep the run owner until its in-flight write settles so the
    // sent outcome and remaining count can still be reported.
    if (batchReviewRun.current) batchReviewRun.current.cancelled = true
    setBatchReviewSelection(new Map())
    reviewWindowRef.current = { key: '', ready: false }
    setReviewWindow({ key: '', ready: false })
    // A filter or search switch starts a new window; an old next offset must
    // not be appended to the new query while its first page is in flight.
    setSamplePage({ offset: 0, nextOffset: null, total: null })
    const timer = window.setTimeout(() => {
      loadSamplePage({ append: false })
    }, sampleSearch.trim() ? 250 : 0)
    return () => {
      window.clearTimeout(timer)
      invalidateRequest(sampleListRequest.current)
      // Leaving the page is a navigation in the same session: stop unsent
      // writes, but let the in-flight one settle and report its outcome.
      if (batchReviewRun.current) batchReviewRun.current.cancelled = true
      reviewWindowRef.current = { key: '', ready: false }
    }
  }, [page, sampleFilter, sampleSearch, tokenPresent])

  function currentReviewWindowKey() {
    return pageRequestKey({ filter: sampleFilter, search: sampleSearch.trim(), offset: 0 })
  }

  // Synchronous gate for checkbox and submit handlers. React state can lag a
  // debounce or an in-flight read by a render, so handlers consult this ref
  // instead of the last rendered list.
  function batchReviewWindowAcceptsInput() {
    const window = reviewWindowRef.current
    return Boolean(
      pageRef.current === 'review'
      && window.ready
      && window.key === currentReviewWindowKey()
    )
  }

  function invalidateReviewWindow() {
    reviewWindowRef.current = { key: '', ready: false }
    setReviewWindow({ key: '', ready: false })
  }

  async function loadSamplePage({ append = false, refreshCount = null } = {}) {
    // Pagination is fenced while a batch owns the queue window: its targets
    // and tokens were captured from the page the reviewer selected.
    if (append && batchReviewRun.current) return null
    const epoch = sessionEpoch.current
    const status = sampleFilter
    const search = sampleSearch.trim()
    const searchError = textLimitError(search, { label: '搜索词', max: SAMPLE_SEARCH_MAX_LENGTH })
    if (searchError) {
      setSampleState({ loading: false, error: searchError })
      return null
    }
    const offset = append ? (samplePage.nextOffset ?? 0) : 0
    const key = pageRequestKey({ filter: status, search, offset })
    const windowKey = pageRequestKey({ filter: status, search, offset: 0 })
    const controller = new AbortController()
    const request = beginRequest(sampleListRequest.current, { sessionEpoch: epoch, key, controller })
    if (!request) return null
    const isCurrent = () => isCurrentRequest(
      sampleListRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    reviewWindowRef.current = { key: windowKey, ready: false }
    setSampleState({ loading: true, error: '' })
    try {
      const result = await samplesApi.page({
        status,
        search,
        limit: refreshCount ?? DEFAULT_PAGE_SIZE,
        offset,
      }, { signal: controller.signal })
      if (!isCurrent()) return null
      const items = normalizeSampleList(result?.items)
      // Offset pages can overlap; upsert by id so a row is rendered once with
      // the newest payload instead of appearing twice.
      const merged = upsertSampleRows(append ? reviewSamples : [], items)
      // Tokens belong to the rows this page actually rendered. A selection
      // survives a reload only while the row stays visible with the same
      // content revision, so changed content is always re-confirmed.
      const mergedTokens = mergeReviewTokens(
        reviewTokens,
        result?.review_tokens,
        { append },
      )
      setReviewTokens(mergedTokens)
      setBatchReviewSelection((selection) => pruneBatchReviewSelection(selection, merged, mergedTokens))
      setReviewSamples(merged)
      setSamplePage({
        offset,
        nextOffset: typeof result?.next_offset === 'number' ? result.next_offset : null,
        total: typeof result?.total === 'number' ? result.total : null,
      })
      setSelectedSampleId((current) => preserveReviewSampleSelection(merged, current))
      reviewWindowRef.current = { key: windowKey, ready: true }
      setReviewWindow({ key: windowKey, ready: true })
      setSampleState({ loading: false, error: '' })
      return result
    } catch (error) {
      if (isCurrent()) {
        reviewWindowRef.current = { key: windowKey, ready: false }
        setReviewWindow({ key: windowKey, ready: false })
        setSampleState({ loading: false, error: formatUserFacingError(error, { prefix: '读取样本失败' }) })
      }
      return null
    }
  }

  const visibleReviewSamples = reviewSamples
  // Render-side mirror of the synchronous gate. Rows from an older filter or
  // a failed page read are never offered for checkbox selection.
  const batchReviewWindowReady = Boolean(
    page === 'review'
    && tokenPresent
    && !sampleState.loading
    && !sampleState.error
    && reviewWindow.ready
    && reviewWindow.key === pageRequestKey({ filter: sampleFilter, search: sampleSearch.trim(), offset: 0 })
  )

  useEffect(() => {
    if (page !== 'review' || sampleState.loading) return
    setSelectedSampleId((current) => preserveReviewSampleSelection(visibleReviewSamples, current))
  }, [page, sampleState.loading, visibleReviewSamples])

  useEffect(() => {
    const requestId = sampleDetailRequest.current + 1
    sampleDetailRequest.current = requestId
    sampleScoreRequest.current += 1
    const previousScoreController = sampleScoreController.current
    sampleScoreController.current = null
    if (previousScoreController && !previousScoreController.signal.aborted) {
      try { previousScoreController.abort() } catch { /* best effort */ }
    }
    sampleScoreIdempotency.current = { signature: '', key: '' }
    invalidateDialogOperation(sampleScoreOperation.current)
    invalidateDialogOperation(sampleReviewOperation.current)
    setScoreCancelled(false)
    setSelectedSample(null)
    setPreferenceSelection(createEmptyPreferenceSelection())
    setReviewReason('')
    setScoreSaving(false)
    setReviewSaving(false)
    setScoreError('')
    setReviewError('')
    if (page !== 'review' || !tokenPresent || !selectedSampleId) {
      setSampleDetailState({ loading: false, error: '' })
      return undefined
    }
    let active = true
    const controller = new AbortController()
    setSampleDetailState({ loading: true, error: '' })
    samplesApi.get(selectedSampleId, { signal: controller.signal }).then((result) => {
      if (!active || sampleDetailRequest.current !== requestId) return
      const sample = normalizeSample(result)
      const sampleThink = sample.metadata?.include_think === false ? '' : sample.think ?? ''
      setSelectedSample(sample)
      setCandidateInputs(sample.completions.length
        ? sample.completions.map(({ completion_id, answer, think }) => ({ completion_id, answer, think: think ?? '' }))
        : [
          { completion_id: 'candidate-a', answer: sample.answer ?? '', think: sampleThink },
          { completion_id: 'candidate-b', answer: '', think: '' },
        ])
      setPreferenceSelection(createEmptyPreferenceSelection())
      setSampleDetailState({ loading: false, error: '' })
    }).catch((error) => {
      if (!active || sampleDetailRequest.current !== requestId) return
      if (isAbortError(error)) return
      setSelectedSample(null)
      setSampleDetailState({ loading: false, error: formatUserFacingError(error, { prefix: '读取样本详情失败' }) })
    })
    return () => {
      active = false
      controller.abort()
      sampleDetailRequest.current += 1
      sampleScoreRequest.current += 1
      invalidateDialogOperation(sampleScoreOperation.current)
      invalidateDialogOperation(sampleReviewOperation.current)
      const scoreController = sampleScoreController.current
      sampleScoreController.current = null
      if (scoreController && !scoreController.signal.aborted) {
        try { scoreController.abort() } catch { /* best effort */ }
      }
    }
  }, [page, selectedSampleId, sampleDetailReload, tokenPresent])

  useEffect(() => {
    if (page !== 'exports' || !tokenPresent) return undefined
    let active = true
    exportPreviewRequest.current += 1
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '', cancelled: false })
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '', cancelled: false })
    setExportOptions(emptyExportOptions())
    setExportOptionsState({ loading: true, error: '' })
    const optionsController = new AbortController()
    datasetsApi.exportOptions({
      limit: EXPORT_OPTION_LIMIT,
      signal: optionsController.signal,
    }).then((result) => {
      if (active && !optionsController.signal.aborted) {
        setExportOptions(normalizeExportFilterOptions(result))
        setExportOptionsState({ loading: false, error: '' })
      }
    }).catch((error) => {
      if (active && !optionsController.signal.aborted && !isAbortError(error)) {
        setExportOptionsState({
          loading: false,
          error: formatUserFacingError(error, { prefix: '读取导出筛选聚合失败' }),
        })
      }
    })
    return () => {
      active = false
      optionsController.abort()
      invalidateRequest(sampleListRequest.current)
      exportPreviewRequest.current += 1
      const previewController = exportPreviewController.current
      exportPreviewController.current = null
      if (previewController && !previewController.signal.aborted) {
        try { previewController.abort() } catch { /* best effort */ }
      }
      const exportRequestController = exportController.current
      exportController.current = null
      if (exportRequestController && !exportRequestController.signal.aborted) {
        try { exportRequestController.abort() } catch { /* best effort */ }
      }
      if (exportOperation.current.active) {
        invalidateDialogOperation(exportOperation.current)
        setExportState({ loading: false, error: '', fileName: '', schemaVersion: '', cancelled: false })
      }
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'exports' || !tokenPresent) return undefined
    let active = true
    reloadExportHistory({ isCancelled: () => !active })
    return () => {
      active = false
      invalidateRequest(exportHistoryRequest.current)
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'documents' || !tokenPresent) return undefined
    // A corpus or search switch restarts at the first page.
    setDocumentPage({ offset: 0, hasMore: false, total: null })
    const timer = window.setTimeout(() => {
      reloadDocuments(0)
    }, documentSearch.trim() ? 250 : 0)
    return () => {
      window.clearTimeout(timer)
      invalidateRequest(documentListRequest.current)
    }
  }, [page, documentCorpus, documentSearch, tokenPresent])

  useEffect(() => {
    if (page !== 'overview' || !tokenPresent) return undefined
    // Only the bounded recent-document window is loaded; totals come from
    // the server document stats aggregation.
    reloadOverviewDocuments()
    return () => { invalidateRequest(documentAllRequest.current) }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'settings' || !tokenPresent) return undefined
    return () => {
      if (userSaveOperation.current.active || userToggleOperation.current.active) {
        invalidateDialogOperation(userSaveOperation.current)
        invalidateDialogOperation(userToggleOperation.current)
        setUserSaving(false)
      }
      if (systemSettingsOperation.current.active) {
        invalidateDialogOperation(systemSettingsOperation.current)
        setSystemSettingsSaving(false)
      }
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (!shouldLoadSettingsUsers({ page, tokenPresent, identity })) {
      invalidateRequest(usersRequest.current)
      setUsers([])
      setUsersPage({ offset: 0, total: null, nextOffset: null, hasMore: false })
      return undefined
    }
    let active = true
    const epoch = sessionEpoch.current
    const key = 'users'
    const controller = new AbortController()
    const request = beginRequest(usersRequest.current, { sessionEpoch: epoch, key, controller })
    const isCurrent = () => active && !controller.signal.aborted && isCurrentRequest(
      usersRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setUsersState({ loading: true, error: '' })
    usersApi.list({ limit: USERS_PAGE_SIZE, offset: 0, signal: controller.signal }).then((result) => {
      if (isCurrent()) {
        const metadata = readListMetadata(result)
        setUsers(normalizeUserList(result))
        setUsersPage({
          offset: 0,
          total: metadata?.total ?? null,
          nextOffset: metadata?.nextOffset ?? null,
          hasMore: metadata?.hasMore ?? false,
        })
        setUsersState({ loading: false, error: '' })
      }
    }).catch((error) => {
      if (isCurrent() && !isAbortError(error)) {
        setUsersState({ loading: false, error: formatUserFacingError(error) })
      }
    })
    return () => {
      active = false
      controller.abort()
      invalidateRequest(usersRequest.current)
    }
  }, [page, tokenPresent, identity])

  useEffect(() => {
    if (!shouldLoadSettingsUsers({ page, tokenPresent, identity })) {
      invalidateRequest(systemSettingsRequest.current)
      setSystemSettings(null)
      setSystemSettingsState({ loading: false, error: '' })
      return undefined
    }
    let active = true
    const epoch = sessionEpoch.current
    const key = 'system-settings'
    const controller = new AbortController()
    const request = beginRequest(systemSettingsRequest.current, { sessionEpoch: epoch, key, controller })
    const isCurrent = () => active && !controller.signal.aborted && isCurrentRequest(
      systemSettingsRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setSystemSettingsError('')
    setSystemSettingsSuccess('')
    setSystemSettingsState({ loading: true, error: '' })
    systemSettingsApi.get({ signal: controller.signal }).then((result) => {
      if (isCurrent()) {
        setSystemSettings(normalizeSystemSettings(result))
        setSystemSettingsState({ loading: false, error: '' })
      }
    }).catch((error) => {
      if (isCurrent() && !isAbortError(error)) {
        setSystemSettingsState({ loading: false, error: formatUserFacingError(error) })
      }
    })
    return () => {
      active = false
      controller.abort()
      invalidateRequest(systemSettingsRequest.current)
    }
  }, [page, tokenPresent, identity])

  useEffect(() => {
    if (!shouldLoadAccountSessions({ page, tokenPresent })) {
      invalidateRequest(sessionsRequest.current)
      setSessions([])
      setSessionsState({ loading: false, error: '' })
      return undefined
    }
    reloadSessions()
    // Leaving the page or the session invalidates an in-flight read so its
    // late result cannot repopulate the next account's view.
    return () => { invalidateRequest(sessionsRequest.current) }
  }, [page, tokenPresent])

  function notify(variant, text) {
    toastSequence.current += 1
    setToast({ id: toastSequence.current, variant, text })
  }

  function dismissToast(id) {
    setToast((current) => dismissWorkspaceToast(current, id))
  }

  useEffect(() => {
    if (!toast) return undefined
    const autoDismissMs = workspaceToastAutoDismissMs(toast)
    if (autoDismissMs === null) return undefined
    const id = toast.id
    const timer = window.setTimeout(() => {
      setToast((current) => dismissWorkspaceToast(current, id))
    }, autoDismissMs)
    return () => window.clearTimeout(timer)
  }, [toast])

  function navigate(route) {
    const navigated = navigateWorkspaceRoute({
      history: window.history,
      currentRoute: pageRef.current,
      nextRoute: route,
      isRouteValid: isWorkspaceRoute,
    })
    if (!navigated) return
    pageRef.current = route
    pageFocusRequest.current.request(route)
    setPage(route)
    // A pushed route hash never carries a tab, so the visible tab must follow
    // the URL instead of keeping a stale selection from the previous page.
    const nextTab = route === 'documents' ? DEFAULT_WORKSPACE_DOCUMENT_TAB : documentTabRef.current
    if (nextTab !== documentTabRef.current) {
      documentTabRef.current = nextTab
      setDocumentTab(nextTab)
    }
  }

  function changeDocumentTab(tab) {
    if (!WORKSPACE_DOCUMENT_TABS.includes(tab) || tab === documentTabRef.current) return
    if (pageRef.current !== 'documents') return
    pushWorkspaceLocation({
      history: window.history,
      hash: workspaceDocumentTabHash(tab),
      currentHash: window.location.hash,
    })
    documentTabRef.current = tab
    setDocumentTab(tab)
  }

  function reloadDocuments(offset = documentPage.offset) {
    const corpus = documentCorpus.trim()
    const search = documentSearch.trim()
    const limitError = textLimitError(corpus, { label: '语料范围', max: GRAPH_SCOPE_MAX_LENGTH })
      || textLimitError(search, { label: '搜索词', max: DOCUMENT_SEARCH_MAX_LENGTH })
    if (limitError) {
      setDocumentState({ loading: false, error: limitError })
      return
    }
    const key = pageRequestKey({ filter: corpus, search, offset })
    const controller = new AbortController()
    const request = beginRequest(documentListRequest.current, {
      sessionEpoch: sessionEpoch.current,
      key,
      controller,
    })
    if (!request) return
    const isCurrent = () => isCurrentRequest(
      documentListRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setDocumentState({ loading: true, error: '' })
    documentsApi.list(corpus, {
      search,
      limit: probePageSize(DEFAULT_PAGE_SIZE),
      offset,
    }, { signal: controller.signal }).then((result) => {
      if (!isCurrent()) return
      const metadata = readListMetadata(result)
      const { items, hasMore } = splitProbedPage(normalizeRecordList(result), DEFAULT_PAGE_SIZE)
      setDocumentPageItems(items)
      setDocumentPage({ offset, hasMore, total: metadata?.total ?? null })
      setDocumentState({ loading: false, error: '' })
    }).catch((error) => {
      if (isCurrent()) {
        setDocumentState({ loading: false, error: formatUserFacingError(error, { prefix: '文档服务不可用' }) })
      }
    })
  }

  function reloadOverviewDocuments() {
    const key = 'overview-documents'
    const controller = new AbortController()
    const request = beginRequest(documentAllRequest.current, {
      sessionEpoch: sessionEpoch.current,
      key,
      controller,
    })
    if (!request) return
    const isCurrent = () => isCurrentRequest(
      documentAllRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setDocumentState({ loading: true, error: '' })
    documentsApi.list('', {
      limit: OVERVIEW_DOCUMENT_WINDOW_SIZE,
    }, { signal: controller.signal }).then((result) => {
      if (!isCurrent()) return
      setDocuments(normalizeRecordList(result))
      setDocumentState({ loading: false, error: '' })
    }).catch((error) => {
      if (isCurrent()) {
        setDocumentState({ loading: false, error: formatUserFacingError(error, { prefix: '文档服务不可用' }) })
      }
    })
  }

  function reloadDocumentStats() {
    const epoch = sessionEpoch.current
    const key = 'overview-document-stats'
    const controller = new AbortController()
    const request = beginRequest(documentStatsRequest.current, { sessionEpoch: epoch, key, controller })
    if (!request) return
    const isCurrent = () => !controller.signal.aborted && isCurrentRequest(
      documentStatsRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setDocumentStatsState((current) => ({ loading: true, error: '', stats: current.stats }))
    documentsApi.stats({ signal: controller.signal }).then((stats) => {
      if (!isCurrent()) return
      setDocumentStatsState({ loading: false, error: '', stats })
    }).catch((error) => {
      if (isCurrent() && !isAbortError(error)) {
        setDocumentStatsState({ loading: false, error: error.message, stats: null })
      }
    })
  }

  function refreshDocumentsForCurrentView() {
    if (pageRef.current === 'documents') {
      reloadDocuments()
    } else if (pageRef.current === 'overview') {
      reloadOverviewDocuments()
      reloadDocumentStats()
    } else if (pageRef.current === 'exports') {
      reloadExportOptions()
    }
  }

  function reloadUsers() {
    const requested = typeof arguments[0] === 'number' ? arguments[0] : undefined
    const offset = Number.isInteger(requested) && requested >= 0
      ? requested
      : usersPage.offset
    if (resolveSettingsAccess(identity) !== 'granted') {
      invalidateRequest(usersRequest.current)
      setUsers([])
      setUsersPage({ offset: 0, total: null, nextOffset: null, hasMore: false })
      return
    }
    const epoch = sessionEpoch.current
    const key = pageRequestKey({ offset })
    const controller = new AbortController()
    const request = beginRequest(usersRequest.current, { sessionEpoch: epoch, key, controller })
    const isCurrent = () => !controller.signal.aborted && isCurrentRequest(
      usersRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setUsersState({ loading: true, error: '' })
    usersApi.list({ limit: USERS_PAGE_SIZE, offset, signal: controller.signal }).then((result) => {
      if (!isCurrent()) return
      const metadata = readListMetadata(result)
      setUsers(normalizeUserList(result))
      setUsersPage({
        offset,
        total: metadata?.total ?? null,
        nextOffset: metadata?.nextOffset ?? null,
        hasMore: metadata?.hasMore ?? false,
      })
      setUsersState({ loading: false, error: '' })
    }).catch((error) => {
      if (isCurrent() && !isAbortError(error)) {
        setUsersState({ loading: false, error: formatUserFacingError(error) })
      }
    })
  }

  function reloadSystemSettings() {
    if (resolveSettingsAccess(identity) !== 'granted') {
      invalidateRequest(systemSettingsRequest.current)
      setSystemSettings(null)
      return
    }
    const epoch = sessionEpoch.current
    const key = 'system-settings'
    const controller = new AbortController()
    const request = beginRequest(systemSettingsRequest.current, { sessionEpoch: epoch, key, controller })
    const isCurrent = () => !controller.signal.aborted && isCurrentRequest(
      systemSettingsRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setSystemSettingsError('')
    setSystemSettingsSuccess('')
    setSystemSettingsState({ loading: true, error: '' })
    systemSettingsApi.get({ signal: controller.signal }).then((result) => {
      if (!isCurrent()) return
      setSystemSettings(normalizeSystemSettings(result))
      setSystemSettingsState({ loading: false, error: '' })
    }).catch((error) => {
      if (isCurrent() && !isAbortError(error)) {
        setSystemSettingsState({ loading: false, error: formatUserFacingError(error) })
      }
    })
  }

  async function saveScenarioReviewSeparation(enabled) {
    if (resolveSettingsAccess(identity) !== 'granted') {
      setSystemSettingsError('当前账号无权修改系统设置。')
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(systemSettingsOperation.current, epoch)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      systemSettingsOperation.current,
      operation,
      sessionEpoch.current,
    )
    setSystemSettingsSaving(true)
    setSystemSettingsError('')
    setSystemSettingsSuccess('')
    try {
      const result = await systemSettingsApi.update({ scenario_review_separation: enabled })
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentOperation()) return
      setSystemSettings(normalizeSystemSettings(result))
      setSystemSettingsSuccess(
        enabled
          ? '已开启四眼原则：提交者不能再审核自己的场景模板版本。'
          : '已关闭四眼原则：同一账号可以提交并审核自己的场景模板版本。'
      )
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentOperation()) return
      setSystemSettingsError(formatUserFacingError(error, { prefix: '保存四眼原则设置失败' }))
    } finally {
      if (settleDialogOperation(systemSettingsOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setSystemSettingsSaving(false)
      }
    }
  }

  function reloadSessions() {
    if (!shouldLoadAccountSessions({ page: pageRef.current, tokenPresent })) {
      invalidateRequest(sessionsRequest.current)
      setSessions([])
      setSessionsState({ loading: false, error: '' })
      return
    }
    const controller = new AbortController()
    const request = beginRequest(sessionsRequest.current, {
      sessionEpoch: sessionEpoch.current,
      key: pageRef.current,
      controller,
    })
    // Compare against the live page as well: a read that started on the
    // account page may not settle after navigation (or in another session).
    const isCurrentRead = () => !controller.signal.aborted && isCurrentRequest(sessionsRequest.current, request, {
      sessionEpoch: sessionEpoch.current,
      key: pageRef.current,
    })
    setSessionsState({ loading: true, error: '' })
    accountApi.listSessions({ signal: controller.signal }).then((result) => {
      if (!isCurrentRead()) return
      setSessions(normalizeSessionList(result))
      setSessionsState({ loading: false, error: '' })
    }).catch((error) => {
      if (!isCurrentRead()) return
      setSessionsState({ loading: false, error: formatUserFacingError(error) })
    })
  }

  async function revokeOwnSession(session) {
    const sessionId = session?.session_id
    if (!sessionId) return
    // Ownership is claimed synchronously, so a second click before React
    // re-renders cannot start a duplicate request for the same session.
    const operation = beginDialogOperation(sessionActionOperation.current, sessionEpoch.current)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      sessionActionOperation.current,
      operation,
      sessionEpoch.current,
    )
    setSessionAction(sessionId)
    try {
      await accountApi.revokeSession(sessionId)
      if (!isCurrentOperation()) return
      if (session.current) {
        logout()
        return
      }
      reloadSessions()
    } catch (error) {
      if (isCurrentOperation()) notify('danger', formatUserFacingError(error, { prefix: '撤销会话失败' }))
    } finally {
      if (settleDialogOperation(sessionActionOperation.current, operation, sessionEpoch.current)) {
        setSessionAction('')
      }
    }
  }

  async function revokeOtherSessions() {
    const operation = beginDialogOperation(sessionActionOperation.current, sessionEpoch.current)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      sessionActionOperation.current,
      operation,
      sessionEpoch.current,
    )
    setSessionAction('others')
    try {
      await accountApi.revokeOtherSessions()
      if (!isCurrentOperation()) return
      reloadSessions()
    } catch (error) {
      if (isCurrentOperation()) notify('danger', formatUserFacingError(error, { prefix: '撤销其他会话失败' }))
    } finally {
      if (settleDialogOperation(sessionActionOperation.current, operation, sessionEpoch.current)) {
        setSessionAction('')
      }
    }
  }

  async function changeOwnPassword(event) {
    event.preventDefault()
    const form = event.currentTarget
    const formData = new FormData(form)
    const currentPassword = String(formData.get('current_password') ?? '')
    const newPassword = String(formData.get('new_password') ?? '')
    const confirmPassword = String(formData.get('confirm_password') ?? '')
    if (newPassword !== confirmPassword) {
      setPasswordState({ saving: false, error: '两次输入的新密码不一致。', success: '' })
      return
    }
    const limitError = textLimitError(currentPassword, { label: '当前密码', min: 1, max: PASSWORD_MAX_LENGTH })
      || textLimitError(newPassword, { label: '新密码', min: PASSWORD_MIN_LENGTH, max: PASSWORD_MAX_LENGTH })
      || textLimitError(confirmPassword, { label: '确认新密码', min: 1, max: PASSWORD_MAX_LENGTH })
    if (limitError) {
      setPasswordState({ saving: false, error: limitError, success: '' })
      return
    }
    const operation = beginDialogOperation(passwordOperation.current, sessionEpoch.current)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      passwordOperation.current,
      operation,
      sessionEpoch.current,
    )
    setPasswordState({ saving: true, error: '', success: '' })
    try {
      await accountApi.changePassword(currentPassword, newPassword)
      // A late settle from the previous account must not reset the form or
      // post its success/error into the account that is signed in now.
      if (!isCurrentOperation()) return
      form.reset()
      setPasswordState({ saving: false, error: '', success: '密码已更新，其他会话已撤销。' })
      reloadSessions()
    } catch (error) {
      if (isCurrentOperation()) setPasswordState({ saving: false, error: formatUserFacingError(error, { prefix: '修改密码失败' }), success: '' })
    } finally {
      settleDialogOperation(passwordOperation.current, operation, sessionEpoch.current)
    }
  }

  async function reloadGenerationTemplates() {
    const controller = new AbortController()
    const previousController = generationTemplateController.current
    if (previousController && !previousController.signal.aborted) {
      try { previousController.abort() } catch { /* best effort */ }
    }
    generationTemplateController.current = controller
    const requestId = ++generationTemplateRequest.current
    setTemplateState({ loading: true, error: '', total: null, truncated: false })
    setGenerationTemplateRegistryState({ loading: true, error: '', total: null, truncated: false })
    const [scenarioResult, generationTemplateResult] = await Promise.allSettled([
      scenariosApi.list('', 'published', {
        limit: TEMPLATE_LIBRARY_LIMIT,
        signal: controller.signal,
      }),
      generationTemplatesApi.list({ limit: TEMPLATE_LIBRARY_LIMIT }, { signal: controller.signal }),
    ])
    if (generationTemplateRequest.current !== requestId) return
    if (scenarioResult.status === 'fulfilled') {
      const rawItems = Array.isArray(scenarioResult.value?.items) ? scenarioResult.value.items : []
      const items = rawItems.slice(0, TEMPLATE_LIBRARY_LIMIT)
      const total = Number.isInteger(scenarioResult.value?.total) && scenarioResult.value.total >= items.length
        ? scenarioResult.value.total
        : items.length
      setPublishedTemplates(items)
      setGenerationTemplateKey((current) => items.some((item) => `${item.template_id}:${item.version}` === current)
        ? current
        : items[0] ? `${items[0].template_id}:${items[0].version}` : '')
      setTemplateState({ loading: false, error: '', total, truncated: total > items.length })
    } else {
      const error = scenarioResult.reason
      setTemplateState({
        loading: false,
        error: formatUserFacingError(error, { prefix: '读取已发布场景失败' }),
        total: null,
        truncated: false,
      })
    }
    if (generationTemplateResult.status === 'fulfilled') {
      const rawItems = Array.isArray(generationTemplateResult.value?.items)
        ? generationTemplateResult.value.items
        : []
      const items = rawItems.slice(0, TEMPLATE_LIBRARY_LIMIT)
      const total = Number.isInteger(generationTemplateResult.value?.total) && generationTemplateResult.value.total >= items.length
        ? generationTemplateResult.value.total
        : items.length
      setGenerationTemplates(items)
      const published = selectPublishedGenerationTemplates(items)
      const availableKeys = (kind) => new Set(
        published.filter((item) => item.template_kind === kind).map(generationTemplateKeyOf),
      )
      const thinkKeys = availableKeys('think')
      const answerKeys = availableKeys('answer')
      setGenerationThinkTemplateKey((current) => (thinkKeys.has(current) ? current : 'custom'))
      setGenerationAnswerTemplateKey((current) => (answerKeys.has(current) ? current : 'custom'))
      setGenerationTemplateRegistryState({
        loading: false,
        error: '',
        total,
        truncated: total > items.length,
      })
    } else {
      const error = generationTemplateResult.reason
      setGenerationTemplateRegistryState({
        loading: false,
        error: formatUserFacingError(error, { prefix: '读取生成模板失败' }),
        total: null,
        truncated: false,
      })
    }
  }

  function openGenerationTemplateCreate() {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).generationTemplateWrite) {
      setGenerationTemplateError('当前账号无生成模板管理权限。')
      return
    }
    invalidateDialogOperation(generationTemplateSaveOperation.current)
    invalidateDialogOperation(generationTemplateReviewOperation.current)
    setGenerationTemplateSaving(false)
    setGenerationTemplateForm(emptyGenerationTemplateForm())
    setGenerationTemplateReviewNote('')
    setGenerationTemplateError('')
    setGenerationTemplateNotice('')
    setGenerationTemplateDialog({ mode: 'create' })
  }

  function openGenerationTemplateVersion(template) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).generationTemplateWrite) {
      setGenerationTemplateError('当前账号无生成模板管理权限。')
      return
    }
    invalidateDialogOperation(generationTemplateSaveOperation.current)
    invalidateDialogOperation(generationTemplateReviewOperation.current)
    setGenerationTemplateSaving(false)
    setGenerationTemplateForm(generationTemplateFormFromVersion(template))
    setGenerationTemplateReviewNote('')
    setGenerationTemplateError('')
    setGenerationTemplateNotice('')
    setGenerationTemplateDialog({ mode: 'version', template })
  }

  function openGenerationTemplateReview(template) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).generationTemplateReview) {
      setGenerationTemplateError('当前账号无生成模板审核权限。')
      return
    }
    invalidateDialogOperation(generationTemplateSaveOperation.current)
    invalidateDialogOperation(generationTemplateReviewOperation.current)
    setGenerationTemplateSaving(false)
    setGenerationTemplateForm(emptyGenerationTemplateForm())
    setGenerationTemplateReviewNote('')
    setGenerationTemplateError('')
    setGenerationTemplateNotice('')
    setGenerationTemplateDialog({ mode: 'review', template })
  }

  function closeGenerationTemplateDialog() {
    if (generationTemplateSaving) return
    invalidateDialogOperation(generationTemplateSaveOperation.current)
    invalidateDialogOperation(generationTemplateReviewOperation.current)
    setGenerationTemplateDialog(null)
    setGenerationTemplateError('')
  }

  function updateGenerationTemplateForm(field, value) {
    setGenerationTemplateForm((current) => ({ ...current, [field]: value }))
  }

  async function saveGenerationTemplate(event) {
    event.preventDefault()
    if (!getWorkspaceCapabilities(identity?.roles ?? []).generationTemplateWrite) {
      setGenerationTemplateError('当前账号无生成模板管理权限。')
      return
    }
    const validation = validateGenerationTemplateForm(generationTemplateForm)
    if (!validation.valid) {
      setGenerationTemplateError(validation.error)
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(generationTemplateSaveOperation.current, epoch)
    if (!operation) return
    const isCurrentSave = () => isCurrentDialogOperation(
      generationTemplateSaveOperation.current,
      operation,
      sessionEpoch.current,
    )
    setGenerationTemplateSaving(true)
    setGenerationTemplateError('')
    setGenerationTemplateNotice('')
    try {
      if (generationTemplateDialog?.mode === 'version' && generationTemplateDialog.template) {
        await generationTemplatesApi.createVersion(
          generationTemplateDialog.template.template_id,
          validation.value,
          generationTemplateDialog.template.version,
        )
        if (sessionEpoch.current !== epoch) return
        if (!isCurrentSave()) return
        setGenerationTemplateNotice('已创建新的草稿版本；提交审核并发布启用后才会出现在生成任务选项中。')
      } else {
        await generationTemplatesApi.create(validation.value)
        if (sessionEpoch.current !== epoch) return
        if (!isCurrentSave()) return
        setGenerationTemplateNotice('已创建草稿模板；提交审核并发布启用后才会出现在生成任务选项中。')
      }
      setGenerationTemplateDialog(null)
      await reloadGenerationTemplates()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentSave()) return
      setGenerationTemplateError(formatUserFacingError(error, { prefix: '生成模板操作失败' }))
    } finally {
      if (settleDialogOperation(generationTemplateSaveOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setGenerationTemplateSaving(false)
      }
    }
  }

  async function mutateGenerationTemplate(template, action) {
    const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
    if (['submit', 'publish', 'disable', 'enable'].includes(action) && !capabilities.generationTemplateWrite) {
      setGenerationTemplateError('当前账号无生成模板管理权限。')
      return
    }
    if (action === 'disable' && !window.confirm(
      `停用「${template.name}」v${template.version} 后，新生成任务将不能选择该版本；已有任务与样本的固定快照不受影响。`,
    )) return
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(generationTemplateActionOperation.current, epoch)
    if (!operation) return
    const isCurrentAction = () => isCurrentDialogOperation(
      generationTemplateActionOperation.current,
      operation,
      sessionEpoch.current,
    )
    const key = `${generationTemplateKeyOf(template)}:${action}`
    setGenerationTemplateAction(key)
    setGenerationTemplateError('')
    setGenerationTemplateNotice('')
    try {
      if (action === 'submit') {
        await generationTemplatesApi.submitForReview(template.template_id, template.version)
      } else if (action === 'publish') {
        await generationTemplatesApi.publish(template.template_id, template.version)
      } else if (action === 'disable') {
        await generationTemplatesApi.disable(template.template_id, template.version)
      } else if (action === 'enable') {
        await generationTemplatesApi.enable(template.template_id, template.version)
      } else {
        throw new Error('不支持的模板操作。')
      }
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      const notice = {
        submit: '已提交审核。',
        publish: '已发布并启用该模板版本。',
        disable: '已停用该模板版本；已有任务和样本快照保持不变。',
        enable: '已重新启用该模板版本。',
      }[action]
      setGenerationTemplateNotice(notice)
      await reloadGenerationTemplates()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      setGenerationTemplateError(formatUserFacingError(error, { prefix: '生成模板操作失败' }))
    } finally {
      if (settleDialogOperation(generationTemplateActionOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setGenerationTemplateAction('')
      }
    }
  }

  async function decideGenerationTemplateReview(approved) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).generationTemplateReview) {
      setGenerationTemplateError('当前账号无生成模板审核权限。')
      return
    }
    const template = generationTemplateDialog?.template
    if (!template || generationTemplateDialog?.mode !== 'review') return
    const note = generationTemplateReviewNote.trim()
    if (!approved && !note) {
      setGenerationTemplateError('拒绝模板时必须填写审核意见。')
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(generationTemplateReviewOperation.current, epoch)
    if (!operation) return
    const isCurrentReview = () => isCurrentDialogOperation(
      generationTemplateReviewOperation.current,
      operation,
      sessionEpoch.current,
    )
    setGenerationTemplateSaving(true)
    setGenerationTemplateError('')
    setGenerationTemplateNotice('')
    try {
      await generationTemplatesApi.review(template.template_id, template.version, { approved, note })
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentReview()) return
      setGenerationTemplateDialog(null)
      setGenerationTemplateNotice(approved ? '审核通过；由数据管理员发布启用后可用于新任务。' : '已拒绝该模板版本并记录审核意见。')
      await reloadGenerationTemplates()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentReview()) return
      setGenerationTemplateError(formatUserFacingError(error, { prefix: '生成模板操作失败' }))
    } finally {
      if (settleDialogOperation(generationTemplateReviewOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setGenerationTemplateSaving(false)
      }
    }
  }

  async function loadGenerationInstantiation(result, task = null, snapshot = result?.snapshot) {
    if (!result?.task_id) return
    if (!shouldLoadGenerationInstantiation(snapshot)) {
      generationInstantiationRequest.current += 1
      setGenerationInstantiationState({ loading: false, error: '' })
      return
    }
    const epoch = sessionEpoch.current
    const requestId = ++generationInstantiationRequest.current
    setGenerationInstantiationState({ loading: true, error: '' })
    try {
      const taskRecord = task ?? await generationApi.getTask(result.task_id)
      if (generationInstantiationRequest.current !== requestId || sessionEpoch.current !== epoch) return
      const instantiation = await scenariosApi.getInstantiation(
        taskRecord.scenario_id,
        taskRecord.scenario_snapshot_version,
      )
      if (generationInstantiationRequest.current !== requestId || sessionEpoch.current !== epoch) return
      setGenerationResult((current) => current?.task_id === result.task_id
        ? { ...current, instantiation }
        : current)
      setGenerationInstantiationState({ loading: false, error: '' })
    } catch (error) {
      if (generationInstantiationRequest.current !== requestId || sessionEpoch.current !== epoch) return
      setGenerationInstantiationState({ loading: false, error: formatUserFacingError(error, { prefix: '读取实例差异失败' }) })
    }
  }

  async function loadGenerationSnapshot(result) {
    if (!result?.task_id) return
    const epoch = sessionEpoch.current
    const requestId = ++generationSnapshotRequest.current
    generationInstantiationRequest.current += 1
    setGenerationSnapshotState({ loading: true, error: '' })
    setGenerationInstantiationState({ loading: false, error: '' })
    try {
      const task = await generationApi.getTask(result.task_id)
      if (generationSnapshotRequest.current !== requestId || sessionEpoch.current !== epoch) return
      const snapshot = await scenariosApi.getSnapshot(task.scenario_id, task.scenario_snapshot_version)
      if (generationSnapshotRequest.current !== requestId || sessionEpoch.current !== epoch) return
      const hasInstantiation = shouldLoadGenerationInstantiation(snapshot)
      setGenerationResult((current) => current?.task_id === result.task_id
        ? {
          ...current,
          snapshot,
          graphScope: task.graph_scope,
          ...(hasInstantiation ? {} : { instantiation: null }),
        }
        : current)
      setGenerationSnapshotState({ loading: false, error: '' })
      if (hasInstantiation) void loadGenerationInstantiation(result, task, snapshot)
    } catch (error) {
      if (generationSnapshotRequest.current !== requestId || sessionEpoch.current !== epoch) return
      setGenerationSnapshotState({ loading: false, error: formatUserFacingError(error, { prefix: '读取场景快照失败' }) })
    }
  }

  function restoreGenerationResult(job) {
    const result = job.result?.result ?? job.result
    if (!result?.task_id || !Array.isArray(result.sample_ids)) return false

    const snapshot = job.snapshot ?? null
    const restoreAction = resolveGenerationRestoreAction(snapshot)
    setGenerationResult({
      ...result,
      snapshot: restoreAction === 'reload-snapshot' ? null : snapshot,
      graphScope: job.graphScope ?? job.graph_scope ?? '',
      instantiation: null,
    })
    setGenerationTab('results')
    setGenerationError('')
    setGenerationFailure(null)
    generationSnapshotRequest.current += 1
    generationInstantiationRequest.current += 1
    setGenerationSnapshotState({ loading: false, error: '' })
    setGenerationInstantiationState({ loading: false, error: '' })
    if (restoreAction === 'reload-snapshot') void loadGenerationSnapshot(result)
    else if (restoreAction === 'load-instantiation') void loadGenerationInstantiation(result, null, snapshot)
    return true
  }

  function handleTerminalJob(job) {
    // The job session dispatches this at most once per tracked job.
    if (!['succeeded', 'failed', 'cancelled'].includes(job.status)) return

    if (job.job_type === 'dataset_generation') {
      setGenerationFailure(null)
      if (job.status === 'succeeded') {
        const result = job.result?.result ?? job.result
        if (restoreGenerationResult(job)) {
          const generationFailed = result.status === 'failed'
          notify(generationFailed ? 'warning' : 'success', generationFailed
            ? '未生成样本：请查看覆盖报告和停止原因'
            : `任务已生成 ${result.question_count} 条问题样本`)
        } else {
          notify('success', '生成任务已完成，样本已写入服务端')
        }
      } else if (job.status === 'failed') {
        setGenerationError('')
        setGenerationFailure(resolveGenerationDiagnostic({ job }))
      } else {
        notify('info', `生成任务 ${job.task_id} 已取消`)
      }
      refreshGenerationTasks()
    }

    if (job.job_type === 'document_ingest') {
      if (job.status === 'succeeded') notify('success', '文档内容已写入图谱')
      if (job.status === 'failed') notify('danger', formatIngestionFailureToast(job))
      if (job.status === 'cancelled') notify('info', '文档图谱入库已取消')
      refreshDocumentsForCurrentView()
      if (documentDetailId === job.document_id) refreshDocumentDetails(job.document_id)
    }

    if (job.job_type === PAGE_ENRICHMENT_JOB_TYPE) {
      if (job.status === 'succeeded') {
        const processed = job.result?.processed_pages?.length ?? 0
        const skipped = job.result?.skipped_pages?.length ?? 0
        const countScope = job.result?.count_scope === 'current_attempt' ? '（当前尝试）' : ''
        notify('success', `视觉识别任务完成，本轮识别 ${processed} 页${skipped ? `，已有 ${skipped} 页跳过` : ''}${countScope}`)
      }
      if (job.status === 'failed') notify('danger', formatUserFacingError(job.error, { prefix: '页面视觉识别失败', fallback: '请刷新任务或联系管理员查看详情。' }))
      if (job.status === 'cancelled') notify('info', '页面视觉识别任务已取消')
      refreshDocumentsForCurrentView()
      refreshDocumentDetails(job.document_id)
    }
  }

  function trackJob(job, context, requestSeq) {
    return jobSession.track(job, context, requestSeq)
  }

  async function loadJobHistory({ offset = 0 } = {}) {
    if (!tokenPresent || !identity) return
    const epoch = sessionEpoch.current
    const key = pageRequestKey({ offset })
    const request = beginRequest(jobHistoryRequest.current, { sessionEpoch: epoch, key })
    setJobHistoryState({ loading: true, error: '' })
    try {
      const result = await jobsApi.list({ limit: JOB_HISTORY_PAGE_SIZE, offset })
      if (!settleRequest(jobHistoryRequest.current, request, { sessionEpoch: epoch, key })) return
      const items = Array.isArray(result) ? result : []
      const metadata = readJobListMetadata(result)
      setJobHistory(items)
      setJobHistoryPage({
        offset,
        total: metadata?.total ?? null,
        nextOffset: metadata?.nextOffset ?? null,
      })
      setJobHistoryState({ loading: false, error: '' })
    } catch (error) {
      if (!settleRequest(jobHistoryRequest.current, request, { sessionEpoch: epoch, key })) return
      setJobHistoryState({ loading: false, error: formatUserFacingError(error, { prefix: '读取任务历史失败' }) })
    }
  }

  function openJobHistory() {
    setJobHistoryOpen(true)
    setJobHistory([])
    setJobHistoryPage({ offset: 0, total: null, nextOffset: null })
    loadJobHistory({ offset: 0 })
  }

  function closeJobHistory() {
    invalidateRequest(jobHistoryRequest.current)
    setJobHistoryOpen(false)
    setJobHistoryState({ loading: false, error: '' })
  }

  async function cancelJob(job) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) {
      notify('danger', '当前账号无取消任务权限。')
      return
    }
    const currentJob = jobSession.getJobs().find((item) => item.job_id === job.job_id)
    if (currentJob?.cancellationSaving || currentJob?.cancellation_requested) return
    const epoch = sessionEpoch.current
    const cancelRequest = jobSession.beginCancel(job.job_id)
    try {
      const latest = await jobsApi.cancel(job.job_id)
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      jobSession.settleCancel(cancelRequest, { latest })
    } catch (error) {
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      jobSession.settleCancel(cancelRequest, { error })
    }
  }

  async function refreshDocumentDetails(documentId = documentDetailId) {
    if (!documentId) return
    const requestId = documentDetailRequest.current + 1
    documentDetailRequest.current = requestId
    setDocumentDetailState({ loading: true, error: '' })
    try {
      const result = await documentsApi.get(documentId)
      if (documentDetailRequest.current !== requestId) return
      const pages = result.pages ?? []
      setDocumentDetail(result)
      setSelectedDetailPageNumber((current) => pages.some((item) => item.page_number === current)
        ? current
        : pages[0]?.page_number ?? 1)
      setDocumentDetailState({ loading: false, error: '' })
    } catch (error) {
      if (documentDetailRequest.current === requestId) {
        setDocumentDetailState({ loading: false, error: formatUserFacingError(error, { prefix: '读取文档详情失败' }) })
      }
    }
  }

  async function openDocumentDetails(documentId, pageNumber = 1) {
    setDocumentDetailOpen(true)
    setDocumentDetailId(documentId)
    setDocumentDetail(null)
    const requestedPage = Number.isInteger(pageNumber) && pageNumber > 0 ? pageNumber : 1
    setDetailPageOffset(Math.floor((requestedPage - 1) / 20))
    setSelectedDetailPageNumber(requestedPage)
    await refreshDocumentDetails(documentId)
  }

  function closeDocumentDetails() {
    documentDetailRequest.current += 1
    setDocumentDetailOpen(false)
    setDocumentDetailId('')
    setDocumentDetail(null)
    setDocumentDetailState({ loading: false, error: '' })
  }

  function clearGraphFilters() {
    setGraphEntityFilter('')
    setGraphRelationTypeFilter('')
    setGraphFilterCatalog({ entities: [], relationTypes: [] })
  }

  function clearGraphSearchState() {
    const controller = graphSearchController.current
    graphSearchRequest.current += 1
    graphSearchController.current = null
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
    graphSearchKey.current = ''
    graphReviewRequest.current += 1
    invalidateDialogOperation(graphReviewOperation.current)
    setGraphSearchEpoch((current) => current + 1)
    setGraphResults(null)
    // Filter choices only describe the cleared results; the input draft stays
    // so a failed retry can still reuse or edit the submitted filters.
    setGraphFilterCatalog({ entities: [], relationTypes: [] })
    setGraphState({ loading: false, error: '' })
    setSelectedGraphRelationId('')
    setGraphReviewDialog(null)
    setGraphReviewStatus('supported')
    setGraphReviewNote('')
    setGraphReviewSaving(false)
    setGraphReviewError('')
    setGraphReviewEvidenceState({ loading: false, error: '' })
    setGraphReviewSourceStates({})
  }

  function changeGraphScope(nextScope) {
    graphScopeManual.current = true
    if (nextScope !== graphScope) {
      clearGraphFilters()
      clearGraphSearchState()
    }
    updateGraphScope(nextScope)
  }

  function abortExtractionProfileController() {
    const controller = extractionProfileController.current
    extractionProfileController.current = null
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
  }

  function abortExtractionProfileRead() {
    extractionProfileRequest.current += 1
    abortExtractionProfileController()
  }

  function updateGraphScope(nextScope) {
    const normalizedNextScope = typeof nextScope === 'string' ? nextScope : ''
    if (normalizedNextScope !== extractionProfileScope.current) {
      extractionProfileScope.current = normalizedNextScope
      extractionProfileRequest.current += 1
      abortExtractionProfileController()
      setExtractionProfileMeta(null)
      setExtractionProfileDraft(createEmptyExtractionProfileDraft(normalizedNextScope))
      setExtractionProfileState({
        scope: normalizedNextScope.trim(),
        loading: false,
        error: '',
      })
      setExtractionProfileErrors(new Map())
    }
    setGraphScope(normalizedNextScope)
  }

  async function runGraphSearch({ scope, query, filters = {}, preserveRelationId = '', limit = graphSearchLimit }) {
    const controller = new AbortController()
    const previousController = graphSearchController.current
    if (previousController && !previousController.signal.aborted) {
      try { previousController.abort() } catch { /* best effort */ }
    }
    graphSearchController.current = controller
    const requestId = ++graphSearchRequest.current
    const epoch = sessionEpoch.current
    const normalizedFilters = normalizeGraphSearchFilters(filters)
    const normalizedLimit = normalizeGraphSearchLimit(limit)
    const searchKey = graphSearchSnapshotKey({ graph_scope: scope, query, filters: normalizedFilters })
    graphSearchKey.current = searchKey
    setGraphState({ loading: true, error: '', cancelled: false })
    try {
      const result = await graphApi.search(scope, query, normalizedLimit, normalizedFilters, { signal: controller.signal })
      if (!isCurrentGraphSearchRequest({
        requestId,
        activeRequestId: graphSearchRequest.current,
        sessionEpoch: epoch,
        activeSessionEpoch: sessionEpoch.current,
        searchKey,
        activeSearchKey: graphSearchKey.current,
      })) return null
      const normalizedGraphResult = normalizeGraphSearchResult(result)
      setGraphResults(withGraphSearchLimit(withGraphSearchFilters(normalizedGraphResult, normalizedFilters), normalizedLimit))
      setGraphFilterCatalog(graphFilterOptionsFromResult(normalizedGraphResult))
      setSelectedGraphRelationId(selectGraphRelationAfterSearch(
        normalizedGraphResult.relations,
        preserveRelationId,
      ))
      setGraphState({ loading: false, error: '', cancelled: false })
      return result
    } catch (error) {
      if (!isCurrentGraphSearchRequest({
        requestId,
        activeRequestId: graphSearchRequest.current,
        sessionEpoch: epoch,
        activeSessionEpoch: sessionEpoch.current,
        searchKey,
        activeSearchKey: graphSearchKey.current,
      })) return null
      if (isAbortError(error)) {
        setGraphState({ loading: false, error: '', cancelled: true })
        return null
      }
      setGraphState({ loading: false, error: formatGraphSearchError(error), cancelled: false })
      return null
    } finally {
      if (graphSearchController.current === controller) {
        graphSearchController.current = null
      }
    }
  }

  function cancelGraphSearch() {
    const controller = graphSearchController.current
    graphSearchRequest.current += 1
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
    graphSearchController.current = null
    setGraphState({ loading: false, error: '', cancelled: true })
  }

  async function searchGraph(event) {
    event.preventDefault()
    clearGraphSearchState()
    const scope = graphScope.trim()
    const query = graphQuery.trim()
    if (!scope || unicodeLength(query) < 2) {
      setGraphState({ loading: false, error: '请填写图谱范围和至少 2 个字符的检索主题。' })
      return
    }
    const limitError = textLimitError(scope, { label: '图谱范围', max: GRAPH_SCOPE_MAX_LENGTH })
      || textLimitError(query, { label: '检索主题', max: GRAPH_SEARCH_QUERY_MAX_LENGTH })
      || textLimitError(graphEntityFilter, { label: '实体筛选', max: GRAPH_FILTER_MAX_LENGTH })
      || textLimitError(graphRelationTypeFilter, { label: '关系类型筛选', max: GRAPH_FILTER_MAX_LENGTH })
    if (limitError) {
      setGraphState({ loading: false, error: limitError })
      return
    }
    graphScopeManual.current = true
    await runGraphSearch({
      scope,
      query,
      filters: {
        entity_uuid: graphEntityFilter,
        relation_type: graphRelationTypeFilter,
      },
    })
  }

  async function rerunGraphSearch({ preserveRelationId = selectedGraphRelationId, limit = graphResults?.search_limit ?? graphSearchLimit } = {}) {
    if (!graphResults) return null
    const scope = graphResults.graph_scope ?? ''
    const query = graphResults.query ?? ''
    if (!scope || !query) return null
    const filters = graphResults.filters ?? {}
    const filterDraft = graphSearchFilterDraft({ filters })
    setGraphEntityFilter(filterDraft.entityUuid)
    setGraphRelationTypeFilter(filterDraft.relationType)
    clearGraphSearchState()
    return runGraphSearch({ scope, query, filters, preserveRelationId, limit })
  }

  async function changeGraphSearchLimit(nextLimit) {
    const limit = normalizeGraphSearchLimit(nextLimit)
    setGraphSearchLimit(limit)
    // Re-run the visible query so the displayed result always matches the
    // selected page size; without results the choice applies to the next search.
    if (!graphResults) return null
    return rerunGraphSearch({ limit })
  }

  async function handleEndpointCorrectionSaved(_result, context = {}) {
    if (context.sessionKey && context.sessionKey !== identityKey) return
    if (context.graphScope && graphResults?.graph_scope && context.graphScope !== graphResults.graph_scope) {
      return
    }
    const scope = graphResults?.graph_scope ?? context.graphScope ?? ''
    const query = graphResults?.query ?? ''
    const filters = graphResults?.filters ?? {}
    const preserveRelationId = context.relationUuid || selectedGraphRelationId || ''
    clearGraphSearchState()
    if (!scope || !query) return
    await runGraphSearch({ scope, query, filters, preserveRelationId })
  }

  function setExtractionProfileErrorForScope(scope, message) {
    setExtractionProfileErrors((current) => withExtractionProfileError(current, scope, message))
  }

  function applyBoundExtractionProfile(bound) {
    if (!bound) {
      const scope = extractionProfileScope.current.trim()
      setExtractionProfileMeta(null)
      setExtractionProfileDraft(createEmptyExtractionProfileDraft(scope))
      return false
    }
    setExtractionProfileMeta(bound.meta)
    setExtractionProfileDraft(bound.draft)
    return true
  }

  function applyExtractionProfileResponse(response) {
    const scope = extractionProfileScope.current.trim()
    return applyBoundExtractionProfile(bindExtractionProfileResponse(response, scope))
  }

  async function reloadExtractionProfile() {
    const scope = graphScope.trim()
    if (!scope) {
      abortExtractionProfileRead()
      setExtractionProfileMeta(null)
      setExtractionProfileDraft(createEmptyExtractionProfileDraft(''))
      setExtractionProfileState({ scope: '', loading: false, error: '请先填写图谱范围。' })
      setExtractionProfileErrorForScope('', '')
      return
    }
    const scopeError = textLimitError(scope, { label: '图谱范围', max: GRAPH_SCOPE_MAX_LENGTH })
    if (scopeError) {
      abortExtractionProfileRead()
      setExtractionProfileState({ scope, loading: false, error: scopeError })
      return
    }
    if (extractionProfileScope.current.trim() !== scope) return
    const controller = new AbortController()
    const previousController = extractionProfileController.current
    if (previousController && !previousController.signal.aborted) {
      try { previousController.abort() } catch { /* best effort */ }
    }
    extractionProfileController.current = controller
    const requestId = ++extractionProfileRequest.current
    const session = sessionEpoch.current
    if (!isExtractionProfileMetaCurrent(extractionProfileMeta, scope)) {
      setExtractionProfileMeta(null)
      setExtractionProfileDraft(createEmptyExtractionProfileDraft(scope))
    }
    setExtractionProfileState({ scope, loading: true, error: '' })
    setExtractionProfileErrorForScope(scope, '')
    try {
      const result = await graphApi.getExtractionProfile(scope, { signal: controller.signal })
      if (!isCurrentExtractionProfileRequest(
        scope,
        extractionProfileScope.current,
        requestId,
        extractionProfileRequest.current,
        session,
        sessionEpoch.current,
      )) return
      if (!applyExtractionProfileResponse(result)) {
        setExtractionProfileState({
          scope,
          loading: false,
          error: '读取到的抽取配置响应格式无效，请刷新重试。',
        })
        return
      }
      setExtractionProfileState({ scope, loading: false, error: '' })
    } catch (error) {
      if (!isCurrentExtractionProfileRequest(
        scope,
        extractionProfileScope.current,
        requestId,
        extractionProfileRequest.current,
        session,
        sessionEpoch.current,
      )) return
      setExtractionProfileMeta(null)
      setExtractionProfileDraft(createEmptyExtractionProfileDraft(scope))
      setExtractionProfileState({ scope, loading: false, error: formatUserFacingError(error) })
    }
  }

  async function createExtractionProfile(event) {
    event.preventDefault()
    const scope = graphScope.trim()
    const scopeError = textLimitError(scope, { label: '图谱范围', max: GRAPH_SCOPE_MAX_LENGTH })
    if (scopeError) {
      setExtractionProfileErrorForScope(scope, scopeError)
      return
    }
    const canWrite = getWorkspaceCapabilities(identity?.roles ?? []).graphProfileWrites
    const session = sessionEpoch.current
    const requestId = ++extractionProfileSaveRequest.current
    const preparation = prepareExtractionProfileSubmit({
      saves: extractionProfileSavingRef.current,
      scope,
      session,
      requestId,
      currentScope: extractionProfileScope.current,
      meta: extractionProfileMeta,
      draft: extractionProfileDraft,
      loading: extractionProfileState.scope === scope && extractionProfileState.loading,
      canWrite,
    })
    if (!preparation.started) {
      setExtractionProfileErrorForScope(scope, preparation.blocker)
      return
    }
    setExtractionProfileSavingScopes((current) => {
      const next = new Map(current)
      next.set(scope, requestId)
      return next
    })
    abortExtractionProfileRead()
    setExtractionProfileErrorForScope(scope, '')
    try {
      const profile = parseExtractionProfileDraft(extractionProfileDraft)
      const profileLimitError = extractionProfileLimitError(profile)
      if (profileLimitError) throw new Error(profileLimitError)
      const result = await graphApi.createExtractionProfile(scope, profile)
      const entry = getExtractionProfileSave(extractionProfileSavingRef.current, scope)
      if (!isCurrentExtractionProfileRequest(
        scope,
        extractionProfileScope.current,
        requestId,
        entry?.requestId ?? -1,
        session,
        sessionEpoch.current,
      )) return
      const bound = bindExtractionProfileResponse(result, scope)
      const settlement = resolveExtractionProfileSaveSettlement({
        currentMeta: extractionProfileMetaRef.current,
        bound,
        scope,
      })
      if (settlement.invalidateRead) {
        extractionProfileRequest.current += 1
        setExtractionProfileState({ scope, loading: false, error: '' })
      } else {
        // A response that cannot be applied must not strand a newer valid read
        // in loading; keep the read alive and only recover loading if needed.
        setExtractionProfileState((current) => (
          current.scope === scope && current.loading
            ? { scope, loading: false, error: '' }
            : current
        ))
      }
      if (settlement.apply) applyBoundExtractionProfile(bound)
      if (settlement.error) setExtractionProfileErrorForScope(scope, settlement.error)
    } catch (error) {
      const entry = getExtractionProfileSave(extractionProfileSavingRef.current, scope)
      if (entry?.requestId === requestId && entry.session === session && sessionEpoch.current === session) {
        setExtractionProfileErrorForScope(scope, formatUserFacingError(error, { prefix: '保存抽取配置失败' }))
      }
    } finally {
      if (finishExtractionProfileSave(extractionProfileSavingRef.current, { scope, session, requestId })) {
        setExtractionProfileSavingScopes((current) => {
          if (current.get(scope) !== requestId) return current
          const next = new Map(current)
          next.delete(scope)
          return next
        })
      }
    }
  }

  useEffect(() => {
    if (page !== 'documents' || documentTab !== 'profile' || !tokenPresent) return undefined
    void reloadExtractionProfile()
    return () => { abortExtractionProfileRead() }
  }, [page, documentTab, graphScope, tokenPresent])

  async function openGraphReview(relation) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).graphReview) return
    if (!graphRelationMutationId(relation)) {
      setGraphState((current) => ({ ...current, error: '该关系记录缺少有效标识，无法复核。' }))
      return
    }
    if (isRelationCorrectionStale(relation)) return
    invalidateDialogOperation(graphReviewOperation.current)
    const requestId = ++graphReviewRequest.current
    setGraphReviewDialog(relation)
    setGraphReviewStatus(relation.evidence_review?.status ?? 'supported')
    setGraphReviewNote(relation.evidence_review?.note ?? '')
    setGraphReviewError('')
    setGraphReviewSaving(false)
    setGraphReviewSourceStates({})
    setGraphReviewEvidenceState({ loading: true, error: '' })
    try {
      const evidence = await loadGraphReviewEvidence(relation, documentsApi.getChunks)
      if (graphReviewRequest.current === requestId) {
        setGraphReviewDialog({ ...relation, evidence })
        setGraphReviewEvidenceState({ loading: false, error: '' })
      }
    } catch (error) {
      if (graphReviewRequest.current === requestId) {
        setGraphReviewEvidenceState({ loading: false, error: formatUserFacingError(error, { prefix: '读取完整来源失败' }) })
      }
    }
  }

  function closeGraphReview() {
    graphReviewRequest.current += 1
    invalidateDialogOperation(graphReviewOperation.current)
    setGraphReviewDialog(null)
    setGraphReviewSaving(false)
    setGraphReviewEvidenceState({ loading: false, error: '' })
    setGraphReviewSourceStates({})
  }

  async function submitGraphReview(event) {
    event.preventDefault()
    if (!getWorkspaceCapabilities(identity?.roles ?? []).graphReview) {
      setGraphReviewError('当前账号无关系证据复核权限。')
      return
    }
    if (!graphReviewDialog || !graphResults) return
    const relationUuid = graphRelationMutationId(graphReviewDialog)
    if (!relationUuid) {
      setGraphReviewError('该关系记录缺少有效标识，无法复核。')
      return
    }
    const currentRelation = graphResults.relations.find(
      (relation) => graphRelationMutationId(relation) === relationUuid,
    )
    if (
      isRelationCorrectionStale(graphReviewDialog)
      || !currentRelation
      || isRelationCorrectionStale(currentRelation)
    ) {
      setGraphReviewError('关系修订已过期，不能复核。请重新检索刷新后再复核。')
      return
    }
    if (
      relationCorrectionState(currentRelation).revision
      !== relationCorrectionState(graphReviewDialog).revision
    ) {
      setGraphReviewError('关系修订版本已变化，请重新打开复核。')
      return
    }
    const reviewEvidence = graphReviewDialog.evidence ?? []
    if (!canSubmitGraphReview({
      saving: graphReviewSaving,
      evidenceState: graphReviewEvidenceState,
      sourceStates: graphReviewSourceStates,
      evidence: reviewEvidence,
      correctionStale: isRelationCorrectionStale(currentRelation),
    })) {
      const pageRangeIssue = reviewEvidence
        .map((item) => graphReviewPageRange(item))
        .find((range) => range.status === 'invalid' || range.status === 'exceeded')
      setGraphReviewError(
        pageRangeIssue?.message || '请等待完整来源与原始页面核对完成后再保存复核。',
      )
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(graphReviewOperation.current, epoch)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      graphReviewOperation.current,
      operation,
      sessionEpoch.current,
    )
    const searchRequestId = graphSearchRequest.current
    const reviewScope = graphResults.graph_scope
    const expectedEvidenceSha256 = graphReviewDialog.evidence_sha256
    const isCurrent = () => sessionEpoch.current === epoch
      && graphSearchRequest.current === searchRequestId
    setGraphReviewSaving(true)
    setGraphReviewError('')
    try {
      const review = await graphApi.reviewRelation(
        relationUuid,
        reviewScope,
        {
          status: graphReviewStatus,
          note: graphReviewNote,
          expected_evidence_sha256: expectedEvidenceSha256,
          expected_correction_revision: relationCorrectionState(graphReviewDialog).revision,
        },
      )
      if (!isCurrent() || !isCurrentOperation()) return
      setGraphResults((current) => current ? {
        ...current,
        relations: current.relations.map((relation) => relation.uuid === relationUuid
          ? normalizeGraphRelation({ ...relation, evidence_review: review })
          : relation),
      } : current)
      closeGraphReview()
    } catch (error) {
      if (isCurrent() && isCurrentOperation()) setGraphReviewError(formatUserFacingError(error, { prefix: '保存图谱关系复核失败' }))
    } finally {
      if (settleDialogOperation(graphReviewOperation.current, operation, sessionEpoch.current)) {
        if (isCurrent()) setGraphReviewSaving(false)
      }
    }
  }

  function updateScenarioSearch(value) {
    scenarioSearchRef.current = value
    setScenarioSearch(value)
  }

  async function loadScenarios({
    query = scenarioSearchRef.current.trim(),
    offset = scenarioPage.offset,
    errorPrefix = '场景服务不可用',
    isCancelled = () => false,
    markLoading = true,
  } = {}) {
    const queryError = textLimitError(query, { label: '搜索词', max: SCENARIO_SEARCH_MAX_LENGTH })
    if (queryError) {
      setScenarioState({ loading: false, error: queryError })
      return null
    }
    const epoch = sessionEpoch.current
    const key = pageRequestKey({ filter: query, offset })
    const controller = new AbortController()
    const request = beginRequest(scenarioListRequest.current, { sessionEpoch: epoch, key, controller })
    if (!request) return null
    if (markLoading) setScenarioState({ loading: true, error: '' })
    const isCurrent = () => !isCancelled() && isCurrentRequest(
      scenarioListRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    try {
      const result = await scenariosApi.list(query, '', {
        limit: DEFAULT_PAGE_SIZE,
        offset,
        signal: controller.signal,
      })
      if (!isCurrent()) return null
      const rawItems = Array.isArray(result?.items) ? result.items : []
      const total = typeof result?.total === 'number' ? result.total : rawItems.length
      const items = rawItems.slice(0, DEFAULT_PAGE_SIZE)
      setScenarios(items)
      setScenarioPage({ offset, hasMore: offset + items.length < total, total })
      setScenarioState({ loading: false, error: '' })
      return { ...result, items }
    } catch (error) {
      if (isCurrent()) {
        setScenarioState({ loading: false, error: formatUserFacingError(error, { prefix: errorPrefix }) })
      }
      return null
    }
  }

  async function reloadScenarios() {
    return loadScenarios({ query: scenarioSearchRef.current.trim() })
  }

  function openScenarioForm(template = null) {
    // Reopening the dialog supersedes any request from a previous instance so
    // its late success/failure cannot close or overwrite this one.
    invalidateDialogOperation(scenarioSaveOperation.current)
    setScenarioSaving(false)
    setScenarioError('')
    setScenarioNameError('')
    setScenarioDialog(template ? {
      templateId: template.template_id,
      expectedVersion: template.version,
      title: `新建「${template.name}」的版本`,
      schema_version: template.schema_version ?? 'scenario.template.v1',
      name: template.name,
      description: template.description ?? '',
      initial_situation: JSON.stringify(template.initial_situation ?? {}, null, 2),
      forces: JSON.stringify(template.forces ?? [], null, 2),
      objectives: JSON.stringify(template.objectives ?? [], null, 2),
      constraints: JSON.stringify(template.constraints ?? [], null, 2),
      stages: JSON.stringify(template.stages ?? [], null, 2),
      parameters: JSON.stringify(template.parameters ?? {}, null, 2),
      units: JSON.stringify(template.units ?? {}, null, 2),
      unit_system: template.unit_system ?? '',
      source: JSON.stringify(template.source ?? {}, null, 2),
      source_reference: template.source_reference ?? '',
    } : {
      templateId: '',
      title: '新建场景模板',
      schema_version: 'scenario.template.v1',
      name: '',
      description: '',
      initial_situation: '{}',
      forces: '[]',
      objectives: '[]',
      constraints: '[]',
      stages: '[]',
      parameters: '{}',
      units: '{}',
      unit_system: '',
      source: '{}',
      source_reference: '',
    })
  }

  function handleScenarioNameInvalid(event) {
    event.preventDefault()
    const error = event.currentTarget.validity.valueMissing
      ? SCENARIO_NAME_REQUIRED_ERROR
      : SCENARIO_NAME_TOO_LONG_ERROR
    setScenarioError('')
    setScenarioNameError(error)
    scenarioNameInput.current?.focus()
  }

  function handleScenarioNameChange(event) {
    if (scenarioNameError && validateScenarioName(event.target.value).valid) {
      setScenarioNameError('')
    }
  }

  async function saveScenario(event) {
    event.preventDefault()
    if (!includesAnyRole(identity?.roles ?? [], ['data_admin', 'system_admin'])) {
      setScenarioError('当前账号无场景模板管理权限。')
      return
    }
    const form = new FormData(event.currentTarget)
    const scenarioName = validateScenarioName(form.get('name'))
    if (!scenarioName.valid) {
      setScenarioError('')
      setScenarioNameError(scenarioName.error)
      scenarioNameInput.current?.focus()
      return
    }
    setScenarioNameError('')
    const readJson = (key, fallback) => {
      const value = String(form.get(key) ?? '').trim()
      return value ? JSON.parse(value) : fallback
    }
    let values
    try {
      const forces = readJson('forces', [])
      const initialSituation = readJson('initial_situation', {})
      const objectives = readJson('objectives', [])
      const constraints = readJson('constraints', [])
      const stages = readJson('stages', [])
      const parameters = readJson('parameters', {})
      const units = readJson('units', {})
      const source = readJson('source', {})
      if (!Array.isArray(forces) || !forces.every(isJsonObject)) {
        throw new Error('兵力配置必须是对象数组')
      }
      if (!initialSituation || Array.isArray(initialSituation) || typeof initialSituation !== 'object') {
        throw new Error('初始态势必须是 JSON 对象')
      }
      if (!Array.isArray(objectives) || !objectives.every((value) => typeof value === 'string' && value.trim())) {
        throw new Error('任务目标必须是非空文本列表')
      }
      if (!Array.isArray(constraints) || !constraints.every((value) => typeof value === 'string' && value.trim())) {
        throw new Error('约束条件必须是非空文本列表')
      }
      if (!Array.isArray(stages) || !stages.every(isJsonObject)) {
        throw new Error('阶段配置必须是对象数组')
      }
      if (!parameters || Array.isArray(parameters) || typeof parameters !== 'object') {
        throw new Error('参数必须是 JSON 对象')
      }
      if (!units || Array.isArray(units) || typeof units !== 'object') {
        throw new Error('计量单位必须是 JSON 对象')
      }
      if (!source || Array.isArray(source) || typeof source !== 'object') {
        throw new Error('结构化来源必须是 JSON 对象')
      }
      const jsonFields = [
        ['初始态势 JSON', initialSituation, SCENARIO_JSON_MAX_BYTES],
        ['兵力配置 JSON', forces, SCENARIO_FORCES_MAX_BYTES],
        ['阶段配置 JSON', stages, SCENARIO_STAGES_MAX_BYTES],
        ['参数 JSON', parameters, SCENARIO_JSON_MAX_BYTES],
        ['计量单位 JSON', units, SCENARIO_JSON_MAX_BYTES],
        ['结构化来源 JSON', source, SCENARIO_JSON_MAX_BYTES],
      ]
      for (const [fieldLabel, fieldValue, maxBytes] of jsonFields) {
        const limitError = scenarioJsonLimitError(fieldValue, { label: fieldLabel, maxBytes })
        if (limitError) throw new Error(limitError)
      }
      values = {
        schema_version: String(form.get('schema_version') ?? 'scenario.template.v1').trim() || 'scenario.template.v1',
        name: scenarioName.value,
        description: String(form.get('description') ?? '').trim(),
        initial_situation: initialSituation,
        forces,
        objectives: objectives.map((value) => value.trim()),
        constraints: constraints.map((value) => value.trim()),
        stages,
        parameters,
        units,
        unit_system: String(form.get('unit_system') ?? '').trim(),
        source,
        source_reference: String(form.get('source_reference') ?? '').trim(),
      }
    } catch (error) {
      setScenarioError(formatUserFacingError(error, { prefix: '字段格式无效' }))
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(scenarioSaveOperation.current, epoch)
    if (!operation) return
    const isCurrentSave = () => isCurrentDialogOperation(
      scenarioSaveOperation.current,
      operation,
      sessionEpoch.current,
    )
    setScenarioSaving(true)
    setScenarioError('')
    let saved = false
    try {
      if (scenarioDialog.templateId) {
        await scenariosApi.createVersion(
          scenarioDialog.templateId,
          values,
          scenarioDialog.expectedVersion,
        )
      } else {
        await scenariosApi.create(values)
      }
      if (!isCurrentSave()) return
      setScenarioDialog(null)
      updateScenarioSearch('')
      saved = true
    } catch (error) {
      if (isCurrentSave()) setScenarioError(formatUserFacingError(error, { prefix: '保存场景模板失败' }))
    } finally {
      if (settleDialogOperation(scenarioSaveOperation.current, operation, sessionEpoch.current)) {
        setScenarioSaving(false)
      }
    }
    if (!saved) return
    await loadScenarios({ query: '', offset: 0, errorPrefix: '场景列表刷新失败' })
  }

  async function publishScenario(templateId, version) {
    if (!includesAnyRole(identity?.roles ?? [], ['data_admin', 'system_admin'])) return
    if (scenarioDeactivateInFlight.current) return
    if (!window.confirm(`确认发布场景版本 v${version}？发布后才能用于创建场景快照。`)) return
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(scenarioActionOperation.current, epoch)
    if (!operation) return
    const isCurrentAction = () => isCurrentDialogOperation(
      scenarioActionOperation.current,
      operation,
      sessionEpoch.current,
    )
    const actionKey = `${templateId}:${version}:publish`
    setScenarioAction(actionKey)
    try {
      await scenariosApi.publish(templateId, version)
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      const result = await scenariosApi.list(scenarioSearch.trim(), '', {
        limit: DEFAULT_PAGE_SIZE,
        offset: scenarioPage.offset,
      })
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      setScenarios(result.items ?? [])
      setScenarioPage((current) => ({
        ...current,
        hasMore: current.offset + (result.items?.length ?? 0) < (result.total ?? 0),
        total: result.total ?? current.total,
      }))
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      notify('danger', formatUserFacingError(error, { prefix: '发布失败' }))
    } finally {
      if (settleDialogOperation(scenarioActionOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setScenarioAction('')
      }
    }
  }

  async function submitScenarioForReview(templateId, version) {
    if (!includesAnyRole(identity?.roles ?? [], ['data_admin', 'system_admin'])) return
    if (scenarioDeactivateInFlight.current) return
    if (!window.confirm(`确认提交场景版本 v${version} 供审核？提交后需要审核通过才能发布。`)) return
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(scenarioActionOperation.current, epoch)
    if (!operation) return
    const isCurrentAction = () => isCurrentDialogOperation(
      scenarioActionOperation.current,
      operation,
      sessionEpoch.current,
    )
    const actionKey = `${templateId}:${version}:submit`
    setScenarioAction(actionKey)
    try {
      await scenariosApi.submitForReview(templateId, version)
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      const result = await scenariosApi.list(scenarioSearch.trim(), '', {
        limit: DEFAULT_PAGE_SIZE,
        offset: scenarioPage.offset,
      })
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      setScenarios(result.items ?? [])
      setScenarioPage((current) => ({
        ...current,
        hasMore: current.offset + (result.items?.length ?? 0) < (result.total ?? 0),
        total: result.total ?? current.total,
      }))
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentAction()) return
      notify('danger', formatUserFacingError(error, { prefix: '提交审核失败' }))
    } finally {
      if (settleDialogOperation(scenarioActionOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setScenarioAction('')
      }
    }
  }

  function openScenarioReview(scenario) {
    invalidateDialogOperation(scenarioReviewOperation.current)
    setScenarioReviewSaving(false)
    setScenarioReviewDialog({
      templateId: scenario.template_id,
      version: scenario.version,
      name: scenario.name,
    })
    setScenarioReviewNote('')
    setScenarioReviewError('')
  }

  async function decideScenarioReview(approved) {
    if (!scenarioReviewDialog) return
    if (!includesAnyRole(identity?.roles ?? [], ['reviewer', 'system_admin'])) {
      setScenarioReviewError('当前账号无场景审核权限。')
      return
    }
    const note = scenarioReviewNote.trim()
    if (!approved && !note) {
      setScenarioReviewError('拒绝场景版本时必须填写审核理由。')
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(scenarioReviewOperation.current, epoch)
    if (!operation) return
    const isCurrentReview = () => isCurrentDialogOperation(
      scenarioReviewOperation.current,
      operation,
      sessionEpoch.current,
    )
    setScenarioReviewSaving(true)
    setScenarioReviewError('')
    try {
      await scenariosApi.review(
        scenarioReviewDialog.templateId,
        scenarioReviewDialog.version,
        { approved, note },
      )
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentReview()) return
      setScenarioReviewDialog(null)
      setScenarioReviewNote('')
      await reloadScenarios()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentReview()) return
      setScenarioReviewError(formatUserFacingError(error, { prefix: '场景审核提交失败' }))
    } finally {
      if (settleDialogOperation(scenarioReviewOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setScenarioReviewSaving(false)
      }
    }
  }

  async function loadScenarioDiff(templateId, name, fromVersion, toVersion) {
    const epoch = sessionEpoch.current
    const parseVersion = (value) => {
      if (typeof value === 'number') return Number.isSafeInteger(value) ? value : null
      if (typeof value === 'string' && /^[1-9]\d*$/.test(value)) {
        const parsed = Number(value)
        return Number.isSafeInteger(parsed) ? parsed : null
      }
      return null
    }
    const from = parseVersion(fromVersion)
    const to = parseVersion(toVersion)
    if (from === null || to === null || to < 2 || from >= to) {
      setScenarioDiff({
        templateId,
        name,
        fromVersion,
        toVersion,
        changes: [],
        loading: false,
        error: '版本信息无效，无法读取版本差异。',
      })
      return
    }
    setScenarioDiff({
      templateId,
      name,
      fromVersion: from,
      toVersion: to,
      changes: [],
      loading: true,
      error: '',
    })
    try {
      const result = await scenariosApi.diff(templateId, from, to)
      if (sessionEpoch.current !== epoch) return
      const changes = Array.isArray(result?.changes)
        ? result.changes.filter((change) => change && typeof change === 'object' && !Array.isArray(change))
        : []
      setScenarioDiff((current) => current?.templateId === templateId
        && current.toVersion === to
        && current.fromVersion === from
        ? { ...current, changes, loading: false }
        : current)
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setScenarioDiff((current) => current?.templateId === templateId
        && current.toVersion === to
        && current.fromVersion === from
        ? { ...current, loading: false, error: formatUserFacingError(error) }
        : current)
    }
  }

  function requestDeactivateScenario(scenario, triggerElement = null) {
    if (!includesAnyRole(identity?.roles ?? [], ['data_admin', 'system_admin'])) return
    scenarioDeactivateReturnFocus.current = triggerElement
    setScenarioDeactivateTarget({
      templateId: scenario.template_id,
      version: scenario.version,
      name: scenario.name,
      error: '',
    })
  }

  async function confirmDeactivateScenario() {
    const target = scenarioDeactivateTarget
    if (!target) return
    if (!includesAnyRole(identity?.roles ?? [], ['data_admin', 'system_admin'])) {
      setScenarioDeactivateTarget((current) => current ? { ...current, error: '当前账号无场景模板管理权限。' } : current)
      return
    }
    if (scenarioAction || scenarioDeactivateInFlight.current) return
    if (scenarioActionOperation.current.active) return
    const epoch = sessionEpoch.current
    const actionKey = `${target.templateId}:${target.version}:deactivate`
    scenarioDeactivateInFlight.current = true
    setScenarioAction(actionKey)
    setScenarioDeactivateTarget((current) => current ? { ...current, error: '' } : current)
    try {
      if (sessionEpoch.current !== epoch) return
      await scenariosApi.deactivate(target.templateId, target.version)
      if (sessionEpoch.current !== epoch) return
      setScenarioDeactivateTarget(null)
      if (sessionEpoch.current !== epoch) return
      try {
        const result = await scenariosApi.list(scenarioSearch.trim(), '', {
          limit: DEFAULT_PAGE_SIZE,
          offset: scenarioPage.offset,
        })
        if (sessionEpoch.current !== epoch) return
        setScenarios(result.items ?? [])
        setScenarioPage((current) => ({
          ...current,
          hasMore: current.offset + (result.items?.length ?? 0) < (result.total ?? 0),
          total: result.total ?? current.total,
        }))
        setScenarioState({ loading: false, error: '' })
      } catch (error) {
        if (sessionEpoch.current !== epoch) return
        setScenarioState({ loading: false, error: formatUserFacingError(error, { prefix: '场景列表刷新失败' }) })
      }
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setScenarioDeactivateTarget((current) => current ? { ...current, error: formatUserFacingError(error, { prefix: '停用失败' }) } : current)
      notify('danger', formatUserFacingError(error, { prefix: '停用失败' }))
    } finally {
      if (sessionEpoch.current === epoch) {
        scenarioDeactivateInFlight.current = false
        setScenarioAction('')
      }
    }
  }

  function requestInstantiateScenario(scenario) {
    if (!canInstantiateScenario(identity?.roles ?? [])) return
    const target = createScenarioInstantiationTarget(scenario)
    if (!target) return
    invalidateDialogOperation(scenarioInstantiateOperation.current)
    setScenarioInstantiateTarget(target)
  }

  function closeScenarioInstantiation() {
    if (scenarioInstantiateOperation.current.active) return
    invalidateDialogOperation(scenarioInstantiateOperation.current)
    setScenarioInstantiateTarget(null)
  }

  function updateScenarioInstantiationField(field, value) {
    setScenarioInstantiateTarget((current) => {
      if (!current || current.saving) return current
      if (field === 'graphScope') return { ...current, graphScope: value }
      return updateScenarioInstanceFormDraft(current, field, value)
    })
  }

  async function submitScenarioInstantiation(event) {
    event.preventDefault()
    const target = scenarioInstantiateTarget
    if (!target || target.saving) return
    if (!canInstantiateScenario(identity?.roles ?? [])) {
      setScenarioInstantiateTarget((current) => (
        current ? { ...current, error: '当前账号无场景实例化权限。' } : current
      ))
      return
    }
    let request
    try {
      const scope = validateScenarioInstantiationScope(
        target.graphScope,
        scenarioInstantiationScopes,
      )
      if (!scope.valid) throw new Error(scope.error)
      request = buildScenarioInstanceRequest({
        template: target.template,
        graphScope: scope.value,
        draft: target.draft,
      })
    } catch (error) {
      setScenarioInstantiateTarget((current) => (
        current && current.templateKey === target.templateKey
          ? { ...current, error: formatUserFacingError(error) }
          : current
      ))
      return
    }
    const operation = beginDialogOperation(scenarioInstantiateOperation.current, sessionEpoch.current)
    if (!operation) return
    const ownerKey = target.templateKey
    setScenarioInstantiateTarget((current) => (
      current && current.templateKey === ownerKey
        ? { ...current, saving: true, error: '' }
        : current
    ))
    const settle = () => settleDialogOperation(
      scenarioInstantiateOperation.current,
      operation,
      sessionEpoch.current,
    )
    try {
      const instance = await scenariosApi.instantiate(target.templateId, target.version, request)
      const result = describeScenarioInstantiationResult(instance)
      if (!settle()) return
      setScenarioInstantiateTarget((current) => (
        current && current.templateKey === ownerKey
          ? { ...current, saving: false, result }
          : current
      ))
    } catch (error) {
      if (!settle()) return
      setScenarioInstantiateTarget((current) => (
        current && current.templateKey === ownerKey
          ? { ...current, saving: false, error: formatUserFacingError(error, { prefix: '实例化失败' }) }
          : current
      ))
    }
  }

  async function openDocumentDialog() {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) return
    const epoch = sessionEpoch.current
    setDocumentError('')
    setDocumentCorpusIdError('')
    setDocumentGraphScopeIdError('')
    setDocumentChunkStrategy(DEFAULT_CHUNK_STRATEGY_VERSION)
    setDocumentUploadProgress(null)
    setDocumentFormatsError('')
    setDocumentFormatsLoading(true)
    setDocumentDialogOpen(true)
    try {
      const response = await documentsApi.formats()
      if (sessionEpoch.current !== epoch) return
      setDocumentMaxBytes(normalizeDocumentMaxBytes(response?.max_file_bytes))
      const extensions = normalizeSupportedExtensions(response?.extensions)
      if (!extensions.length) throw new Error('服务端未提供可用文档格式')
      setDocumentFormats(extensions)
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setDocumentFormats([])
      setDocumentFormatsError(formatUserFacingError(error, { prefix: '读取文档格式失败' }))
    } finally {
      if (sessionEpoch.current === epoch) setDocumentFormatsLoading(false)
    }
  }

  function handleDocumentFileChange(event) {
    const file = event.target.files?.[0]
    if (!(file instanceof File)) return
    setDocumentError(documentFileSizeError(file, documentMaxBytes))
  }

  function cancelDocumentUpload() {
    documentUploadRequest.current += 1
    const controller = documentUploadController.current
    documentUploadController.current = null
    controller?.abort()
    setDocumentSaving(false)
    setDocumentUploadProgress(null)
    setDocumentError('')
  }

  function handleDocumentCorpusIdChange(event) {
    if (documentCorpusIdError && event.target.value.trim()) setDocumentCorpusIdError('')
  }

  function handleDocumentGraphScopeIdChange(event) {
    if (documentGraphScopeIdError && event.target.value.trim()) setDocumentGraphScopeIdError('')
  }

  function handleDocumentScopeInvalid(event) {
    event.preventDefault()
    const form = event.currentTarget.form
    const scopeErrors = validateDocumentUploadScopes({
      corpus_id: form?.elements?.corpus_id?.value,
      group_id: form?.elements?.group_id?.value,
    })
    setDocumentError('')
    setDocumentCorpusIdError(scopeErrors.corpus_id ?? '')
    setDocumentGraphScopeIdError(scopeErrors.group_id ?? '')
    if (scopeErrors.corpus_id) documentCorpusIdInput.current?.focus()
    else if (scopeErrors.group_id) documentGraphScopeIdInput.current?.focus()
  }

  async function uploadDocument(event) {
    event.preventDefault()
    const formData = new FormData(event.currentTarget)
    const file = formData.get('file')
    const supportedExtension = file instanceof File
      && isSupportedDocumentFileName(file.name, documentFormats)
    if (!(file instanceof File) || !file.size || !supportedExtension) {
      setDocumentError('请选择服务端支持的文档格式。')
      return
    }
    const sizeError = documentFileSizeError(file, documentMaxBytes)
    if (sizeError) {
      setDocumentError(sizeError)
      return
    }
    const chunkMinimum = Number(formData.get('chunk_min_characters'))
    const chunkLimit = Number(formData.get('chunk_max_characters'))
    const chunkOverlap = Number(formData.get('chunk_overlap_characters'))
    if (!Number.isInteger(chunkMinimum) || !Number.isInteger(chunkLimit) || !Number.isInteger(chunkOverlap)
      || chunkMinimum + chunkOverlap >= chunkLimit) {
      setDocumentError('最小块长度与重叠字符数之和必须小于单块最大字符数。')
      return
    }
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) {
      setDocumentError('当前账号无文档登记权限。')
      return
    }
    const metadata = buildDocumentUploadMetadata(formData)
    const scopeErrors = validateDocumentUploadScopes(metadata)
    setDocumentCorpusIdError(scopeErrors.corpus_id ?? '')
    setDocumentGraphScopeIdError(scopeErrors.group_id ?? '')
    if (scopeErrors.corpus_id || scopeErrors.group_id) {
      setDocumentError('')
      if (scopeErrors.corpus_id) documentCorpusIdInput.current?.focus()
      else documentGraphScopeIdInput.current?.focus()
      return
    }
    const epoch = sessionEpoch.current
    // A second submit before React re-renders must not start a parallel
    // upload; the first one would lose its abort controller.
    if (documentUploadController.current) return
    const requestId = documentUploadRequest.current + 1
    documentUploadRequest.current = requestId
    const controller = new AbortController()
    documentUploadController.current = controller
    const isCurrentUpload = () => (
      documentUploadRequest.current === requestId && sessionEpoch.current === epoch
    )
    setDocumentSaving(true)
    setDocumentUploadProgress({ phase: 'upload', loaded: 0, total: file.size })
    setDocumentError('')
    try {
      const created = await documentsApi.upload(file, metadata, {
        signal: controller.signal,
        onProgress: (progress) => {
          if (isCurrentUpload()) setDocumentUploadProgress(progress)
        },
      })
      if (!isCurrentUpload()) return
      setDocumentDialogOpen(false)
      setDocumentCorpus(metadata.corpus_id)
      setDocumentCorpusInput(metadata.corpus_id)
      setDocuments((current) => [created, ...current.filter((item) => item.document_id !== created.document_id)])
      setDocumentPageItems((current) => [created, ...current.filter((item) => item.document_id !== created.document_id)])
    } catch (error) {
      if (!isCurrentUpload()) return
      if (!isAbortError(error)) setDocumentError(formatUserFacingError(error, { prefix: '文档登记失败' }))
    } finally {
      if (isCurrentUpload()) {
        documentUploadController.current = null
        setDocumentSaving(false)
        setDocumentUploadProgress(null)
      }
    }
  }

  async function enrichPages(documentId, pageNumbers) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) {
      throw new Error('当前账号无文档识别权限。')
    }
    const document = documentDetail?.document_id === documentId
      ? documentDetail
      : (documentPageItems.find((item) => item.document_id === documentId)
        ?? documents.find((item) => item.document_id === documentId))
    if (!document || document.ingest_status !== 'not_started') {
      throw new Error('图谱摄取开始后不可再更改页面识别内容。')
    }
    const orderedPages = [...new Set(pageNumbers)].sort((left, right) => left - right)
    if (!orderedPages.length) throw new Error('请选择至少一个待识别页面。')
    if (!window.confirm(
      `确认将「${document.title || document.file_name}」的 ${orderedPages.length} 页文本和页面图像发送到服务端配置的视觉模型进行 OCR / 图像识别？`,
    )) return null
    const epoch = sessionEpoch.current
    try {
      let lastAccepted = null
      for (let offset = 0; offset < orderedPages.length; offset += MAX_PAGE_ENRICHMENT_BATCH) {
        if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return null
        const batch = orderedPages.slice(offset, offset + MAX_PAGE_ENRICHMENT_BATCH)
        const requestSeq = jobSession.beginEnqueue()
        const accepted = await documentsApi.enrichPages(documentId, batch)
        if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return null
        trackJob(accepted, { page_numbers: batch }, requestSeq)
        lastAccepted = accepted
      }
      return lastAccepted
    } catch (error) {
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return null
      notify('danger', formatUserFacingError(error, { prefix: '页面视觉识别任务提交失败' }))
      throw error
    }
  }

  async function ingestDocument(document) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) {
      notify('danger', '当前账号无文档图谱入库权限。')
      return
    }
    if (ingestSubmittingIds.has(document.document_id) || ingestSubmittingRef.current.has(document.document_id)) return
    const unresolved = document.source_format === 'pdf' ? document.unresolved_pages ?? [] : []
    let allowUnresolved = false
    if (unresolved.length) {
      allowUnresolved = window.confirm(
        `该 PDF 仍有 ${unresolved.length} 页未完成 OCR 或图像识别（页码 ${unresolved.join(', ')}）。\n\n` +
        '这些待识别页中已提取的文字也会写入图谱，尚未识别的内容不纳入。是否仅用已提取的文本继续？',
      )
      if (!allowUnresolved) return
    }
    const epoch = sessionEpoch.current
    // Claim synchronously before the first await so a second click before
    // React re-renders cannot enqueue another ingestion request.
    if (ingestSubmittingIds.has(document.document_id) || ingestSubmittingRef.current.has(document.document_id)) return
    ingestSubmittingRef.current.add(document.document_id)
    setIngestSubmittingIds((current) => new Set(current).add(document.document_id))
    try {
      const requestSeq = jobSession.beginEnqueue()
      const accepted = await documentsApi.ingest(
        document.document_id,
        allowUnresolved,
        makeIdempotencyKey(`ingest-${document.document_id}`),
      )
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      trackJob(accepted, { document_title: document.title || document.file_name }, requestSeq)
    } catch (error) {
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      notify('danger', formatIngestionSubmitFailure(error))
      refreshDocumentsForCurrentView()
    } finally {
      if (isCurrentSessionEpoch(epoch, sessionEpoch.current)) {
        ingestSubmittingRef.current.delete(document.document_id)
        setIngestSubmittingIds((current) => {
          const next = new Set(current)
          next.delete(document.document_id)
          return next
        })
      }
    }
  }

  async function refreshGenerationTasks() {
    const requested = arguments[0] && typeof arguments[0] === 'object'
      ? arguments[0].offset
      : undefined
    const offset = Number.isInteger(requested) && requested >= 0
      ? requested
      : generationTaskPage.offset
    const epoch = sessionEpoch.current
    const key = pageRequestKey({ offset })
    const controller = new AbortController()
    const request = beginRequest(generationTasksRequest.current, {
      sessionEpoch: epoch,
      key,
      controller,
    })
    const isCurrent = () => !controller.signal.aborted && isCurrentRequest(
      generationTasksRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setGenerationTaskState({ loading: true, error: '' })
    try {
      const [tasks, counts] = await Promise.all([
        generationApi.listTasks({ limit: DEFAULT_PAGE_SIZE, offset, signal: controller.signal }),
        samplesApi.counts({}, { signal: controller.signal }),
      ])
      if (!isCurrent()) return
      const metadata = readListMetadata(tasks)
      const records = mergeTaskSampleCounts(tasks, counts?.by_task)
      setGenerationTasks(records)
      setGenerationTaskPage({
        offset,
        total: metadata?.total ?? null,
        nextOffset: metadata?.nextOffset ?? null,
        hasMore: metadata?.hasMore ?? false,
      })
      setGenerationTaskState({ loading: false, error: '' })
    } catch (error) {
      if (!isCurrent() || isAbortError(error)) return
      setGenerationTaskState({ loading: false, error: formatUserFacingError(error, { prefix: '读取任务失败' }) })
    }
  }

  async function loadGenerationTaskPage(offset) {
    return refreshGenerationTasks({ offset })
  }

  async function openGenerationTaskDetails(taskId) {
    const controller = new AbortController()
    const settle = beginGenerationTaskPageRequest(taskId, 0, controller)
    setGenerationTaskDetail({ ...emptyGenerationTaskDetail(), open: true, loading: true, taskId })
    try {
      const [task, samplePageResult] = await Promise.all([
        generationApi.getTask(taskId, { signal: controller.signal }),
        samplesApi.page({ taskId, limit: DEFAULT_PAGE_SIZE, offset: 0 }, { signal: controller.signal }),
      ])
      if (!settle()) return
      setGenerationTaskDetail((current) => current.taskId === taskId
        ? {
            ...current,
            open: true,
            loading: false,
            error: '',
            task,
            samples: normalizeSampleList(samplePageResult?.items),
            total: typeof samplePageResult?.total === 'number' ? samplePageResult.total : null,
            nextOffset: typeof samplePageResult?.next_offset === 'number'
              ? samplePageResult.next_offset
              : null,
          }
        : current)
    } catch (error) {
      if (!settle() || isAbortError(error)) return
      setGenerationTaskDetail((current) => current.taskId === taskId
        ? { ...current, loading: false, error: formatUserFacingError(error, { prefix: '读取任务详情失败' }) }
        : current)
    }
  }

  async function loadMoreGenerationTaskSamples() {
    const { taskId, nextOffset } = generationTaskDetail
    if (!taskId || nextOffset === null || generationTaskDetailRequest.current.active) return
    const controller = new AbortController()
    const settle = beginGenerationTaskPageRequest(taskId, nextOffset, controller)
    setGenerationTaskDetail((current) => ({ ...current, loadingMore: true, error: '' }))
    try {
      const result = await samplesApi.page({
        taskId,
        limit: DEFAULT_PAGE_SIZE,
        offset: nextOffset,
      }, { signal: controller.signal })
      if (!settle()) return
      setGenerationTaskDetail((current) => current.taskId !== taskId ? current : {
        ...current,
        loadingMore: false,
        samples: [...current.samples, ...normalizeSampleList(result?.items)],
        total: typeof result?.total === 'number' ? result.total : current.total,
        nextOffset: typeof result?.next_offset === 'number' ? result.next_offset : null,
      })
    } catch (error) {
      if (!settle() || isAbortError(error)) return
      setGenerationTaskDetail((current) => current.taskId === taskId
        ? { ...current, loadingMore: false, error: formatUserFacingError(error, { prefix: '读取更多样本失败' }) }
        : current)
    }
  }

  function beginGenerationTaskPageRequest(taskId, offset, controller = null) {
    const key = pageRequestKey({ taskId, offset })
    const state = generationTaskDetailRequest.current
    const request = beginRequest(state, { sessionEpoch: sessionEpoch.current, key, controller })
    return () => settleRequest(state, request, { sessionEpoch: sessionEpoch.current, key })
  }

  function closeGenerationTaskDetails() {
    invalidateRequest(generationTaskDetailRequest.current)
    setGenerationTaskDetail(emptyGenerationTaskDetail())
  }

  async function createGenerationTask(event) {
    event.preventDefault()
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) {
      setGenerationError('当前账号无生成任务权限。')
      return
    }
    const form = new FormData(event.currentTarget)
    const template = publishedTemplates.find((item) => `${item.template_id}:${item.version}` === generationTemplateKey)
    const graphScope = String(form.get('graph_scope') ?? '').trim()
    const questionCount = Number(form.get('question_count'))
    const coverageGoals = String(form.get('coverage_goals') ?? '').split('\n').map((line) => line.trim()).filter(Boolean)
    const thinkTemplate = String(form.get('think_template') ?? '').trim()
    const thinkTemplateVersion = String(form.get('think_template_version') ?? '').trim()
    const answerTemplate = String(form.get('answer_template') ?? '').trim()
    const answerTemplateVersion = String(form.get('answer_template_version') ?? '').trim()
    if (!template || !graphScope || !Number.isInteger(questionCount) || questionCount < 1 || questionCount > 50) {
      setGenerationError('选择已发布场景、填写图谱范围，并将问题数量设为 1 至 50。')
      return
    }
    const graphScopeError = textLimitError(graphScope, { label: '图谱范围 ID', max: GRAPH_SCOPE_MAX_LENGTH })
    if (graphScopeError) {
      setGenerationError(graphScopeError)
      return
    }
    const includeThinkValue = generationIncludeThink
    const thinkTemplateRef = includeThinkValue && selectedGenerationThinkTemplate
      ? { template_id: selectedGenerationThinkTemplate.template_id, version: selectedGenerationThinkTemplate.version }
      : null
    const answerTemplateRef = selectedGenerationAnswerTemplate
      ? { template_id: selectedGenerationAnswerTemplate.template_id, version: selectedGenerationAnswerTemplate.version }
      : null
    const requiredThinkFieldsMissing = !thinkTemplateRef && (!thinkTemplate || !thinkTemplateVersion)
    const requiredAnswerFieldsMissing = !answerTemplateRef && (!answerTemplate || !answerTemplateVersion)
    if (
      !coverageGoals.length
      || (includeThinkValue && requiredThinkFieldsMissing)
      || requiredAnswerFieldsMissing
    ) {
      setGenerationError(includeThinkValue
        ? '请选择已发布模板，或填写至少一个覆盖目标以及带版本号的思维过程和答案模板。'
        : '请选择已发布模板，或填写至少一个覆盖目标以及带版本号的答案模板。')
      return
    }
    if (coverageGoals.length > questionCount) {
      setGenerationError('问题数量必须不少于覆盖目标数量，确保每个目标都有生成预算。')
      return
    }
    const scenarioInstanceState = syncScenarioInstanceFormState(
      scenarioInstanceFormState,
      scenarioTemplateKey(template),
    )
    let scenarioInstanceRequest
    let scenarioInstanceChanges = []
    try {
      scenarioInstanceRequest = buildScenarioInstanceRequest({
        template,
        graphScope,
        draft: scenarioInstanceState.draft,
      })
      scenarioInstanceChanges = diffScenarioInstance(template, {
        inputParameters: scenarioInstanceRequest.input_parameters,
        overrides: scenarioInstanceRequest.overrides,
      })
    } catch (error) {
      setGenerationError(formatUserFacingError(error, { prefix: '实例参数或覆盖无效' }))
      return
    }
    let generationRequest
    let coverageIteration = null
    if (generationCoverageIteration) {
      try {
        coverageIteration = buildCoverageIterationRequest({
          maxRoundsPerGoal: form.get('coverage_max_rounds'),
          coverageThresholdPercent: form.get('coverage_threshold_percent'),
          maxCandidateAttempts: String(form.get('coverage_max_attempts') ?? '').trim(),
        })
      } catch (error) {
        setGenerationError(formatUserFacingError(error))
        return
      }
    }
    let multiTurnSteps = []
    let multiTurnTools = []
    let multiTurnAssistantTurns = 2
    let clarificationTriggers = []
    const decisionChainId = String(form.get('decision_chain_id') ?? '').trim()
    const decisionChainVersion = String(form.get('decision_chain_version') ?? '').trim()
    const scenarioChainPairId = String(form.get('scenario_chain_pair_id') ?? '').trim()
    if (generationMultiTurn) {
      try {
        multiTurnAssistantTurns = Number(form.get('multi_turn_assistant_turns') ?? 2)
        multiTurnSteps = parseMultiTurnJsonField(form.get('multi_turn_steps'), {
          label: '多轮步骤 JSON',
        })
        multiTurnTools = parseMultiTurnJsonField(form.get('multi_turn_tools'), {
          label: '模拟工具声明 JSON',
        })
        if (generationClarification) {
          clarificationTriggers = parseMultiTurnJsonField(form.get('clarification_triggers'), {
            label: '澄清触发规则 JSON',
          })
        }
      } catch (error) {
        setGenerationError(formatUserFacingError(error))
        return
      }
    }
    try {
      generationRequest = buildGenerationTaskRequest({
        questionCount,
        coverageGoals,
        thinkTemplate: includeThinkValue ? thinkTemplate : '',
        thinkTemplateVersion: includeThinkValue ? thinkTemplateVersion : '',
        thinkTemplateRef,
        answerTemplate,
        answerTemplateVersion,
        answerTemplateRef,
        instruction: String(form.get('instruction') ?? '').trim(),
        includeThink: includeThinkValue,
        coverageIteration,
        outputMode: generationMultiTurn ? 'multi_turn' : 'single_turn',
        multiTurnAssistantTurns,
        clarificationEnabled: generationMultiTurn && generationClarification,
        clarificationTriggers,
        multiTurnSteps,
        multiTurnTools,
        decisionChainId,
        decisionChainVersion: decisionChainVersion === '' ? null : decisionChainVersion,
        scenarioChainPairId,
      })
    } catch (error) {
      setGenerationError(formatUserFacingError(error))
      return
    }
    const submissionPayload = {
      scenario: scenarioInstanceRequest,
      generation: generationRequest,
    }
    const submissionSignature = stableIdempotencyKey('generation-submission', submissionPayload)
    const modeDescription = generationMultiTurn ? '多轮训练样本' : '单轮训练样本'
    if (!window.confirm(
      `即将基于已发布的场景「${template.name} v${template.version}」创建不可变快照，并在图谱范围「${graphScope}」内调用已配置的外部模型生成 ${questionCount} 条${modeDescription}。` +
      (scenarioInstanceChanges.length ? `\n\n实例将保存 ${scenarioInstanceChanges.length} 项字段差异。` : '') +
      '\n\n请确认所选场景和图谱范围正确。',
    )) return

    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(generationOperation.current, epoch)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      generationOperation.current,
      operation,
      sessionEpoch.current,
    )
    setGenerationSaving(true)
    setGenerationError('')
    setGenerationFailure(null)
    setGenerationResult(null)
    generationSnapshotRequest.current += 1
    setGenerationSnapshotState({ loading: false, error: '' })
    generationInstantiationRequest.current += 1
    setGenerationInstantiationState({ loading: false, error: '' })
    let task
    try {
      let snapshotPromise = generationSnapshots.current.get(submissionSignature)
      if (!snapshotPromise) {
        snapshotPromise = generationApi.createScenarioSnapshot(scenarioInstanceRequest)
        if (generationSnapshots.current.size >= 20) {
          const oldest = generationSnapshots.current.keys().next().value
          if (oldest !== undefined) generationSnapshots.current.delete(oldest)
        }
        generationSnapshots.current.set(submissionSignature, snapshotPromise)
        snapshotPromise.catch(() => {
          if (generationSnapshots.current.get(submissionSignature) === snapshotPromise) {
            generationSnapshots.current.delete(submissionSignature)
          }
        })
      }
      const snapshot = await snapshotPromise
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      if (!isCurrentOperation()) return
      const taskIdempotencyKey = stableIdempotencyKey('generation-task', {
        task_type: 'dataset_generation',
        scenario_id: snapshot.scenario_id,
        scenario_snapshot_version: snapshot.snapshot_version,
        graph_scope: graphScope,
        request: generationRequest,
      })
      task = await generationApi.createTask({
        task_type: 'dataset_generation',
        scenario_id: snapshot.scenario_id,
        scenario_snapshot_version: snapshot.snapshot_version,
        graph_scope: graphScope,
        idempotency_key: taskIdempotencyKey,
      })
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      if (!isCurrentOperation()) return
      setGenerationTasks((current) => [{ ...task, sampleCount: 0 }, ...current.filter((item) => item.task_id !== task.task_id)])
      const requestSeq = jobSession.beginEnqueue()
      const accepted = await generationApi.generate(task.task_id, {
        scenario_id: snapshot.scenario_id,
        scenario_snapshot_version: snapshot.snapshot_version,
        ...generationRequest,
      }, stableIdempotencyKey(`generation-${task.task_id}`, generationRequest))
      // The enqueue succeeded (or replayed an idempotent job), so this
      // snapshot is no longer an uncertain retry. Release it so a later
      // intentional submission of the same form creates a new snapshot/task
      // instead of replaying this one forever.
      if (generationSnapshots.current.get(submissionSignature) === snapshotPromise) {
        generationSnapshots.current.delete(submissionSignature)
      }
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      if (!isCurrentOperation()) return
      trackJob(accepted, { snapshot, graphScope }, requestSeq)
    } catch (error) {
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      if (!isCurrentOperation()) return
      setGenerationError(task
        ? `任务 ${task.task_id} 已创建，但生成未完成：${formatUserFacingError(error)} 可刷新任务列表查看服务端状态。`
        : formatUserFacingError(error, { prefix: '创建场景快照或任务失败' }))
      if (task) await refreshGenerationTasks()
    } finally {
      if (settleDialogOperation(generationOperation.current, operation, sessionEpoch.current)) {
        if (isCurrentSessionEpoch(epoch, sessionEpoch.current)) setGenerationSaving(false)
      }
    }
  }

  async function reloadSamples() {
    const epoch = sessionEpoch.current
    exportPreviewRequest.current += 1
    const previewController = exportPreviewController.current
    exportPreviewController.current = null
    if (previewController && !previewController.signal.aborted) {
      try { previewController.abort() } catch { /* best effort */ }
    }
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '', cancelled: false })
    if (page === 'review') {
      // Re-read the window the reviewer already had open, capped at the page
      // endpoint's maximum, so a write does not silently jump back to page one.
      await loadSamplePage({
        append: false,
        refreshCount: Math.min(Math.max(reviewSamples.length, DEFAULT_PAGE_SIZE), 200),
      })
      return
    }
    return reloadExportOptions()
  }

  async function reloadExportOptions() {
    const epoch = sessionEpoch.current
    const key = 'export-options'
    const controller = new AbortController()
    const request = beginRequest(sampleListRequest.current, { sessionEpoch: epoch, key, controller })
    if (!request) return null
    const isCurrent = () => !controller.signal.aborted && isCurrentRequest(
      sampleListRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setExportOptionsState({ loading: true, error: '' })
    try {
      const result = await datasetsApi.exportOptions({
        limit: EXPORT_OPTION_LIMIT,
        signal: controller.signal,
      })
      if (!isCurrent()) return null
      setExportOptions(normalizeExportFilterOptions(result))
      setExportOptionsState({ loading: false, error: '' })
      return result
    } catch (error) {
      if (isCurrent() && !isAbortError(error)) {
        setExportOptionsState({
          loading: false,
          error: formatUserFacingError(error, { prefix: '读取导出筛选聚合失败' }),
        })
      }
      return null
    }
  }

  function updateCandidate(index, key, value) {
    setCandidateInputs((current) => current.map((candidate, candidateIndex) =>
      candidateIndex === index ? { ...candidate, [key]: value } : candidate))
  }

  async function scoreSelectedSample(event) {
    event.preventDefault()
    if (!selectedSample || !isSelectedSampleDetailReady(selectedSample, selectedSampleId, sampleDetailState)) return
    if (!getWorkspaceCapabilities(identity?.roles ?? []).teacherScoring) {
      setScoreError('当前账号无教师评分权限。')
      return
    }
    const sampleId = typeof selectedSample.sample_id === 'string' ? selectedSample.sample_id : ''
    if (!sampleId) {
      setScoreError('样本缺少有效标识，无法评分。')
      return
    }
    const form = new FormData(event.currentTarget)
    let dimensions
    let weights
    try {
      dimensions = JSON.parse(String(form.get('dimensions') ?? '{}'))
      weights = JSON.parse(String(form.get('weights') ?? '{}'))
      if (!dimensions || Array.isArray(dimensions) || typeof dimensions !== 'object' || !Object.keys(dimensions).length) {
        throw new Error('维度应为至少包含一项的 JSON 对象')
      }
      if (!weights || Array.isArray(weights) || typeof weights !== 'object') throw new Error('权重应为 JSON 对象')
    } catch (error) {
      setScoreError(formatUserFacingError(error, { prefix: '评分标准格式无效' }))
      return
    }
    const candidates = candidateInputs.map((candidate) => ({
      completion_id: candidate.completion_id.trim(),
      answer: candidate.answer.trim(),
      ...(candidate.think.trim() ? { think: candidate.think.trim() } : {}),
    }))
    const minimumScoreValue = String(form.get('minimum_score') ?? '').trim()
    const minimumScore = minimumScoreValue ? Number(minimumScoreValue) : undefined
    if (candidates.length < 2 || candidates.length > 20 || candidates.some((candidate) => !candidate.completion_id || !candidate.answer)) {
      setScoreError('需要 2 至 20 个候选项，且每项都要有唯一 ID 和答案。')
      return
    }
    const candidateLimitError = scoringCandidatesLimitError(candidates)
    if (candidateLimitError) {
      setScoreError(candidateLimitError)
      return
    }
    const rubricError = rubricLimitError({
      version: String(form.get('rubric_version') ?? ''),
      dimensions,
      weights,
      minimumScore,
    })
    if (rubricError) {
      setScoreError(rubricError)
      return
    }
    if (new Set(candidates.map((candidate) => candidate.completion_id)).size !== candidates.length) {
      setScoreError('候选 ID 必须唯一。')
      return
    }
    if (minimumScore !== undefined && (!Number.isFinite(minimumScore) || minimumScore < 0 || minimumScore > 1)) {
      setScoreError('最低分必须在 0 至 1 之间。')
      return
    }
    if (!window.confirm('将问题、场景、证据、评分标准和候选答案发送给服务端配置的教师奖励模型。确认用于离线评分？')) return
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(sampleScoreOperation.current, epoch)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      sampleScoreOperation.current,
      operation,
      sessionEpoch.current,
    )
    const detailToken = sampleDetailRequest.current
    const requestId = ++sampleScoreRequest.current
    const controller = new AbortController()
    const previousController = sampleScoreController.current
    if (previousController && !previousController.signal.aborted) {
      try { previousController.abort() } catch { /* best effort */ }
    }
    sampleScoreController.current = controller
    const payload = {
      rubric: {
        version: String(form.get('rubric_version') ?? '').trim(),
        dimensions,
        ...(Object.keys(weights).length ? { weights } : {}),
        ...(minimumScore !== undefined ? { minimum_score: minimumScore } : {}),
      },
      candidates,
    }
    const signature = JSON.stringify([sampleId, payload])
    let idempotencyKey = sampleScoreIdempotency.current.signature === signature
      ? sampleScoreIdempotency.current.key
      : ''
    if (!idempotencyKey) {
      idempotencyKey = makeIdempotencyKey(`score-${sampleId}`)
      sampleScoreIdempotency.current = { signature, key: idempotencyKey }
    }
    setScoreCancelled(false)
    setScoreSaving(true)
    setScoreError('')
    try {
      const result = await samplesApi.score(sampleId, payload, {
        signal: controller.signal,
        idempotencyKey,
      })
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentOperation()) return
      if (sampleDetailRequest.current === detailToken && sampleScoreRequest.current === requestId) {
        const sample = normalizeSample(result)
        setSelectedSample(sample)
        setCandidateInputs(sample.completions.map(({ completion_id, answer, think }) => ({ completion_id, answer, think: think ?? '' })))
        setPreferenceSelection(createEmptyPreferenceSelection())
        sampleScoreIdempotency.current = { signature: '', key: '' }
        await reloadSamples()
      }
    } catch (error) {
      if (
        sessionEpoch.current !== epoch
        || !isCurrentOperation()
        || sampleDetailRequest.current !== detailToken
        || sampleScoreRequest.current !== requestId
      ) return
      if (isAbortError(error)) {
        setScoreCancelled(true)
        setScoreSaving(false)
        return
      }
      setScoreError(formatUserFacingError(error, { prefix: '评分失败' }))
    } finally {
      if (settleDialogOperation(sampleScoreOperation.current, operation, sessionEpoch.current)
        && sampleScoreRequest.current === requestId) {
        if (sampleScoreController.current === controller) {
          sampleScoreController.current = null
        }
        setScoreSaving(false)
      }
    }
  }

  function cancelSampleScore() {
    const controller = sampleScoreController.current
    invalidateDialogOperation(sampleScoreOperation.current)
    sampleScoreRequest.current += 1
    sampleScoreController.current = null
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
    setScoreError('')
    setScoreSaving(false)
    setScoreCancelled(true)
  }

  async function submitSampleReview(status) {
    if (!selectedSample || !isSelectedSampleDetailReady(selectedSample, selectedSampleId, sampleDetailState)) return
    if (!getWorkspaceCapabilities(identity?.roles ?? []).sampleReview) {
      setReviewError('当前账号无样本审核权限。')
      return
    }
    const sampleId = typeof selectedSample.sample_id === 'string' ? selectedSample.sample_id : ''
    if (!sampleId) {
      setReviewError('样本缺少有效标识，无法审核。')
      return
    }
    const actionLabel = status === 'approved' ? '批准并允许进入合规导出候选集' : '拒绝样本'
    let values
    try {
      values = buildSampleReviewUpdate({
        status,
        reason: reviewReason,
        chosen: preferenceSelection.chosen,
        rejected: preferenceSelection.rejected,
        completions: selectedSample.completions ?? [],
      })
    } catch (error) {
      setReviewError(formatUserFacingError(error, { prefix: '审核提交失败' }))
      return
    }
    const preferenceNote = values.chosen ? `（含 DPO 偏好对：${preferenceSelection.chosen} → ${preferenceSelection.rejected}）` : ''
    if (!window.confirm(`确认${actionLabel}${preferenceNote}？操作将写入审核状态并保留样本的证据与来源信息。`)) return
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(sampleReviewOperation.current, epoch)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      sampleReviewOperation.current,
      operation,
      sessionEpoch.current,
    )
    const detailToken = sampleDetailRequest.current
    setReviewSaving(true)
    setReviewError('')
    try {
      const result = await samplesApi.review(sampleId, values)
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentOperation()) return
      if (sampleDetailRequest.current === detailToken) {
        const sample = normalizeSample(result)
        setSelectedSample(sample)
        setReviewReason('')
        setPreferenceSelection(createEmptyPreferenceSelection())
        await reloadSamples()
      }
    } catch (error) {
      if (sessionEpoch.current === epoch && isCurrentOperation() && sampleDetailRequest.current === detailToken) {
        setReviewError(formatUserFacingError(error, { prefix: '审核提交失败' }))
      }
    } finally {
      if (settleDialogOperation(sampleReviewOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setReviewSaving(false)
      }
    }
  }

  function resetBatchReviewSelection() {
    // Never drop the run owner while a write is in flight: the loop keeps the
    // owner until that call settles, then reports its outcome and remainder.
    if (batchReviewRun.current) {
      batchReviewRun.current.cancelled = true
      setBatchReviewSelection(new Map())
      return
    }
    setBatchReviewSelection(new Map())
    setBatchReviewState(createEmptyBatchReviewState())
  }

  async function submitBatchReview(action) {
    // Synchronous fences: a second click in the same tick must never start a
    // second serial loop, and rows from an unloaded or superseded window must
    // never become writes.
    if (batchReviewRun.current || !batchReviewWindowAcceptsInput()) return
    const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
    if (!capabilities.sampleReview) {
      setBatchReviewState((current) => ({ ...current, error: '当前账号无样本审核权限。' }))
      return
    }
    const targets = batchReviewTargets(batchReviewSelection, visibleReviewSamples, reviewTokens)
    if (!targets.length) return
    const reason = batchReviewReason.trim()
    if (action === 'rejected' && !reason) {
      setBatchReviewState((current) => ({ ...current, error: '批量拒绝必须填写原因。' }))
      return
    }
    const actionLabel = action === 'approved' ? '批量批准' : '批量拒绝'
    if (!window.confirm(`${actionLabel} ${targets.length} 条样本？每条样本独立提交并记录审计；失败、无权限或结果未知的条目不会自动重试。`)) return
    const run = {
      epoch: sessionEpoch.current,
      page: pageRef.current,
      cancelled: false,
      suppressPublish: false,
      outcomes: [],
    }
    batchReviewRun.current = run
    setBatchReviewState({ running: true, action, error: '', outcomes: [], summary: null })
    const sameEpoch = () => isCurrentSessionEpoch(run.epoch, sessionEpoch.current)
    // A rejection is the only review that stores a reason; a batch approval
    // never sets a DPO pair, so the server would ignore one.
    const values = action === 'rejected'
      ? { status: 'rejected', reason }
      : { status: 'approved' }
    let remaining = 0
    for (let index = 0; index < targets.length; index += 1) {
      // The owner can be dropped by a workspace reset while a call is in
      // flight; a cancelled window must never start the next write either.
      if (batchReviewRun.current !== run || run.cancelled || !sameEpoch()) {
        remaining = targets.length - index
        break
      }
      const target = targets[index]
      try {
        // Reuse the exact single-sample PATCH once per selected row, serially,
        // with the token captured when the row was selected.
        await samplesApi.review(target.sampleId, values, {
          ifMatch: `"${target.token}"`,
        })
        if (!sameEpoch()) {
          run.suppressPublish = true
          remaining = targets.length - index - 1
          break
        }
        run.outcomes.push({
          sampleId: target.sampleId,
          result: 'completed',
          message: '',
          ...(action === 'rejected' ? { reason } : {}),
        })
      } catch (error) {
        const outcome = classifyBatchReviewError(error)
        if (!sameEpoch()) {
          run.suppressPublish = true
          remaining = targets.length - index - 1
          break
        }
        run.outcomes.push({
          sampleId: target.sampleId,
          result: outcome,
          message: formatUserFacingError(error, { prefix: '审核提交失败' }),
        })
        // A lost session stops the loop: no result may be published and no
        // further write may be sent. A 403 also stops the writes, but it only
        // denies this action: the settled outcomes are still reported and
        // reconciled. An unknown write outcome also stops, because a retry
        // could duplicate a committed review.
        if (outcome === 'unauthorized') {
          if (Number(error?.status) === 401) run.suppressPublish = true
          remaining = targets.length - index - 1
          break
        }
        if (outcome === 'unknown') {
          remaining = targets.length - index - 1
          break
        }
      }
      if (run.cancelled) {
        remaining = targets.length - index - 1
        break
      }
    }
    // The in-flight write has settled; release the owner exactly once. A
    // workspace reset (logout) may already have dropped it: then this run is
    // abandoned and must not publish anything.
    const ownsOperation = batchReviewRun.current === run
    if (ownsOperation) batchReviewRun.current = null
    // A new epoch (logout, 401, login) owns a fresh workspace: this run must
    // not publish results, clear its selection or reload its list.
    if (!ownsOperation || !sameEpoch() || run.suppressPublish) return
    setBatchReviewSelection(new Map())
    setBatchReviewState({
      running: false,
      action,
      error: '',
      outcomes: run.outcomes,
      summary: summarizeBatchReviewOutcomes(run.outcomes, remaining),
    })
    // Reconcile the detail that is open now, not the one captured at start.
    const liveSelectedSampleId = selectedSampleIdRef.current
    if (
      pageRef.current === 'review'
      && liveSelectedSampleId
      && run.outcomes.some((outcome) => outcome.sampleId === liveSelectedSampleId)
    ) {
      setSampleDetailReload((current) => current + 1)
    }
    // A cancelled run must not reload the window it started from: the filter
    // or navigation already owns a newer one. It still reports what was sent.
    if (!run.cancelled && pageRef.current === 'review') await reloadSamples()
  }

  function clearExportPreflight() {
    exportPreviewRequest.current += 1
    const controller = exportPreviewController.current
    exportPreviewController.current = null
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
    const activeExport = exportController.current
    invalidateDialogOperation(exportOperation.current)
    exportController.current = null
    if (activeExport && !activeExport.signal.aborted) {
      try { activeExport.abort() } catch { /* best effort */ }
    }
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '', cancelled: false })
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '', cancelled: false })
  }

  function changeExportFilter(setter, value) {
    setter(value)
    clearExportPreflight()
  }

  function currentDatasetExportRequest() {
    return buildDatasetExportRequest({
      format: exportFormat,
      includeThink,
      instruction: exportInstruction,
      trainerOnly: exportTrainerOnly,
      taskId: exportTaskId,
      sampleIds: exportSampleIds,
      scenarioSnapshotKey: exportScenarioSnapshotKey,
      coverageUnits: exportCoverageUnits,
      corpusIds: exportCorpusIds,
      graphScopes: exportGraphScopes,
    })
  }

  async function exportDataset(event) {
    event.preventDefault()
    if (!getWorkspaceCapabilities(identity?.roles ?? []).exportPreview) {
      setExportState({ loading: false, error: '当前账号无数据集导出权限。', fileName: '', schemaVersion: '' })
      return
    }
    const request = currentDatasetExportRequest()
    const currentPreview = selectCurrentExportPreview(exportPreview, request)
    if (!currentPreview) {
      setExportState({ loading: false, error: '请先对当前筛选运行服务端预检。', fileName: '', schemaVersion: '' })
      return
    }
    const availability = resolveDatasetExportAvailability(currentPreview)
    if (!availability.canDownload) {
      setExportState({ loading: false, error: availability.description, fileName: '', schemaVersion: '' })
      return
    }
    const thinkBehavior = ['alpaca', 'sharegpt', 'llamafactory_sft', 'llamafactory_dpo'].includes(exportFormat)
      ? (includeThink ? '包含已配置的 think 内容' : '跳过 think 步骤，不导出 think 内容')
      : '所选格式由服务端按其 schema 处理 think 字段'
    const trainerOnlyBehavior = exportTrainerOnly && ['llamafactory_sft', 'llamafactory_dpo'].includes(exportFormat)
      ? '\n下载的是仅训练列副本（去除 metadata_json，不脱敏训练文本）；规范包仍会保存在导出历史。'
      : ''
    if (!window.confirm(
      `将请求导出 ${currentPreview.eligible_sample_count} 条已批准样本，格式为 ${exportFormat}，${thinkBehavior}。${trainerOnlyBehavior}\n\n` +
      '服务端会再次校验审核状态、来源证据和 schema。继续下载？',
    )) return
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(exportOperation.current, epoch)
    if (!operation) return
    const isCurrentOperation = () => isCurrentDialogOperation(
      exportOperation.current,
      operation,
      sessionEpoch.current,
    )
    const controller = new AbortController()
    const previousController = exportController.current
    if (previousController && !previousController.signal.aborted) {
      try { previousController.abort() } catch { /* best effort */ }
    }
    exportController.current = controller
    const isCurrentExport = () => sessionEpoch.current === epoch
      && pageRef.current === 'exports'
      && exportController.current === controller
      && !controller.signal.aborted
      && isCurrentOperation()
    setExportState({ loading: true, error: '', fileName: '', schemaVersion: '', cancelled: false })
    try {
      const result = await datasetsApi.export(request, { signal: controller.signal })
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentExport()) return
      const url = URL.createObjectURL(result.blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = result.fileName
      document.body.append(anchor)
      anchor.click()
      anchor.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
      setExportState({
        loading: false,
        error: '',
        fileName: result.fileName,
        schemaVersion: result.schemaVersion,
        artifactKind: result.artifactKind,
        projectionSchemaVersion: result.projectionSchemaVersion,
        exportId: result.exportId,
      })
      await reloadExportHistory()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentExport()) return
      if (isAbortError(error)) {
        setExportState({
          loading: false,
          error: '',
          fileName: '',
          schemaVersion: '',
          cancelled: true,
        })
        return
      }
      setExportState({
        loading: false,
        error: formatExportFailure(error, 'export'),
        fileName: '',
        schemaVersion: '',
        cancelled: false,
      })
    } finally {
      if (exportController.current === controller) {
        exportController.current = null
      }
      settleDialogOperation(exportOperation.current, operation, sessionEpoch.current)
    }
  }

  function cancelDatasetExport() {
    const controller = exportController.current
    invalidateDialogOperation(exportOperation.current)
    exportController.current = null
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
    setExportState({
      loading: false,
      error: '',
      fileName: '',
      schemaVersion: '',
      cancelled: true,
    })
    if (pageRef.current === 'exports') void reloadExportHistory()
  }

  async function previewDatasetExport() {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).exportPreview) {
      setExportPreviewState({ loading: false, error: '当前账号无数据集导出权限。', cancelled: false })
      return
    }
    if (exportPreviewController.current) return
    const epoch = sessionEpoch.current
    const controller = new AbortController()
    const previousController = exportPreviewController.current
    if (previousController && !previousController.signal.aborted) {
      try { previousController.abort() } catch { /* best effort */ }
    }
    exportPreviewController.current = controller
    const requestId = ++exportPreviewRequest.current
    let request
    try {
      request = currentDatasetExportRequest()
    } catch (error) {
      exportPreviewController.current = null
      setExportPreviewState({ loading: false, error: formatExportPreparationFailure(error), cancelled: false })
      return
    }
    const requestKey = JSON.stringify(request)
    const isCurrentPreview = () => sessionEpoch.current === epoch
      && pageRef.current === 'exports'
      && exportPreviewRequest.current === requestId
      && exportPreviewController.current === controller
      && !controller.signal.aborted
    setExportPreview(null)
    setExportPreviewState({ loading: true, error: '', cancelled: false })
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '', cancelled: false })
    try {
      const result = await datasetsApi.preview(request, { signal: controller.signal })
      if (!isCurrentPreview()) return
      setExportPreview({ ...result, requestKey })
      setExportPreviewState({ loading: false, error: '', cancelled: false })
    } catch (error) {
      if (!isCurrentPreview()) return
      if (isAbortError(error)) {
        setExportPreviewState({ loading: false, error: '', cancelled: true })
        return
      }
      setExportPreviewState({ loading: false, error: formatExportFailure(error, 'preview'), cancelled: false })
    } finally {
      if (exportPreviewController.current === controller) {
        exportPreviewController.current = null
      }
    }
  }

  function cancelDatasetExportPreview() {
    const controller = exportPreviewController.current
    exportPreviewRequest.current += 1
    exportPreviewController.current = null
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
    setExportPreviewState({ loading: false, error: '', cancelled: true })
  }

  function beginExportHistoryAction(exportId) {
    const epoch = sessionEpoch.current
    const token = beginRequest(exportHistoryAction.current, { sessionEpoch: epoch, key: exportId })
    setExportHistoryState((current) => ({ ...current, error: '', actionId: exportId }))
    return { token, epoch, exportId }
  }

  function isCurrentExportHistoryAction(action) {
    return Boolean(action && action.epoch === sessionEpoch.current && isCurrentRequest(
      exportHistoryAction.current,
      action.token,
      { sessionEpoch: action.epoch, key: action.exportId },
    ))
  }

  function settleExportHistoryAction(action) {
    if (!isCurrentExportHistoryAction(action)) return false
    setExportHistoryState((current) => ({ ...current, actionId: '' }))
    return true
  }

  async function reloadExportHistory({ offset = exportHistoryPage.offset, isCancelled = () => false } = {}) {
    const epoch = sessionEpoch.current
    const key = pageRequestKey({ offset })
    const controller = new AbortController()
    const request = beginRequest(exportHistoryRequest.current, { sessionEpoch: epoch, key, controller })
    if (!request) return null
    setExportHistoryState((current) => ({ ...current, loading: true, refreshError: '' }))
    const isCurrent = () => !isCancelled() && isCurrentRequest(
      exportHistoryRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    try {
      // One extra record proves whether older history exists; the page never
      // silently stops at the requested size.
      const result = await datasetsApi.listExports({
        limit: probePageSize(EXPORT_HISTORY_PAGE_SIZE),
        offset,
      }, { signal: controller.signal })
      if (!isCurrent()) return null
      const { items, hasMore } = splitProbedPage(result, EXPORT_HISTORY_PAGE_SIZE)
      setExportHistory(items)
      setExportHistoryPage({ offset, hasMore })
      setExportHistoryState((current) => ({ ...current, loading: false, refreshError: '' }))
      return items
    } catch (error) {
      if (isCurrent()) {
        setExportHistoryState((current) => ({
          ...current,
          loading: false,
          refreshError: formatUserFacingError(error),
        }))
      }
      return null
    }
  }

  async function downloadExportRecord(manifest) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).exportDownload) {
      setExportHistoryState((current) => ({ ...current, error: '当前账号无导出下载权限。' }))
      return
    }
    const activeAction = exportHistoryAction.current.active
    if (
      activeAction
      && activeAction.sessionEpoch === sessionEpoch.current
      && activeAction.key === manifest.export_id
    ) return
    const action = beginExportHistoryAction(manifest.export_id)
    try {
      const result = await datasetsApi.downloadExport(manifest.export_id)
      // A newer row action owns the shared busy/error state, but a completed
      // download for this session should still be delivered to the user.
      if (action.epoch !== sessionEpoch.current) return
      const url = URL.createObjectURL(result.blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = result.fileName || manifest.file_name
      document.body.append(anchor)
      anchor.click()
      anchor.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (error) {
      if (isCurrentExportHistoryAction(action)) {
        setExportHistoryState((current) => ({ ...current, error: formatUserFacingError(error, { prefix: '导出下载失败' }) }))
      }
    } finally {
      settleExportHistoryAction(action)
    }
  }

  function openExportRevoke(manifest) {
    // A reopened dialog supersedes any previous revoke operation so its late
    // settlement cannot close this dialog or reset its saving flag. Shared row
    // action state is left to its own token: it may belong to a newer download.
    invalidateDialogOperation(exportRevokeOperation.current)
    setExportRevokeSaving(false)
    setExportRevokeTarget(manifest)
    setExportRevokeReason('')
    setExportRevokeError('')
  }

  async function revokeExportRecord(event) {
    event.preventDefault()
    const target = exportRevokeTarget
    const reason = exportRevokeReason.trim()
    if (!target || !reason) return
    if (!getWorkspaceCapabilities(identity?.roles ?? []).exportRevoke) {
      setExportRevokeError('当前账号无撤销导出权限。')
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(exportRevokeOperation.current, epoch)
    if (!operation) return
    const isCurrentRevoke = () => isCurrentDialogOperation(
      exportRevokeOperation.current,
      operation,
      sessionEpoch.current,
    )
    const action = beginExportHistoryAction(target.export_id)
    setExportRevokeSaving(true)
    setExportRevokeError('')
    let revoked = false
    try {
      await datasetsApi.revokeExport(target.export_id, reason)
      if (!isCurrentRevoke()) return
      setExportRevokeTarget(null)
      setExportRevokeReason('')
      revoked = true
    } catch (error) {
      if (isCurrentRevoke()) setExportRevokeError(formatUserFacingError(error, { prefix: '撤销导出失败' }))
    } finally {
      if (settleDialogOperation(exportRevokeOperation.current, operation, sessionEpoch.current)) {
        setExportRevokeSaving(false)
      }
      settleExportHistoryAction(action)
    }
    if (revoked) await reloadExportHistory()
  }

  async function login(event) {
    event.preventDefault()
    const formData = new FormData(event.currentTarget)
    const username = String(formData.get('username') ?? '').trim()
    const password = String(formData.get('password') ?? '')
    const limitError = textLimitError(username, { label: '用户名', min: 1, max: USERNAME_MAX_LENGTH })
      || textLimitError(password, { label: '密码', min: 1, max: PASSWORD_MAX_LENGTH })
    if (limitError) {
      setLoginError(limitError)
      return
    }
    const epoch = ++sessionEpoch.current
    setLoginSaving(true)
    setLoginError('')
    let result
    try {
      result = await authApi.login(username, password, {
        shouldApply: () => sessionEpoch.current === epoch,
      })
    } catch (error) {
      if (sessionEpoch.current === epoch) setLoginError(formatLoginFailure(error))
      return
    } finally {
      if (sessionEpoch.current === epoch) setLoginSaving(false)
    }
    if (sessionEpoch.current !== epoch || !result) return
    resetPrivateWorkspaceState()
    setIdentity(normalizeIdentity(result))
    setTokenPresent(true)
    setAuthVerificationError('')
    setLoginOpen(false)
  }

  function openUserForm(user = null) {
    if (user && !user.mutationSafe) {
      setUsersState((current) => ({ ...current, error: '该账户记录字段不完整，只能查看，无法编辑。' }))
      return
    }
    invalidateDialogOperation(userSaveOperation.current)
    if (!userToggleOperation.current.active) setUserSaving(false)
    setUserDialog(user ? {
      ...user,
      roles: normalizeRoleList(user.roles),
      corpus_ids: Array.isArray(user.corpus_ids) ? user.corpus_ids : null,
      graph_scopes: Array.isArray(user.graph_scopes) ? user.graph_scopes : null,
    } : {
      username: '',
      roles: newUserDialogRoles(),
      corpus_ids: null,
      graph_scopes: null,
    })
    setUserError('')
  }

  async function saveUser(event) {
    event.preventDefault()
    if (resolveSettingsAccess(identity) !== 'granted') {
      setUserError('当前账号无用户管理权限。')
      return
    }
    const editingUserId = typeof userDialog?.user_id === 'string' ? userDialog.user_id.trim() : ''
    if (userDialog?.user_id !== undefined && !editingUserId) {
      setUserError('账户记录不完整，无法保存修改。')
      return
    }
    const formData = new FormData(event.currentTarget)
    const roles = formData.getAll('roles').map(String)
    const roleError = userRoleValidationError(roles)
    if (roleError) {
      setUserError(roleError)
      return
    }
    const password = String(formData.get('password') ?? '')
    const username = String(formData.get('username') ?? '').trim()
    const limitError = (!editingUserId
      ? textLimitError(username, { label: '用户名', min: USERNAME_MIN_LENGTH, max: USERNAME_MAX_LENGTH })
      : '')
      || (password
        ? textLimitError(password, { label: '密码', min: PASSWORD_MIN_LENGTH, max: PASSWORD_MAX_LENGTH })
        : '')
    if (limitError) {
      setUserError(limitError)
      return
    }
    const existingCorpusIds = editingUserId ? userDialog.corpus_ids : undefined
    const existingGraphScopes = editingUserId ? userDialog.graph_scopes : undefined
    const corpusIds = readUserScopeField(formData.get('corpus_ids'), existingCorpusIds)
    const graphScopes = readUserScopeField(formData.get('graph_scopes'), existingGraphScopes)
    const scopeError = userScopeLimitError('语料范围 ID ', corpusIds)
      || userScopeLimitError('图谱范围 ID ', graphScopes)
    if (scopeError) {
      setUserError(scopeError)
      return
    }
    const hasUnrestrictedScopeRole = roles.some((role) => ['data_admin', 'system_admin'].includes(role))
    if (!hasUnrestrictedScopeRole && (!corpusIds?.length || !graphScopes?.length)) {
      setUserError('非管理员账户必须分配语料范围和图谱范围。')
      return
    }
    const payload = { roles }
    if (corpusIds !== existingCorpusIds) payload.corpus_ids = corpusIds
    if (graphScopes !== existingGraphScopes) payload.graph_scopes = graphScopes
    if (password) payload.password = password
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(userSaveOperation.current, epoch)
    if (!operation) return
    const isCurrentSave = () => isCurrentDialogOperation(
      userSaveOperation.current,
      operation,
      sessionEpoch.current,
    )
    setUserSaving(true)
    setUserError('')
    try {
      if (editingUserId) {
        await usersApi.update(editingUserId, payload)
      } else {
        await usersApi.create({
          ...payload,
          username,
          password,
        })
      }
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentSave()) return
      setUserDialog(null)
      reloadUsers()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentSave()) return
      setUserError(formatUserFacingError(error, { prefix: '保存用户失败' }))
    } finally {
      if (settleDialogOperation(userSaveOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setUserSaving(false)
      }
    }
  }

  async function toggleUserActive(user) {
    if (resolveSettingsAccess(identity) !== 'granted') {
      setUsersState({ loading: false, error: '当前账号无用户管理权限。' })
      return
    }
    if (!user?.mutationSafe) {
      setUsersState((current) => ({ ...current, error: '该账户记录字段不完整，只能查看，无法变更状态。' }))
      return
    }
    const epoch = sessionEpoch.current
    const operation = beginDialogOperation(userToggleOperation.current, epoch)
    if (!operation) return
    const isCurrentToggle = () => isCurrentDialogOperation(
      userToggleOperation.current,
      operation,
      sessionEpoch.current,
    )
    setUserSaving(true)
    try {
      await usersApi.update(user.user_id, { is_active: !user.is_active })
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentToggle()) return
      reloadUsers()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      if (!isCurrentToggle()) return
      setUsersState({ loading: false, error: formatUserFacingError(error) })
    } finally {
      if (settleDialogOperation(userToggleOperation.current, operation, sessionEpoch.current)) {
        if (sessionEpoch.current === epoch) setUserSaving(false)
      }
    }
  }

  function invalidateSessionRequests() {
    sessionEpoch.current += 1
    invalidateDialogOperation(scenarioSaveOperation.current)
    invalidateDialogOperation(scenarioActionOperation.current)
    invalidateDialogOperation(scenarioReviewOperation.current)
    invalidateDialogOperation(userSaveOperation.current)
    invalidateDialogOperation(userToggleOperation.current)
    invalidateDialogOperation(systemSettingsOperation.current)
    invalidateDialogOperation(generationTemplateSaveOperation.current)
    invalidateDialogOperation(generationTemplateActionOperation.current)
    invalidateDialogOperation(generationTemplateReviewOperation.current)
    invalidateDialogOperation(generationOperation.current)
    invalidateDialogOperation(sampleScoreOperation.current)
    invalidateDialogOperation(sampleReviewOperation.current)
    invalidateDialogOperation(exportOperation.current)
    invalidateDialogOperation(graphReviewOperation.current)
    invalidateDialogOperation(exportRevokeOperation.current)
    generationSnapshots.current.clear()
    ingestSubmittingRef.current.clear()
    invalidateRequest(scenarioListRequest.current)
    invalidateRequest(exportHistoryRequest.current)
    invalidateRequest(exportHistoryAction.current)
    invalidateRequest(jobHistoryRequest.current)
    authVerificationRequest.current += 1
    abortExtractionProfileRead()
    extractionProfileSaveRequest.current += 1
    extractionProfileSavingRef.current.clear()
    graphSearchRequest.current += 1
    graphSearchController.current?.abort()
    graphSearchController.current = null
    graphReviewRequest.current += 1
    documentDetailRequest.current += 1
    documentUploadRequest.current += 1
    documentUploadController.current?.abort()
    documentUploadController.current = null
    sampleDetailRequest.current += 1
    sampleScoreRequest.current += 1
    sampleScoreController.current?.abort()
    sampleScoreController.current = null
    sampleScoreIdempotency.current = { signature: '', key: '' }
    exportPreviewRequest.current += 1
    exportPreviewController.current?.abort()
    exportPreviewController.current = null
    exportController.current?.abort()
    exportController.current = null
    generationTemplateRequest.current += 1
    generationTemplateController.current?.abort()
    generationTemplateController.current = null
    invalidateRequest(generationTasksRequest.current)
    invalidateRequest(generationTaskDetailRequest.current)
    invalidateRequest(documentStatsRequest.current)
    invalidateRequest(usersRequest.current)
    invalidateRequest(systemSettingsRequest.current)
    generationSnapshotRequest.current += 1
    generationInstantiationRequest.current += 1
    invalidateDialogOperation(scenarioInstantiateOperation.current)
    jobSession.reset()
    generationResultRef.current = null
  }

  function resetPrivateWorkspaceState() {
    clearLegacyJobStorage()
    invalidateSessionRequests()
    setJobs([])
    setJobsPage({ total: null, limit: 100, offset: 0, nextOffset: null, hasMore: false })
    setJobHistoryOpen(false)
    setJobHistory([])
    setJobHistoryPage({ offset: 0, total: null, nextOffset: null })
    setJobHistoryState({ loading: false, error: '' })
    setIdentity(null)
    setToast(null)
    setOverviewStats({ loading: false, error: '', pendingReviewCount: null })
    setScenarios([])
    updateScenarioSearch('')
    setScenarioState({ loading: false, error: '' })
    setScenarioPage({ offset: 0, hasMore: false, total: 0 })
    setScenarioDialog(null)
    setScenarioSaving(false)
    setScenarioError('')
    setScenarioAction('')
    setScenarioDeactivateTarget(null)
    scenarioDeactivateReturnFocus.current = null
    scenarioDeactivateInFlight.current = false
    setScenarioInstantiateTarget(null)
    setScenarioReviewDialog(null)
    setScenarioReviewNote('')
    setScenarioReviewError('')
    setScenarioReviewSaving(false)
    setScenarioDiff(null)
    setDocuments([])
    setDocumentPageItems([])
    setDocumentState({ loading: false, error: '' })
    setDocumentPage({ offset: 0, hasMore: false, total: null })
    setDocumentStatsState({ loading: false, error: '', stats: null })
    setDocumentSearch('')
    setDocumentCorpus('')
    setDocumentCorpusInput('')
    setDocumentTab('documents')
    setDocumentDetailOpen(false)
    setDocumentDetailId('')
    setDocumentDetail(null)
    setDocumentDetailState({ loading: false, error: '' })
    setDetailPageOffset(0)
    setSelectedDetailPageNumber(1)
    graphScopeManual.current = false
    autoGraphScope.current = ''
    updateGraphScope('')
    setExtractionProfileDraft(createEmptyExtractionProfileDraft(''))
    setExtractionProfileMeta(null)
    setExtractionProfileState({ scope: '', loading: false, error: '' })
    setExtractionProfileSavingScopes(new Map())
    setExtractionProfileErrors(new Map())
    setGraphQuery('')
    setGraphResults(null)
    setGraphState({ loading: false, error: '' })
    setSelectedGraphRelationId('')
    setGraphReviewDialog(null)
    setGraphReviewStatus('supported')
    setGraphReviewNote('')
    setGraphReviewSaving(false)
    setGraphReviewError('')
    setGraphReviewEvidenceState({ loading: false, error: '' })
    setGraphReviewSourceStates({})
    setDocumentDialogOpen(false)
    setDocumentSaving(false)
    setDocumentMaxBytes(DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
    setDocumentUploadProgress(null)
    setDocumentFormats([])
    setDocumentFormatsLoading(false)
    setDocumentFormatsError('')
    setIngestSubmittingIds(new Set())
    setDocumentError('')
    setUsers([])
    setUsersState({ loading: false, error: '' })
    setUsersPage({ offset: 0, total: null, nextOffset: null, hasMore: false })
    setUserDialog(null)
    setUserSaving(false)
    setUserError('')
    setSystemSettings(null)
    setSystemSettingsState({ loading: false, error: '' })
    setSystemSettingsSaving(false)
    setSystemSettingsError('')
    setSystemSettingsSuccess('')
    setSessions([])
    setSessionsState({ loading: false, error: '' })
    setSessionAction('')
    setPasswordState({ saving: false, error: '', success: '' })
    setPublishedTemplates([])
    setGenerationTemplateKey('')
    setTemplateState({ loading: false, error: '' })
    setGenerationTemplates([])
    setGenerationTemplateRegistryState({ loading: false, error: '' })
    setGenerationThinkTemplateKey('custom')
    setGenerationAnswerTemplateKey('custom')
    setGenerationTemplateDialog(null)
    setGenerationTemplateForm(emptyGenerationTemplateForm())
    setGenerationTemplateSaving(false)
    setGenerationTemplateError('')
    setGenerationTemplateAction('')
    setGenerationTemplateReviewNote('')
    setGenerationTemplateNotice('')
    setGenerationTasks([])
    setGenerationTaskState({ loading: false, error: '' })
    setGenerationTaskPage({ offset: 0, total: null, nextOffset: null, hasMore: false })
    closeGenerationTaskDetails()
    setGenerationSaving(false)
    setGenerationError('')
    setGenerationFailure(null)
    setGenerationResult(null)
    setGenerationSnapshotState({ loading: false, error: '' })
    setGenerationInstantiationState({ loading: false, error: '' })
    setGenerationIncludeThink(true)
    setGenerationCoverageIteration(false)
    setGenerationMultiTurn(false)
    setScenarioInstanceFormState(createScenarioInstanceFormState())
    setGenerationTab('configure')
    setSampleFilter('')
    setSampleSearch('')
    setSamples([])
    setReviewSamples([])
    setSampleState({ loading: false, error: '' })
    setSamplePage({ offset: 0, hasMore: false, total: null })
    setSelectedSampleId('')
    setSelectedSample(null)
    setSampleDetailState({ loading: false, error: '' })
    setSampleDetailReload(0)
    setScoreSaving(false)
    setScoreError('')
    setScoreCancelled(false)
    setReviewSaving(false)
    setReviewError('')
    setReviewReason('')
    batchReviewRun.current = null
    setReviewTokens({})
    setBatchReviewSelection(new Map())
    setBatchReviewReason('')
    setBatchReviewState(createEmptyBatchReviewState())
    reviewWindowRef.current = { key: '', ready: false }
    setReviewWindow({ key: '', ready: false })
    setPreferenceSelection(createEmptyPreferenceSelection())
    setCandidateInputs([
      { completion_id: 'candidate-a', answer: '', think: '' },
      { completion_id: 'candidate-b', answer: '', think: '' },
    ])
    setExportFormat('alpaca')
    setExportTaskId('')
    setExportSampleIds([])
    setExportScenarioSnapshotKey('')
    setExportCoverageUnits([])
    setExportCorpusIds([])
    setExportGraphScopes([])
    setIncludeThink(true)
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '', cancelled: false })
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '', cancelled: false })
    setExportOptions(emptyExportOptions())
    setExportOptionsState({ loading: false, error: '' })
    setExportHistory([])
    setExportHistoryState({ loading: false, error: '', refreshError: '', actionId: '' })
    setExportHistoryPage({ offset: 0, hasMore: false })
    setSelectedExportManifest(null)
    setExportRevokeTarget(null)
    setExportRevokeReason('')
    setExportRevokeError('')
    setExportRevokeSaving(false)
    // A workspace reset (logout, login or expiry) makes every in-flight
    // account read/write stale: its late settle must not touch the next
    // account's list, action flags or password form.
    invalidateRequest(sessionsRequest.current)
    invalidateDialogOperation(sessionActionOperation.current)
    invalidateDialogOperation(passwordOperation.current)
  }

  function logout() {
    authApi.logout().catch(() => {})
    clearSessionBrowserData(undefined, sessionStorage)
    resetPrivateWorkspaceState()
    retrySessionVerificationRef.current = () => {}
    setTokenPresent(false)
    setAuthChecking(false)
    setAuthVerificationError('')
    setLoginOpen(true)
    setLoginError('')
    setLoginSaving(false)
  }

  const visibleDocuments = useMemo(
    () => filterScopedDocuments(documentPageItems, identity, documentCorpus),
    [documentPageItems, documentCorpus, identity],
  )
  const selectedGraphRelation = graphResults?.relations.find(
    (relation) => relation.uuid === selectedGraphRelationId,
  ) ?? graphResults?.relations[0]

  function renderOverview() {
    const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
    const scopedDocuments = filterScopedDocuments(documents, identity)
    const queue = summarizeOverviewWork({
      documents: scopedDocuments,
      jobs,
      pendingReviewCount: overviewStats.pendingReviewCount ?? 0,
      documentStats: documentStatsState.stats,
    })
    const documentMetricsLoading = documentState.loading || documentStatsState.loading
    const documentMetricsError = documentState.error || documentStatsState.error
    const totalDocumentCount = Number.isInteger(documentStatsState.stats?.total)
      ? documentStatsState.stats.total
      : null
    return (
      <>
        <PageHeader eyebrow="工作区" title="工作台" />
        <div className="metric-grid overview-metrics">
          <button className="metric metric-action" type="button" onClick={() => navigate('documents')}>
            <span>可入图文档 <ArrowRight size={15} aria-hidden="true" /></span>
            <strong>{documentMetricsLoading ? '…' : documentMetricsError ? '—' : queue.documentsReadyForIngestion}</strong>
            <small>打开文档处理</small>
          </button>
          {!documentMetricsLoading && !documentMetricsError && queue.documentsFailedIngestion > 0 && (
            <button className="metric metric-action metric-danger" type="button" onClick={() => navigate('documents')}>
              <span>入库失败文档 <ArrowRight size={15} aria-hidden="true" /></span>
              <strong>{queue.documentsFailedIngestion}</strong>
              <small>{overviewIngestFailureHint(capabilities)}</small>
            </button>
          )}
          <button className="metric metric-action" type="button" onClick={() => navigate('documents')}>
            <span>待识别页面 <ArrowRight size={15} aria-hidden="true" /></span>
            <strong>{documentMetricsLoading ? '…' : documentMetricsError ? '—' : queue.unresolvedPageCount}</strong>
            <small>打开文档处理</small>
          </button>
          <div className="metric">
            <span>进行中任务</span>
            <strong>{queue.activeJobCount}</strong>
            <small>最近任务列表</small>
          </div>
          <button className="metric metric-action" type="button" onClick={() => navigate('review')}>
            <span>待审核样本 <ArrowRight size={15} aria-hidden="true" /></span>
            <strong>{overviewStats.loading ? '…' : overviewStats.error ? '—' : queue.pendingReviewCount}</strong>
            <small>打开审核队列</small>
          </button>
        </div>
        {documentState.error && <Callout variant="warning" title="文档服务暂不可用" description={documentState.error} />}
        {documentStatsState.error && <Callout variant="warning" title="文档统计暂不可用" description={documentStatsState.error} />}
        {overviewStats.error && <Callout variant="warning" title="工作区统计暂不可用" description={overviewStats.error} />}
        <div className="overview-grid">
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>最近文档</h2>
                <p>{documentState.loading
                  ? '正在读取最近文档窗口…'
                  : totalDocumentCount !== null
                    ? `显示最近 ${Math.min(4, scopedDocuments.length)} 条 / 共 ${totalDocumentCount} 份可见文档${totalDocumentCount > documents.length ? `（服务端窗口已加载 ${documents.length} 份）` : ''}`
                    : '按服务端稳定排序返回'}</p>
              </div>
              <Button variant="tertiary" size="small" onClick={() => navigate('documents')} iconRight={<ArrowRight size={15} />}>查看文档</Button>
            </div>
            <OverviewRecentDocuments
              documents={scopedDocuments}
              jobs={jobs}
              canWrite={capabilities.documentWrites}
              submittingIds={ingestSubmittingIds}
              loading={documentState.loading}
              onRetry={ingestDocument}
            />
          </section>
          <section className="panel">
            <div className="panel-heading">
              <div>
                <h2>最近任务</h2>
                <p>{jobs.length > 0
                  ? `显示最近 ${Math.min(5, jobs.length)} 条${jobsPage.total !== null ? ` / 共 ${jobsPage.total} 条可见任务` : ''}${jobsPage.total !== null && jobsPage.total > jobs.length ? '（任务窗口已截断）' : ''}`
                  : '任务按服务端稳定排序返回'}</p>
              </div>
              <div className="page-actions">
                <Button variant="tertiary" size="small" onClick={openJobHistory}>全部任务</Button>
                <Button variant="tertiary" size="small" onClick={() => navigate('generation')} iconRight={<ArrowRight size={15} />}>任务工作区</Button>
              </div>
            </div>
            {jobs.length > 0 ? <ul className="recent-job-list">{jobs.slice(0, 5).map((job) => {
              const recentJob = describeRecentJob(job, documents)
              const accessibleLabel = recentJob.idText
                ? `${recentJob.title}，${recentJob.subtitle}。${recentJob.idText}`
                : `${recentJob.title}，${recentJob.subtitle}`
              return <li key={job.job_id} title={recentJob.tooltip} aria-label={accessibleLabel}>
                <div><strong>{recentJob.title}</strong><span>{recentJob.subtitle}</span></div>
                <StatusTag status={recentJob.status} label={recentJob.statusLabel || undefined} />
              </li>
            })}</ul> : <div className="empty-state">暂无后台任务</div>}
          </section>
        </div>
        {jobHistoryOpen && <Modal title="任务历史" description="按服务端稳定排序分页查看可见任务和更早的处理记录" className="job-history-modal" onClose={closeJobHistory}>
          {jobHistoryState.error && <Callout variant="danger" title="任务历史读取失败" description={jobHistoryState.error} />}
          {jobHistoryState.loading && jobHistory.length === 0 && <div className="loading-state">正在读取任务历史…</div>}
          {!jobHistoryState.loading && !jobHistoryState.error && jobHistory.length === 0 && <div className="empty-state">当前授权范围内没有任务记录。</div>}
          {jobHistory.length > 0 && <ul className="recent-job-list job-history-list">
            {jobHistory.map((job) => {
              const recentJob = describeRecentJob(job, documents)
              const accessibleLabel = recentJob.idText
                ? `${recentJob.title}，${recentJob.subtitle}。${recentJob.idText}`
                : `${recentJob.title}，${recentJob.subtitle}`
              return <li key={job.job_id} title={recentJob.tooltip} aria-label={accessibleLabel}>
                <div>
                  <strong>{recentJob.title}</strong>
                  <span>{recentJob.subtitle}{job.updated_at ? ` · ${formatDisplayDateTime(job.updated_at)}` : ''}</span>
                  {['document_ingest', PAGE_ENRICHMENT_JOB_TYPE].includes(job.job_type) && <JobEventDetails job={job} />}
                </div>
                <StatusTag status={recentJob.status} label={recentJob.statusLabel || undefined} />
              </li>
            })}
          </ul>}
          <div className="table-footer job-history-footer">
            <span>{pageRangeLabel({ offset: jobHistoryPage.offset, itemCount: jobHistory.length, total: jobHistoryPage.total })}{jobHistoryPage.nextOffset !== null ? ' · 还有更早的任务记录' : ''}</span>
            <div className="page-navigation">
              <Button variant="secondary" size="small" disabled={jobHistoryPage.offset === 0 || jobHistoryState.loading} onClick={() => loadJobHistory({ offset: previousPageOffset({ offset: jobHistoryPage.offset, pageSize: JOB_HISTORY_PAGE_SIZE }) })}>上一页</Button>
              <Button variant="secondary" size="small" disabled={jobHistoryPage.nextOffset === null || jobHistoryState.loading} onClick={() => loadJobHistory({ offset: jobHistoryPage.nextOffset })}>{jobHistoryState.loading ? '读取中…' : '下一页'}</Button>
            </div>
          </div>
        </Modal>}
      </>
    )
  }

  function renderAccount() {
    const roleLabels = normalizeRoleList(identity?.roles)
      .map((role) => USER_ROLES.find(([value]) => value === role)?.[1] ?? role)
      .join(' · ')
    return <>
      <PageHeader eyebrow="个人中心" title="账户" />
      <section className="panel page-panel">
        <div className="panel-heading"><div><h2>当前身份</h2></div></div>
        <dl className="account-identity">
          <div><dt>用户名</dt><dd>{identity?.subject || '未知'}</dd></div>
          <div><dt>角色</dt><dd>{roleLabels || '未分配'}</dd></div>
          <AccountIdentityScopes identity={identity} />
        </dl>
      </section>
      <section className="panel page-panel">
        <div className="panel-heading">
          <div><h2>登录会话</h2><p className="secondary-text">每个账户最多保留有限数量的有效会话；新登录会自动撤销最早的有效会话。已过期或已撤销的会话不占名额。</p></div>
          <div className="page-actions">
            <IconButton icon={<RefreshCw size={15} />} aria-label="刷新会话" title="刷新会话" variant="secondary" disabled={sessionsState.loading} onClick={reloadSessions} />
            <Button variant="secondary" size="small" disabled={Boolean(sessionAction) || sessionsState.loading} onClick={revokeOtherSessions}>{sessionAction === 'others' ? '正在撤销…' : '撤销其他会话'}</Button>
          </div>
        </div>
        {sessionsState.error && <div className="graph-feedback"><Callout variant="danger" title="会话读取失败" description={sessionsState.error} /></div>}
        <DataTable headers={['创建时间', '到期时间', '状态', '操作']}>
          {sessionsState.loading && <EmptyRow colSpan={4}>正在读取会话…</EmptyRow>}
          {!sessionsState.loading && sessions.map((item) => <TableRow key={item.session_id}>
            <TableCell>{formatDisplayDateTime(item.created_at)}</TableCell>
            <TableCell>{formatDisplayDateTime(item.expires_at)}</TableCell>
            <TableCell>{item.current ? <Tag size="sm" variant="success" text="当前会话" /> : <Tag size="sm" variant="neutral" text="其他会话" />}</TableCell>
            <TableCell className="row-actions">
              <Button variant="tertiary" size="small" disabled={Boolean(sessionAction)} onClick={() => revokeOwnSession(item)}>{item.current ? '退出此会话' : '撤销'}</Button>
            </TableCell>
          </TableRow>)}
          {!sessionsState.loading && !sessionsState.error && !sessions.length && <EmptyRow colSpan={4}>暂无有效会话</EmptyRow>}
        </DataTable>
      </section>
      <section className="panel page-panel">
        <div className="panel-heading"><div><h2>修改密码</h2><p className="secondary-text">需要验证当前密码。修改成功后，本会话保留，其他会话立即失效。</p></div></div>
        <form className="form-grid" onSubmit={changeOwnPassword}>
          <Field label="当前密码"><Input name="current_password" type="password" autoComplete="current-password" required maxLength={nativeMaxLength(PASSWORD_MAX_LENGTH)} /></Field>
          <Field label="新密码" hint={`至少 ${PASSWORD_MIN_LENGTH} 个字符，最多 ${PASSWORD_MAX_LENGTH} 个字符。`}><Input name="new_password" type="password" autoComplete="new-password" minLength={PASSWORD_MIN_LENGTH} maxLength={nativeMaxLength(PASSWORD_MAX_LENGTH)} required /></Field>
          <Field label="确认新密码"><Input name="confirm_password" type="password" autoComplete="new-password" minLength={PASSWORD_MIN_LENGTH} maxLength={nativeMaxLength(PASSWORD_MAX_LENGTH)} required /></Field>
          {passwordState.error && <Callout variant="danger" title="修改失败" description={passwordState.error} />}
          {passwordState.success && <Callout variant="success" title="已更新" description={passwordState.success} />}
          <div className="modal-actions"><Button variant="primary" type="submit" disabled={passwordState.saving}>{passwordState.saving ? '正在更新…' : '更新密码'}</Button></div>
        </form>
      </section>
    </>
  }

  function renderSettings() {
    if (settingsAccess === 'pending') {
      return <div className="loading-state" role="status">正在确认账号权限…</div>
    }
    if (settingsAccess !== 'granted') {
      return <div role="status">
        <Callout variant="warning" title="无系统设置权限" description="当前账号不能管理用户与角色。" />
      </div>
    }
    return <>
      <PageHeader eyebrow="工作区管理" title="系统设置" />
      <section className="panel page-panel">
        <div className="panel-heading"><div><h2>用户与角色</h2></div><div className="page-actions"><IconButton icon={<RefreshCw size={15} />} aria-label="刷新用户" title="刷新用户" variant="secondary" onClick={reloadUsers} /><Button variant="primary" size="small" iconLeft={<Plus size={15} />} onClick={() => openUserForm()}>创建用户</Button></div></div>
        {usersState.error && <div className="graph-feedback"><Callout variant="danger" title="用户读取失败" description={usersState.error} /></div>}
        <DataTable headers={['账户', '角色', '语料范围', '图谱范围', '状态', '操作']}>
          {usersState.loading && <EmptyRow colSpan={6}>正在读取用户…</EmptyRow>}
          {!usersState.loading && users.map((user, userIndex) => <TableRow key={user.user_id || user.username || `user-${userIndex}`}>
            <TableCell><UserAccountIdentity user={user} /></TableCell>
            <TableCell>{normalizeRoleList(user.roles).map((role) => USER_ROLES.find(([value]) => value === role)?.[1] ?? role).join(' · ') || '未分配'}</TableCell>
            <TableCell>{describeScopeAssignment(user.roles, user.corpus_ids)}</TableCell>
            <TableCell>{describeScopeAssignment(user.roles, user.graph_scopes)}</TableCell>
            <TableCell><Tag size="sm" variant={user.is_active ? 'success' : 'neutral'} text={user.is_active ? '启用' : '停用'} /></TableCell>
            <TableCell className="row-actions">
              <Button variant="secondary" size="small" disabled={userSaving || !user.mutationSafe} title={user.mutationSafe ? undefined : '账户记录字段不完整，只能查看'} onClick={() => openUserForm(user)}>编辑</Button>
              <Button variant="tertiary" size="small" disabled={userSaving || !user.mutationSafe || (user.username === identity?.subject && user.is_active)} title={user.mutationSafe ? undefined : '账户记录字段不完整，只能查看'} onClick={() => toggleUserActive(user)}>{user.is_active ? '停用' : '启用'}</Button>
            </TableCell>
          </TableRow>)}
          {!usersState.loading && !usersState.error && users.length === 0 && <EmptyRow colSpan={6}>暂无用户</EmptyRow>}
        </DataTable>
        <div className="table-footer">
          <span>{pageRangeLabel({ offset: usersPage.offset, itemCount: users.length, total: usersPage.total })}{usersPage.total !== null && usersPage.total > users.length ? ' · 分页显示' : ''}</span>
          <div className="page-navigation">
            <Button variant="secondary" size="small" disabled={usersPage.offset === 0 || usersState.loading} onClick={() => reloadUsers(previousPageOffset({ offset: usersPage.offset, pageSize: USERS_PAGE_SIZE }))}>上一页</Button>
            <Button variant="secondary" size="small" disabled={!usersPage.hasMore || usersState.loading} onClick={() => reloadUsers(usersPage.nextOffset ?? usersPage.offset + USERS_PAGE_SIZE)}>下一页</Button>
          </div>
          <span>仅系统管理员可查看账户与角色</span>
        </div>
      </section>
      <section className="panel page-panel">
        <div className="panel-heading"><div><h2>场景审核四眼原则</h2><p className="secondary-text">控制场景模板版本能否由提交人自己审核。默认关闭，保存后立即对新的审核决定生效。</p></div><IconButton icon={<RefreshCw size={15} />} aria-label="刷新四眼原则设置" title="刷新四眼原则设置" variant="secondary" onClick={reloadSystemSettings} /></div>
        {systemSettingsState.error && <div className="graph-feedback"><Callout variant="danger" title="设置读取失败" description={systemSettingsState.error} /></div>}
        {systemSettingsState.loading && <div className="loading-state" role="status">正在读取四眼原则设置…</div>}
        {!systemSettingsState.loading && !systemSettingsState.error && systemSettings && <>
          <Callout
            variant={systemSettings.scenario_review_separation ? 'success' : 'warning'}
            title={systemSettings.scenario_review_separation ? '四眼原则已开启' : '当前未开启四眼原则'}
            description={systemSettings.scenario_review_separation
              ? '提交者不能批准或拒绝自己提交的同一场景模板版本；其他具备审核权限的账号仍可正常审核。'
              : '同一账号可以提交并审核自己的场景模板版本，审核环节可被单人绕过。仅在确有职责分离要求时开启。'}
          />
          <label className="checkbox-row" htmlFor="scenario-review-separation">
            <input
              id="scenario-review-separation"
              type="checkbox"
              checked={systemSettings.scenario_review_separation}
              disabled={systemSettingsSaving}
              onChange={(event) => saveScenarioReviewSeparation(event.target.checked)}
            />
            开启四眼原则：提交者不能审核自己的版本
          </label>
          {systemSettingsSaving && <div className="loading-state" role="status">正在保存四眼原则设置…</div>}
          {systemSettings.scenario_review_separation_updated_at && <p className="secondary-text">最近保存：{formatDisplayDateTime(systemSettings.scenario_review_separation_updated_at)}{systemSettings.scenario_review_separation_updated_by ? ` · ${systemSettings.scenario_review_separation_updated_by}` : ''}</p>}
          {systemSettings.scenario_review_separation_override === null && <p className="secondary-text">尚未保存过界面设置，当前值来自部署默认配置。</p>}
          {systemSettingsError && <Callout variant="danger" title="保存失败" description={systemSettingsError} />}
          {systemSettingsSuccess && <Callout variant="success" title="已保存" description={systemSettingsSuccess} />}
        </>}
      </section>
      {userDialog && <Modal title={userDialog.user_id ? `编辑用户 · ${userDialog.username}` : '创建用户'} onClose={() => setUserDialog(null)} closeDisabled={userSaving}>
        <form className="form-grid" onSubmit={saveUser}>
          <Field label="用户名"><Input name="username" defaultValue={userDialog.username} required minLength={USERNAME_MIN_LENGTH} maxLength={nativeMaxLength(USERNAME_MAX_LENGTH)} readOnly={Boolean(userDialog.user_id)} /></Field>
          <Field label={userDialog.user_id ? '重设密码（可留空）' : '初始密码'} hint={`至少 ${PASSWORD_MIN_LENGTH} 个字符，最多 ${PASSWORD_MAX_LENGTH} 个字符。`}><Input name="password" type="password" autoComplete="new-password" minLength={PASSWORD_MIN_LENGTH} maxLength={nativeMaxLength(PASSWORD_MAX_LENGTH)} required={!userDialog.user_id} /></Field>
          <fieldset className="role-field"><legend>角色</legend><div className="user-role-grid">{USER_ROLES.map(([value, label]) => <label className="checkbox-row" key={value}><input type="checkbox" name="roles" value={value} defaultChecked={normalizeRoleList(userDialog.roles).includes(value)} />{label}</label>)}</div></fieldset>
          <Field label="语料范围 ID" hint={userScopeHint()}><Input name="corpus_ids" defaultValue={userDialog.corpus_ids?.join(', ') ?? ''} maxLength={nativeMaxLength(USER_SCOPE_INPUT_MAX_LENGTH)} placeholder="多个 ID 用逗号分隔" /></Field>
          <Field label="图谱范围 ID" hint={userScopeHint()}><Input name="graph_scopes" defaultValue={userDialog.graph_scopes?.join(', ') ?? ''} maxLength={nativeMaxLength(USER_SCOPE_INPUT_MAX_LENGTH)} placeholder="多个 ID 用逗号分隔" /></Field>
          {userError && <Callout variant="danger" title="保存失败" description={userError} />}
          <div className="modal-actions"><Button variant="secondary" type="button" disabled={userSaving} onClick={() => setUserDialog(null)}>取消</Button><Button variant="primary" type="submit" disabled={userSaving}>{userSaving ? '保存中…' : '保存'}</Button></div>
        </form>
      </Modal>}
    </>
  }

  function renderHelp() {
    return <>
      <PageHeader eyebrow="参考" title="帮助手册" />
      <div className="manual-layout">
        <section className="manual-section">
          <h2>工作流程</h2>
          <ol>
            <li><strong>登记资料</strong><p>添加 PDF、DOC、DOCX、TXT、Markdown 或 HTML 文件，并指定语料范围和图谱范围。</p></li>
            <li><strong>检查来源并入图</strong><p>查看页面或章节结构及原文定位。扫描 PDF 可执行 OCR，核对后提交图谱摄取。</p></li>
            <li><strong>配置场景</strong><p>创建态势、兵力、目标和约束模板，按版本提交审核。通过后发布，旧版本和已用快照保持不变。</p></li>
            <li><strong>生成并审核</strong><p>选择发布版本、图谱范围及覆盖目标。检查检索证据与样本内容，再评分并人工批准。</p></li>
            <li><strong>导出数据</strong><p>选择已批准样本、任务和 schema。导出清单记录格式、版本、来源与文件哈希。</p></li>
          </ol>
        </section>
        <section className="manual-section">
          <h2>分块策略</h2>
          <ul>
            <li>换行优先按「段落 → 换行 → 句末」切分；句末优先按「段落 → 句末 → 换行」切分，适合正文含软换行的文档。</li>
            <li>两种策略只调整边界优先级，不保证切分效果优劣；切换策略后需重新预览才能应用，实际已存策略以文档详情摘要为准。</li>
          </ul>
        </section>
        <section className="manual-section">
          <h2>图谱检索排名与修订</h2>
          <ul>
            <li>关系结果由全文与向量检索结果按名次融合排序，只显示通过来源权限核验的关系；数据管理员或系统管理员可看到原始 RRF 排序分，排名与分数仅用于本次排序，不代替人工复核。</li>
            <li>多书共享同一实体只说明实体被复用，不等于同一事实获得多书佐证；不同书籍的独立关系需分别核对来源。</li>
            <li>来源摘要分别统计片段、登记文档和文件摘要；同文件重复登记只算一份文件，片段或文件数量不代表事实已证实。</li>
            <li>来源片段下的「归并记录」是入图时的原始记录。管理员修订实体仅影响当前一条关系，不会替换全图，修订后须重新复核。</li>
          </ul>
        </section>
        <section className="manual-section">
          <h2>数据格式</h2>
          <dl>
            <div><dt>SFT · Alpaca</dt><dd>JSONL，使用 instruction、input 和 output 字段；默认沿用样本 instruction，空值保持为空、不注入语言相关默认文本，可在导出页显式覆盖；是否包含 think 由导出选项决定。</dd></div>
            <div><dt>SFT · ShareGPT</dt><dd>JSONL，使用单轮 conversations 消息数组，think 遵循导出选项。</dd></div>
            <div><dt>GRPO</dt><dd>Parquet，保存问题、候选回答、评分标准、教师评分及来源版本信息。</dd></div>
            <div><dt>DPO</dt><dd>JSONL，使用 prompt、chosen 和 rejected 字段，偏好答案来自同一问题及场景版本。</dd></div>
            <div><dt>LLaMA-Factory SFT</dt><dd>当前版本 llamafactory.sft.zip.v2。ZIP，包含 data.jsonl（每行一条 JSON 记录）和 dataset_info.json；映射 instruction/input/output 为 prompt/query/response。instruction 与 Alpaca 一致（默认空、可覆盖），在官方默认 SFT 模板中作为 user 轮内容，SFT 记录没有 system 列。metadata_json 仅用于追溯，不映射到训练字段，think 遵循导出选项。</dd></div>
            <div><dt>LLaMA-Factory DPO</dt><dd>当前版本 llamafactory.dpo.zip.v2。ZIP，包含 data.jsonl（每行一条 JSON 记录）和 dataset_info.json；使用 ranking: true 与 prompt/chosen/rejected/system 列映射。与 SFT 不同，样本 instruction 进入 system 列（未设置或仅空白时为空字符串，读取时归一为无 system），prompt 列是问题与场景内容，chosen/rejected 是偏好答案。metadata_json 仅用于追溯，不映射到训练字段。</dd></div>
            <div><dt>LLaMA-Factory 仅训练列副本</dt><dd>导出页对 SFT/DPO 提供显式可选项，默认关闭。开启后下载的 ZIP 仅移除 metadata_json 列，训练字段和 dataset_info.json 保持不变；它仍是派生副本而非规范包，项目读取器仍要求 metadata_json。服务端始终生成、校验并保留含 metadata_json 的规范包，导出历史与 manifest 指向该规范包，副本的 schema、来源哈希与文件哈希记录在 manifest 校验信息中。移除 metadata_json 不等于脱敏训练文本。</dd></div>
            <div><dt>LLaMA-Factory 历史 v1</dt><dd>旧版 llamafactory.sft.zip.v1 与 llamafactory.dpo.zip.v1 使用 data.json（JSON 数组）和 dataset_info.json，仍可由项目读取器回读；metadata 含混合或嵌套结构时不保证兼容外部 LLaMA-Factory。</dd></div>
          </dl>
        </section>
        <section className="manual-section">
          <h2>来源声明与导出策略</h2>
          <ul>
            <li>登记文档时可选择填写来源与权利说明、用途说明；这些声明会随文档、来源证据和导出 manifest 保留。</li>
            <li>数据管理员或系统管理员可在文档详情中调整该文档的来源导出策略，每次修改都必须填写原因并写入审计记录。</li>
            <li>禁用来源导出会立即撤销引用该文档的既有导出并清空其内容；重新启用只允许新的导出，不会恢复已撤销的导出。</li>
          </ul>
        </section>
        <section className="manual-section">
          <h2>偏好与审核理由</h2>
          <ul>
            <li>DPO 偏好对只能从同一问题下两个不同的已评分候选答案中选择；设置偏好对并批准样本时必须填写审核原因，作为偏好理由保留。</li>
            <li>拒绝样本必须填写原因；普通批准可不填写原因，填写后随审核记录保存。教师评分不能替代人工审核。</li>
            <li>批量审核只作用于当前可见的待审核样本，最多 20 条，逐条串行提交并独立审计；拒绝需共享原因，失败或结果未知的条目不自动重试。</li>
          </ul>
        </section>
        <section className="manual-section">
          <h2>账户与范围</h2>
          <ul><li>系统管理员在系统设置中创建用户并分配角色。非管理员账户必须配置语料范围和图谱范围。</li><li>系统管理员可在系统设置中开启四眼原则：开启后，提交场景模板版本的账号不能审核自己的同一版本。该开关默认关闭。</li></ul>
        </section>
        <section className="manual-section">
          <h2>边界与限制</h2>
          <ul>
            <li>图谱、来源、样本和导出均按账户范围隔离，并保留来源页码及版本记录。</li>
            <li>场景、态势和兵力字段按版本管理，并固定在任务快照中。</li>
            <li>覆盖报告受证据、配置目标和任务预算约束，不能据此宣称穷尽整个图谱。</li>
            <li>当前支持单轮生成以及多轮 assistant/system/工具调用配置；澄清/确认 user 回合（TODO 6.12）和多轮导出 schema（TODO 6.13、8.13/8.14）尚未实现，数据集整体质量评测列入后续计划。</li>
          </ul>
        </section>
      </div>
    </>
  }

  const documentsPageApi = {
    DataTable,
    DocumentDetailView,
    DocumentListRow,
    DocumentRegistrationScopeFields,
    DropdownField,
    EmptyRow,
    ExtractionProfilePanel,
    Field,
    GRAPH_ENTITY_FILTER_OPTIONS_ID,
    GRAPH_FILTER_MAX_LENGTH,
    GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID,
    GRAPH_SCOPE_OPTIONS_ID,
    GraphReviewSourcePreview,
    Modal,
    PAGE_ENRICHMENT_JOB_TYPE,
    PageHeader,
    StatusTag,
    canSubmitGraphReview,
    cancelDocumentUpload,
    cancelJob,
    cancelGraphSearch,
    changeGraphScope,
    changeGraphSearchLimit,
    closeDocumentDetails,
    closeGraphReview,
    createExtractionProfile,
    detailPageOffset,
    documentChunkStrategy,
    documentCorpusIdError,
    documentCorpusIdInput,
    documentCorpusInput,
    documentDetail,
    documentDetailOpen,
    documentDetailState,
    documentDialogOpen,
    documentError,
    documentFormats,
    documentFormatsError,
    documentFormatsLoading,
    documentGraphScopeIdError,
    documentGraphScopeIdInput,
    documentMaxBytes,
    documentPage,
    documentPageItems,
    documentSaving,
    documentSearch,
    documentState,
    documentTab,
    documentUploadButtonLabel,
    documentUploadProgress,
    documentUploadProgressLabel,
    documents,
    enrichPages,
    exportPreviewRequest,
    extractionProfileDraft,
    extractionProfileErrors,
    extractionProfileMeta,
    extractionProfileSavingScopes,
    extractionProfileState,
    getWorkspaceCapabilities,
    graphEntityFilter,
    graphFilterCatalog,
    graphQuery,
    graphRelationTypeFilter,
    graphResults,
    graphReviewDialog,
    graphReviewError,
    graphReviewEvidenceState,
    graphReviewNote,
    graphReviewSaving,
    graphReviewSourceStates,
    graphReviewStatus,
    graphScope,
    graphScopeOptions,
    graphSearchEpoch,
    graphSearchLimit,
    graphState,
    handleDocumentCorpusIdChange,
    handleDocumentFileChange,
    handleDocumentGraphScopeIdChange,
    handleDocumentScopeInvalid,
    handleEndpointCorrectionSaved,
    identity,
    identityKey,
    ingestDocument,
    ingestSubmittingIds,
    jobs,
    navigation,
    openDocumentDetails,
    openDocumentDialog,
    openGraphReview,
    page,
    refreshDocumentDetails,
    reloadDocuments,
    reloadExtractionProfile,
    rerunGraphSearch,
    searchGraph,
    selectedDetailPageNumber,
    selectedGraphRelation,
    selectedGraphRelationId,
    setDetailPageOffset,
    setDocumentChunkStrategy,
    setDocumentCorpus,
    setDocumentCorpusInput,
    setDocumentDialogOpen,
    setDocumentSearch,
    setDocumentTab: changeDocumentTab,
    setExportPreview,
    setExportPreviewState,
    setExtractionProfileDraft,
    setGraphEntityFilter,
    setGraphQuery,
    setGraphRelationTypeFilter,
    setGraphReviewNote,
    setGraphReviewSourceStates,
    setGraphReviewStatus,
    setSelectedDetailPageNumber,
    setSelectedGraphRelationId,
    shouldRenderGraphReviewDialog,
    submitGraphReview,
    updateGraphScope,
    uploadDocument,
    visibleDocuments,
  }

  const generationPageApi = {
    DataTable,
    DropdownField,
    EmptyRow,
    Field,
    GenerationCoverageInventories,
    GenerationUncoveredUnits,
    JobProgress,
    Modal,
    PageHeader,
    StatusTag,
    cancelJob,
    closeGenerationTaskDetails,
    closeGenerationTemplateDialog,
    createGenerationTask,
    decideGenerationTemplateReview,
    generationAnswerTemplateKey,
    generationClarification,
    generationCoverageIteration,
    generationError,
    generationFailure,
    generationIncludeThink,
    generationInstantiationState,
    generationMultiTurn,
    generationResult,
    generationSaving,
    generationSnapshotPanelState,
    generationSnapshotState,
    generationTab,
    generationTaskDetail,
    generationTaskPage,
    generationTaskState,
    generationTasks,
    generationTemplateAction,
    generationTemplateDialog,
    generationTemplateError,
    generationTemplateForm,
    generationTemplateKey,
    generationTemplateNotice,
    generationTemplatePanelState,
    generationTemplateRegistryState,
    generationTemplateReviewNote,
    generationTemplateSaving,
    generationThinkTemplateKey,
    generationTemplates,
    getWorkspaceCapabilities,
    graphScope,
    identity,
    jobs,
    loadGenerationSnapshot,
    loadGenerationTaskPage,
    loadMoreGenerationTaskSamples,
    mutateGenerationTemplate,
    navigate,
    openGenerationTaskDetails,
    openGenerationTemplateCreate,
    openGenerationTemplateReview,
    openGenerationTemplateVersion,
    page,
    publishedGenerationTemplates,
    publishedTemplates,
    refreshGenerationTasks,
    reloadGenerationTemplates,
    samples,
    saveGenerationTemplate,
    scenarioInstanceFormState,
    selectedGenerationAnswerTemplate,
    selectedGenerationTemplate,
    selectedGenerationTemplateKey,
    selectedGenerationThinkTemplate,
    setGenerationAnswerTemplateKey,
    setGenerationClarification,
    setGenerationCoverageIteration,
    setGenerationIncludeThink,
    setGenerationMultiTurn,
    setGenerationTab,
    setGenerationTemplateKey,
    setGenerationTemplateReviewNote,
    setGenerationThinkTemplateKey,
    setScenarioInstanceFormState,
    templateState,
    updateGenerationTemplateForm,
  }

  const exportsPageApi = {
    DataTable,
    DropdownField,
    EmptyRow,
    Field,
    Modal,
    MultiSelectField,
    PageHeader,
    changeExportFilter,
    currentDatasetExportRequest,
    downloadExportRecord,
    exportOptions,
    exportOptionsState,
    exportCorpusIds,
    exportCoverageUnits,
    exportDataset,
    cancelDatasetExport,
    cancelDatasetExportPreview,
    exportFormat,
    exportGraphScopes,
    exportHistory,
    exportHistoryPage,
    exportHistoryState,
    exportInstruction,
    exportPreview,
    exportPreviewState,
    exportRevokeError,
    exportRevokeReason,
    exportRevokeSaving,
    exportRevokeTarget,
    exportSampleIds,
    exportScenarioSnapshotKey,
    exportState,
    exportTaskId,
    exportTrainerOnly,
    getWorkspaceCapabilities,
    identity,
    includeThink,
    navigate,
    navigation,
    openExportRevoke,
    page,
    previewDatasetExport,
    reloadExportHistory,
    reloadSamples,
    resolveDatasetExportAvailability,
    revokeExportRecord,
    selectCurrentExportPreview,
    selectedExportManifest,
    setExportCorpusIds,
    setExportCoverageUnits,
    setExportFormat,
    setExportGraphScopes,
    setExportInstruction,
    setExportRevokeReason,
    setExportRevokeTarget,
    setExportSampleIds,
    setExportScenarioSnapshotKey,
    setExportTaskId,
    setExportTrainerOnly,
    setIncludeThink,
    setSelectedExportManifest,
  }

  const scenariosPageApi = {
    DataTable,
    DropdownField,
    EmptyRow,
    Field,
    Modal,
    PageHeader,
    ScenarioDraftForm,
    StatusTag,
    closeScenarioInstantiation,
    confirmDeactivateScenario,
    decideScenarioReview,
    graphScope,
    handleScenarioNameChange,
    handleScenarioNameInvalid,
    identity,
    loadScenarioDiff,
    loadScenarios,
    navigation,
    openScenarioForm,
    openScenarioReview,
    page,
    publishScenario,
    reloadScenarios,
    requestDeactivateScenario,
    requestInstantiateScenario,
    saveScenario,
    scenarioAction,
    scenarioDeactivateReturnFocus,
    scenarioDeactivateTarget,
    scenarioDialog,
    scenarioDiff,
    scenarioError,
    scenarioInstantiateTarget,
    scenarioInstantiationScopes,
    scenarioNameError,
    scenarioNameInput,
    scenarioPage,
    scenarioReviewDialog,
    scenarioReviewError,
    scenarioReviewNote,
    scenarioReviewSaving,
    scenarioSaving,
    scenarioSearch,
    scenarioState,
    scenarios,
    setScenarioDeactivateTarget,
    setScenarioDialog,
    setScenarioDiff,
    setScenarioReviewDialog,
    setScenarioReviewNote,
    submitScenarioForReview,
    submitScenarioInstantiation,
    updateScenarioInstantiationField,
    updateScenarioSearch,
  }

  const reviewPageApi = {
    DropdownField,
    Field,
    PageHeader,
    StatusTag,
    batchReviewReason,
    batchReviewRun,
    batchReviewSelection,
    batchReviewState,
    batchReviewWindowAcceptsInput,
    batchReviewWindowReady,
    candidateInputs,
    getWorkspaceCapabilities,
    identity,
    invalidateReviewWindow,
    isSelectedSampleDetailReady,
    loadSamplePage,
    page,
    preferenceSelection,
    reloadSamples,
    resetBatchReviewSelection,
    reviewError,
    reviewReason,
    reviewSamples,
    reviewSaving,
    reviewTokens,
    sampleDetailState,
    sampleFilter,
    samplePage,
    sampleSearch,
    sampleState,
    cancelSampleScore,
    scoreCancelled,
    scoreError,
    scoreSaving,
    scoreSelectedSample,
    selectedSample,
    selectedSampleId,
    setBatchReviewReason,
    setBatchReviewSelection,
    setCandidateInputs,
    setPreferenceSelection,
    setReviewError,
    setReviewReason,
    setSampleDetailReload,
    setSampleFilter,
    setSampleSearch,
    setScoreError,
    setSelectedSampleId,
    submitBatchReview,
    submitSampleReview,
    updateCandidate,
    visibleReviewSamples,
  }

  const lazyPageApis = {
    documents: documentsPageApi,
    generation: generationPageApi,
    exports: exportsPageApi,
    scenarios: scenariosPageApi,
    review: reviewPageApi,
  }

  const [lazyPageState, setLazyPageState] = useState({ route: '', Component: null, error: '', attempt: 0 })
  const lazyPageRequested = lazyPageLoader.has(page)
  const cachedLazyPage = lazyPageRequested ? lazyPageLoader.peek(page) : null
  const lazyPageView = resolveLazyPageView({
    page,
    hasRoute: lazyPageRequested,
    cachedComponent: cachedLazyPage,
    state: lazyPageState,
  })

  useEffect(() => {
    if (!lazyPageRequested || cachedLazyPage) return undefined
    let cancelled = false
    lazyPageLoader.load(page)
      .then((Component) => {
        if (!cancelled) setLazyPageState({ route: page, Component, error: '', attempt: 0 })
      })
      .catch(() => {
        if (!cancelled) setLazyPageState((current) => ({
          route: page,
          Component: null,
          error: '页面资源加载失败，请检查网络连接后重试。',
          attempt: current.attempt,
        }))
      })
    return () => { cancelled = true }
  }, [page, lazyPageState.attempt])

  const pageBody = {
    overview: renderOverview,
    account: renderAccount,
    help: renderHelp,
    settings: renderSettings,
  }
  const renderCurrentPage = () => {
    if (!lazyPageRequested) return (pageBody[page] ?? renderOverview)()
    if (lazyPageView.kind === 'ready') return lazyPageView.Component(lazyPageApis[page])
    if (lazyPageView.kind === 'error') {
      return <section className="panel workspace-error-panel" role="alert">
        <div className="panel-heading">
          <div>
            <h2>{currentNav?.label ?? '页面'}加载失败</h2>
            <p>{lazyPageView.error}</p>
          </div>
        </div>
        <div className="workspace-error-actions">
          <Button type="button" variant="primary" size="small" onClick={() => setLazyPageState((current) => ({ ...current, error: '', attempt: current.attempt + 1 }))}>重试加载</Button>
        </div>
      </section>
    }
    return <div className="loading-state" role="status" aria-live="polite">正在加载{currentNav?.label ?? '页面'}…</div>
  }

  if (authView !== 'workspace') {
    return (
      <div className="auth-gate">
        {authView === 'loading' && (
          <div className="auth-loading">
            <div className="auth-loading-status" role="status" aria-live="polite">
              <span className="brand-mark" aria-hidden="true">G</span>
              <span>正在验证登录状态…</span>
            </div>
            <Button
              type="button"
              className="auth-relogin-action"
              variant="secondary"
              size="small"
              onClick={logout}
            >重新登录</Button>
          </div>
        )}
        {authView === 'verification-error' && (
          <div className="auth-loading auth-verification-error">
            <div className="auth-loading-status">
              <span className="brand-mark" aria-hidden="true">G</span>
              <Callout
                variant="danger"
                title="无法验证登录状态"
                description={authVerificationError}
                role="alert"
              />
            </div>
            <div className="auth-verification-actions">
              <Button
                ref={retrySessionVerificationButton}
                type="button"
                className="auth-retry-action"
                variant="primary"
                size="small"
                onClick={() => retrySessionVerificationRef.current()}
              >重试</Button>
              <Button
                type="button"
                className="auth-relogin-action"
                variant="secondary"
                size="small"
                onClick={logout}
              >重新登录</Button>
            </div>
          </div>
        )}
        {loginOpen && <Modal title="登录" onClose={() => { if (tokenPresent) setLoginOpen(false) }} closeDisabled={!tokenPresent}>
          <form className="form-grid" onSubmit={login}><Field label="用户名"><Input ref={loginUsernameInput} name="username" autoComplete="username" autoFocus required maxLength={nativeMaxLength(USERNAME_MAX_LENGTH)} /></Field><Field label="密码"><Input name="password" type="password" autoComplete="current-password" required maxLength={nativeMaxLength(PASSWORD_MAX_LENGTH)} /></Field>{loginError && <Callout variant="danger" title="登录失败" description={loginError} />}<div className="modal-actions">{tokenPresent && <Button variant="secondary" type="button" onClick={() => setLoginOpen(false)}>取消</Button>}<Button variant="primary" type="submit" disabled={loginSaving}>{loginSaving ? '登录中…' : '登录'}</Button></div></form>
        </Modal>}
      </div>
    )
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content" onClick={(event) => { if (event.defaultPrevented) return; event.preventDefault(); focusWorkspaceMain() }}>跳到主要内容</a>
      <aside className="sidebar">
        <a className="brand" href="#overview" onClick={(event) => handleWorkspaceLinkClick(event, () => navigate('overview'))}><span className="brand-mark">G</span><span><strong>Graphiti</strong><small>数据工作台</small></span></a>
        <WorkspaceIdentityMark />
        <div className="nav-label">工作区</div>
        <nav className="primary-nav" aria-label="主导航">{visibleNavigation.map(({ id, label, icon: Icon }) => <a href={`#${id}`} key={id} title={label} aria-label={label} aria-current={page === id ? 'page' : undefined} className={page === id ? 'nav-link active' : 'nav-link'} onClick={(event) => handleWorkspaceLinkClick(event, () => navigate(id))}><Icon size={17} /><span>{label}</span></a>)}</nav>
        <div className="sidebar-bottom"><div className="user-row"><span className="user-avatar">{(typeof identity?.subject === 'string' && identity.subject.slice(0, 1)) || '访'}</span><div><strong>{(typeof identity?.subject === 'string' && identity.subject) || '未连接'}</strong><small>{normalizeRoleList(identity?.roles).join(' · ') || '未登录'}</small></div></div></div>
        <div className="toast-region"><WorkspaceToast toast={toast} onDismiss={dismissToast} /></div>
      </aside>
      <main className="main-area" id="main-content" tabIndex={-1}>
        <header className="topbar"><div className="breadcrumb">数据工作区 <span>/</span> {currentNav?.label ?? '系统设置'}</div><div className="topbar-actions"><TopbarSessionAction tokenPresent={tokenPresent} onLogout={logout} onLogin={() => setLoginOpen(true)} /><span className="topbar-date">{formatDisplayDate(new Date())}</span></div></header>
        <div className="page-content">
          <WorkspacePageErrorBoundary key={page} onHome={() => navigate('overview')}>
            <WorkspacePageContent renderPage={renderCurrentPage} />
          </WorkspacePageErrorBoundary>
        </div>
        <footer className="app-footer"><span>Graphiti Studio</span><a href="#help" onClick={(event) => handleWorkspaceLinkClick(event, () => navigate('help'))}>帮助手册</a></footer>
      </main>
    </div>
  )
}

export function ExtractionProfilePanel({
  graphScope = '',
  onGraphScopeChange,
  extractionProfileDraft,
  onExtractionProfileDraftChange,
  extractionProfileMeta: rawExtractionProfileMeta = null,
  extractionProfileState = { loading: false, error: '' },
  extractionProfileSaving = false,
  extractionProfileError = '',
  canManageGraphProfile = false,
  graphProfileLocked = false,
  extractionProfileReady,
  extractionProfileCanSubmit,
  sessionKey = '',
  onReload,
  onSubmit,
}) {
  const scope = typeof graphScope === 'string' ? graphScope.trim() : ''
  const extractionProfileMeta = rawExtractionProfileMeta && scope
    && (rawExtractionProfileMeta.scope === undefined || rawExtractionProfileMeta.scope === scope)
    ? rawExtractionProfileMeta
    : null
  const profileReady = extractionProfileReady === undefined
    ? Boolean(extractionProfileMeta)
    : Boolean(extractionProfileReady && extractionProfileMeta)
  const draft = profileReady
    && extractionProfileDraft
    && (extractionProfileDraft.scope === undefined || extractionProfileDraft.scope === scope)
    ? extractionProfileDraft
    : createEmptyExtractionProfileDraft(scope)
  const summary = summarizeExtractionProfile(extractionProfileMeta?.profile)
  const profileLocked = Boolean(extractionProfileMeta && (graphProfileLocked || extractionProfileMeta?.locked))
  const canSubmit = extractionProfileCanSubmit === undefined
    ? profileReady && !profileLocked && !extractionProfileState.loading && !extractionProfileSaving && canManageGraphProfile
    : Boolean(extractionProfileCanSubmit)
  const formDisabled = !canSubmit
  const fullHash = typeof extractionProfileMeta?.sha256 === 'string'
    ? extractionProfileMeta.sha256.trim()
    : ''
  const shortHash = shortenExtractionProfileHash(fullHash)
  const profileJsonHints = extractionProfileJsonHints()
  const copyContextKey = extractionProfileCopyContextKey({
    scope,
    version: extractionProfileMeta?.version ?? '',
    sha256: fullHash,
    sessionKey,
  })

  function updateDraft(field, value) {
    if (formDisabled) return
    onExtractionProfileDraftChange?.((current) => ({ ...current, [field]: value }))
  }

  const profileSummary = !extractionProfileMeta
    ? ''
    : !summary.hasProfile
      ? '该图谱范围尚无已保存的自定义配置，首次写入图谱时使用默认抽取规则。'
      : summary.isEmpty
        ? '当前版本未配置实体类型、关系类型或抽取指令。'
        : `当前已保存版本包含 ${summary.entityTypeCount} 个实体类型、${summary.edgeTypeCount} 个关系类型、${summary.edgeTypeMapCount} 条端点映射${summary.hasInstructions ? '，并设置了自定义抽取指令' : '，未设置自定义抽取指令'}。`

  return <section className="panel page-panel extraction-profile-panel">
    <div className="panel-heading">
      <div><h2>图谱抽取配置</h2></div>
      <Button variant="secondary" size="small" iconLeft={<RefreshCw size={14} />} onClick={onReload} disabled={extractionProfileState.loading || extractionProfileSaving}>刷新</Button>
    </div>
    <form className="form-grid" onSubmit={onSubmit}>
      <Field label="图谱范围"><Input value={graphScope} onChange={(event) => onGraphScopeChange?.(event.target.value)} required maxLength={nativeMaxLength(GRAPH_SCOPE_MAX_LENGTH)} /></Field>
      {extractionProfileMeta && <section className="extraction-profile-summary" aria-label="抽取配置摘要">
        <div className="extraction-profile-summary-heading">
          <h3>当前配置摘要</h3>
          <span>仅影响当前图谱范围</span>
        </div>
        <p className="extraction-profile-summary-line">{profileSummary}</p>
        <p>抽取配置决定该图谱范围写入图谱时如何抽取实体与关系：包括实体/关系类型、属性、端点映射和抽取指令。保存会创建新的不可变版本，不会改写已保存版本或已入图内容。</p>
        <p className="extraction-profile-guidance">适合在首次写入图谱前调整；范围锁定或已有图谱数据后不可更换配置，请使用新的图谱范围。</p>
      </section>}
      {extractionProfileMeta && <div className="extraction-profile-meta">
        <span>{extractionProfileMeta.version ? `当前版本 v${extractionProfileMeta.version}` : '尚无已保存版本'}</span>
        <span>{extractionProfileMeta.pinned ? '已固定到该图谱范围' : '未固定'}</span>
        <span>{profileLocked ? '已锁定，不可修改' : '未锁定'}</span>
        {fullHash && <ExtractionProfileHashCopyControl
          key={copyContextKey}
          fullHash={fullHash}
          shortHash={shortHash}
        />}
      </div>}
      {extractionProfileState.loading && <div className="loading-state">正在读取抽取配置…</div>}
      {extractionProfileState.error && <Callout variant="danger" title="配置读取失败" description={extractionProfileState.error} />}
      {extractionProfileError && <Callout variant="danger" title="配置未保存" description={extractionProfileError} />}
      {profileLocked && <Callout variant="warning" title="图谱范围已锁定" description="该范围已有固定抽取配置或已写入图谱数据，不能在此范围更换配置。请使用新的图谱范围创建配置。" />}
      <details className="advanced-fields extraction-profile-advanced">
        <summary>高级 JSON 数组与抽取指令编辑</summary>
        <div className="form-grid">
          <p className="muted-copy">仅管理员可在未锁定的图谱范围内编辑；保存前继续按原规则校验 JSON 数组与配置结构版本。</p>
          <Field label="配置结构版本"><Input type="number" value="1" readOnly /></Field>
          <div className="form-two-col">
            <Field label="实体类型 JSON 数组" hint={profileJsonHints.entities}><TextArea value={draft.entities} onChange={(event) => updateDraft('entities', event.target.value)} rows={11} spellCheck="false" placeholder={'[{"name":"Person","description":"...","properties":[{"name":"canonical_id","type":"string","description":"..."}],"identity_properties":["canonical_id"]}]'} readOnly={!canSubmit} /></Field>
            <Field label="关系类型 JSON 数组" hint={profileJsonHints.edges}><TextArea value={draft.edges} onChange={(event) => updateDraft('edges', event.target.value)} rows={11} spellCheck="false" placeholder={'[{"name":"AFFILIATED_WITH","description":"...","properties":[{"name":"role","type":"string","description":"..."}]}]'} readOnly={!canSubmit} /></Field>
          </div>
          <Field label="端点关系映射 JSON 数组" hint={profileJsonHints.edgeTypeMap}><TextArea value={draft.edgeTypeMap} onChange={(event) => updateDraft('edgeTypeMap', event.target.value)} rows={7} spellCheck="false" placeholder={'[{"source_type":"Person","target_type":"Organization","edge_types":["AFFILIATED_WITH"]}]'} readOnly={!canSubmit} /></Field>
          <Field label="抽取指令" hint={`最多 ${EXTRACTION_INSTRUCTIONS_MAX_LENGTH} 字符，当前 ${unicodeLength(draft.instructions)} 字符。`}><TextArea value={draft.instructions} onChange={(event) => updateDraft('instructions', event.target.value)} rows={4} maxLength={nativeMaxLength(EXTRACTION_INSTRUCTIONS_MAX_LENGTH)} readOnly={!canSubmit} /></Field>
        </div>
      </details>
      <div className="form-submit-row">
        <span>{profileLocked ? '该范围中的配置已固定，不可修改。' : canManageGraphProfile ? (!profileReady || extractionProfileState.loading ? '请先确认当前图谱范围的抽取配置已成功加载，再创建新版本。' : '提交后生成不可变版本，已使用的版本不会被修改。') : '当前账号仅可查看抽取配置。'}</span>
        {canManageGraphProfile && !profileLocked && <Button variant="primary" type="submit" disabled={!canSubmit}>{extractionProfileSaving ? '正在创建…' : '创建新版本'}</Button>}
      </div>
    </form>
  </section>
}

export function ExtractionProfileHashCopyControl({ fullHash, shortHash }) {
  const copyFeedbackId = useId()
  const [copyFeedback, setCopyFeedback] = useState({ status: 'idle', message: '' })
  const copyRequestRef = useRef(0)
  const activeRef = useRef(false)
  const copyingRef = useRef(false)

  useEffect(() => {
    activeRef.current = true
    return () => {
      activeRef.current = false
      copyRequestRef.current += 1
      copyingRef.current = false
    }
  }, [])

  async function handleCopyHash() {
    if (!fullHash || copyingRef.current || copyFeedback.status === 'copying') return
    copyingRef.current = true
    const requestId = ++copyRequestRef.current
    setCopyFeedback({ status: 'copying', message: '正在复制完整 SHA-256 哈希…' })
    try {
      await copyExtractionProfileHash(fullHash)
      if (!activeRef.current || copyRequestRef.current !== requestId) return
      setCopyFeedback({ status: 'success', message: '已复制完整 SHA-256 哈希。' })
    } catch {
      if (!activeRef.current || copyRequestRef.current !== requestId) return
      setCopyFeedback({
        status: 'error',
        message: '复制失败，请确认浏览器允许访问剪贴板后重试。',
      })
    } finally {
      if (copyRequestRef.current === requestId) copyingRef.current = false
    }
  }

  return <>
    <span className="extraction-profile-hash">
      <span>SHA-256 <code>{shortHash}</code></span>
      <Button
        variant="secondary"
        size="small"
        type="button"
        iconLeft={<ClipboardCheck size={14} />}
        aria-label="复制完整 SHA-256 哈希"
        title="复制完整 SHA-256 哈希"
        aria-describedby={copyFeedback.message ? copyFeedbackId : undefined}
        disabled={copyFeedback.status === 'copying'}
        onClick={handleCopyHash}
      >
        {copyFeedback.status === 'copying' ? '正在复制…' : '复制完整哈希'}
      </Button>
    </span>
    {copyFeedback.message && <span
      id={copyFeedbackId}
      className={`extraction-profile-copy-feedback${copyFeedback.status === 'error' ? ' is-error' : ''}`}
      role={copyFeedback.status === 'error' ? 'alert' : 'status'}
    >
      {copyFeedback.message}
    </span>}
  </>
}

export function DocumentRegistrationScopeFields({
  corpusIdError = '',
  graphScopeIdError = '',
  corpusIdInputRef,
  graphScopeIdInputRef,
  onCorpusIdChange,
  onGraphScopeIdChange,
  onScopeInvalid,
}) {
  return <div className="form-two-col">
    <Field label="语料库 ID" error={corpusIdError}>
      <Input
        ref={corpusIdInputRef}
        name="corpus_id"
        required
        maxLength={nativeMaxLength(GRAPH_SCOPE_MAX_LENGTH)}
        placeholder="必填，例如 team-handbooks"
        onChange={onCorpusIdChange}
        onInvalid={onScopeInvalid}
      />
    </Field>
    <Field label="图谱范围 ID" error={graphScopeIdError}>
      <Input
        ref={graphScopeIdInputRef}
        name="group_id"
        required
        maxLength={nativeMaxLength(GRAPH_SCOPE_MAX_LENGTH)}
        placeholder="必填，例如 team-knowledge"
        onChange={onGraphScopeIdChange}
        onInvalid={onScopeInvalid}
      />
    </Field>
  </div>
}

function Field({ id, label, children, error = '', hint = '' }) {
  const generatedId = useId()
  const items = React.Children.toArray(children)
  const knownControlIndex = items.findIndex((child) => React.isValidElement(child) && (
    child.type === Input
    || child.type === TextArea
    || (typeof child.type === 'string' && ['input', 'textarea', 'select'].includes(child.type))
  ))
  const controlIndex = knownControlIndex >= 0
    ? knownControlIndex
    : items.findIndex((child) => React.isValidElement(child) && typeof child.type !== 'string')
  const control = controlIndex >= 0 ? items[controlIndex] : null
  const inputId = control?.props.id ?? id ?? generatedId
  const errorId = `${inputId}-error`
  const hintId = `${inputId}-hint`
  const controlProps = control && {
    id: inputId,
    ...(hint || error ? {
      'aria-describedby': [control.props['aria-describedby'], hint ? hintId : '', error ? errorId : ''].filter(Boolean).join(' '),
    } : {}),
    ...(error ? { 'aria-invalid': true } : {}),
  }
  const renderedChildren = control
    ? items.map((child, index) => index === controlIndex ? React.cloneElement(child, controlProps) : child)
    : children
  return <FormControl className="field-control" hasError={Boolean(error)}>
    <Label htmlFor={inputId}>{label}</Label>
    {renderedChildren}
    {hint && <span id={hintId} className="secondary-text field-hint">{hint}</span>}
    {error && <span id={errorId} className="field-error" role="alert">{error}</span>}
  </FormControl>
}

export function ScenarioDraftForm({
  dialog,
  saving = false,
  error = '',
  nameError = '',
  nameInputRef,
  onNameChange,
  onNameInvalid,
  onSubmit,
  onCancel,
}) {
  return <form className="form-grid" onSubmit={onSubmit}>
    <Field label="场景名称" error={nameError}>
      <Input
        ref={nameInputRef}
        name="name"
        defaultValue={dialog.name}
        required
        maxLength={SCENARIO_NAME_MAX_LENGTH}
        onChange={onNameChange}
        onInvalid={onNameInvalid}
      />
    </Field>
    <Field label="场景说明"><TextArea name="description" defaultValue={dialog.description} rows={2} maxLength={2000} /></Field>
    <ScenarioJsonField
      key={`situation-${dialog.templateId || 'new'}`}
      name="initial_situation"
      label="初始态势"
      initialJson={dialog.initial_situation}
      shape="object"
    />
    <ScenarioJsonField
      key={`forces-${dialog.templateId || 'new'}`}
      name="forces"
      label="兵力配置"
      initialJson={dialog.forces}
      shape="forces"
    />
    <ScenarioJsonField
      key={`objectives-${dialog.templateId || 'new'}`}
      name="objectives"
      label="任务目标"
      initialJson={dialog.objectives}
      shape="strings"
    />
    <ScenarioJsonField
      key={`constraints-${dialog.templateId || 'new'}`}
      name="constraints"
      label="约束条件"
      initialJson={dialog.constraints}
      shape="strings"
    />
    <details className="advanced-fields scenario-advanced-parameters">
      <summary>扩展参数 JSON</summary>
      <Field label="扩展参数对象"><TextArea name="parameters" defaultValue={dialog.parameters} rows={4} required /></Field>
    </details>
    <details className="advanced-fields scenario-advanced-parameters">
      <summary>阶段 / 单位 / 结构化来源 JSON（可选）</summary>
      <input type="hidden" name="schema_version" value={dialog.schema_version ?? 'scenario.template.v1'} readOnly />
      <Field label="阶段配置 JSON 数组"><TextArea name="stages" defaultValue={dialog.stages ?? '[]'} rows={4} spellCheck="false" /></Field>
      <Field label="计量单位 JSON 对象"><TextArea name="units" defaultValue={dialog.units ?? '{}'} rows={4} spellCheck="false" /></Field>
      <Field label="单位体系"><Input name="unit_system" defaultValue={dialog.unit_system ?? ''} maxLength={100} placeholder="如 metric 或自定义体系" /></Field>
      <Field label="结构化来源 JSON 对象"><TextArea name="source" defaultValue={dialog.source ?? '{}'} rows={4} spellCheck="false" /></Field>
    </details>
    <Field label="来源说明"><Input name="source_reference" defaultValue={dialog.source_reference} maxLength={500} placeholder="引用或补充说明" /></Field>
    {error && <Callout variant="danger" title="保存失败" description={error} />}
    <div className="modal-actions"><Button variant="secondary" type="button" onClick={onCancel} disabled={saving}>取消</Button><Button variant="primary" type="submit" disabled={saving}>{saving ? '保存中…' : '保存草稿'}</Button></div>
  </form>
}

export function DropdownField({ label, value, onValueChange, options, required = false, name = '', disabled = false }) {
  const fieldId = useId()
  return <FormControl className="field-control">
    <Label id={`${fieldId}-label`} htmlFor={fieldId}>{label}</Label>
    <Select value={value} onValueChange={onValueChange} required={required} disabled={disabled}>
      <SelectTrigger id={fieldId} aria-labelledby={`${fieldId}-label`} disabled={disabled}><SelectValue /></SelectTrigger>
      <SelectContent>{options.map((option) => <SelectItem key={option.value} value={option.value}>{option.label}</SelectItem>)}</SelectContent>
    </Select>
    {name && <input type="hidden" name={name} value={value} disabled={disabled} />}
  </FormControl>
}

function MultiSelectField({ label, values, onValuesChange, options }) {
  const fieldId = useId()
  return <FormControl className="field-control">
    <Label htmlFor={fieldId}>{label}</Label>
    <select
      id={fieldId}
      multiple
      size={Math.min(4, Math.max(2, options.length))}
      value={values}
      aria-describedby={`${fieldId}-hint`}
      onChange={(event) => onValuesChange([...event.target.selectedOptions].map((option) => option.value))}
    >
      {options.map((option) => <option key={option} value={option}>{option}</option>)}
    </select>
    <span id={`${fieldId}-hint`} className="secondary-text">{options.length ? '可多选；未选择表示全部。' : '暂无可选记录。'}</span>
  </FormControl>
}

function ScenarioJsonField({ name, label, initialJson, shape }) {
  const initialRaw = typeof initialJson === 'string'
    ? initialJson
    : initialJson == null
      ? ''
      : JSON.stringify(initialJson, null, 2) ?? ''
  const initial = parseScenarioEditorJson(initialRaw, shape)
  const initialView = initial.valid ? scenarioEditorStructuredView(initial.value) : null
  const initialStructuredAvailable = Boolean(initialView?.available)
  const initialNotice = initialStructuredAvailable
    ? ''
    : initial.valid
      ? `当前 ${label} 包含超过 ${initialView.limit} 个 JSON 值，超过结构化编辑器展示上限；完整内容保留在高级 JSON 编辑中。`
      : `当前 ${label} 无法安全展开为结构化字段；原始 JSON 内容保持不变，请展开高级 JSON 编辑检查或修正。`
  const [value, setValue] = useState(() => initialStructuredAvailable ? initial.value : null)
  const [raw, setRaw] = useState(initialRaw)
  const [jsonError, setJsonError] = useState(initial.error)
  const [structuredNotice, setStructuredNotice] = useState(initialNotice)
  const [jsonRevision, setJsonRevision] = useState(0)
  const maxJsonBytes = shape === 'forces' ? SCENARIO_FORCES_MAX_BYTES : SCENARIO_JSON_MAX_BYTES

  function updateStructuredValue(nextValue) {
    setValue(nextValue)
    setRaw(JSON.stringify(nextValue, null, 2))
    setJsonError('')
    setStructuredNotice('')
  }

  function updateJson(event) {
    const nextRaw = event.target.value
    const result = parseScenarioEditorJson(nextRaw, shape)
    setRaw(nextRaw)
    setJsonError(result.error)
    if (!result.valid) {
      setValue(null)
      setStructuredNotice(`当前 ${label} 无法安全展开为结构化字段；原始 JSON 内容保持不变，请展开高级 JSON 编辑检查或修正。`)
      return
    }
    const view = scenarioEditorStructuredView(result.value)
    if (!view.available) {
      setValue(null)
      setStructuredNotice(`当前 ${label} 包含超过 ${view.limit} 个 JSON 值，超过结构化编辑器展示上限；完整内容保留在高级 JSON 编辑中。`)
      return
    }
    setValue(result.value)
    setStructuredNotice('')
    setJsonRevision((revision) => revision + 1)
  }

  return <fieldset className="scenario-editor-group">
    <legend>{label}</legend>
    <input type="hidden" name={name} value={raw} readOnly />
    {value !== null && shape === 'object' && <ScenarioObjectFields key={jsonRevision} value={value} onChange={updateStructuredValue} label={label} />}
    {value !== null && shape === 'forces' && <ScenarioArrayFields key={jsonRevision} value={value} onChange={updateStructuredValue} label={label} forceItems />}
    {value !== null && shape === 'strings' && <ScenarioArrayFields key={jsonRevision} value={value} onChange={updateStructuredValue} label={label} stringItems />}
    {structuredNotice && <Callout variant="warning" title="结构化编辑器不可用" description={structuredNotice} />}
    <details className="advanced-fields scenario-json-advanced">
      <summary>高级 JSON 编辑</summary>
      <Field
        label={`${label} JSON`}
        hint={`最多 ${maxJsonBytes} 字节（UTF-8）、${SCENARIO_JSON_MAX_DEPTH} 层嵌套、${SCENARIO_JSON_MAX_NODES} 个 JSON 值；超限时仅保留原始文本，不在页面展开。`}
      >
        <TextArea value={raw} onChange={updateJson} rows={5} spellCheck="false" aria-invalid={Boolean(jsonError)} />
      </Field>
      {jsonError && <Callout variant="danger" title="JSON 尚未应用" description={jsonError} />}
    </details>
  </fieldset>
}

function ScenarioObjectFields({ value, onChange, label }) {
  const entries = Object.entries(value)

  function addField() {
    let nextKey = `field_${entries.length + 1}`
    while (Object.hasOwn(value, nextKey)) nextKey = `${nextKey}_1`
    onChange(replaceObjectField(value, nextKey, ''))
  }

  return <div className="scenario-object-editor">
    {entries.map(([key, fieldValue], index) => <div className="scenario-object-entry" key={index}>
      <ScenarioObjectKey
        fieldKey={key}
        existingKeys={entries.map(([existingKey]) => existingKey)}
        onCommit={(nextKey) => onChange(renameObjectField(value, key, nextKey))}
      />
      <ScenarioValueEditor
        value={fieldValue}
        label={`${label} ${key}`}
        onChange={(nextValue) => onChange(replaceObjectField(value, key, nextValue))}
      />
      <IconButton type="button" icon={<X size={15} />} aria-label={`移除字段 ${key}`} title="移除字段" variant="tertiary" onClick={() => onChange(removeObjectField(value, key))} />
    </div>)}
    {!entries.length && <div className="empty-state scenario-editor-empty">尚未添加字段</div>}
    <Button type="button" variant="secondary" size="small" iconLeft={<Plus size={15} />} onClick={addField}>添加字段</Button>
  </div>
}

function ScenarioObjectKey({ fieldKey, existingKeys, onCommit }) {
  const [draft, setDraft] = useState(fieldKey)
  const [error, setError] = useState('')

  useEffect(() => {
    setDraft(fieldKey)
    setError('')
  }, [fieldKey])

  function commit(event) {
    const nextKey = draft.trim()
    const duplicate = nextKey !== fieldKey && existingKeys.includes(nextKey)
    const nextError = !nextKey ? '字段名不能为空。' : duplicate ? '字段名不能重复。' : ''
    setError(nextError)
    event.currentTarget.setCustomValidity(nextError)
    if (!nextError) onCommit(nextKey)
  }

  return <Field label="字段名称" error={error}>
    <Input
      value={draft}
      required
      aria-invalid={Boolean(error)}
      onChange={(event) => {
        setDraft(event.target.value)
        setError('')
        event.currentTarget.setCustomValidity('')
      }}
      onBlur={commit}
    />
  </Field>
}

const scenarioValueTypeOptions = [
  { value: 'string', label: '文本' },
  { value: 'number', label: '数字' },
  { value: 'boolean', label: '是 / 否' },
  { value: 'null', label: '空值' },
  { value: 'object', label: '对象' },
  { value: 'array', label: '数组' },
]

function ScenarioValueEditor({ value, label, onChange }) {
  const type = jsonValueType(value)

  function changeType(nextType) {
    const defaults = { string: '', number: 0, boolean: false, null: null, object: {}, array: [] }
    onChange(defaults[nextType])
  }

  return <div className="scenario-value-editor">
    <DropdownField label="值类型" value={type} onValueChange={changeType} options={scenarioValueTypeOptions} />
    {type === 'string' && <Field label="字段值"><Input value={value} onChange={(event) => onChange(event.target.value)} /></Field>}
    {type === 'number' && <ScenarioNumberInput value={value} onChange={onChange} />}
    {type === 'boolean' && <DropdownField label="字段值" value={String(value)} onValueChange={(nextValue) => onChange(nextValue === 'true')} options={[{ value: 'true', label: '是' }, { value: 'false', label: '否' }]} />}
    {type === 'null' && <span className="scenario-null-value">空值</span>}
    {type === 'object' && <details className="scenario-nested-value">
      <summary>编辑对象（{Object.keys(value).length} 个字段）</summary>
      <ScenarioObjectFields value={value} onChange={onChange} label={label} />
    </details>}
    {type === 'array' && <details className="scenario-nested-value">
      <summary>编辑数组（{value.length} 项）</summary>
      <ScenarioArrayFields value={value} onChange={onChange} label={label} />
    </details>}
  </div>
}

function ScenarioNumberInput({ value, onChange }) {
  const [draft, setDraft] = useState(String(value))
  const [error, setError] = useState('')

  useEffect(() => {
    setDraft(String(value))
    setError('')
  }, [value])

  return <Field label="字段值" error={error}>
    <Input
      type="text"
      inputMode="decimal"
      value={draft}
      required
      aria-invalid={Boolean(error)}
      onChange={(event) => {
        const nextDraft = event.target.value
        const parsed = parseScenarioNumberDraft(nextDraft)
        const nextError = parsed.error
        setDraft(nextDraft)
        setError(nextError)
        event.currentTarget.setCustomValidity(nextError)
        if (parsed.valid) onChange(parsed.value)
      }}
    />
  </Field>
}

function ScenarioArrayFields({ value, onChange, label, stringItems = false, forceItems = false }) {
  function addItem() {
    const next = stringItems ? '' : forceItems ? {} : null
    onChange([...value, next])
  }

  return <div className={forceItems ? 'scenario-array-editor scenario-force-editor' : 'scenario-array-editor'}>
    {value.map((item, index) => <div className={forceItems ? 'scenario-array-entry scenario-force-entry' : 'scenario-array-entry'} key={index}>
      {forceItems
        ? <>
          <div className="scenario-force-heading"><strong>兵力记录 {index + 1}</strong><IconButton type="button" icon={<X size={15} />} aria-label={`移除兵力记录 ${index + 1}`} title="移除兵力记录" variant="tertiary" onClick={() => onChange(removeArrayItem(value, index))} /></div>
          <ScenarioObjectFields value={item} onChange={(nextValue) => onChange(replaceArrayItem(value, index, nextValue))} label={`兵力记录 ${index + 1}`} />
        </>
        : stringItems
          ? <>
            <Field label={`${label} ${index + 1}`}><Input value={item} required onChange={(event) => onChange(replaceArrayItem(value, index, event.target.value))} /></Field>
            <IconButton type="button" icon={<X size={15} />} aria-label={`移除${label} ${index + 1}`} title={`移除${label}`} variant="tertiary" onClick={() => onChange(removeArrayItem(value, index))} />
          </>
          : <>
            <ScenarioValueEditor value={item} label={`${label} ${index + 1}`} onChange={(nextValue) => onChange(replaceArrayItem(value, index, nextValue))} />
            <IconButton type="button" icon={<X size={15} />} aria-label={`移除数组项 ${index + 1}`} title="移除数组项" variant="tertiary" onClick={() => onChange(removeArrayItem(value, index))} />
          </>}
    </div>)}
    {!value.length && <div className="empty-state scenario-editor-empty">尚未添加内容</div>}
    <Button type="button" variant="secondary" size="small" iconLeft={<Plus size={15} />} onClick={addItem}>
      {forceItems ? '添加兵力记录' : stringItems ? `添加${label}` : '添加数组项'}
    </Button>
  </div>
}

export function GenerationUncoveredUnits({ result }) {
  const unitIds = Array.isArray(result?.uncovered_coverage_unit_ids)
    ? result.uncovered_coverage_unit_ids
    : []
  if (!unitIds.length) return null
  return <div className="coverage-uncovered">
    <h3>未覆盖关系单元（{unitIds.length}）</h3>
    <ul>{describeGenerationUncoveredCoverageUnits(result).map((unit) => (
      <li key={unit.unitId}>{unit.label ? <><span>{unit.label}</span><code>{unit.unitId}</code></> : <code>{unit.unitId}</code>}</li>
    ))}</ul>
  </div>
}

export function GenerationCoverageInventories({ result }) {
  const inventories = [
    {
      kind: 'relation',
      title: '关系类型覆盖清单',
      note: '仅统计配置目标检索返回的已验证候选关系类型，受候选上限约束且非穷尽。',
    },
    {
      kind: 'source',
      title: '来源覆盖清单',
      note: '仅统计配置目标检索返回的已验证候选主来源（document_id），受候选上限约束且非穷尽。',
    },
  ]
  return <div className="coverage-inventories">
    {inventories.map(({ kind, title, note }) => {
      const inventory = describeGenerationCoverageInventory(result, kind)
      return <section className="coverage-inventory" key={kind} aria-label={title}>
        <h3>{title}</h3>
        <p className="secondary-text">{note}</p>
        {inventory.status === 'missing'
          ? <p className="secondary-text">旧结果未记录该清单，不能视为零覆盖。</p>
          : inventory.status === 'invalid'
            ? <p className="secondary-text">覆盖清单数据格式无效，无法展示。</p>
          : inventory.entries.length
            ? <ul>{inventory.entries.map((entry, index) => <li key={`${entry.identity || 'missing'}:${index}`}>
              <code>{entry.identityAvailable ? entry.identity : GENERATION_UNAVAILABLE_TEXT}</code>
              <span>候选单元 {entry.candidateCount}</span>
              <span>已覆盖 {entry.coveredCount}</span>
              <span>未覆盖 {entry.uncoveredCount}</span>
            </li>)}</ul>
            : <p className="secondary-text">服务端未返回可归属的候选单元。</p>}
      </section>
    })}
  </div>
}

export function GraphReviewSourcePreview({ evidence, onLoadPageImage, onStateChange }) {
  const pageRange = graphReviewPageRange(evidence)
  const pageNumbers = pageRange.pageNumbers
  const pageRangeBlocked = pageRange.status === 'invalid' || pageRange.status === 'exceeded'
  const [selectedPageNumber, setSelectedPageNumber] = useState(pageNumbers[0] ?? null)
  const [pageImageUrl, setPageImageUrl] = useState('')
  const [pageImageState, setPageImageState] = useState({
    loading: pageRange.status === 'ready',
    error: '',
  })
  const [imageRequest, setImageRequest] = useState(0)
  const onStateChangeRef = useRef(onStateChange)
  onStateChangeRef.current = onStateChange

  useEffect(() => {
    if (!pageNumbers.includes(selectedPageNumber)) {
      setSelectedPageNumber(pageNumbers[0] ?? null)
    }
  }, [evidence.document_id, evidence.episode_id, evidence.page_start, evidence.page_end])

  useEffect(() => {
    let active = true
    let objectUrl = ''
    if (pageRangeBlocked) {
      setPageImageUrl('')
      setPageImageState({ loading: false, error: '' })
      onStateChangeRef.current?.({ loading: false, error: pageRange.message })
      return undefined
    }
    if (!selectedPageNumber || !pageNumbers.includes(selectedPageNumber)) {
      setPageImageUrl('')
      setPageImageState({ loading: false, error: '' })
      onStateChangeRef.current?.({ loading: false, error: '' })
      return undefined
    }
    setPageImageUrl('')
    setPageImageState({ loading: true, error: '' })
    onStateChangeRef.current?.({ loading: true, error: '' })
    onLoadPageImage(evidence.document_id, selectedPageNumber).then(({ blob }) => {
      objectUrl = URL.createObjectURL(blob)
      if (!active) {
        URL.revokeObjectURL(objectUrl)
        return
      }
      setPageImageUrl(objectUrl)
      setPageImageState({ loading: false, error: '' })
      onStateChangeRef.current?.({ loading: false, error: '' })
    }).catch((error) => {
      if (!active) return
      setPageImageUrl('')
      const pageError = formatUserFacingError(error, { fallback: '原始页面读取失败，请稍后重试；如持续失败，请联系管理员。' })
      setPageImageState({ loading: false, error: pageError })
      onStateChangeRef.current?.({ loading: false, error: pageError })
    })
    return () => {
      active = false
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [
    evidence.document_id,
    evidence.episode_id,
    imageRequest,
    onLoadPageImage,
    pageRange.message,
    pageRange.status,
    selectedPageNumber,
  ])

  const selectedPageIndex = pageNumbers.indexOf(selectedPageNumber)
  return <article className="graph-review-source">
    <GraphEvidenceSourceMeta
      className="graph-review-source-heading"
      title={evidence.source_title || evidence.document_id || '未关联文档'}
      pageStart={evidence.page_start}
      pageEnd={evidence.page_end}
      locators={evidence.source_locators}
      titleTag="strong"
    />
    {(evidence.author || evidence.source_url || evidence.authorization_note || evidence.usage_note) && <div className="source-declaration-line">
      {evidence.author ? `作者：${evidence.author}` : ''}
      {evidence.author && evidence.source_url ? ' · ' : ''}
      {evidence.source_url ? `来源：${evidence.source_url}` : ''}
      {(evidence.author || evidence.source_url) && (evidence.authorization_note || evidence.usage_note) ? ' · ' : ''}
      {evidence.authorization_note ? `授权说明：${evidence.authorization_note}` : ''}
      {evidence.authorization_note && evidence.usage_note ? ' · ' : ''}
      {evidence.usage_note ? `用途说明：${evidence.usage_note}` : ''}
    </div>}
    <p>{evidence.excerpt || '来源片段没有可显示文本。'}</p>
    {evidence.full_excerpt && <details><summary>查看完整来源分块 · {evidence.full_excerpt.length} 字</summary><p>{evidence.full_excerpt}</p></details>}
    {pageRange.status === 'ready' ? <section className="graph-review-source-preview" aria-label={`${evidence.source_title || evidence.document_id} 原始页面核对`}>
      <div className="page-content-block-heading"><h4>原始页面核对</h4><span>复核保存前请对照原始页面与来源定位</span></div>
      <div className="graph-review-page-controls">
        <IconButton icon={<ChevronLeft size={14} />} aria-label="上一来源页" title="上一来源页" variant="tertiary" disabled={selectedPageIndex <= 0 || pageImageState.loading} onClick={() => setSelectedPageNumber(pageNumbers[selectedPageIndex - 1])} />
        <span>第 {selectedPageNumber} 页 · {selectedPageIndex + 1} / {pageNumbers.length}</span>
        <IconButton icon={<ChevronRight size={14} />} aria-label="下一来源页" title="下一来源页" variant="tertiary" disabled={selectedPageIndex < 0 || selectedPageIndex >= pageNumbers.length - 1 || pageImageState.loading} onClick={() => setSelectedPageNumber(pageNumbers[selectedPageIndex + 1])} />
      </div>
      {pageImageState.loading && <div className="loading-state">正在加载第 {selectedPageNumber} 页原始页面…</div>}
      {pageImageState.error && <div className="detail-error-row"><Callout variant="danger" title="原始页面不可用" description={pageImageState.error} /><Button variant="secondary" size="small" onClick={() => setImageRequest((current) => current + 1)}>重试原图</Button></div>}
      {!pageImageState.loading && !pageImageState.error && pageImageUrl && <img className="page-image-preview" src={pageImageUrl} alt={`${evidence.source_title || evidence.document_id} 第 ${selectedPageNumber} 页原始页面`} />}
    </section> : pageRange.status === 'exceeded' ? <section className="graph-review-source-preview" role="alert">
      <div className="page-content-block-heading"><h4>页码范围超出支持上限</h4><span>{pageRange.message}</span></div>
    </section> : pageRange.status === 'invalid' ? <section className="graph-review-source-preview" role="alert">
      <div className="page-content-block-heading"><h4>来源页码无效</h4><span>{pageRange.message}</span></div>
    </section> : <section className="graph-review-source-preview"><div className="page-content-block-heading"><h4>来源定位核对</h4><span>此来源没有 PDF 页码，请按结构 locator 对照完整分块。</span></div></section>}
  </article>
}

function Modal({ title, description, onClose, closeDisabled = false, className = '', onCloseAutoFocus, children }) {
  return <DialogPrimitive.Root open onOpenChange={(open) => { if (!open && !closeDisabled) onClose() }}>
    <DialogPrimitive.Portal>
      <DialogPrimitive.Overlay className="modal-backdrop" />
      <DialogPrimitive.Content
        className={`modal-panel ${className}`}
        onCloseAutoFocus={onCloseAutoFocus}
        onEscapeKeyDown={(event) => { if (closeDisabled) event.preventDefault() }}
        onInteractOutside={(event) => { if (closeDisabled) event.preventDefault() }}
      >
        <div className="modal-heading"><div><DialogPrimitive.Title asChild><h2>{title}</h2></DialogPrimitive.Title>{description && <DialogPrimitive.Description asChild><p>{description}</p></DialogPrimitive.Description>}</div><IconButton icon={<X size={18} />} aria-label="关闭对话框" variant="tertiary" onClick={onClose} disabled={closeDisabled} /></div>
        {children}
      </DialogPrimitive.Content>
    </DialogPrimitive.Portal>
  </DialogPrimitive.Root>
}

export function DocumentDetailView({
  document,
  loading,
  pageOffset,
  onPageOffsetChange,
  selectedPageNumber,
  onSelectedPageChange,
  onRefresh,
  enrichmentJobs,
  onCancelJob,
  onEnrichPages,
  onLoadPageImage,
  canWrite = false,
  canManageExportPolicy = false,
  canManageDeletionRequest = false,
  onExportPolicySaved,
}) {
  const [selectedPageNumbers, setSelectedPageNumbers] = useState([])
  const [sourceBlockPage, setSourceBlockPage] = useState(0)
  const [chunkPage, setChunkPage] = useState(0)
  const [chunkOnlyAnomalies, setChunkOnlyAnomalies] = useState(false)
  const [enrichmentSubmitting, setEnrichmentSubmitting] = useState(false)
  const enrichmentSubmittingRef = useRef(false)
  const [enrichmentError, setEnrichmentError] = useState('')
  // The crop stays bound to the page it was applied for; switching pages shows
  // the full page instead of reusing a stale rectangle.
  const [pageRegion, setPageRegion] = useState(null)
  const [chunkProfile, setChunkProfile] = useState(() => ({
    chunking_strategy_version: resolveInitialChunkStrategyVersion(document.chunking_strategy_version),
    chunk_min_characters: String(document.chunk_min_characters),
    chunk_max_characters: String(document.chunk_max_characters),
    chunk_overlap_characters: String(document.chunk_overlap_characters),
  }))
  const [chunkPreview, setChunkPreview] = useState(null)
  const [chunkPreviewContext, setChunkPreviewContext] = useState(null)
  const [chunkProfileState, setChunkProfileState] = useState({ loading: false, operation: '', error: '' })
  const chunkProfileStateRef = useRef(chunkProfileState)
  chunkProfileStateRef.current = chunkProfileState
  const chunkPreviewRequest = useRef(0)
  const chunkProfileController = useRef(null)
  const chunkProfileDocumentId = useRef(document.document_id)
  // 'preview' | 'apply' while a cancelled-result notice is visible, else ''.
  const [chunkProfileCancelled, setChunkProfileCancelled] = useState('')
  function abortChunkProfileController() {
    const controller = chunkProfileController.current
    chunkProfileController.current = null
    if (controller && !controller.signal.aborted) {
      try { controller.abort() } catch { /* best effort */ }
    }
    return controller
  }
  useEffect(() => () => {
    abortChunkProfileController()
  }, [])
  const currentChunkRequestSnapshot = useRef('')
  currentChunkRequestSnapshot.current = chunkProfileRequestKey(chunkProfile)
  const documentSourceSnapshot = useMemo(
    () => JSON.stringify([document.document_id, document.source_blocks ?? []]),
    [document.document_id, document.source_blocks],
  )
  const chunkDocumentSnapshot = useMemo(
    () => ({
      chunking_strategy_version: document.chunking_strategy_version,
      chunk_min_characters: document.chunk_min_characters,
      chunk_max_characters: document.chunk_max_characters,
      chunk_overlap_characters: document.chunk_overlap_characters,
      chunks: document.chunks ?? [],
    }),
    [
      document.chunking_strategy_version,
      document.chunk_min_characters,
      document.chunk_max_characters,
      document.chunk_overlap_characters,
      document.chunks,
    ],
  )
  const chunkDocumentProfileSnapshot = useMemo(
    () => JSON.stringify([
      document.document_id,
      document.corpus_id ?? '',
      document.group_id ?? '',
      document.chunking_strategy_version ?? '',
      document.chunk_min_characters,
      document.chunk_max_characters,
      document.chunk_overlap_characters,
    ]),
    [
      document.document_id,
      document.corpus_id,
      document.group_id,
      document.chunking_strategy_version,
      document.chunk_min_characters,
      document.chunk_max_characters,
      document.chunk_overlap_characters,
    ],
  )
  const currentDocumentSourceSnapshot = useRef(documentSourceSnapshot)
  currentDocumentSourceSnapshot.current = documentSourceSnapshot
  useEffect(() => {
    setSelectedPageNumbers([])
    setSourceBlockPage(0)
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
    setEnrichmentError('')
  }, [document.document_id])
  useEffect(() => {
    setChunkProfile({
      chunking_strategy_version: resolveInitialChunkStrategyVersion(document.chunking_strategy_version),
      chunk_min_characters: String(document.chunk_min_characters),
      chunk_max_characters: String(document.chunk_max_characters),
      chunk_overlap_characters: String(document.chunk_overlap_characters),
    })
    const currentState = chunkProfileStateRef.current
    const activeController = chunkProfileController.current
    const documentChanged = chunkProfileDocumentId.current !== document.document_id
    chunkProfileDocumentId.current = document.document_id
    abortChunkProfileController()
    chunkPreviewRequest.current += 1
    setChunkPreview(null)
    setChunkPreviewContext(null)
    if (activeController && currentState.loading) {
      setChunkProfileCancelled(currentState.operation || 'preview')
      setChunkProfileState({ loading: false, operation: '', error: '' })
    } else {
      if (documentChanged) setChunkProfileCancelled('')
      setChunkProfileState(preserveChunkProfileWrite(currentState))
    }
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
  }, [document.document_id, document.chunking_strategy_version, document.chunk_min_characters, document.chunk_max_characters, document.chunk_overlap_characters])
  useEffect(() => {
    const currentState = chunkProfileStateRef.current
    const activeController = chunkProfileController.current
    const documentChanged = chunkProfileDocumentId.current !== document.document_id
    chunkProfileDocumentId.current = document.document_id
    abortChunkProfileController()
    chunkPreviewRequest.current += 1
    setChunkPreview(null)
    setChunkPreviewContext(null)
    if (activeController && currentState.loading) {
      setChunkProfileCancelled(currentState.operation || 'preview')
      setChunkProfileState({ loading: false, operation: '', error: '' })
    } else {
      if (documentChanged) setChunkProfileCancelled('')
      setChunkProfileState(preserveChunkProfileWrite(currentState))
    }
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
  }, [document, documentSourceSnapshot])

  const pages = [...(document.pages ?? [])].sort((left, right) => left.page_number - right.page_number)
  const sourceBlocks = [...(document.source_blocks ?? [])].sort((left, right) => left.sequence - right.sequence)
  const chunkView = useMemo(
    () => buildChunkPreviewModel({ document: chunkDocumentSnapshot, chunkPreview }),
    [chunkDocumentSnapshot, chunkPreview],
  )
  const chunkCount = chunkView.entries.length
  const chunkSummary = chunkView.summary
  const isPdf = document.source_format === 'pdf'
  const integrity = document.integrity_report
  const missingPages = integrity?.missing_pages ?? []
  const duplicateTextPages = integrity?.duplicate_text_pages ?? []
  const emptyTextPages = integrity?.empty_text_pages ?? []
  const unresolvedVisualPages = integrity?.unresolved_visual_pages ?? []
  const structureComplete = integrity?.structure_complete === true
  const declaredPagesLabel = integrity?.declared_page_count_verified ? 'PDF 声明' : '文档记录'
  const pagesPerView = 20
  const pageCount = pages.length
  const pageStart = pageOffset * pagesPerView
  const visiblePages = pages.slice(pageStart, pageStart + pagesPerView)
  const selectedPage = pages.find((page) => page.page_number === selectedPageNumber)
  const activePageRegion = pageRegion && pageRegion.documentId === document.document_id
    && selectedPage && pageRegion.pageNumber === selectedPage.page_number
    ? pageRegion.region
    : null
  const pageImagePreview = usePageImagePreview({
    documentId: selectedPage ? document.document_id : '',
    pageNumber: selectedPage?.page_number,
    region: activePageRegion,
    loadPageImage: onLoadPageImage,
  })
  const sourcePageSize = 30
  const sourcePageStart = sourceBlockPage * sourcePageSize
  const visibleSourceBlocks = sourceBlocks.slice(sourcePageStart, sourcePageStart + sourcePageSize)
  const chunksPerView = 20
  const chunkOnlyAnomaliesActive = chunkOnlyAnomalies && chunkSummary.anomalyCount > 0
  const listedChunkEntries = filterChunkEntries(chunkView.entries, chunkOnlyAnomaliesActive)
  const chunkPageView = chunkPageSlice(listedChunkEntries, chunkPage, chunksPerView)
  const visibleChunkEntries = chunkPageView.items

  const ingestionLocked = document.ingest_status !== 'not_started'
  const chunkProfileRequest = parseChunkProfileForm(chunkProfile)
  const chunkProfileValid = Boolean(chunkProfileRequest)
  const chunkProfileFieldsDisabled = !canWrite || ingestionLocked || loading || chunkProfileState.loading
  const chunkApplyPayload = buildChunkProfileApplyPayload({
    preview: chunkPreview,
    context: chunkPreviewContext,
    request: chunkProfileRequest,
    sourceSnapshot: documentSourceSnapshot,
    profileSnapshot: chunkDocumentProfileSnapshot,
    documentId: document.document_id,
    corpusId: document.corpus_id,
    groupId: document.group_id,
  })
  const canEnrich = canWrite && !ingestionLocked && !loading
  const activeJobs = enrichmentJobs.filter(isActiveJob)
  const completedPageNumbers = new Set(enrichmentJobs
    .filter((job) => job.status === 'succeeded')
    .flatMap((job) => [
      ...(job.result?.processed_pages ?? []),
      ...(job.result?.skipped_pages ?? []),
    ]))
  const latestFailedJob = enrichmentJobs.find((job) => (
    job.status === 'failed'
    && (job.page_numbers ?? []).some((pageNumber) => !completedPageNumbers.has(pageNumber))
  ))
  const activePageNumbers = new Set(activeJobs.flatMap((job) => job.page_numbers ?? job.result?.page_numbers ?? []))
  const pageNeedsEnrichment = (page) => (
    ['pending', 'failed'].includes(page.ocr_status)
    || ['unresolved', 'failed'].includes(page.image_status)
  )
  const eligiblePages = pages.filter((page) => pageNeedsEnrichment(page) && !activePageNumbers.has(page.page_number))
  const eligiblePageKey = eligiblePages.map((page) => page.page_number).join(',')

  function updateChunkProfile(key, value) {
    abortChunkProfileController()
    chunkPreviewRequest.current += 1
    setChunkProfile((current) => ({ ...current, [key]: value }))
    setChunkPreview(null)
    setChunkPreviewContext(null)
    setChunkProfileCancelled('')
    setChunkProfileState({ loading: false, operation: '', error: '' })
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
  }

  function refreshChunkDocument() {
    const currentState = chunkProfileStateRef.current
    const activeController = chunkProfileController.current
    abortChunkProfileController()
    chunkPreviewRequest.current += 1
    setChunkPreview(null)
    setChunkPreviewContext(null)
    if (activeController && currentState.loading) {
      setChunkProfileCancelled(currentState.operation || 'preview')
      setChunkProfileState({ loading: false, operation: '', error: '' })
    } else {
      setChunkProfileCancelled('')
      setChunkProfileState(preserveChunkProfileWrite(currentState))
    }
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
    onRefresh()
  }

  async function previewChunkProfile() {
    const requestProfile = parseChunkProfileForm(chunkProfile)
    if (!canWrite || !requestProfile || ingestionLocked || chunkProfileState.loading) return
    const controller = new AbortController()
    abortChunkProfileController()
    chunkProfileController.current = controller
    const requestId = chunkPreviewRequest.current + 1
    const sourceSnapshot = documentSourceSnapshot
    const profileSnapshot = chunkDocumentProfileSnapshot
    const requestSnapshot = chunkProfileRequestKey(requestProfile)
    chunkPreviewRequest.current = requestId
    setChunkProfileCancelled('')
    setChunkProfileState({ loading: true, operation: 'preview', error: '' })
    try {
      const preview = await documentsApi.previewChunkProfile(document.document_id, requestProfile, { signal: controller.signal })
      if (chunkProfileController.current === controller) chunkProfileController.current = null
      if (!isCurrentChunkProfileRequest({
        requestId,
        latestRequestId: chunkPreviewRequest.current,
        sourceSnapshot,
        latestSourceSnapshot: currentDocumentSourceSnapshot.current,
        profileSnapshot: requestSnapshot,
        latestProfileSnapshot: currentChunkRequestSnapshot.current,
      })) return
      const context = createChunkPreviewContext({
        preview,
        request: requestProfile,
        sourceSnapshot,
        profileSnapshot,
        documentId: document.document_id,
        corpusId: document.corpus_id,
        groupId: document.group_id,
      })
      if (!context) {
        setChunkPreview(null)
        setChunkPreviewContext(null)
        setChunkPage(0)
        setChunkOnlyAnomalies(false)
        setChunkProfileCancelled('')
        setChunkProfileState({
          loading: false,
          operation: '',
          error: '分块预览响应与当前策略或参数不一致，请重新预览。',
        })
        return
      }
      setChunkPreview(preview)
      setChunkPreviewContext(context)
      setChunkPage(0)
      setChunkOnlyAnomalies(false)
      setChunkProfileCancelled('')
      setChunkProfileState({ loading: false, operation: '', error: '' })
    } catch (error) {
      if (!isCurrentChunkProfileRequest({
        requestId,
        latestRequestId: chunkPreviewRequest.current,
        sourceSnapshot,
        latestSourceSnapshot: currentDocumentSourceSnapshot.current,
        profileSnapshot: requestSnapshot,
        latestProfileSnapshot: currentChunkRequestSnapshot.current,
      })) return
      if (isAbortError(error)) {
        setChunkProfileCancelled('preview')
        setChunkProfileState({ loading: false, operation: '', error: '' })
        return
      }
      setChunkProfileCancelled('')
      setChunkProfileState({ loading: false, operation: '', error: formatUserFacingError(error, { prefix: '分块预览失败' }) })
    } finally {
      if (chunkProfileController.current === controller) {
        chunkProfileController.current = null
      }
    }
  }

  function cancelChunkProfileOperation(operation = chunkProfileState.operation) {
    abortChunkProfileController()
    chunkPreviewRequest.current += 1
    setChunkProfileState({ loading: false, operation: '', error: '' })
    setChunkProfileCancelled(operation === 'apply' ? 'apply' : 'preview')
  }

  async function applyChunkProfile() {
    const payload = chunkApplyPayload
    if (!canWrite || !payload || ingestionLocked || chunkProfileState.loading) return
    const controller = new AbortController()
    abortChunkProfileController()
    chunkProfileController.current = controller
    const requestId = chunkPreviewRequest.current + 1
    const sourceSnapshot = documentSourceSnapshot
    const requestSnapshot = chunkProfileRequestKey(chunkProfile)
    chunkPreviewRequest.current = requestId
    setChunkProfileCancelled('')
    setChunkProfileState({ loading: true, operation: 'apply', error: '' })
    try {
      await documentsApi.applyChunkProfile(document.document_id, payload, { signal: controller.signal })
      if (chunkProfileController.current === controller) chunkProfileController.current = null
      if (!isCurrentChunkProfileRequest({
        requestId,
        latestRequestId: chunkPreviewRequest.current,
        sourceSnapshot,
        latestSourceSnapshot: currentDocumentSourceSnapshot.current,
        profileSnapshot: requestSnapshot,
        latestProfileSnapshot: currentChunkRequestSnapshot.current,
      })) return
      setChunkPreview(null)
      setChunkPreviewContext(null)
      setChunkPage(0)
      setChunkOnlyAnomalies(false)
      await onRefresh()
      setChunkProfileState((current) => current.operation === 'apply'
        ? { loading: false, operation: '', error: '' }
        : current)
    } catch (error) {
      if (isAbortError(error)) {
        if (isCurrentChunkProfileRequest({
          requestId,
          latestRequestId: chunkPreviewRequest.current,
          sourceSnapshot,
          latestSourceSnapshot: currentDocumentSourceSnapshot.current,
          profileSnapshot: requestSnapshot,
          latestProfileSnapshot: currentChunkRequestSnapshot.current,
        })) {
          setChunkProfileCancelled('apply')
          setChunkProfileState({ loading: false, operation: '', error: '' })
        }
        return
      }
      if (isCurrentChunkProfileRequest({
        requestId,
        latestRequestId: chunkPreviewRequest.current,
        sourceSnapshot,
        latestSourceSnapshot: currentDocumentSourceSnapshot.current,
        profileSnapshot: requestSnapshot,
        latestProfileSnapshot: currentChunkRequestSnapshot.current,
      })) {
        setChunkPreview(null)
        setChunkPreviewContext(null)
        setChunkPage(0)
        setChunkOnlyAnomalies(false)
        setChunkProfileCancelled('')
        setChunkProfileState({ loading: false, operation: '', error: formatUserFacingError(error, { prefix: '应用分块配置失败' }) })
      } else {
        setChunkProfileState((current) => current.operation === 'apply'
          ? { loading: false, operation: '', error: formatUserFacingError(error, { prefix: '应用分块配置失败' }) }
          : current)
      }
    } finally {
      if (chunkProfileController.current === controller) {
        chunkProfileController.current = null
      }
    }
  }

  useEffect(() => {
    const available = new Set(eligiblePages.map((page) => page.page_number))
    setSelectedPageNumbers((current) => {
      const next = current.filter((pageNumber) => available.has(pageNumber))
      return next.length === current.length ? current : next
    })
  }, [document.document_id, eligiblePageKey])

  function togglePageSelection(pageNumber, checked) {
    setSelectedPageNumbers((current) => checked
      ? [...new Set([...current, pageNumber])].sort((left, right) => left - right)
      : current.filter((value) => value !== pageNumber))
    setEnrichmentError('')
  }

  function selectCurrentPage() {
    if (selectedPage && pageNeedsEnrichment(selectedPage) && !activePageNumbers.has(selectedPage.page_number)) {
      setSelectedPageNumbers([selectedPage.page_number])
      setEnrichmentError('')
    }
  }

  function selectAllPendingPages() {
    setSelectedPageNumbers(eligiblePages.map((page) => page.page_number))
    setEnrichmentError('')
  }

  async function submitEnrichment() {
    if (!canEnrich || !selectedPageNumbers.length || enrichmentSubmitting || enrichmentSubmittingRef.current) return
    const available = new Set(eligiblePages.map((page) => page.page_number))
    const pageNumbers = selectedPageNumbers.filter((pageNumber) => available.has(pageNumber))
    if (!pageNumbers.length) {
      setSelectedPageNumbers([])
      setEnrichmentError('所选页面已完成识别，或已由其他任务处理。请刷新后重新选择。')
      return
    }
    enrichmentSubmittingRef.current = true
    setEnrichmentSubmitting(true)
    setEnrichmentError('')
    try {
      const accepted = await onEnrichPages(document.document_id, pageNumbers)
      if (accepted) setSelectedPageNumbers([])
    } catch (error) {
      setEnrichmentError(formatUserFacingError(error, { prefix: '页面视觉识别提交失败' }))
    } finally {
      enrichmentSubmittingRef.current = false
      setEnrichmentSubmitting(false)
    }
  }

  function showPageBatch(offset) {
    onPageOffsetChange(offset)
    const firstPage = pages[offset * pagesPerView]
    if (firstPage) onSelectedPageChange(firstPage.page_number)
  }

  const ingestionDiagnostic = resolveIngestionDiagnostic({ document })
  return <div className="document-detail-content">
    <div className="document-detail-toolbar">
      <div className="document-detail-meta">
        <span>{document.author || '作者未登记'}</span>
        <span>解析器 {document.parser_version || '未知'}</span>
        <span>切片策略 {formatChunkStrategyLabel(chunkView.profile)}</span>
        <span>{documentSourceFormatLabel(document.source_format)} · {document.page_count > 0 ? `${document.page_count} 页` : `${sourceBlocks.length} 个结构块`} · {chunkCount} 个片段</span>
        <span>分块来源 <strong className={chunkView.profile.isPreview ? 'chunk-source-preview' : 'chunk-source-saved'}>{chunkView.profile.sourceLabel}</strong></span>
        <span>{formatChunkTargetLabel(chunkView.profile)}</span>
        {document.text_encoding && <span>{document.text_encoding}</span>}
        <span>解析状态 <StatusTag status={document.status} label={document.status === 'parsed' ? '已解析' : undefined} /></span>
        <span>图谱状态 <StatusTag status={document.ingest_status} /></span>
      </div>
      <Button variant="secondary" size="small" iconLeft={<RefreshCw size={14} />} disabled={loading} onClick={refreshChunkDocument}>刷新详情</Button>
    </div>
    <div className="document-detail-provenance">
      <div><strong>文档 ID</strong><span>{document.document_id}</span></div>
      <div><strong>语料 / 图谱范围</strong><span>{document.corpus_id} / {document.group_id}</span></div>
      <div><strong>来源</strong><span>{document.source_url || '未登记来源 URL'}</span></div>
      <div><strong>授权说明</strong><span>{document.authorization_note || '未登记'}</span></div>
      <div><strong>用途说明</strong><span>{document.usage_note || '未登记'}</span></div>
      <div><strong>SHA-256</strong><span>{document.file_sha256}</span></div>
    </div>
    {ingestionDiagnostic && <IngestionFailureDiagnostics diagnostic={ingestionDiagnostic} documentId={document.document_id} />}
    <DocumentExportPolicy
      documentId={document.document_id}
      document={document}
      canManage={canManageExportPolicy}
      onPolicyChange={onExportPolicySaved}
    />
    <DocumentDeletionRequest
      documentId={document.document_id}
      document={document}
      canManage={canManageDeletionRequest}
    />
    <Tabs className="document-detail-tabs" defaultValue={isPdf ? 'pages' : 'sources'}>
      <TabsList aria-label="文档详情视图">
        {isPdf
          ? <TabsTrigger value="pages" text="页面与识别" />
          : <TabsTrigger value="sources" text="结构与来源" />}
        <TabsTrigger value="chunks" text="分块预览" />
      </TabsList>
      <TabsContent value={isPdf ? 'pages' : 'sources'} className="document-detail-tab-content">
    {isPdf && integrity && <section className="document-integrity-report" aria-label="PDF 解析完整性">
      <div className="document-integrity-heading">
        <div><h3>解析完整性</h3><span>{declaredPagesLabel} {integrity.declared_page_count} 页 · 实际解析 {integrity.parsed_page_count} 页</span></div>
        <Tag size="sm" variant={structureComplete ? 'success' : 'warning'} text={structureComplete ? '页码结构完整' : '需要检查'} />
      </div>
      <div className="document-integrity-findings">
        <div><strong>缺失页码</strong><span>{formatDetailPageNumbers(missingPages)}</span></div>
        <div><strong>重复文本页</strong><span>{formatDetailPageNumbers(duplicateTextPages)}</span></div>
        <div><strong>文本为空</strong><span>{formatDetailPageNumbers(emptyTextPages)}</span></div>
        <div><strong>未完成视觉识别</strong><span>{formatDetailPageNumbers(unresolvedVisualPages)}</span></div>
        <div><strong>含视觉内容</strong><span>{integrity.visual_pages?.length ?? 0} 页</span></div>
      </div>
    </section>}
    {isPdf && <div className="document-page-workspace">
    <section className="document-pages-section">
      <div className="panel-heading">
        <div><h3>逐页解析状态</h3><p>选择页面查看提取文本、OCR 与图像描述。待识别页支持批量提交视觉识别。</p></div>
        <span className="toolbar-count">{pageCount} 页</span>
      </div>
      {canEnrich && <div className="page-enrichment-toolbar">
        <div className="page-enrichment-selection-actions">
          <Button variant="secondary" size="small" disabled={!selectedPage || !pageNeedsEnrichment(selectedPage) || activePageNumbers.has(selectedPageNumber)} onClick={selectCurrentPage}>选择当前页</Button>
          <Button variant="secondary" size="small" disabled={!eligiblePages.length} onClick={selectAllPendingPages}>全选待处理页（{eligiblePages.length}）</Button>
          <Button variant="tertiary" size="small" disabled={!selectedPageNumbers.length} onClick={() => setSelectedPageNumbers([])}>清空选择</Button>
        </div>
        <Button variant="primary" size="small" iconLeft={<ScanEye size={14} />} disabled={!selectedPageNumbers.length || enrichmentSubmitting} onClick={submitEnrichment}>
          {enrichmentSubmitting ? '正在提交…' : `确认并批量识别（${selectedPageNumbers.length}）`}
        </Button>
      </div>}
      {canEnrich && <Callout variant="info" title="识别数据确认" description="提交后，所选页面的已提取文本和页面图像会发送到服务端配置的视觉模型进行 OCR 与图像识别。" />}
      {canEnrich && !eligiblePages.length && !activeJobs.length && <div className="page-enrichment-empty">没有待处理的 OCR 或图像识别页面。</div>}
      {enrichmentError && <Callout variant="danger" title="批量识别未提交" description={enrichmentError} />}
      {activeJobs.map((job) => <div className="page-enrichment-job" key={job.job_id}>
        <div className="page-enrichment-job-title"><strong>页面视觉识别任务</strong><span>{job.page_numbers?.length ?? job.result?.page_numbers?.length ?? 0} 页 · {job.job_id}</span></div>
        <JobProgress job={job} onCancel={onCancelJob} canCancel={canWrite} />
      </div>)}
      {latestFailedJob && <Callout variant="danger" title="最近的识别任务失败" description={`${latestFailedJob.error || '服务端未提供错误详情'}${latestFailedJob.page_numbers?.length ? `（请求页码 ${latestFailedJob.page_numbers.join('、')}）` : ''}`} />}
      {ingestionLocked && <Callout variant="warning" title="页面不可重新识别" description="图谱摄取已经开始，服务端不再接受页面内容变更，以免来源证据与已写入图谱不一致。" />}
      <div className="page-selector-list" role="list" aria-label="PDF 页面">
        {visiblePages.map((page) => <div
          className={`page-selector-row${selectedPageNumber === page.page_number ? ' is-selected' : ''}`}
          key={page.page_number}
          role="listitem"
        >
          <button
            type="button"
            className="page-selector-main"
            aria-pressed={selectedPageNumber === page.page_number}
            onClick={() => onSelectedPageChange(page.page_number)}
          >
            <strong>第 {page.page_number} 页</strong>
            <span><StatusTag status={page.ocr_status} /><StatusTag status={page.image_status} /></span>
            <small>{page.text?.length ?? 0} 字{page.ocr_confidence == null ? '' : ` · OCR ${(page.ocr_confidence * 100).toFixed(0)}%`}</small>
          </button>
          {canEnrich && <input
            type="checkbox"
            aria-label={`选择第 ${page.page_number} 页进行视觉识别`}
            checked={selectedPageNumbers.includes(page.page_number)}
            disabled={!pageNeedsEnrichment(page) || activePageNumbers.has(page.page_number)}
            onChange={(event) => togglePageSelection(page.page_number, event.target.checked)}
          />}
        </div>)}
        {!pageCount && <div className="empty-state">服务端没有返回页面解析记录。</div>}
      </div>
      {pageCount > pagesPerView && <div className="page-batch-controls">
        <span>显示第 {pageStart + 1}–{Math.min(pageStart + pagesPerView, pageCount)} 页，共 {pageCount} 页</span>
        <div>
          <IconButton icon={<ChevronLeft size={15} />} aria-label="上一组页面" title="上一组页面" variant="secondary" disabled={pageOffset === 0} onClick={() => showPageBatch(pageOffset - 1)} />
          <IconButton icon={<ChevronRight size={15} />} aria-label="下一组页面" title="下一组页面" variant="secondary" disabled={pageStart + pagesPerView >= pageCount} onClick={() => showPageBatch(pageOffset + 1)} />
        </div>
      </div>}
    </section>
    {isPdf && selectedPage && <section className="selected-page-content">
      <div className="panel-heading">
        <div><h3>第 {selectedPage.page_number} 页内容</h3><p>OCR {selectedPage.ocr_confidence == null ? '置信度未提供' : `置信度 ${(selectedPage.ocr_confidence * 100).toFixed(0)}%`}{selectedPage.enrichment_model_id ? ` · 识别模型 ${selectedPage.enrichment_model_id}` : ''}</p></div>
        {canEnrich && pageNeedsEnrichment(selectedPage) && <Button variant="secondary" size="small" onClick={selectCurrentPage}>选择本页</Button>}
      </div>
      <div className="page-content-columns">
        <article className="page-content-block"><h4>页面文本</h4><pre>{selectedPage.layout_items?.length ? selectedPage.layout_items.map((item) => item.text).join('\n\n') : selectedPage.text || '本页未提取到可显示文本。'}</pre></article>
        <article className="page-content-block"><h4>图像描述</h4><pre>{selectedPage.image_description || '本页尚无图像描述。'}</pre></article>
      </div>
      <div className="page-image-preview-block">
        <div className="page-content-block-heading"><h4>原始页面预览</h4><span>来自已登记 PDF 的第 {selectedPage.page_number} 页</span></div>
        {pageImagePreview.loading && <div className="loading-state">正在加载页面预览…</div>}
        {pageImagePreview.error && <Callout variant="warning" title="页面预览不可用" description={pageImagePreview.error} />}
        {!pageImagePreview.loading && !pageImagePreview.error && pageImagePreview.url && <img className="page-image-preview" src={pageImagePreview.url} alt={`第 ${selectedPage.page_number} 页原始页面预览${activePageRegion ? '（已按区域裁剪）' : ''}`} />}
        <PageRegionControls
          key={`${document.document_id}:${selectedPage.page_number}`}
          appliedRegion={activePageRegion}
          onApply={(region) => setPageRegion({
            documentId: document.document_id,
            pageNumber: selectedPage.page_number,
            region,
          })}
          onReset={() => setPageRegion(null)}
        />
      </div>
      {selectedPage.layout_regions?.length > 0 && <div className="page-layout-regions"><strong>版面区域</strong><span>{selectedPage.layout_regions.join(' · ')}</span></div>}
    </section>}
    </div>}
    {!isPdf && <section className="document-source-blocks">
      <div className="panel-heading"><div><h3>文档结构</h3></div><span className="toolbar-count">{sourceBlocks.length} 个来源块</span></div>
      <DataTable headers={['来源位置', '类型', '内容']}>
        {visibleSourceBlocks.map((block) => {
          const textPreview = truncateUnicode(block.text)
          return <TableRow key={block.block_id}>
            <TableCell><GraphEvidenceSourceMeta showTitle={false} locators={[block.locator]} fallbackLabel={`块 ${block.sequence + 1}`} /></TableCell>
            <TableCell><Tag size="sm" variant="neutral" text={block.block_type} /></TableCell>
            <TableCell className="source-block-text"><details><summary>{textPreview.text}</summary><pre>{block.text}</pre></details></TableCell>
          </TableRow>
        })}
        {!sourceBlocks.length && <EmptyRow colSpan={3}>解析器没有返回结构块。</EmptyRow>}
      </DataTable>
      {sourceBlocks.length > sourcePageSize && <div className="page-batch-controls">
        <span>显示第 {sourcePageStart + 1}–{Math.min(sourcePageStart + sourcePageSize, sourceBlocks.length)} 项，共 {sourceBlocks.length} 项</span>
        <div>
          <IconButton icon={<ChevronLeft size={15} />} aria-label="上一组来源块" title="上一组来源块" variant="secondary" disabled={sourceBlockPage === 0} onClick={() => setSourceBlockPage((value) => value - 1)} />
          <IconButton icon={<ChevronRight size={15} />} aria-label="下一组来源块" title="下一组来源块" variant="secondary" disabled={sourcePageStart + sourcePageSize >= sourceBlocks.length} onClick={() => setSourceBlockPage((value) => value + 1)} />
        </div>
      </div>}
    </section>}
      </TabsContent>
      <TabsContent value="chunks" className="document-detail-tab-content">
    <section className="document-chunks-section">
      <div className="panel-heading"><div><h3>分块预览</h3></div><span className="toolbar-count">{chunkCount} 个片段</span></div>
      <div className="chunk-profile-toolbar">
        <div className="chunk-profile-fields">
          <div className="chunk-profile-strategy">
            <DropdownField label="分块策略" value={chunkProfile.chunking_strategy_version} onValueChange={(value) => updateChunkProfile('chunking_strategy_version', value)} options={CHUNK_STRATEGY_OPTIONS} disabled={chunkProfileFieldsDisabled} required />
          </div>
          <Field label="最小字符数"><Input type="number" min="0" max="32000" value={chunkProfile.chunk_min_characters} disabled={chunkProfileFieldsDisabled} onChange={(event) => updateChunkProfile('chunk_min_characters', event.target.value)} /></Field>
          <Field label="最大字符数"><Input type="number" min="256" max="32000" value={chunkProfile.chunk_max_characters} disabled={chunkProfileFieldsDisabled} onChange={(event) => updateChunkProfile('chunk_max_characters', event.target.value)} /></Field>
          <Field label="重叠字符数"><Input type="number" min="0" max="16000" value={chunkProfile.chunk_overlap_characters} disabled={chunkProfileFieldsDisabled} onChange={(event) => updateChunkProfile('chunk_overlap_characters', event.target.value)} /></Field>
        </div>
        <div className="chunk-profile-actions">
          <Button variant="secondary" size="small" iconLeft={<ScanEye size={14} />} disabled={chunkProfileFieldsDisabled || !chunkProfileValid} onClick={previewChunkProfile}>{chunkProfileState.operation === 'preview' ? '生成预览…' : '预览分块'}</Button>
          <Button variant="primary" size="small" iconLeft={<Check size={14} />} disabled={chunkProfileFieldsDisabled || !chunkApplyPayload} onClick={applyChunkProfile}>{chunkProfileState.operation === 'apply' ? '应用中…' : '应用配置'}</Button>
          {chunkProfileState.loading && <Button variant="secondary" size="small" type="button" aria-label={chunkProfileState.operation === 'apply' ? '取消应用分块配置' : '取消预览分块'} onClick={() => cancelChunkProfileOperation(chunkProfileState.operation)}>{chunkProfileState.operation === 'apply' ? '取消应用' : '取消预览'}</Button>}
        </div>
      </div>
      {!canWrite && <p className="chunk-profile-state">当前账号仅可查看文档分块。</p>}
      {ingestionLocked && <p className="chunk-profile-state">图谱摄取已开始，分块配置已锁定。</p>}
      {!chunkProfileValid && <p className="chunk-profile-error">请选择受支持的分块策略，并检查字符数范围；最小长度加重叠长度须小于最大长度。</p>}
      {chunkProfileState.error && <Callout variant="danger" title="分块配置未完成" description={chunkProfileState.error} />}
      {chunkProfileCancelled && <Callout variant="info" title={chunkProfileCancelled === 'apply' ? '分块应用已取消' : '分块预览已取消'} description={chunkProfileCancelled === 'apply' ? '已中止等待应用分块配置；服务端可能仍会完成保存，请刷新详情确认。' : '已中止本次分块预览，可调整参数后重新预览。'} />}
      <ChunkPreviewSummary
        profile={chunkView.profile}
        summary={chunkSummary}
        showOnlyAnomalies={chunkOnlyAnomaliesActive}
        onToggleOnlyAnomalies={(next) => {
          setChunkOnlyAnomalies(next)
          setChunkPage(0)
        }}
      />
      <DataTable headers={['序号', '字符数', '重叠', '来源位置', '内容']}>
        {visibleChunkEntries.map((entry) => {
          const { chunk } = entry
          const textPreview = truncateUnicode(chunk.text)
          return <TableRow key={chunk.chunk_id ?? `chunk-${chunk.sequence ?? entry.index}`}>
            <TableCell>{Number.isInteger(chunk.sequence) ? chunk.sequence + 1 : entry.index + 1}</TableCell>
            <TableCell><div className="chunk-length-cell"><ChunkLengthStatus entry={entry} /></div></TableCell>
            <TableCell>{entry.overlap}</TableCell>
            <TableCell><GraphEvidenceSourceMeta showTitle={false} pageStart={chunk.page_start} pageEnd={chunk.page_end} locators={chunk.source_locators} fallbackLabel="来源定位不可用" /></TableCell>
            <TableCell className="source-block-text"><details><summary>{textPreview.text}</summary><pre>{chunk.text}</pre></details></TableCell>
          </TableRow>
        })}
        {!chunkCount && <EmptyRow colSpan={5}>当前文档没有生成分块。</EmptyRow>}
        {chunkCount > 0 && !listedChunkEntries.length && <EmptyRow colSpan={5}>当前筛选没有符合条件的异常分块。</EmptyRow>}
      </DataTable>
      {listedChunkEntries.length > chunksPerView && <div className="page-batch-controls">
        <span>显示第 {chunkPageView.start + 1}–{chunkPageView.end} 项，共 {listedChunkEntries.length} 项{chunkOnlyAnomaliesActive ? '（仅看异常）' : ''}</span>
        <div>
          <IconButton icon={<ChevronLeft size={15} />} aria-label="上一组分块" title="上一组分块" variant="secondary" disabled={!chunkPageView.hasPrevious} onClick={() => setChunkPage(Math.max(0, chunkPageView.page - 1))} />
          <IconButton icon={<ChevronRight size={15} />} aria-label="下一组分块" title="下一组分块" variant="secondary" disabled={!chunkPageView.hasNext} onClick={() => setChunkPage(chunkPageView.page + 1)} />
        </div>
      </div>}
    </section>
      </TabsContent>
    </Tabs>
  </div>
}

function PlaceholderPanel({ title, description }) {
  return <section className="panel placeholder-panel"><AlertCircle size={20} /><div><h2>{title}</h2><p>{description}</p></div></section>
}

// Root-boundary logout must start the authenticated server revocation while the
// old token is still readable, clear the same client state as an ordinary
// logout, and never wait for a stalled response before showing the login view.
export function beginWorkspaceRootLogout({
  sessionEpoch,
  logout = authApi.logout,
  clear = clearSessionBrowserData,
  storage = sessionStorage,
} = {}) {
  if (sessionEpoch) sessionEpoch.current += 1
  let pending
  try {
    pending = logout()
  } catch {
    pending = null
  }
  clear(undefined, storage)
  return pending && typeof pending.catch === 'function'
    ? pending.catch(() => null)
    : Promise.resolve(null)
}

function App() {
  const sessionEpoch = React.useRef(0)
  const invalidateSession = React.useCallback(() => {
    sessionEpoch.current += 1
  }, [])
  const rootLogout = React.useCallback(() => {
    beginWorkspaceRootLogout({ sessionEpoch })
  }, [sessionEpoch])
  return <WorkspaceRootErrorBoundary
    onHome={() => { window.location.hash = '#overview' }}
    onLogout={rootLogout}
    onSessionInvalidate={invalidateSession}
  >
    <AppContent sessionEpoch={sessionEpoch} />
  </WorkspaceRootErrorBoundary>
}

clearLegacyJobStorage()
createRoot(document.getElementById('app')).render(<App />)
