import React, { useEffect, useId, useMemo, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import * as DialogPrimitive from '@radix-ui/react-dialog'
import {
  Activity, AlertCircle, ArrowRight, Ban, BookOpenText, Check, ChevronLeft, ChevronRight, CircleHelp,
  ClipboardCheck, Eye, FileText, KeyRound, LayoutDashboard, LogOut, Map as MapIcon,
  Download, PackageOpen, Plus, RefreshCw, ScanEye, Search, Settings, ShieldCheck, Sparkles,
  Upload, UserRound, X,
} from 'lucide-react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Input } from '@openuidev/react-ui/Input'
import { Label } from '@openuidev/react-ui/Label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@openuidev/react-ui/Select'
import {
  Table, TableBody, TableCell, TableHead, TableHeader, TableRow,
} from '@openuidev/react-ui/Table'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@openuidev/react-ui/Tabs'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import '@openuidev/react-ui/styles/index.css'
import './styles.css'
import {
  accountApi, authApi, datasetsApi, documentsApi, generationApi, graphApi, isAbortError, jobsApi,
  registerSessionExpiryHandler, samplesApi, scenariosApi, usersApi,
} from './api.js'
import { DocumentExportPolicy } from './DocumentExportPolicy.jsx'
import { DocumentDeletionRequest } from './DocumentDeletionRequest.jsx'
import { formatDisplayDate, formatDisplayDateTime, formatDisplayTime } from './date-format.js'
import { GraphNeighborhood } from './GraphNeighborhood.jsx'
import { GraphResolutionDetails, canViewGraphResolution } from './GraphResolutionDetails.jsx'
import { GraphEvidenceExcerpt, GraphEvidenceSourceMeta } from './GraphEvidenceSource.jsx'
import {
  CorrectionStatusTag,
  GraphEndpointCorrection,
  canCorrectGraphEndpoints,
  isRelationCorrectionStale,
  relationCorrectionState,
  selectGraphRelationAfterSearch,
} from './GraphEndpointCorrection.jsx'
import { loadGraphReviewEvidence } from './graph-review-evidence.js'
import {
  STAGE_EVIDENCE_UNAVAILABLE,
  STAGE_EVIDENCE_UNRECORDED,
  resolveReviewStageEvidence,
} from './review-stage-evidence.js'
import {
  GRAPH_RETRIEVAL_NOTICE,
  activeGraphFilterLabels,
  deriveGraphScopeOptions,
  formatGraphSearchError,
  graphFilterOptionsFromResult,
  graphRelationMutationId,
  graphRelationRetrievalMeta,
  graphRelationSourceSummary,
  graphScopeOptionLabel,
  graphSearchFilterDraft,
  graphSearchSnapshotKey,
  isCurrentGraphSearchRequest,
  normalizeGraphRelation,
  normalizeGraphSearchFilters,
  normalizeGraphSearchResult,
  selectGraphScope,
  withGraphSearchFilters,
} from './graph-search-state.js'
import {
  documentSourceFormatLabel,
  formatBestCompletionReward,
  formatRewardScore,
  isVerifiedSessionIdentity,
  normalizeIdentity,
  normalizeRecordList,
  normalizeRoleList,
  normalizeSample,
  normalizeSampleList,
  normalizeSessionList,
  normalizeUserList,
  readUserScopeField,
} from './api-data.js'
import { describeRecentJob } from './recent-job-display.js'
import { newUserDialogRoles, userRoleValidationError } from './user-role-state.js'
import { AccountIdentityScopes, UserAccountIdentity } from './UserScopeDisplay.jsx'
import { describeScopeAssignment } from './user-scope-display.js'
import { IngestionFailureDiagnostics } from './IngestionFailureDiagnostics.jsx'
import { GenerationFailureDiagnostics } from './GenerationFailureDiagnostics.jsx'
import { resolveGenerationDiagnostic } from './generation-diagnostics.js'
import {
  beginDialogOperation,
  createDialogOperationState,
  invalidateDialogOperation,
  isCurrentDialogOperation,
  settleDialogOperation,
} from './dialog-operation-state.js'
import {
  beginRequest,
  createRequestState,
  invalidateRequest,
  isCurrentRequest,
} from './request-state.js'
import {
  MAX_BATCH_REVIEW_SELECTION,
  batchReviewTargets,
  classifyBatchReviewError,
  createEmptyBatchReviewState,
  formatBatchReviewOutcome,
  formatBatchReviewSummary,
  isBatchReviewEligible,
  mergeReviewTokens,
  normalizeReviewTokens,
  pruneBatchReviewSelection,
  summarizeBatchReviewOutcomes,
  toggleBatchReviewSelection,
  upsertSampleRows,
} from './batch-review.js'
import {
  INGESTION_STAGE_LABELS,
  resolveIngestionDiagnostic,
} from './ingestion-diagnostics.js'
import {
  formatExportFailure,
  formatExportPreparationFailure,
  formatExportPreviewWarnings,
  formatExportSampleIssue,
  formatIngestionFailureToast,
  formatIngestionSubmitFailure,
  formatLoginFailure,
  formatSessionVerificationFailure,
  isSessionCredentialRejection,
} from './user-facing-errors.js'
import {
  clearLegacyJobStorage,
  clearSessionBrowserData,
  createJobSession,
  isActiveJob,
  isCurrentSessionEpoch,
  isCurrentSessionRequest,
} from './job-session-state.js'
import {
  bindExtractionProfileResponse,
  copyExtractionProfileHash,
  createEmptyExtractionProfileDraft,
  extractionProfileCopyContextKey,
  finishExtractionProfileSave,
  getExtractionProfileError,
  getExtractionProfileSave,
  isCurrentExtractionProfileRequest,
  isExtractionProfileMetaCurrent,
  parseExtractionProfileDraft,
  prepareExtractionProfileSubmit,
  resolveExtractionProfileSaveSettlement,
  resolveExtractionProfileView,
  shortenExtractionProfileHash,
  summarizeExtractionProfile,
  withExtractionProfileError,
} from './graph-extraction-profile.js'
import {
  CHUNK_STRATEGY_OPTIONS,
  DEFAULT_CHUNK_STRATEGY_VERSION,
  buildChunkProfileApplyPayload,
  chunkProfileRequestKey,
  createChunkPreviewContext,
  isCurrentChunkProfileRequest,
  normalizeChunkStrategyVersion,
  parseChunkProfileForm,
  preserveChunkProfileWrite,
  resolveInitialChunkStrategyVersion,
} from './chunkProfileState.js'
import {
  ChunkLengthStatus,
  ChunkPreviewSummary,
  buildChunkPreviewModel,
  chunkPageSlice,
  filterChunkEntries,
  formatChunkStrategyLabel,
  formatChunkTargetLabel,
  truncateUnicode,
} from './ChunkPreviewSummary.jsx'
import { PageRegionControls } from './PageRegionControls.jsx'
import { usePageImagePreview } from './usePageImagePreview.js'
import {
  DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES,
  formatDocumentFileSize,
  isSupportedDocumentFileName,
  normalizeDocumentMaxBytes,
  normalizeSupportedExtensions,
} from './document-formats.js'
import { preserveReviewSampleSelection } from './review-sample-selection.js'
import { nextCandidateCompletionId } from './scoring-candidates.js'
import {
  SCENARIO_NAME_MAX_LENGTH,
  SCENARIO_NAME_REQUIRED_ERROR,
  SCENARIO_NAME_TOO_LONG_ERROR,
  isJsonObject,
  jsonValueType,
  parseScenarioNumberDraft,
  parseScenarioEditorJson,
  removeArrayItem,
  removeObjectField,
  renameObjectField,
  replaceArrayItem,
  replaceObjectField,
  validateScenarioName,
} from './scenario-editor-state.js'
import { ScenarioInstanceChangeList, ScenarioInstanceFields } from './ScenarioInstanceFields.jsx'
import { ScenarioRowActions, scenarioDeactivateConfirmation } from './ScenarioRowActions.jsx'
import {
  WorkspacePageContent,
  WorkspacePageErrorBoundary,
  WorkspaceRootErrorBoundary,
} from './WorkspaceErrorBoundary.jsx'
import { WorkspaceToast } from './WorkspaceToast.jsx'
import { dismissWorkspaceToast, workspaceToastAutoDismissMs } from './workspace-toast.js'
import {
  createWorkspaceFocusRequest,
  focusWorkspacePage,
  navigateWorkspaceRoute,
} from './workspace-history.js'
import {
  buildScenarioInstanceRequest,
  canInstantiateScenario,
  createScenarioInstanceFormState,
  createScenarioInstantiationTarget,
  describeScenarioInstantiationResult,
  diffScenarioInstance,
  scenarioTemplateKey,
  syncScenarioInstanceFormState,
  updateScenarioInstanceFormDraft,
  validateScenarioInstantiationScope,
} from './scenario-instance-state.js'
import {
  canIngestDocument,
  countPendingReviewStatusCounts,
  documentDisplayStatus,
  isActionableIngestFailure,
  summarizeOverviewWork,
} from './overview-work-queue.js'
import {
  DEFAULT_PAGE_SIZE,
  EXPORT_HISTORY_PAGE_SIZE,
  mergeTaskSampleCounts,
  pageRangeLabel,
  pageRequestKey,
  previousPageOffset,
  probePageSize,
  splitProbedPage,
} from './pagination.js'
import {
  GENERATION_UNAVAILABLE_TEXT,
  buildCoverageIterationRequest,
  buildGenerationTaskRequest,
  describeGenerationAttemptCount,
  describeGenerationCandidateQuestionCount,
  describeGenerationCoverageInventory,
  describeGenerationCoverageSummary,
  describeGenerationCoverageTableEmpty,
  describeGenerationFailureReason,
  describeGenerationGoalUnitCoverage,
  describeGenerationInstantiation,
  describeGenerationIterationPolicy,
  describeGenerationMetric,
  describeGenerationStopReason,
  describeGenerationStoredSampleCount,
  describeGenerationUncoveredCoverageUnits,
  describeGenerationUncoveredGoals,
  generationThinkTemplateControlProps,
  resolveGenerationRestoreAction,
  shouldLoadGenerationInstantiation,
} from './generation-results-state.js'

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

const statusAppearance = {
  draft: ['草稿', 'warning'],
  in_review: ['待审核', 'warning'],
  needs_review: ['待审核', 'warning'],
  approved: ['已通过', 'success'],
  rejected: ['已拒绝', 'danger'],
  supported: ['证据支持', 'success'],
  partially_supported: ['部分支持', 'warning'],
  unsupported: ['证据不支持', 'danger'],
  stale_review: ['证据已变化', 'warning'],
  queued: ['排队中', 'neutral'],
  retry_wait: ['等待重试', 'warning'],
  running: ['处理中', 'info'],
  succeeded: ['已完成', 'success'],
  question_generation: ['生成问题', 'info'],
  think_generation: ['生成思维过程', 'info'],
  answer_generation: ['生成答案', 'info'],
  scoring: ['教师评分', 'info'],
  review: ['待审核', 'warning'],
  parsing: ['解析文档', 'info'],
  ingesting: ['写入图谱', 'info'],
  cancelled: ['已取消', 'neutral'],
  published: ['已发布', 'success'],
  inactive: ['已停用', 'neutral'],
  completed: ['已完成', 'success'],
  processing: ['处理中', 'info'],
  failed: ['处理失败', 'danger'],
  parsed: ['待入图谱', 'neutral'],
  not_started: ['待入图谱', 'neutral'],
  not_required: ['无需 OCR', 'neutral'],
  pending: ['待 OCR', 'warning'],
  unresolved: ['待识别', 'warning'],
  not_applicable: ['无图像内容', 'neutral'],
}

const PAGE_ENRICHMENT_JOB_TYPE = 'page_enrichment'
const MAX_PAGE_ENRICHMENT_BATCH = 500
const JOB_POLL_INTERVAL_MS = 5000
const GRAPH_SCOPE_OPTIONS_ID = 'graph-scope-options'
const GRAPH_ENTITY_FILTER_OPTIONS_ID = 'graph-entity-filter-options'
const GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID = 'graph-relation-type-filter-options'
const GRAPH_SEARCH_DEFAULT_LIMIT = 10
const GRAPH_FILTER_MAX_LENGTH = 500
const USER_ROLES = [
  ['data_admin', '数据管理员'],
  ['data_preparer', '数据制备'],
  ['reviewer', '审核员'],
  ['read_only', '只读'],
  ['system_admin', '系统管理员'],
]
const JOB_STAGE_LABELS = {
  question_generation: '生成问题',
  think_generation: '生成分析内容',
  answer_generation: '生成答案',
  document_ingestion: '写入图谱',
  ingesting: '写入图谱',
  parsing: '解析文档',
  retry_wait: '等待自动重试',
}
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
  const route = String(hash ?? '').replace(/^#/, '')
  return isWorkspaceRoute(route) ? route : 'overview'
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
  if (!groupId) errors.group_id = DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR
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
  if (JOB_STAGE_LABELS[job.stage]) return JOB_STAGE_LABELS[job.stage]
  if (job.stage) return job.stage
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
  const [text, variant] = statusAppearance[status] ?? [status || '未知', 'neutral']
  return <Tag size="sm" variant={variant} text={label ?? text} />
}

function describeJobEvent(event) {
  const detail = event.detail ?? {}
  const statusLabels = {
    ingested: '已写入',
    skipped_already_ingested: '已存在，跳过',
    failed: '处理失败',
    completed: '已完成',
    claimed: '已领取',
    enqueued: '已排队',
    lease_reclaimed: '已恢复',
    retry_scheduled: '等待重试',
    succeeded: '已完成',
    cancelled: '已取消',
  }
  const pageRange = detail.page_start && detail.page_end
    ? `第 ${detail.page_start}-${detail.page_end} 页`
    : detail.page_number
      ? `第 ${detail.page_number} 页`
      : ''
  const failureLabel = detail.error_code
    ? ` · ${detail.error_code} · ${INGESTION_STAGE_LABELS[detail.failure_stage] ?? detail.failure_stage ?? '入图处理'}`
    : ''

  if (detail.chunk_status) {
    const counts = detail.chunk_entity_count !== undefined
      ? ` · ${detail.chunk_entity_count} 实体 / ${detail.chunk_relationship_count ?? 0} 关系`
      : ''
    return `${statusLabels[detail.chunk_status] ?? detail.chunk_status}${pageRange ? ` · ${pageRange}` : ''}${counts}${detail.chunk_status === 'failed' ? failureLabel : ''}`
  }
  if (detail.page_status) {
    return `${statusLabels[detail.page_status] ?? detail.page_status}${pageRange ? ` · ${pageRange}` : ''}`
  }
  if (detail.completed_chunks !== undefined) {
    return `${detail.completed_chunks}/${detail.total_chunks ?? '?'} 分块 · ${detail.entity_count ?? 0} 实体 / ${detail.relationship_count ?? 0} 关系（本次尝试）`
  }
  return `${statusLabels[event.event_type] ?? event.stage ?? event.event_type}${failureLabel}`
}

function JobEventDetails({ job }) {
  const [isOpen, setIsOpen] = useState(false)
  const [events, setEvents] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!isOpen) return undefined
    let active = true
    let requestPending = false
    let timer

    async function refreshEvents() {
      if (requestPending) return
      requestPending = true
      try {
        const result = await jobsApi.events(job.job_id)
        if (active) {
          setEvents(Array.isArray(result) ? result.slice(-10).reverse() : [])
          setError('')
        }
      } catch (requestError) {
        if (active) setError(requestError.message)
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
    {!ingestionDiagnostic && !generationDiagnostic && (job.error || job.pollError) && <div className="error-note">{job.error || job.pollError}</div>}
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
      : document.ingest_error && <div className="error-note">{document.ingest_error}</div>}</TableCell>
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
  const [authChecking, setAuthChecking] = useState(() => Boolean(sessionStorage.getItem(SESSION_TOKEN_KEY)))
  const [authVerificationError, setAuthVerificationError] = useState('')
  const [identity, setIdentity] = useState(null)
  const [loginOpen, setLoginOpen] = useState(() => !sessionStorage.getItem(SESSION_TOKEN_KEY))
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
  // Full authorized document list for the overview and export filters.
  const [documents, setDocuments] = useState([])
  // The documents workspace reads one page at a time; it must not overwrite the
  // full list that the overview metrics and export scope options depend on.
  const [documentPageItems, setDocumentPageItems] = useState([])
  const [documentState, setDocumentState] = useState({ loading: false, error: '' })
  const [documentPage, setDocumentPage] = useState({ offset: 0, hasMore: false })
  const documentListRequest = useRef(createRequestState())
  const documentAllRequest = useRef(createRequestState())
  const [overviewStats, setOverviewStats] = useState({ loading: false, error: '', pendingReviewCount: null })
  const [documentSearch, setDocumentSearch] = useState('')
  const [documentCorpus, setDocumentCorpus] = useState('')
  const [documentCorpusInput, setDocumentCorpusInput] = useState('')
  const [documentTab, setDocumentTab] = useState('documents')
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
  const graphSearchRequest = useRef(0)
  const graphSearchKey = useRef('')
  const graphScopeManual = useRef(false)
  const autoGraphScope = useRef('')
  const previousGraphScope = useRef(graphScope)
  const identityKey = identity?.user_id ?? identity?.subject ?? ''
  const previousIdentityKey = useRef(identityKey)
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
  const [userDialog, setUserDialog] = useState(null)
  const [userSaving, setUserSaving] = useState(false)
  const [userError, setUserError] = useState('')
  const [sessions, setSessions] = useState([])
  const [sessionsState, setSessionsState] = useState({ loading: false, error: '' })
  const [sessionAction, setSessionAction] = useState('')
  const [passwordState, setPasswordState] = useState({ saving: false, error: '', success: '' })
  const [publishedTemplates, setPublishedTemplates] = useState([])
  const [generationTemplateKey, setGenerationTemplateKey] = useState('')
  const [templateState, setTemplateState] = useState({ loading: false, error: '' })
  const [generationTasks, setGenerationTasks] = useState([])
  const [generationTaskState, setGenerationTaskState] = useState({ loading: false, error: '' })
  const [generationTaskDetail, setGenerationTaskDetail] = useState(emptyGenerationTaskDetail)
  const generationTaskDetailRequest = useRef(createRequestState())
  const [generationSaving, setGenerationSaving] = useState(false)
  const [generationError, setGenerationError] = useState('')
  const [generationFailure, setGenerationFailure] = useState(null)
  const [generationResult, setGenerationResult] = useState(null)
  const [generationSnapshotState, setGenerationSnapshotState] = useState({ loading: false, error: '' })
  const [generationInstantiationState, setGenerationInstantiationState] = useState({ loading: false, error: '' })
  const [generationIncludeThink, setGenerationIncludeThink] = useState(true)
  const [generationCoverageIteration, setGenerationCoverageIteration] = useState(false)
  const [scenarioInstanceFormState, setScenarioInstanceFormState] = useState(() => createScenarioInstanceFormState())
  const [generationTab, setGenerationTab] = useState('configure')
  const [jobs, setJobs] = useState([])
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
  const [includeThink, setIncludeThink] = useState(true)
  const [exportState, setExportState] = useState({ loading: false, error: '', fileName: '', schemaVersion: '' })
  const [exportPreview, setExportPreview] = useState(null)
  const [exportPreviewState, setExportPreviewState] = useState({ loading: false, error: '' })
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
  const exportPreviewRequest = React.useRef(0)
  const generationTemplateRequest = React.useRef(0)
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
    const savedToken = sessionStorage.getItem(SESSION_TOKEN_KEY)
    if (!savedToken) {
      setAuthChecking(false)
      setAuthVerificationError('')
      retrySessionVerificationRef.current = () => {}
      return undefined
    }
    let active = true
    const epoch = sessionEpoch.current
    const verify = () => {
      if (!active || sessionEpoch.current !== epoch) return
      if (sessionStorage.getItem(SESSION_TOKEN_KEY) !== savedToken) return
      const requestId = authVerificationRequest.current + 1
      authVerificationRequest.current = requestId
      setAuthChecking(true)
      setAuthVerificationError('')
      authApi.me().then((result) => {
        if (!active || sessionEpoch.current !== epoch) return
        if (authVerificationRequest.current !== requestId) return
        if (sessionStorage.getItem(SESSION_TOKEN_KEY) !== savedToken) return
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
        if (sessionStorage.getItem(SESSION_TOKEN_KEY) !== savedToken) return
        setAuthChecking(false)
        if (isSessionCredentialRejection(error)) {
          clearSessionBrowserData(undefined, sessionStorage)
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

  useEffect(() => {
    if (!tokenPresent || !identity) return undefined
    let active = true
    const epoch = sessionEpoch.current
    // Request order breaks ties when job records have no distinct server time.
    const snapshotSeq = jobSession.beginList()
    jobsApi.list({ limit: 100 }).then((remoteJobs) => {
      if (!isCurrentSessionRequest(active, epoch, sessionEpoch.current)) return
      if (!Array.isArray(remoteJobs)) return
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
            jobSession.applyPollError(pollRequest, error.message)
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
      const route = window.location.hash.slice(1)
      if (!isWorkspaceRoute(route) || route === pageRef.current) return
      pageRef.current = route
      pageFocusRequest.current.request(route)
      setPage(route)
    }
    window.addEventListener('hashchange', handleHash)
    window.addEventListener('popstate', handleHash)
    const initialRoute = workspaceRouteFromHash(window.location.hash)
    pageRef.current = initialRoute
    pageFocusRequest.current.request(initialRoute)
    setPage(initialRoute)
    window.history.replaceState(null, '', `#${initialRoute}`)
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
    }
  }, [page, scenarioSearch, tokenPresent])

  useEffect(() => {
    if (page !== 'overview' || !tokenPresent) return undefined
    let active = true
    setOverviewStats({ loading: true, error: '', pendingReviewCount: null })
    samplesApi.counts().then((counts) => {
      if (active) {
        setOverviewStats({
          loading: false,
          error: '',
          pendingReviewCount: countPendingReviewStatusCounts(counts?.by_status),
        })
      }
    }).catch((error) => {
      if (active) {
        setOverviewStats({ loading: false, error: error.message, pendingReviewCount: null })
      }
    })
    return () => { active = false }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'generation' || !tokenPresent) return undefined
    reloadGenerationTemplates()
    return () => { generationTemplateRequest.current += 1 }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'generation' || !tokenPresent) return undefined
    let active = true
    async function loadTasks() {
      setGenerationTaskState({ loading: true, error: '' })
      try {
        const [tasks, counts] = await Promise.all([
          generationApi.listTasks(),
          samplesApi.counts(),
        ])
        const records = mergeTaskSampleCounts(tasks, counts?.by_task)
        if (active) {
          setGenerationTasks(records)
          setGenerationTaskState({ loading: false, error: '' })
        }
      } catch (error) {
        if (active) setGenerationTaskState({ loading: false, error: `读取任务失败：${error.message}` })
      }
    }
    loadTasks()
    return () => { active = false }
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
    const offset = append ? (samplePage.nextOffset ?? 0) : 0
    const key = pageRequestKey({ filter: status, search, offset })
    const windowKey = pageRequestKey({ filter: status, search, offset: 0 })
    const request = beginRequest(sampleListRequest.current, { sessionEpoch: epoch, key })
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
      })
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
        setSampleState({ loading: false, error: `读取样本失败：${error.message}` })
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
    setSampleDetailState({ loading: true, error: '' })
    samplesApi.get(selectedSampleId).then((result) => {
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
      setSelectedSample(null)
      setSampleDetailState({ loading: false, error: `读取样本详情失败：${error.message}` })
    })
    return () => {
      active = false
      sampleDetailRequest.current += 1
    }
  }, [page, selectedSampleId, sampleDetailReload, tokenPresent])

  useEffect(() => {
    if (page !== 'exports' || !tokenPresent) return undefined
    let active = true
    exportPreviewRequest.current += 1
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '' })
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '' })
    setSampleState({ loading: true, error: '' })
    samplesApi.list().then((result) => {
      if (active) {
        setSamples(normalizeSampleList(result))
        setSampleState({ loading: false, error: '' })
      }
    }).catch((error) => {
      if (active) setSampleState({ loading: false, error: `读取可导出样本失败：${error.message}` })
    })
    return () => {
      active = false
      exportPreviewRequest.current += 1
    }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'exports' || !tokenPresent) return undefined
    let active = true
    reloadExportHistory({ isCancelled: () => !active })
    return () => { active = false }
  }, [page, tokenPresent])

  useEffect(() => {
    if (page !== 'documents' || !tokenPresent) return undefined
    // A corpus or search switch restarts at the first page.
    setDocumentPage({ offset: 0, hasMore: false })
    const timer = window.setTimeout(() => {
      reloadDocuments(0)
    }, documentSearch.trim() ? 250 : 0)
    return () => {
      window.clearTimeout(timer)
      invalidateRequest(documentListRequest.current)
    }
  }, [page, documentCorpus, documentSearch, tokenPresent])

  useEffect(() => {
    if ((page !== 'overview' && page !== 'exports') || !tokenPresent) return undefined
    // The overview summarizes every registered document and the export form
    // derives its scope options from them, so those pages keep the full list.
    reloadAllDocuments()
    return () => { invalidateRequest(documentAllRequest.current) }
  }, [page, documentCorpus, tokenPresent])

  useEffect(() => {
    if (!shouldLoadSettingsUsers({ page, tokenPresent, identity })) {
      setUsers([])
      return undefined
    }
    let active = true
    setUsersState({ loading: true, error: '' })
    usersApi.list().then((result) => {
      if (active) {
        setUsers(normalizeUserList(result))
        setUsersState({ loading: false, error: '' })
      }
    }).catch((error) => {
      if (active) setUsersState({ loading: false, error: error.message })
    })
    return () => { active = false }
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
  }

  function reloadDocuments(offset = documentPage.offset) {
    const corpus = documentCorpus.trim()
    const search = documentSearch.trim()
    const key = pageRequestKey({ filter: corpus, search, offset })
    const request = beginRequest(documentListRequest.current, {
      sessionEpoch: sessionEpoch.current,
      key,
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
    }).then((result) => {
      if (!isCurrent()) return
      const { items, hasMore } = splitProbedPage(normalizeRecordList(result), DEFAULT_PAGE_SIZE)
      setDocumentPageItems(items)
      setDocumentPage({ offset, hasMore })
      setDocumentState({ loading: false, error: '' })
    }).catch((error) => {
      if (isCurrent()) {
        setDocumentState({ loading: false, error: `文档服务不可用：${error.message}` })
      }
    })
  }

  function reloadAllDocuments() {
    const corpus = pageRef.current === 'exports' ? '' : documentCorpus.trim()
    const key = pageRequestKey({ filter: corpus, offset: 0 })
    const request = beginRequest(documentAllRequest.current, {
      sessionEpoch: sessionEpoch.current,
      key,
    })
    if (!request) return
    const isCurrent = () => isCurrentRequest(
      documentAllRequest.current,
      request,
      { sessionEpoch: sessionEpoch.current, key },
    )
    setDocumentState({ loading: true, error: '' })
    documentsApi.list(corpus).then((result) => {
      if (!isCurrent()) return
      setDocuments(normalizeRecordList(result))
      setDocumentState({ loading: false, error: '' })
    }).catch((error) => {
      if (isCurrent()) {
        setDocumentState({ loading: false, error: `文档服务不可用：${error.message}` })
      }
    })
  }

  function refreshDocumentsForCurrentView() {
    if (pageRef.current === 'documents') {
      reloadDocuments()
    } else if (pageRef.current === 'overview' || pageRef.current === 'exports') {
      reloadAllDocuments()
    }
  }

  function reloadUsers() {
    if (resolveSettingsAccess(identity) !== 'granted') {
      setUsers([])
      return
    }
    const epoch = sessionEpoch.current
    setUsersState({ loading: true, error: '' })
    usersApi.list().then((result) => {
      if (sessionEpoch.current !== epoch) return
      setUsers(normalizeUserList(result))
      setUsersState({ loading: false, error: '' })
    }).catch((error) => {
      if (sessionEpoch.current === epoch) setUsersState({ loading: false, error: error.message })
    })
  }

  function reloadSessions() {
    if (!shouldLoadAccountSessions({ page: pageRef.current, tokenPresent })) {
      invalidateRequest(sessionsRequest.current)
      setSessions([])
      setSessionsState({ loading: false, error: '' })
      return
    }
    const request = beginRequest(sessionsRequest.current, {
      sessionEpoch: sessionEpoch.current,
      key: pageRef.current,
    })
    // Compare against the live page as well: a read that started on the
    // account page may not settle after navigation (or in another session).
    const isCurrentRead = () => isCurrentRequest(sessionsRequest.current, request, {
      sessionEpoch: sessionEpoch.current,
      key: pageRef.current,
    })
    setSessionsState({ loading: true, error: '' })
    accountApi.listSessions().then((result) => {
      if (!isCurrentRead()) return
      setSessions(normalizeSessionList(result))
      setSessionsState({ loading: false, error: '' })
    }).catch((error) => {
      if (!isCurrentRead()) return
      setSessionsState({ loading: false, error: error.message })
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
      if (isCurrentOperation()) notify('danger', `撤销会话失败：${error.message}`)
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
      if (isCurrentOperation()) notify('danger', `撤销其他会话失败：${error.message}`)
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
      if (isCurrentOperation()) setPasswordState({ saving: false, error: error.message, success: '' })
    } finally {
      settleDialogOperation(passwordOperation.current, operation, sessionEpoch.current)
    }
  }

  async function reloadGenerationTemplates() {
    const requestId = ++generationTemplateRequest.current
    setTemplateState({ loading: true, error: '' })
    try {
      const result = await scenariosApi.list('', 'published')
      if (generationTemplateRequest.current !== requestId) return
      const items = result.items ?? []
      setPublishedTemplates(items)
      setGenerationTemplateKey((current) => items.some((item) => `${item.template_id}:${item.version}` === current)
        ? current
        : items[0] ? `${items[0].template_id}:${items[0].version}` : '')
      setTemplateState({ loading: false, error: '' })
    } catch (error) {
      if (generationTemplateRequest.current !== requestId) return
      setTemplateState({ loading: false, error: `读取已发布场景失败：${error.message}` })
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
      setGenerationInstantiationState({ loading: false, error: `读取实例差异失败：${error.message}` })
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
      setGenerationSnapshotState({ loading: false, error: `读取场景快照失败：${error.message}` })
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
      if (job.status === 'failed') notify('danger', `页面视觉识别失败：${job.error || '服务端未提供错误详情'}`)
      if (job.status === 'cancelled') notify('info', '页面视觉识别任务已取消')
      refreshDocumentsForCurrentView()
      refreshDocumentDetails(job.document_id)
    }
  }

  function trackJob(job, context, requestSeq) {
    return jobSession.track(job, context, requestSeq)
  }

  async function cancelJob(job) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) {
      notify('danger', '当前账号无取消任务权限。')
      return
    }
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
        setDocumentDetailState({ loading: false, error: `读取文档详情失败：${error.message}` })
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
    graphSearchRequest.current += 1
    graphSearchKey.current = ''
    graphReviewRequest.current += 1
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

  function updateGraphScope(nextScope) {
    const normalizedNextScope = typeof nextScope === 'string' ? nextScope : ''
    if (normalizedNextScope !== extractionProfileScope.current) {
      extractionProfileScope.current = normalizedNextScope
      extractionProfileRequest.current += 1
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

  async function runGraphSearch({ scope, query, filters = {}, preserveRelationId = '' }) {
    const requestId = ++graphSearchRequest.current
    const epoch = sessionEpoch.current
    const normalizedFilters = normalizeGraphSearchFilters(filters)
    const searchKey = graphSearchSnapshotKey({ graph_scope: scope, query, filters: normalizedFilters })
    graphSearchKey.current = searchKey
    setGraphState({ loading: true, error: '' })
    try {
      const result = await graphApi.search(scope, query, GRAPH_SEARCH_DEFAULT_LIMIT, normalizedFilters)
      if (!isCurrentGraphSearchRequest({
        requestId,
        activeRequestId: graphSearchRequest.current,
        sessionEpoch: epoch,
        activeSessionEpoch: sessionEpoch.current,
        searchKey,
        activeSearchKey: graphSearchKey.current,
      })) return null
      const normalizedGraphResult = normalizeGraphSearchResult(result)
      setGraphResults(withGraphSearchFilters(normalizedGraphResult, normalizedFilters))
      setGraphFilterCatalog(graphFilterOptionsFromResult(normalizedGraphResult))
      setSelectedGraphRelationId(selectGraphRelationAfterSearch(
        normalizedGraphResult.relations,
        preserveRelationId,
      ))
      setGraphState({ loading: false, error: '' })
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
      setGraphState({ loading: false, error: formatGraphSearchError(error) })
      return null
    }
  }

  async function searchGraph(event) {
    event.preventDefault()
    clearGraphSearchState()
    const scope = graphScope.trim()
    const query = graphQuery.trim()
    if (!scope || query.length < 2) {
      setGraphState({ loading: false, error: '请填写图谱范围和至少 2 个字符的检索主题。' })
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

  async function rerunGraphSearch({ preserveRelationId = selectedGraphRelationId } = {}) {
    if (!graphResults) return null
    const scope = graphResults.graph_scope ?? ''
    const query = graphResults.query ?? ''
    if (!scope || !query) return null
    const filters = graphResults.filters ?? {}
    const filterDraft = graphSearchFilterDraft({ filters })
    setGraphEntityFilter(filterDraft.entityUuid)
    setGraphRelationTypeFilter(filterDraft.relationType)
    clearGraphSearchState()
    return runGraphSearch({ scope, query, filters, preserveRelationId })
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
      extractionProfileRequest.current += 1
      setExtractionProfileMeta(null)
      setExtractionProfileDraft(createEmptyExtractionProfileDraft(''))
      setExtractionProfileState({ scope: '', loading: false, error: '请先填写图谱范围。' })
      setExtractionProfileErrorForScope('', '')
      return
    }
    if (extractionProfileScope.current.trim() !== scope) return
    const requestId = ++extractionProfileRequest.current
    const session = sessionEpoch.current
    if (!isExtractionProfileMetaCurrent(extractionProfileMeta, scope)) {
      setExtractionProfileMeta(null)
      setExtractionProfileDraft(createEmptyExtractionProfileDraft(scope))
    }
    setExtractionProfileState({ scope, loading: true, error: '' })
    setExtractionProfileErrorForScope(scope, '')
    try {
      const result = await graphApi.getExtractionProfile(scope)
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
      setExtractionProfileState({ scope, loading: false, error: error.message })
    }
  }

  async function createExtractionProfile(event) {
    event.preventDefault()
    const scope = graphScope.trim()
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
    extractionProfileRequest.current += 1
    setExtractionProfileErrorForScope(scope, '')
    try {
      const profile = parseExtractionProfileDraft(extractionProfileDraft)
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
        setExtractionProfileErrorForScope(scope, error.message)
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
    return () => { extractionProfileRequest.current += 1 }
  }, [page, documentTab, graphScope, tokenPresent])

  async function openGraphReview(relation) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).graphReview) return
    if (!graphRelationMutationId(relation)) {
      setGraphState((current) => ({ ...current, error: '该关系记录缺少有效标识，无法复核。' }))
      return
    }
    if (isRelationCorrectionStale(relation)) return
    const requestId = ++graphReviewRequest.current
    setGraphReviewDialog(relation)
    setGraphReviewStatus(relation.evidence_review?.status ?? 'supported')
    setGraphReviewNote(relation.evidence_review?.note ?? '')
    setGraphReviewError('')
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
        setGraphReviewEvidenceState({ loading: false, error: error.message })
      }
    }
  }

  function closeGraphReview() {
    graphReviewRequest.current += 1
    setGraphReviewDialog(null)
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
        },
      )
      if (!isCurrent()) return
      setGraphResults((current) => current ? {
        ...current,
        relations: current.relations.map((relation) => relation.uuid === relationUuid
          ? normalizeGraphRelation({ ...relation, evidence_review: review })
          : relation),
      } : current)
      closeGraphReview()
    } catch (error) {
      if (isCurrent()) setGraphReviewError(error.message)
    } finally {
      if (isCurrent()) setGraphReviewSaving(false)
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
    const epoch = sessionEpoch.current
    const key = pageRequestKey({ filter: query, offset })
    const request = beginRequest(scenarioListRequest.current, { sessionEpoch: epoch, key })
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
        setScenarioState({ loading: false, error: `${errorPrefix}：${error.message}` })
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
      name: template.name,
      description: template.description ?? '',
      initial_situation: JSON.stringify(template.initial_situation ?? {}, null, 2),
      forces: JSON.stringify(template.forces ?? [], null, 2),
      objectives: JSON.stringify(template.objectives ?? [], null, 2),
      constraints: JSON.stringify(template.constraints ?? [], null, 2),
      parameters: JSON.stringify(template.parameters ?? {}, null, 2),
      source_reference: template.source_reference ?? '',
    } : {
      templateId: '',
      title: '新建场景模板',
      name: '',
      description: '',
      initial_situation: '{}',
      forces: '[]',
      objectives: '[]',
      constraints: '[]',
      parameters: '{}',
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
      const parameters = readJson('parameters', {})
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
      if (!parameters || Array.isArray(parameters) || typeof parameters !== 'object') {
        throw new Error('参数必须是 JSON 对象')
      }
      values = {
        name: scenarioName.value,
        description: String(form.get('description') ?? '').trim(),
        initial_situation: initialSituation,
        forces,
        objectives: objectives.map((value) => value.trim()),
        constraints: constraints.map((value) => value.trim()),
        parameters,
        source_reference: String(form.get('source_reference') ?? '').trim(),
      }
    } catch (error) {
      setScenarioError(`字段格式无效：${error.message}`)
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
      if (isCurrentSave()) setScenarioError(error.message)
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
    if (!window.confirm(`确认发布场景版本 v${version}？发布后才能用于创建场景快照。`)) return
    const epoch = sessionEpoch.current
    const actionKey = `${templateId}:${version}:publish`
    setScenarioAction(actionKey)
    try {
      await scenariosApi.publish(templateId, version)
      if (sessionEpoch.current !== epoch) return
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
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      notify('danger', `发布失败：${error.message}`)
    } finally {
      if (sessionEpoch.current === epoch) setScenarioAction('')
    }
  }

  async function submitScenarioForReview(templateId, version) {
    if (!includesAnyRole(identity?.roles ?? [], ['data_admin', 'system_admin'])) return
    if (!window.confirm(`确认提交场景版本 v${version} 供审核？提交后需要审核通过才能发布。`)) return
    const epoch = sessionEpoch.current
    const actionKey = `${templateId}:${version}:submit`
    setScenarioAction(actionKey)
    try {
      await scenariosApi.submitForReview(templateId, version)
      if (sessionEpoch.current !== epoch) return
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
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      notify('danger', `提交审核失败：${error.message}`)
    } finally {
      if (sessionEpoch.current === epoch) setScenarioAction('')
    }
  }

  function openScenarioReview(scenario) {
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
    setScenarioReviewSaving(true)
    setScenarioReviewError('')
    try {
      await scenariosApi.review(
        scenarioReviewDialog.templateId,
        scenarioReviewDialog.version,
        { approved, note },
      )
      if (sessionEpoch.current !== epoch) return
      setScenarioReviewDialog(null)
      setScenarioReviewNote('')
      await reloadScenarios()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setScenarioReviewError(error.message)
    } finally {
      if (sessionEpoch.current === epoch) setScenarioReviewSaving(false)
    }
  }

  async function loadScenarioDiff(templateId, name, fromVersion, toVersion) {
    const epoch = sessionEpoch.current
    setScenarioDiff({
      templateId,
      name,
      fromVersion,
      toVersion,
      changes: [],
      loading: true,
      error: '',
    })
    try {
      const result = await scenariosApi.diff(templateId, fromVersion, toVersion)
      if (sessionEpoch.current !== epoch) return
      setScenarioDiff((current) => current?.templateId === templateId
        && current.toVersion === toVersion
        && current.fromVersion === fromVersion
        ? { ...current, changes: result.changes ?? [], loading: false }
        : current)
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setScenarioDiff((current) => current?.templateId === templateId
        && current.toVersion === toVersion
        && current.fromVersion === fromVersion
        ? { ...current, loading: false, error: error.message }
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
        setScenarioState({ loading: false, error: `场景列表刷新失败：${error.message}` })
      }
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setScenarioDeactivateTarget((current) => current ? { ...current, error: error.message } : current)
      notify('danger', `停用失败：${error.message}`)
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
          ? { ...current, error: error.message }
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
          ? { ...current, saving: false, error: `实例化失败：${error.message}` }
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
      setDocumentFormatsError(error.message)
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
      if (!isAbortError(error)) setDocumentError(error.message)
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
      notify('danger', `页面视觉识别任务提交失败：${error.message}`)
      throw error
    }
  }

  async function ingestDocument(document) {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).documentWrites) {
      notify('danger', '当前账号无文档图谱入库权限。')
      return
    }
    if (ingestSubmittingIds.has(document.document_id)) return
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
        setIngestSubmittingIds((current) => {
          const next = new Set(current)
          next.delete(document.document_id)
          return next
        })
      }
    }
  }

  async function refreshGenerationTasks() {
    const epoch = sessionEpoch.current
    setGenerationTaskState({ loading: true, error: '' })
    try {
      const [tasks, counts] = await Promise.all([
        generationApi.listTasks(),
        samplesApi.counts(),
      ])
      const records = mergeTaskSampleCounts(tasks, counts?.by_task)
      if (sessionEpoch.current !== epoch) return
      setGenerationTasks(records)
      setGenerationTaskState({ loading: false, error: '' })
    } catch (error) {
      if (sessionEpoch.current === epoch) {
        setGenerationTaskState({ loading: false, error: `读取任务失败：${error.message}` })
      }
    }
  }

  async function openGenerationTaskDetails(taskId) {
    const settle = beginGenerationTaskPageRequest(taskId, 0)
    setGenerationTaskDetail({ ...emptyGenerationTaskDetail(), open: true, loading: true, taskId })
    try {
      const [task, samplePageResult] = await Promise.all([
        generationApi.getTask(taskId),
        samplesApi.page({ taskId, limit: DEFAULT_PAGE_SIZE, offset: 0 }),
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
      if (!settle()) return
      setGenerationTaskDetail((current) => current.taskId === taskId
        ? { ...current, loading: false, error: `读取任务详情失败：${error.message}` }
        : current)
    }
  }

  async function loadMoreGenerationTaskSamples() {
    const { taskId, nextOffset } = generationTaskDetail
    if (!taskId || nextOffset === null || generationTaskDetailRequest.current.active) return
    const settle = beginGenerationTaskPageRequest(taskId, nextOffset)
    setGenerationTaskDetail((current) => ({ ...current, loadingMore: true, error: '' }))
    try {
      const result = await samplesApi.page({
        taskId,
        limit: DEFAULT_PAGE_SIZE,
        offset: nextOffset,
      })
      if (!settle()) return
      setGenerationTaskDetail((current) => current.taskId !== taskId ? current : {
        ...current,
        loadingMore: false,
        samples: [...current.samples, ...normalizeSampleList(result?.items)],
        total: typeof result?.total === 'number' ? result.total : current.total,
        nextOffset: typeof result?.next_offset === 'number' ? result.next_offset : null,
      })
    } catch (error) {
      if (!settle()) return
      setGenerationTaskDetail((current) => current.taskId === taskId
        ? { ...current, loadingMore: false, error: `读取更多样本失败：${error.message}` }
        : current)
    }
  }

  function beginGenerationTaskPageRequest(taskId, offset) {
    const key = pageRequestKey({ taskId, offset })
    const state = generationTaskDetailRequest.current
    const request = beginRequest(state, { sessionEpoch: sessionEpoch.current, key })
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
    const includeThinkValue = generationIncludeThink
    const requiredThinkFieldsMissing = !thinkTemplate || !thinkTemplateVersion
    if (
      !coverageGoals.length
      || (includeThinkValue && requiredThinkFieldsMissing)
      || !answerTemplate
      || !answerTemplateVersion
    ) {
      setGenerationError(includeThinkValue
        ? '请填写至少一个覆盖目标以及带版本号的思维过程和答案模板。'
        : '请填写至少一个覆盖目标以及带版本号的答案模板。')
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
      setGenerationError(`实例参数或覆盖无效：${error.message}`)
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
        setGenerationError(error.message)
        return
      }
    }
    try {
      generationRequest = buildGenerationTaskRequest({
        questionCount,
        coverageGoals,
        thinkTemplate: includeThinkValue ? thinkTemplate : '',
        thinkTemplateVersion: includeThinkValue ? thinkTemplateVersion : '',
        answerTemplate,
        answerTemplateVersion,
        instruction: String(form.get('instruction') ?? '').trim(),
        includeThink: includeThinkValue,
        coverageIteration,
      })
    } catch (error) {
      setGenerationError(error.message)
      return
    }
    if (!window.confirm(
      `即将基于已发布的场景「${template.name} v${template.version}」创建不可变快照，并在图谱范围「${graphScope}」内调用已配置的外部模型生成 ${questionCount} 条单轮训练样本。` +
      (scenarioInstanceChanges.length ? `\n\n实例将保存 ${scenarioInstanceChanges.length} 项字段差异。` : '') +
      '\n\n请确认所选场景和图谱范围正确。',
    )) return

    const epoch = sessionEpoch.current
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
      const snapshot = await generationApi.createScenarioSnapshot(scenarioInstanceRequest)
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      task = await generationApi.createTask({
        task_type: 'dataset_generation',
        scenario_id: snapshot.scenario_id,
        scenario_snapshot_version: snapshot.snapshot_version,
        graph_scope: graphScope,
        idempotency_key: globalThis.crypto?.randomUUID?.() ?? `web-${Date.now()}`,
      })
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      setGenerationTasks((current) => [{ ...task, sampleCount: 0 }, ...current.filter((item) => item.task_id !== task.task_id)])
      const requestSeq = jobSession.beginEnqueue()
      const accepted = await generationApi.generate(task.task_id, {
        scenario_id: snapshot.scenario_id,
        scenario_snapshot_version: snapshot.snapshot_version,
        ...generationRequest,
      }, makeIdempotencyKey(`generation-${task.task_id}`))
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      trackJob(accepted, { snapshot, graphScope }, requestSeq)
    } catch (error) {
      if (!isCurrentSessionEpoch(epoch, sessionEpoch.current)) return
      setGenerationError(task
        ? `任务 ${task.task_id} 已创建，但生成未完成：${error.message}。可刷新任务列表查看服务端状态。`
        : `创建场景快照或任务失败：${error.message}`)
      if (task) await refreshGenerationTasks()
    } finally {
      if (isCurrentSessionEpoch(epoch, sessionEpoch.current)) setGenerationSaving(false)
    }
  }

  async function reloadSamples() {
    const epoch = sessionEpoch.current
    exportPreviewRequest.current += 1
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '' })
    if (page === 'review') {
      // Re-read the window the reviewer already had open, capped at the page
      // endpoint's maximum, so a write does not silently jump back to page one.
      await loadSamplePage({
        append: false,
        refreshCount: Math.min(Math.max(reviewSamples.length, DEFAULT_PAGE_SIZE), 200),
      })
      return
    }
    setSampleState({ loading: true, error: '' })
    try {
      const result = await samplesApi.list({ status: '' })
      if (sessionEpoch.current !== epoch) return
      setSamples(normalizeSampleList(result))
      setSampleState({ loading: false, error: '' })
    } catch (error) {
      if (sessionEpoch.current === epoch) {
        setSampleState({ loading: false, error: `读取样本失败：${error.message}` })
      }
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
      setScoreError(`评分标准格式无效：${error.message}`)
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
    const detailToken = sampleDetailRequest.current
    const requestId = ++sampleScoreRequest.current
    setScoreSaving(true)
    setScoreError('')
    try {
      const result = await samplesApi.score(sampleId, {
        rubric: {
          version: String(form.get('rubric_version') ?? '').trim(),
          dimensions,
          ...(Object.keys(weights).length ? { weights } : {}),
          ...(minimumScore !== undefined ? { minimum_score: minimumScore } : {}),
        },
        candidates,
      })
      if (sessionEpoch.current !== epoch) return
      if (sampleDetailRequest.current === detailToken && sampleScoreRequest.current === requestId) {
        const sample = normalizeSample(result)
        setSelectedSample(sample)
        setCandidateInputs(sample.completions.map(({ completion_id, answer, think }) => ({ completion_id, answer, think: think ?? '' })))
        setPreferenceSelection(createEmptyPreferenceSelection())
        await reloadSamples()
      }
    } catch (error) {
      if (sessionEpoch.current === epoch && sampleDetailRequest.current === detailToken) {
        setScoreError(error.message)
      }
    } finally {
      if (sampleScoreRequest.current === requestId) setScoreSaving(false)
    }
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
      setReviewError(error.message)
      return
    }
    const preferenceNote = values.chosen ? `（含 DPO 偏好对：${preferenceSelection.chosen} → ${preferenceSelection.rejected}）` : ''
    if (!window.confirm(`确认${actionLabel}${preferenceNote}？操作将写入审核状态并保留样本的证据与来源信息。`)) return
    const epoch = sessionEpoch.current
    const detailToken = sampleDetailRequest.current
    setReviewSaving(true)
    setReviewError('')
    try {
      const result = await samplesApi.review(sampleId, values)
      if (sessionEpoch.current !== epoch) return
      if (sampleDetailRequest.current === detailToken) {
        const sample = normalizeSample(result)
        setSelectedSample(sample)
        setReviewReason('')
        setPreferenceSelection(createEmptyPreferenceSelection())
        await reloadSamples()
      }
    } catch (error) {
      if (sessionEpoch.current === epoch && sampleDetailRequest.current === detailToken) {
        setReviewError(error.message)
      }
    } finally {
      if (sessionEpoch.current === epoch) setReviewSaving(false)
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
          message: error?.message ?? '',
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
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '' })
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '' })
  }

  function changeExportFilter(setter, value) {
    setter(value)
    clearExportPreflight()
  }

  function currentDatasetExportRequest() {
    return buildDatasetExportRequest({
      format: exportFormat,
      includeThink,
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
    if (!window.confirm(
      `将请求导出 ${currentPreview.eligible_sample_count} 条已批准样本，格式为 ${exportFormat}，${thinkBehavior}。\n\n` +
      '服务端会再次校验审核状态、来源证据和 schema。继续下载？',
    )) return
    const epoch = sessionEpoch.current
    setExportState({ loading: true, error: '', fileName: '', schemaVersion: '' })
    try {
      const result = await datasetsApi.export(request)
      if (sessionEpoch.current !== epoch) return
      const url = URL.createObjectURL(result.blob)
      const anchor = document.createElement('a')
      anchor.href = url
      anchor.download = result.fileName
      document.body.append(anchor)
      anchor.click()
      anchor.remove()
      window.setTimeout(() => URL.revokeObjectURL(url), 1000)
      setExportState({ loading: false, error: '', fileName: result.fileName, schemaVersion: result.schemaVersion })
      await reloadExportHistory()
    } catch (error) {
      if (sessionEpoch.current === epoch) {
        setExportState({
          loading: false,
          error: formatExportFailure(error, 'export'),
          fileName: '',
          schemaVersion: '',
        })
      }
    }
  }

  async function previewDatasetExport() {
    if (!getWorkspaceCapabilities(identity?.roles ?? []).exportPreview) {
      setExportPreviewState({ loading: false, error: '当前账号无数据集导出权限。' })
      return
    }
    const requestId = ++exportPreviewRequest.current
    let request
    try {
      request = currentDatasetExportRequest()
    } catch (error) {
      setExportPreviewState({ loading: false, error: formatExportPreparationFailure(error) })
      return
    }
    const requestKey = JSON.stringify(request)
    setExportPreview(null)
    setExportPreviewState({ loading: true, error: '' })
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '' })
    try {
      const result = await datasetsApi.preview(request)
      if (exportPreviewRequest.current !== requestId) return
      setExportPreview({ ...result, requestKey })
      setExportPreviewState({ loading: false, error: '' })
    } catch (error) {
      if (exportPreviewRequest.current !== requestId) return
      setExportPreviewState({ loading: false, error: formatExportFailure(error, 'preview') })
    }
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
    const request = beginRequest(exportHistoryRequest.current, { sessionEpoch: epoch, key })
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
      })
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
          refreshError: error.message,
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
        setExportHistoryState((current) => ({ ...current, error: error.message }))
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
      if (isCurrentRevoke()) setExportRevokeError(error.message)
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
    const existingCorpusIds = editingUserId ? userDialog.corpus_ids : undefined
    const existingGraphScopes = editingUserId ? userDialog.graph_scopes : undefined
    const corpusIds = readUserScopeField(formData.get('corpus_ids'), existingCorpusIds)
    const graphScopes = readUserScopeField(formData.get('graph_scopes'), existingGraphScopes)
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
    setUserSaving(true)
    setUserError('')
    try {
      if (editingUserId) {
        await usersApi.update(editingUserId, payload)
      } else {
        await usersApi.create({
          ...payload,
          username: String(formData.get('username') ?? '').trim(),
          password,
        })
      }
      if (sessionEpoch.current !== epoch) return
      setUserDialog(null)
      reloadUsers()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setUserError(error.message)
    } finally {
      if (sessionEpoch.current === epoch) setUserSaving(false)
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
    setUserSaving(true)
    try {
      await usersApi.update(user.user_id, { is_active: !user.is_active })
      if (sessionEpoch.current !== epoch) return
      reloadUsers()
    } catch (error) {
      if (sessionEpoch.current !== epoch) return
      setUsersState({ loading: false, error: error.message })
    } finally {
      if (sessionEpoch.current === epoch) setUserSaving(false)
    }
  }

  function invalidateSessionRequests() {
    sessionEpoch.current += 1
    invalidateDialogOperation(scenarioSaveOperation.current)
    invalidateDialogOperation(exportRevokeOperation.current)
    invalidateRequest(scenarioListRequest.current)
    invalidateRequest(exportHistoryRequest.current)
    invalidateRequest(exportHistoryAction.current)
    authVerificationRequest.current += 1
    extractionProfileRequest.current += 1
    extractionProfileSaveRequest.current += 1
    extractionProfileSavingRef.current.clear()
    graphSearchRequest.current += 1
    graphReviewRequest.current += 1
    documentDetailRequest.current += 1
    documentUploadRequest.current += 1
    documentUploadController.current?.abort()
    documentUploadController.current = null
    sampleDetailRequest.current += 1
    sampleScoreRequest.current += 1
    exportPreviewRequest.current += 1
    generationTemplateRequest.current += 1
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
    setDocumentPage({ offset: 0, hasMore: false })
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
    setUserDialog(null)
    setUserSaving(false)
    setUserError('')
    setSessions([])
    setSessionsState({ loading: false, error: '' })
    setSessionAction('')
    setPasswordState({ saving: false, error: '', success: '' })
    setPublishedTemplates([])
    setGenerationTemplateKey('')
    setTemplateState({ loading: false, error: '' })
    setGenerationTasks([])
    setGenerationTaskState({ loading: false, error: '' })
    closeGenerationTaskDetails()
    setGenerationSaving(false)
    setGenerationError('')
    setGenerationFailure(null)
    setGenerationResult(null)
    setGenerationSnapshotState({ loading: false, error: '' })
    setGenerationInstantiationState({ loading: false, error: '' })
    setGenerationIncludeThink(true)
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
    setExportState({ loading: false, error: '', fileName: '', schemaVersion: '' })
    setExportPreview(null)
    setExportPreviewState({ loading: false, error: '' })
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
    })
    return (
      <>
        <PageHeader eyebrow="工作区" title="工作台" />
        <div className="metric-grid overview-metrics">
          <button className="metric metric-action" type="button" onClick={() => navigate('documents')}>
            <span>可入图文档 <ArrowRight size={15} aria-hidden="true" /></span>
            <strong>{documentState.loading ? '…' : documentState.error ? '—' : queue.documentsReadyForIngestion}</strong>
            <small>打开文档处理</small>
          </button>
          {!documentState.loading && !documentState.error && queue.documentsFailedIngestion > 0 && (
            <button className="metric metric-action metric-danger" type="button" onClick={() => navigate('documents')}>
              <span>入库失败文档 <ArrowRight size={15} aria-hidden="true" /></span>
              <strong>{queue.documentsFailedIngestion}</strong>
              <small>{overviewIngestFailureHint(capabilities)}</small>
            </button>
          )}
          <button className="metric metric-action" type="button" onClick={() => navigate('documents')}>
            <span>待识别页面 <ArrowRight size={15} aria-hidden="true" /></span>
            <strong>{documentState.loading ? '…' : documentState.error ? '—' : queue.unresolvedPageCount}</strong>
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
        {overviewStats.error && <Callout variant="warning" title="工作区统计暂不可用" description={overviewStats.error} />}
        <div className="overview-grid">
          <section className="panel">
            <div className="panel-heading"><div><h2>最近文档</h2></div><Button variant="tertiary" size="small" onClick={() => navigate('documents')} iconRight={<ArrowRight size={15} />}>查看文档</Button></div>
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
            <div className="panel-heading"><div><h2>最近任务</h2></div><Button variant="tertiary" size="small" onClick={() => navigate('generation')} iconRight={<ArrowRight size={15} />}>任务工作区</Button></div>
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
      </>
    )
  }

  function renderScenarios() {
    const roles = normalizeRoleList(identity?.roles)
    const canManageScenarios = roles.some((role) => ['data_admin', 'system_admin'].includes(role))
    const canReviewScenarios = roles.some((role) => ['reviewer', 'system_admin'].includes(role))
    const canInstantiateScenarios = canInstantiateScenario(roles)
    const scenarioDeactivatePending = Boolean(
      scenarioDeactivateTarget
      && scenarioAction === `${scenarioDeactivateTarget.templateId}:${scenarioDeactivateTarget.version}:deactivate`,
    )
    const scenarioDeactivateDetails = scenarioDeactivateTarget
      ? scenarioDeactivateConfirmation({
        template_id: scenarioDeactivateTarget.templateId,
        name: scenarioDeactivateTarget.name,
        version: scenarioDeactivateTarget.version,
      })
      : null
    return (
      <>
        <PageHeader eyebrow="场景配置" title="场景库" action={canManageScenarios && <Button variant="primary" iconLeft={<Plus size={16} />} onClick={() => openScenarioForm()}>新建场景</Button>} />
        <section className="panel page-panel">
          <div className="toolbar">
            <div className="search-control"><Search size={16} /><Input aria-label="搜索场景模板" placeholder="搜索场景名称或说明" value={scenarioSearch} onChange={(event) => updateScenarioSearch(event.target.value)} /></div>
            <Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={reloadScenarios}>刷新</Button>
          </div>
          {scenarioState.error && <Callout variant="danger" title="读取场景失败" description={scenarioState.error} />}
          <DataTable headers={['场景模板', '版本', '态势 / 兵力字段', '最近更新', '状态', '操作']}>
            {scenarioState.loading && <EmptyRow colSpan={6}>正在读取场景模板…</EmptyRow>}
            {!scenarioState.loading && !scenarioState.error && scenarios.map((scenario) => {
              const configCount = Object.keys(scenario.initial_situation ?? {}).length + (scenario.forces ?? []).length
              return <TableRow key={`${scenario.template_id}-${scenario.version}`}>
                <TableCell><strong>{scenario.name}</strong><div className="secondary-text">{scenario.description || '未填写说明'}</div></TableCell>
                <TableCell>v{scenario.version}</TableCell>
                <TableCell>{configCount} 项</TableCell>
                <TableCell><time dateTime={scenario.updated_at}>{formatDisplayDateTime(scenario.updated_at)}</time></TableCell>
                <TableCell><StatusTag status={scenario.status} />{scenario.review_note && <div className="secondary-text">审核意见：{scenario.review_note}</div>}</TableCell>
                <TableCell className="row-actions">
                  <ScenarioRowActions
                    scenario={scenario}
                    canManageScenarios={canManageScenarios}
                    canReviewScenarios={canReviewScenarios}
                    canInstantiateScenarios={canInstantiateScenarios}
                    scenarioAction={scenarioAction}
                    scenarioReviewSaving={scenarioReviewSaving}
                    scenarioDiffLoading={Boolean(scenarioDiff?.loading)}
                    onReview={openScenarioReview}
                    onSubmitForReview={submitScenarioForReview}
                    onPublish={publishScenario}
                    onClone={openScenarioForm}
                    onDeactivate={requestDeactivateScenario}
                    onViewDiff={loadScenarioDiff}
                    onInstantiate={requestInstantiateScenario}
                  />
                </TableCell>
              </TableRow>
            })}
            {!scenarioState.loading && !scenarioState.error && scenarios.length === 0 && <EmptyRow colSpan={6}>尚无场景模板。新建模板后可以继续建立版本并发布。</EmptyRow>}
          </DataTable>
          <div className="table-footer">
            <span>{scenarioState.error ? '结果未能读取' : pageRangeLabel({ offset: scenarioPage.offset, itemCount: scenarios.length, total: scenarioPage.total })}</span>
            <div className="page-navigation">
              <Button variant="secondary" size="small" disabled={scenarioPage.offset === 0 || scenarioState.loading} onClick={() => loadScenarios({ offset: previousPageOffset({ offset: scenarioPage.offset, pageSize: DEFAULT_PAGE_SIZE }) })}>上一页</Button>
              <Button variant="secondary" size="small" disabled={!scenarioPage.hasMore || scenarioState.loading} onClick={() => loadScenarios({ offset: scenarioPage.offset + DEFAULT_PAGE_SIZE })}>下一页</Button>
            </div>
            <span>任务引用已发布版本及固定快照</span>
          </div>
        </section>
        {scenarioDialog && <Modal title={scenarioDialog.title} description="保存会创建一个新场景版本，不会修改已使用的快照。" onClose={() => setScenarioDialog(null)} closeDisabled={scenarioSaving}>
          <ScenarioDraftForm
            dialog={scenarioDialog}
            saving={scenarioSaving}
            error={scenarioError}
            nameError={scenarioNameError}
            nameInputRef={scenarioNameInput}
            onNameChange={handleScenarioNameChange}
            onNameInvalid={handleScenarioNameInvalid}
            onSubmit={saveScenario}
            onCancel={() => setScenarioDialog(null)}
          />
        </Modal>}
        {scenarioReviewDialog && <Modal
          title={`审核「${scenarioReviewDialog.name}」v${scenarioReviewDialog.version}`}
          description="审核通过后，数据管理员还需单独发布此版本。拒绝时必须记录审核理由。"
          onClose={() => setScenarioReviewDialog(null)}
          closeDisabled={scenarioReviewSaving}
        >
          <div className="form-grid">
            <Field label="审核意见（拒绝时必填）"><TextArea value={scenarioReviewNote} onChange={(event) => setScenarioReviewNote(event.target.value)} rows={4} maxLength={2000} placeholder="记录需要修订的场景字段或拒绝原因" /></Field>
            {scenarioReviewError && <Callout variant="danger" title="审核未完成" description={scenarioReviewError} />}
            <div className="modal-actions">
              <Button variant="secondary" type="button" onClick={() => setScenarioReviewDialog(null)} disabled={scenarioReviewSaving}>取消</Button>
              <Button variant="tertiary" type="button" onClick={() => decideScenarioReview(false)} disabled={scenarioReviewSaving || !scenarioReviewNote.trim()} iconLeft={<X size={15} />}>{scenarioReviewSaving ? '正在保存…' : '退回修改'}</Button>
              <Button variant="primary" type="button" onClick={() => decideScenarioReview(true)} disabled={scenarioReviewSaving} iconLeft={<Check size={15} />}>{scenarioReviewSaving ? '正在保存…' : '审核通过'}</Button>
            </div>
          </div>
        </Modal>}
        {scenarioDeactivateTarget && <Modal
          title={scenarioDeactivateDetails.title}
          description="停用前请核对目标场景与版本；停用操作不会修改已有快照和任务，但新任务将不能再使用该版本。"
          onClose={() => setScenarioDeactivateTarget(null)}
          closeDisabled={scenarioDeactivatePending}
          onCloseAutoFocus={(event) => {
            const trigger = scenarioDeactivateReturnFocus.current
            scenarioDeactivateReturnFocus.current = null
            if (trigger?.isConnected) {
              event.preventDefault()
              trigger.focus()
            }
          }}
        >
          <div className="form-grid">
            <div className="detail-block">
              <h3>停用目标</h3>
              <p><strong>{scenarioDeactivateDetails.target}</strong></p>
              {scenarioDeactivateDetails.templateLabel && <p className="muted-copy">{scenarioDeactivateDetails.templateLabel}</p>}
            </div>
            <Callout variant="danger" title="停用影响" description={scenarioDeactivateDetails.impact} />
            {scenarioDeactivateTarget.error && <Callout variant="danger" title="停用未完成" description={scenarioDeactivateTarget.error} />}
            <div className="modal-actions">
              <Button variant="secondary" type="button" disabled={scenarioDeactivatePending} onClick={() => setScenarioDeactivateTarget(null)}>取消</Button>
              <Button variant="primary" buttonType="destructive" type="button" disabled={scenarioDeactivatePending} onClick={() => confirmDeactivateScenario()}>{scenarioDeactivatePending ? '停用中…' : '确认停用'}</Button>
            </div>
          </div>
        </Modal>}
        {scenarioInstantiateTarget && <Modal
          title={`实例化「${scenarioInstantiateTarget.name || '未命名场景'}」v${scenarioInstantiateTarget.version}`}
          description="基于已发布的不可变版本创建场景快照；实例参数与允许覆盖字段合并后会重新执行结构、引用和跨字段校验。"
          onClose={closeScenarioInstantiation}
          closeDisabled={scenarioInstantiateTarget.saving}
          className="export-manifest-modal"
        >
          <form className="form-grid" onSubmit={submitScenarioInstantiation}>
            <Field label="图谱范围 ID">
              <Input
                name="graph_scope"
                required
                maxLength={200}
                value={scenarioInstantiateTarget.graphScope}
                onChange={(event) => updateScenarioInstantiationField('graphScope', event.target.value)}
                disabled={scenarioInstantiateTarget.saving}
                placeholder="必须与已入图文档的 graph scope 一致"
              />
            </Field>
            {scenarioInstantiationScopes !== null && <p className="secondary-text">当前账号授权范围：{scenarioInstantiationScopes.join('、') || '未分配范围'}。超出范围会被服务端拒绝。</p>}
            <ScenarioInstanceFields
              template={scenarioInstantiateTarget.template}
              draft={scenarioInstantiateTarget.draft}
              onFieldChange={(field, value) => updateScenarioInstantiationField(field, value)}
              disabled={scenarioInstantiateTarget.saving}
            />
            {scenarioInstantiateTarget.error && <Callout variant="danger" title="实例化未完成" description={scenarioInstantiateTarget.error} />}
            {scenarioInstantiateTarget.result ? <div className="detail-block">
              <h3>服务端已创建场景快照</h3>
              <p><strong>{scenarioInstantiateTarget.result.summary}</strong></p>
              <p className="muted-copy">场景 {scenarioInstantiateTarget.result.scenarioId} · 图谱范围 {scenarioInstantiateTarget.result.graphScope || '未返回'}</p>
              <ScenarioInstanceChangeList changes={scenarioInstantiateTarget.result.changes} emptyText="实例与模板字段一致，无覆盖差异。" />
            </div> : <p className="secondary-text">提交前不会写入任何快照；结果以服务端返回的固定模板版本和差异为准。</p>}
            <div className="modal-actions">
              <Button variant="secondary" type="button" onClick={closeScenarioInstantiation} disabled={scenarioInstantiateTarget.saving}>关闭</Button>
              <Button variant="primary" type="submit" disabled={scenarioInstantiateTarget.saving}>{scenarioInstantiateTarget.saving ? '正在创建快照…' : '创建场景快照'}</Button>
            </div>
          </form>
        </Modal>}
        {scenarioDiff && <Modal
          title={`版本差异 · ${scenarioDiff.name}`}
          description={`对比 v${scenarioDiff.fromVersion} 与 v${scenarioDiff.toVersion}`}
          onClose={() => setScenarioDiff(null)}
          className="export-manifest-modal"
        >
          <div className="form-grid">
            <DropdownField
              label="基准版本"
              value={String(scenarioDiff.fromVersion)}
              onValueChange={(value) => loadScenarioDiff(
                scenarioDiff.templateId,
                scenarioDiff.name,
                Number(value),
                scenarioDiff.toVersion,
              )}
              options={Array.from({ length: scenarioDiff.toVersion - 1 }, (_, index) => ({
                value: String(index + 1),
                label: `v${index + 1}`,
              }))}
            />
            {scenarioDiff.loading && <div className="loading-state">正在读取版本差异…</div>}
            {scenarioDiff.error && <Callout variant="danger" title="版本差异读取失败" description={scenarioDiff.error} />}
            {!scenarioDiff.loading && !scenarioDiff.error && !scenarioDiff.changes.length && <div className="empty-state">这两个版本没有字段差异。</div>}
            {!scenarioDiff.loading && !scenarioDiff.error && scenarioDiff.changes.map((change) => <div className="detail-block" key={change.path}>
              <h3>{change.path || '根对象'}</h3>
              <div className="form-two-col">
                <div><div className="muted-copy">v{scenarioDiff.fromVersion}</div><pre>{change.before_present ? JSON.stringify(change.before, null, 2) : '（未设置）'}</pre></div>
                <div><div className="muted-copy">v{scenarioDiff.toVersion}</div><pre>{change.after_present ? JSON.stringify(change.after, null, 2) : '（未设置）'}</pre></div>
              </div>
            </div>)}
          </div>
        </Modal>}
      </>
    )
  }

  function renderDocuments() {
    const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
    const canReviewGraph = capabilities.graphReview
    const canInspectResolution = canViewGraphResolution(identity?.roles ?? [])
    const canCorrectEndpoints = canCorrectGraphEndpoints(identity?.roles ?? [])
    const canManageGraphProfile = capabilities.graphProfileWrites
    const extractionProfileScopeKey = graphScope.trim()
    const extractionProfileView = resolveExtractionProfileView({
      graphScope,
      meta: extractionProfileMeta,
      draft: extractionProfileDraft,
      state: extractionProfileState,
      saving: Boolean(getExtractionProfileSave(extractionProfileSavingScopes, extractionProfileScopeKey)),
      savingScope: extractionProfileScopeKey,
      error: getExtractionProfileError(extractionProfileErrors, extractionProfileScopeKey),
      errorScope: extractionProfileScopeKey,
      canWrite: canManageGraphProfile,
    })
    const graphProfileLocked = extractionProfileView.locked
    const selectedGraphRelationIndex = graphResults?.relations?.findIndex(
      (relation) => relation.uuid === selectedGraphRelation?.uuid,
    ) ?? -1
    const selectedGraphRetrieval = graphRelationRetrievalMeta(
      selectedGraphRelation,
      selectedGraphRelationIndex,
      identity?.roles ?? [],
    )
    const selectedGraphCorrectionState = relationCorrectionState(selectedGraphRelation)
    const selectedGraphCorrectionStale = selectedGraphCorrectionState.stale
    const graphReviewReady = canSubmitGraphReview({
      saving: graphReviewSaving,
      evidenceState: graphReviewEvidenceState,
      sourceStates: graphReviewSourceStates,
      evidence: graphReviewDialog?.evidence ?? [],
      correctionStale: Boolean(graphReviewDialog && isRelationCorrectionStale(graphReviewDialog)),
    })
    const graphReviewDialogSourceSummary = graphRelationSourceSummary(graphReviewDialog)
    return (
      <>
        <PageHeader eyebrow="资料与知识" title="文档与图谱" action={capabilities.documentWrites && <Button variant="primary" iconLeft={<Upload size={16} />} onClick={openDocumentDialog}>登记文档</Button>} />
        <Tabs value={documentTab} onValueChange={setDocumentTab} className="workflow-tabs">
          <TabsList variant="title">
            <TabsTrigger value="documents" text={<>文档 <span className="tab-count">{documentPageItems.length}</span></>} />
            <TabsTrigger value="entities" text="实体与关系" />
            <TabsTrigger value="profile" text="抽取配置" />
          </TabsList>
          <TabsContent value="documents">
            <section className="panel page-panel">
              <div className="toolbar">
                <div className="search-control"><Search size={16} /><Input aria-label="搜索文档" placeholder="按书名、文件名或语料范围搜索" value={documentSearch} onChange={(event) => setDocumentSearch(event.target.value)} /></div>
                <div className="corpus-control"><Label htmlFor="corpus-id">语料范围</Label><Input id="corpus-id" placeholder="全部范围" value={documentCorpusInput} onChange={(event) => setDocumentCorpusInput(event.target.value)} onKeyDown={(event) => { if (event.key === 'Enter') setDocumentCorpus(documentCorpusInput.trim()) }} /><Button variant="secondary" size="small" onClick={() => setDocumentCorpus(documentCorpusInput.trim())}>应用</Button></div>
                <IconButton icon={<RefreshCw size={16} />} aria-label="重新加载文档" title="重新加载文档" variant="secondary" onClick={() => reloadDocuments()} />
              </div>
              {documentState.error && <Callout variant="danger" title="读取文档失败" description={documentState.error} />}
              <DataTable headers={['文档', '语料 / 图谱范围', '格式 / 内容量', '片段', '处理状态', '操作']}>
                {documentState.loading && <EmptyRow colSpan={6}>正在读取文档登记信息…</EmptyRow>}
                {!documentState.loading && !documentState.error && visibleDocuments.map((document) => <DocumentListRow
                  key={document.document_id}
                  document={document}
                  jobs={jobs}
                  canWrite={capabilities.documentWrites}
                  submitting={ingestSubmittingIds.has(document.document_id)}
                  onOpenDetails={openDocumentDetails}
                  onIngest={ingestDocument}
                  onCancelJob={cancelJob}
                />)}
                {!documentState.loading && !documentState.error && visibleDocuments.length === 0 && <EmptyRow colSpan={6}>尚无符合条件的文档。</EmptyRow>}
              </DataTable>
              <div className="table-footer">
                <span>{pageRangeLabel({ offset: documentPage.offset, itemCount: documentPageItems.length })} · 当前页显示 {visibleDocuments.length} 份</span>
                <div className="page-navigation">
                  <Button variant="secondary" size="small" disabled={documentPage.offset === 0 || documentState.loading} onClick={() => reloadDocuments(previousPageOffset({ offset: documentPage.offset, pageSize: DEFAULT_PAGE_SIZE }))}>上一页</Button>
                  <Button variant="secondary" size="small" disabled={!documentPage.hasMore || documentState.loading} onClick={() => reloadDocuments(documentPage.offset + DEFAULT_PAGE_SIZE)}>下一页</Button>
                </div>
                <span>来源哈希 · 原文定位 · 语料范围隔离</span>
              </div>
            </section>
          </TabsContent>
          <TabsContent value="entities">
            <section className="panel page-panel">
              <form className="toolbar graph-search-toolbar" onSubmit={searchGraph}>
                <Field label="图谱范围"><Input value={graphScope} onChange={(event) => changeGraphScope(event.target.value)} list={GRAPH_SCOPE_OPTIONS_ID} placeholder="选择或输入已授权范围" required maxLength={200} /></Field>
                <Field label="实体、关系或主题"><Input value={graphQuery} onChange={(event) => setGraphQuery(event.target.value)} required minLength={2} maxLength={2000} placeholder="输入检索主题" /></Field>
                <Button variant="primary" iconLeft={<Search size={15} />} type="submit" disabled={graphState.loading}>{graphState.loading ? '检索中…' : '检索图谱'}</Button>
                <datalist id={GRAPH_SCOPE_OPTIONS_ID}>
                  {graphScopeOptions.map((option) => <option key={option.value} value={option.value} label={graphScopeOptionLabel(option)}>{graphScopeOptionLabel(option)}</option>)}
                </datalist>
                <div className="graph-search-filters" role="group" aria-label="图谱检索筛选（可选，精确匹配）">
                  <FormControl className="field-control graph-search-filter">
                    <Label htmlFor="graph-entity-filter">实体筛选</Label>
                    <div className="graph-search-filter-control">
                      <Input id="graph-entity-filter" value={graphEntityFilter} onChange={(event) => setGraphEntityFilter(event.target.value)} list={GRAPH_ENTITY_FILTER_OPTIONS_ID} placeholder="选择或输入可见实体 UUID" maxLength={GRAPH_FILTER_MAX_LENGTH} />
                      <IconButton icon={<X size={14} />} aria-label="清除实体筛选" title="清除实体筛选" variant="tertiary" size="small" type="button" disabled={!graphEntityFilter} onClick={() => setGraphEntityFilter('')} />
                    </div>
                  </FormControl>
                  <FormControl className="field-control graph-search-filter">
                    <Label htmlFor="graph-relation-type-filter">关系类型筛选</Label>
                    <div className="graph-search-filter-control">
                      <Input id="graph-relation-type-filter" value={graphRelationTypeFilter} onChange={(event) => setGraphRelationTypeFilter(event.target.value)} list={GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID} placeholder="选择或输入可见关系类型" maxLength={GRAPH_FILTER_MAX_LENGTH} />
                      <IconButton icon={<X size={14} />} aria-label="清除关系类型筛选" title="清除关系类型筛选" variant="tertiary" size="small" type="button" disabled={!graphRelationTypeFilter} onClick={() => setGraphRelationTypeFilter('')} />
                    </div>
                  </FormControl>
                  <datalist id={GRAPH_ENTITY_FILTER_OPTIONS_ID}>
                    {graphFilterCatalog.entities.map((option) => <option key={option.value} value={option.value} label={option.label}>{option.label}</option>)}
                  </datalist>
                  <datalist id={GRAPH_RELATION_TYPE_FILTER_OPTIONS_ID}>
                    {graphFilterCatalog.relationTypes.map((option) => <option key={option.value} value={option.value} label={option.label}>{option.label}</option>)}
                  </datalist>
                </div>
              </form>
              {graphState.error && <div className="graph-feedback"><Callout variant="danger" title="图谱检索失败" description={graphState.error} /></div>}
              {graphState.loading && <div className="loading-state">正在检索授权范围内的实体、关系和来源记录…</div>}
              {!graphState.loading && !graphState.error && !graphResults && <div className="empty-state graph-empty-state">输入图谱范围和主题开始检索；结果将显示在本页，可直接修改条件重新检索。</div>}
              {graphResults && <>
                <section className="graph-section graph-results-summary" aria-label="检索结果概览">
                  <div className="graph-section-heading"><h2>检索结果</h2><span>修改上方图谱范围或主题可重新检索</span></div>
                  <div className="metric-grid compact-metrics">
                    <div className="metric"><span>命中实体</span><strong>{graphResults.entities.length}</strong><small>本次查询返回</small></div>
                    <div className="metric"><span>命中关系</span><strong>{graphResults.relations.length}</strong><small>本次查询返回</small></div>
                    <div className="metric"><span>关联来源片段</span><strong>{graphResults.evidence_count}</strong><small>含 episode 来源记录</small></div>
                    <div className="metric"><span>图谱范围</span><strong>{graphResults.graph_scope}</strong><small>单范围检索</small></div>
                  </div>
                  {(graphResults.candidate_limit_reached || graphResults.unverified_source_count > 0) && <div className="graph-result-notices">
                    {graphResults.candidate_limit_reached && <Callout variant="warning" title="检索候选达到上限" description={`已扩展至 ${graphResults.candidate_limit} 个候选，仍有来源校验失败或授权过滤后的结果不足。请缩小图谱范围或调整查询后重试。`} />}
                    {graphResults.unverified_source_count > 0 && <Callout variant="warning" title="部分来源未通过校验" description={`有 ${graphResults.unverified_source_count} 条来源缺少文档记录，或所属图谱/语料范围不匹配，已从结果中省略。`} />}
                  </div>}
                  <div className="graph-query-caption">检索主题：{graphResults.query}</div>
                  {activeGraphFilterLabels(graphResults.filters).length > 0 && <div className="graph-applied-filters" role="status">
                    <span>本次筛选：</span>
                    {activeGraphFilterLabels(graphResults.filters).map((label) => <Tag key={label} size="sm" variant="info" text={label} />)}
                  </div>}
                </section>
                {graphResults.relations.length > 0 && <section className="graph-section graph-map-section"><div className="graph-section-heading"><h2>关联视图</h2><span>点击关系边，或按跨文档共享实体逐书定位证据</span></div><GraphNeighborhood entities={graphResults.entities} relations={graphResults.relations} selectedRelationId={selectedGraphRelationId} onSelectRelation={setSelectedGraphRelationId} /></section>}
                {graphResults.entities.length > 0 && <details className="graph-entity-details">
                  <summary>命中实体 · {graphResults.entities.length}</summary>
                  <div className="graph-entity-list">{graphResults.entities.map((entity, entityIndex) => <article className="graph-entity" key={entity.uuid || `entity-${entityIndex}`}><div><strong>{entity.name || '未命名实体'}</strong><span>{entity.labels.join(' · ') || 'Entity'}</span></div>{entity.summary && <p>{entity.summary}</p>}</article>)}</div>
                </details>}
                <section className="graph-section graph-relations-section">
                  <div className="graph-section-heading"><h2>关系证据</h2><span>选择一条查看来源</span></div>
                  {graphResults.relations.length > 0 ? <div className="graph-relation-workspace">
                    <div className="graph-relation-list" role="group" aria-label="检索关系">
                      {graphResults.relations.map((relation, relationIndex) => {
                        const retrieval = graphRelationRetrievalMeta(
                          relation,
                          relationIndex,
                          identity?.roles ?? [],
                        )
                        const relationSourceSummary = graphRelationSourceSummary(relation)
                        return <button
                          type="button"
                          className={`graph-relation-option${selectedGraphRelation?.uuid === relation.uuid ? ' is-selected' : ''}`}
                          aria-pressed={selectedGraphRelation?.uuid === relation.uuid}
                          key={relation.uuid || `relation-${relationIndex}`}
                          onClick={() => setSelectedGraphRelationId(relation.uuid)}
                        >
                          <strong>{relation.name}</strong>
                          <span>{relation.source_name || relation.source_node_uuid} → {relation.target_name || relation.target_node_uuid}</span>
                          <small>{relationSourceSummary.label}{retrieval.rankLabel ? ` · ${retrieval.rankLabel}` : ''}</small>
                          {relation.evidence_review && <StatusTag status={relation.evidence_review.status} />}
                          <CorrectionStatusTag relation={relation} />
                        </button>
                      })}
                    </div>
                    {selectedGraphRelation && <article id={`graph-relation-${selectedGraphRelation.uuid}`} className="graph-relation-detail">
                      <div className="graph-relation-heading"><span>{selectedGraphRelation.source_name || selectedGraphRelation.source_node_uuid}</span><ArrowRight size={15} /><strong>{selectedGraphRelation.name}</strong><ArrowRight size={15} /><span>{selectedGraphRelation.target_name || selectedGraphRelation.target_node_uuid}</span></div>
                      {selectedGraphRetrieval.rank !== null && <div className="graph-review-status">
                        <span>{selectedGraphRetrieval.rankLabel}（本次授权可见结果）</span>
                        {selectedGraphRetrieval.scoreLabel && <span title="原始 RRF 融合分数，仅用于本次排序">{selectedGraphRetrieval.scoreLabel}</span>}
                        <span>{GRAPH_RETRIEVAL_NOTICE}</span>
                      </div>}
                      <p>{selectedGraphRelation.fact}</p>
                      {selectedGraphRelation.fact_truncated && <Callout variant="warning" title="关系事实已截断" description="完整事实未载入，不能对其作出完整性复核。" />}
                      <div className="graph-review-row">
                        <div className="graph-review-status">
                          <CorrectionStatusTag relation={selectedGraphRelation} showOriginal />
                          {selectedGraphRelation.evidence_review && <><StatusTag status={selectedGraphRelation.evidence_review.status} />{selectedGraphRelation.evidence_review.stale && <StatusTag status="stale_review" />}<span>{selectedGraphRelation.evidence_review.reviewer} · {formatDisplayDateTime(selectedGraphRelation.evidence_review.updated_at)}</span></>}
                          {selectedGraphCorrectionState.revision > 0 && !selectedGraphCorrectionStale && (!selectedGraphRelation.evidence_review || selectedGraphRelation.evidence_review.stale) && <span className="graph-correction-review-hint">实体端点已修订，需重新复核</span>}
                        </div>
                        {canReviewGraph && selectedGraphCorrectionStale && <span className="graph-correction-review-blocked" role="status">修订已过期，暂不可复核</span>}
                        {canReviewGraph && !selectedGraphCorrectionStale && selectedGraphRelation.evidence.length > 0 && !selectedGraphRelation.fact_truncated && <Button variant="secondary" size="small" onClick={() => openGraphReview(selectedGraphRelation)}>{selectedGraphRelation.evidence_review ? '更新复核' : '复核证据'}</Button>}
                      </div>
                      {selectedGraphCorrectionStale && <Callout
                        variant="warning"
                        title="修订已过期"
                        description={canCorrectEndpoints
                          ? '当前关系修订已过期，禁止复核。请先还原原始识别，再重新检索并复核。'
                          : '当前关系修订已过期，禁止复核。请联系数据管理员或系统管理员还原原始识别。'}
                      />}
                      {selectedGraphRelation.evidence_review?.note && <p className="graph-review-note">复核意见：{selectedGraphRelation.evidence_review.note}</p>}
                      {selectedGraphRelation.evidence_review?.history?.length > 1 && <details className="graph-review-history"><summary>查看 {selectedGraphRelation.evidence_review.history.length} 条复核记录</summary>{selectedGraphRelation.evidence_review.history.map((item) => <div key={`${item.updated_at}-${item.reviewer}-${item.evidence_sha256}`}><div><StatusTag status={item.status} />{item.stale && <StatusTag status="stale_review" />}<span>{item.reviewer} · {formatDisplayDateTime(item.updated_at)}</span></div>{item.note && <p>{item.note}</p>}</div>)}</details>}
                      {canCorrectEndpoints && <GraphEndpointCorrection
                        key={`${identityKey}:${graphResults.graph_scope}:${graphSearchEpoch}:${graphResults.filter_key ?? ''}:${selectedGraphRelation.uuid}:${selectedGraphCorrectionState.revision}:${selectedGraphCorrectionStale ? 'stale' : 'fresh'}`}
                        relation={selectedGraphRelation}
                        relations={graphResults.relations}
                        graphScope={graphResults.graph_scope}
                        roles={identity?.roles ?? []}
                        sessionKey={identityKey}
                        searchKey={`${graphSearchEpoch}:${graphResults.filter_key ?? ''}`}
                        onSaved={handleEndpointCorrectionSaved}
                        onRefreshRequested={() => {
                          void rerunGraphSearch({ preserveRelationId: selectedGraphRelation.uuid })
                        }}
                      />}
                      {canInspectResolution && <p className="graph-correction-origin-note">来源片段下的「归并记录」为入图时的原始归并记录，不随实体修订改变。</p>}
                      {selectedGraphRelation.evidence.map((evidence, evidenceIndex) => <div className="evidence-item" key={evidence.episode_id || `evidence-${evidenceIndex}`}>
                        <div className="evidence-heading">
                          <FileText size={13} />
                          <GraphEvidenceSourceMeta
                            title={evidence.source_title || evidence.document_id || '未关联文档'}
                            pageStart={evidence.page_start}
                            pageEnd={evidence.page_end}
                            locators={evidence.source_locators}
                          />
                          {evidence.document_id && evidence.page_start && <IconButton icon={<BookOpenText size={14} />} aria-label="查看引用原文页" title="查看引用原文页" variant="tertiary" onClick={() => openDocumentDetails(evidence.document_id, evidence.page_start)} />}
                        </div>
                        {canInspectResolution && <GraphResolutionDetails
                          key={`${identityKey}:${graphResults.graph_scope}:${graphResults.filter_key ?? ''}:${selectedGraphRelation.uuid}:${evidence.episode_id}:${evidence.document_id ?? ''}:${evidence.chunk_id ?? ''}`}
                          evidence={evidence}
                          relation={selectedGraphRelation}
                          graphScope={graphResults.graph_scope}
                          roles={identity?.roles ?? []}
                          sessionKey={identityKey}
                        />}
                        <GraphEvidenceExcerpt
                          evidence={evidence}
                          sessionKey={identityKey}
                          roles={identity?.roles ?? []}
                          graphScope={graphResults.graph_scope}
                          relationKey={selectedGraphRelation.uuid}
                          getChunks={documentsApi.getChunks}
                        />
                      </div>)}
                      {selectedGraphRelation.evidence.length === 0 && <div className="muted-copy">当前检索结果没有可读取的来源 episode。</div>}
                    </article>}
                  </div> : <div className="empty-state">当前检索没有返回关系。</div>}
                </section>
              </>}
            </section>
          </TabsContent>
          <TabsContent value="profile">
            <ExtractionProfilePanel
              graphScope={graphScope}
              onGraphScopeChange={updateGraphScope}
              extractionProfileDraft={extractionProfileView.draft}
              onExtractionProfileDraftChange={setExtractionProfileDraft}
              extractionProfileMeta={extractionProfileView.meta}
              extractionProfileState={extractionProfileView.state}
              extractionProfileSaving={extractionProfileView.saving}
              extractionProfileError={extractionProfileView.error}
              extractionProfileReady={extractionProfileView.ready}
              extractionProfileCanSubmit={extractionProfileView.canSubmit}
              canManageGraphProfile={canManageGraphProfile}
              graphProfileLocked={graphProfileLocked}
              sessionKey={identityKey}
              onReload={reloadExtractionProfile}
              onSubmit={createExtractionProfile}
            />
          </TabsContent>
        </Tabs>
        {documentDetailOpen && <Modal
          title={documentDetail?.title || documentDetail?.file_name || '文档详情'}
          className="document-detail-modal"
          onClose={closeDocumentDetails}
        >
          {documentDetailState.loading && !documentDetail && <div className="loading-state">正在读取文档详情与页面内容…</div>}
          {documentDetailState.error && <div className="detail-error-row"><Callout variant="danger" title="文档详情不可用" description={documentDetailState.error} /><Button variant="secondary" size="small" onClick={() => refreshDocumentDetails()}>重试</Button></div>}
          {documentDetail && <DocumentDetailView
            document={documentDetail}
            loading={documentDetailState.loading}
            pageOffset={detailPageOffset}
            onPageOffsetChange={setDetailPageOffset}
            selectedPageNumber={selectedDetailPageNumber}
            onSelectedPageChange={setSelectedDetailPageNumber}
            onRefresh={() => refreshDocumentDetails()}
            enrichmentJobs={jobs.filter((job) => job.job_type === PAGE_ENRICHMENT_JOB_TYPE && job.document_id === documentDetail.document_id)}
            onCancelJob={cancelJob}
            onEnrichPages={enrichPages}
            onLoadPageImage={documentsApi.pageImage}
            canWrite={capabilities.documentWrites}
            canManageExportPolicy={capabilities.exportRevoke}
            canManageDeletionRequest={capabilities.deletionRequest}
            onExportPolicySaved={() => {
              exportPreviewRequest.current += 1
              setExportPreview(null)
              setExportPreviewState({ loading: false, error: '' })
            }}
          />}
        </Modal>}
        {capabilities.documentWrites && documentDialogOpen && <Modal title="登记文档" onClose={() => setDocumentDialogOpen(false)} closeDisabled={documentSaving}>
          <form className="form-grid" onSubmit={uploadDocument}>
            <Field label="文档文件"><Input name="file" type="file" accept={documentFormats.join(',')} disabled={documentFormatsLoading || !documentFormats.length} onChange={handleDocumentFileChange} required /></Field>
            <p className="secondary-text">单文件上限 {formatDocumentFileSize(documentMaxBytes)}；超过上限的文件会在选择或提交时提示，不会读取文件内容。</p>
            <Field label="书名"><Input name="title" maxLength={500} placeholder="文档标题" /></Field>
            <Field label="作者"><Input name="author" maxLength={500} placeholder="作者或编者" /></Field>
            <Field label="公开来源 URL"><Input name="source_url" type="url" maxLength={2000} placeholder="https://（可选）" /></Field>
            <Field label="来源与权利说明"><Input name="authorization_note" maxLength={2000} placeholder="记录来源、权利或授权信息（可选）" /></Field>
            <Field label="用途说明"><Input name="usage_note" maxLength={2000} placeholder="记录使用范围、场景或用途限制（可选）" /></Field>
            <DocumentRegistrationScopeFields
              corpusIdError={documentCorpusIdError}
              graphScopeIdError={documentGraphScopeIdError}
              corpusIdInputRef={documentCorpusIdInput}
              graphScopeIdInputRef={documentGraphScopeIdInput}
              onCorpusIdChange={handleDocumentCorpusIdChange}
              onGraphScopeIdChange={handleDocumentGraphScopeIdChange}
              onScopeInvalid={handleDocumentScopeInvalid}
            />
            <details className="advanced-fields"><summary>分块参数</summary>
              <div className="form-grid">
                <DropdownField label="分块策略" name="chunking_strategy_version" value={documentChunkStrategy} onValueChange={setDocumentChunkStrategy} options={CHUNK_STRATEGY_OPTIONS} disabled={documentSaving} required />
                <div className="form-two-col">
                  <Field label="目标最小块长度"><Input name="chunk_min_characters" type="number" min="0" max="32000" step="1" defaultValue="800" required /></Field>
                  <Field label="单块最大字符数"><Input name="chunk_max_characters" type="number" min="256" max="32000" step="1" defaultValue="4000" required /></Field>
                  <Field label="相邻块重叠字符数"><Input name="chunk_overlap_characters" type="number" min="0" max="16000" step="1" defaultValue="400" required /></Field>
                </div>
              </div>
            </details>
            {documentFormatsError && <Callout variant="danger" title="文档格式列表不可用" description={documentFormatsError} />}
            {documentSaving && documentUploadProgress && <Callout variant="info" title={documentUploadProgress.phase === 'processing' ? '服务器处理中' : '正在上传'} description={documentUploadProgressLabel(documentUploadProgress)} />}
            {documentError && <Callout variant="danger" title="无法上传" description={documentError} />}
            <div className="modal-actions">{documentSaving
              ? <Button variant="secondary" type="button" onClick={cancelDocumentUpload}>取消上传</Button>
              : <Button variant="secondary" type="button" onClick={() => setDocumentDialogOpen(false)}>取消</Button>}<Button variant="primary" type="submit" disabled={documentSaving || documentFormatsLoading || !documentFormats.length}>{documentSaving ? documentUploadButtonLabel(documentUploadProgress) : '上传并解析'}</Button></div>
          </form>
        </Modal>}
        {shouldRenderGraphReviewDialog('documents', graphReviewDialog) && <Modal
          title="复核关系证据"
          description="核对关系事实与来源片段，并对照原始页面与来源定位。"
          className="graph-review-modal"
          onClose={() => { if (!graphReviewSaving) closeGraphReview() }}
          closeDisabled={graphReviewSaving}
        >
          <form className="form-grid" onSubmit={submitGraphReview}>
            <div className="graph-review-fact"><strong>{graphReviewDialog.name}</strong><p>{graphReviewDialog.fact}</p><span>{graphReviewDialogSourceSummary.label} · {graphResults?.graph_scope}</span></div>
            {graphReviewEvidenceState.loading && <div className="loading-state">正在读取完整来源分块…</div>}
            {graphReviewEvidenceState.error && <Callout variant="danger" title="完整来源不可用" description={graphReviewEvidenceState.error} />}
            <div className="graph-review-evidence">
              <h3>来源片段 · {graphReviewDialog.evidence.length}</h3>
              {graphReviewDialog.evidence.map((evidence) => <GraphReviewSourcePreview
                key={evidence.episode_id}
                evidence={evidence}
                onLoadPageImage={documentsApi.pageImage}
                onStateChange={(state) => setGraphReviewSourceStates((current) => ({
                  ...current,
                  [evidence.episode_id]: state,
                }))}
              />)}
            </div>
            <DropdownField label="复核结论" value={graphReviewStatus} onValueChange={setGraphReviewStatus} options={[{ value: 'supported', label: '证据支持' }, { value: 'partially_supported', label: '部分支持' }, { value: 'unsupported', label: '证据不支持' }]} />
            <Field label={graphReviewStatus === 'supported' ? '复核意见' : '复核意见（必填）'}><TextArea value={graphReviewNote} onChange={(event) => setGraphReviewNote(event.target.value)} rows={3} maxLength={2000} required={graphReviewStatus !== 'supported'} placeholder="记录关系事实与来源证据的对应情况" /></Field>
            {graphReviewError && <Callout variant="danger" title="复核未保存" description={graphReviewError} />}
            <div className="modal-actions">
              <Button variant="secondary" type="button" disabled={graphReviewSaving} onClick={closeGraphReview}>取消</Button>
              <Button variant="primary" type="submit" disabled={graphReviewSaving || !graphReviewReady}>{graphReviewSaving ? '保存中…' : '保存复核'}</Button>
            </div>
          </form>
        </Modal>}
      </>
    )
  }

  function renderGeneration() {
    const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
    const templatePanelState = generationTemplatePanelState(templateState, publishedTemplates)
    const snapshotPanelState = generationResult
      ? generationSnapshotPanelState(generationResult, generationSnapshotState)
      : 'idle'
    const generationFailureReason = generationResult
      ? describeGenerationFailureReason(generationResult)
      : ''
    const activeGenerationJobs = jobs.filter((job) => job.job_type === 'dataset_generation' && isActiveJob(job))
    return <>
      <PageHeader eyebrow="训练样本" title="数据生成" action={<><Button variant="tertiary" size="small" iconLeft={<FileText size={15} />} onClick={() => navigate('help')}>格式说明</Button><Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={refreshGenerationTasks}>刷新任务</Button></>} />
      {activeGenerationJobs.map((job) => <section className="panel" key={job.job_id}>
        <div className="panel-heading"><div><h2>生成任务正在处理</h2><p>任务 {job.task_id} · 图谱范围 {job.graphScope || '受服务端任务记录约束'}</p></div></div>
        <JobProgress job={job} onCancel={cancelJob} canCancel={capabilities.documentWrites} />
      </section>)}
      <Tabs value={generationTab} onValueChange={setGenerationTab} className="workflow-tabs">
        <TabsList variant="title" aria-label="数据生成工作区">
          <TabsTrigger value="configure" text="任务配置" />
          <TabsTrigger value="results" text={<>最近结果 {generationResult && <span className="tab-count">1</span>}</>} />
          <TabsTrigger value="tasks" text={<>任务历史 <span className="tab-count">{generationTasks.length}</span></>} />
        </TabsList>
        <TabsContent value="configure" forceMount>
          <section className="panel">
            <div className="panel-heading"><div><h2>创建单轮生成任务</h2></div><Tag size="sm" variant="neutral" text="服务端模型配置" /></div>
            {!capabilities.documentWrites && <Callout variant="info" title="只读任务视图" description="当前账号仅可查看生成结果与任务历史，不能创建生成任务。" />}
            {capabilities.documentWrites && templatePanelState === 'loading' && <div className="loading-state">正在读取已发布的场景版本…</div>}
            {capabilities.documentWrites && templatePanelState === 'error' && <div className="detail-error-row"><Callout variant="danger" title="场景模板读取失败" description={templateState.error} /><Button variant="secondary" size="small" onClick={reloadGenerationTemplates}>重试读取模板</Button></div>}
            {capabilities.documentWrites && templatePanelState === 'empty' && <div className="empty-state">当前没有可用的已发布场景版本。请先在场景库配置并发布一个版本。</div>}
            {capabilities.documentWrites && templatePanelState === 'ready' && <form className="form-grid" onSubmit={createGenerationTask}>
              <div className="form-two-col">
                <DropdownField label="已发布场景版本" value={generationTemplateKey} onValueChange={setGenerationTemplateKey} required options={publishedTemplates.map((item) => ({ value: `${item.template_id}:${item.version}`, label: `${item.name} · v${item.version}` }))} />
                <Field label="图谱范围 ID"><Input name="graph_scope" required maxLength={200} defaultValue="public-books" placeholder="必须与已入图文档的 graph scope 一致" /></Field>
              </div>
              <ScenarioInstanceFields
                template={selectedGenerationTemplate}
                draft={syncScenarioInstanceFormState(scenarioInstanceFormState, selectedGenerationTemplateKey).draft}
                onFieldChange={(field, value) => setScenarioInstanceFormState((current) => updateScenarioInstanceFormDraft(
                  syncScenarioInstanceFormState(current, selectedGenerationTemplateKey),
                  field,
                  value,
                ))}
              />
              <div className="form-two-col">
                <Field label="问题数量（1–50）"><Input name="question_count" type="number" min="1" max="50" defaultValue="5" required /></Field>
                <Field label="数据集 instruction"><Input name="instruction" maxLength={5000} placeholder="可留空，导出 schema 将使用服务端默认 instruction" /></Field>
              </div>
              <Field label="图谱覆盖目标，每行一项"><TextArea name="coverage_goals" rows={3} required defaultValue="覆盖场景涉及的关键实体及其关系\n覆盖跨来源书籍中可关联的实体关系" /></Field>
              <div className="form-two-col">
                <Field label="思维过程模板版本"><Input name="think_template_version" {...generationThinkTemplateControlProps(generationIncludeThink)} maxLength={100} defaultValue="think.v1" /></Field>
                <Field label="答案模板版本"><Input name="answer_template_version" required maxLength={100} defaultValue="answer.v1" /></Field>
              </div>
              <details className="advanced-fields"><summary>编辑生成模板</summary><div className="form-grid">
                <Field label="思维过程模板"><TextArea name="think_template" rows={4} {...generationThinkTemplateControlProps(generationIncludeThink)} maxLength={10000} defaultValue="按模板步骤检索给定图谱证据，逐步说明证据与问题之间的关系。只引用已提供的证据，不补充外部事实。" /></Field>
                <Field label="答案模板"><TextArea name="answer_template" rows={4} required maxLength={10000} defaultValue="仅依据给定证据和所选场景，按规范公文结构形成训练回答。区分证据事实、推断与限制，不补造事实，不生成针对现实对象的可执行行动指令。" /></Field>
              </div></details>
              <label className="checkbox-row"><input name="include_think" type="checkbox" checked={generationIncludeThink} onChange={(event) => setGenerationIncludeThink(event.target.checked)} />在本批生成样本中保留模板生成的 think 字段</label>
              {!generationIncludeThink && <p className="secondary-text">已关闭 think 生成：思维过程模板与版本已禁用，请求不会提交这两个字段。</p>}
              <label className="checkbox-row"><input name="coverage_iteration_enabled" type="checkbox" checked={generationCoverageIteration} onChange={(event) => setGenerationCoverageIteration(event.target.checked)} />启用有界覆盖缺口迭代（默认关闭，保持单轮生成）</label>
              {generationCoverageIteration && <div className="form-grid">
                <div className="form-two-col">
                  <Field label="每目标最多生成轮次（1–4）"><Input name="coverage_max_rounds" type="number" min="1" max="4" step="1" defaultValue="2" required /></Field>
                  <Field label="覆盖阈值（%，0–100）"><Input name="coverage_threshold_percent" type="number" min="0" max="100" step="0.01" defaultValue="100" required /></Field>
                </div>
                <Field label="候选尝试上限（可选，1–200）"><Input name="coverage_max_attempts" type="number" min="1" max="200" step="1" placeholder="留空则使用问题数量 × 轮次得到的显式上限" /></Field>
                <p className="secondary-text">阈值按配置目标的已验证候选关系单元中被已入库样本答案证据覆盖的比例计算，按万分位精度比较。覆盖仍只限配置目标检索结果，不代表全图覆盖，也不等于人工审核验收。</p>
              </div>}
              {generationFailure && <GenerationFailureDiagnostics diagnostic={generationFailure} />}
              {generationError && <Callout variant="danger" title="生成未完成" description={generationError} />}
              <div className="form-submit-row"><Button variant="primary" type="submit" disabled={generationSaving || templateState.loading} iconLeft={<Sparkles size={15} />}>{generationSaving ? '正在提交任务…' : '确认并排队'}</Button></div>
            </form>}
          </section>
        </TabsContent>
        <TabsContent value="results" forceMount>
        {generationResult ? <section className="panel">
        <div className="panel-heading"><div><h2>最近生成结果</h2><p>任务 {generationResult.task_id}</p></div><StatusTag status={generationResult.status} /></div>
        <div className="metric-grid compact-metrics"><div className="metric"><span>有效候选数</span><strong>{describeGenerationCandidateQuestionCount(generationResult)}</strong><small>覆盖目标生成问题合计</small></div><div className="metric"><span>问题生成调用</span><strong>{describeGenerationMetric(generationResult.question_generation_call_count)}</strong><small>有界轮次内的模型调用</small></div><div className="metric"><span>候选尝试</span><strong>{describeGenerationAttemptCount(generationResult)}</strong><small>实际 / 显式上限</small></div><div className="metric"><span>二次检索证据</span><strong>{describeGenerationMetric(generationResult.retrieved_evidence_count)}</strong><small>问题二次检索，不含目标初检</small></div><div className="metric"><span>近重复过滤</span><strong>{describeGenerationMetric(generationResult.duplicate_question_count)}</strong><small>跨覆盖目标与轮次</small></div><div className="metric"><span>无证据问题</span><strong>{describeGenerationMetric(generationResult.unsupported_question_count)}</strong><small>未进入样本</small></div><div className="metric"><span>已入库样本</span><strong>{describeGenerationStoredSampleCount(generationResult)}</strong><small>实际持久化</small></div><div className="metric"><span>场景快照</span><strong>{snapshotPanelState === 'ready' ? `v${generationResult.snapshot.snapshot_version}` : snapshotPanelState === 'loading' ? '读取中' : snapshotPanelState === 'error' ? '读取失败' : '未返回'}</strong><small>{snapshotPanelState === 'ready' ? generationResult.snapshot.scenario_id : snapshotPanelState === 'error' ? '可重试读取' : generationResult.task_id}</small></div></div>
        {snapshotPanelState === 'error' && <div className="detail-error-row"><Callout variant="danger" title="场景快照读取失败" description={generationSnapshotState.error || '服务端未返回场景快照'} /><Button variant="secondary" size="small" onClick={() => loadGenerationSnapshot(generationResult)}>重试读取快照</Button></div>}
        {snapshotPanelState === 'idle' && <p className="secondary-text">任务未返回场景快照，无法展示固定的模板版本。</p>}
        {snapshotPanelState === 'ready' && <details className="generation-coverage-details">
          <summary>实例差异 · {describeGenerationInstantiation(generationResult, generationInstantiationState)}</summary>
          {generationResult.snapshot?.has_instantiation === true && generationInstantiationState.error && <Callout variant="warning" title="实例差异不可用" description={generationInstantiationState.error} />}
          {generationResult.snapshot?.has_instantiation === true && generationResult.instantiation && <ScenarioInstanceChangeList changes={generationResult.instantiation.diff ?? []} emptyText="该快照与模板字段一致，无实例覆盖差异。" />}
          {generationResult.snapshot?.has_instantiation === true && !generationInstantiationState.loading && !generationInstantiationState.error && !generationResult.instantiation && <p className="secondary-text">尚未读取到已保存的实例差异。</p>}
          {generationResult.snapshot?.has_instantiation !== true && <p className="secondary-text">历史快照未记录实例差异。</p>}
        </details>}
        {generationFailureReason && <p className="provenance-line">未生成样本原因：{generationFailureReason}</p>}
        {generationResult?.status === 'failed' && <GenerationFailureDiagnostics diagnostic={resolveGenerationDiagnostic({ result: generationResult })} taskId={generationResult.task_id} />}
        <details className="generation-coverage-details">
          <summary>覆盖详情 · {describeGenerationCoverageSummary(generationResult)}</summary>
          <Callout variant="warning" title="覆盖说明" description={generationResult.coverage_note || '覆盖范围说明不可用。请勿据此宣称图谱内容已穷尽。'} />
          <div className="provenance-line">停止原因：{describeGenerationStopReason(generationResult.stop_reason)} · 未覆盖配置目标：{describeGenerationUncoveredGoals(generationResult)}</div>
          <div className="provenance-line">覆盖迭代策略：{describeGenerationIterationPolicy(generationResult)} · 问题生成调用 {describeGenerationMetric(generationResult.question_generation_call_count)} 次 · 候选尝试 {describeGenerationAttemptCount(generationResult)}</div>
          <div className="provenance-line">关系覆盖仅统计本次目标检索返回的关系；单元覆盖只来自已入库样本的答案证据，不代表人工已接受。</div>
          {Array.isArray(generationResult.uncovered_coverage_unit_ids) && !!generationResult.uncovered_coverage_unit_ids.length && <GenerationUncoveredUnits result={generationResult} />}
          <GenerationCoverageInventories result={generationResult} />
          <DataTable headers={['覆盖目标', '命中', '检索证据', '生成问题', '近重复', '无证据', '入库样本', '单元覆盖', '轮次', '状态']}>
            {(Array.isArray(generationResult.coverage) ? generationResult.coverage : []).map((item) => <TableRow key={item.goal}>
              <TableCell><strong>{item.goal}</strong></TableCell>
              <TableCell>{item.matched ? '是' : '否'}</TableCell>
              <TableCell>{describeGenerationMetric(item.evidence_count)}</TableCell>
              <TableCell>{describeGenerationMetric(item.generated_question_count)}</TableCell>
              <TableCell>{describeGenerationMetric(item.duplicate_question_count)}</TableCell>
              <TableCell>{describeGenerationMetric(item.unsupported_question_count)}</TableCell>
              <TableCell>{describeGenerationMetric(item.supported_sample_count)}</TableCell>
              <TableCell>{describeGenerationGoalUnitCoverage(item)}</TableCell>
              <TableCell>{describeGenerationMetric(item.generation_rounds)}</TableCell>
              <TableCell>{item.status === 'covered' ? '有证据并生成' : item.status === 'no_evidence' ? '无检索证据' : item.status === 'no_questions' ? '未生成问题' : '没有可用样本'}</TableCell>
            </TableRow>)}
            {!generationResult.coverage?.length && <EmptyRow colSpan={10}>{describeGenerationCoverageTableEmpty(generationResult)}</EmptyRow>}
          </DataTable>
          {generationResult.snapshot && <div className="provenance-line">场景模板 {generationResult.snapshot.template_id} v{generationResult.snapshot.template_version} · 图谱范围 {generationResult.graphScope}</div>}
        </details>
      </section> : <div className="empty-state">生成任务完成后，覆盖报告和来源信息会显示在这里。</div>}
        </TabsContent>
        <TabsContent value="tasks" forceMount>
          <section className="panel page-panel">
            <div className="panel-heading"><div><h2>生成任务</h2></div></div>
            {generationTaskState.error && <Callout variant="danger" title="任务状态读取失败" description={generationTaskState.error} />}
            <DataTable headers={['任务 ID', '类型', '图谱范围', '场景快照', '样本数', '进度', '状态', '详情']}>
              {generationTaskState.loading && <EmptyRow colSpan={8}>正在读取任务状态…</EmptyRow>}
              {!generationTaskState.loading && generationTasks.map((task) => <TableRow key={task.task_id}><TableCell>{task.task_id}</TableCell><TableCell>{task.task_type}</TableCell><TableCell>{task.graph_scope}</TableCell><TableCell>{task.scenario_id} · v{task.scenario_snapshot_version}</TableCell><TableCell>{task.sampleCount}</TableCell><TableCell>{task.progress}%</TableCell><TableCell><StatusTag status={task.status} />{task.error && <GenerationFailureDiagnostics compact diagnostic={resolveGenerationDiagnostic({ task })} taskId={task.task_id} />}</TableCell><TableCell><IconButton icon={<Eye size={15} />} aria-label={`查看任务 ${task.task_id} 详情`} title="查看任务详情" variant="tertiary" onClick={() => openGenerationTaskDetails(task.task_id)} /></TableCell></TableRow>)}
              {!generationTaskState.loading && !generationTaskState.error && !generationTasks.length && <EmptyRow colSpan={8}>当前授权范围内没有生成任务。</EmptyRow>}
            </DataTable>
          </section>
        </TabsContent>
      </Tabs>
      {generationTaskDetail.open && <Modal title="生成任务详情" description={generationTaskDetail.taskId} className="generation-task-modal" onClose={closeGenerationTaskDetails}>
        {generationTaskDetail.loading && <div className="loading-state">正在读取任务详情…</div>}
        {generationTaskDetail.error && <Callout variant="danger" title="任务详情不可用" description={generationTaskDetail.error} />}
        {generationTaskDetail.task && <div className="generation-task-detail">
          <div className="generation-task-facts">
            <div><span>状态</span><StatusTag status={generationTaskDetail.task.status} /></div>
            <div><span>任务类型</span><strong>{generationTaskDetail.task.task_type}</strong></div>
            <div><span>图谱范围</span><strong>{generationTaskDetail.task.graph_scope}</strong></div>
            <div><span>场景快照</span><strong>{generationTaskDetail.task.scenario_id} · v{generationTaskDetail.task.scenario_snapshot_version}</strong></div>
            <div><span>进度</span><strong>{generationTaskDetail.task.progress}%</strong></div>
            <div><span>样本数</span><strong>{generationTaskDetail.total ?? generationTaskDetail.samples.length}</strong></div>
          </div>
          {generationTaskDetail.task.error && <GenerationFailureDiagnostics diagnostic={resolveGenerationDiagnostic({ task: generationTaskDetail.task })} taskId={generationTaskDetail.task.task_id} />}
          <DataTable headers={['样本 ID', '问题', '状态']}>
            {generationTaskDetail.samples.map((sample) => <TableRow key={sample.sample_id}><TableCell>{sample.sample_id}</TableCell><TableCell><span className="task-sample-question">{sample.question}</span></TableCell><TableCell><StatusTag status={sample.status} /></TableCell></TableRow>)}
            {!generationTaskDetail.samples.length && <EmptyRow colSpan={3}>该任务尚未生成样本。</EmptyRow>}
          </DataTable>
          <div className="table-footer">
            <span>{pageRangeLabel({ offset: 0, itemCount: generationTaskDetail.samples.length, total: generationTaskDetail.total })}</span>
            {generationTaskDetail.nextOffset !== null && <Button variant="secondary" size="small" onClick={loadMoreGenerationTaskSamples} disabled={generationTaskDetail.loadingMore}>{generationTaskDetail.loadingMore ? '正在读取…' : '加载更多样本'}</Button>}
          </div>
        </div>}
      </Modal>}
    </>
  }

  function renderReview() {
    const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
    const selectedDetailReady = isSelectedSampleDetailReady(selectedSample, selectedSampleId, sampleDetailState)
    const stageEvidence = selectedDetailReady ? resolveReviewStageEvidence(selectedSample) : null
    const thinkDisabled = selectedSample?.metadata?.include_think === false
    // Placeholder completion IDs are display-only: a preference pair must be
    // backed by real, answered candidates or it would submit an ambiguous write.
    const candidateOptions = selectedDetailReady
      ? (selectedSample.completions ?? []).filter((item) => item.completion_id && item.answer)
      : []
    const batchSelectionCount = batchReviewSelection.size
    const batchAtLimit = batchSelectionCount >= MAX_BATCH_REVIEW_SELECTION
    const preferenceSelected = Boolean(preferenceSelection.chosen || preferenceSelection.rejected)
    let preferenceProblem = ''
    if (preferenceSelected) {
      if (!preferenceSelection.chosen || !preferenceSelection.rejected) {
        preferenceProblem = '请同时选择 chosen 和 rejected 两个候选。'
      } else if (preferenceSelection.chosen === preferenceSelection.rejected) {
        preferenceProblem = 'chosen 与 rejected 必须选择不同候选。'
      } else {
        const chosen = candidateOptions.find((item) => item.completion_id === preferenceSelection.chosen)
        const rejected = candidateOptions.find((item) => item.completion_id === preferenceSelection.rejected)
        if (!chosen || !rejected) preferenceProblem = '请选择两个已评分候选。'
        else if (chosen.answer === rejected.answer) preferenceProblem = 'chosen 与 rejected 的答案文本必须不同。'
      }
      if (!preferenceProblem && !reviewReason.trim()) {
        preferenceProblem = '设置 DPO 偏好对并批准时必须填写审核原因。'
      }
    }
    const scoreList = selectedDetailReady && selectedSample.rubric
      ? <div className="score-list"><h4>已保存评分</h4>{selectedSample.completions?.map((item, index) => <article key={item.completion_id || `completion-${index}`}><div><strong>{item.completion_id || '未命名候选'}</strong><Tag size="sm" variant="info" text={formatRewardScore(item.reward)} /></div><p>{item.reward?.rationale || '未提供评分说明'}</p><small>{item.reward?.reward_model_version || '未记录模型版本'} · {item.reward?.dimensions ? JSON.stringify(item.reward.dimensions) : '未提供维度详情'}</small></article>)}</div>
      : null
    return <>
      <PageHeader eyebrow="质量控制" title="审核与评分" action={<Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={reloadSamples}>刷新样本</Button>} />
      <Callout variant="warning" title="审核门槛" description="导出端只选择已批准样本，且会再次校验来源证据和格式。教师模型评分不是人工批准的替代。" />
      <div className="review-workspace">
      <section className="panel page-panel review-queue">
        <div className="toolbar review-queue-toolbar"><DropdownField label="审核状态" value={sampleFilter || '__all__'} onValueChange={(value) => { invalidateReviewWindow(); resetBatchReviewSelection(); setSampleFilter(value === '__all__' ? '' : value) }} options={[{ value: '__all__', label: '全部状态' }, { value: 'draft', label: '草稿' }, { value: 'needs_review', label: '待审核' }, { value: 'approved', label: '已批准' }, { value: 'rejected', label: '已拒绝' }]} /><div className="search-control"><Search size={15} /><Input aria-label="搜索样本" placeholder="搜索问题或样本 ID" value={sampleSearch} onChange={(event) => { invalidateReviewWindow(); resetBatchReviewSelection(); setSampleSearch(event.target.value) }} /></div><span className="toolbar-count">{sampleState.loading ? '读取中…' : `已加载 ${reviewSamples.length}${samplePage.total === null ? '' : ` / ${samplePage.total}`} 条`}</span></div>
        {sampleState.error && <Callout variant="danger" title="读取审核队列失败" description={sampleState.error} />}
        {capabilities.sampleReview && <section className="batch-review-bar" aria-label="批量审核">
          <div className="batch-review-heading"><strong>批量审核</strong><span className="secondary-text" aria-live="polite">已选择 {batchSelectionCount} / {MAX_BATCH_REVIEW_SELECTION} 条（仅限当前可见的待审核样本）</span></div>
          <Field label="批量拒绝原因（仅拒绝时记录，拒绝必填）"><TextArea value={batchReviewReason} onChange={(event) => setBatchReviewReason(event.target.value)} rows={2} maxLength={2000} placeholder="共享的拒绝原因；批量批准不使用并记录此原因" /></Field>
          <div className="batch-review-actions">
            <Button variant="primary" size="small" disabled={!batchSelectionCount || batchReviewState.running || !batchReviewWindowReady} onClick={() => submitBatchReview('approved')} iconLeft={<Check size={15} />}>{batchReviewState.running && batchReviewState.action === 'approved' ? '批量提交中…' : '批量批准所选'}</Button>
            <Button variant="secondary" size="small" disabled={!batchSelectionCount || batchReviewState.running || !batchReviewWindowReady || !batchReviewReason.trim()} onClick={() => submitBatchReview('rejected')} iconLeft={<X size={15} />}>{batchReviewState.running && batchReviewState.action === 'rejected' ? '批量提交中…' : '批量拒绝所选'}</Button>
            <Button variant="tertiary" size="small" disabled={!batchSelectionCount || batchReviewState.running} onClick={resetBatchReviewSelection}>清除选择</Button>
          </div>
          {batchReviewState.error && <Callout variant="danger" title="批量审核未开始" description={batchReviewState.error} />}
          {batchReviewState.summary && <Callout variant={batchReviewState.summary.unknown || batchReviewState.summary.unauthorized ? 'warning' : 'info'} title="批量审核结果" description={formatBatchReviewSummary(batchReviewState.summary)} />}
          {batchReviewState.outcomes.length > 0 && <ul className="batch-review-outcomes" aria-label="批量审核逐条结果">{batchReviewState.outcomes.map((outcome) => <li key={outcome.sampleId}><code>{outcome.sampleId}</code><span>{formatBatchReviewOutcome(outcome)}</span>{outcome.result === 'completed' && outcome.reason && <span className="secondary-text">拒绝原因：{outcome.reason}</span>}{outcome.message && <span className="secondary-text">{outcome.message}</span>}</li>)}</ul>}
        </section>}
        <div className="review-queue-list" role="group" aria-label="待审核样本">
          {sampleState.loading && <div className="empty-state">正在读取样本…</div>}
          {!sampleState.loading && !sampleState.error && visibleReviewSamples.map((sample, sampleIndex) => {
            const bestScoreLabel = formatBestCompletionReward(sample.completions)
            const selectable = Boolean(sample.sample_id)
            const batchEligible = capabilities.sampleReview && isBatchReviewEligible(sample, reviewTokens)
            const batchChecked = batchEligible && batchReviewSelection.has(sample.sample_id)
            const batchSelectable = batchEligible && batchReviewWindowReady && !batchReviewState.running && (batchChecked || !batchAtLimit)
            return <div className="review-queue-row" key={sample.sample_id || `sample-${sampleIndex}`}>
              {capabilities.sampleReview && <label className="review-batch-checkbox" title={batchSelectable ? '选择此样本进行批量审核' : '只有成功加载的当前窗口中的待审核样本可批量审核'}>
                <input
                  type="checkbox"
                  checked={batchChecked}
                  disabled={!batchSelectable}
                  aria-label={`选择样本 ${sample.sample_id || sampleIndex + 1} 进行批量审核`}
                  onChange={() => {
                    if (!batchReviewWindowAcceptsInput() || batchReviewRun.current) return
                    setBatchReviewSelection((current) => toggleBatchReviewSelection(current, sample.sample_id, reviewTokens[sample.sample_id]))
                  }}
                />
              </label>}
              <button type="button" disabled={!selectable} title={selectable ? undefined : '样本缺少有效标识，只能查看列表信息'} aria-pressed={selectedSampleId === sample.sample_id} className={`review-queue-item${selectedSampleId === sample.sample_id ? ' is-selected' : ''}`} onClick={() => { if (!selectable) return; setSelectedSampleId(sample.sample_id); setScoreError(''); setReviewError('') }}>
                <span className="review-queue-item-header"><span className="review-queue-question">{sample.question}</span><span className="review-queue-status"><StatusTag status={sample.status} /></span></span>
                <span className="review-queue-meta">{sample.evidence?.length ?? 0} 条证据 · {sample.completions?.length ?? 0} 个候选 · {bestScoreLabel}</span>
              </button>
            </div>
          })}
          {!sampleState.loading && !sampleState.error && !visibleReviewSamples.length && <div className="empty-state">当前没有匹配的样本。</div>}
        </div>
        <div className="table-footer">
          <span>{pageRangeLabel({ offset: 0, itemCount: reviewSamples.length, total: samplePage.total })}</span>
          {samplePage.nextOffset !== null && <Button variant="secondary" size="small" onClick={() => loadSamplePage({ append: true })} disabled={sampleState.loading || batchReviewState.running}>{batchReviewState.running ? '批量审核中…' : sampleState.loading ? '读取中…' : '加载更多样本'}</Button>}
        </div>
      </section>
      {selectedSampleId && <section className="panel review-detail-panel">
        <div className="panel-heading"><div><h2>样本审核详情</h2><p>{selectedDetailReady ? selectedSample.sample_id : selectedSampleId}</p></div>{selectedDetailReady && <StatusTag status={selectedSample.status} />}</div>
        {sampleDetailState.loading && <div className="loading-state">正在读取样本详情…</div>}
        {sampleDetailState.error && <div className="detail-error-row"><Callout variant="danger" title="样本详情不可用" description={sampleDetailState.error} /><Button variant="secondary" size="small" onClick={() => setSampleDetailReload((current) => current + 1)}>重试读取</Button></div>}
        {selectedDetailReady && <div className="review-detail-grid">
          <div className="review-content">
            <div className="detail-block"><h3>问题</h3><p>{selectedSample.question}</p></div>
            <div className="detail-block"><h3>场景上下文</h3><pre>{selectedSample.scenario_context || '样本未返回场景上下文'}</pre></div>
            {selectedSample.think && !thinkDisabled && <div className="detail-block"><h3>模板生成的 think</h3><pre>{selectedSample.think}</pre></div>}
            <div className="detail-block"><h3>答案</h3><pre>{selectedSample.answer || '尚无最终答案'}</pre></div>
            <div className="detail-block review-stage-evidence">
              <h3>阶段输入证据</h3>
              {stageEvidence?.status === 'unrecorded' && <p className="muted-copy">{STAGE_EVIDENCE_UNRECORDED}</p>}
              {stageEvidence?.status === 'unavailable' && <Callout variant="warning" title="阶段输入证据不可用" description={STAGE_EVIDENCE_UNAVAILABLE} />}
              {stageEvidence?.status === 'recorded' && <>
                {stageEvidence.note && <p className="review-stage-evidence-note">{stageEvidence.note}</p>}
                {stageEvidence.stages.map((stage) => <section className="review-stage-section" key={stage.stage} aria-label={`${stage.title}输入证据`}>
                  <div className="review-stage-heading"><h4>{stage.title}</h4></div>
                  {stage.versionLine && <div className="provenance-line">{stage.versionLine}</div>}
                  {stage.goalLine && <div className="provenance-line">{stage.goalLine}</div>}
                  {stage.sources.map((source) => <article className="evidence-item review-stage-source" data-stage={stage.stage} data-source-key={source.key} key={`${stage.stage}:${source.key}`}>
                    <div><Tag size="sm" variant="neutral" text={source.ref.kind} /><GraphEvidenceSourceMeta title={source.ref.source_title || source.ref.document_id || source.ref.source_id} pageStart={source.ref.page_start} pageEnd={source.ref.page_end} locators={source.ref.source_locators} /></div>
                    {source.ref.field_path && <p className="review-evidence-field-path">场景字段：{source.ref.field_path}</p>}
                    {source.ref.excerpt && <p className="review-evidence-excerpt">摘录：{source.ref.excerpt}</p>}
                  </article>)}
                </section>)}
              </>}
            </div>
            <div className="detail-block"><h3>来源证据</h3>{selectedSample.evidence?.length ? selectedSample.evidence.map((ref, index) => <article className="evidence-item" key={`${ref.source_id}-${index}`}><div><Tag size="sm" variant="neutral" text={ref.kind} /><GraphEvidenceSourceMeta title={ref.source_title || ref.document_id || ref.source_id} pageStart={ref.page_start} pageEnd={ref.page_end} locators={ref.source_locators} /></div>{ref.field_path && <p className="review-evidence-field-path">场景字段：{ref.field_path}</p>}<p className="review-evidence-excerpt">{ref.excerpt ? `摘录：${ref.excerpt}` : ref.field_path ? '未记录摘录文本' : '无摘录文本'}</p>{(ref.authorization_note || ref.usage_note) && <div className="source-declaration-line">{ref.authorization_note ? `授权说明：${ref.authorization_note}` : ''}{ref.authorization_note && ref.usage_note ? ' · ' : ''}{ref.usage_note ? `用途说明：${ref.usage_note}` : ''}</div>}</article>) : <p className="muted-copy">未返回来源证据。</p>}</div>
            <div className="detail-block"><h3>生成来源</h3><pre>{JSON.stringify(selectedSample.provenance, null, 2)}</pre><div className="provenance-line">场景 {selectedSample.scenario_id} v{selectedSample.scenario_version}</div></div>
            {selectedSample.metadata?.preference_reason && <div className="detail-block preference-summary">
              <h3>偏好选择理由</h3>
              <p>{selectedSample.metadata.preference_reason}</p>
              <div className="provenance-line">chosen {selectedSample.metadata.chosen_completion_id || '未记录'} · rejected {selectedSample.metadata.rejected_completion_id || '未记录'}{selectedSample.metadata.preference_reviewer ? ` · 选择人 ${selectedSample.metadata.preference_reviewer}` : ''}</div>
            </div>}
          </div>
          <div className="review-actions">
            {!capabilities.teacherScoring && !capabilities.sampleReview && <Callout variant="info" title="只读模式" description="当前账号可查看样本与证据，不能评分或审核。" />}
            {capabilities.teacherScoring && <section className="review-subpanel"><div className="panel-heading"><div><h3>教师奖励模型评分</h3><p>至少提交两个候选答案，评分结果记录模型版本。</p></div></div>
              <form className="form-grid" key={selectedSample.sample_id} onSubmit={scoreSelectedSample}>
                <Field label="评分标准版本"><Input name="rubric_version" defaultValue={selectedSample.rubric?.version ?? 'rubric.v1'} required maxLength={100} /></Field>
                <details className="advanced-fields"><summary>高级评分标准</summary><div className="form-grid">
                  <Field label="维度名称与说明 JSON"><TextArea name="dimensions" rows={4} defaultValue={JSON.stringify(selectedSample.rubric?.dimensions ?? { evidence: '是否准确使用给定图谱证据', format: '是否符合指定表达格式', scope: '是否遵守场景和证据范围' }, null, 2)} required /></Field>
                  <Field label="维度权重 JSON，可留空使用等权"><TextArea name="weights" rows={3} defaultValue={JSON.stringify(selectedSample.rubric?.weights ?? {}, null, 2)} /></Field>
                </div></details>
                <Field label="最低通过分，可选（0–1）"><Input name="minimum_score" type="number" min="0" max="1" step="0.01" defaultValue={selectedSample.rubric?.minimum_score ?? ''} /></Field>
                {candidateInputs.map((candidate, index) => <div className="candidate-form" key={`${selectedSample.sample_id}-${index}`}><div className="candidate-heading"><strong>候选 {index + 1}</strong>{candidateInputs.length > 2 && <IconButton icon={<X size={15} />} aria-label={`移除候选 ${index + 1}`} title="移除候选" variant="tertiary" type="button" onClick={() => setCandidateInputs((current) => current.filter((_, candidateIndex) => candidateIndex !== index))} />}</div><Field label="候选 ID"><Input value={candidate.completion_id} onChange={(event) => updateCandidate(index, 'completion_id', event.target.value)} required /></Field><Field label="答案"><TextArea value={candidate.answer} rows={4} onChange={(event) => updateCandidate(index, 'answer', event.target.value)} required maxLength={50000} /></Field><Field label="think，可留空"><TextArea value={candidate.think} rows={2} onChange={(event) => updateCandidate(index, 'think', event.target.value)} maxLength={50000} /></Field></div>)}
                <Button variant="secondary" type="button" disabled={candidateInputs.length >= 20} onClick={() => setCandidateInputs((current) => [...current, { completion_id: nextCandidateCompletionId(current), answer: '', think: '' }])}><Plus size={14} /> 添加候选</Button>
                {scoreError && <Callout variant="danger" title="评分失败" description={scoreError} />}
                <Button variant="primary" type="submit" disabled={scoreSaving || ['approved', 'rejected'].includes(selectedSample.status)}>{scoreSaving ? '正在评分…' : '确认发送至教师模型评分'}</Button>
              </form>
              {scoreList}
            </section>}
            {!capabilities.teacherScoring && <section className="review-subpanel"><div className="panel-heading"><div><h3>教师奖励模型评分</h3><p>当前账号仅可查看评分结果。</p></div></div>{scoreList || <p className="muted-copy">尚无教师评分。</p>}</section>}
            {capabilities.sampleReview ? <section className="review-subpanel"><div className="panel-heading"><div><h3>人工审核</h3><p>只允许人工明确更新样本状态。</p></div></div>
              {candidateOptions.length >= 2 ? <div className="form-two-col"><DropdownField label="DPO chosen 候选" value={preferenceSelection.chosen || '__none__'} onValueChange={(value) => setPreferenceSelection((current) => ({ ...current, chosen: value === '__none__' ? '' : value }))} options={[{ value: '__none__', label: '不设置偏好对' }, ...candidateOptions.map((item) => ({ value: item.completion_id, label: item.completion_id }))]} /><DropdownField label="DPO rejected 候选" value={preferenceSelection.rejected || '__none__'} onValueChange={(value) => setPreferenceSelection((current) => ({ ...current, rejected: value === '__none__' ? '' : value }))} options={[{ value: '__none__', label: '不设置偏好对' }, ...candidateOptions.map((item) => ({ value: item.completion_id, label: item.completion_id }))]} /></div> : <p className="secondary-text">至少需要两个已评分候选才能设置 DPO 偏好对。</p>}
              <Field label="审核原因（拒绝或设置 DPO 偏好对时必填）"><TextArea value={reviewReason} onChange={(event) => setReviewReason(event.target.value)} rows={3} maxLength={2000} placeholder="拒绝或设置 DPO 偏好对时保存；普通批准不记录原因" /></Field>
              {preferenceProblem && <p className="error-note">{preferenceProblem}</p>}
              {selectedSample.review_reason && <div className="secondary-text">{selectedSample.status === 'rejected' ? '拒绝原因' : '上次拒绝原因'}：{selectedSample.review_reason}</div>}
              {reviewError && <Callout variant="danger" title="审核状态未更新" description={reviewError} />}
              <div className="review-button-row"><Button variant="primary" disabled={reviewSaving || selectedSample.status === 'approved' || Boolean(preferenceProblem)} onClick={() => submitSampleReview('approved')} iconLeft={<Check size={15} />}>{reviewSaving ? '保存中…' : '批准样本'}</Button><Button variant="secondary" disabled={reviewSaving || selectedSample.status === 'rejected' || !reviewReason.trim()} onClick={() => submitSampleReview('rejected')} iconLeft={<X size={15} />}>拒绝样本</Button></div>
            </section> : capabilities.teacherScoring && <p className="secondary-text">当前账号仅可进行教师评分，不能审核样本。</p>}
          </div>
        </div>}
      </section>}
      </div>
    </>
  }

  function renderExports() {
    const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
    const canExport = capabilities.exportPreview
    const canDownloadExports = capabilities.exportDownload
    const canRevokeExports = capabilities.exportRevoke
    const request = currentDatasetExportRequest()
    const filterOptions = deriveExportFilterOptions(samples, documents, identity?.graph_scopes)
    const approvedSamples = filterApprovedExportSamples(samples, request, documents)
    const approvedCount = approvedSamples.length
    const currentExportPreview = selectCurrentExportPreview(exportPreview, request)
    const currentMatchingCount = Number.isInteger(currentExportPreview?.matching_approved_sample_count)
      ? currentExportPreview.matching_approved_sample_count
      : null
    const displayedMatchingCount = currentMatchingCount ?? approvedCount
    const currentExportAvailability = resolveDatasetExportAvailability(currentExportPreview)
    const exportPreviewWarnings = formatExportPreviewWarnings(
      currentExportPreview?.warnings,
      currentExportPreview?.warning_codes ?? currentExportPreview?.warning_reason_codes,
    )
    const previewSampleIssues = currentExportPreview?.sample_issues
    const exportPreviewSampleIssues = Array.isArray(previewSampleIssues)
      ? previewSampleIssues.map(formatExportSampleIssue)
      : []
    return <>
      <PageHeader eyebrow="数据集" title="数据集导出" action={<><Button variant="tertiary" size="small" iconLeft={<FileText size={15} />} onClick={() => navigate('help')}>格式说明</Button><Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={reloadSamples}>刷新样本</Button></>} />
      <section className="panel">
        <div className="panel-heading"><div><h2>导出筛选</h2><p>服务端仅导出已批准且通过来源证据校验的样本</p></div>{!currentExportPreview && <Tag size="sm" variant={approvedCount ? 'success' : 'neutral'} text={`${approvedCount} 条已批准（估算）`} />}</div>
        {sampleState.error && <Callout variant="danger" title="样本清单读取失败" description={sampleState.error} />}
        {documentState.error && <Callout variant="danger" title="语料或图谱选项读取失败" description={documentState.error} />}
        {!canExport && <Callout variant="info" title="只读导出历史" description="当前账号仅可查看导出记录，不能运行预检或下载数据集。" />}
        {canExport && <form className="form-grid" onSubmit={exportDataset}>
          <div className="form-two-col">
            <DropdownField label="数据格式" value={exportFormat} onValueChange={(value) => changeExportFilter(setExportFormat, value)} options={[{ value: 'alpaca', label: 'Alpaca SFT（JSONL）' }, { value: 'sharegpt', label: 'ShareGPT SFT（JSONL）' }, { value: 'grpo', label: 'GRPO（Parquet）' }, { value: 'dpo', label: 'DPO（JSONL）' }, { value: 'llamafactory_sft', label: 'LLaMA-Factory SFT（ZIP）' }, { value: 'llamafactory_dpo', label: 'LLaMA-Factory DPO（ZIP）' }]} />
            <DropdownField label="任务范围" value={exportTaskId || '__all__'} onValueChange={(value) => changeExportFilter(setExportTaskId, value === '__all__' ? '' : value)} options={[{ value: '__all__', label: '全部任务' }, ...filterOptions.tasks.map((taskId) => ({ value: taskId, label: taskId }))]} />
          </div>
          <div className="form-two-col">
            <DropdownField label="场景 / 快照版本" value={exportScenarioSnapshotKey || '__all__'} onValueChange={(value) => changeExportFilter(setExportScenarioSnapshotKey, value === '__all__' ? '' : value)} options={[{ value: '__all__', label: '全部场景快照' }, ...filterOptions.scenarioSnapshots]} />
            <MultiSelectField label="覆盖单元" values={exportCoverageUnits} onValuesChange={(values) => changeExportFilter(setExportCoverageUnits, values)} options={filterOptions.coverageUnits} />
          </div>
          <div className="form-two-col">
            <MultiSelectField label="样本 ID（可选定范围）" values={exportSampleIds} onValuesChange={(values) => changeExportFilter(setExportSampleIds, values)} options={filterOptions.sampleIds} />
            <MultiSelectField label="语料库" values={exportCorpusIds} onValuesChange={(values) => changeExportFilter(setExportCorpusIds, values)} options={filterOptions.corpusIds} />
          </div>
          <div className="form-two-col">
            <MultiSelectField label="图谱范围" values={exportGraphScopes} onValuesChange={(values) => changeExportFilter(setExportGraphScopes, values)} options={filterOptions.graphScopes ?? []} />
            <div className="checkbox-field">
              <span className="field-label">think 导出策略</span>
              <label className="checkbox-row"><input type="checkbox" checked={includeThink} onChange={(event) => changeExportFilter(setIncludeThink, event.target.checked)} />{includeThink ? '在支持的格式中包含 think 字段（取消勾选将跳过 think 步骤）' : '跳过 think 步骤：不导出 think 字段（仅影响支持的格式）'}</label>
            </div>
          </div>
          {exportFormat === 'grpo' && <Callout variant="info" title="Parquet 依赖" description="服务端需安装 Parquet 可选依赖。" />}
          {['dpo', 'llamafactory_dpo'].includes(exportFormat) && <Callout variant="info" title="偏好对要求" description="导出样本需包含有效的人类偏好对。" />}
          {['llamafactory_sft', 'llamafactory_dpo'].includes(exportFormat) && <Callout variant="info" title="LLaMA-Factory ZIP 包" description="ZIP 包含 data.jsonl（每行一条 JSON 记录）与 dataset_info.json（官方列映射）；metadata_json 仅用于追溯，不映射到训练字段；只包含当前筛选的已批准样本。" />}
          <div className="export-summary"><strong>{displayedMatchingCount}</strong><span>{currentExportPreview ? `条样本匹配预检。${currentExportPreview.eligible_sample_count} 条通过，${currentExportPreview.invalid_sample_count} 条未通过，schema ${currentExportPreview.schema_version}。${Number.isInteger(currentExportPreview.estimated_artifact_bytes) ? `预计产物 ${formatDocumentFileSize(currentExportPreview.estimated_artifact_bytes)}${currentExportPreview.artifact_estimate_exceeds_limit ? (currentExportPreview.artifact_estimate_kind === 'container_approximation' ? '（估算可能超限，实际产物以导出时重新测量为准）' : '（已达上限）') : ''}，产物上限 ${formatDocumentFileSize(currentExportPreview.artifact_byte_limit)}，样本上限 ${currentExportPreview.sample_limit} 条。` : ''}` : '条本地已批准样本符合当前筛选（估算；图谱范围按样本元数据，语料按样本证据与修订依赖文档匹配）。运行预检后显示服务端结果。'}</span></div>
          {exportPreviewState.error && <Callout variant="danger" title="导出预检失败" description={exportPreviewState.error} />}
          {exportPreviewWarnings.map((warning, index) => <Callout key={`${index}-${warning}`} variant="warning" title="预检提醒" description={warning} />)}
          {exportPreviewSampleIssues.length > 0 && <section className="export-preview-issues"><div className="panel-heading"><div><h3>样本校验结果</h3><p>{currentExportPreview.sample_issues_truncated ? '仅显示前 100 条有问题的样本。' : '显示需要关注的样本。'}</p></div></div>{exportPreviewSampleIssues.map((issue, issueIndex) => <article key={issue.sample_id || issueIndex}><strong>{issue.sample_id}</strong>{issue.errors.map((error, errorIndex) => <p className="error-note" key={`error-${errorIndex}`}>{error}</p>)}{issue.warnings.map((warning, warningIndex) => <p className="secondary-text" key={`warning-${warningIndex}`}>{warning}</p>)}</article>)}</section>}
          {sampleState.loading && <div className="loading-state">正在统计实际样本…</div>}
          {exportState.error && <Callout variant="danger" title="导出失败" description={exportState.error} />}
          {exportState.fileName && <Callout variant="success" title="文件已下载" description={`${exportState.fileName} · schema ${exportState.schemaVersion || '服务端未返回版本号'}`} />}
          {currentExportPreview && !currentExportAvailability.canDownload && <Callout variant="warning" title={currentExportAvailability.title} description={currentExportAvailability.description} />}
          <div className="form-submit-row"><span>服务端将在下载前再次验证来源和 schema。</span><div className="review-button-row"><Button variant="secondary" type="button" iconLeft={<ShieldCheck size={15} />} disabled={exportPreviewState.loading || sampleState.loading} onClick={previewDatasetExport}>{exportPreviewState.loading ? '预检中…' : '运行预检'}</Button><Button variant="primary" type="submit" disabled={exportState.loading || exportPreviewState.loading || sampleState.loading || !currentExportAvailability.canDownload} iconLeft={<PackageOpen size={15} />}>{exportState.loading ? '正在导出…' : '确认并下载'}</Button></div></div>
        </form>}
      </section>
      <section className="panel page-panel">
        <div className="panel-heading"><div><h2>导出历史</h2><p>已保存的清单及可用下载</p></div><Button variant="secondary" size="small" iconLeft={<RefreshCw size={14} />} onClick={() => reloadExportHistory()} disabled={exportHistoryState.loading}>刷新</Button></div>
        {exportHistoryState.error && <Callout variant="danger" title="导出记录操作失败" description={exportHistoryState.error} />}
        {exportHistoryState.refreshError && <Callout variant="danger" title="导出历史刷新失败" description={exportHistoryState.refreshError} />}
        <DataTable headers={['导出 ID', '格式 / Schema', '样本', '创建时间', '有效期', '文件 SHA-256', '操作']}>
          {exportHistoryState.loading && exportHistory.length === 0 && <EmptyRow colSpan={7}>正在读取导出清单…</EmptyRow>}
          {!exportHistoryState.loading && !exportHistoryState.error && !exportHistoryState.refreshError && exportHistory.length === 0 && <EmptyRow colSpan={7}>当前授权范围内没有导出记录。</EmptyRow>}
          {exportHistory.map((manifest) => {
            const expired = new Date(manifest.expires_at).getTime() <= Date.now()
            const revoked = Boolean(manifest.revoked_at)
            const available = !expired && !revoked
            const busy = exportHistoryState.actionId === manifest.export_id
            return <TableRow key={manifest.export_id}>
              <TableCell><strong>{manifest.export_id}</strong><div className="secondary-text">{manifest.actor}</div></TableCell>
              <TableCell>{manifest.format}<div className="secondary-text">{manifest.schema_version}</div></TableCell>
              <TableCell>{manifest.sample_count}</TableCell>
              <TableCell>{formatDisplayDateTime(manifest.created_at)}</TableCell>
              <TableCell><Tag size="sm" variant={available ? 'success' : 'neutral'} text={revoked ? '已撤销' : expired ? '已过期' : formatDisplayDateTime(manifest.expires_at)} /></TableCell>
              <TableCell><span className="export-file-hash">{manifest.file_sha256}</span></TableCell>
              <TableCell><div className="export-history-actions">
                <IconButton icon={<FileText size={14} />} aria-label="查看导出清单" title="查看导出清单" variant="tertiary" onClick={() => setSelectedExportManifest(manifest)} />
                {canDownloadExports && <IconButton icon={<Download size={14} />} aria-label="下载此导出" title={available ? '下载此导出' : '此导出已过期或撤销'} variant="tertiary" disabled={!available || busy} onClick={() => downloadExportRecord(manifest)} />}
                {canRevokeExports && available && <IconButton icon={<Ban size={14} />} aria-label="撤销此导出" title="撤销此导出" variant="tertiary" disabled={busy} onClick={() => openExportRevoke(manifest)} />}
              </div></TableCell>
            </TableRow>
          })}
        </DataTable>
        <div className="table-footer">
          <span>{pageRangeLabel({ offset: exportHistoryPage.offset, itemCount: exportHistory.length })}{exportHistoryPage.hasMore ? ' · 还有更早的导出记录' : ''}</span>
          <div className="page-navigation">
            <Button variant="secondary" size="small" disabled={exportHistoryPage.offset === 0 || exportHistoryState.loading} onClick={() => reloadExportHistory({ offset: previousPageOffset({ offset: exportHistoryPage.offset, pageSize: EXPORT_HISTORY_PAGE_SIZE }) })}>上一页</Button>
            <Button variant="secondary" size="small" disabled={!exportHistoryPage.hasMore || exportHistoryState.loading} onClick={() => reloadExportHistory({ offset: exportHistoryPage.offset + EXPORT_HISTORY_PAGE_SIZE })}>下一页</Button>
          </div>
          <span>范围按当前身份权限过滤</span>
        </div>
      </section>
      {selectedExportManifest && <Modal title="导出清单" description={`${selectedExportManifest.format} · ${selectedExportManifest.sample_count} 条样本`} onClose={() => setSelectedExportManifest(null)} className="export-manifest-modal">
        <pre className="export-manifest-json">{JSON.stringify(selectedExportManifest, null, 2)}</pre>
      </Modal>}
      {exportRevokeTarget && <Modal title="撤销导出下载" description="撤销后后续下载会被拒绝，原始清单仍保留在审计记录中。" onClose={() => setExportRevokeTarget(null)} closeDisabled={exportRevokeSaving}>
        <form className="form-grid" onSubmit={revokeExportRecord}>
          <Field label="撤销原因"><TextArea value={exportRevokeReason} onChange={(event) => setExportRevokeReason(event.target.value)} rows={3} minLength={1} maxLength={500} required /></Field>
          {exportRevokeError && <Callout variant="danger" title="撤销失败" description={exportRevokeError} />}
          <div className="modal-actions"><Button variant="secondary" type="button" onClick={() => setExportRevokeTarget(null)} disabled={exportRevokeSaving}>取消</Button><Button variant="secondary" type="submit" iconLeft={<Ban size={14} />} disabled={!exportRevokeReason.trim() || exportRevokeSaving}>{exportRevokeSaving ? '正在撤销…' : '确认撤销'}</Button></div>
        </form>
      </Modal>}
    </>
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
          <Field label="当前密码"><Input name="current_password" type="password" autoComplete="current-password" required /></Field>
          <Field label="新密码"><Input name="new_password" type="password" autoComplete="new-password" minLength={12} maxLength={1024} required /></Field>
          <Field label="确认新密码"><Input name="confirm_password" type="password" autoComplete="new-password" minLength={12} maxLength={1024} required /></Field>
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
      </section>
      {userDialog && <Modal title={userDialog.user_id ? `编辑用户 · ${userDialog.username}` : '创建用户'} onClose={() => setUserDialog(null)} closeDisabled={userSaving}>
        <form className="form-grid" onSubmit={saveUser}>
          <Field label="用户名"><Input name="username" defaultValue={userDialog.username} required minLength={3} maxLength={64} readOnly={Boolean(userDialog.user_id)} /></Field>
          <Field label={userDialog.user_id ? '重设密码（可留空）' : '初始密码'}><Input name="password" type="password" autoComplete="new-password" minLength={12} required={!userDialog.user_id} /></Field>
          <fieldset className="role-field"><legend>角色</legend><div className="user-role-grid">{USER_ROLES.map(([value, label]) => <label className="checkbox-row" key={value}><input type="checkbox" name="roles" value={value} defaultChecked={normalizeRoleList(userDialog.roles).includes(value)} />{label}</label>)}</div></fieldset>
          <Field label="语料范围 ID"><Input name="corpus_ids" defaultValue={userDialog.corpus_ids?.join(', ') ?? ''} placeholder="多个 ID 用逗号分隔" /></Field>
          <Field label="图谱范围 ID"><Input name="graph_scopes" defaultValue={userDialog.graph_scopes?.join(', ') ?? ''} placeholder="多个 ID 用逗号分隔" /></Field>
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
            <div><dt>SFT · Alpaca</dt><dd>JSONL，使用 instruction、input 和 output 字段；是否包含 think 由导出选项决定。</dd></div>
            <div><dt>SFT · ShareGPT</dt><dd>JSONL，使用单轮 conversations 消息数组，think 遵循导出选项。</dd></div>
            <div><dt>GRPO</dt><dd>Parquet，保存问题、候选回答、评分标准、教师评分及来源版本信息。</dd></div>
            <div><dt>DPO</dt><dd>JSONL，使用 prompt、chosen 和 rejected 字段，偏好答案来自同一问题及场景版本。</dd></div>
            <div><dt>LLaMA-Factory SFT</dt><dd>当前版本 llamafactory.sft.zip.v2。ZIP，包含 data.jsonl（每行一条 JSON 记录）和 dataset_info.json；映射 instruction/input/output 为 prompt/query/response，metadata_json 仅用于追溯，不映射到训练字段，think 遵循导出选项。</dd></div>
            <div><dt>LLaMA-Factory DPO</dt><dd>当前版本 llamafactory.dpo.zip.v2。ZIP，包含 data.jsonl（每行一条 JSON 记录）和 dataset_info.json；使用 ranking: true 与 prompt/chosen/rejected/system 列映射，metadata_json 仅用于追溯，不映射到训练字段。</dd></div>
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
          <ul><li>系统管理员在系统设置中创建用户并分配角色。非管理员账户必须配置语料范围和图谱范围。</li></ul>
        </section>
        <section className="manual-section">
          <h2>边界与限制</h2>
          <ul>
            <li>图谱、来源、样本和导出均按账户范围隔离，并保留来源页码及版本记录。</li>
            <li>场景、态势和兵力字段按版本管理，并固定在任务快照中。</li>
            <li>覆盖报告受证据、配置目标和任务预算约束，不能据此宣称穷尽整个图谱。</li>
            <li>当前支持单轮生成。多轮对话生成和数据集整体质量评测列入后续计划。</li>
          </ul>
        </section>
      </div>
    </>
  }

  const pageBody = {
    overview: renderOverview,
    scenarios: renderScenarios,
    documents: renderDocuments,
    generation: renderGeneration,
    review: renderReview,
    exports: renderExports,
    account: renderAccount,
    help: renderHelp,
    settings: renderSettings,
  }
  const renderCurrentPage = () => (pageBody[page] ?? renderOverview)()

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
          <form className="form-grid" onSubmit={login}><Field label="用户名"><Input ref={loginUsernameInput} name="username" autoComplete="username" autoFocus required /></Field><Field label="密码"><Input name="password" type="password" autoComplete="current-password" required /></Field>{loginError && <Callout variant="danger" title="登录失败" description={loginError} />}<div className="modal-actions">{tokenPresent && <Button variant="secondary" type="button" onClick={() => setLoginOpen(false)}>取消</Button>}<Button variant="primary" type="submit" disabled={loginSaving}>{loginSaving ? '登录中…' : '登录'}</Button></div></form>
        </Modal>}
      </div>
    )
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#overview" onClick={(event) => { event.preventDefault(); navigate('overview') }}><span className="brand-mark">G</span><span><strong>Graphiti</strong><small>数据工作台</small></span></a>
        <WorkspaceIdentityMark />
        <div className="nav-label">工作区</div>
        <nav className="primary-nav" aria-label="主导航">{visibleNavigation.map(({ id, label, icon: Icon }) => <a href={`#${id}`} key={id} title={label} aria-label={label} aria-current={page === id ? 'page' : undefined} className={page === id ? 'nav-link active' : 'nav-link'} onClick={(event) => { event.preventDefault(); navigate(id) }}><Icon size={17} /><span>{label}</span></a>)}</nav>
        <div className="sidebar-bottom"><div className="user-row"><span className="user-avatar">{(typeof identity?.subject === 'string' && identity.subject.slice(0, 1)) || '访'}</span><div><strong>{(typeof identity?.subject === 'string' && identity.subject) || '未连接'}</strong><small>{normalizeRoleList(identity?.roles).join(' · ') || '未登录'}</small></div></div></div>
        <div className="toast-region"><WorkspaceToast toast={toast} onDismiss={dismissToast} /></div>
      </aside>
      <main className="main-area" tabIndex={-1}>
        <header className="topbar"><div className="breadcrumb">数据工作区 <span>/</span> {currentNav?.label ?? '系统设置'}</div><div className="topbar-actions"><TopbarSessionAction tokenPresent={tokenPresent} onLogout={logout} onLogin={() => setLoginOpen(true)} /><span className="topbar-date">{formatDisplayDate(new Date())}</span></div></header>
        <div className="page-content">
          <WorkspacePageErrorBoundary key={page} onHome={() => navigate('overview')}>
            <WorkspacePageContent renderPage={renderCurrentPage} />
          </WorkspacePageErrorBoundary>
        </div>
        <footer className="app-footer"><span>Graphiti Studio</span><a href="#help" onClick={(event) => { event.preventDefault(); navigate('help') }}>帮助手册</a></footer>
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
      <Field label="图谱范围"><Input value={graphScope} onChange={(event) => onGraphScopeChange?.(event.target.value)} required maxLength={200} /></Field>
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
            <Field label="实体类型 JSON 数组"><TextArea value={draft.entities} onChange={(event) => updateDraft('entities', event.target.value)} rows={11} spellCheck="false" placeholder={'[{"name":"Person","description":"...","properties":[{"name":"canonical_id","type":"string","description":"..."}],"identity_properties":["canonical_id"]}]'} readOnly={!canSubmit} /></Field>
            <Field label="关系类型 JSON 数组"><TextArea value={draft.edges} onChange={(event) => updateDraft('edges', event.target.value)} rows={11} spellCheck="false" placeholder={'[{"name":"AFFILIATED_WITH","description":"...","properties":[{"name":"role","type":"string","description":"..."}]}]'} readOnly={!canSubmit} /></Field>
          </div>
          <Field label="端点关系映射 JSON 数组"><TextArea value={draft.edgeTypeMap} onChange={(event) => updateDraft('edgeTypeMap', event.target.value)} rows={7} spellCheck="false" placeholder={'[{"source_type":"Person","target_type":"Organization","edge_types":["AFFILIATED_WITH"]}]'} readOnly={!canSubmit} /></Field>
          <Field label="抽取指令"><TextArea value={draft.instructions} onChange={(event) => updateDraft('instructions', event.target.value)} rows={4} maxLength={20000} readOnly={!canSubmit} /></Field>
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
        maxLength={200}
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
        maxLength={200}
        placeholder="必填，例如 team-knowledge"
        onChange={onGraphScopeIdChange}
        onInvalid={onScopeInvalid}
      />
    </Field>
  </div>
}

function Field({ id, label, children, error = '' }) {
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
  const controlProps = control && {
    id: inputId,
    ...(error ? {
      'aria-invalid': true,
      'aria-describedby': [control.props['aria-describedby'], errorId].filter(Boolean).join(' '),
    } : {}),
  }
  const renderedChildren = control
    ? items.map((child, index) => index === controlIndex ? React.cloneElement(child, controlProps) : child)
    : children
  return <FormControl className="field-control" hasError={Boolean(error)}>
    <Label htmlFor={inputId}>{label}</Label>
    {renderedChildren}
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
  const initial = parseScenarioEditorJson(initialJson, shape)
  const [value, setValue] = useState(() => initial.valid ? initial.value : shape === 'object' ? {} : [])
  const [raw, setRaw] = useState(initialJson)
  const [jsonError, setJsonError] = useState(initial.error)
  const [jsonRevision, setJsonRevision] = useState(0)

  function updateStructuredValue(nextValue) {
    setValue(nextValue)
    setRaw(JSON.stringify(nextValue, null, 2))
    setJsonError('')
  }

  function updateJson(event) {
    const nextRaw = event.target.value
    const result = parseScenarioEditorJson(nextRaw, shape)
    setRaw(nextRaw)
    setJsonError(result.error)
    if (result.valid) {
      setValue(result.value)
      setJsonRevision((revision) => revision + 1)
    }
  }

  return <fieldset className="scenario-editor-group">
    <legend>{label}</legend>
    <input type="hidden" name={name} value={raw} readOnly />
    {shape === 'object' && <ScenarioObjectFields key={jsonRevision} value={value} onChange={updateStructuredValue} label={label} />}
    {shape === 'forces' && <ScenarioArrayFields key={jsonRevision} value={value} onChange={updateStructuredValue} label={label} forceItems />}
    {shape === 'strings' && <ScenarioArrayFields key={jsonRevision} value={value} onChange={updateStructuredValue} label={label} stringItems />}
    <details className="advanced-fields scenario-json-advanced">
      <summary>高级 JSON 编辑</summary>
      <Field label={`${label} JSON`}><TextArea value={raw} onChange={updateJson} rows={5} spellCheck="false" aria-invalid={Boolean(jsonError)} /></Field>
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
      setPageImageState({ loading: false, error: error.message })
      onStateChangeRef.current?.({ loading: false, error: error.message })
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
  const chunkPreviewRequest = useRef(0)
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
    chunkPreviewRequest.current += 1
    setChunkPreview(null)
    setChunkPreviewContext(null)
    setChunkProfileState(preserveChunkProfileWrite)
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
  }, [document.document_id, document.chunking_strategy_version, document.chunk_min_characters, document.chunk_max_characters, document.chunk_overlap_characters])
  useEffect(() => {
    chunkPreviewRequest.current += 1
    setChunkPreview(null)
    setChunkPreviewContext(null)
    setChunkProfileState(preserveChunkProfileWrite)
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
    chunkPreviewRequest.current += 1
    setChunkProfile((current) => ({ ...current, [key]: value }))
    setChunkPreview(null)
    setChunkPreviewContext(null)
    setChunkProfileState({ loading: false, operation: '', error: '' })
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
  }

  function refreshChunkDocument() {
    chunkPreviewRequest.current += 1
    setChunkPreview(null)
    setChunkPreviewContext(null)
    setChunkProfileState(preserveChunkProfileWrite)
    setChunkPage(0)
    setChunkOnlyAnomalies(false)
    onRefresh()
  }

  async function previewChunkProfile() {
    const requestProfile = parseChunkProfileForm(chunkProfile)
    if (!canWrite || !requestProfile || ingestionLocked || chunkProfileState.loading) return
    const requestId = chunkPreviewRequest.current + 1
    const sourceSnapshot = documentSourceSnapshot
    const profileSnapshot = chunkDocumentProfileSnapshot
    const requestSnapshot = chunkProfileRequestKey(requestProfile)
    chunkPreviewRequest.current = requestId
    setChunkProfileState({ loading: true, operation: 'preview', error: '' })
    try {
      const preview = await documentsApi.previewChunkProfile(document.document_id, requestProfile)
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
      setChunkProfileState({ loading: false, operation: '', error: error.message })
    }
  }

  async function applyChunkProfile() {
    const payload = chunkApplyPayload
    if (!canWrite || !payload || ingestionLocked || chunkProfileState.loading) return
    const requestId = chunkPreviewRequest.current + 1
    const sourceSnapshot = documentSourceSnapshot
    const requestSnapshot = chunkProfileRequestKey(chunkProfile)
    chunkPreviewRequest.current = requestId
    setChunkProfileState({ loading: true, operation: 'apply', error: '' })
    try {
      await documentsApi.applyChunkProfile(document.document_id, payload)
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
      }
      await onRefresh()
      setChunkProfileState((current) => current.operation === 'apply'
        ? { loading: false, operation: '', error: '' }
        : current)
    } catch (error) {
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
        setChunkProfileState({ loading: false, operation: '', error: error.message })
      } else {
        setChunkProfileState((current) => current.operation === 'apply'
          ? { loading: false, operation: '', error: error.message }
          : current)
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
    if (!canEnrich || !selectedPageNumbers.length || enrichmentSubmitting) return
    const available = new Set(eligiblePages.map((page) => page.page_number))
    const pageNumbers = selectedPageNumbers.filter((pageNumber) => available.has(pageNumber))
    if (!pageNumbers.length) {
      setSelectedPageNumbers([])
      setEnrichmentError('所选页面已完成识别，或已由其他任务处理。请刷新后重新选择。')
      return
    }
    setEnrichmentSubmitting(true)
    setEnrichmentError('')
    try {
      const accepted = await onEnrichPages(document.document_id, pageNumbers)
      if (accepted) setSelectedPageNumbers([])
    } catch (error) {
      setEnrichmentError(error.message)
    } finally {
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
        <div><strong>缺失页码</strong><span>{missingPages.length ? missingPages.join('、') : '无'}</span></div>
        <div><strong>重复文本页</strong><span>{duplicateTextPages.length ? duplicateTextPages.join('、') : '无'}</span></div>
        <div><strong>文本为空</strong><span>{emptyTextPages.length ? emptyTextPages.join('、') : '无'}</span></div>
        <div><strong>未完成视觉识别</strong><span>{unresolvedVisualPages.length ? unresolvedVisualPages.join('、') : '无'}</span></div>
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
        </div>
      </div>
      {!canWrite && <p className="chunk-profile-state">当前账号仅可查看文档分块。</p>}
      {ingestionLocked && <p className="chunk-profile-state">图谱摄取已开始，分块配置已锁定。</p>}
      {!chunkProfileValid && <p className="chunk-profile-error">请选择受支持的分块策略，并检查字符数范围；最小长度加重叠长度须小于最大长度。</p>}
      {chunkProfileState.error && <Callout variant="danger" title="分块配置未完成" description={chunkProfileState.error} />}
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
