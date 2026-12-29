import React, { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { Label } from '@openuidev/react-ui/Label'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import { graphApi } from './api.js'
import { formatDisplayDateTime } from './date-format.js'
import { shortGraphId } from './graph-neighborhood-model.js'
import { formatUserFacingError } from './user-facing-errors.js'
import './GraphEndpointCorrection.css'

export const GRAPH_CORRECTION_ADMIN_ROLES = ['data_admin', 'system_admin']
export const CORRECTION_REASON_MAX_LENGTH = 2_000

const CORRECTION_ACTIONS = ['split', 'merge', 'restore']
const CORRECTION_ENDPOINTS = ['source', 'target']
const SHA256_PATTERN = /^[0-9a-f]{64}$/

function textValue(value) {
  return typeof value === 'string' ? value : ''
}

function isNonEmptyString(value) {
  return typeof value === 'string' && value.trim().length > 0
}

export function canCorrectGraphEndpoints(roles = []) {
  const safeRoles = Array.isArray(roles) ? roles : []
  return GRAPH_CORRECTION_ADMIN_ROLES.some((role) => safeRoles.includes(role))
}

export function shortCorrectionUuid(value, length = 8) {
  return shortGraphId(value, length)
}

export function relationCorrectionState(relation = {}) {
  const revision = Number.isInteger(relation?.correction_revision) && relation.correction_revision >= 0
    ? relation.correction_revision
    : 0
  return {
    revision,
    stale: relation?.correction_stale === true,
  }
}

export function describeRelationCorrection(relation = {}) {
  const { revision, stale } = relationCorrectionState(relation)
  if (stale) return { revision, stale, label: '修订已过期', variant: 'warning' }
  if (revision > 0) return { revision, stale, label: `已修订 v${revision}`, variant: 'info' }
  return { revision, stale, label: '原始识别', variant: 'neutral' }
}

export function isRelationCorrectionStale(relation = {}) {
  return relationCorrectionState(relation).stale
}

export function correctionChangedEndpoints(history = []) {
  const latest = Array.isArray(history) ? history[0] : null
  if (!isValidHistoryEntry(latest)) return []
  return CORRECTION_ENDPOINTS.filter(
    (role) => latest[`original_${role}_node_uuid`] !== latest[`${role}_node_uuid`],
  )
}

export function relationRawEvidenceSha256(relation = {}) {
  const raw = textValue(relation?.raw_evidence_sha256).trim()
  if (SHA256_PATTERN.test(raw)) return raw
  if (relationCorrectionState(relation).revision === 0) {
    const fallback = textValue(relation?.evidence_sha256).trim()
    if (SHA256_PATTERN.test(fallback)) return fallback
  }
  return ''
}

export function CorrectionStatusTag({ relation = {}, showOriginal = false }) {
  const status = describeRelationCorrection(relation)
  if (!showOriginal && status.revision === 0 && !status.stale) return null
  return <Tag size="sm" variant={status.variant} text={status.label} />
}

export function correctionContextKey({
  sessionKey = '',
  graphScope = '',
  relationUuid = '',
  searchKey = '',
  revision = 0,
  stale = false,
} = {}) {
  return JSON.stringify([
    textValue(sessionKey).trim(),
    textValue(graphScope).trim(),
    textValue(relationUuid).trim(),
    String(searchKey ?? ''),
    Number.isInteger(revision) && revision >= 0 ? revision : 0,
    Boolean(stale),
  ])
}

export function correctionExpansionPlan({
  expanded = false,
  allowed = false,
  status = 'idle',
  loadedContextKey = '',
  contextKey = '',
} = {}) {
  if (!allowed) return { expanded: false, load: false }
  if (expanded) return { expanded: false, load: false }
  const loadedCurrent = Boolean(contextKey) && loadedContextKey === contextKey
  return {
    expanded: true,
    load: !(loadedCurrent && (status === 'loading' || status === 'ready')),
  }
}

export function isCurrentCorrectionRequest({
  requestId,
  activeRequestId,
  contextKey,
  activeContextKey,
  sessionKey,
  activeSessionKey,
  allowed,
} = {}) {
  return Boolean(allowed)
    && requestId === activeRequestId
    && Boolean(contextKey)
    && contextKey === activeContextKey
    && sessionKey === activeSessionKey
}

function isValidHistoryEntry(entry) {
  if (!entry || typeof entry !== 'object' || Array.isArray(entry)) return false
  if (!isNonEmptyString(entry.graph_scope) || !isNonEmptyString(entry.edge_uuid)) return false
  if (!Number.isInteger(entry.revision) || entry.revision < 0) return false
  if (!CORRECTION_ACTIONS.includes(entry.action)) return false
  if (!CORRECTION_ENDPOINTS.includes(entry.endpoint)) return false
  if (
    !isNonEmptyString(entry.original_source_node_uuid)
    || !isNonEmptyString(entry.original_target_node_uuid)
    || !isNonEmptyString(entry.source_node_uuid)
    || !isNonEmptyString(entry.target_node_uuid)
  ) return false
  if (!SHA256_PATTERN.test(textValue(entry.raw_evidence_sha256))) return false
  if (!isNonEmptyString(entry.actor)) return false
  if (!isNonEmptyString(entry.reason) || textValue(entry.reason).length > CORRECTION_REASON_MAX_LENGTH) {
    return false
  }
  if (!isNonEmptyString(entry.created_at)) return false
  return true
}

export function isValidCorrectionResponse(response) {
  if (!response || typeof response !== 'object' || Array.isArray(response)) return false
  if (!isNonEmptyString(response.edge_uuid)) return false
  if (!Number.isInteger(response.revision) || response.revision < 0) return false
  if (!SHA256_PATTERN.test(textValue(response.raw_evidence_sha256))) return false
  if (!Array.isArray(response.history)) return false
  return response.history.every(isValidHistoryEntry)
}

export function correctionResponseEvidenceMatches(response, relation = {}) {
  if (!isValidCorrectionResponse(response)) return false
  const expected = relationRawEvidenceSha256(relation)
  return Boolean(expected) && response.raw_evidence_sha256 === expected
}

export function isCorrectionResponseCurrent(response, relation = {}) {
  return isValidCorrectionResponse(response)
    && response.revision === relationCorrectionState(relation).revision
    && correctionResponseEvidenceMatches(response, relation)
}

function responseMatchesIdentity(response, edgeUuid, graphScope) {
  if (!isValidCorrectionResponse(response)) return false
  const edge = textValue(edgeUuid).trim()
  const scope = textValue(graphScope).trim()
  if (!edge || !scope || response.edge_uuid !== edge) return false
  return response.history.every(
    (entry) => entry.edge_uuid === edge && entry.graph_scope === scope,
  )
}

export function correctionResponseMatchesRelation(response, relation = {}, graphScope = '') {
  return responseMatchesIdentity(response, relation?.uuid, graphScope)
    && response.revision === relationCorrectionState(relation).revision
    && correctionResponseEvidenceMatches(response, relation)
}

export function classifyCorrectionLoadResponse(response, { relation = {}, graphScope = '' } = {}) {
  if (!isValidCorrectionResponse(response)) return 'invalid'
  if (!responseMatchesIdentity(response, relation?.uuid, graphScope)) return 'invalid'
  if (response.revision !== relationCorrectionState(relation).revision) return 'conflict'
  if (!correctionResponseEvidenceMatches(response, relation)) return 'conflict'
  return 'ready'
}

function correctionConflictMessage(response, relation = {}) {
  if (
    isValidCorrectionResponse(response)
    && !correctionResponseEvidenceMatches(response, relation)
  ) {
    return '原始证据在检索后已变化，请重新检索刷新后再修订。'
  }
  return '关系修订状态已变化，请重新检索刷新后再修订。'
}

export function classifyCorrectionSaveResponse(response, {
  relationUuid = '',
  graphScope = '',
  previousRevision,
} = {}) {
  if (!responseMatchesIdentity(response, relationUuid, graphScope)) return 'invalid'
  if (!Number.isInteger(previousRevision) || previousRevision < 0) return 'invalid'
  if (response.revision <= previousRevision) return 'conflict'
  return 'saved'
}

export function wouldCreateDuplicateRelation({
  relations = [],
  relation = {},
  endpoint = '',
  targetUuid = '',
} = {}) {
  const items = Array.isArray(relations) ? relations : []
  const currentUuid = textValue(relation?.uuid).trim()
  const currentName = textValue(relation?.name).trim()
  const target = textValue(targetUuid).trim()
  if (!currentUuid || !currentName || !target || !CORRECTION_ENDPOINTS.includes(endpoint)) {
    return false
  }
  const newSource = endpoint === 'source' ? target : relation?.source_node_uuid
  const newTarget = endpoint === 'target' ? target : relation?.target_node_uuid
  return items.some((item) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) return false
    const itemUuid = textValue(item.uuid).trim()
    if (!itemUuid || itemUuid === currentUuid) return false
    return textValue(item.name).trim() === currentName
      && textValue(item.source_node_uuid) === textValue(newSource)
      && textValue(item.target_node_uuid) === textValue(newTarget)
  })
}

export function correctionCandidateLabel(candidate = {}) {
  const name = textValue(candidate?.name).trim() || textValue(candidate?.target_uuid)
  const relationName = textValue(candidate?.relation_name).trim() || '未命名关系'
  return `${name}（${shortCorrectionUuid(candidate?.target_uuid)}）· 来自关系 ${relationName}（${shortCorrectionUuid(candidate?.target_edge_uuid)}）`
}

export function buildCorrectionCandidates({ relations = [], relation = {}, endpoint = 'source' } = {}) {
  if (!CORRECTION_ENDPOINTS.includes(endpoint)) return []
  const currentUuid = textValue(relation?.uuid).trim()
  if (!currentUuid) return []
  const currentEndpointUuid = endpoint === 'source'
    ? textValue(relation?.source_node_uuid)
    : textValue(relation?.target_node_uuid)
  const otherEndpointUuid = endpoint === 'source'
    ? textValue(relation?.target_node_uuid)
    : textValue(relation?.source_node_uuid)
  const seenTargets = new Set()
  const candidates = []
  for (const other of Array.isArray(relations) ? relations : []) {
    if (!other || typeof other !== 'object' || Array.isArray(other)) continue
    const otherUuid = textValue(other.uuid).trim()
    if (!otherUuid || otherUuid === currentUuid) continue
    if (isRelationCorrectionStale(other)) continue
    if (!isNonEmptyString(other.source_node_uuid) || !isNonEmptyString(other.target_node_uuid)) continue
    for (const role of CORRECTION_ENDPOINTS) {
      const targetUuid = textValue(other[`${role}_node_uuid`]).trim()
      if (!targetUuid) continue
      if (targetUuid === currentEndpointUuid || targetUuid === otherEndpointUuid) continue
      if (seenTargets.has(targetUuid)) continue
      if (wouldCreateDuplicateRelation({ relations, relation, endpoint, targetUuid })) continue
      const name = textValue(other[`${role}_name`]).trim() || targetUuid
      const relationName = textValue(other.name).trim() || '未命名关系'
      const candidate = {
        value: JSON.stringify([otherUuid, targetUuid]),
        target_uuid: targetUuid,
        target_edge_uuid: otherUuid,
        endpoint_role: role,
        name,
        relation_name: relationName,
        short_uuid: shortCorrectionUuid(targetUuid),
        relation_short_uuid: shortCorrectionUuid(otherUuid),
      }
      candidate.label = correctionCandidateLabel(candidate)
      seenTargets.add(targetUuid)
      candidates.push(candidate)
    }
  }
  return candidates
}

export function buildCorrectionPayload({
  relation = {},
  relations = [],
  graphScope = '',
  revision,
  rawEvidenceSha256,
  action,
  endpoint,
  reason,
  targetValue = '',
  history = null,
  changedEndpoints = null,
} = {}) {
  const edgeUuid = textValue(relation?.uuid).trim()
  if (!edgeUuid) throw new Error('缺少当前关系标识。')
  const scope = textValue(graphScope).trim()
  if (!scope) throw new Error('缺少图谱范围。')
  const state = relationCorrectionState(relation)
  if (!Number.isInteger(revision) || revision < 0) {
    throw new Error('修订版本无效，请重新检索刷新后再操作。')
  }
  if (revision !== state.revision) {
    throw new Error('关系修订版本已变化，请重新检索刷新后再操作。')
  }
  const hash = textValue(rawEvidenceSha256)
  if (!SHA256_PATTERN.test(hash)) {
    throw new Error('当前证据指纹无效，请重新检索后再修订。')
  }
  if (!CORRECTION_ACTIONS.includes(action)) {
    throw new Error('请选择有效的修订方式。')
  }
  const staleRestore = action === 'restore' && state.stale
  if (!CORRECTION_ENDPOINTS.includes(endpoint) && !staleRestore) {
    throw new Error('请选择要修订的端点（起点或终点）。')
  }
  const normalizedReason = textValue(reason).trim()
  if (!normalizedReason) throw new Error('修订原因不能为空。')
  if (normalizedReason.length > CORRECTION_REASON_MAX_LENGTH) {
    throw new Error(`修订原因不能超过 ${CORRECTION_REASON_MAX_LENGTH} 个字符。`)
  }
  if (state.stale && action !== 'restore') {
    throw new Error('当前关系修订已过期，仅可还原原始识别（两端一起恢复）。')
  }
  if (action === 'restore' && revision === 0 && !state.stale) {
    throw new Error('当前关系尚无修订记录，无需还原。')
  }
  const restoreEndpoint = staleRestore
    ? (CORRECTION_ENDPOINTS.includes(endpoint) ? endpoint : 'source')
    : endpoint
  if (action === 'restore' && !staleRestore) {
    const changed = Array.isArray(changedEndpoints)
      ? changedEndpoints.filter((role) => CORRECTION_ENDPOINTS.includes(role))
      : Array.isArray(history)
        ? correctionChangedEndpoints(history)
        : null
    if (changed && !changed.includes(restoreEndpoint)) {
      throw new Error('仅可还原已修订的端点，请选择已修改的端点。')
    }
  }

  const payload = {
    expected_revision: revision,
    expected_raw_evidence_sha256: hash,
    action,
    endpoint: restoreEndpoint,
    reason: normalizedReason,
  }

  if (action === 'merge') {
    const selectedValue = textValue(targetValue)
    if (!selectedValue) {
      throw new Error('并入另一条可见关系的实体时必须选择有效端点。')
    }
    const candidates = buildCorrectionCandidates({ relations, relation, endpoint })
    const candidate = candidates.find((item) => item.value === selectedValue)
    if (!candidate) {
      throw new Error('请选择本次检索其他关系中的有效端点。')
    }
    const currentEndpointUuid = endpoint === 'source'
      ? textValue(relation?.source_node_uuid)
      : textValue(relation?.target_node_uuid)
    const otherEndpointUuid = endpoint === 'source'
      ? textValue(relation?.target_node_uuid)
      : textValue(relation?.source_node_uuid)
    if (candidate.target_uuid === currentEndpointUuid) {
      throw new Error('不能并入当前端点自身。')
    }
    if (candidate.target_uuid === otherEndpointUuid) {
      throw new Error('不能形成自环关系。')
    }
    if (candidate.target_edge_uuid === edgeUuid) {
      throw new Error('合并目标必须来自本次检索的其他关系。')
    }
    if (wouldCreateDuplicateRelation({ relations, relation, endpoint, targetUuid: candidate.target_uuid })) {
      throw new Error('该目标会与本次检索中的现有关系重复。')
    }
    payload.target_uuid = candidate.target_uuid
    payload.target_edge_uuid = candidate.target_edge_uuid
  }

  return payload
}

export function correctionActionLabel(action) {
  if (action === 'split') return '拆为独立实体'
  if (action === 'merge') return '并入可见关系实体'
  if (action === 'restore') return '还原原始识别'
  return '未标明动作'
}

export function correctionEndpointLabel(endpoint) {
  if (endpoint === 'source') return '起点'
  if (endpoint === 'target') return '终点'
  return '端点'
}

export function formatCorrectionTime(value) {
  return formatDisplayDateTime(value)
}

function endpointName(relation, endpoint) {
  return textValue(endpoint === 'source' ? relation?.source_name : relation?.target_name).trim()
}

function endpointUuid(relation, endpoint) {
  return textValue(endpoint === 'source' ? relation?.source_node_uuid : relation?.target_node_uuid).trim()
}

function endpointLabel(relation, endpoint) {
  const name = endpointName(relation, endpoint)
  const uuid = endpointUuid(relation, endpoint)
  if (name && uuid) return `${name}（${shortCorrectionUuid(uuid)}）`
  return name || shortCorrectionUuid(uuid) || '未提供'
}

export function describeCorrectionPayload(payload = {}, relation = {}, relations = []) {
  const endpoint = payload?.endpoint
  const endpointText = correctionEndpointLabel(endpoint)
  const current = endpointLabel(relation, endpoint)
  if (payload?.action === 'restore') {
    if (relationCorrectionState(relation).stale) {
      return `将两端（起点 ${endpointLabel(relation, 'source')}、终点 ${endpointLabel(relation, 'target')}）一起恢复为最新原图。`
    }
    return `将${endpointText} ${current} 还原原始识别（仅此端点）。`
  }
  if (payload?.action === 'split') {
    return `将${endpointText} ${current} 拆为独立实体。`
  }
  if (payload?.action === 'merge') {
    let targetName = ''
    for (const item of Array.isArray(relations) ? relations : []) {
      if (!item || typeof item !== 'object') continue
      if (item.source_node_uuid === payload.target_uuid) targetName = textValue(item.source_name).trim()
      if (!targetName && item.target_node_uuid === payload.target_uuid) {
        targetName = textValue(item.target_name).trim()
      }
      if (targetName) break
    }
    const target = targetName
      ? `${targetName}（${shortCorrectionUuid(payload.target_uuid)}）`
      : shortCorrectionUuid(payload.target_uuid)
    return `将${endpointText} ${current} 并入可见实体 ${target}（来自关系 ${shortCorrectionUuid(payload.target_edge_uuid)}）。`
  }
  return '修订当前关系的实体端点。'
}

export function formatCorrectionError(error, operation = 'load') {
  const raw = typeof error?.message === 'string'
    ? error.message.trim()
    : String(error ?? '').trim()
  const status = Number(error?.status)
  const normalized = raw.toLocaleLowerCase()
  const isSave = operation === 'save'
  if (
    status === 401
    || normalized.includes('business login required')
    || normalized.includes('session is invalid')
    || raw.includes('请求失败 (401)')
  ) return '登录已失效，请重新登录。'
  if (
    status === 403
    || normalized.includes('insufficient business role')
    || normalized.includes('not authorized')
    || normalized.includes('scope is not assigned')
    || raw.includes('请求失败 (403)')
  ) return isSave ? '当前账号无权修订实体端点。' : '当前账号无权查看修订记录。'
  if (
    status === 404
    || normalized.includes('not found')
    || raw.includes('请求失败 (404)')
  ) return '关系不存在或已不可访问，请重新检索。'
  if (isCorrectionConflictError(error)) {
    if (normalized.includes('evidence changed') || normalized.includes('raw evidence')) {
      return '原始证据在检索后已变化，请重新检索刷新后再修订。'
    }
    return '关系修订状态已变化，请重新检索刷新后再修订。'
  }
  if (
    status === 400
    || status === 422
    || raw.includes('请求失败 (400)')
    || raw.includes('请求失败 (422)')
  ) return '修订请求无效，请检查输入后重试。'
  if (
    status >= 500
    || normalized.includes('graph correction unavailable')
    || normalized.includes('failed to fetch')
    || normalized.includes('fetch failed')
    || normalized.includes('networkerror')
    || normalized.includes('load failed')
    || normalized.includes('service unavailable')
    || /请求失败 \((500|502|503|504)\)/.test(raw)
  ) return isSave
    ? '修订服务暂不可用，请稍后重试。'
    : '修订记录服务暂不可用，请稍后重试。'
  if (!raw) return isSave ? '修订提交失败，请重试。' : '修订记录读取失败，请稍后重试。'
  return formatUserFacingError(error, {
    prefix: isSave ? '修订提交失败' : '修订记录读取失败',
    fallback: '请稍后重试；如持续失败，请联系管理员。',
  })
}

export function isCorrectionConflictError(error) {
  if (Number(error?.status) === 409) return true
  const raw = typeof error?.message === 'string'
    ? error.message.trim()
    : String(error ?? '').trim()
  const normalized = raw.toLocaleLowerCase()
  return raw.includes('请求失败 (409)')
    || normalized.includes('correction changed')
    || normalized.includes('correction conflict')
    || normalized.includes('revision changed')
    || normalized.includes('evidence changed')
    || normalized.includes('raw evidence')
    || normalized.includes('refresh before')
    || normalized.includes('stale revision')
}

function HistoryEntry({ entry, previousEntry = null }) {
  const continuousPrevious = Boolean(
    previousEntry && previousEntry.revision === entry.revision - 1,
  )
  const comparesOriginal = entry.revision === 1
  const hasBaseline = comparesOriginal || continuousPrevious
  const baselineSource = comparesOriginal
    ? entry.original_source_node_uuid
    : previousEntry?.source_node_uuid
  const baselineTarget = comparesOriginal
    ? entry.original_target_node_uuid
    : previousEntry?.target_node_uuid
  const staleRestore = entry.action === 'restore'
    && continuousPrevious
    && (
      previousEntry.raw_evidence_sha256 !== entry.raw_evidence_sha256
      || previousEntry.original_source_node_uuid !== entry.original_source_node_uuid
      || previousEntry.original_target_node_uuid !== entry.original_target_node_uuid
    )
  const changes = []
  if (hasBaseline) {
    if (baselineSource !== entry.source_node_uuid) {
      changes.push({
        label: '起点',
        before: baselineSource,
        after: entry.source_node_uuid,
      })
    }
    if (baselineTarget !== entry.target_node_uuid) {
      changes.push({
        label: '终点',
        before: baselineTarget,
        after: entry.target_node_uuid,
      })
    }
  }
  return <li className="graph-endpoint-correction-history-item">
    <div className="graph-endpoint-correction-history-head">
      <div>
        <strong>修订 v{entry.revision}</strong>
        <span>{correctionActionLabel(entry.action)}</span>
        <span>{staleRestore ? '两端' : correctionEndpointLabel(entry.endpoint)}</span>
      </div>
      <span>时间：{formatCorrectionTime(entry.created_at)}</span>
    </div>
    <div className="graph-endpoint-correction-history-change">
      {!hasBaseline
        ? <div className="graph-endpoint-correction-history-line">
          <span>缺少前一修订记录，无法比较端点变化</span>
          <code>起点 {entry.source_node_uuid} · 终点 {entry.target_node_uuid}</code>
        </div>
        : changes.length > 0
          ? changes.map((change) => <div
            className="graph-endpoint-correction-history-line"
            key={`${entry.revision}-${change.label}`}
          >
            <span>{change.label}</span>
            <code>{change.before} → {change.after}</code>
          </div>)
          : <div className="graph-endpoint-correction-history-line">
            <span>{staleRestore ? '两端均与原始识别一致' : entry.action === 'restore' ? '端点已还原为原始识别' : '端点未发生变化'}</span>
            <code>
              {staleRestore
                ? <>起点 {entry.source_node_uuid} · 终点 {entry.target_node_uuid}</>
                : <>{entry.source_node_uuid} → {entry.target_node_uuid}</>}
            </code>
          </div>}
    </div>
    <div className="graph-endpoint-correction-history-meta">
      <span>操作者：{entry.actor}</span>
      <span>原因：{entry.reason}</span>
    </div>
  </li>
}

export function GraphCorrectionHistory({ history = [], revision = 0 }) {
  const entries = Array.isArray(history) ? history : []
  if (!entries.length) {
    return <div className="graph-endpoint-correction-history-block">
      <p className="graph-endpoint-correction-empty">
        {revision === 0 ? '尚无修订记录，当前为入图时原始识别。' : '服务端暂未返回修订历史记录。'}
      </p>
    </div>
  }
  return <div className="graph-endpoint-correction-history-block">
    <div className="graph-endpoint-correction-history-heading">
      <h4>历史变更</h4>
      <span>最新在前 · {entries.length} 条</span>
    </div>
    <ol className="graph-endpoint-correction-history">
      {entries.map((entry, index) => <HistoryEntry
        key={`${entry.revision}-${entry.endpoint}-${entry.created_at}-${index}`}
        entry={entry}
        previousEntry={entries[index + 1] ?? null}
      />)}
    </ol>
  </div>
}

function endpointOptionLabel(relation, role) {
  return role === 'source' ? '起点' : '终点'
}

export function GraphEndpointCorrectionView({
  panelId = 'graph-endpoint-correction',
  expanded = false,
  relation = {},
  graphScope = '',
  candidates = [],
  relations = [],
  data = null,
  loadStatus = 'idle',
  loadError = '',
  form = { endpoint: '', action: 'split', targetValue: '', reason: '' },
  confirming = false,
  pendingPayload = null,
  localError = '',
  saving = false,
  saveError = '',
  saveConflict = false,
  successMessage = '',
  onChange,
  onPrepare,
  onConfirm,
  onCancelConfirm,
  onRefresh,
  onRetryLoad,
  onToggle,
}) {
  const state = relationCorrectionState(relation)
  const stale = state.stale
  const effectiveRevision = data && Number.isInteger(data.revision) ? data.revision : state.revision
  const formDisabled = saving || confirming || Boolean(successMessage) || saveConflict
  const handleChange = typeof onChange === 'function' ? onChange : () => {}
  const changedEndpoints = correctionChangedEndpoints(data?.history)
  const canRestore = stale || changedEndpoints.length > 0
  const mergeCandidates = Array.isArray(candidates) ? candidates : []
  const canPrepare = !saving && !saveConflict && !confirming && !successMessage

  return <div className={`graph-endpoint-correction${expanded ? ' is-open' : ''}`}>
    <button
      type="button"
      className="graph-endpoint-correction-toggle"
      aria-expanded={expanded}
      aria-controls={panelId}
      onClick={onToggle}
    >修订实体</button>
    {expanded && <div
      id={panelId}
      className="graph-endpoint-correction-panel"
      role="region"
      aria-label="修订实体"
    >
      <p className="graph-endpoint-correction-notice">
        仅修订当前关系，不会替换全图中其他实体或关系；保存后须重新复核证据。
        来源片段下的「归并记录」为入图时的原始记录，不随修订改变。
      </p>
      {loadStatus === 'idle' && <p className="graph-endpoint-correction-state">尚未读取修订记录。</p>}
      {loadStatus === 'loading' && <p className="graph-endpoint-correction-state" role="status">正在读取修订记录…</p>}
      {loadStatus === 'error' && <div className="graph-endpoint-correction-error">
        <Callout variant="danger" title="修订记录不可用" description={loadError || '修订记录读取失败，请稍后重试。'} />
        <Button variant="secondary" size="small" type="button" onClick={onRetryLoad}>重试读取</Button>
      </div>}
      {loadStatus === 'conflict' && <div className="graph-endpoint-correction-conflict">
        <Callout
          variant="warning"
          title="需要刷新修订状态"
          description={loadError || '关系修订版本已变化，请重新检索刷新后再修订。'}
        />
        <Button variant="secondary" size="small" type="button" onClick={onRefresh}>重新检索</Button>
      </div>}
      {loadStatus === 'ready' && data && <>
        <div className="graph-endpoint-correction-current">
          <div className="graph-endpoint-correction-current-row">
            <CorrectionStatusTag
              relation={{ ...relation, correction_revision: effectiveRevision, correction_stale: stale }}
              showOriginal
            />
            <span>当前修订：v{effectiveRevision}</span>
            <span>证据指纹：{shortCorrectionUuid(data.raw_evidence_sha256, 12)}</span>
          </div>
          <div className="graph-endpoint-correction-endpoints">
            当前端点：起点 {endpointLabel(relation, 'source')} → 终点 {endpointLabel(relation, 'target')}
          </div>
        </div>
        {stale && <Callout
          variant="warning"
          title="修订已过期"
          description="当前关系修订已过期，禁止复核。仅可还原原始识别：两端将一起恢复为最新原图，保存后须重新复核。"
        />}
        {successMessage && <div className="graph-endpoint-correction-success">
          <Callout variant="success" title="修订已保存" description={successMessage} />
          {typeof onRefresh === 'function' && <Button variant="secondary" size="small" type="button" onClick={onRefresh}>重新检索</Button>}
        </div>}
        <GraphCorrectionHistory history={data.history} revision={effectiveRevision} />
        <form
          className="graph-endpoint-correction-form"
          onSubmit={(event) => {
            event.preventDefault()
            if (canPrepare) onPrepare?.()
          }}
        >
          {!stale && <fieldset className="graph-endpoint-correction-fieldset">
            <legend>修订端点</legend>
            <div className="graph-endpoint-correction-options">
              {CORRECTION_ENDPOINTS.map((role) => {
                const selected = form.endpoint === role
                const restoreBlocked = form.action === 'restore' && !changedEndpoints.includes(role)
                return <label
                  key={role}
                  className={`graph-endpoint-correction-option${selected ? ' is-selected' : ''}${formDisabled || restoreBlocked ? ' is-disabled' : ''}`}
                >
                  <input
                    type="radio"
                    name={`${panelId}-endpoint`}
                    value={role}
                    checked={selected}
                    onChange={() => handleChange({ endpoint: role })}
                    disabled={formDisabled || restoreBlocked}
                    required
                  />
                  <span className="graph-endpoint-correction-option-text">
                    <span className="graph-endpoint-correction-option-label">
                      <strong>{endpointOptionLabel(relation, role)}</strong>
                      {' · '}
                      {endpointName(relation, role) || '未命名端点'}
                      {'（'}
                      <code>{shortCorrectionUuid(endpointUuid(relation, role)) || '未提供'}</code>
                      {'）'}
                    </span>
                    {restoreBlocked && <small>未修订，无需还原</small>}
                  </span>
                </label>
              })}
            </div>
          </fieldset>}
          {stale && <div className="graph-endpoint-correction-stale-endpoints">
            <span>还原范围：两端</span>
            <span>起点 {endpointLabel(relation, 'source')} → 终点 {endpointLabel(relation, 'target')}</span>
          </div>}
          <fieldset className="graph-endpoint-correction-fieldset">
            <legend>修订方式</legend>
            <div className="graph-endpoint-correction-options">
              <label className={`graph-endpoint-correction-option${form.action === 'split' ? ' is-selected' : ''}${stale || formDisabled ? ' is-disabled' : ''}`}>
                <input
                  type="radio"
                  name={`${panelId}-action`}
                  value="split"
                  checked={form.action === 'split'}
                  onChange={() => handleChange({ action: 'split' })}
                  disabled={stale || formDisabled}
                />
                <span className="graph-endpoint-correction-option-text">
                  <strong>拆为独立实体</strong>
                  <small>仅当前关系改用独立实体，不改动其他关系。</small>
                </span>
              </label>
              <label className={`graph-endpoint-correction-option${form.action === 'merge' ? ' is-selected' : ''}${stale || formDisabled ? ' is-disabled' : ''}`}>
                <input
                  type="radio"
                  name={`${panelId}-action`}
                  value="merge"
                  checked={form.action === 'merge'}
                  onChange={() => handleChange({ action: 'merge' })}
                  disabled={stale || formDisabled}
                />
                <span className="graph-endpoint-correction-option-text">
                  <strong>并入另一条可见关系的实体</strong>
                  <small>目标仅来自本次检索其他关系的有效端点。</small>
                </span>
              </label>
              <label className={`graph-endpoint-correction-option${form.action === 'restore' ? ' is-selected' : ''}${formDisabled || !canRestore ? ' is-disabled' : ''}`}>
                <input
                  type="radio"
                  name={`${panelId}-action`}
                  value="restore"
                  checked={form.action === 'restore'}
                  onChange={() => handleChange({ action: 'restore' })}
                  disabled={formDisabled || !canRestore}
                />
                <span className="graph-endpoint-correction-option-text">
                  <strong>还原原始识别</strong>
                  <small>{stale ? '恢复两端原始端点识别。' : '仅还原所选已修订端点。'}</small>
                </span>
              </label>
            </div>
          </fieldset>
          {form.action === 'merge' && <FormControl className="field-control">
            <Label htmlFor={`${panelId}-target`}>合并目标（仅来自本次检索其他关系的有效端点）</Label>
            <select
              id={`${panelId}-target`}
              className="graph-endpoint-correction-select"
              value={form.targetValue ?? ''}
              onChange={(event) => handleChange({ targetValue: event.target.value })}
              disabled={stale || formDisabled}
              required
            >
              <option value="">请选择可见端点</option>
              {mergeCandidates.map((candidate) => <option key={candidate.value} value={candidate.value}>
                {candidate.label || correctionCandidateLabel(candidate)}
              </option>)}
            </select>
            {!mergeCandidates.length && <p className="secondary-text">
              {form.endpoint ? '本次检索的其他关系没有可用端点。' : '请先选择要修订的起点或终点。'}
            </p>}
          </FormControl>}
          <FormControl className="field-control">
            <Label htmlFor={`${panelId}-reason`}>修订原因（必填，最多 2000 字）</Label>
            <TextArea
              id={`${panelId}-reason`}
              value={form.reason ?? ''}
              onChange={(event) => handleChange({ reason: event.target.value })}
              rows={3}
              maxLength={CORRECTION_REASON_MAX_LENGTH}
              required
              disabled={formDisabled}
              placeholder="说明为何修订当前关系的实体端点"
            />
          </FormControl>
          {localError && <Callout variant="danger" title="请检查修订信息" description={localError} />}
          {saveConflict && <div className="graph-endpoint-correction-conflict">
            <Callout
              variant="warning"
              title="需要刷新修订状态"
              description={saveError || '关系修订状态已变化，请重新检索刷新后再修订。'}
            />
            <Button variant="secondary" size="small" type="button" onClick={onRefresh}>重新检索</Button>
          </div>}
          {!saveConflict && saveError && <Callout variant="danger" title="修订未保存" description={saveError} />}
          {confirming && pendingPayload
            ? <div className="graph-endpoint-correction-confirm" role="group" aria-label="确认实体修订">
              <h4>确认实体修订</h4>
              <p>{describeCorrectionPayload(pendingPayload, relation, relations)}</p>
              <p>{pendingPayload?.action === 'restore' && stale
                ? '仅影响当前关系；保存后须重新复核当前关系证据。'
                : '仅影响当前关系，不会替换全图中其他实体或关系；保存后旧复核失效，须重新复核当前关系的证据。'}</p>
              <p>修订原因：{pendingPayload.reason}</p>
              <div className="graph-endpoint-correction-confirm-actions">
                <Button
                  variant="secondary"
                  size="small"
                  type="button"
                  disabled={saving}
                  onClick={onCancelConfirm}
                >返回修改</Button>
                <Button
                  variant="primary"
                  size="small"
                  type="button"
                  disabled={saving || saveConflict}
                  onClick={onConfirm}
                >{saving ? '正在保存…' : saveError ? '重试提交' : '确认提交修订'}</Button>
              </div>
            </div>
            : <div className="graph-endpoint-correction-actions-row">
              <span className="graph-endpoint-correction-hint">提交前须二次确认。</span>
              <Button
                variant="primary"
                size="small"
                type="submit"
                disabled={saving || saveConflict || Boolean(successMessage)}
              >提交修订</Button>
            </div>}
        </form>
      </>}
    </div>}
  </div>
}

export function GraphEndpointCorrection({
  relation,
  relations = [],
  graphScope = '',
  roles = [],
  sessionKey = '',
  searchKey = '',
  api = graphApi,
  onSaved,
  onRefreshRequested,
}) {
  const allowed = canCorrectGraphEndpoints(roles)
  const edgeUuid = textValue(relation?.uuid).trim()
  const scope = textValue(graphScope).trim()
  const state = relationCorrectionState(relation)
  const roleKey = Array.isArray(roles) ? [...roles].map(String).sort().join(',') : ''
  const sessionIdentity = `${textValue(sessionKey)}|${roleKey}`
  const contextKey = correctionContextKey({
    sessionKey: sessionIdentity,
    graphScope: scope,
    relationUuid: edgeUuid,
    searchKey,
    revision: state.revision,
    stale: state.stale,
  })
  const panelId = useId()
  const mountedRef = useRef(true)
  const requestRef = useRef(0)
  const saveRequestRef = useRef(0)
  const savingRef = useRef(false)
  const allowedRef = useRef(allowed)
  const contextKeyRef = useRef(contextKey)
  const sessionKeyRef = useRef(sessionIdentity)
  const relationRef = useRef(relation)
  const graphScopeRef = useRef(scope)
  const relationsRef = useRef(relations)
  const identitySessionKeyRef = useRef(textValue(sessionKey))
  allowedRef.current = allowed
  contextKeyRef.current = contextKey
  sessionKeyRef.current = sessionIdentity
  relationRef.current = relation
  graphScopeRef.current = scope
  relationsRef.current = relations
  identitySessionKeyRef.current = textValue(sessionKey)

  const [expanded, setExpanded] = useState(false)
  const [loadState, setLoadState] = useState({
    status: 'idle',
    contextKey: '',
    data: null,
    error: '',
  })
  const [form, setForm] = useState(() => ({
    endpoint: '',
    action: state.stale ? 'restore' : 'split',
    targetValue: '',
    reason: '',
  }))
  const [confirming, setConfirming] = useState(false)
  const [pendingPayload, setPendingPayload] = useState(null)
  const [localError, setLocalError] = useState('')
  const [saving, setSaving] = useState(false)
  const [saveError, setSaveError] = useState('')
  const [saveConflict, setSaveConflict] = useState(false)
  const [successMessage, setSuccessMessage] = useState('')

  const candidates = useMemo(() => {
    const verified = loadState.status === 'ready' && loadState.contextKey === contextKey
      ? loadState.data
      : null
    if (!verified || !form.endpoint) return []
    return buildCorrectionCandidates({
      relations,
      relation,
      endpoint: form.endpoint,
    })
  }, [contextKey, form.endpoint, loadState.contextKey, loadState.data, loadState.status, relation, relations])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestRef.current += 1
      saveRequestRef.current += 1
      savingRef.current = false
    }
  }, [])

  useEffect(() => {
    requestRef.current += 1
    saveRequestRef.current += 1
    savingRef.current = false
    setExpanded(false)
    setLoadState({ status: 'idle', contextKey: '', data: null, error: '' })
    setForm({
      endpoint: '',
      action: relationCorrectionState(relationRef.current).stale ? 'restore' : 'split',
      targetValue: '',
      reason: '',
    })
    setConfirming(false)
    setPendingPayload(null)
    setLocalError('')
    setSaving(false)
    setSaveError('')
    setSaveConflict(false)
    setSuccessMessage('')
  }, [allowed, contextKey, sessionIdentity])

  function handleRefresh() {
    if (typeof onRefreshRequested === 'function') {
      onRefreshRequested()
      return
    }
    if (!allowedRef.current || !relationRef.current?.uuid || !graphScopeRef.current) return
    void loadCorrections(
      contextKeyRef.current,
      sessionKeyRef.current,
      relationRef.current,
      graphScopeRef.current,
    )
  }

  async function loadCorrections(requestContextKey, requestSessionKey, requestRelation, requestScope) {
    const requestId = ++requestRef.current
    const loader = api?.getRelationCorrections ?? graphApi.getRelationCorrections
    if (typeof loader !== 'function') {
      setLoadState({
        status: 'error',
        contextKey: requestContextKey,
        data: null,
        error: '修订记录读取失败，请稍后重试。',
      })
      return
    }
    setLoadState({ status: 'loading', contextKey: requestContextKey, data: null, error: '' })
    try {
      const result = await loader(requestRelation.uuid, requestScope)
      if (!mountedRef.current || !isCurrentCorrectionRequest({
        requestId,
        activeRequestId: requestRef.current,
        contextKey: requestContextKey,
        activeContextKey: contextKeyRef.current,
        sessionKey: requestSessionKey,
        activeSessionKey: sessionKeyRef.current,
        allowed: allowedRef.current,
      })) return
      const classification = classifyCorrectionLoadResponse(result, {
        relation: relationRef.current,
        graphScope: graphScopeRef.current,
      })
      if (classification === 'conflict') {
        setLoadState({
          status: 'conflict',
          contextKey: requestContextKey,
          data: null,
          error: correctionConflictMessage(result, relationRef.current),
        })
        return
      }
      if (classification !== 'ready') {
        setLoadState({
          status: 'error',
          contextKey: requestContextKey,
          data: null,
          error: '修订记录响应无效或与当前关系不一致，请重试。',
        })
        return
      }
      setLoadState({ status: 'ready', contextKey: requestContextKey, data: result, error: '' })
    } catch (error) {
      if (!mountedRef.current || !isCurrentCorrectionRequest({
        requestId,
        activeRequestId: requestRef.current,
        contextKey: requestContextKey,
        activeContextKey: contextKeyRef.current,
        sessionKey: requestSessionKey,
        activeSessionKey: sessionKeyRef.current,
        allowed: allowedRef.current,
      })) return
      setLoadState({
        status: 'error',
        contextKey: requestContextKey,
        data: null,
        error: formatCorrectionError(error, 'load'),
      })
    }
  }

  function togglePanel() {
    const currentStatus = loadState.contextKey === contextKey ? loadState.status : 'idle'
    const plan = correctionExpansionPlan({
      expanded,
      allowed: allowedRef.current,
      status: currentStatus,
      loadedContextKey: loadState.contextKey,
      contextKey,
    })
    setExpanded(plan.expanded)
    if (plan.expanded && plan.load) {
      void loadCorrections(contextKey, sessionKeyRef.current, relationRef.current, graphScopeRef.current)
    }
  }

  function retryLoad() {
    if (!allowedRef.current || !relationRef.current?.uuid || !graphScopeRef.current) return
    void loadCorrections(
      contextKeyRef.current,
      sessionKeyRef.current,
      relationRef.current,
      graphScopeRef.current,
    )
  }

  function changeField(patch) {
    if (savingRef.current || saveConflict) return
    const readyData = loadState.contextKey === contextKey && loadState.status === 'ready'
      ? loadState.data
      : null
    setForm((current) => {
      const next = { ...current, ...patch }
      if (Object.prototype.hasOwnProperty.call(patch, 'endpoint')) next.targetValue = ''
      if (Object.prototype.hasOwnProperty.call(patch, 'action') && patch.action !== 'merge') {
        next.targetValue = ''
      }
      if (
        Object.prototype.hasOwnProperty.call(patch, 'action')
        && patch.action === 'restore'
        && !relationCorrectionState(relationRef.current).stale
      ) {
        const changed = correctionChangedEndpoints(readyData?.history)
        if (!changed.includes(next.endpoint)) next.endpoint = changed[0] || ''
      }
      return next
    })
    setLocalError('')
    if (!saveConflict) setSaveError('')
    setConfirming(false)
    setPendingPayload(null)
  }

  function prepareCorrection() {
    if (!allowedRef.current || savingRef.current || saveConflict || confirming) return
    const currentData = loadState.contextKey === contextKey && loadState.status === 'ready'
      ? loadState.data
      : null
    if (!currentData) return
    const currentRelation = relationRef.current
    if (!isCorrectionResponseCurrent(currentData, currentRelation)) {
      setLocalError('')
      setSaveConflict(true)
      setSaveError(correctionConflictMessage(currentData, currentRelation))
      setConfirming(false)
      setPendingPayload(null)
      return
    }
    try {
      const payload = buildCorrectionPayload({
        relation: currentRelation,
        relations: relationsRef.current,
        graphScope: graphScopeRef.current,
        revision: currentData.revision,
        rawEvidenceSha256: currentData.raw_evidence_sha256,
        action: form.action,
        endpoint: form.endpoint,
        reason: form.reason,
        targetValue: form.targetValue,
        history: currentData.history,
      })
      setPendingPayload(payload)
      setConfirming(true)
      setLocalError('')
      setSaveError('')
    } catch (error) {
      setLocalError(formatUserFacingError(error, { fallback: '请检查修订信息后重试。' }))
      setPendingPayload(null)
      setConfirming(false)
    }
  }

  async function submitCorrection(payload) {
    if (!payload || !allowedRef.current || savingRef.current) return
    const contextSnapshot = contextKeyRef.current
    const sessionSnapshot = sessionKeyRef.current
    const edgeUuid = textValue(relationRef.current?.uuid).trim()
    const scope = graphScopeRef.current
    const saver = api?.updateRelationCorrection ?? graphApi.updateRelationCorrection
    if (typeof saver !== 'function') {
      setSaveError('修订服务暂不可用，请稍后重试。')
      return
    }
    const requestId = ++saveRequestRef.current
    savingRef.current = true
    setSaving(true)
    setSaveError('')
    setSaveConflict(false)
    try {
      const result = await saver(edgeUuid, scope, payload)
      if (!mountedRef.current || !isCurrentCorrectionRequest({
        requestId,
        activeRequestId: saveRequestRef.current,
        contextKey: contextSnapshot,
        activeContextKey: contextKeyRef.current,
        sessionKey: sessionSnapshot,
        activeSessionKey: sessionKeyRef.current,
        allowed: allowedRef.current,
      })) return
      const classification = classifyCorrectionSaveResponse(result, {
        relationUuid: edgeUuid,
        graphScope: scope,
        previousRevision: payload.expected_revision,
      })
      if (classification === 'conflict') {
        setSaveConflict(true)
        setSaveError('关系修订状态已变化，请重新检索刷新后再修订。')
        setConfirming(false)
        setPendingPayload(null)
        return
      }
      if (classification !== 'saved') {
        setSaveError('修订响应无效，请重新检索确认当前状态。')
        return
      }
      setLoadState({ status: 'ready', contextKey: contextSnapshot, data: result, error: '' })
      setConfirming(false)
      setPendingPayload(null)
      setForm((current) => ({ ...current, reason: '' }))
      setSuccessMessage('修订已保存，须重新复核当前关系；正在重新检索。')
      onSaved?.(result, {
        relationUuid: edgeUuid,
        graphScope: scope,
        sessionKey: identitySessionKeyRef.current,
        action: payload.action,
        endpoint: payload.endpoint,
      })
    } catch (error) {
      if (!mountedRef.current || !isCurrentCorrectionRequest({
        requestId,
        activeRequestId: saveRequestRef.current,
        contextKey: contextSnapshot,
        activeContextKey: contextKeyRef.current,
        sessionKey: sessionSnapshot,
        activeSessionKey: sessionKeyRef.current,
        allowed: allowedRef.current,
      })) return
      if (isCorrectionConflictError(error)) {
        setSaveConflict(true)
        setSaveError(formatCorrectionError(error, 'save'))
        setConfirming(false)
        setPendingPayload(null)
        return
      }
      setSaveError(formatCorrectionError(error, 'save'))
    } finally {
      if (mountedRef.current && saveRequestRef.current === requestId) {
        savingRef.current = false
        setSaving(false)
      }
    }
  }

  if (!allowed || !edgeUuid || !scope) return null

  const currentLoadState = loadState.contextKey === contextKey
    ? loadState
    : { status: 'idle', data: null, error: '' }

  return <GraphEndpointCorrectionView
    panelId={panelId}
    expanded={expanded}
    relation={relation}
    graphScope={scope}
    candidates={candidates}
    relations={relations}
    data={currentLoadState.data}
    loadStatus={currentLoadState.status}
    loadError={currentLoadState.error}
    form={form}
    confirming={confirming}
    pendingPayload={pendingPayload}
    localError={localError}
    saving={saving}
    saveError={saveError}
    saveConflict={saveConflict}
    successMessage={successMessage}
    onChange={changeField}
    onPrepare={prepareCorrection}
    onConfirm={() => {
      if (pendingPayload && !savingRef.current && !saveConflict) {
        void submitCorrection(pendingPayload)
      }
    }}
    onCancelConfirm={() => {
      if (savingRef.current) return
      setConfirming(false)
      setPendingPayload(null)
      setSaveError('')
    }}
    onRefresh={handleRefresh}
    onRetryLoad={retryLoad}
    onToggle={togglePanel}
  />
}

export function selectGraphRelationAfterSearch(relations = [], preferredId = '') {
  const items = Array.isArray(relations) ? relations : []
  const preferred = textValue(preferredId).trim()
  if (preferred && items.some((item) => item?.uuid === preferred)) return preferred
  return items[0]?.uuid ?? ''
}

export default GraphEndpointCorrection
