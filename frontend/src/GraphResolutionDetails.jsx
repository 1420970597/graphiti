import React, { useEffect, useId, useRef, useState } from 'react'
import { graphApi } from './api.js'
import { formatUserFacingError } from './user-facing-errors.js'
import './GraphResolutionDetails.css'

export const GRAPH_RESOLUTION_ADMIN_ROLES = ['data_admin', 'system_admin']

export function canViewGraphResolution(roles = []) {
  const safeRoles = Array.isArray(roles) ? roles : []
  return GRAPH_RESOLUTION_ADMIN_ROLES.some((role) => safeRoles.includes(role))
}

function textValue(value) {
  return typeof value === 'string' ? value : ''
}

function isNonEmptyString(value) {
  return typeof value === 'string' && value.length > 0
}

function normalizeEvidence(evidence = {}) {
  return {
    episodeId: textValue(evidence?.episode_id),
    documentId: textValue(evidence?.document_id),
    chunkId: textValue(evidence?.chunk_id),
  }
}

export function resolutionContextKey({
  sessionKey = '',
  graphScope = '',
  relation = {},
  evidence = {},
} = {}) {
  return JSON.stringify([
    textValue(sessionKey),
    textValue(graphScope),
    textValue(relation?.uuid),
    textValue(evidence?.episode_id),
    textValue(evidence?.document_id),
    textValue(evidence?.chunk_id),
  ])
}

export function resolutionExpansionPlan({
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

export function isResolutionResponseMatchingEvidence(response, evidence = {}) {
  if (!response || typeof response !== 'object' || Array.isArray(response)) return false
  const { episodeId, documentId, chunkId } = normalizeEvidence(evidence)
  if (!episodeId || response.episode_id !== episodeId) return false
  if (typeof response.document_id !== 'string') return false
  if (typeof response.chunk_id !== 'string') return false
  if (documentId && response.document_id !== documentId) return false
  if (chunkId && response.chunk_id !== chunkId) return false
  if (typeof response.available !== 'boolean') return false
  if (!Array.isArray(response.entities) || !Array.isArray(response.relations)) return false
  const entitiesValid = response.entities.every((item) => (
    item
    && typeof item === 'object'
    && !Array.isArray(item)
    && isNonEmptyString(item.extracted_uuid)
    && isNonEmptyString(item.resolved_uuid)
    && Array.isArray(item.candidate_uuids)
    && item.candidate_uuids.every((candidate) => typeof candidate === 'string')
  ))
  if (!entitiesValid) return false
  return response.relations.every((item) => (
    item
    && typeof item === 'object'
    && !Array.isArray(item)
    && isNonEmptyString(item.edge_uuid)
    && (item.action === 'created' || item.action === 'reused')
  ))
}

export function isCurrentResolutionResponse({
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

export function formatResolutionError(error) {
  const raw = typeof error?.message === 'string'
    ? error.message.trim()
    : String(error ?? '').trim()
  if (!raw) return '归并记录读取失败，请稍后重试。'
  const normalized = raw.toLocaleLowerCase()
  if (
    normalized.includes('business login required')
    || normalized.includes('session is invalid')
    || raw.includes('请求失败 (401)')
  ) return '登录已失效，请重新登录。'
  if (
    normalized.includes('insufficient business role')
    || normalized.includes('not authorized')
    || normalized.includes('scope is not assigned')
    || raw.includes('请求失败 (403)')
  ) return '当前账号无权查看归并记录。'
  if (normalized.includes('not found') || raw.includes('请求失败 (404)')) {
    return '来源片段不存在或已不可访问。'
  }
  if (normalized.includes('resolution record is invalid')) {
    return '该片段的归并记录无效，暂不可用。'
  }
  if (
    normalized.includes('graph resolution unavailable')
    || normalized.includes('resolution is unavailable')
    || normalized.includes('source is unavailable')
    || normalized.includes('failed to fetch')
    || normalized.includes('fetch failed')
    || normalized.includes('networkerror')
    || normalized.includes('load failed')
    || normalized.includes('service unavailable')
    || /请求失败 \((500|502|503|504)\)/.test(raw)
  ) return '归并记录服务暂不可用，请稍后重试。'
  return formatUserFacingError(error, {
    prefix: '归并记录读取失败',
    fallback: '请稍后重试；如持续失败，请联系管理员。',
  })
}

function relationEndpoints(relation = {}) {
  return [
    {
      role: 'source',
      label: '起点端点',
      uuid: textValue(relation?.source_node_uuid),
      name: textValue(relation?.source_name),
    },
    {
      role: 'target',
      label: '终点端点',
      uuid: textValue(relation?.target_node_uuid),
      name: textValue(relation?.target_name),
    },
  ]
}

function matchesEndpoint(record, endpointUuid) {
  if (!endpointUuid) return false
  return record?.extracted_uuid === endpointUuid || record?.resolved_uuid === endpointUuid
}

export function selectResolutionMatches(response = {}, relation = {}) {
  const relationUuid = textValue(relation?.uuid)
  const relations = (Array.isArray(response?.relations) ? response.relations : [])
    .filter((item) => relationUuid && item?.edge_uuid === relationUuid)
  const entities = Array.isArray(response?.entities) ? response.entities : []
  const endpoints = relationEndpoints(relation).map((endpoint) => ({
    ...endpoint,
    records: endpoint.uuid
      ? entities.filter((record) => matchesEndpoint(record, endpoint.uuid))
      : [],
  }))
  return { relations, endpoints }
}

function resolutionActionLabel(action) {
  if (action === 'reused') return '复用已有关系'
  if (action === 'created') return '新建关系'
  return '未标明动作'
}

export function GraphResolutionRecords({ response, relation }) {
  if (response?.available !== true) {
    return <p className="graph-resolution-unavailable">
      该片段的历史归并记录不可用，无法确认当时的实体归并或关系处理结果。
    </p>
  }
  const matches = selectResolutionMatches(response, relation)
  return <div className="graph-resolution-records">
    <p className="graph-resolution-caption">仅显示当前关系及其两个端点的匹配记录</p>
    <section className="graph-resolution-section" aria-label="当前关系归并记录">
      <h4>当前关系</h4>
      {matches.relations.length > 0
        ? <ul className="graph-resolution-list">
          {matches.relations.map((item, index) => <li key={`${item.edge_uuid}-${index}`}>
            <div className="graph-resolution-line">
              <span>关系 UUID</span>
              <code>{item.edge_uuid}</code>
            </div>
            <div className="graph-resolution-line">
              <span>处理动作</span>
              <span>{resolutionActionLabel(item.action)}</span>
            </div>
          </li>)}
        </ul>
        : <p className="graph-resolution-empty">当前关系在该片段没有归并记录。</p>}
    </section>
    {matches.endpoints.map((endpoint) => <section
      className="graph-resolution-section"
      key={endpoint.role}
      aria-label={`${endpoint.label}归并记录`}
    >
      <h4>{endpoint.label}{endpoint.name ? ` · ${endpoint.name}` : ''}</h4>
      <div className="graph-resolution-line">
        <span>端点 UUID</span>
        <code>{endpoint.uuid || '未提供'}</code>
      </div>
      {endpoint.records.length > 0
        ? <ul className="graph-resolution-list">
          {endpoint.records.map((record, index) => <li key={`${record.extracted_uuid}-${record.resolved_uuid}-${index}`}>
            <div className="graph-resolution-line">
              <span>抽取实体</span>
              <code>{record.extracted_uuid}</code>
            </div>
            <div className="graph-resolution-line">
              <span>归并实体</span>
              <code>{record.resolved_uuid}</code>
            </div>
            <div className="graph-resolution-candidates">
              <span>候选（仅候选）</span>
              <div className="graph-resolution-candidate-list">
                {record.candidate_uuids.length > 0
                  ? record.candidate_uuids.map((candidate, candidateIndex) => <code key={`${candidate}-${candidateIndex}`}>{candidate}</code>)
                  : <span>未列出候选</span>}
              </div>
            </div>
          </li>)}
        </ul>
        : <p className="graph-resolution-empty">该端点在该片段没有归并记录。</p>}
    </section>)}
  </div>
}

export function GraphResolutionDetails({
  evidence,
  relation,
  graphScope = '',
  roles = [],
  sessionKey = '',
  resolutionLoader,
  api = graphApi,
}) {
  const allowed = canViewGraphResolution(roles)
  const episodeId = textValue(evidence?.episode_id)
  const scope = textValue(graphScope)
  const roleKey = Array.isArray(roles) ? [...roles].map(String).sort().join(',') : ''
  const sessionIdentity = `${textValue(sessionKey)}|${roleKey}`
  const contextKey = resolutionContextKey({
    sessionKey: sessionIdentity,
    graphScope: scope,
    relation,
    evidence,
  })
  const panelId = useId()
  const requestRef = useRef(0)
  const mountedRef = useRef(true)
  const allowedRef = useRef(allowed)
  const contextKeyRef = useRef(contextKey)
  const sessionKeyRef = useRef(sessionIdentity)
  const evidenceRef = useRef(evidence)
  allowedRef.current = allowed
  contextKeyRef.current = contextKey
  sessionKeyRef.current = sessionIdentity
  evidenceRef.current = evidence
  const [expanded, setExpanded] = useState(false)
  const [loadState, setLoadState] = useState({
    status: 'idle',
    contextKey: '',
    data: null,
    error: '',
  })

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestRef.current += 1
    }
  }, [])

  useEffect(() => {
    requestRef.current += 1
    setExpanded(false)
    setLoadState({ status: 'idle', contextKey: '', data: null, error: '' })
  }, [allowed, contextKey, sessionIdentity])

  if (!allowed || !episodeId || !scope) return null

  async function requestResolution(requestContextKey, requestSessionKey, requestEvidence) {
    const requestId = ++requestRef.current
    const loader = typeof resolutionLoader === 'function'
      ? resolutionLoader
      : api?.getEpisodeResolution
    if (typeof loader !== 'function') {
      setLoadState({
        status: 'error',
        contextKey: requestContextKey,
        data: null,
        error: '归并记录读取失败，请稍后重试。',
      })
      return
    }
    setLoadState({ status: 'loading', contextKey: requestContextKey, data: null, error: '' })
    try {
      const result = await loader(requestEvidence.episode_id, scope)
      if (!mountedRef.current || !isCurrentResolutionResponse({
        requestId,
        activeRequestId: requestRef.current,
        contextKey: requestContextKey,
        activeContextKey: contextKeyRef.current,
        sessionKey: requestSessionKey,
        activeSessionKey: sessionKeyRef.current,
        allowed: allowedRef.current,
      })) return
      if (!isResolutionResponseMatchingEvidence(result, requestEvidence)) {
        setLoadState({
          status: 'error',
          contextKey: requestContextKey,
          data: null,
          error: '归并记录响应与当前来源不一致，请重试。',
        })
        return
      }
      setLoadState({ status: 'ready', contextKey: requestContextKey, data: result, error: '' })
    } catch (error) {
      if (!mountedRef.current || !isCurrentResolutionResponse({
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
        error: formatResolutionError(error),
      })
    }
  }

  function toggleResolution() {
    const currentStatus = loadState.contextKey === contextKey ? loadState.status : 'idle'
    const plan = resolutionExpansionPlan({
      expanded,
      allowed: allowedRef.current,
      status: currentStatus,
      loadedContextKey: loadState.contextKey,
      contextKey,
    })
    setExpanded(plan.expanded)
    if (plan.expanded && plan.load) {
      void requestResolution(contextKey, sessionKeyRef.current, evidenceRef.current)
    }
  }

  function retryResolution() {
    if (!allowedRef.current || !episodeId || !scope) return
    void requestResolution(contextKey, sessionKeyRef.current, evidenceRef.current)
  }

  const currentState = loadState.contextKey === contextKey
    ? loadState
    : { status: 'idle', data: null, error: '' }

  return <div className={`graph-resolution-details${expanded ? ' is-open' : ''}`}>
    <button
      type="button"
      className="graph-resolution-toggle"
      aria-expanded={expanded}
      aria-controls={panelId}
      onClick={toggleResolution}
    >归并记录</button>
    {expanded && <div
      id={panelId}
      className="graph-resolution-panel"
      role="region"
      aria-label="归并记录"
    >
      {currentState.status === 'loading' && <p className="graph-resolution-state" role="status">正在读取归并记录…</p>}
      {currentState.status === 'error' && <div className="graph-resolution-error">
        <p role="alert">{currentState.error}</p>
        <button type="button" className="graph-resolution-retry" onClick={retryResolution}>重试</button>
      </div>}
      {currentState.status === 'ready' && currentState.data && <GraphResolutionRecords
        response={currentState.data}
        relation={relation}
      />}
    </div>}
  </div>
}

export default GraphResolutionDetails
