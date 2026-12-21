function normalizeScope(value) {
  return String(value ?? '').trim()
}

function canAccessAllScopes(identity) {
  const roles = Array.isArray(identity?.roles) ? identity.roles : []
  return roles.some((role) => role === 'data_admin' || role === 'system_admin')
}

function authorizedDocuments(documents, identity) {
  const items = Array.isArray(documents) ? documents : []
  if (!identity || canAccessAllScopes(identity)) return items
  const graphScopes = Array.isArray(identity.graph_scopes) ? identity.graph_scopes : []
  const corpusIds = Array.isArray(identity.corpus_ids) ? identity.corpus_ids : []
  return items.filter((document) => (
    graphScopes.includes(document?.group_id) && corpusIds.includes(document?.corpus_id)
  ))
}

export function deriveGraphScopeOptions(documents = [], identity = null) {
  const ingested = []
  const remaining = []
  const seen = new Set()

  function add(target, rawScope) {
    const scope = normalizeScope(rawScope)
    if (!scope || seen.has(scope)) return
    seen.add(scope)
    target.push(scope)
  }

  const allowedDocuments = authorizedDocuments(documents, identity)
  for (const document of allowedDocuments) {
    if (normalizeScope(document?.ingest_status) === 'completed') add(ingested, document?.group_id)
  }
  for (const document of allowedDocuments) add(remaining, document?.group_id)

  const assignedScopes = Array.isArray(identity?.graph_scopes)
    ? [...identity.graph_scopes].map(normalizeScope).filter(Boolean).sort((left, right) => left.localeCompare(right))
    : []
  for (const scope of assignedScopes) add(remaining, scope)

  return [
    ...ingested.map((scope) => ({ value: scope, ingested: true })),
    ...remaining.map((scope) => ({ value: scope, ingested: false })),
  ]
}

export function graphScopeOptionLabel(option) {
  const scope = normalizeScope(option?.value)
  return option?.ingested ? `${scope}（已入图）` : scope
}

export function selectGraphScope({
  currentScope = '',
  options = [],
  manuallySelected = false,
  documentsLoading = false,
} = {}) {
  const current = normalizeScope(currentScope)
  if (manuallySelected) return current
  if (current) return current
  if (documentsLoading) return ''
  const preferred = options.find((option) => option?.ingested) ?? options[0]
  return normalizeScope(preferred?.value)
}

export const GRAPH_RETRIEVAL_SCORE_ROLES = ['data_admin', 'system_admin']
export const GRAPH_RETRIEVAL_NOTICE = '仅用于本次检索排序，不代替人工复核'

export function canViewGraphRetrievalScore(roles = []) {
  const safeRoles = Array.isArray(roles) ? roles : []
  return GRAPH_RETRIEVAL_SCORE_ROLES.some((role) => safeRoles.includes(role))
}

export function graphRelationRetrievalRank(relation = {}, visibleIndex = -1) {
  const rank = relation?.retrieval_rank
  if (Number.isInteger(rank) && rank >= 1) return rank
  return Number.isInteger(visibleIndex) && visibleIndex >= 0 ? visibleIndex + 1 : null
}

export function graphRelationRrfScore(relation = {}, roles = []) {
  if (!canViewGraphRetrievalScore(roles)) return null
  const score = relation?.rrf_score
  if (typeof score !== 'number' || !Number.isFinite(score) || score <= 0) return null
  return score
}

export function formatGraphRelationRrfScore(score) {
  if (typeof score !== 'number' || !Number.isFinite(score) || score <= 0) return ''
  return String(score)
}

export function graphRelationRetrievalMeta(relation = {}, visibleIndex = -1, roles = []) {
  const rank = graphRelationRetrievalRank(relation, visibleIndex)
  const score = graphRelationRrfScore(relation, roles)
  const formattedScore = formatGraphRelationRrfScore(score)
  return {
    rank,
    rankLabel: rank === null ? '' : `第 ${rank} 名`,
    score,
    scoreLabel: formattedScore ? `RRF 排序分 ${formattedScore}` : '',
  }
}

export function isCurrentGraphSearchRequest({
  requestId,
  activeRequestId,
  sessionEpoch,
  activeSessionEpoch,
}) {
  return requestId === activeRequestId && sessionEpoch === activeSessionEpoch
}

const UNAVAILABLE_PATTERNS = [
  'graph search failed',
  'failed to fetch',
  'fetch failed',
  'networkerror',
  'load failed',
  'network request failed',
  'service unavailable',
  'bad gateway',
  'gateway timeout',
]

export function formatGraphSearchError(error) {
  const message = normalizeScope(error?.message ?? error)
  const normalized = message.toLocaleLowerCase()
  if (!message) return '图谱检索暂时失败，请稍后重试。'
  if (
    UNAVAILABLE_PATTERNS.some((pattern) => normalized.includes(pattern))
    || /请求失败 \((500|502|503|504)\)/.test(normalized)
    || /\b(502|503|504)\b/.test(normalized)
  ) {
    return '图谱服务暂不可用，请稍后重试。'
  }
  if (
    normalized.includes('business login required')
    || normalized.includes('session is invalid')
    || normalized.includes('请求失败 (401)')
  ) {
    return '登录已失效，请重新登录。'
  }
  if (
    normalized.includes('graph scope is not assigned')
    || normalized.includes('insufficient business role')
    || normalized.includes('请求失败 (403)')
  ) {
    return '当前账号无权访问该图谱范围。'
  }
  if (message.includes('图谱')) return message
  return `图谱检索失败：${message}`
}
