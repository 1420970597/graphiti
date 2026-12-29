import { isRecord } from './api-data.js'
import { formatUserFacingError } from './user-facing-errors.js'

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

const GRAPH_SOURCE_FILE_SHA256 = /^[0-9a-f]{64}$/

function normalizedSourceId(value) {
  if (typeof value !== 'string') return ''
  const trimmed = value.trim()
  return trimmed || ''
}

function validSourceFileSha256(value) {
  return typeof value === 'string' && GRAPH_SOURCE_FILE_SHA256.test(value) ? value : ''
}

export function graphRelationSourceSummary(relation = {}) {
  const rawEvidence = Array.isArray(relation) ? relation : relation?.evidence
  const evidence = Array.isArray(rawEvidence) ? rawEvidence : []
  const fragmentIds = new Set()
  const documentIds = new Set()
  const fileHashes = new Set()
  const episodeSources = new Map()
  const documentFiles = new Map()
  let allEpisodeIdsValid = true
  let allDocumentIdsValid = true
  let allFileHashesValid = true
  let episodesConsistent = true
  let documentsConsistent = true

  for (const item of evidence) {
    const safeItem = item && typeof item === 'object' && !Array.isArray(item) ? item : null
    const episodeId = normalizedSourceId(safeItem?.episode_id)
    const documentId = normalizedSourceId(safeItem?.document_id)
    const fileSha256 = validSourceFileSha256(safeItem?.file_sha256)

    if (!episodeId) {
      allEpisodeIdsValid = false
    } else {
      fragmentIds.add(episodeId)
      if (episodeSources.has(episodeId)) {
        const prior = episodeSources.get(episodeId)
        if (prior.documentId !== documentId || prior.fileSha256 !== fileSha256) {
          episodesConsistent = false
        }
      } else {
        episodeSources.set(episodeId, { documentId, fileSha256 })
      }
    }

    if (!documentId) {
      allDocumentIdsValid = false
    } else {
      documentIds.add(documentId)
      if (fileSha256) {
        if (documentFiles.has(documentId)) {
          if (documentFiles.get(documentId) !== fileSha256) documentsConsistent = false
        } else {
          documentFiles.set(documentId, fileSha256)
        }
      }
    }

    if (!fileSha256) {
      allFileHashesValid = false
    } else {
      fileHashes.add(fileSha256)
    }
  }

  const fileCountVerified = allEpisodeIdsValid
    && allDocumentIdsValid
    && allFileHashesValid
    && episodesConsistent
    && documentsConsistent
  const fragmentCount = fragmentIds.size
  const documentCount = documentIds.size
  const fileCount = fileCountVerified ? fileHashes.size : null

  let label = `${evidence.length} 条来源证据`
  if (allEpisodeIdsValid && episodesConsistent) {
    if (fragmentCount <= 1) {
      label = `${fragmentCount} 条来源证据`
    } else {
      const parts = [`${fragmentCount} 个片段`]
      if (allDocumentIdsValid && documentCount > 0) {
        if (fileCount !== null) {
          if (fileCount === documentCount) {
            parts.push(`${documentCount} 份文档`)
          } else {
            parts.push(`${documentCount} 次登记`, `${fileCount} 份文件`)
          }
        } else {
          parts.push(`${documentCount} 份文档`)
        }
      }
      label = parts.join(' · ')
    }
  }

  return {
    fragmentCount,
    documentCount,
    fileCount,
    label,
  }
}

export function isCurrentGraphSearchRequest({
  requestId,
  activeRequestId,
  sessionEpoch,
  activeSessionEpoch,
  searchKey,
  activeSearchKey,
}) {
  if (requestId !== activeRequestId || sessionEpoch !== activeSessionEpoch) return false
  if (searchKey === undefined || activeSearchKey === undefined) return true
  return searchKey === activeSearchKey
}

// The business graph search API accepts limit 1..25 (default 10); the UI only
// offers bounded choices so a request can never exceed the documented contract.
export const GRAPH_SEARCH_DEFAULT_LIMIT = 10
export const GRAPH_SEARCH_MAX_LIMIT = 25
export const GRAPH_SEARCH_LIMIT_OPTIONS = [
  { value: '10', label: '每页 10 条（默认）' },
  { value: '20', label: '每页 20 条' },
  { value: '25', label: '每页 25 条（上限）' },
]

export function normalizeGraphSearchLimit(value) {
  const numeric = Number(value)
  if (!Number.isInteger(numeric) || numeric < 1) return GRAPH_SEARCH_DEFAULT_LIMIT
  return Math.min(numeric, GRAPH_SEARCH_MAX_LIMIT)
}

export function withGraphSearchLimit(result = {}, limit = GRAPH_SEARCH_DEFAULT_LIMIT) {
  return {
    ...(isRecord(result) ? result : {}),
    search_limit: normalizeGraphSearchLimit(limit),
  }
}

export function graphSearchResultTruncated(result = {}) {
  const source = isRecord(result) ? result : {}
  const relationCount = Array.isArray(source.relations) ? source.relations.length : 0
  return relationCount >= normalizeGraphSearchLimit(source.search_limit)
}

const GRAPH_FILTER_SHORT_ID_LENGTH = 8

function shortGraphLabel(value) {
  const text = normalizeScope(value)
  return text.length > GRAPH_FILTER_SHORT_ID_LENGTH
    ? text.slice(0, GRAPH_FILTER_SHORT_ID_LENGTH)
    : text
}

export function normalizeGraphSearchFilters(input = {}) {
  const source = isRecord(input) ? input : {}
  const relationType = source.relation_type ?? source.relationType
  return {
    entity_uuid: normalizeScope(source.entity_uuid ?? source.entityUuid),
    // Relation names are exact backend identifiers: only blank values are
    // dropped, never surrounding whitespace.
    relation_type: typeof relationType === 'string' && relationType.trim() ? relationType : '',
  }
}

export function graphSearchFilterKey(input = {}) {
  const filters = normalizeGraphSearchFilters(input)
  return JSON.stringify([filters.entity_uuid, filters.relation_type])
}

export function graphSearchSnapshot({ graphScope = '', query = '', filters = {} } = {}) {
  const normalizedFilters = normalizeGraphSearchFilters(filters)
  return {
    graph_scope: normalizeScope(graphScope),
    query: normalizeScope(query),
    filters: normalizedFilters,
    filter_key: graphSearchFilterKey(normalizedFilters),
  }
}

export function graphSearchSnapshotKey(snapshot = {}) {
  const source = isRecord(snapshot) ? snapshot : {}
  return JSON.stringify([
    normalizeScope(source.graph_scope),
    normalizeScope(source.query),
    graphSearchFilterKey(source.filters ?? source),
  ])
}

export function graphSearchFilterDraft(snapshot = {}) {
  const source = isRecord(snapshot) ? snapshot : {}
  const filters = normalizeGraphSearchFilters(source.filters ?? source)
  return {
    entityUuid: filters.entity_uuid,
    relationType: filters.relation_type,
  }
}

export function withGraphSearchFilters(result = {}, filters = {}) {
  const normalizedFilters = normalizeGraphSearchFilters(filters)
  return {
    ...(isRecord(result) ? result : {}),
    filters: normalizedFilters,
    filter_key: graphSearchFilterKey(normalizedFilters),
  }
}

export function graphFilterOptionsFromResult(result = {}) {
  const source = isRecord(result) ? result : {}
  const entities = new Map()
  const relationTypes = new Map()

  function addEntity(uuid, name) {
    const id = normalizeScope(uuid)
    if (!id) return
    const label = normalizeScope(name)
    const existing = entities.get(id)
    if (!existing) {
      entities.set(id, { value: id, label: label || shortGraphLabel(id) })
    } else if (label && existing.label === shortGraphLabel(id)) {
      existing.label = label
    }
  }

  for (const entity of Array.isArray(source.entities) ? source.entities : []) {
    addEntity(entity?.uuid, entity?.name)
  }
  for (const relation of Array.isArray(source.relations) ? source.relations : []) {
    addEntity(relation?.source_node_uuid, relation?.source_name)
    addEntity(relation?.target_node_uuid, relation?.target_name)
    // Relation names are exact backend identifiers: keep surrounding
    // whitespace so distinct names never merge, and skip only blank values.
    const name = typeof relation?.name === 'string' ? relation.name : ''
    if (!name.trim()) continue
    relationTypes.set(name, (relationTypes.get(name) ?? 0) + 1)
  }

  return {
    entities: [...entities.values()].sort(
      (left, right) => left.label.localeCompare(right.label) || left.value.localeCompare(right.value),
    ),
    relationTypes: [...relationTypes.entries()]
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([value, count]) => ({ value, label: `${value} · ${count} 条` })),
  }
}

export function activeGraphFilterLabels(filters = {}) {
  const normalized = normalizeGraphSearchFilters(filters)
  return [
    normalized.entity_uuid ? `实体 ${shortGraphLabel(normalized.entity_uuid)}` : '',
    normalized.relation_type ? `关系类型 ${normalized.relation_type}` : '',
  ].filter(Boolean)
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
  return formatUserFacingError(error, {
    prefix: '图谱检索失败',
    fallback: '请稍后重试；如持续失败，请联系管理员。',
  })
}

function stringField(value) {
  return typeof value === 'string' ? value : ''
}

function stringList(value) {
  return Array.isArray(value) ? value.filter((item) => typeof item === 'string') : []
}

function nonNegativeInteger(value) {
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value)
    return Number.isInteger(parsed) && parsed >= 0 ? parsed : 0
  }
  return Number.isInteger(value) && value >= 0 ? value : 0
}

function normalizeEvidenceReview(value) {
  if (!isRecord(value)) return null
  return {
    ...value,
    status: stringField(value.status),
    note: stringField(value.note),
    reviewer: stringField(value.reviewer),
    updated_at: stringField(value.updated_at),
    history: Array.isArray(value.history) ? value.history.filter(isRecord) : [],
  }
}

// Mutations must use a real relation identifier. A normalized placeholder
// (empty uuid) is display-only and must never reach review or correction APIs.
export function graphRelationMutationId(relation) {
  return typeof relation?.uuid === 'string' ? relation.uuid.trim() : ''
}

export function normalizeGraphRelation(value) {
  if (!isRecord(value)) return null
  return {
    ...value,
    uuid: stringField(value.uuid),
    name: stringField(value.name),
    fact: stringField(value.fact),
    source_name: stringField(value.source_name),
    target_name: stringField(value.target_name),
    source_node_uuid: stringField(value.source_node_uuid),
    target_node_uuid: stringField(value.target_node_uuid),
    evidence: Array.isArray(value.evidence) ? value.evidence.filter(isRecord) : [],
    evidence_review: normalizeEvidenceReview(value.evidence_review),
    fact_truncated: value.fact_truncated === true,
  }
}

export function normalizeGraphEntity(value) {
  if (!isRecord(value)) return null
  return {
    ...value,
    uuid: stringField(value.uuid),
    name: stringField(value.name),
    summary: stringField(value.summary),
    labels: stringList(value.labels),
  }
}

export function normalizeGraphSearchResult(value) {
  const result = isRecord(value) ? value : {}
  return {
    ...result,
    graph_scope: stringField(result.graph_scope),
    query: stringField(result.query),
    relations: Array.isArray(result.relations)
      ? result.relations.map(normalizeGraphRelation).filter(Boolean)
      : [],
    entities: Array.isArray(result.entities)
      ? result.entities.map(normalizeGraphEntity).filter(Boolean)
      : [],
    evidence_count: nonNegativeInteger(result.evidence_count),
    unverified_source_count: nonNegativeInteger(result.unverified_source_count),
    candidate_limit: nonNegativeInteger(result.candidate_limit),
    candidate_limit_reached: result.candidate_limit_reached === true,
  }
}
