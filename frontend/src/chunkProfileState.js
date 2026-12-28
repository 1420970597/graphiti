export const LEGACY_CHUNK_STRATEGY_VERSION = 'unversioned-legacy'
export const DEFAULT_CHUNK_STRATEGY_VERSION = 'recursive-boundaries-v3'
export const CHUNK_STRATEGY_VERSIONS = [
  DEFAULT_CHUNK_STRATEGY_VERSION,
  'recursive-sentence-first-v2',
  'recursive-boundaries-v2',
  'recursive-sentence-first-v1',
]
export const CHUNK_STRATEGY_OPTIONS = [
  { value: DEFAULT_CHUNK_STRATEGY_VERSION, label: '换行优先（段落 → 换行 → 句末）' },
  { value: 'recursive-sentence-first-v2', label: '句末优先（段落 → 句末 → 换行）' },
  { value: 'recursive-boundaries-v2', label: '换行优先（段落 → 换行 → 句末，旧版）' },
  { value: 'recursive-sentence-first-v1', label: '句末优先（段落 → 句末 → 换行，旧版）' },
]
export const CHUNK_PROFILE_NUMERIC_FIELDS = [
  'chunk_min_characters',
  'chunk_max_characters',
  'chunk_overlap_characters',
]

export function isAllowedChunkStrategyVersion(value) {
  return typeof value === 'string' && CHUNK_STRATEGY_VERSIONS.includes(value.trim())
}

export function normalizeChunkStrategyVersion(value, fallback = DEFAULT_CHUNK_STRATEGY_VERSION) {
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (CHUNK_STRATEGY_VERSIONS.includes(trimmed)) return trimmed
  }
  const normalizedFallback = typeof fallback === 'string' ? fallback.trim() : ''
  return CHUNK_STRATEGY_VERSIONS.includes(normalizedFallback)
    ? normalizedFallback
    : DEFAULT_CHUNK_STRATEGY_VERSION
}

export function resolveInitialChunkStrategyVersion(savedVersion) {
  return normalizeChunkStrategyVersion(savedVersion, DEFAULT_CHUNK_STRATEGY_VERSION)
}

function parseIntegerValue(value) {
  if (typeof value === 'number') return Number.isInteger(value) ? value : null
  if (typeof value !== 'string' || value.trim() === '') return null
  const parsed = Number(value.trim())
  return Number.isInteger(parsed) ? parsed : null
}

export function parseChunkProfileForm(input = {}) {
  const source = input && typeof input === 'object' ? input : {}
  const version = source.chunking_strategy_version
  if (!isAllowedChunkStrategyVersion(version)) return null
  const chunkMin = parseIntegerValue(source.chunk_min_characters)
  const chunkMax = parseIntegerValue(source.chunk_max_characters)
  const chunkOverlap = parseIntegerValue(source.chunk_overlap_characters)
  if (chunkMin === null || chunkMax === null || chunkOverlap === null) return null
  if (chunkMin < 0 || chunkMin > 32_000) return null
  if (chunkMax < 256 || chunkMax > 32_000) return null
  if (chunkOverlap < 0 || chunkOverlap > 16_000) return null
  if (chunkMin + chunkOverlap >= chunkMax) return null
  return {
    chunk_min_characters: chunkMin,
    chunk_max_characters: chunkMax,
    chunk_overlap_characters: chunkOverlap,
    chunking_strategy_version: version.trim(),
  }
}

export function buildChunkProfileRequest(input = {}) {
  return parseChunkProfileForm(input)
}

export function chunkProfileRequestKey(input = {}) {
  const request = parseChunkProfileForm(input)
  if (!request) return ''
  return JSON.stringify([
    request.chunking_strategy_version,
    request.chunk_min_characters,
    request.chunk_max_characters,
    request.chunk_overlap_characters,
  ])
}

function hasSignature(value) {
  return typeof value === 'string' && /^[0-9a-f]{64}$/.test(value)
}

function normalizeScopeId(value) {
  return typeof value === 'string' && value.trim() !== '' ? value : ''
}

export function isValidChunkPreviewResponse(preview, request) {
  if (!preview || typeof preview !== 'object') return false
  const requested = parseChunkProfileForm(request)
  if (!requested) return false
  const version = preview.chunking_strategy_version
  if (typeof version !== 'string' || !isAllowedChunkStrategyVersion(version)) return false
  if (version.trim() !== requested.chunking_strategy_version) return false
  for (const field of CHUNK_PROFILE_NUMERIC_FIELDS) {
    if (!Number.isInteger(preview[field]) || preview[field] !== requested[field]) return false
  }
  if (!hasSignature(preview.source_blocks_sha256)) return false
  if (!hasSignature(preview.preview_sha256)) return false
  if (!Array.isArray(preview.chunks)) return false
  return true
}

function chunksMatchContext(chunks, profile, documentId, corpusId, groupId) {
  if (!Array.isArray(chunks)) return false
  const seenChunkIds = new Set()
  for (let index = 0; index < chunks.length; index += 1) {
    const chunk = chunks[index]
    if (!chunk || typeof chunk !== 'object') return false
    if (chunk.document_id !== documentId) return false
    if (chunk.corpus_id !== corpusId) return false
    if (chunk.group_id !== groupId) return false
    if (chunk.chunking_strategy_version !== profile.chunking_strategy_version) return false
    if (!Number.isInteger(chunk.sequence) || chunk.sequence !== index) return false
    if (typeof chunk.chunk_id !== 'string' || chunk.chunk_id.trim() === '') return false
    if (seenChunkIds.has(chunk.chunk_id)) return false
    seenChunkIds.add(chunk.chunk_id)
  }
  return true
}

export function createChunkPreviewContext({
  preview,
  request,
  sourceSnapshot,
  profileSnapshot,
  documentId,
  corpusId,
  groupId,
} = {}) {
  if (!isValidChunkPreviewResponse(preview, request)) return null
  const profile = parseChunkProfileForm(request)
  const normalizedDocumentId = normalizeScopeId(documentId)
  const normalizedCorpusId = normalizeScopeId(corpusId)
  const normalizedGroupId = normalizeScopeId(groupId)
  if (!normalizedDocumentId || !normalizedCorpusId || !normalizedGroupId) return null
  if (!chunksMatchContext(
    preview.chunks,
    profile,
    normalizedDocumentId,
    normalizedCorpusId,
    normalizedGroupId,
  )) return null
  return {
    profile,
    sourceSnapshot,
    profileSnapshot,
    documentId: normalizedDocumentId,
    corpusId: normalizedCorpusId,
    groupId: normalizedGroupId,
    source_blocks_sha256: preview.source_blocks_sha256,
    preview_sha256: preview.preview_sha256,
    chunks: preview.chunks,
  }
}

export function isChunkPreviewApplicable({
  preview,
  context,
  request,
  sourceSnapshot,
  profileSnapshot,
  documentId,
  corpusId,
  groupId,
} = {}) {
  if (!context || !preview || typeof preview !== 'object') return false
  const currentRequest = parseChunkProfileForm(request)
  if (!currentRequest || !context.profile) return false
  for (const field of CHUNK_PROFILE_NUMERIC_FIELDS) {
    if (context.profile[field] !== currentRequest[field]) return false
    if (preview[field] !== currentRequest[field]) return false
  }
  if (context.profile.chunking_strategy_version !== currentRequest.chunking_strategy_version) return false
  if (preview.chunking_strategy_version !== currentRequest.chunking_strategy_version) return false
  if (context.sourceSnapshot !== sourceSnapshot) return false
  if (context.profileSnapshot !== profileSnapshot) return false
  if (context.documentId !== normalizeScopeId(documentId)) return false
  if (context.corpusId !== normalizeScopeId(corpusId)) return false
  if (context.groupId !== normalizeScopeId(groupId)) return false
  if (context.source_blocks_sha256 !== preview.source_blocks_sha256) return false
  if (context.preview_sha256 !== preview.preview_sha256) return false
  if (!Array.isArray(preview.chunks) || preview.chunks !== context.chunks) return false
  return true
}

export function buildChunkProfileApplyPayload({
  preview,
  context,
  request,
  sourceSnapshot,
  profileSnapshot,
  documentId,
  corpusId,
  groupId,
} = {}) {
  if (!isChunkPreviewApplicable({
    preview,
    context,
    request,
    sourceSnapshot,
    profileSnapshot,
    documentId,
    corpusId,
    groupId,
  })) {
    return null
  }
  const requested = parseChunkProfileForm(request)
  return {
    chunk_min_characters: requested.chunk_min_characters,
    chunk_max_characters: requested.chunk_max_characters,
    chunk_overlap_characters: requested.chunk_overlap_characters,
    chunking_strategy_version: requested.chunking_strategy_version,
    source_blocks_sha256: context.source_blocks_sha256,
    preview_sha256: context.preview_sha256,
  }
}

export function preserveChunkProfileWrite(state) {
  return state.operation === 'apply'
    ? state
    : { loading: false, operation: '', error: '' }
}

export function isCurrentChunkProfileRequest({
  requestId,
  latestRequestId,
  sourceSnapshot,
  latestSourceSnapshot,
  profileSnapshot,
  latestProfileSnapshot,
}) {
  return requestId === latestRequestId
    && sourceSnapshot === latestSourceSnapshot
    && (profileSnapshot === undefined || profileSnapshot === latestProfileSnapshot)
}
