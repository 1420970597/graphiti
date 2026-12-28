export const EMPTY_EXTRACTION_PROFILE = {
  schema_version: 1,
  entities: [],
  edges: [],
  edge_type_map: [],
  custom_extraction_instructions: '',
}

export const EXTRACTION_PROFILE_HASH_PREVIEW_LENGTH = 12

export function normalizeExtractionProfileScope(scope) {
  return typeof scope === 'string' ? scope.trim() : ''
}

export function createEmptyExtractionProfileDraft(scope = '') {
  return {
    scope: normalizeExtractionProfileScope(scope),
    schemaVersion: '1',
    entities: '',
    edges: '',
    edgeTypeMap: '',
    instructions: EMPTY_EXTRACTION_PROFILE.custom_extraction_instructions,
  }
}

export function createExtractionProfileDraft(profile, scope = '') {
  if (!profile) return createEmptyExtractionProfileDraft(scope)
  return {
    scope: normalizeExtractionProfileScope(scope),
    schemaVersion: String(profile.schema_version ?? 1),
    entities: JSON.stringify(profile.entities ?? [], null, 2),
    edges: JSON.stringify(profile.edges ?? [], null, 2),
    edgeTypeMap: JSON.stringify(profile.edge_type_map ?? [], null, 2),
    instructions: profile.custom_extraction_instructions ?? '',
  }
}

export function shortenExtractionProfileHash(
  value,
  length = EXTRACTION_PROFILE_HASH_PREVIEW_LENGTH,
) {
  const hash = typeof value === 'string' ? value.trim() : ''
  if (!hash) return ''
  const previewLength = Number.isInteger(length) && length > 0
    ? length
    : EXTRACTION_PROFILE_HASH_PREVIEW_LENGTH
  return hash.length > previewLength ? `${hash.slice(0, previewLength)}…` : hash
}

export function summarizeExtractionProfile(profile) {
  const safeProfile = profile && typeof profile === 'object' && !Array.isArray(profile)
    ? profile
    : null
  const entities = Array.isArray(safeProfile?.entities) ? safeProfile.entities : []
  const edges = Array.isArray(safeProfile?.edges) ? safeProfile.edges : []
  const edgeTypeMap = Array.isArray(safeProfile?.edge_type_map) ? safeProfile.edge_type_map : []
  const instructions = typeof safeProfile?.custom_extraction_instructions === 'string'
    ? safeProfile.custom_extraction_instructions.trim()
    : ''
  return {
    hasProfile: Boolean(safeProfile),
    entityTypeCount: entities.length,
    edgeTypeCount: edges.length,
    edgeTypeMapCount: edgeTypeMap.length,
    hasInstructions: Boolean(instructions),
    isEmpty: !safeProfile || (entities.length === 0 && edges.length === 0 && !instructions),
  }
}

export async function copyExtractionProfileHash(
  hash,
  clipboard = globalThis.navigator?.clipboard,
) {
  const fullHash = typeof hash === 'string' ? hash.trim() : ''
  if (!fullHash) throw new Error('缺少可复制的 SHA-256 哈希。')
  if (!clipboard || typeof clipboard.writeText !== 'function') {
    throw new Error('当前环境不支持剪贴板写入。')
  }
  await clipboard.writeText(fullHash)
}

export function extractionProfileCopyContextKey({
  scope = '',
  version = '',
  sha256 = '',
  sessionKey = '',
} = {}) {
  return JSON.stringify([
    normalizeExtractionProfileScope(scope),
    version ?? '',
    typeof sha256 === 'string' ? sha256.trim() : '',
    typeof sessionKey === 'string' ? sessionKey : '',
  ])
}

export function isCurrentExtractionProfileRequest(
  scope,
  currentScope,
  requestId,
  activeRequestId,
  sessionEpoch,
  activeSessionEpoch,
) {
  const requestedScope = normalizeExtractionProfileScope(scope)
  if (!requestedScope || requestedScope !== normalizeExtractionProfileScope(currentScope)) return false
  if (requestId !== activeRequestId) return false
  if (sessionEpoch !== undefined && sessionEpoch !== activeSessionEpoch) return false
  return true
}

export function isExtractionProfileMetaCurrent(meta, scope) {
  const currentScope = normalizeExtractionProfileScope(scope)
  return Boolean(
    currentScope
    && meta
    && typeof meta === 'object'
    && meta.scope === currentScope,
  )
}

export function isExtractionProfileDraftCurrent(draft, scope) {
  const currentScope = normalizeExtractionProfileScope(scope)
  return Boolean(
    currentScope
    && draft
    && typeof draft === 'object'
    && draft.scope === currentScope,
  )
}

export function resolveExtractionProfileSubmitBlocker({
  scope,
  currentScope,
  meta,
  draft,
  loading = false,
  saving = false,
  canWrite = true,
} = {}) {
  const normalizedScope = normalizeExtractionProfileScope(scope)
  if (!canWrite) return '当前账号无图谱抽取配置修改权限。'
  if (!normalizedScope) return '请先填写图谱范围。'
  if (normalizedScope !== normalizeExtractionProfileScope(currentScope)) {
    return '当前图谱范围已变更，请刷新后重试。'
  }
  if (!isExtractionProfileMetaCurrent(meta, normalizedScope)) {
    return '当前图谱范围的抽取配置尚未加载完成，请刷新后重试。'
  }
  if (meta.locked) return '该图谱范围的抽取配置已锁定，不能创建新版本。'
  if (!isExtractionProfileDraftCurrent(draft, normalizedScope)) {
    return '当前图谱范围的抽取配置草稿已变更，请刷新后重试。'
  }
  if (loading) return '当前图谱范围的抽取配置正在加载，请稍候。'
  if (saving) return '当前图谱范围的抽取配置正在保存，请稍候。'
  return ''
}

export function getExtractionProfileSave(saves, scope) {
  const normalizedScope = normalizeExtractionProfileScope(scope)
  if (!normalizedScope) return null
  if (saves instanceof Map) return saves.get(normalizedScope) ?? null
  if (saves && typeof saves === 'object' && Object.hasOwn(saves, normalizedScope)) {
    return saves[normalizedScope] ?? null
  }
  return null
}

export function isExtractionProfileSaving(saves, scope, session) {
  const entry = getExtractionProfileSave(saves, scope)
  return Boolean(entry && entry.session === session)
}

export function beginExtractionProfileSave(saves, { scope, session, requestId } = {}) {
  if (!(saves instanceof Map)) return false
  const normalizedScope = normalizeExtractionProfileScope(scope)
  if (!normalizedScope) return false
  if (isExtractionProfileSaving(saves, normalizedScope, session)) return false
  saves.set(normalizedScope, { session, requestId })
  return true
}

export function finishExtractionProfileSave(saves, { scope, session, requestId } = {}) {
  const normalizedScope = normalizeExtractionProfileScope(scope)
  const entry = getExtractionProfileSave(saves, normalizedScope)
  if (!entry || entry.session !== session || entry.requestId !== requestId) return false
  if (saves instanceof Map) saves.delete(normalizedScope)
  else delete saves[normalizedScope]
  return true
}

export function getExtractionProfileError(errors, scope) {
  const normalizedScope = typeof scope === 'string' ? scope.trim() : ''
  if (errors instanceof Map) return errors.get(normalizedScope) ?? ''
  if (errors && typeof errors === 'object' && Object.hasOwn(errors, normalizedScope)) {
    return errors[normalizedScope] ?? ''
  }
  return ''
}

export function withExtractionProfileError(errors, scope, message) {
  const normalizedScope = typeof scope === 'string' ? scope.trim() : ''
  const next = errors instanceof Map ? new Map(errors) : new Map()
  if (message) next.set(normalizedScope, message)
  else next.delete(normalizedScope)
  return next
}

export function prepareExtractionProfileSubmit({
  saves,
  scope,
  session,
  requestId,
  currentScope,
  meta,
  draft,
  loading = false,
  canWrite = true,
} = {}) {
  const blocker = resolveExtractionProfileSubmitBlocker({
    scope,
    currentScope,
    meta,
    draft,
    loading,
    saving: isExtractionProfileSaving(saves, scope, session),
    canWrite,
  })
  if (blocker) return { started: false, blocker }
  if (!beginExtractionProfileSave(saves, { scope, session, requestId })) {
    return { started: false, blocker: '当前图谱范围的抽取配置正在保存，请稍候。' }
  }
  return { started: true, blocker: '' }
}

function extractionProfileVersion(meta) {
  if (meta?.version === null || meta?.version === undefined || meta?.version === '') return -1
  const version = Number(meta.version)
  return Number.isFinite(version) ? version : -1
}

export function compareExtractionProfileMeta(current, next) {
  const currentVersion = extractionProfileVersion(current)
  const nextVersion = extractionProfileVersion(next)
  if (nextVersion !== currentVersion) return nextVersion > currentVersion ? 1 : -1
  const currentHash = typeof current?.sha256 === 'string' ? current.sha256.trim() : ''
  const nextHash = typeof next?.sha256 === 'string' ? next.sha256.trim() : ''
  if (currentHash === nextHash) return 0
  if (!currentHash) return 1
  return -1
}

export function shouldApplyExtractionProfileMeta(currentMeta, nextMeta, scope) {
  if (!isExtractionProfileMetaCurrent(currentMeta, scope)) return true
  return compareExtractionProfileMeta(currentMeta, nextMeta) >= 0
}

export function resolveExtractionProfileSaveSettlement({
  currentMeta = null,
  bound = null,
  scope = '',
} = {}) {
  const normalizedScope = normalizeExtractionProfileScope(scope)
  if (!bound) {
    // An unusable save response must not invalidate a read that is still in
    // flight; otherwise that read can never clear loading for the scope.
    return {
      apply: false,
      invalidateRead: false,
      error: '保存响应格式无效，请刷新后确认当前版本。',
    }
  }
  if (!shouldApplyExtractionProfileMeta(currentMeta, bound.meta, normalizedScope)) {
    return { apply: false, invalidateRead: true, error: '' }
  }
  return { apply: true, invalidateRead: true, error: '' }
}

export function normalizeExtractionProfileResponse(response) {
  const hasCanonicalProfile = response && Object.hasOwn(response, 'profile')
  const raw = hasCanonicalProfile
    ? response.profile
    : response?.current_profile ?? response?.pinned_profile ?? response?.current ?? response
  if (raw === null) {
    return {
      profile: null,
      version: response?.version ?? null,
      sha256: response?.sha256 ?? null,
      pinned: response?.pinned ?? false,
      locked: response?.locked ?? false,
      history: response?.history ?? [],
      created_at: response?.created_at ?? null,
    }
  }
  const profile = raw?.definition ?? raw?.payload ?? raw
  if (!profile || typeof profile !== 'object' || Array.isArray(profile)) return null

  return {
    profile: {
      schema_version: profile.schema_version ?? 1,
      entities: Array.isArray(profile.entities) ? profile.entities : [],
      edges: Array.isArray(profile.edges) ? profile.edges : [],
      edge_type_map: Array.isArray(profile.edge_type_map) ? profile.edge_type_map : [],
      custom_extraction_instructions: profile.custom_extraction_instructions ?? '',
    },
    version: response?.version ?? raw?.version ?? null,
    sha256: response?.sha256 ?? raw?.sha256 ?? null,
    pinned: response?.pinned ?? raw?.pinned ?? false,
    locked: response?.locked ?? raw?.locked ?? false,
    history: response?.history ?? raw?.history ?? [],
    created_at: response?.created_at ?? raw?.created_at ?? null,
  }
}

export function bindExtractionProfileResponse(response, scope) {
  const boundScope = normalizeExtractionProfileScope(scope)
  if (!boundScope) return null
  const normalized = normalizeExtractionProfileResponse(response)
  if (!normalized) return null
  return {
    meta: { ...normalized, scope: boundScope },
    draft: createExtractionProfileDraft(normalized.profile, boundScope),
  }
}

export function resolveExtractionProfileView({
  graphScope = '',
  meta = null,
  draft = null,
  state = null,
  saving = false,
  savingScope = '',
  error = '',
  errorScope = '',
  canWrite = true,
} = {}) {
  const scope = normalizeExtractionProfileScope(graphScope)
  const currentMeta = isExtractionProfileMetaCurrent(meta, scope) ? meta : null
  const draftCurrent = Boolean(currentMeta) && isExtractionProfileDraftCurrent(draft, scope)
  const currentDraft = draftCurrent ? draft : createEmptyExtractionProfileDraft(scope)
  const currentState = state && state.scope === scope
    ? state
    : { scope, loading: false, error: '' }
  const currentSaving = Boolean(saving && savingScope === scope)
  const currentError = errorScope === scope ? error : ''
  const ready = Boolean(currentMeta) && draftCurrent
  const submitBlocker = resolveExtractionProfileSubmitBlocker({
    scope,
    currentScope: scope,
    meta: currentMeta,
    draft: currentDraft,
    loading: Boolean(currentState.loading),
    saving: currentSaving,
    canWrite,
  })
  return {
    scope,
    meta: currentMeta,
    draft: currentDraft,
    state: currentState,
    saving: currentSaving,
    error: currentError,
    ready,
    locked: Boolean(currentMeta?.locked),
    canSubmit: !submitBlocker,
    submitBlocker,
  }
}

export function parseExtractionProfileDraft(draft) {
  const parseArray = (value, label) => {
    if (!value.trim()) return []
    let parsed
    try {
      parsed = JSON.parse(value)
    } catch {
      throw new Error(`${label}必须是有效 JSON。`)
    }
    if (!Array.isArray(parsed)) throw new Error(`${label}必须是 JSON 数组。`)
    return parsed
  }

  const schemaVersion = Number(draft.schemaVersion)
  if (schemaVersion !== 1) {
    throw new Error('当前仅支持配置结构版本 1。')
  }

  const entities = parseArray(draft.entities, '实体类型')
  const edges = parseArray(draft.edges, '关系类型')
  const edgeTypeMap = parseArray(draft.edgeTypeMap, '端点关系映射')
  const instructions = draft.instructions.trim()
  if (entities.length === 0 && edges.length === 0 && !instructions) {
    throw new Error('至少配置一种实体类型、关系类型或抽取指令。')
  }

  return {
    schema_version: schemaVersion,
    entities,
    edges,
    edge_type_map: edgeTypeMap,
    custom_extraction_instructions: instructions,
  }
}
