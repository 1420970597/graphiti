export const EMPTY_EXTRACTION_PROFILE = {
  schema_version: 1,
  entities: [],
  edges: [],
  edge_type_map: [],
  custom_extraction_instructions: '',
}

export function isCurrentExtractionProfileRequest(scope, currentScope, requestId, activeRequestId) {
  return scope.trim() === currentScope.trim() && requestId === activeRequestId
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
