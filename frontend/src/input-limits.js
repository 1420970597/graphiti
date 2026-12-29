// Client-side mirrors of the business API's request bounds. The server stays
// authoritative: these helpers only keep the UI from submitting values the
// API would reject, and never truncate what the user entered.
//
// Sources:
// - server/graph_service/business/auth_router.py (login, user create/update)
// - server/graph_service/business/identity.py (username and scope assignment)
// - server/graph_service/business/request_limits.py (generation, rubric)
// - server/graph_service/business/graph_router.py (graph search)
// - server/graph_service/business/graph_extraction_profiles.py (profile JSON)
// - server/graph_service/business/documents_router.py (document search)
// - server/graph_service/business/generation_router.py (sample search)

// Mirrors identity.USERNAME_MIN_LENGTH/USERNAME_MAX_LENGTH, which validate_new_username
// applies after NFKC normalization and stripping. The server accepts non-ASCII names
// (only control, format, surrogate, private-use and unassigned code points are refused).
export const USERNAME_MIN_LENGTH = 3
export const USERNAME_MAX_LENGTH = 64
export const PASSWORD_MIN_LENGTH = 12
export const PASSWORD_MAX_LENGTH = 1024

export const USER_SCOPE_MAX_ENTRIES = 100
export const USER_SCOPE_ENTRY_MAX_LENGTH = 200
// Longest displayable comma-separated assignment: every entry at its own cap
// plus the ", " separators.
export const USER_SCOPE_INPUT_MAX_LENGTH = USER_SCOPE_MAX_ENTRIES * USER_SCOPE_ENTRY_MAX_LENGTH
  + (USER_SCOPE_MAX_ENTRIES - 1) * 2

export const COVERAGE_GOAL_MAX_ENTRIES = 30
export const COVERAGE_GOAL_MAX_LENGTH = 2_000
export const COVERAGE_GOALS_MAX_BYTES = 64 * 1024
// Every character is at least one UTF-8 byte, so text with more UTF-16 code
// units than the byte cap can never be accepted. Native maxlength counts UTF-16
// code units, and a string never has more UTF-16 code units than UTF-8 bytes
// (an astral character is 2 units but 4 bytes), so this cap never blocks a
// value the byte check would accept.
export const COVERAGE_GOALS_TEXTAREA_MAX_LENGTH = COVERAGE_GOALS_MAX_BYTES

export const RUBRIC_VERSION_MAX_LENGTH = 100
export const RUBRIC_JSON_MAX_BYTES = 64 * 1024
export const RUBRIC_JSON_MAX_DEPTH = 6
export const RUBRIC_JSON_MAX_NODES = 5_000

// Mirrors request_limits.MAX_SCENARIO_JSON_* and the aggregate force/stage
// byte budgets. The scenario editor uses these to reject unsafe JSON before
// recursively rendering it, while the server remains authoritative.
export const SCENARIO_JSON_MAX_BYTES = 256 * 1024
export const SCENARIO_JSON_MAX_DEPTH = 10
export const SCENARIO_JSON_MAX_NODES = 20_000
export const SCENARIO_FORCES_MAX_BYTES = 1024 * 1024
export const SCENARIO_STAGES_MAX_BYTES = 1024 * 1024

export const CANDIDATE_ID_MAX_LENGTH = 200
export const CANDIDATE_ANSWER_MAX_LENGTH = 50_000

export const GRAPH_SEARCH_QUERY_MAX_LENGTH = 2_000
export const GRAPH_SEARCH_FILTER_MAX_LENGTH = 500
export const GRAPH_SCOPE_MAX_LENGTH = 200

export const DOCUMENT_SEARCH_MAX_LENGTH = 200
export const SAMPLE_SEARCH_MAX_LENGTH = 500
// The scenario list search has no server-side bound today; the longest
// searchable field is the 2000-character description, so a longer term cannot
// match anything. Keep the UI bounded until the API declares its own limit.
export const SCENARIO_SEARCH_MAX_LENGTH = 2_000

export const EXTRACTION_INSTRUCTIONS_MAX_LENGTH = 8_000
export const EXTRACTION_ENTITY_TYPES_MAX = 64
export const EXTRACTION_EDGE_TYPES_MAX = 64
export const EXTRACTION_EDGE_TYPE_MAPS_MAX = 256
export const EXTRACTION_PROPERTIES_MAX = 64
export const EXTRACTION_IDENTITY_PROPERTIES_MAX = 16
export const EXTRACTION_TYPE_NAME_MAX_LENGTH = 64
export const EXTRACTION_TYPE_DESCRIPTION_MAX_LENGTH = 2_000
export const EXTRACTION_PROPERTY_DESCRIPTION_MAX_LENGTH = 1_000
export const EXTRACTION_EDGE_TYPES_PER_MAP_MAX = 64

// The business web front end is served by nginx, whose default request-line
// buffer is 8 KiB (large_client_header_buffers 4 8k). Refuse to build a longer
// URL so an oversized search becomes a readable error instead of HTTP 414.
export const MAX_REQUEST_PATH_LENGTH = 7_500

// Pydantic/Python max_length counts Unicode code points; String.length counts
// UTF-16 units and would reject an astral character twice as early.
export function unicodeLength(value) {
  return [...String(value ?? '')].length
}

export function utf8ByteLength(value) {
  let bytes = 0
  for (const character of String(value ?? '')) {
    const code = character.codePointAt(0)
    if (code <= 0x7f) bytes += 1
    else if (code <= 0x7ff) bytes += 2
    else if (code <= 0xffff) bytes += 3
    else bytes += 4
  }
  return bytes
}

// Native maxlength/minlength count UTF-16 code units while Pydantic counts
// Unicode code points: an astral character such as an emoji is one code point
// but two UTF-16 code units. A native bound of twice the server limit therefore
// never rejects a value the server accepts; textLimitError stays authoritative
// for the real code-point limit.
export function nativeMaxLength(codePointLimit) {
  return codePointLimit * 2
}

export function textLimitError(value, { label, min = 0, max = 0 } = {}) {
  const length = unicodeLength(value)
  // Keep a space between a Latin-ending label and the Chinese sentence.
  const name = /[0-9A-Za-z]$/.test(label ?? '') ? `${label} ` : label
  if (min > 0 && length < min) return `${name}至少 ${min} 个字符，当前 ${length} 个字符。`
  if (max > 0 && length > max) return `${name}最多 ${max} 个字符，当前 ${length} 个字符。`
  return ''
}

export function scoringCandidatesLimitError(candidates = []) {
  const entries = Array.isArray(candidates) ? candidates : []
  for (const [index, candidate] of entries.entries()) {
    const prefix = `候选 ${index + 1}`
    const error = textLimitError(candidate?.completion_id, { label: `${prefix} ID`, max: CANDIDATE_ID_MAX_LENGTH })
      || textLimitError(candidate?.answer, { label: `${prefix} 答案`, max: CANDIDATE_ANSWER_MAX_LENGTH })
      || textLimitError(candidate?.think, { label: `${prefix} think`, max: CANDIDATE_ANSWER_MAX_LENGTH })
    if (error) return error
  }
  return ''
}

function jsonScalarByteLength(value) {
  const encoded = JSON.stringify(value)
  if (encoded === undefined) throw new Error('值不是有效 JSON。')
  return utf8ByteLength(encoded)
}

function jsonContainerDepth(value) {
  if (Array.isArray(value)) {
    return 1 + value.reduce((depth, item) => Math.max(depth, jsonContainerDepth(item)), 0)
  }
  if (value !== null && typeof value === 'object') {
    return 1 + Object.values(value).reduce(
      (depth, item) => Math.max(depth, jsonContainerDepth(item)),
      0,
    )
  }
  return 0
}

// Mirrors request_limits._measure_json: compact UTF-8 JSON, containers only
// for depth, and every value (not object key) counted as a node. Python and
// JavaScript format a few numbers differently, so treat this as an advisory
// pre-check and leave the server as the final validator.
export function measureJsonValue(value) {
  let nodes = 0
  function measure(item) {
    nodes += 1
    if (Array.isArray(item)) {
      let total = 2
      item.forEach((entry, index) => {
        if (index) total += 1
        total += measure(entry)
      })
      return total
    }
    if (item !== null && typeof item === 'object') {
      let total = 2
      Object.entries(item).forEach(([key, entry], index) => {
        if (index) total += 1
        total += jsonScalarByteLength(key) + 1
        total += measure(entry)
      })
      return total
    }
    return jsonScalarByteLength(item)
  }
  return {
    bytes: measure(value),
    depth: jsonContainerDepth(value),
    nodes,
  }
}

export function requestPathLengthError(path) {
  const target = String(path ?? '')
  if (target.length <= MAX_REQUEST_PATH_LENGTH) return ''
  return `请求地址过长（${target.length} 字符，上限 ${MAX_REQUEST_PATH_LENGTH}）：请缩短搜索词或筛选条件后重试。`
}

export function assertRequestPathLength(path) {
  const error = requestPathLengthError(path)
  if (error) throw new Error(error)
}

export function coverageGoalsLimitError(goals = []) {
  const entries = (Array.isArray(goals) ? goals : [])
    .map((goal) => String(goal ?? '').trim())
    .filter(Boolean)
  if (entries.length > COVERAGE_GOAL_MAX_ENTRIES) {
    return `覆盖目标最多 ${COVERAGE_GOAL_MAX_ENTRIES} 项，当前 ${entries.length} 项。`
  }
  const overlong = entries.findIndex((goal) => unicodeLength(goal) > COVERAGE_GOAL_MAX_LENGTH)
  if (overlong >= 0) {
    return `第 ${overlong + 1} 个覆盖目标超过 ${COVERAGE_GOAL_MAX_LENGTH} 字符上限。`
  }
  const totalBytes = entries.reduce((total, goal) => total + utf8ByteLength(goal), 0)
  if (totalBytes > COVERAGE_GOALS_MAX_BYTES) {
    return `覆盖目标合计 ${totalBytes} 字节，超过 ${COVERAGE_GOALS_MAX_BYTES} 字节（UTF-8）上限。`
  }
  return ''
}

export function coverageGoalsHint(value = '') {
  const entries = String(value ?? '')
    .split('\n')
    .map((goal) => goal.trim())
    .filter(Boolean)
  const totalBytes = entries.reduce((total, goal) => total + utf8ByteLength(goal), 0)
  return `当前 ${entries.length}/${COVERAGE_GOAL_MAX_ENTRIES} 项 · ${totalBytes}/${COVERAGE_GOALS_MAX_BYTES} 字节（UTF-8）· 每项最多 ${COVERAGE_GOAL_MAX_LENGTH} 字符`
}

class ScenarioJsonLimitViolation extends Error {}

function compactJsonScalar(value) {
  if (value === null) return 'null'
  if (typeof value === 'boolean') return value ? 'true' : 'false'
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new ScenarioJsonLimitViolation('场景 JSON 只能包含有限数字。')
    }
    return JSON.stringify(value)
  }
  if (typeof value === 'string') return JSON.stringify(value)
  throw new ScenarioJsonLimitViolation('场景 JSON 只能包含合法 JSON 值。')
}

// Bounded, early-exit mirror of request_limits.validate_json_value. Depth is
// checked before descending, so deeply nested or cyclic values fail without
// overflowing the call stack; nodes and bytes stop as soon as the limit is hit.
export function scenarioJsonLimitError(value, {
  label = '场景 JSON',
  maxBytes = SCENARIO_JSON_MAX_BYTES,
  maxDepth = SCENARIO_JSON_MAX_DEPTH,
  maxNodes = SCENARIO_JSON_MAX_NODES,
} = {}) {
  const byteLimit = Number.isSafeInteger(maxBytes) && maxBytes > 0 ? maxBytes : SCENARIO_JSON_MAX_BYTES
  const depthLimit = Number.isSafeInteger(maxDepth) && maxDepth > 0 ? maxDepth : SCENARIO_JSON_MAX_DEPTH
  const nodeLimit = Number.isSafeInteger(maxNodes) && maxNodes > 0 ? maxNodes : SCENARIO_JSON_MAX_NODES
  let nodes = 0
  let bytes = 0

  function addBytes(count) {
    bytes += count
    if (bytes > byteLimit) {
      throw new ScenarioJsonLimitViolation(`${label} 超过 ${byteLimit} 字节（UTF-8）上限。`)
    }
  }

  function visit(item, depth) {
    nodes += 1
    if (nodes > nodeLimit) {
      throw new ScenarioJsonLimitViolation(`${label} 含超过 ${nodeLimit} 个值，超过上限。`)
    }
    if (item !== null && typeof item === 'object') {
      if (depth > depthLimit) {
        throw new ScenarioJsonLimitViolation(`${label} 嵌套超过 ${depthLimit} 层上限。`)
      }
      if (Array.isArray(item)) {
        addBytes(2)
        for (let index = 0; index < item.length; index += 1) {
          if (index > 0) addBytes(1)
          visit(item[index], depth + 1)
        }
        return
      }
      addBytes(2)
      let seen = 0
      for (const key in item) {
        if (!Object.hasOwn(item, key)) continue
        if (seen > 0) addBytes(1)
        seen += 1
        addBytes(utf8ByteLength(JSON.stringify(key)) + 1)
        visit(item[key], depth + 1)
      }
      return
    }
    addBytes(utf8ByteLength(compactJsonScalar(item)))
  }

  try {
    visit(value, 1)
    return ''
  } catch (error) {
    if (error instanceof ScenarioJsonLimitViolation) return error.message
    throw error
  }
}

export function rubricLimitError({
  version = '',
  dimensions = {},
  weights = {},
  minimumScore,
} = {}) {
  const rubricVersion = String(version ?? '')
  if (unicodeLength(rubricVersion) > RUBRIC_VERSION_MAX_LENGTH) {
    return `评分标准版本最多 ${RUBRIC_VERSION_MAX_LENGTH} 字符，当前 ${unicodeLength(rubricVersion)} 字符。`
  }
  // Mirrors Rubric.model_dump(mode="json"): defaults are included even when the
  // form omits them, because the server measures the dump, not the request.
  const measured = measureJsonValue({
    version: rubricVersion,
    dimensions: dimensions ?? {},
    weights: weights ?? {},
    minimum_score: minimumScore ?? null,
  })
  if (measured.bytes > RUBRIC_JSON_MAX_BYTES) {
    return `评分标准 JSON 合计 ${measured.bytes} 字节，超过 ${RUBRIC_JSON_MAX_BYTES} 字节（UTF-8）上限。`
  }
  if (measured.depth > RUBRIC_JSON_MAX_DEPTH) {
    return `评分标准 JSON 嵌套 ${measured.depth} 层，超过 ${RUBRIC_JSON_MAX_DEPTH} 层上限。`
  }
  if (measured.nodes > RUBRIC_JSON_MAX_NODES) {
    return `评分标准 JSON 含 ${measured.nodes} 个值，超过 ${RUBRIC_JSON_MAX_NODES} 个上限。`
  }
  return ''
}

export function rubricHint() {
  return `合计最多 ${RUBRIC_JSON_MAX_BYTES} 字节（UTF-8）、${RUBRIC_JSON_MAX_DEPTH} 层嵌套、${RUBRIC_JSON_MAX_NODES} 个 JSON 值；版本最多 ${RUBRIC_VERSION_MAX_LENGTH} 字符`
}

export function userScopeLimitError(label, values = null) {
  if (values === null || values === undefined) return ''
  const entries = [...values].map(String)
  if (entries.length > USER_SCOPE_MAX_ENTRIES) {
    return `${label}最多 ${USER_SCOPE_MAX_ENTRIES} 个，当前 ${entries.length} 个。`
  }
  const overlong = entries.find((entry) => unicodeLength(entry) > USER_SCOPE_ENTRY_MAX_LENGTH)
  if (overlong !== undefined) {
    let longest = 0
    for (const entry of entries) longest = Math.max(longest, unicodeLength(entry))
    return `${label}每个最多 ${USER_SCOPE_ENTRY_MAX_LENGTH} 字符，当前最长 ${longest} 字符。`
  }
  return ''
}

export function userScopeHint() {
  return `最多 ${USER_SCOPE_MAX_ENTRIES} 个，每个最多 ${USER_SCOPE_ENTRY_MAX_LENGTH} 字符，用逗号分隔`
}

function extractionPropertiesLimitError(properties, label) {
  const entries = Array.isArray(properties) ? properties : []
  if (entries.length > EXTRACTION_PROPERTIES_MAX) {
    return `${label}最多 ${EXTRACTION_PROPERTIES_MAX} 个属性。`
  }
  for (const property of entries) {
    if (unicodeLength(property?.name) > EXTRACTION_TYPE_NAME_MAX_LENGTH) {
      return `${label}的属性名最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符。`
    }
    if (unicodeLength(property?.description) > EXTRACTION_PROPERTY_DESCRIPTION_MAX_LENGTH) {
      return `${label}的属性说明最多 ${EXTRACTION_PROPERTY_DESCRIPTION_MAX_LENGTH} 字符。`
    }
  }
  return ''
}

export function extractionProfileLimitError(profile = {}) {
  const entities = Array.isArray(profile?.entities) ? profile.entities : []
  const edges = Array.isArray(profile?.edges) ? profile.edges : []
  const edgeTypeMap = Array.isArray(profile?.edge_type_map) ? profile.edge_type_map : []
  const instructions = typeof profile?.custom_extraction_instructions === 'string'
    ? profile.custom_extraction_instructions
    : ''

  if (entities.length > EXTRACTION_ENTITY_TYPES_MAX) {
    return `实体类型最多 ${EXTRACTION_ENTITY_TYPES_MAX} 个，当前 ${entities.length} 个。`
  }
  if (edges.length > EXTRACTION_EDGE_TYPES_MAX) {
    return `关系类型最多 ${EXTRACTION_EDGE_TYPES_MAX} 个，当前 ${edges.length} 个。`
  }
  if (edgeTypeMap.length > EXTRACTION_EDGE_TYPE_MAPS_MAX) {
    return `端点关系映射最多 ${EXTRACTION_EDGE_TYPE_MAPS_MAX} 条，当前 ${edgeTypeMap.length} 条。`
  }
  if (unicodeLength(instructions) > EXTRACTION_INSTRUCTIONS_MAX_LENGTH) {
    return `抽取指令最多 ${EXTRACTION_INSTRUCTIONS_MAX_LENGTH} 字符，当前 ${unicodeLength(instructions)} 字符。`
  }
  for (const entity of entities) {
    if (unicodeLength(entity?.name) > EXTRACTION_TYPE_NAME_MAX_LENGTH) {
      return `实体类型名最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符。`
    }
    if (unicodeLength(entity?.description) > EXTRACTION_TYPE_DESCRIPTION_MAX_LENGTH) {
      return `实体类型说明最多 ${EXTRACTION_TYPE_DESCRIPTION_MAX_LENGTH} 字符。`
    }
    if ((entity?.identity_properties?.length ?? 0) > EXTRACTION_IDENTITY_PROPERTIES_MAX) {
      return `每个实体类型最多 ${EXTRACTION_IDENTITY_PROPERTIES_MAX} 个身份属性。`
    }
    const propertyError = extractionPropertiesLimitError(entity?.properties, `实体类型「${entity?.name ?? ''}」`)
    if (propertyError) return propertyError
  }
  for (const edge of edges) {
    if (unicodeLength(edge?.name) > EXTRACTION_TYPE_NAME_MAX_LENGTH) {
      return `关系类型名最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符。`
    }
    if (unicodeLength(edge?.description) > EXTRACTION_TYPE_DESCRIPTION_MAX_LENGTH) {
      return `关系类型说明最多 ${EXTRACTION_TYPE_DESCRIPTION_MAX_LENGTH} 字符。`
    }
    const propertyError = extractionPropertiesLimitError(edge?.properties, `关系类型「${edge?.name ?? ''}」`)
    if (propertyError) return propertyError
  }
  for (const entry of edgeTypeMap) {
    if (unicodeLength(entry?.source_type) > EXTRACTION_TYPE_NAME_MAX_LENGTH) {
      return `端点映射的源类型名最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符。`
    }
    if (unicodeLength(entry?.target_type) > EXTRACTION_TYPE_NAME_MAX_LENGTH) {
      return `端点映射的目标类型名最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符。`
    }
    if ((entry?.edge_types?.length ?? 0) > EXTRACTION_EDGE_TYPES_PER_MAP_MAX) {
      return `每条端点映射最多 ${EXTRACTION_EDGE_TYPES_PER_MAP_MAX} 个关系类型。`
    }
  }
  return ''
}

export function extractionProfileJsonHints() {
  return {
    entities: `最多 ${EXTRACTION_ENTITY_TYPES_MAX} 个；名称最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符、说明最多 ${EXTRACTION_TYPE_DESCRIPTION_MAX_LENGTH} 字符、每类最多 ${EXTRACTION_PROPERTIES_MAX} 个属性、身份属性最多 ${EXTRACTION_IDENTITY_PROPERTIES_MAX} 个。`,
    edges: `最多 ${EXTRACTION_EDGE_TYPES_MAX} 个；名称最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符、说明最多 ${EXTRACTION_TYPE_DESCRIPTION_MAX_LENGTH} 字符、每类最多 ${EXTRACTION_PROPERTIES_MAX} 个属性。`,
    edgeTypeMap: `最多 ${EXTRACTION_EDGE_TYPE_MAPS_MAX} 条；源/目标类型名最多 ${EXTRACTION_TYPE_NAME_MAX_LENGTH} 字符，每条 1–${EXTRACTION_EDGE_TYPES_PER_MAP_MAX} 个关系类型。`,
  }
}
