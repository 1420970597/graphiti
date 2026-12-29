import {
  SCENARIO_FORCES_MAX_BYTES,
  SCENARIO_JSON_MAX_BYTES,
  scenarioJsonLimitError,
} from './input-limits.js'

export const SCENARIO_NAME_MAX_LENGTH = 200
export const SCENARIO_NAME_REQUIRED_ERROR = '场景名称不能为空。'
export const SCENARIO_NAME_TOO_LONG_ERROR = `场景名称不能超过 ${SCENARIO_NAME_MAX_LENGTH} 个字符。`
// Keep recursive form controls bounded even when the JSON is valid under the
// server's 20,000-value budget. Larger values stay editable as raw JSON.
export const SCENARIO_EDITOR_RENDER_NODE_LIMIT = 2_000

export function validateScenarioName(raw) {
  const name = String(raw ?? '').trim()
  if (!name) {
    return { valid: false, value: '', error: SCENARIO_NAME_REQUIRED_ERROR }
  }
  if (name.length > SCENARIO_NAME_MAX_LENGTH) {
    return { valid: false, value: '', error: SCENARIO_NAME_TOO_LONG_ERROR }
  }
  return { valid: true, value: name, error: '' }
}

export function isJsonObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
}

export function scenarioEditorStructuredView(value, limit = SCENARIO_EDITOR_RENDER_NODE_LIMIT) {
  const max = Number.isSafeInteger(limit) && limit > 0 ? limit : SCENARIO_EDITOR_RENDER_NODE_LIMIT
  let nodes = 0
  const pending = [value]
  while (pending.length) {
    const item = pending.pop()
    nodes += 1
    if (nodes > max) return { available: false, nodes, limit: max }
    if (Array.isArray(item)) {
      for (let index = 0; index < item.length; index += 1) {
        pending.push(item[index])
        if (nodes + pending.length > max) {
          return { available: false, nodes: nodes + pending.length, limit: max }
        }
      }
    } else if (isJsonObject(item)) {
      for (const key in item) {
        if (!Object.hasOwn(item, key)) continue
        pending.push(item[key])
        if (nodes + pending.length > max) {
          return { available: false, nodes: nodes + pending.length, limit: max }
        }
      }
    }
  }
  return { available: true, nodes, limit: max }
}

export function parseScenarioEditorJson(raw, shape) {
  let value
  try {
    value = JSON.parse(raw)
  } catch {
    return { valid: false, value: null, error: 'JSON 格式无效。' }
  }

  const limitError = scenarioJsonLimitError(value, {
    maxBytes: shape === 'forces' ? SCENARIO_FORCES_MAX_BYTES : SCENARIO_JSON_MAX_BYTES,
  })
  if (limitError) {
    return { valid: false, value: null, error: limitError }
  }

  const valid = shape === 'object'
    ? isJsonObject(value)
    : shape === 'forces'
      ? Array.isArray(value) && value.every(isJsonObject)
      : shape === 'strings'
        ? Array.isArray(value) && value.every((item) => typeof item === 'string')
        : Array.isArray(value)

  return valid
    ? { valid: true, value, error: '' }
    : { valid: false, value, error: 'JSON 数据结构与字段类型不匹配。' }
}

export function jsonValueType(value) {
  if (value === null) return 'null'
  if (Array.isArray(value)) return 'array'
  if (typeof value === 'object') return 'object'
  if (typeof value === 'number') return 'number'
  if (typeof value === 'boolean') return 'boolean'
  return 'string'
}

export function parseScenarioNumberDraft(draft) {
  const normalized = draft.trim()
  const isNumber = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(normalized)
  const value = isNumber ? Number(normalized) : Number.NaN
  return Number.isFinite(value)
    ? { valid: true, value, error: '' }
    : { valid: false, value: null, error: '请输入有效数字。' }
}

export function replaceObjectField(object, key, value) {
  return { ...object, [key]: value }
}

export function renameObjectField(object, previousKey, nextKey) {
  if (previousKey === nextKey) return object
  return Object.fromEntries(
    Object.entries(object).map(([key, value]) => [key === previousKey ? nextKey : key, value]),
  )
}

export function removeObjectField(object, key) {
  return Object.fromEntries(Object.entries(object).filter(([field]) => field !== key))
}

export function replaceArrayItem(array, index, value) {
  return array.map((item, itemIndex) => itemIndex === index ? value : item)
}

export function removeArrayItem(array, index) {
  return array.filter((_, itemIndex) => itemIndex !== index)
}
