import { isJsonObject } from './scenario-editor-state.js'

export const SCENARIO_INSTANCE_OVERRIDE_FIELDS = [
  'description',
  'initial_situation',
  'forces',
  'objectives',
  'constraints',
  'parameters',
]

const OVERRIDE_FIELD_VALIDATORS = {
  description: (value) => typeof value === 'string',
  initial_situation: isJsonObject,
  forces: (value) => Array.isArray(value) && value.every(isJsonObject),
  objectives: (value) => Array.isArray(value) && value.every((item) => typeof item === 'string'),
  constraints: (value) => Array.isArray(value) && value.every((item) => typeof item === 'string'),
  parameters: isJsonObject,
}

export function createEmptyScenarioInstanceDraft() {
  return { parametersJson: '{}', overridesJson: '{}' }
}

export function createScenarioInstanceFormState(templateKey = '') {
  return { templateKey, draft: createEmptyScenarioInstanceDraft() }
}

export function syncScenarioInstanceFormState(state, templateKey = '') {
  if (state?.templateKey === templateKey && state.draft) return state
  return createScenarioInstanceFormState(templateKey)
}

export function updateScenarioInstanceFormDraft(state, field, value) {
  if (!state?.draft || !['parametersJson', 'overridesJson'].includes(field)) return state
  return { ...state, draft: { ...state.draft, [field]: value } }
}

export function scenarioTemplateKey(template) {
  if (!template?.template_id || template.version === undefined || template.version === null) return ''
  return `${template.template_id}:${template.version}`
}

function parseJsonObjectDraft(raw, label) {
  const text = String(raw ?? '').trim()
  if (!text) return { valid: true, value: {}, error: '' }
  let value
  try {
    value = JSON.parse(text)
  } catch {
    return { valid: false, value: {}, error: `${label}必须是有效 JSON。` }
  }
  if (!isJsonObject(value)) {
    return { valid: false, value: {}, error: `${label}必须是 JSON 对象。` }
  }
  return { valid: true, value, error: '' }
}

export function parseScenarioInstanceParameters(raw) {
  return parseJsonObjectDraft(raw, '实例参数')
}

export function parseScenarioInstanceOverrides(raw) {
  const parsed = parseJsonObjectDraft(raw, '允许覆盖字段')
  if (!parsed.valid) return parsed
  for (const [field, value] of Object.entries(parsed.value)) {
    if (!SCENARIO_INSTANCE_OVERRIDE_FIELDS.includes(field)) {
      return { valid: false, value: {}, error: `字段 ${field} 不允许在实例中覆盖。` }
    }
    if (!OVERRIDE_FIELD_VALIDATORS[field](value)) {
      return { valid: false, value: {}, error: `覆盖字段 ${field} 的数据类型无效。` }
    }
  }
  return parsed
}

export function parseScenarioInstanceDraft(draft = {}) {
  const parameters = parseScenarioInstanceParameters(draft.parametersJson)
  const overrides = parseScenarioInstanceOverrides(draft.overridesJson)
  return {
    valid: parameters.valid && overrides.valid,
    inputParameters: parameters.valid ? parameters.value : {},
    overrides: overrides.valid ? overrides.value : {},
    parametersError: parameters.error,
    overridesError: overrides.error,
    error: parameters.error || overrides.error,
  }
}

function cloneJsonValue(value) {
  if (Array.isArray(value)) return value.map(cloneJsonValue)
  if (isJsonObject(value)) {
    return Object.fromEntries(
      Object.entries(value).map(([key, item]) => [key, cloneJsonValue(item)]),
    )
  }
  return value
}

function sameJsonValue(left, right) {
  if (left === null || right === null) return left === right
  if (typeof left === 'boolean' || typeof right === 'boolean') {
    return typeof left === 'boolean' && typeof right === 'boolean' && left === right
  }
  if (typeof left === 'number' && typeof right === 'number') return left === right
  if (typeof left !== typeof right) return false
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left) && Array.isArray(right)
      && left.length === right.length
      && left.every((item, index) => sameJsonValue(item, right[index]))
  }
  if (isJsonObject(left) || isJsonObject(right)) {
    if (!isJsonObject(left) || !isJsonObject(right)) return false
    const leftKeys = Object.keys(left)
    const rightKeys = Object.keys(right)
    return leftKeys.length === rightKeys.length
      && leftKeys.every((key) => Object.hasOwn(right, key) && sameJsonValue(left[key], right[key]))
  }
  return left === right
}

function templateFields(template = {}) {
  return {
    description: typeof template.description === 'string' ? template.description : '',
    initial_situation: cloneJsonValue(
      isJsonObject(template.initial_situation) ? template.initial_situation : {},
    ),
    forces: cloneJsonValue(Array.isArray(template.forces) ? template.forces : []),
    objectives: cloneJsonValue(Array.isArray(template.objectives) ? template.objectives : []),
    constraints: cloneJsonValue(Array.isArray(template.constraints) ? template.constraints : []),
    parameters: cloneJsonValue(isJsonObject(template.parameters) ? template.parameters : {}),
  }
}

function escapeJsonPointerToken(token) {
  return token.replace(/~/g, '~0').replace(/\//g, '~1')
}

export function diffScenarioInstance(template, { inputParameters = {}, overrides = {} } = {}) {
  if (!template) return []
  const before = templateFields(template)
  const after = {
    ...before,
    parameters: {
      ...cloneJsonValue(before.parameters),
      ...cloneJsonValue(isJsonObject(inputParameters) ? inputParameters : {}),
    },
  }
  if (isJsonObject(overrides)) {
    for (const [field, value] of Object.entries(overrides)) {
      if (SCENARIO_INSTANCE_OVERRIDE_FIELDS.includes(field)) {
        after[field] = cloneJsonValue(value)
      }
    }
  }

  const changes = []
  const collect = (path, beforeValue, afterValue, beforePresent = true, afterPresent = true) => {
    if (beforePresent && afterPresent && isJsonObject(beforeValue) && isJsonObject(afterValue)) {
      const keys = [...new Set([...Object.keys(beforeValue), ...Object.keys(afterValue)])].sort()
      for (const key of keys) {
        collect(
          `${path}/${escapeJsonPointerToken(key)}`,
          beforeValue[key],
          afterValue[key],
          Object.hasOwn(beforeValue, key),
          Object.hasOwn(afterValue, key),
        )
      }
      return
    }
    if (!beforePresent || !afterPresent || !sameJsonValue(beforeValue, afterValue)) {
      changes.push({
        path,
        before: cloneJsonValue(beforePresent ? beforeValue ?? null : null),
        after: cloneJsonValue(afterPresent ? afterValue ?? null : null),
        before_present: beforePresent,
        after_present: afterPresent,
      })
    }
  }
  collect('', before, after)
  return changes
}

export function buildScenarioInstanceRequest({ template, graphScope, draft } = {}) {
  if (!template?.template_id || template.version === undefined || template.version === null) {
    throw new Error('请先选择已发布场景版本。')
  }
  const scope = String(graphScope ?? '').trim()
  if (!scope) throw new Error('请填写图谱范围。')
  const parsed = parseScenarioInstanceDraft(draft)
  if (!parsed.valid) throw new Error(parsed.error)
  return {
    template_id: template.template_id,
    template_version: template.version,
    graph_scope: scope,
    input_parameters: parsed.inputParameters,
    overrides: parsed.overrides,
  }
}

function formatJsonValue(value) {
  if (value === undefined) return 'null'
  return JSON.stringify(value)
}

export function formatScenarioInstanceChange(change) {
  if (!change?.before_present) return `新增 ${formatJsonValue(change?.after)}`
  if (!change?.after_present) return `移除 ${formatJsonValue(change?.before)}`
  return `${formatJsonValue(change.before)} → ${formatJsonValue(change.after)}`
}
