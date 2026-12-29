import { EXPORT_OPTION_LIMIT } from './pagination.js'

const EMPTY_TOTALS = Object.freeze({
  tasks: 0,
  sampleIds: 0,
  scenarioSnapshots: 0,
  coverageUnits: 0,
  corpusIds: 0,
  graphScopes: 0,
})

function isRecord(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

function stringArray(value) {
  return Array.isArray(value)
    ? value.filter((item) => typeof item === 'string' && item.trim() !== '')
    : []
}

function nonNegativeInteger(value, fallback = 0) {
  return Number.isInteger(value) && value >= 0 ? value : fallback
}

function snapshotKey(scenarioId, scenarioVersion) {
  return JSON.stringify([String(scenarioId), String(scenarioVersion)])
}

function normalizeScenarioSnapshots(value) {
  if (!Array.isArray(value)) return []
  const byValue = new Map()
  for (const item of value) {
    if (!isRecord(item)) continue
    const scenarioId = typeof item.scenario_id === 'string' ? item.scenario_id.trim() : ''
    if (!scenarioId) continue
    const rawVersion = item.scenario_version
    const scenarioVersion = rawVersion === null || rawVersion === undefined
      ? ''
      : String(rawVersion).trim()
    if (!scenarioVersion) continue
    const key = snapshotKey(scenarioId, scenarioVersion)
    if (!byValue.has(key)) {
      byValue.set(key, {
        value: key,
        label: `${scenarioId} · v${scenarioVersion}`,
      })
    }
  }
  return [...byValue.values()].sort((left, right) => left.value.localeCompare(right.value))
}

export function emptyExportOptions() {
  return {
    loaded: false,
    approvedTotal: null,
    tasks: [],
    sampleIds: [],
    scenarioSnapshots: [],
    coverageUnits: [],
    corpusIds: [],
    graphScopes: [],
    totals: { ...EMPTY_TOTALS },
    truncated: {
      tasks: false,
      sampleIds: false,
      scenarioSnapshots: false,
      coverageUnits: false,
      corpusIds: false,
      graphScopes: false,
    },
    anyTruncated: false,
    limit: EXPORT_OPTION_LIMIT,
  }
}

// Convert the bounded server aggregation into the option shape the export
// form consumes. Missing or malformed counts never claim the full dataset was
// loaded; truncation falls back to comparing returned items with totals.
export function normalizeExportFilterOptions(payload) {
  const base = emptyExportOptions()
  if (!isRecord(payload)) return base
  const limit = Number.isInteger(payload.limit) && payload.limit > 0
    ? payload.limit
    : EXPORT_OPTION_LIMIT
  const tasks = stringArray(payload.tasks)
  const sampleIds = stringArray(payload.sample_ids)
  const scenarioSnapshots = normalizeScenarioSnapshots(payload.scenario_snapshots)
  const coverageUnits = stringArray(payload.coverage_units)
  const corpusIds = stringArray(payload.corpus_ids)
  const graphScopes = stringArray(payload.graph_scopes)
  const totals = {
    tasks: nonNegativeInteger(payload.tasks_total, tasks.length),
    sampleIds: nonNegativeInteger(payload.sample_ids_total, sampleIds.length),
    scenarioSnapshots: nonNegativeInteger(
      payload.scenario_snapshots_total,
      scenarioSnapshots.length,
    ),
    coverageUnits: nonNegativeInteger(payload.coverage_units_total, coverageUnits.length),
    corpusIds: nonNegativeInteger(payload.corpus_ids_total, corpusIds.length),
    graphScopes: nonNegativeInteger(payload.graph_scopes_total, graphScopes.length),
  }
  const truncated = {
    tasks: payload.tasks_truncated === true || totals.tasks > tasks.length,
    sampleIds: payload.sample_ids_truncated === true || totals.sampleIds > sampleIds.length,
    scenarioSnapshots: payload.scenario_snapshots_truncated === true
      || totals.scenarioSnapshots > scenarioSnapshots.length,
    coverageUnits: payload.coverage_units_truncated === true
      || totals.coverageUnits > coverageUnits.length,
    corpusIds: payload.corpus_ids_truncated === true
      || totals.corpusIds > corpusIds.length,
    graphScopes: payload.graph_scopes_truncated === true
      || totals.graphScopes > graphScopes.length,
  }
  return {
    loaded: true,
    approvedTotal: nonNegativeInteger(payload.approved_total, 0),
    tasks,
    sampleIds,
    scenarioSnapshots,
    coverageUnits,
    corpusIds,
    graphScopes,
    totals,
    truncated,
    anyTruncated: payload.any_truncated === true || Object.values(truncated).some(Boolean),
    limit,
  }
}

const TRUNCATION_LABELS = [
  ['tasks', '任务'],
  ['sampleIds', '样本 ID'],
  ['scenarioSnapshots', '场景快照'],
  ['coverageUnits', '覆盖单元'],
  ['corpusIds', '语料库'],
  ['graphScopes', '图谱范围'],
]

export function exportOptionTruncationSummary(options) {
  if (!options?.anyTruncated) return ''
  const details = []
  for (const [key, label] of TRUNCATION_LABELS) {
    if (!options.truncated?.[key]) continue
    const shown = Array.isArray(options[key]) ? options[key].length : 0
    const total = options.totals?.[key]
    details.push(`${label} ${shown}${Number.isInteger(total) ? ` / 共 ${total}` : ''}`)
  }
  const limit = Number.isInteger(options.limit) && options.limit > 0
    ? `每类最多返回 ${options.limit} 项`
    : '仅返回部分选项'
  const summary = details.length
    ? `${limit}：${details.join('，')}`
    : `${limit}：服务端已截断部分筛选选项`
  return `${summary}。可继续使用已显示的选项，或通过运行预检确认当前筛选的精确范围。`
}
