import { coverageGoalsLimitError } from './input-limits.js'

export const GENERATION_UNAVAILABLE_TEXT = '不可用'
export const GENERATION_LEGACY_INSTANTIATION_TEXT = '历史快照未记录实例差异'

export function resolveGenerationRestoreAction(snapshot) {
  if (!snapshot || typeof snapshot.has_instantiation !== 'boolean') return 'reload-snapshot'
  return snapshot.has_instantiation ? 'load-instantiation' : 'none'
}

export function shouldLoadGenerationInstantiation(snapshot) {
  return snapshot?.has_instantiation === true
}

export function describeGenerationInstantiation(result, state = {}) {
  if (!shouldLoadGenerationInstantiation(result?.snapshot)) {
    return GENERATION_LEGACY_INSTANTIATION_TEXT
  }
  if (state.loading) return '读取中…'
  if (state.error) return '读取失败'
  if (result.instantiation) return `${result.instantiation.diff?.length ?? 0} 项`
  return '尚未读取'
}

export function describeGenerationMetric(value) {
  if (
    value === null
    || value === undefined
    || (typeof value === 'number' && !Number.isFinite(value))
  ) return GENERATION_UNAVAILABLE_TEXT
  return String(value)
}

function parseGenerationCount(value) {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0
    ? value
    : null
}

export function describeGenerationCandidateQuestionCount(result) {
  const coverage = result?.coverage
  if (!Array.isArray(coverage)) return GENERATION_UNAVAILABLE_TEXT
  let total = 0
  for (const item of coverage) {
    const count = parseGenerationCount(item?.generated_question_count)
    if (count === null) return GENERATION_UNAVAILABLE_TEXT
    total += count
  }
  return String(total)
}

export function describeGenerationStoredSampleCount(result) {
  if (Array.isArray(result?.sample_ids)) return String(result.sample_ids.length)
  const count = parseGenerationCount(result?.question_count)
  return count === null ? GENERATION_UNAVAILABLE_TEXT : String(count)
}

export function describeGenerationUncoveredCoverageUnits(result) {
  const unitIds = Array.isArray(result?.uncovered_coverage_unit_ids)
    ? result.uncovered_coverage_unit_ids
    : []
  const candidates = Array.isArray(result?.candidate_coverage_units)
    ? result.candidate_coverage_units
    : []
  return unitIds.map((unitId) => {
    const unit = candidates.find((candidate) => candidate?.unit_id === unitId)
    const label = typeof unit?.label === 'string' ? unit.label.trim() : ''
    return { unitId, label }
  })
}

const GENERATION_COVERAGE_INVENTORY_FIELDS = {
  relation: { listKey: 'relation_type_coverage', identityKey: 'relation_type' },
  source: { listKey: 'source_coverage', identityKey: 'document_id' },
}

function describeGenerationCount(value) {
  const count = parseGenerationCount(value)
  return count === null ? GENERATION_UNAVAILABLE_TEXT : String(count)
}

export function describeGenerationCoverageInventory(result, kind) {
  const config = Object.hasOwn(GENERATION_COVERAGE_INVENTORY_FIELDS, kind)
    ? GENERATION_COVERAGE_INVENTORY_FIELDS[kind]
    : null
  if (!config || result == null || !Object.hasOwn(result, config.listKey)) {
    return { status: 'missing', entries: [] }
  }
  const items = result[config.listKey]
  if (!Array.isArray(items)) return { status: 'invalid', entries: [] }
  const entries = []
  for (const item of items) {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      return { status: 'invalid', entries: [] }
    }
    const rawIdentity = item[config.identityKey]
    const identity = typeof rawIdentity === 'string' ? rawIdentity : ''
    entries.push({
      identity,
      identityAvailable: identity.trim().length > 0,
      candidateCount: describeGenerationCount(item.candidate_unit_count),
      coveredCount: describeGenerationCount(item.covered_unit_count),
      uncoveredCount: describeGenerationCount(item.uncovered_unit_count),
    })
  }
  return { status: 'available', entries }
}

export function describeGenerationCoverageSummary(result) {
  const covered = result?.covered_coverage_unit_ids
  const candidates = result?.candidate_coverage_units
  const uncovered = result?.uncovered_coverage_unit_ids
  if (
    !Array.isArray(result?.coverage)
    || !Array.isArray(covered)
    || !Array.isArray(candidates)
    || !Array.isArray(uncovered)
  ) return GENERATION_UNAVAILABLE_TEXT
  return `${covered.length} / ${candidates.length} 个关系单元，${uncovered.length} 个未覆盖`
}

export function describeGenerationUncoveredGoals(result) {
  const goals = result?.uncovered_goals
  if (!Array.isArray(goals)) return GENERATION_UNAVAILABLE_TEXT
  return goals.length ? goals.join('、') : '无'
}

const GENERATION_STOP_REASON_TEXT = {
  original_result_unavailable: '原始生成结果不可用',
  no_verified_graph_evidence: '未检索到已验证图谱证据',
  no_usable_questions: '未生成可用问题',
  no_supported_samples: '候选题均无可检索支持证据',
  coverage_goals_unresolved: '部分配置目标未覆盖',
  question_budget_exhausted: '问题预算已用尽',
  evidence_or_quality_filters: '部分候选题被证据或质量过滤',
  model_returned_fewer_questions: '模型返回问题数不足',
  coverage_threshold_met: '覆盖阈值已达到',
  retry_budget_exhausted: '有界重试轮次已用尽',
  candidate_attempt_budget_exhausted: '候选尝试预算已用尽',
  goal_question_budget_exhausted: '覆盖目标问题配额已用尽',
  manual_stop: '已人工停止',
}

export function describeGenerationStopReason(value) {
  const reason = String(value ?? '').trim()
  if (!reason) return '服务端未返回'
  return Object.hasOwn(GENERATION_STOP_REASON_TEXT, reason)
    ? GENERATION_STOP_REASON_TEXT[reason]
    : reason
}

export function describeGenerationFailureReason(result) {
  if (String(result?.status ?? '').trim() !== 'failed') return ''
  if (describeGenerationStoredSampleCount(result) !== '0') return ''
  return describeGenerationStopReason(result?.stop_reason)
}

export function describeGenerationCoverageTableEmpty(result) {
  return Array.isArray(result?.coverage)
    ? '服务端未返回覆盖目标结果。'
    : '覆盖目标结果不可用（历史结果未保存）。'
}

export function generationThinkTemplateControlProps(includeThink) {
  return includeThink
    ? { required: true, disabled: false }
    : { required: false, disabled: true }
}

export const COVERAGE_ITERATION_VERSION = 'coverage-iteration.v1'

export function describeGenerationAttemptCount(result) {
  const attempts = parseGenerationCount(result?.candidate_attempt_count)
  const limit = parseGenerationCount(result?.candidate_attempt_limit)
  if (attempts === null || limit === null) return GENERATION_UNAVAILABLE_TEXT
  // Stored results from before bounded iteration only carry schema defaults,
  // not measurements. Never present them as a measured 0 / 0 bound.
  if (attempts === 0 && limit === 0 && result?.coverage_iteration == null) {
    return GENERATION_UNAVAILABLE_TEXT
  }
  return `${attempts} / ${limit}`
}

export function describeGenerationIterationPolicy(result) {
  if (!result || typeof result !== 'object') return GENERATION_UNAVAILABLE_TEXT
  const policy = result.coverage_iteration
  if (policy === null || policy === undefined) return '单轮（未启用迭代）'
  if (typeof policy !== 'object') return GENERATION_UNAVAILABLE_TEXT
  const parts = [`${policy.version ?? COVERAGE_ITERATION_VERSION}`]
  const rounds = parseGenerationCount(policy.max_rounds_per_goal)
  if (rounds !== null) parts.push(`每目标最多 ${rounds} 轮`)
  if (typeof policy.coverage_threshold === 'number' && Number.isFinite(policy.coverage_threshold)) {
    parts.push(`阈值 ${Math.round(policy.coverage_threshold * 10000) / 100}%`)
  }
  const attempts = parseGenerationCount(policy.max_candidate_attempts)
  if (attempts !== null) parts.push(`候选上限 ${attempts}`)
  return parts.join(' · ')
}

export function describeGenerationGoalUnitCoverage(item) {
  const covered = Array.isArray(item?.covered_coverage_unit_ids)
    ? item.covered_coverage_unit_ids.length
    : null
  const candidates = Array.isArray(item?.candidate_coverage_unit_ids)
    ? item.candidate_coverage_unit_ids.length
    : null
  if (covered === null || candidates === null) return GENERATION_UNAVAILABLE_TEXT
  if (candidates === 0) return '无可测单元'
  return `${covered} / ${candidates}`
}

export function buildCoverageIterationRequest({
  maxRoundsPerGoal,
  coverageThresholdPercent,
  maxCandidateAttempts,
}) {
  const rounds = Number(maxRoundsPerGoal)
  if (!Number.isInteger(rounds) || rounds < 1 || rounds > 4) {
    throw new Error('覆盖迭代轮次必须是 1 至 4 的整数。')
  }
  const thresholdPercent = Number(coverageThresholdPercent)
  if (!Number.isFinite(thresholdPercent) || thresholdPercent < 0 || thresholdPercent > 100) {
    throw new Error('覆盖阈值必须是 0 至 100 的百分数。')
  }
  const policy = {
    version: COVERAGE_ITERATION_VERSION,
    max_rounds_per_goal: rounds,
    // Normalize through basis points so 66.67% is stored as 0.6667, matching
    // the server's exact basis-point comparison instead of float residue.
    coverage_threshold: Math.round(thresholdPercent * 100) / 10000,
  }
  if (maxCandidateAttempts !== '' && maxCandidateAttempts !== null && maxCandidateAttempts !== undefined) {
    const attempts = Number(maxCandidateAttempts)
    if (!Number.isInteger(attempts) || attempts < 1 || attempts > 200) {
      throw new Error('候选尝试上限必须是 1 至 200 的整数，或留空使用默认上限。')
    }
    policy.max_candidate_attempts = attempts
  }
  return policy
}

export function parseMultiTurnJsonField(value, { label = '多轮配置' } = {}) {
  const text = String(value ?? '').trim()
  if (!text) return []
  let parsed
  try {
    parsed = JSON.parse(text)
  } catch {
    throw new Error(`${label} 必须是合法 JSON。`)
  }
  if (!Array.isArray(parsed)) throw new Error(`${label} 必须是 JSON 数组。`)
  return parsed
}

function cloneJsonValue(value, label) {
  try {
    return JSON.parse(JSON.stringify(value))
  } catch {
    throw new Error(`${label} 必须可以序列化为 JSON。`)
  }
}

function normalizeGenerationTemplateRef(ref) {
  if (ref === null || ref === undefined) return null
  const templateId = typeof ref.template_id === 'string' ? ref.template_id.trim() : ''
  const version = Number(ref.version)
  if (!templateId || !Number.isInteger(version) || version < 1) {
    throw new Error('已选生成模板引用无效，请重新选择已发布且启用的模板版本。')
  }
  return { template_id: templateId, version }
}

export function buildGenerationTaskRequest({
  questionCount,
  coverageGoals,
  thinkTemplate = '',
  thinkTemplateVersion = '',
  thinkTemplateRef = null,
  answerTemplate,
  answerTemplateVersion,
  answerTemplateRef = null,
  instruction = '',
  includeThink = true,
  coverageIteration = null,
  outputMode = 'single_turn',
  multiTurnAssistantTurns = 2,
  clarificationEnabled = false,
  clarificationTriggers = null,
  multiTurnSteps = null,
  multiTurnTools = null,
  decisionChainId = '',
  decisionChainVersion = null,
  scenarioChainPairId = '',
}) {
  const goalsLimitError = coverageGoalsLimitError(coverageGoals)
  if (goalsLimitError) throw new Error(goalsLimitError)
  if (!['single_turn', 'multi_turn'].includes(outputMode)) {
    throw new Error('输出模式必须是单轮或多轮。')
  }
  const answerTemplateReference = normalizeGenerationTemplateRef(answerTemplateRef)
  const request = {
    question_count: questionCount,
    coverage_goals: [...coverageGoals],
    instruction,
    include_think: includeThink,
  }
  if (answerTemplateReference) {
    request.answer_template_ref = answerTemplateReference
  } else {
    request.answer_template = answerTemplate
    request.answer_template_version = answerTemplateVersion
  }
  if (includeThink) {
    const thinkTemplateReference = normalizeGenerationTemplateRef(thinkTemplateRef)
    if (thinkTemplateReference) {
      request.think_template_ref = thinkTemplateReference
    } else {
      const template = String(thinkTemplate ?? '').trim()
      const version = String(thinkTemplateVersion ?? '').trim()
      if (!template || !version) {
        throw new Error('启用思维过程生成时必须填写思维过程模板及版本。')
      }
      request.think_template = template
      request.think_template_version = version
    }
  }
  if (coverageIteration) {
    request.coverage_iteration = { ...coverageIteration }
  }
  const trimmedChainId = String(decisionChainId ?? '').trim()
  const trimmedPairId = String(scenarioChainPairId ?? '').trim()
  const normalizedChainVersion = decisionChainVersion === null || decisionChainVersion === undefined
    || decisionChainVersion === ''
    ? null
    : Number(decisionChainVersion)
  if (outputMode === 'single_turn' && (
    trimmedChainId || trimmedPairId || normalizedChainVersion !== null
  )) {
    throw new Error('决策链路字段仅支持多轮模式。')
  }
  if ((trimmedChainId && normalizedChainVersion === null)
    || (!trimmedChainId && normalizedChainVersion !== null)) {
    throw new Error('决策链路 ID 与版本必须同时填写。')
  }
  if (normalizedChainVersion !== null
    && (!Number.isInteger(normalizedChainVersion) || normalizedChainVersion < 1)) {
    throw new Error('决策链路版本必须是大于等于 1 的整数。')
  }
  if (trimmedChainId) {
    request.decision_chain_id = trimmedChainId
    request.decision_chain_version = normalizedChainVersion
  }
  if (trimmedPairId) request.scenario_chain_pair_id = trimmedPairId
  const hasClarificationTriggers = Array.isArray(clarificationTriggers)
    ? clarificationTriggers.length > 0
    : clarificationTriggers !== null && clarificationTriggers !== undefined
  if (outputMode !== 'multi_turn' && (clarificationEnabled || hasClarificationTriggers)) {
    throw new Error('澄清/需求确认开关与触发规则仅在多轮模式下可用。')
  }
  if (clarificationEnabled && clarificationTriggers !== null
    && clarificationTriggers !== undefined && !Array.isArray(clarificationTriggers)) {
    throw new Error('澄清触发规则必须是数组。')
  }
  if (hasClarificationTriggers && !clarificationEnabled) {
    throw new Error('启用澄清开关后才能配置澄清触发规则。')
  }
  if (outputMode === 'multi_turn') {
    request.output_mode = 'multi_turn'
    if (
      !Number.isInteger(multiTurnAssistantTurns)
      || multiTurnAssistantTurns < 1
      || multiTurnAssistantTurns > 8
    ) {
      throw new Error('多轮 assistant 回合数必须是 1 至 8 的整数。')
    }
    if (multiTurnAssistantTurns !== 2) {
      request.multi_turn_assistant_turns = multiTurnAssistantTurns
    }
    if (clarificationEnabled) {
      request.clarification_enabled = true
    }
    if (hasClarificationTriggers) {
      request.clarification_triggers = cloneJsonValue(clarificationTriggers, '澄清触发规则')
    }
    if (Array.isArray(multiTurnSteps) && multiTurnSteps.length) {
      request.multi_turn_steps = cloneJsonValue(multiTurnSteps, '多轮步骤')
    } else if (multiTurnSteps !== null && multiTurnSteps !== undefined && !Array.isArray(multiTurnSteps)) {
      throw new Error('多轮步骤必须是数组。')
    }
    if (Array.isArray(multiTurnTools) && multiTurnTools.length) {
      request.multi_turn_tools = cloneJsonValue(multiTurnTools, '模拟工具声明')
    } else if (multiTurnTools !== null && multiTurnTools !== undefined && !Array.isArray(multiTurnTools)) {
      throw new Error('模拟工具声明必须是数组。')
    }
  }
  return request
}
