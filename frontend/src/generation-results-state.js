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

export function describeGenerationStopReason(value) {
  const reason = String(value ?? '').trim()
  if (!reason) return '服务端未返回'
  if (reason === 'original_result_unavailable') return '原始生成结果不可用'
  return reason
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

export function buildGenerationTaskRequest({
  questionCount,
  coverageGoals,
  thinkTemplate = '',
  thinkTemplateVersion = '',
  answerTemplate,
  answerTemplateVersion,
  instruction = '',
  includeThink = true,
}) {
  const request = {
    question_count: questionCount,
    coverage_goals: [...coverageGoals],
    answer_template: answerTemplate,
    answer_template_version: answerTemplateVersion,
    instruction,
    include_think: includeThink,
  }
  if (includeThink) {
    const template = String(thinkTemplate ?? '').trim()
    const version = String(thinkTemplateVersion ?? '').trim()
    if (!template || !version) {
      throw new Error('启用思维过程生成时必须填写思维过程模板及版本。')
    }
    request.think_template = template
    request.think_template_version = version
  }
  return request
}
