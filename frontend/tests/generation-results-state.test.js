import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildGenerationTaskRequest,
  describeGenerationCoverageSummary,
  describeGenerationCoverageTableEmpty,
  describeGenerationInstantiation,
  describeGenerationMetric,
  describeGenerationStopReason,
  describeGenerationUncoveredGoals,
  generationThinkTemplateControlProps,
  resolveGenerationRestoreAction,
  shouldLoadGenerationInstantiation,
} from '../src/generation-results-state.js'

test('only reloads snapshots missing an explicit instantiation flag and never requests legacy diffs', () => {
  assert.equal(resolveGenerationRestoreAction(null), 'reload-snapshot')
  assert.equal(resolveGenerationRestoreAction({ snapshot_version: 1 }), 'reload-snapshot')
  assert.equal(resolveGenerationRestoreAction({ has_instantiation: null }), 'reload-snapshot')
  assert.equal(resolveGenerationRestoreAction({ has_instantiation: true }), 'load-instantiation')
  assert.equal(resolveGenerationRestoreAction({ has_instantiation: false }), 'none')
  assert.equal(shouldLoadGenerationInstantiation({ has_instantiation: true }), true)
  assert.equal(shouldLoadGenerationInstantiation({ has_instantiation: false }), false)
  assert.equal(shouldLoadGenerationInstantiation({}), false)
})

test('describes unavailable instantiation explicitly instead of showing zero differences', () => {
  assert.equal(
    describeGenerationInstantiation({ snapshot: { has_instantiation: false } }, {}),
    '历史快照未记录实例差异',
  )
  assert.equal(
    describeGenerationInstantiation({ snapshot: {}, instantiation: { diff: [] } }, {}),
    '历史快照未记录实例差异',
  )
  assert.equal(
    describeGenerationInstantiation({
      snapshot: { has_instantiation: true },
      instantiation: { diff: [{ path: '/parameters/round' }] },
    }, { loading: false, error: '' }),
    '1 项',
  )
  assert.equal(
    describeGenerationInstantiation({
      snapshot: { has_instantiation: true },
      instantiation: { diff: [] },
    }, { loading: false, error: '' }),
    '0 项',
  )
  assert.equal(
    describeGenerationInstantiation({ snapshot: { has_instantiation: true } }, {
      loading: true,
      error: '',
    }),
    '读取中…',
  )
  assert.equal(
    describeGenerationInstantiation({ snapshot: { has_instantiation: true } }, {
      loading: false,
      error: 'denied',
    }),
    '读取失败',
  )
})

test('legacy generation summaries report unavailable metrics and coverage instead of zero', () => {
  const legacyResult = {
    stop_reason: 'original_result_unavailable',
    question_count: 1,
    retrieved_evidence_count: null,
    duplicate_question_count: null,
    unsupported_question_count: null,
    coverage: null,
    uncovered_goals: null,
    covered_coverage_unit_ids: null,
    candidate_coverage_units: null,
    uncovered_coverage_unit_ids: null,
  }
  assert.equal(describeGenerationMetric(legacyResult.question_count), '1')
  assert.equal(describeGenerationMetric(legacyResult.retrieved_evidence_count), '不可用')
  assert.equal(describeGenerationMetric(legacyResult.duplicate_question_count), '不可用')
  assert.equal(describeGenerationMetric(legacyResult.unsupported_question_count), '不可用')
  assert.equal(describeGenerationMetric(0), '0')
  assert.equal(describeGenerationCoverageSummary(legacyResult), '不可用')
  assert.equal(describeGenerationUncoveredGoals(legacyResult), '不可用')
  assert.equal(describeGenerationStopReason(legacyResult.stop_reason), '原始生成结果不可用')
  assert.equal(describeGenerationStopReason('coverage_goals_unresolved'), 'coverage_goals_unresolved')
  assert.equal(describeGenerationCoverageTableEmpty(legacyResult), '覆盖目标结果不可用（历史结果未保存）。')

  const emptyResult = {
    stop_reason: 'coverage_goals_unresolved',
    coverage: [],
    uncovered_goals: [],
    covered_coverage_unit_ids: [],
    candidate_coverage_units: [],
    uncovered_coverage_unit_ids: [],
  }
  assert.equal(
    describeGenerationCoverageSummary(emptyResult),
    '0 / 0 个关系单元，0 个未覆盖',
  )
  assert.equal(describeGenerationUncoveredGoals(emptyResult), '无')
  assert.equal(describeGenerationCoverageTableEmpty(emptyResult), '服务端未返回覆盖目标结果。')
})

test('generation payload omits think template fields when think is disabled and validates enabled fields', () => {
  const base = {
    questionCount: 3,
    coverageGoals: ['goal-a', 'goal-b'],
    thinkTemplate: '  按步骤整理证据。  ',
    thinkTemplateVersion: 'think.v1',
    answerTemplate: '生成答案。',
    answerTemplateVersion: 'answer.v1',
    instruction: '只使用给定证据。',
  }
  const disabled = buildGenerationTaskRequest({ ...base, includeThink: false })
  assert.deepEqual(disabled, {
    question_count: 3,
    coverage_goals: ['goal-a', 'goal-b'],
    answer_template: '生成答案。',
    answer_template_version: 'answer.v1',
    instruction: '只使用给定证据。',
    include_think: false,
  })
  assert.equal('think_template' in disabled, false)
  assert.equal('think_template_version' in disabled, false)

  const disabledWithoutTemplates = buildGenerationTaskRequest({
    ...base,
    thinkTemplate: '',
    thinkTemplateVersion: '',
    includeThink: false,
  })
  assert.equal('think_template' in disabledWithoutTemplates, false)
  assert.equal('think_template_version' in disabledWithoutTemplates, false)

  assert.equal(generationThinkTemplateControlProps(false).required, false)
  assert.equal(generationThinkTemplateControlProps(false).disabled, true)
  assert.equal(generationThinkTemplateControlProps(true).required, true)
  assert.equal(generationThinkTemplateControlProps(true).disabled, false)

  const enabled = buildGenerationTaskRequest({ ...base, includeThink: true })
  assert.equal(enabled.think_template, '按步骤整理证据。')
  assert.equal(enabled.think_template_version, 'think.v1')
  assert.equal(enabled.include_think, true)
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, thinkTemplate: ' ', includeThink: true }),
    /思维过程模板/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({
      ...base,
      thinkTemplateVersion: '',
      includeThink: true,
    }),
    /思维过程模板/,
  )
})
