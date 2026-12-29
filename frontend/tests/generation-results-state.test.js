import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildCoverageIterationRequest,
  buildGenerationTaskRequest,
  describeGenerationAttemptCount,
  describeGenerationCandidateQuestionCount,
  describeGenerationCoverageInventory,
  describeGenerationCoverageSummary,
  describeGenerationCoverageTableEmpty,
  describeGenerationFailureReason,
  describeGenerationGoalUnitCoverage,
  describeGenerationInstantiation,
  describeGenerationIterationPolicy,
  describeGenerationMetric,
  describeGenerationStopReason,
  describeGenerationStoredSampleCount,
  describeGenerationUncoveredCoverageUnits,
  describeGenerationUncoveredGoals,
  generationThinkTemplateControlProps,
  parseMultiTurnJsonField,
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
  assert.equal(describeGenerationStoredSampleCount(legacyResult), '1')
  assert.equal(describeGenerationCandidateQuestionCount(legacyResult), '不可用')
  assert.equal(describeGenerationMetric(legacyResult.retrieved_evidence_count), '不可用')
  assert.equal(describeGenerationMetric(legacyResult.duplicate_question_count), '不可用')
  assert.equal(describeGenerationMetric(legacyResult.unsupported_question_count), '不可用')
  assert.equal(describeGenerationMetric(0), '0')
  assert.equal(describeGenerationCoverageSummary(legacyResult), '不可用')
  assert.equal(describeGenerationUncoveredGoals(legacyResult), '不可用')
  assert.equal(describeGenerationStopReason(legacyResult.stop_reason), '原始生成结果不可用')
  assert.equal(describeGenerationStopReason('coverage_goals_unresolved'), '部分配置目标未覆盖')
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

test('candidate question counts sum every coverage goal and stay unavailable when coverage is incomplete', () => {
  assert.equal(describeGenerationCandidateQuestionCount({
    coverage: [
      { goal: 'goal-a', generated_question_count: 2, supported_sample_count: 2, status: 'covered' },
      { goal: 'goal-b', generated_question_count: 0, supported_sample_count: 0, status: 'no_evidence' },
    ],
  }), '2')
  assert.equal(describeGenerationCandidateQuestionCount({
    coverage: [
      { goal: 'goal-a', generated_question_count: 2, supported_sample_count: 0, status: 'no_supported_samples' },
      { goal: 'goal-b', generated_question_count: 1, supported_sample_count: 1, status: 'covered' },
    ],
  }), '3')
  assert.equal(describeGenerationCandidateQuestionCount({
    coverage: [
      { goal: 'goal-a', generated_question_count: 0, status: 'no_questions' },
      { goal: 'goal-b', generated_question_count: 0, status: 'no_evidence' },
    ],
  }), '0')
  assert.equal(describeGenerationCandidateQuestionCount({ coverage: [] }), '0')
  assert.equal(describeGenerationCandidateQuestionCount({}), '不可用')
  assert.equal(describeGenerationCandidateQuestionCount({ coverage: null }), '不可用')
  assert.equal(describeGenerationCandidateQuestionCount({ coverage: {} }), '不可用')
  for (const invalidCoverage of [
    [{ goal: 'goal-a', generated_question_count: null }],
    [{ goal: 'goal-a' }],
    [{ goal: 'goal-a', generated_question_count: '2' }],
    [{ goal: 'goal-a', generated_question_count: -1 }],
    [{ goal: 'goal-a', generated_question_count: 1.5 }],
    [{ goal: 'goal-a', generated_question_count: Number.NaN }],
    [{ goal: 'goal-a', generated_question_count: Number.POSITIVE_INFINITY }],
    [null],
    [{ goal: 'goal-a', generated_question_count: 1 }, { goal: 'goal-b', generated_question_count: ' ' }],
  ]) {
    assert.equal(describeGenerationCandidateQuestionCount({ coverage: invalidCoverage }), '不可用')
  }
})

test('stored sample counts report persisted samples and tolerate legacy shapes', () => {
  assert.equal(describeGenerationStoredSampleCount({
    question_count: 2,
    sample_ids: ['sample-a', 'sample-b'],
  }), '2')
  assert.equal(describeGenerationStoredSampleCount({
    question_count: 0,
    sample_ids: [],
  }), '0')
  assert.equal(describeGenerationStoredSampleCount({ question_count: 0 }), '0')
  assert.equal(describeGenerationStoredSampleCount({ question_count: 1 }), '1')
  assert.equal(describeGenerationStoredSampleCount({ sample_ids: [] }), '0')
  assert.equal(describeGenerationStoredSampleCount({
    question_count: null,
    sample_ids: ['sample-a'],
  }), '1')
  assert.equal(describeGenerationStoredSampleCount({}), '不可用')
  assert.equal(describeGenerationStoredSampleCount(null), '不可用')
  for (const invalidQuestionCount of [null, undefined, '', '  ', '2', -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
    assert.equal(
      describeGenerationStoredSampleCount({ question_count: invalidQuestionCount }),
      '不可用',
    )
  }
})

test('stop reasons map to concise Chinese and preserve unknown fallbacks', () => {
  assert.equal(describeGenerationStopReason('no_verified_graph_evidence'), '未检索到已验证图谱证据')
  assert.equal(describeGenerationStopReason('no_usable_questions'), '未生成可用问题')
  assert.equal(describeGenerationStopReason('no_supported_samples'), '候选题均无可检索支持证据')
  assert.equal(describeGenerationStopReason('coverage_goals_unresolved'), '部分配置目标未覆盖')
  assert.equal(describeGenerationStopReason('question_budget_exhausted'), '问题预算已用尽')
  assert.equal(describeGenerationStopReason('evidence_or_quality_filters'), '部分候选题被证据或质量过滤')
  assert.equal(describeGenerationStopReason('model_returned_fewer_questions'), '模型返回问题数不足')
  assert.equal(describeGenerationStopReason('original_result_unavailable'), '原始生成结果不可用')
  assert.equal(describeGenerationStopReason('  future_stop_reason  '), 'future_stop_reason')
  assert.equal(describeGenerationStopReason(''), '服务端未返回')
  assert.equal(describeGenerationStopReason('   '), '服务端未返回')
  assert.equal(describeGenerationStopReason(null), '服务端未返回')
  assert.equal(describeGenerationStopReason(undefined), '服务端未返回')
})

test('failed zero-sample results expose one mapped reason before coverage details', () => {
  const failedNoSupported = {
    status: 'failed',
    question_count: 0,
    sample_ids: [],
    retrieved_evidence_count: 0,
    duplicate_question_count: 1,
    unsupported_question_count: 2,
    stop_reason: 'no_supported_samples',
    coverage: [
      {
        goal: 'goal-a',
        matched: true,
        evidence_count: 2,
        generated_question_count: 2,
        duplicate_question_count: 1,
        unsupported_question_count: 2,
        supported_sample_count: 0,
        status: 'no_supported_samples',
      },
    ],
  }
  assert.equal(describeGenerationCandidateQuestionCount(failedNoSupported), '2')
  assert.equal(describeGenerationStoredSampleCount(failedNoSupported), '0')
  assert.equal(describeGenerationFailureReason(failedNoSupported), '候选题均无可检索支持证据')
  assert.equal(describeGenerationFailureReason({
    status: 'failed',
    sample_ids: [],
    stop_reason: 'no_usable_questions',
  }), '未生成可用问题')
  assert.equal(describeGenerationFailureReason({
    status: 'failed',
    question_count: 0,
    sample_ids: [],
    stop_reason: 'original_result_unavailable',
  }), '原始生成结果不可用')
  assert.equal(describeGenerationFailureReason({
    status: 'failed',
    sample_ids: [],
    stop_reason: 'future_stop_reason',
  }), 'future_stop_reason')
  assert.equal(describeGenerationFailureReason({
    status: 'failed',
    sample_ids: [],
    stop_reason: '   ',
  }), '服务端未返回')
  assert.equal(describeGenerationFailureReason({
    status: 'failed',
    question_count: 1,
    sample_ids: ['sample-a'],
    stop_reason: 'no_supported_samples',
  }), '')
  assert.equal(describeGenerationFailureReason({
    status: 'review',
    question_count: 0,
    sample_ids: [],
    stop_reason: 'no_supported_samples',
  }), '')
  assert.equal(describeGenerationFailureReason({
    status: 'succeeded',
    question_count: 2,
    sample_ids: ['sample-a', 'sample-b'],
    stop_reason: 'question_budget_exhausted',
  }), '')
  assert.equal(describeGenerationFailureReason({ status: 'failed', sample_ids: ['sample-a'] }), '')
  assert.equal(describeGenerationFailureReason({ status: 'failed' }), '')
  assert.equal(describeGenerationFailureReason(null), '')
})

test('uncovered coverage units render a missing label as one unit id and keep available labels', () => {
  assert.deepEqual(describeGenerationUncoveredCoverageUnits({
    uncovered_coverage_unit_ids: ['graph_edge:edge-1', 'graph_edge:edge-2', 'graph_edge:edge-3'],
    candidate_coverage_units: [
      { unit_id: 'graph_edge:edge-1', label: '' },
      { unit_id: 'graph_edge:edge-2', label: '  海军指南摘录  ' },
      { unit_id: 'graph_edge:edge-3', label: '   ' },
    ],
  }), [
    { unitId: 'graph_edge:edge-1', label: '' },
    { unitId: 'graph_edge:edge-2', label: '海军指南摘录' },
    { unitId: 'graph_edge:edge-3', label: '' },
  ])
  assert.deepEqual(describeGenerationUncoveredCoverageUnits({
    uncovered_coverage_unit_ids: ['graph_edge:missing'],
    candidate_coverage_units: null,
  }), [{ unitId: 'graph_edge:missing', label: '' }])
  assert.deepEqual(describeGenerationUncoveredCoverageUnits({}), [])
  assert.deepEqual(describeGenerationUncoveredCoverageUnits(null), [])
})

test('coverage inventories keep legacy missing fields unavailable and never infer identities', () => {
  assert.deepEqual(describeGenerationCoverageInventory({}, 'relation'), {
    status: 'missing',
    entries: [],
  })
  assert.deepEqual(describeGenerationCoverageInventory({
    relation_type_coverage: null,
    source_coverage: {},
  }, 'source'), {
    status: 'invalid',
    entries: [],
  })
  assert.deepEqual(describeGenerationCoverageInventory({
    relation_type_coverage: [null],
  }, 'relation'), {
    status: 'invalid',
    entries: [],
  })
  assert.deepEqual(describeGenerationCoverageInventory({ source_coverage: [] }, 'source'), {
    status: 'available',
    entries: [],
  })
  assert.deepEqual(describeGenerationCoverageInventory({
    relation_type_coverage: [
      {
        relation_type: 'relates_to',
        candidate_unit_count: 2,
        covered_unit_count: 1,
        uncovered_unit_count: 1,
      },
      {
        candidate_unit_ids: ['graph_edge:identity-missing'],
        candidate_unit_count: 1,
        covered_unit_count: 0,
        uncovered_unit_count: 1,
      },
      {
        relation_type: '  future_relation  ',
        candidate_unit_count: -1,
        covered_unit_count: '1',
        uncovered_unit_count: null,
      },
    ],
  }, 'relation'), {
    status: 'available',
    entries: [
      {
        identity: 'relates_to',
        identityAvailable: true,
        candidateCount: '2',
        coveredCount: '1',
        uncoveredCount: '1',
      },
      {
        identity: '',
        identityAvailable: false,
        candidateCount: '1',
        coveredCount: '0',
        uncoveredCount: '1',
      },
      {
        identity: '  future_relation  ',
        identityAvailable: true,
        candidateCount: '不可用',
        coveredCount: '不可用',
        uncoveredCount: '不可用',
      },
    ],
  })
  assert.deepEqual(describeGenerationCoverageInventory({
    source_coverage: [
      {
        document_id: 'book-1',
        candidate_unit_count: 1,
        covered_unit_count: 0,
        uncovered_unit_count: 1,
      },
      {
        document_id: '   ',
        candidate_unit_count: 0,
        covered_unit_count: 0,
        uncovered_unit_count: 0,
      },
    ],
  }, 'source'), {
    status: 'available',
    entries: [
      {
        identity: 'book-1',
        identityAvailable: true,
        candidateCount: '1',
        coveredCount: '0',
        uncoveredCount: '1',
      },
      {
        identity: '   ',
        identityAvailable: false,
        candidateCount: '0',
        coveredCount: '0',
        uncoveredCount: '0',
      },
    ],
  })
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

test('generation payload pins exact published template references instead of inline text', () => {
  const request = buildGenerationTaskRequest({
    questionCount: 2,
    coverageGoals: ['goal-a'],
    thinkTemplateRef: { template_id: 'think-template-1', version: 2 },
    answerTemplateRef: { template_id: 'answer-template-1', version: 3 },
    thinkTemplate: 'ignored inline think',
    thinkTemplateVersion: 'ignored-think-version',
    answerTemplate: 'ignored inline answer',
    answerTemplateVersion: 'ignored-answer-version',
  })
  assert.deepEqual(request, {
    question_count: 2,
    coverage_goals: ['goal-a'],
    instruction: '',
    include_think: true,
    answer_template_ref: { template_id: 'answer-template-1', version: 3 },
    think_template_ref: { template_id: 'think-template-1', version: 2 },
  })
  const disabledThink = buildGenerationTaskRequest({
    questionCount: 1,
    coverageGoals: ['goal-a'],
    thinkTemplateRef: { template_id: 'think-template-1', version: 2 },
    answerTemplateRef: { template_id: 'answer-template-1', version: 3 },
    includeThink: false,
  })
  assert.equal('think_template_ref' in disabledThink, false)
  assert.deepEqual(disabledThink.answer_template_ref, {
    template_id: 'answer-template-1',
    version: 3,
  })
  assert.throws(
    () => buildGenerationTaskRequest({
      questionCount: 1,
      coverageGoals: ['goal-a'],
      answerTemplateRef: { template_id: '', version: 1 },
    }),
    /已选生成模板引用无效/,
  )
})

test('generation payload rejects coverage goals beyond the server count, length and byte caps', () => {
  const base = {
    questionCount: 50,
    answerTemplate: '生成答案。',
    answerTemplateVersion: 'answer.v1',
    includeThink: false,
  }
  assert.equal(
    buildGenerationTaskRequest({ ...base, coverageGoals: Array(30).fill('x'.repeat(2_000)) })
      .coverage_goals.length,
    30,
  )
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, coverageGoals: Array(31).fill('goal') }),
    /覆盖目标最多 30 项/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, coverageGoals: ['x'.repeat(2_001)] }),
    /超过 2000 字符/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, coverageGoals: Array(30).fill('中'.repeat(2_000)) }),
    /超过 65536 字节/,
  )
})

test('coverage iteration request is opt-in and validates every configured bound', () => {
  const policy = buildCoverageIterationRequest({
    maxRoundsPerGoal: '2',
    coverageThresholdPercent: '66.67',
    maxCandidateAttempts: '7',
  })
  assert.deepEqual(policy, {
    version: 'coverage-iteration.v1',
    max_rounds_per_goal: 2,
    coverage_threshold: 0.6667,
    max_candidate_attempts: 7,
  })
  assert.deepEqual(
    buildCoverageIterationRequest({
      maxRoundsPerGoal: 1,
      coverageThresholdPercent: 0,
      maxCandidateAttempts: '',
    }),
    {
      version: 'coverage-iteration.v1',
      max_rounds_per_goal: 1,
      coverage_threshold: 0,
    },
  )
  for (const invalid of [
    { maxRoundsPerGoal: 0, coverageThresholdPercent: 50 },
    { maxRoundsPerGoal: 5, coverageThresholdPercent: 50 },
    { maxRoundsPerGoal: 1.5, coverageThresholdPercent: 50 },
    { maxRoundsPerGoal: 2, coverageThresholdPercent: -1 },
    { maxRoundsPerGoal: 2, coverageThresholdPercent: 101 },
    { maxRoundsPerGoal: 2, coverageThresholdPercent: 50, maxCandidateAttempts: 0 },
    { maxRoundsPerGoal: 2, coverageThresholdPercent: 50, maxCandidateAttempts: 201 },
    { maxRoundsPerGoal: 2, coverageThresholdPercent: 50, maxCandidateAttempts: 1.5 },
  ]) {
    assert.throws(() => buildCoverageIterationRequest(invalid), /覆盖|候选/)
  }
})

test('generation payload keeps the one-pass default and forwards an enabled policy', () => {
  const base = {
    questionCount: 2,
    coverageGoals: ['goal-a'],
    thinkTemplate: '按步骤整理证据。',
    thinkTemplateVersion: 'think.v1',
    answerTemplate: '生成答案。',
    answerTemplateVersion: 'answer.v1',
    instruction: '',
  }
  const onePass = buildGenerationTaskRequest({ ...base, includeThink: false })
  assert.equal('coverage_iteration' in onePass, false)

  const policy = buildCoverageIterationRequest({
    maxRoundsPerGoal: 3,
    coverageThresholdPercent: 50,
    maxCandidateAttempts: '',
  })
  const bounded = buildGenerationTaskRequest({
    ...base,
    includeThink: false,
    coverageIteration: policy,
  })
  assert.deepEqual(bounded.coverage_iteration, {
    version: 'coverage-iteration.v1',
    max_rounds_per_goal: 3,
    coverage_threshold: 0.5,
  })
  // The builder copies the policy so later form edits cannot mutate the queued request.
  policy.max_rounds_per_goal = 1
  assert.equal(bounded.coverage_iteration.max_rounds_per_goal, 3)
})

test('iteration result descriptions distinguish measured coverage from acceptance', () => {
  assert.equal(describeGenerationAttemptCount({ candidate_attempt_count: 2, candidate_attempt_limit: 4 }), '2 / 4')
  assert.equal(describeGenerationAttemptCount({ candidate_attempt_count: 2 }), '不可用')
  assert.equal(describeGenerationAttemptCount({}), '不可用')
  // A stored legacy result carries zero defaults, not a measured 0 / 0 bound.
  assert.equal(
    describeGenerationAttemptCount({
      coverage_iteration: null,
      candidate_attempt_count: 0,
      candidate_attempt_limit: 0,
    }),
    '不可用',
  )
  assert.equal(describeGenerationAttemptCount({ candidate_attempt_count: -1, candidate_attempt_limit: 4 }), '不可用')
  assert.equal(
    describeGenerationIterationPolicy({
      coverage_iteration: {
        version: 'coverage-iteration.v1',
        max_rounds_per_goal: 2,
        coverage_threshold: 0.6667,
      },
    }),
    'coverage-iteration.v1 · 每目标最多 2 轮 · 阈值 66.67%',
  )
  assert.equal(
    describeGenerationIterationPolicy({
      coverage_iteration: {
        version: 'coverage-iteration.v1',
        max_rounds_per_goal: 2,
        coverage_threshold: 1,
        max_candidate_attempts: 5,
      },
    }),
    'coverage-iteration.v1 · 每目标最多 2 轮 · 阈值 100% · 候选上限 5',
  )
  assert.equal(describeGenerationIterationPolicy({}), '单轮（未启用迭代）')
  assert.equal(describeGenerationIterationPolicy({ coverage_iteration: null }), '单轮（未启用迭代）')
  assert.equal(describeGenerationIterationPolicy(null), '不可用')
  assert.equal(describeGenerationGoalUnitCoverage({
    candidate_coverage_unit_ids: ['graph_edge:a', 'graph_edge:b'],
    covered_coverage_unit_ids: ['graph_edge:a'],
  }), '1 / 2')
  assert.equal(describeGenerationGoalUnitCoverage({
    candidate_coverage_unit_ids: [],
    covered_coverage_unit_ids: [],
  }), '无可测单元')
  assert.equal(describeGenerationGoalUnitCoverage({}), '不可用')
  assert.equal(describeGenerationStopReason('coverage_threshold_met'), '覆盖阈值已达到')
  assert.equal(describeGenerationStopReason('retry_budget_exhausted'), '有界重试轮次已用尽')
  assert.equal(describeGenerationStopReason('candidate_attempt_budget_exhausted'), '候选尝试预算已用尽')
  assert.equal(describeGenerationStopReason('goal_question_budget_exhausted'), '覆盖目标问题配额已用尽')
  assert.equal(describeGenerationStopReason('manual_stop'), '已人工停止')
})

test('generation payload keeps single-turn default and adds explicit multi-turn configuration', () => {
  const base = {
    questionCount: 2,
    coverageGoals: ['goal-a'],
    thinkTemplate: '按步骤整理证据。',
    thinkTemplateVersion: 'think.v1',
    answerTemplate: '生成答案。',
    answerTemplateVersion: 'answer.v1',
    includeThink: false,
  }
  const single = buildGenerationTaskRequest({
    ...base,
    outputMode: 'single_turn',
    multiTurnAssistantTurns: 2,
    multiTurnSteps: [],
    multiTurnTools: [],
  })
  assert.equal('output_mode' in single, false)
  assert.equal('clarification_enabled' in single, false)
  assert.equal('clarification_triggers' in single, false)
  assert.equal('multi_turn_steps' in single, false)

  const steps = [{
    step_id: 'ask',
    kind: 'assistant',
    purpose: '整理证据',
  }]
  const tools = [{
    name: 'lookup',
    schema_version: 'lookup.v1',
    parameters_schema: { type: 'object' },
    response_schema: { type: 'object' },
    simulated_response: {},
    response_source: { kind: 'controlled_simulation', source_ref: 'fixture-1' },
  }]
  const triggers = [{
    trigger_id: 'clarify-scope',
    kind: 'missing_requirement',
    reason: '缺少作用范围。',
    pending_fields: ['scope'],
    predicate: 'scenario_field_missing_or_blank',
    field_path: '/initial_situation/scope',
    response: {
      kind: 'user_provided',
      source_ref: 'operator:clarification-1',
      content: '东区。',
    },
  }]
  const multi = buildGenerationTaskRequest({
    ...base,
    outputMode: 'multi_turn',
    multiTurnAssistantTurns: 3,
    clarificationEnabled: true,
    clarificationTriggers: triggers,
    multiTurnSteps: steps,
    multiTurnTools: tools,
    decisionChainId: 'chain-1',
    decisionChainVersion: '2',
    scenarioChainPairId: 'pair-1',
  })
  assert.equal(multi.output_mode, 'multi_turn')
  assert.equal(multi.multi_turn_assistant_turns, 3)
  assert.equal(multi.clarification_enabled, true)
  assert.deepEqual(multi.clarification_triggers, triggers)
  assert.deepEqual(multi.multi_turn_steps, steps)
  assert.deepEqual(multi.multi_turn_tools, tools)
  triggers[0].reason = 'changed'
  assert.equal(multi.clarification_triggers[0].reason, '缺少作用范围。')
  assert.equal(multi.decision_chain_id, 'chain-1')
  assert.equal(multi.decision_chain_version, 2)
  assert.equal(multi.scenario_chain_pair_id, 'pair-1')
  // The builder copies nested configuration so later form edits cannot mutate it.
  steps[0].purpose = 'changed'
  tools[0].name = 'changed'
  assert.equal(multi.multi_turn_steps[0].purpose, '整理证据')
  assert.equal(multi.multi_turn_tools[0].name, 'lookup')

  assert.deepEqual(parseMultiTurnJsonField(''), [])
  assert.deepEqual(parseMultiTurnJsonField(' [{"step_id":"a"}] '), [{ step_id: 'a' }])
  assert.throws(() => parseMultiTurnJsonField('{}'), /JSON 数组/)
  assert.throws(() => parseMultiTurnJsonField('not-json'), /合法 JSON/)
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, outputMode: 'multi_turn', multiTurnAssistantTurns: 9 }),
    /1 至 8/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, outputMode: 'multi_turn', decisionChainId: 'chain-1' }),
    /决策链路/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, outputMode: 'single_turn', decisionChainId: 'chain-1', decisionChainVersion: 1 }),
    /仅支持多轮模式/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({ ...base, outputMode: 'single_turn', scenarioChainPairId: 'pair-1' }),
    /仅支持多轮模式/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({
      ...base,
      outputMode: 'single_turn',
      clarificationEnabled: true,
    }),
    /仅在多轮模式下可用/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({
      ...base,
      outputMode: 'multi_turn',
      clarificationEnabled: false,
      clarificationTriggers: triggers,
    }),
    /启用澄清开关/,
  )
  assert.throws(
    () => buildGenerationTaskRequest({
      ...base,
      outputMode: 'multi_turn',
      clarificationEnabled: true,
      clarificationTriggers: {},
    }),
    /必须是数组/,
  )
  const clarificationOnly = buildGenerationTaskRequest({
    ...base,
    outputMode: 'multi_turn',
    clarificationEnabled: true,
  })
  assert.equal(clarificationOnly.clarification_enabled, true)
  assert.equal('clarification_triggers' in clarificationOnly, false)
  const scenarioTrigger = {
    trigger_id: 'confirm-area',
    kind: 'requirement_confirmation',
    reason: '确认已配置的区域。',
    pending_fields: ['area'],
    predicate: 'scenario_field_present',
    field_path: '/initial_situation/area',
    response: {
      kind: 'scenario_field',
      scenario_field_path: '/initial_situation/area',
    },
  }
  const scenarioRequest = buildGenerationTaskRequest({
    ...base,
    outputMode: 'multi_turn',
    clarificationEnabled: true,
    clarificationTriggers: [scenarioTrigger],
  })
  assert.deepEqual(scenarioRequest.clarification_triggers, [scenarioTrigger])
  assert.equal('source_ref' in scenarioRequest.clarification_triggers[0].response, false)
})
