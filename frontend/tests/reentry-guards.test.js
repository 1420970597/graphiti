import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import {
  beginDialogOperation,
  createDialogOperationState,
  invalidateDialogOperation,
  isCurrentDialogOperation,
  settleDialogOperation,
} from '../src/dialog-operation-state.js'
import { stableIdempotencyKey } from '../src/idempotency-key.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const exportPolicySource = readFileSync(new URL('../src/DocumentExportPolicy.jsx', import.meta.url), 'utf8')

function flowBody(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

function flush() {
  return new Promise((resolve) => setImmediate(resolve))
}

class SyntheticFormData {
  constructor(target) {
    this.values = target?.values ?? {}
  }

  get(name) {
    return this.values[name] ?? null
  }

  getAll(name) {
    return Array.isArray(this.values[name]) ? this.values[name] : []
  }
}

function createScenarioActionHarness() {
  const scenarioActionOperation = { current: createDialogOperationState() }
  const scenarioDeactivateInFlight = { current: false }
  const sessionEpoch = { current: 1 }
  const publishCalls = []
  const submitCalls = []
  const listCalls = []
  const notices = []
  const applied = []
  let action = ''
  let scenarioPage = { offset: 0, hasMore: false, total: 0 }
  const scenariosApi = {
    publish: (...args) => {
      const request = deferred()
      publishCalls.push({ args, request })
      return request.promise
    },
    submitForReview: (...args) => {
      const request = deferred()
      submitCalls.push({ args, request })
      return request.promise
    },
    list: (...args) => {
      const request = deferred()
      listCalls.push({ args, request })
      return request.promise
    },
  }
  const body = [
    flowBody('async function publishScenario(', 'async function submitScenarioForReview('),
    flowBody('async function submitScenarioForReview(', 'function openScenarioReview('),
  ].join('\n')
  const handlers = new Function(
    'identity', 'includesAnyRole', 'window', 'sessionEpoch', 'scenarioActionOperation',
    'beginDialogOperation', 'isCurrentDialogOperation', 'settleDialogOperation',
    'setScenarioAction', 'scenariosApi', 'scenarioSearch', 'scenarioPage', 'setScenarioPage',
    'setScenarios', 'DEFAULT_PAGE_SIZE', 'notify', 'scenarioDeactivateInFlight',
    `${body}\nreturn { publishScenario, submitScenarioForReview }`,
  )(
    { roles: ['data_admin'] },
    (roles, required) => required.some((role) => roles.includes(role)),
    { confirm: () => true },
    sessionEpoch,
    scenarioActionOperation,
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    (value) => {
      action = value
    },
    scenariosApi,
    '',
    scenarioPage,
    (update) => {
      scenarioPage = typeof update === 'function' ? update(scenarioPage) : update
    },
    (items) => {
      applied.push(items)
    },
    20,
    (variant, text) => {
      notices.push({ variant, text })
    },
    scenarioDeactivateInFlight,
  )
  return {
    handlers,
    scenarioActionOperation,
    sessionEpoch,
    publishCalls,
    submitCalls,
    listCalls,
    notices,
    applied,
    get action() { return action },
    get scenarioPage() { return scenarioPage },
  }
}

test('scenario publish and submit reject duplicate clicks before React re-renders', async () => {
  const harness = createScenarioActionHarness()
  const firstPublish = harness.handlers.publishScenario('template-1', 2)
  const secondPublish = harness.handlers.publishScenario('template-1', 2)
  assert.equal(harness.publishCalls.length, 1)
  assert.equal(harness.action, 'template-1:2:publish')

  harness.publishCalls[0].request.resolve({})
  await flush()
  assert.equal(harness.listCalls.length, 1)
  harness.listCalls[0].request.resolve({
    items: [{ template_id: 'template-1', version: 2, status: 'published' }],
    total: 1,
  })
  await Promise.all([firstPublish, secondPublish])
  assert.equal(harness.applied.length, 1)
  assert.equal(harness.action, '')

  const firstSubmit = harness.handlers.submitScenarioForReview('template-2', 1)
  const secondSubmit = harness.handlers.submitScenarioForReview('template-2', 1)
  assert.equal(harness.submitCalls.length, 1)
  harness.submitCalls[0].request.resolve({})
  await flush()
  assert.equal(harness.listCalls.length, 2)
  harness.listCalls[1].request.resolve({ items: [], total: 0 })
  await Promise.all([firstSubmit, secondSubmit])
  assert.equal(harness.action, '')
})

test('a stale scenario action after navigation invalidation cannot refresh or report an error', async () => {
  const harness = createScenarioActionHarness()
  const pending = harness.handlers.publishScenario('template-1', 3)
  invalidateDialogOperation(harness.scenarioActionOperation.current)

  harness.publishCalls[0].request.reject(new Error('synthetic stale publish failure'))
  await pending

  assert.equal(harness.listCalls.length, 0)
  assert.equal(harness.applied.length, 0)
  assert.deepEqual(harness.notices, [])
})

function createUserSaveHarness() {
  const userSaveOperation = { current: createDialogOperationState() }
  const sessionEpoch = { current: 1 }
  const updateCalls = []
  const createCalls = []
  const events = []
  const context = {
    sessionEpoch,
    identity: { roles: ['system_admin'] },
    resolveSettingsAccess: () => 'granted',
    userDialog: {
      user_id: 'user-1',
      username: 'synthetic-user',
      corpus_ids: ['corpus-a'],
      graph_scopes: ['scope-a'],
    },
    userSaveOperation,
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    setUserError: (value) => events.push(`error:${value}`),
    setUserSaving: (value) => events.push(`saving:${value}`),
    setUserDialog: (value) => {
      context.userDialog = value
      events.push(value ? `dialog:${value.user_id || value.username}` : 'dialog:closed')
    },
    usersApi: {
      update: (userId, payload) => {
        const request = deferred()
        updateCalls.push({ userId, payload, request })
        return request.promise
      },
      create: (payload) => {
        const request = deferred()
        createCalls.push({ payload, request })
        return request.promise
      },
    },
    reloadUsers: () => events.push('reload'),
    userRoleValidationError: () => '',
    readUserScopeField: (raw, existing) => (raw ? String(raw).split(',') : existing),
    userScopeLimitError: () => '',
    textLimitError: () => '',
    USERNAME_MIN_LENGTH: 1,
    USERNAME_MAX_LENGTH: 100,
    PASSWORD_MIN_LENGTH: 1,
    PASSWORD_MAX_LENGTH: 100,
    FormData: SyntheticFormData,
  }
  const body = flowBody('async function saveUser(event)', 'async function toggleUserActive(')
  const saveUser = new Function('context', `with (context) {
    ${body}
    return saveUser
  }`)(context)
  const formValues = {
    roles: ['data_preparer'],
    username: 'synthetic-user',
    password: '',
    corpus_ids: 'corpus-a',
    graph_scopes: 'scope-a',
  }
  return {
    context,
    events,
    updateCalls,
    createCalls,
    userSaveOperation,
    submit: () => saveUser({ preventDefault() {}, currentTarget: { values: formValues } }),
  }
}

test('user save rejects duplicate submit and a stale response cannot close a reopened dialog', async () => {
  const harness = createUserSaveHarness()
  const first = harness.submit()
  const second = harness.submit()
  assert.equal(harness.updateCalls.length, 1)
  harness.updateCalls[0].request.resolve(null)
  await Promise.all([first, second])
  assert.deepEqual(harness.events, ['saving:true', 'error:', 'dialog:closed', 'reload', 'saving:false'])

  harness.context.userDialog = {
    user_id: 'user-2',
    username: 'synthetic-user-2',
    corpus_ids: ['corpus-a'],
    graph_scopes: ['scope-a'],
  }
  const oldRun = harness.submit()
  invalidateDialogOperation(harness.userSaveOperation.current)
  harness.context.userDialog = {
    user_id: 'user-3',
    username: 'synthetic-user-3',
    corpus_ids: ['corpus-a'],
    graph_scopes: ['scope-a'],
  }
  const newRun = harness.submit()
  assert.equal(harness.updateCalls.length, 3)

  harness.updateCalls[1].request.resolve(null)
  await oldRun
  assert.equal(harness.context.userDialog.user_id, 'user-3')

  harness.updateCalls[2].request.resolve(null)
  await newRun
  assert.equal(harness.context.userDialog, null)
})

function createScoreHarness() {
  const sampleScoreOperation = { current: createDialogOperationState() }
  const sessionEpoch = { current: 1 }
  const scoreCalls = []
  const events = []
  const selectedSample = {
    sample_id: 'sample-1',
    status: 'needs_review',
    completions: [
      { completion_id: 'candidate-a', answer: 'Synthetic answer A' },
      { completion_id: 'candidate-b', answer: 'Synthetic answer B' },
    ],
  }
  const context = {
    selectedSample,
    selectedSampleId: 'sample-1',
    sampleDetailState: { loading: false, error: '' },
    isSelectedSampleDetailReady: () => true,
    getWorkspaceCapabilities: () => ({ teacherScoring: true }),
    identity: { roles: ['data_preparer'] },
    candidateInputs: [
      { completion_id: 'candidate-a', answer: 'Synthetic answer A', think: '' },
      { completion_id: 'candidate-b', answer: 'Synthetic answer B', think: '' },
    ],
    scoringCandidatesLimitError: () => '',
    rubricLimitError: () => '',
    window: { confirm: () => true },
    sessionEpoch,
    sampleScoreOperation,
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    sampleDetailRequest: { current: 1 },
    sampleScoreRequest: { current: 0 },
    sampleScoreController: { current: null },
    sampleScoreIdempotency: { current: { signature: '', key: '' } },
    makeIdempotencyKey: (prefix) => `${prefix}:synthetic-key`,
    setScoreError: (value) => events.push(`error:${value}`),
    setScoreSaving: (value) => events.push(`saving:${value}`),
    setScoreCancelled: (value) => events.push(`cancelled:${value}`),
    setSelectedSample: () => events.push('selected-sample'),
    setCandidateInputs: () => {},
    setPreferenceSelection: () => {},
    createEmptyPreferenceSelection: () => ({ chosen: '', rejected: '' }),
    normalizeSample: (sample) => sample,
    isAbortError: (error) => error?.name === 'AbortError',
    reloadSamples: async () => events.push('reload'),
    samplesApi: {
      score: (sampleId, payload, options) => {
        const request = deferred()
        scoreCalls.push({ sampleId, payload, options, request })
        return request.promise
      },
    },
    FormData: SyntheticFormData,
    AbortController,
  }
  const body = flowBody('async function scoreSelectedSample(event)', 'async function submitSampleReview(status)')
  const scoreSelectedSample = new Function('context', `with (context) {
    ${body}
    return scoreSelectedSample
  }`)(context)
  const form = {
    values: {
      rubric_version: 'rubric.v1',
      dimensions: '{"scope":"Synthetic scope"}',
      weights: '{}',
      minimum_score: '',
    },
  }
  return {
    context,
    events,
    scoreCalls,
    sampleScoreOperation,
    submit: () => scoreSelectedSample({ preventDefault() {}, currentTarget: form }),
  }
}

test('teacher scoring rejects duplicate submit before a second request starts', async () => {
  const harness = createScoreHarness()
  const first = harness.submit()
  const second = harness.submit()
  assert.equal(harness.scoreCalls.length, 1)
  assert.equal(harness.scoreCalls[0].options.signal.aborted, false)

  harness.scoreCalls[0].request.resolve(harness.context.selectedSample)
  await Promise.all([first, second])
  assert.equal(harness.scoreCalls.length, 1)
  assert.ok(harness.events.includes('reload'))
  assert.equal(harness.context.sampleScoreOperation.current.active, null)
})

test('a stale score response after remount cannot overwrite the new sample view', async () => {
  const harness = createScoreHarness()
  const pending = harness.submit()
  invalidateDialogOperation(harness.sampleScoreOperation.current)
  harness.context.sampleScoreRequest.current += 1

  harness.scoreCalls[0].request.resolve({
    ...harness.context.selectedSample,
    status: 'approved',
  })
  await pending

  assert.equal(harness.events.includes('selected-sample'), false)
  assert.equal(harness.events.includes('reload'), false)
})

function createExportHarness() {
  const exportOperation = { current: createDialogOperationState() }
  const sessionEpoch = { current: 1 }
  const exportController = { current: null }
  const exportCalls = []
  const events = []
  let downloads = 0
  let historyReloads = 0
  let exportState = { loading: false, error: '', fileName: '', schemaVersion: '', cancelled: false }
  const currentPreview = {
    eligible_sample_count: 2,
    requestKey: JSON.stringify({ format: 'alpaca' }),
  }
  const context = {
    getWorkspaceCapabilities: () => ({ exportPreview: true }),
    identity: { roles: ['data_preparer'] },
    currentDatasetExportRequest: () => ({ format: 'alpaca' }),
    exportPreview: currentPreview,
    selectCurrentExportPreview: (preview, request) => preview?.requestKey === JSON.stringify(request) ? preview : null,
    resolveDatasetExportAvailability: () => ({ canDownload: true, title: '', description: '' }),
    exportFormat: 'alpaca',
    includeThink: true,
    exportTrainerOnly: false,
    window: { confirm: () => true, setTimeout: (callback) => callback() },
    sessionEpoch,
    exportOperation,
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    exportController,
    pageRef: { current: 'exports' },
    setExportState: (value) => {
      exportState = value
      events.push(`state:${value.loading ? 'loading' : value.error ? 'error' : value.cancelled ? 'cancelled' : 'done'}`)
    },
    datasetsApi: {
      export: (request, options) => {
        const pending = deferred()
        exportCalls.push({ request, options, pending })
        return pending.promise
      },
    },
    URL: {
      createObjectURL: () => 'blob:synthetic-export',
      revokeObjectURL: () => {},
    },
    document: {
      createElement: () => ({
        click() { downloads += 1 },
        remove() {},
      }),
      body: { append() {} },
    },
    reloadExportHistory: async () => { historyReloads += 1 },
    formatExportFailure: (error) => error.message,
    isAbortError: (error) => error?.name === 'AbortError',
    AbortController,
  }
  const body = flowBody('async function exportDataset(event)', 'async function previewDatasetExport()')
  const exportDataset = new Function('context', `with (context) {
    ${body}
    return exportDataset
  }`)(context)
  return {
    context,
    events,
    exportCalls,
    exportOperation,
    exportController,
    submit: () => exportDataset({ preventDefault() {} }),
    get exportState() { return exportState },
    get downloads() { return downloads },
    get historyReloads() { return historyReloads },
  }
}

test('dataset export rejects duplicate submit and only downloads once', async () => {
  const harness = createExportHarness()
  const first = harness.submit()
  const second = harness.submit()
  assert.equal(harness.exportCalls.length, 1)

  harness.exportCalls[0].pending.resolve({
    blob: 'synthetic-blob',
    fileName: 'dataset.jsonl',
    schemaVersion: 'alpaca-v1',
    artifactKind: 'canonical',
    projectionSchemaVersion: '',
    exportId: 'export-1',
  })
  await Promise.all([first, second])
  assert.equal(harness.downloads, 1)
  assert.equal(harness.historyReloads, 1)
  assert.equal(harness.exportState.loading, false)
  assert.equal(harness.exportOperation.current.active, null)
})

test('a late export settlement after route invalidation cannot download', async () => {
  const harness = createExportHarness()
  const pending = harness.submit()
  assert.equal(harness.exportCalls.length, 1)

  invalidateDialogOperation(harness.exportOperation.current)
  harness.exportController.current = null
  harness.exportCalls[0].pending.resolve({
    blob: 'synthetic-blob',
    fileName: 'dataset.jsonl',
    schemaVersion: 'alpaca-v1',
    artifactKind: 'canonical',
    projectionSchemaVersion: '',
    exportId: 'export-stale',
  })
  await pending

  assert.equal(harness.downloads, 0)
  assert.equal(harness.historyReloads, 0)
})

function createGenerationHarness() {
  const generationOperation = { current: createDialogOperationState() }
  const generationSnapshots = { current: new Map() }
  const sessionEpoch = { current: 1 }
  const snapshotCalls = []
  const taskCalls = []
  const generateCalls = []
  const tracked = []
  const events = []
  let generationSaving = false
  const template = {
    template_id: 'template-1',
    version: 2,
    name: 'Synthetic scenario',
  }
  const context = {
    getWorkspaceCapabilities: () => ({ documentWrites: true }),
    identity: { roles: ['data_preparer'] },
    publishedTemplates: [template],
    generationTemplateKey: 'template-1:2',
    generationIncludeThink: true,
    selectedGenerationThinkTemplate: null,
    selectedGenerationAnswerTemplate: null,
    generationCoverageIteration: false,
    generationMultiTurn: false,
    generationClarification: false,
    scenarioInstanceFormState: { templateKey: 'template-1:2', draft: {} },
    syncScenarioInstanceFormState: (state) => state,
    scenarioTemplateKey: (value) => `${value.template_id}:${value.version}`,
    buildScenarioInstanceRequest: ({ template: selected, graphScope }) => ({
      template_id: selected.template_id,
      template_version: selected.version,
      graph_scope: graphScope,
      input_parameters: { a: 1, b: 2 },
      overrides: { description: 'Synthetic instance' },
    }),
    diffScenarioInstance: () => [],
    buildGenerationTaskRequest: (options) => ({
      question_count: options.questionCount,
      coverage_goals: options.coverageGoals,
      instruction: options.instruction,
      include_think: options.includeThink,
      output_mode: options.outputMode,
      ...(options.thinkTemplateRef
        ? { think_template_ref: options.thinkTemplateRef }
        : { think_template: options.thinkTemplate, think_template_version: options.thinkTemplateVersion }),
      ...(options.answerTemplateRef
        ? { answer_template_ref: options.answerTemplateRef }
        : { answer_template: options.answerTemplate, answer_template_version: options.answerTemplateVersion }),
    }),
    buildCoverageIterationRequest: () => ({ }),
    parseMultiTurnJsonField: () => [],
    textLimitError: () => '',
    formatUserFacingError: (error) => error?.message ?? String(error),
    GRAPH_SCOPE_MAX_LENGTH: 200,
    window: { confirm: () => true },
    sessionEpoch,
    generationOperation,
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    stableIdempotencyKey,
    setGenerationSaving: (value) => {
      generationSaving = value
      events.push(`saving:${value}`)
    },
    setGenerationError: (value) => events.push(`error:${value}`),
    setGenerationFailure: () => {},
    setGenerationResult: () => {},
    generationSnapshotRequest: { current: 0 },
    setGenerationSnapshotState: () => {},
    generationInstantiationRequest: { current: 0 },
    setGenerationInstantiationState: () => {},
    generationSnapshots,
    isCurrentSessionEpoch: (left, right) => left === right,
    setGenerationTasks: () => {},
    jobSession: { beginEnqueue: () => 1 },
    trackJob: (...args) => tracked.push(args),
    refreshGenerationTasks: async () => {},
    generationApi: {
      createScenarioSnapshot: (request) => {
        const pending = deferred()
        snapshotCalls.push({ request, pending })
        return pending.promise
      },
      createTask: (request) => {
        const pending = deferred()
        taskCalls.push({ request, pending })
        return pending.promise
      },
      generate: (taskId, request, idempotencyKey) => {
        const pending = deferred()
        generateCalls.push({ taskId, request, idempotencyKey, pending })
        return pending.promise
      },
    },
    FormData: SyntheticFormData,
  }
  const body = flowBody('async function createGenerationTask(event)', 'async function reloadSamples()')
  const createGenerationTask = new Function('context', `with (context) {
    ${body}
    return createGenerationTask
  }`)(context)
  const formValues = {
    graph_scope: 'scope-a',
    question_count: '5',
    coverage_goals: 'Synthetic goal',
    think_template: 'Think template',
    think_template_version: 'think.v1',
    answer_template: 'Answer template',
    answer_template_version: 'answer.v1',
    instruction: '',
    decision_chain_id: '',
    decision_chain_version: '',
    scenario_chain_pair_id: '',
    multi_turn_assistant_turns: '2',
    multi_turn_steps: '[]',
    multi_turn_tools: '[]',
    clarification_triggers: '[]',
    coverage_max_rounds: '2',
    coverage_threshold_percent: '100',
    coverage_max_attempts: '',
  }
  return {
    context,
    events,
    snapshotCalls,
    taskCalls,
    generateCalls,
    tracked,
    generationOperation,
    generationSnapshots,
    sessionEpoch,
    submit: (overrides = {}) => createGenerationTask({
      preventDefault() {},
      currentTarget: { values: { ...formValues, ...overrides } },
    }),
    setGenerationSaving: (value) => {
      generationSaving = value
      events.push(`saving:${value}`)
    },
    get generationSaving() { return generationSaving },
  }
}

test('generation submit rejects duplicate clicks and rotates snapshot/task identity after success', async () => {
  const harness = createGenerationHarness()
  const first = harness.submit()
  const second = harness.submit()
  assert.equal(harness.snapshotCalls.length, 1)
  assert.equal(harness.generationOperation.current.active !== null, true)

  harness.snapshotCalls[0].pending.resolve({ scenario_id: 'scenario-1', snapshot_version: 1 })
  await flush()
  assert.equal(harness.taskCalls.length, 1)
  const taskKey = harness.taskCalls[0].request.idempotency_key
  assert.equal(taskKey, stableIdempotencyKey('generation-task', {
    task_type: 'dataset_generation',
    scenario_id: 'scenario-1',
    scenario_snapshot_version: 1,
    graph_scope: 'scope-a',
    request: {
      question_count: 5,
      coverage_goals: ['Synthetic goal'],
      instruction: '',
      include_think: true,
      output_mode: 'single_turn',
      think_template: 'Think template',
      think_template_version: 'think.v1',
      answer_template: 'Answer template',
      answer_template_version: 'answer.v1',
    },
  }))

  harness.taskCalls[0].pending.resolve({ task_id: 'task-1' })
  await flush()
  assert.equal(harness.generateCalls.length, 1)
  const generateKey = harness.generateCalls[0].idempotencyKey
  assert.match(generateKey, /^generation-task-1:[0-9a-f]{16}$/)

  harness.generateCalls[0].pending.resolve({ job_id: 'job-1' })
  await Promise.all([first, second])
  assert.equal(harness.tracked.length, 1)
  assert.equal(harness.generationSaving, false)
  assert.equal(harness.generationOperation.current.active, null)
  assert.equal(harness.generationSnapshots.current.size, 0, 'a successful enqueue releases the retry snapshot cache')

  const repeat = harness.submit()
  assert.equal(harness.snapshotCalls.length, 2, 'a later intentional submission creates a fresh snapshot')
  harness.snapshotCalls[1].pending.resolve({ scenario_id: 'scenario-2', snapshot_version: 1 })
  await flush()
  assert.equal(harness.taskCalls.length, 2)
  assert.equal(harness.taskCalls[1].request.scenario_id, 'scenario-2')
  const secondTaskKey = harness.taskCalls[1].request.idempotency_key
  assert.notEqual(secondTaskKey, taskKey)
  harness.taskCalls[1].pending.resolve({ task_id: 'task-2' })
  await flush()
  assert.equal(harness.generateCalls.length, 2)
  assert.equal(harness.generateCalls[1].taskId, 'task-2')
  assert.match(harness.generateCalls[1].idempotencyKey, /^generation-task-2:[0-9a-f]{16}$/)
  assert.notEqual(harness.generateCalls[1].idempotencyKey, generateKey)
  harness.generateCalls[1].pending.resolve({ job_id: 'job-2' })
  await repeat
  assert.equal(harness.tracked.length, 2)
  assert.equal(harness.generationSnapshots.current.size, 0)
})

test('an uncertain generation retry reuses the same snapshot and task identity', async () => {
  const harness = createGenerationHarness()
  const first = harness.submit()
  harness.snapshotCalls[0].pending.resolve({ scenario_id: 'scenario-1', snapshot_version: 1 })
  await flush()
  assert.equal(harness.taskCalls.length, 1)
  const taskKey = harness.taskCalls[0].request.idempotency_key

  harness.taskCalls[0].pending.resolve({ task_id: 'task-1' })
  await flush()
  assert.equal(harness.generateCalls.length, 1)
  const generateKey = harness.generateCalls[0].idempotencyKey
  harness.generateCalls[0].pending.reject(new Error('synthetic uncertain network timeout'))
  await first
  assert.equal(harness.generationSnapshots.current.size, 1)
  assert.equal(harness.tracked.length, 0)
  assert.ok(harness.events.some((event) => event.startsWith('error:')))

  const retry = harness.submit()
  assert.equal(harness.snapshotCalls.length, 1)
  await flush()
  assert.equal(harness.taskCalls.length, 2)
  assert.equal(harness.taskCalls[1].request.idempotency_key, taskKey)
  assert.equal(harness.taskCalls[1].request.scenario_id, 'scenario-1')
  assert.equal(harness.taskCalls[1].request.scenario_snapshot_version, 1)
  harness.taskCalls[1].pending.resolve({ task_id: 'task-1' })
  await flush()
  assert.equal(harness.generateCalls.length, 2)
  assert.equal(harness.generateCalls[1].taskId, 'task-1')
  assert.equal(harness.generateCalls[1].idempotencyKey, generateKey)
  harness.generateCalls[1].pending.resolve({ job_id: 'job-1' })
  await retry
  assert.equal(harness.tracked.length, 1)
  assert.equal(harness.generationSnapshots.current.size, 0)
})

test('snapshot cache eviction uses a new task key for a new snapshot instead of conflicting', async () => {
  const harness = createGenerationHarness()
  const original = harness.submit()
  harness.snapshotCalls[0].pending.resolve({ scenario_id: 'scenario-original', snapshot_version: 1 })
  await flush()
  const originalTaskKey = harness.taskCalls[0].request.idempotency_key
  harness.taskCalls[0].pending.resolve({ task_id: 'task-original' })
  await flush()
  harness.generateCalls[0].pending.reject(new Error('synthetic uncertain generate failure'))
  await original
  assert.equal(harness.generationSnapshots.current.size, 1)

  for (let index = 0; index < 20; index += 1) {
    const other = harness.submit({ instruction: `other-${index}` })
    harness.snapshotCalls.at(-1).pending.resolve({
      scenario_id: `scenario-other-${index}`,
      snapshot_version: 1,
    })
    await flush()
    harness.taskCalls.at(-1).pending.reject(new Error('synthetic task failure'))
    await other
  }
  assert.equal(harness.generationSnapshots.current.size, 20)

  const retry = harness.submit()
  assert.equal(harness.snapshotCalls.length, 22)
  harness.snapshotCalls.at(-1).pending.resolve({
    scenario_id: 'scenario-original-retry',
    snapshot_version: 1,
  })
  await flush()
  const retryTaskCall = harness.taskCalls.at(-1)
  assert.equal(retryTaskCall.request.scenario_id, 'scenario-original-retry')
  assert.notEqual(retryTaskCall.request.idempotency_key, originalTaskKey)
  retryTaskCall.pending.resolve({ task_id: 'task-original-retry' })
  await flush()
  assert.equal(harness.generateCalls.at(-1).taskId, 'task-original-retry')
  harness.generateCalls.at(-1).pending.resolve({ job_id: 'job-original-retry' })
  await retry
  assert.equal(harness.tracked.length, 1)
  assert.ok(harness.generationSnapshots.current.size <= 20)
})

test('a generation response after remount is ignored but its snapshot is reused on retry', async () => {
  const harness = createGenerationHarness()
  const stale = harness.submit()
  invalidateDialogOperation(harness.generationOperation.current)
  harness.setGenerationSaving(false)

  harness.snapshotCalls[0].pending.resolve({ scenario_id: 'scenario-1', snapshot_version: 1 })
  await stale
  assert.equal(harness.taskCalls.length, 0)
  assert.equal(harness.tracked.length, 0)

  const retry = harness.submit()
  assert.equal(harness.snapshotCalls.length, 1, 'the snapshot returned to the stale request remains reusable')
  await flush()
  assert.equal(harness.taskCalls.length, 1)
  assert.equal(harness.taskCalls[0].request.scenario_id, 'scenario-1')
  harness.taskCalls[0].pending.resolve({ task_id: 'task-1' })
  await flush()
  harness.generateCalls[0].pending.resolve({ job_id: 'job-1' })
  await retry
  assert.equal(harness.tracked.length, 1)
  assert.equal(harness.generationSnapshots.current.size, 0)
})

test('reset and navigation paths invalidate in-flight mutation operations', () => {
  assert.match(mainSource, /invalidateDialogOperation\(generationOperation\.current\)/)
  assert.match(mainSource, /invalidateDialogOperation\(sampleScoreOperation\.current\)/)
  assert.match(mainSource, /invalidateDialogOperation\(sampleReviewOperation\.current\)/)
  assert.match(mainSource, /invalidateDialogOperation\(exportOperation\.current\)/)
  assert.match(mainSource, /invalidateDialogOperation\(scenarioActionOperation\.current\)/)
  assert.match(mainSource, /invalidateDialogOperation\(userSaveOperation\.current\)/)
  assert.match(mainSource, /invalidateDialogOperation\(generationTemplateSaveOperation\.current\)/)
  assert.match(mainSource, /invalidateDialogOperation\(graphReviewOperation\.current\)/)
  assert.match(mainSource, /ingestSubmittingRef\.current\.add\(document\.document_id\)/)
  assert.match(mainSource, /generationSnapshots\.current\.clear\(\)/)
})

test('all expensive workspace mutations claim an operation synchronously', () => {
  const operations = [
    ['async function saveScenarioReviewSeparation(', 'function reloadSessions()'],
    ['async function saveGenerationTemplate(', 'async function mutateGenerationTemplate('],
    ['async function mutateGenerationTemplate(', 'async function decideGenerationTemplateReview('],
    ['async function decideGenerationTemplateReview(', 'async function loadGenerationInstantiation('],
    ['async function submitGraphReview(', 'async function reloadScenarios()'],
    ['async function publishScenario(', 'async function submitScenarioForReview('],
    ['async function submitScenarioForReview(', 'function openScenarioReview('],
    ['async function decideScenarioReview(', 'async function loadScenarioDiff('],
    ['async function saveUser(event)', 'async function toggleUserActive('],
    ['async function toggleUserActive(', 'function invalidateSessionRequests()'],
    ['async function createGenerationTask(event)', 'async function reloadSamples()'],
    ['async function scoreSelectedSample(event)', 'async function submitSampleReview(status)'],
    ['async function submitSampleReview(status)', 'function clearExportPreflight()'],
    ['async function exportDataset(event)', 'async function previewDatasetExport()'],
  ]
  for (const [start, end] of operations) {
    const body = flowBody(start, end)
    assert.match(body, /beginDialogOperation\(/, `${start} claims synchronously`)
    assert.match(body, /settleDialogOperation\(/, `${start} settles only its own operation`)
  }
  assert.match(exportPolicySource, /savingRef\.current/)
  assert.match(exportPolicySource, /savingRef\.current = true/)
})
