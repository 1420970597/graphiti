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
import {
  beginRequest,
  createRequestState,
  isCurrentRequest,
} from '../src/request-state.js'
import { DEFAULT_PAGE_SIZE, pageRequestKey } from '../src/pagination.js'
import {
  SCENARIO_FORCES_MAX_BYTES,
  SCENARIO_JSON_MAX_BYTES,
  SCENARIO_SEARCH_MAX_LENGTH,
  SCENARIO_STAGES_MAX_BYTES,
  scenarioJsonLimitError,
  textLimitError,
} from '../src/input-limits.js'
import { formatUserFacingError } from '../src/user-facing-errors.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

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

async function waitFor(predicate) {
  for (let attempt = 0; attempt < 50; attempt += 1) {
    if (predicate()) return
    await flush()
  }
  assert.fail('synthetic request did not start')
}

function createScenarioHarness({ dialog = { templateId: '' }, formValues = {} } = {}) {
  const scenarioSaveOperation = createDialogOperationState()
  const scenarioListRequest = createRequestState()
  const sessionEpoch = { current: 1 }
  const scenarioSearchRef = { current: '' }
  const scenarioNameInput = { current: { focus() {} } }
  const createCalls = []
  const listCalls = []
  let scenarioDialog = { ...dialog }
  let scenarioSaving = false
  let scenarioError = ''
  let scenarios = []
  let scenarioState = { loading: false, error: '' }
  let scenarioPage = { offset: 0, hasMore: false, total: 0 }
  const formEntries = {
    name: 'Synthetic scenario',
    description: '',
    initial_situation: '{}',
    forces: '[]',
    objectives: '[]',
    constraints: '[]',
    stages: '[]',
    parameters: '{}',
    units: '{}',
    unit_system: '',
    source: '{}',
    schema_version: 'scenario.template.v1',
    source_reference: '',
    ...formValues,
  }

  const scenariosApi = {
    create: (values) => {
      const request = deferred()
      request.values = values
      createCalls.push(request)
      return request.promise
    },
    createVersion: (templateId, values, expectedVersion) => {
      const request = deferred()
      request.templateId = templateId
      request.values = values
      request.expectedVersion = expectedVersion
      createCalls.push(request)
      return request.promise
    },
    list: (query) => {
      const request = { query, ...deferred() }
      listCalls.push(request)
      return request.promise
    },
  }

  const searchBody = flowBody('function updateScenarioSearch(', 'async function loadScenarios(')
  const saveBody = flowBody('async function saveScenario(event)', 'async function publishScenario(')
  const loadBody = flowBody('async function loadScenarios(', 'async function reloadScenarios(')
  const createHandlers = new Function(
    'event', 'identity', 'includesAnyRole', 'validateScenarioName', 'FormData', 'isJsonObject',
    'scenarioNameInput', 'setScenarioNameError', 'sessionEpoch', 'scenarioSaveOperation',
    'beginDialogOperation', 'isCurrentDialogOperation', 'settleDialogOperation',
    'setScenarioSaving', 'setScenarioError', 'scenarioDialog', 'scenariosApi',
    'setScenarioDialog', 'setScenarioSearch', 'scenarioSearchRef', 'setScenarios',
    'setScenarioState', 'scenarioListRequest', 'beginRequest', 'isCurrentRequest',
    'scenarioPage', 'setScenarioPage', 'pageRequestKey', 'DEFAULT_PAGE_SIZE',
    'textLimitError', 'SCENARIO_SEARCH_MAX_LENGTH', 'formatUserFacingError',
    'scenarioJsonLimitError', 'SCENARIO_JSON_MAX_BYTES', 'SCENARIO_FORCES_MAX_BYTES',
    'SCENARIO_STAGES_MAX_BYTES',
    `${searchBody}\n${saveBody}\n${loadBody}\nreturn { saveScenario, loadScenarios }`,
  )
  const handlers = createHandlers(
    { preventDefault() {}, currentTarget: {} },
    { roles: ['data_admin'] },
    (roles, required) => required.some((role) => roles.includes(role)),
    () => ({ valid: true, value: 'Synthetic scenario' }),
    class SyntheticFormData {
      get(key) {
        return formEntries[key] ?? null
      }
    },
    (value) => Boolean(value) && !Array.isArray(value) && typeof value === 'object',
    scenarioNameInput,
    () => {},
    sessionEpoch,
    { current: scenarioSaveOperation },
    beginDialogOperation,
    isCurrentDialogOperation,
    settleDialogOperation,
    (value) => { scenarioSaving = value },
    (value) => { scenarioError = value },
    scenarioDialog,
    scenariosApi,
    (value) => { scenarioDialog = value },
    (value) => {
      scenarioSearchRef.current = value
    },
    scenarioSearchRef,
    (value) => { scenarios = value },
    (value) => { scenarioState = value },
    { current: scenarioListRequest },
    beginRequest,
    isCurrentRequest,
    scenarioPage,
    (value) => { scenarioPage = typeof value === 'function' ? value(scenarioPage) : value },
    pageRequestKey,
    DEFAULT_PAGE_SIZE,
    textLimitError,
    SCENARIO_SEARCH_MAX_LENGTH,
    formatUserFacingError,
    scenarioJsonLimitError,
    SCENARIO_JSON_MAX_BYTES,
    SCENARIO_FORCES_MAX_BYTES,
    SCENARIO_STAGES_MAX_BYTES,
  )

  return {
    handlers,
    createCalls,
    listCalls,
    sessionEpoch,
    scenarioSaveOperation,
    scenarioSearchRef,
    get scenarioDialog() { return scenarioDialog },
    get scenarioSaving() { return scenarioSaving },
    get scenarioError() { return scenarioError },
    get scenarios() { return scenarios },
    get scenarioState() { return scenarioState },
    openDialog() {
      invalidateDialogOperation(scenarioSaveOperation)
      scenarioDialog = { templateId: '' }
      scenarioSaving = false
      scenarioError = ''
    },
  }
}

test('scenario save serializes structured schema fields for creation and new versions', async () => {
  const structuredForm = {
    description: '  Structured scenario  ',
    initial_situation: '{"area":"north"}',
    forces: '[{"id":"blue"}]',
    objectives: '["Hold the corridor"]',
    constraints: '["Avoid damage"]',
    stages: '[{"id":"s1","name":"Prepare","order":0}]',
    parameters: '{"sea_state":3}',
    units: '{"distance":"km"}',
    unit_system: ' metric ',
    source: '{"reference":"synthetic-plan"}',
    schema_version: 'scenario.template.v1',
    source_reference: '  Synthetic source  ',
  }
  const expectedValues = {
    schema_version: 'scenario.template.v1',
    name: 'Synthetic scenario',
    description: 'Structured scenario',
    initial_situation: { area: 'north' },
    forces: [{ id: 'blue' }],
    objectives: ['Hold the corridor'],
    constraints: ['Avoid damage'],
    stages: [{ id: 's1', name: 'Prepare', order: 0 }],
    parameters: { sea_state: 3 },
    units: { distance: 'km' },
    unit_system: 'metric',
    source: { reference: 'synthetic-plan' },
    source_reference: 'Synthetic source',
  }

  const createHarness = createScenarioHarness({ formValues: structuredForm })
  const createRun = createHarness.handlers.saveScenario({
    preventDefault() {},
    currentTarget: {},
  })
  await waitFor(() => createHarness.createCalls.length === 1)
  assert.deepEqual(createHarness.createCalls[0].values, expectedValues)
  createHarness.createCalls[0].resolve({})
  await waitFor(() => createHarness.listCalls.length === 1)
  createHarness.listCalls[0].resolve({ items: [] })
  await createRun

  const versionHarness = createScenarioHarness({
    dialog: { templateId: 'template-1', expectedVersion: 2 },
    formValues: structuredForm,
  })
  const versionRun = versionHarness.handlers.saveScenario({
    preventDefault() {},
    currentTarget: {},
  })
  await waitFor(() => versionHarness.createCalls.length === 1)
  assert.equal(versionHarness.createCalls[0].templateId, 'template-1')
  assert.equal(versionHarness.createCalls[0].expectedVersion, 2)
  assert.deepEqual(versionHarness.createCalls[0].values, expectedValues)
  versionHarness.createCalls[0].resolve({})
  await waitFor(() => versionHarness.listCalls.length === 1)
  versionHarness.listCalls[0].resolve({ items: [] })
  await versionRun
})

test('a late scenario list from save A cannot overwrite save B list or its state', async () => {
  const harness = createScenarioHarness()
  const runA = harness.handlers.saveScenario({ preventDefault() {}, currentTarget: {} })
  await waitFor(() => harness.createCalls.length === 1)
  harness.createCalls[0].resolve({})
  await waitFor(() => harness.listCalls.length === 1)
  assert.equal(harness.scenarioDialog, null)

  harness.openDialog()
  const runB = harness.handlers.saveScenario({ preventDefault() {}, currentTarget: {} })
  await waitFor(() => harness.createCalls.length === 2)
  harness.createCalls[1].resolve({})
  await waitFor(() => harness.listCalls.length === 2)
  harness.listCalls[1].resolve({ items: ['A', 'B'] })
  await runB
  assert.deepEqual(harness.scenarios, ['A', 'B'])

  harness.listCalls[0].resolve({ items: ['A'] })
  await runA
  assert.deepEqual(harness.scenarios, ['A', 'B'])
})

test('a workspace recovery suppresses a pending save settlement and list refresh', async () => {
  const harness = createScenarioHarness()
  const save = harness.handlers.saveScenario({ preventDefault() {}, currentTarget: {} })
  harness.sessionEpoch.current += 1
  harness.createCalls[0].resolve({})
  await flush()
  for (const request of harness.listCalls) request.resolve({ items: [] })
  await save
  assert.deepEqual(harness.listCalls, [])
  assert.notEqual(harness.scenarioDialog, null)
})

test('a failed scenario list is reported on the page, not in the closed save dialog', async () => {
  const harness = createScenarioHarness()
  const run = harness.handlers.saveScenario({ preventDefault() {}, currentTarget: {} })
  await waitFor(() => harness.createCalls.length === 1)
  harness.createCalls[0].resolve({})
  await waitFor(() => harness.listCalls.length === 1)
  harness.listCalls[0].reject(new Error('synthetic list failure'))
  await run

  assert.equal(harness.scenarioDialog, null)
  assert.equal(harness.scenarioError, '')
  assert.match(harness.scenarioState.error, /场景列表刷新失败：操作失败，请稍后重试/)
  assert.doesNotMatch(harness.scenarioState.error, /synthetic list failure/)
})

test('scenario list success and failure settle only for the newest request and session', async () => {
  const harness = createScenarioHarness()
  const runA = harness.handlers.saveScenario({ preventDefault() {}, currentTarget: {} })
  await waitFor(() => harness.createCalls.length === 1)
  harness.createCalls[0].resolve({})
  await waitFor(() => harness.listCalls.length === 1)

  harness.openDialog()
  const runB = harness.handlers.saveScenario({ preventDefault() {}, currentTarget: {} })
  await waitFor(() => harness.createCalls.length === 2)
  harness.createCalls[1].resolve({})
  await waitFor(() => harness.listCalls.length === 2)
  harness.listCalls[1].reject(new Error('newest failure'))
  await runB
  assert.match(harness.scenarioState.error, /场景列表刷新失败：操作失败，请稍后重试/)
  assert.doesNotMatch(harness.scenarioState.error, /newest failure/)

  harness.listCalls[0].resolve({ items: ['stale'] })
  await runA
  assert.deepEqual(harness.scenarios, [])
  assert.match(harness.scenarioState.error, /场景列表刷新失败：操作失败，请稍后重试/)
  assert.doesNotMatch(harness.scenarioState.error, /newest failure/)

  const runC = harness.handlers.loadScenarios({ query: '' })
  await waitFor(() => harness.listCalls.length === 3)
  harness.sessionEpoch.current += 1
  harness.listCalls[2].resolve({ items: ['after logout'] })
  await runC
  assert.deepEqual(harness.scenarios, [])
})
