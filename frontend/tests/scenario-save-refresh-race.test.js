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
import { SCENARIO_SEARCH_MAX_LENGTH, textLimitError } from '../src/input-limits.js'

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

function createScenarioHarness() {
  const scenarioSaveOperation = createDialogOperationState()
  const scenarioListRequest = createRequestState()
  const sessionEpoch = { current: 1 }
  const scenarioSearchRef = { current: '' }
  const scenarioNameInput = { current: { focus() {} } }
  const createCalls = []
  const listCalls = []
  let scenarioDialog = { templateId: '' }
  let scenarioSaving = false
  let scenarioError = ''
  let scenarios = []
  let scenarioState = { loading: false, error: '' }
  let scenarioPage = { offset: 0, hasMore: false, total: 0 }

  const scenariosApi = {
    create: () => {
      const request = deferred()
      createCalls.push(request)
      return request.promise
    },
    createVersion: () => {
      const request = deferred()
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
    'textLimitError', 'SCENARIO_SEARCH_MAX_LENGTH',
    `${searchBody}\n${saveBody}\n${loadBody}\nreturn { saveScenario, loadScenarios }`,
  )
  const handlers = createHandlers(
    { preventDefault() {}, currentTarget: {} },
    { roles: ['data_admin'] },
    (roles, required) => required.some((role) => roles.includes(role)),
    () => ({ valid: true, value: 'Synthetic scenario' }),
    class SyntheticFormData {
      get(key) {
        return {
          name: 'Synthetic scenario',
          description: '',
          initial_situation: '{}',
          forces: '[]',
          objectives: '[]',
          constraints: '[]',
          parameters: '{}',
          source_reference: '',
        }[key] ?? null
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
  assert.match(harness.scenarioState.error, /场景列表刷新失败：synthetic list failure/)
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
  assert.match(harness.scenarioState.error, /newest failure/)

  harness.listCalls[0].resolve({ items: ['stale'] })
  await runA
  assert.deepEqual(harness.scenarios, [])
  assert.match(harness.scenarioState.error, /newest failure/)

  const runC = harness.handlers.loadScenarios({ query: '' })
  await waitFor(() => harness.listCalls.length === 3)
  harness.sessionEpoch.current += 1
  harness.listCalls[2].resolve({ items: ['after logout'] })
  await runC
  assert.deepEqual(harness.scenarios, [])
})
