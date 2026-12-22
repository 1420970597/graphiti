import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import {
  beginRequest,
  createRequestState,
  isCurrentRequest,
} from '../src/request-state.js'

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

function createExportHistoryHarness() {
  const exportHistoryRequest = createRequestState()
  const sessionEpoch = { current: 1 }
  const listCalls = []
  let exportHistory = []
  let exportHistoryState = {
    loading: false,
    error: '',
    refreshError: '',
    actionId: '',
  }

  const datasetsApi = {
    listExports: () => {
      const request = deferred()
      listCalls.push(request)
      return request.promise
    },
  }
  const setExportHistory = (value) => { exportHistory = value }
  const setExportHistoryState = (update) => {
    exportHistoryState = typeof update === 'function' ? update(exportHistoryState) : update
  }
  const body = flowBody('async function reloadExportHistory(', 'async function downloadExportRecord(')
  const reloadExportHistory = new Function(
    'sessionEpoch', 'exportHistoryRequest', 'beginRequest', 'isCurrentRequest',
    'setExportHistoryState', 'datasetsApi', 'setExportHistory',
    `${body}\nreturn reloadExportHistory`,
  )(
    sessionEpoch,
    { current: exportHistoryRequest },
    beginRequest,
    isCurrentRequest,
    setExportHistoryState,
    datasetsApi,
    setExportHistory,
  )

  return {
    reloadExportHistory,
    listCalls,
    sessionEpoch,
    get exportHistory() { return exportHistory },
    get exportHistoryState() { return exportHistoryState },
    setAction({ actionId, error = '' }) {
      exportHistoryState = { ...exportHistoryState, actionId, error }
    },
  }
}

function createExportActionHarness() {
  const exportHistoryAction = createRequestState()
  const sessionEpoch = { current: 1 }
  const downloadCalls = []
  const anchors = []
  let exportHistoryState = {
    loading: false,
    error: '',
    refreshError: '',
    actionId: '',
  }
  const datasetsApi = {
    downloadExport: () => {
      const request = deferred()
      downloadCalls.push(request)
      return request.promise
    },
  }
  const setExportHistoryState = (update) => {
    exportHistoryState = typeof update === 'function' ? update(exportHistoryState) : update
  }
  const document = {
    createElement: () => ({
      click() { anchors.push(this.href) },
      remove() {},
    }),
    body: { append() {} },
  }
  const URL = {
    createObjectURL: () => 'blob:synthetic-export',
    revokeObjectURL() {},
  }
  const window = { setTimeout: (callback) => callback() }
  const beginBody = flowBody(
    'function beginExportHistoryAction(',
    'function isCurrentExportHistoryAction(',
  )
  const currentBody = flowBody(
    'function isCurrentExportHistoryAction(',
    'function settleExportHistoryAction(',
  )
  const settleBody = flowBody(
    'function settleExportHistoryAction(',
    'async function reloadExportHistory(',
  )
  const downloadBody = flowBody(
    'async function downloadExportRecord(',
    'function openExportRevoke(',
  )
  const handlers = new Function(
    'sessionEpoch', 'exportHistoryAction', 'beginRequest', 'isCurrentRequest',
    'setExportHistoryState', 'getWorkspaceCapabilities', 'identity', 'datasetsApi',
    'URL', 'document', 'window',
    `${beginBody}\n${currentBody}\n${settleBody}\n${downloadBody}\n` +
      'return { beginExportHistoryAction, isCurrentExportHistoryAction, settleExportHistoryAction, downloadExportRecord }',
  )(
    sessionEpoch,
    { current: exportHistoryAction },
    beginRequest,
    isCurrentRequest,
    setExportHistoryState,
    () => ({ exportDownload: true }),
    { roles: ['data_admin'] },
    datasetsApi,
    URL,
    document,
    window,
  )

  return {
    handlers,
    downloadCalls,
    anchors,
    sessionEpoch,
    get exportHistoryState() { return exportHistoryState },
    setActionError(error) {
      exportHistoryState = { ...exportHistoryState, error }
    },
  }
}

test('the export history view renders refresh recovery separately from action failure', () => {
  assert.match(
    mainSource,
    /\{exportHistoryState\.refreshError && <Callout variant="danger" title="导出历史刷新失败" description=\{exportHistoryState\.refreshError\} \/>\}/,
  )
})

test('the revoke dialog shows its own failure while remaining open', () => {
  const dialog = flowBody('{exportRevokeTarget && <Modal', 'function renderSettings(')
  assert.match(dialog, /description=\{exportRevokeError\}/)
})

test('a late download settlement keeps a newer revoke action and still delivers the file', async () => {
  const harness = createExportActionHarness()
  const downloadA = harness.handlers.downloadExportRecord({
    export_id: 'export-a',
    file_name: 'a.json',
  })
  harness.handlers.beginExportHistoryAction('export-b')
  harness.setActionError('B synthetic failure')

  harness.downloadCalls[0].resolve({ blob: 'synthetic', fileName: 'a.json' })
  await downloadA

  assert.equal(harness.exportHistoryState.actionId, 'export-b')
  assert.equal(harness.exportHistoryState.error, 'B synthetic failure')
  assert.deepEqual(harness.anchors, ['blob:synthetic-export'])
})

test('a late download failure cannot replace a newer revoke action error', async () => {
  const harness = createExportActionHarness()
  const downloadA = harness.handlers.downloadExportRecord({
    export_id: 'export-a',
    file_name: 'a.json',
  })
  harness.handlers.beginExportHistoryAction('export-b')
  harness.setActionError('B synthetic failure')

  harness.downloadCalls[0].reject(new Error('A synthetic failure'))
  await downloadA

  assert.equal(harness.exportHistoryState.actionId, 'export-b')
  assert.equal(harness.exportHistoryState.error, 'B synthetic failure')
})

test('a late export history reload cannot clear a newer row action or its error', async () => {
  const harness = createExportHistoryHarness()
  const runA = harness.reloadExportHistory()
  await Promise.resolve()
  harness.setAction({ actionId: 'export-b', error: 'B synthetic failure' })

  harness.listCalls[0].resolve(['A'])
  await runA
  assert.deepEqual(harness.exportHistory, ['A'])
  assert.equal(harness.exportHistoryState.actionId, 'export-b')
  assert.equal(harness.exportHistoryState.error, 'B synthetic failure')
  assert.equal(harness.exportHistoryState.refreshError, '')
})

test('a failed export history reload is separate from a newer row action error', async () => {
  const harness = createExportHistoryHarness()
  const runA = harness.reloadExportHistory()
  await Promise.resolve()
  harness.setAction({ actionId: 'export-b', error: 'B synthetic failure' })

  harness.listCalls[0].reject(new Error('A list failure'))
  await runA
  assert.equal(harness.exportHistoryState.actionId, 'export-b')
  assert.equal(harness.exportHistoryState.error, 'B synthetic failure')
  assert.equal(harness.exportHistoryState.refreshError, 'A list failure')
  assert.equal(harness.exportHistoryState.loading, false)
})

test('export history settles only the newest request and ignores a previous session', async () => {
  const harness = createExportHistoryHarness()
  const runA = harness.reloadExportHistory()
  const runB = harness.reloadExportHistory()
  await Promise.resolve()

  harness.listCalls[1].resolve(['B'])
  await runB
  assert.deepEqual(harness.exportHistory, ['B'])

  harness.listCalls[0].reject(new Error('stale A failure'))
  await runA
  assert.deepEqual(harness.exportHistory, ['B'])
  assert.equal(harness.exportHistoryState.refreshError, '')

  const runC = harness.reloadExportHistory()
  await Promise.resolve()
  harness.sessionEpoch.current += 1
  harness.listCalls[2].resolve(['after logout'])
  await runC
  assert.deepEqual(harness.exportHistory, ['B'])
})
