import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import {
  beginRequest,
  createRequestState,
  isCurrentRequest,
} from '../src/request-state.js'
import {
  EXPORT_HISTORY_PAGE_SIZE,
  pageRequestKey,
  probePageSize,
  splitProbedPage,
} from '../src/pagination.js'
import { formatUserFacingError } from '../src/user-facing-errors.js'

const mainSource = workspaceSource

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
  const listArguments = []
  let exportHistory = []
  let exportHistoryPage = { offset: 0, hasMore: false }
  let exportHistoryState = {
    loading: false,
    error: '',
    refreshError: '',
    actionId: '',
  }

  const datasetsApi = {
    listExports: (options) => {
      const request = deferred()
      listCalls.push(request)
      listArguments.push(options)
      return request.promise
    },
  }
  const setExportHistory = (value) => { exportHistory = value }
  const setExportHistoryPage = (value) => { exportHistoryPage = value }
  const setExportHistoryState = (update) => {
    exportHistoryState = typeof update === 'function' ? update(exportHistoryState) : update
  }
  const body = flowBody('async function reloadExportHistory(', 'async function downloadExportRecord(')
  const reloadExportHistory = new Function(
    'sessionEpoch', 'exportHistoryRequest', 'exportHistoryPage', 'beginRequest',
    'isCurrentRequest', 'pageRequestKey', 'probePageSize', 'splitProbedPage',
    'EXPORT_HISTORY_PAGE_SIZE', 'setExportHistoryState', 'datasetsApi',
    'setExportHistory', 'setExportHistoryPage', 'formatUserFacingError',
    `${body}\nreturn reloadExportHistory`,
  )(
    sessionEpoch,
    { current: exportHistoryRequest },
    exportHistoryPage,
    beginRequest,
    isCurrentRequest,
    pageRequestKey,
    probePageSize,
    splitProbedPage,
    EXPORT_HISTORY_PAGE_SIZE,
    setExportHistoryState,
    datasetsApi,
    setExportHistory,
    setExportHistoryPage,
    formatUserFacingError,
  )

  return {
    reloadExportHistory,
    listCalls,
    listArguments,
    sessionEpoch,
    get exportHistory() { return exportHistory },
    get exportHistoryPage() { return exportHistoryPage },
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
    'URL', 'document', 'window', 'formatUserFacingError',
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
    formatUserFacingError,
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
  assert.match(harness.exportHistoryState.refreshError, /操作失败，请稍后重试/)
  assert.doesNotMatch(harness.exportHistoryState.refreshError, /A list failure/)
  assert.equal(harness.exportHistoryState.loading, false)
})

test('export history asks for one extra record so a full page is never a silent limit', async () => {
  const harness = createExportHistoryHarness()
  const run = harness.reloadExportHistory()
  await Promise.resolve()
  harness.listCalls[0].resolve(
    Array.from({ length: EXPORT_HISTORY_PAGE_SIZE + 1 }, (_, index) => `export-${index}`),
  )
  await run

  assert.deepEqual(harness.listArguments[0], {
    limit: EXPORT_HISTORY_PAGE_SIZE + 1,
    offset: 0,
  })
  assert.equal(harness.exportHistory.length, EXPORT_HISTORY_PAGE_SIZE)
  assert.equal(harness.exportHistoryPage.hasMore, true)
  assert.equal(harness.exportHistoryPage.offset, 0)
})

test('export history reaches older pages and rejects a response a newer offset superseded', async () => {
  const harness = createExportHistoryHarness()
  const firstPage = harness.reloadExportHistory({ offset: 0 })
  await Promise.resolve()
  harness.listCalls[0].resolve(['first'])
  await firstPage
  assert.deepEqual(harness.exportHistory, ['first'])

  const secondPage = harness.reloadExportHistory({ offset: EXPORT_HISTORY_PAGE_SIZE })
  const backToFirst = harness.reloadExportHistory({ offset: 0 })
  await Promise.resolve()
  harness.listCalls[1].resolve(['second'])
  await secondPage
  assert.deepEqual(harness.exportHistory, ['first'])

  harness.listCalls[2].resolve(['first-again'])
  await backToFirst
  assert.deepEqual(harness.exportHistory, ['first-again'])
  assert.deepEqual(harness.exportHistoryPage, { offset: 0, hasMore: false })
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
