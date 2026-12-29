import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import { DEFAULT_PAGE_SIZE, pageRequestKey } from '../src/pagination.js'
import { formatUserFacingError } from '../src/user-facing-errors.js'
import {
  beginRequest,
  createRequestState,
  invalidateRequest,
  isCurrentRequest,
  settleRequest,
} from '../src/request-state.js'

const mainSource = workspaceSource

function flowBody(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

test('task and overview views use grouped counts instead of per-task sample lists', () => {
  assert.doesNotMatch(mainSource, /samplesApi\.list\(\{ taskId/)

  const refresh = flowBody(
    'async function refreshGenerationTasks(',
    'async function openGenerationTaskDetails(',
  )
  assert.match(refresh, /samplesApi\.counts\(/)
  assert.match(refresh, /mergeTaskSampleCounts\(tasks, counts\?\.by_task\)/)
  assert.match(refresh, /generationApi\.listTasks\(\{ limit: DEFAULT_PAGE_SIZE, offset/)
  assert.match(refresh, /readListMetadata\(tasks\)/)
  assert.doesNotMatch(refresh, /samplesApi\.list/)

  const overview = flowBody(
    "if (page !== 'overview' || !tokenPresent)",
    "if (page !== 'generation' || !tokenPresent)",
  )
  assert.match(overview, /samplesApi\.counts\(/)
  assert.match(overview, /countPendingReviewStatusCounts\(counts\?\.by_status\)/)
  assert.doesNotMatch(overview, /samplesApi\.list/)
})

test('the task detail pages its samples and keeps the offset it is on', () => {
  const open = flowBody(
    'async function openGenerationTaskDetails(',
    'async function loadMoreGenerationTaskSamples(',
  )
  assert.match(open, /samplesApi\.page\(\{ taskId, limit: DEFAULT_PAGE_SIZE, offset: 0 \}/)
  assert.match(open, /nextOffset: typeof samplePageResult\?\.next_offset === 'number'/)

  const more = flowBody(
    'async function loadMoreGenerationTaskSamples(',
    'async function createGenerationTask(',
  )
  assert.match(more, /samplesApi\.page\(\{/)
  assert.match(more, /offset: nextOffset/)
  assert.match(more, /current\.taskId !== taskId \? current/)
})

test('large workspace lists expose bounded page controls and explicit truncation', () => {
  assert.match(mainSource, /还有更早的导出记录/)
  assert.match(mainSource, /加载更多样本/)
  assert.match(mainSource, /上一页/)
  assert.match(mainSource, /下一页/)
  assert.match(mainSource, /已加载 \$\{reviewSamples\.length\}/)
})

test('reopening the same task ignores a page from the previous dialog', async () => {
  const body = flowBody(
    'async function openGenerationTaskDetails(',
    'async function createGenerationTask(',
  )
  const makeHandlers = new Function('context', `with (context) {
    ${body}
    return { openGenerationTaskDetails, loadMoreGenerationTaskSamples }
  }`)
  const emptyGenerationTaskDetail = () => ({ samples: [], nextOffset: null })
  const pages = []
  const context = {
    DEFAULT_PAGE_SIZE,
    beginRequest,
    invalidateRequest,
    settleRequest,
    pageRequestKey,
    emptyGenerationTaskDetail,
    generationTaskDetail: emptyGenerationTaskDetail(),
    generationTaskDetailRequest: { current: createRequestState() },
    sessionEpoch: { current: 1 },
    setGenerationTaskDetail(update) {
      context.generationTaskDetail = typeof update === 'function'
        ? update(context.generationTaskDetail)
        : update
    },
    generationApi: { getTask: async (taskId) => ({ task_id: taskId }) },
    samplesApi: { page: () => new Promise((resolve) => pages.push(resolve)) },
    normalizeSampleList: (items) => items,
    isAbortError: (error) => error?.name === 'AbortError',
    formatUserFacingError,
  }
  const handlers = makeHandlers(context)
  const page = (sampleId, nextOffset) => ({ items: [{ sample_id: sampleId }], total: 2, next_offset: nextOffset })

  const firstOpen = handlers.openGenerationTaskDetails('task-a')
  pages[0](page('first-open', 1))
  await firstOpen

  const oldNextPage = handlers.loadMoreGenerationTaskSamples()
  context.setGenerationTaskDetail(emptyGenerationTaskDetail())
  const secondOpen = handlers.openGenerationTaskDetails('task-a')
  pages[2](page('second-open', 1))
  await secondOpen
  pages[1](page('stale-next-page', null))
  await oldNextPage

  assert.deepEqual(context.generationTaskDetail.samples, [{ sample_id: 'second-open' }])
  assert.equal(context.generationTaskDetail.nextOffset, 1)
})

function deferred() {
  let resolve
  let reject
  const promise = new Promise((settle, fail) => {
    resolve = settle
    reject = fail
  })
  return { promise, resolve, reject }
}

function abortError() {
  const error = new Error('The operation was aborted.')
  error.name = 'AbortError'
  return error
}

test('opening another task or closing details aborts prior task detail and pagination requests', async () => {
  const body = flowBody(
    'async function openGenerationTaskDetails(',
    'async function createGenerationTask(',
  )
  const calls = []
  const empty = () => ({
    open: false,
    loading: false,
    error: '',
    taskId: '',
    task: null,
    samples: [],
    total: null,
    nextOffset: null,
    loadingMore: false,
  })
  const context = {
    DEFAULT_PAGE_SIZE,
    beginRequest,
    settleRequest,
    invalidateRequest,
    pageRequestKey,
    emptyGenerationTaskDetail: empty,
    generationTaskDetail: empty(),
    generationTaskDetailRequest: { current: createRequestState() },
    sessionEpoch: { current: 1 },
    setGenerationTaskDetail(update) {
      context.generationTaskDetail = typeof update === 'function'
        ? update(context.generationTaskDetail)
        : update
    },
    normalizeSampleList: (items) => items,
    isAbortError: (error) => error?.name === 'AbortError',
    formatUserFacingError,
    generationApi: {
      getTask: (taskId, options) => {
        const req = deferred()
        calls.push({ kind: 'task', taskId, options, req })
        options.signal.addEventListener('abort', () => req.reject(abortError()), { once: true })
        return req.promise
      },
    },
    samplesApi: {
      page: (options, requestOptions) => {
        const req = deferred()
        calls.push({ kind: 'page', options, options2: requestOptions, req })
        requestOptions.signal.addEventListener('abort', () => req.reject(abortError()), { once: true })
        return req.promise
      },
    },
  }
  const handlers = new Function('context', `with (context) {
    ${body}
    return { openGenerationTaskDetails, loadMoreGenerationTaskSamples, closeGenerationTaskDetails }
  }`)(context)

  const first = handlers.openGenerationTaskDetails('task-a')
  assert.equal(calls.length, 2)
  const firstTask = calls[0]
  const firstPage = calls[1]
  assert.equal(firstTask.options.signal.aborted, false)
  assert.equal(firstPage.options2.signal.aborted, false)

  const second = handlers.openGenerationTaskDetails('task-b')
  assert.equal(firstTask.options.signal.aborted, true)
  assert.equal(firstPage.options2.signal.aborted, true)
  assert.equal(calls[2].options.signal.aborted, false)
  assert.equal(calls[3].options2.signal.aborted, false)

  calls[2].req.resolve({ task_id: 'task-b' })
  calls[3].req.resolve({
    items: [{ sample_id: 'sample-b1' }],
    total: 2,
    next_offset: 1,
  })
  await second
  await first
  assert.equal(context.generationTaskDetail.taskId, 'task-b')
  assert.deepEqual(context.generationTaskDetail.samples, [{ sample_id: 'sample-b1' }])
  assert.equal(context.generationTaskDetail.nextOffset, 1)

  const more = handlers.loadMoreGenerationTaskSamples()
  assert.equal(calls.length, 5)
  const moreCall = calls[4]
  assert.equal(moreCall.kind, 'page')
  assert.equal(moreCall.options.offset, 1)
  assert.equal(moreCall.options2.signal.aborted, false)
  handlers.closeGenerationTaskDetails()
  assert.equal(moreCall.options2.signal.aborted, true)
  await more
  assert.equal(context.generationTaskDetail.open, false)
  assert.equal(context.generationTaskDetail.loadingMore, false)
})

test('generation task refresh supersedes and aborts the previous refresh', async () => {
  const body = flowBody(
    'async function refreshGenerationTasks(',
    'async function openGenerationTaskDetails(',
  )
  const generationTasksRequest = { current: createRequestState() }
  const calls = []
  let state = { loading: false, error: '' }
  let tasks = []
  let taskPage = { offset: 0, total: null, nextOffset: null, hasMore: false }
  const context = {
    sessionEpoch: { current: 1 },
    beginRequest,
    isCurrentRequest,
    isAbortError: (error) => error?.name === 'AbortError',
    pageRequestKey,
    readListMetadata: () => null,
    DEFAULT_PAGE_SIZE,
    get generationTaskPage() { return taskPage },
    setGenerationTaskPage(value) { taskPage = value },
    formatUserFacingError,
    generationTasksRequest,
    mergeTaskSampleCounts: (items) => items.map((item) => ({ ...item, sampleCount: 0 })),
    setGenerationTaskState(value) { state = value },
    setGenerationTasks(value) { tasks = value },
    generationApi: {
      listTasks: (options) => {
        const req = deferred()
        calls.push({ kind: 'tasks', options, req })
        options.signal.addEventListener('abort', () => req.reject(abortError()), { once: true })
        return req.promise
      },
    },
    samplesApi: {
      counts: (_params, options) => {
        const req = deferred()
        calls.push({ kind: 'counts', options, req })
        options.signal.addEventListener('abort', () => req.reject(abortError()), { once: true })
        return req.promise
      },
    },
  }
  const refreshGenerationTasks = new Function('context', `with (context) {
    ${body}
    return refreshGenerationTasks
  }`)(context)

  const first = refreshGenerationTasks()
  assert.equal(calls.length, 2)
  assert.equal(calls[0].options.signal.aborted, false)
  assert.equal(calls[1].options.signal.aborted, false)
  const second = refreshGenerationTasks()
  assert.equal(calls[0].options.signal.aborted, true)
  assert.equal(calls[1].options.signal.aborted, true)
  assert.equal(calls[2].options.signal.aborted, false)
  assert.equal(calls[3].options.signal.aborted, false)

  calls[2].req.resolve([{ task_id: 'task-b' }])
  calls[3].req.resolve({ by_task: { 'task-b': 2 } })
  await second
  await first
  assert.equal(state.loading, false)
  assert.equal(state.error, '')
  assert.deepEqual(tasks, [{ task_id: 'task-b', sampleCount: 0 }])
})
