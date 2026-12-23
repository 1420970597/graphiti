import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import { DEFAULT_PAGE_SIZE, pageRequestKey } from '../src/pagination.js'
import {
  beginRequest,
  createRequestState,
  invalidateRequest,
  settleRequest,
} from '../src/request-state.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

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
    'async function refreshGenerationTasks()',
    'async function openGenerationTaskDetails(',
  )
  assert.match(refresh, /samplesApi\.counts\(\)/)
  assert.match(refresh, /mergeTaskSampleCounts\(tasks, counts\?\.by_task\)/)
  assert.doesNotMatch(refresh, /samplesApi\.list/)

  const overview = flowBody(
    "if (page !== 'overview' || !tokenPresent)",
    "if (page !== 'generation' || !tokenPresent)",
  )
  assert.match(overview, /samplesApi\.counts\(\)/)
  assert.match(overview, /countPendingReviewStatusCounts\(counts\?\.by_status\)/)
  assert.doesNotMatch(overview, /samplesApi\.list/)
})

test('the task detail pages its samples and keeps the offset it is on', () => {
  const open = flowBody(
    'async function openGenerationTaskDetails(',
    'async function loadMoreGenerationTaskSamples(',
  )
  assert.match(open, /samplesApi\.page\(\{ taskId, limit: DEFAULT_PAGE_SIZE, offset: 0 \}\)/)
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
    generationCandidateRequest: { current: createRequestState() },
    sessionEpoch: { current: 1 },
    setGenerationTaskDetail(update) {
      context.generationTaskDetail = typeof update === 'function'
        ? update(context.generationTaskDetail)
        : update
    },
    generationApi: { getTask: async (taskId) => ({ task_id: taskId }) },
    samplesApi: { page: () => new Promise((resolve) => pages.push(resolve)) },
    normalizeSampleList: (items) => items,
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

test('question evidence paging keeps revision and ignores stale session results', async () => {
  const body = flowBody(
    'async function openGenerationTaskDetails(',
    'async function createGenerationTask(',
  )
  const makeHandlers = new Function('context', `with (context) {
    ${body}
    return { loadQuestionCandidates: loadGenerationQuestionCandidates }
  }`)
  const emptyGenerationTaskDetail = () => ({
    taskId: 'task-a',
    candidates: [],
    candidateRevision: '',
    candidateTotal: null,
    candidateNextOffset: null,
    candidateLoaded: false,
    candidateLoading: false,
    candidateLoadingMore: false,
    candidateError: '',
  })
  const calls = []
  const pending = []
  const context = {
    DEFAULT_PAGE_SIZE,
    beginRequest,
    invalidateRequest,
    settleRequest,
    pageRequestKey,
    emptyGenerationTaskDetail,
    generationTaskDetail: emptyGenerationTaskDetail(),
    generationCandidateRequest: { current: createRequestState() },
    sessionEpoch: { current: 1 },
    setGenerationTaskDetail(update) {
      context.generationTaskDetail = typeof update === 'function'
        ? update(context.generationTaskDetail)
        : update
    },
    generationApi: {
      questionCandidates: (taskId, options) => {
        calls.push({ taskId, options })
        return new Promise((resolve) => pending.push(resolve))
      },
    },
  }
  const handlers = makeHandlers(context)

  const first = handlers.loadQuestionCandidates({ append: false })
  assert.equal(calls[0].taskId, 'task-a')
  assert.deepEqual(calls[0].options, {
    limit: DEFAULT_PAGE_SIZE,
    offset: 0,
    revision: '',
  })
  pending[0]({
    items: [{ sample_id: 'candidate-1' }],
    total: 2,
    next_offset: 1,
    revision: 'revision-1',
  })
  await first
  assert.equal(context.generationTaskDetail.candidateRevision, 'revision-1')
  assert.equal(context.generationTaskDetail.candidateNextOffset, 1)
  assert.deepEqual(context.generationTaskDetail.candidates, [{ sample_id: 'candidate-1' }])

  const more = handlers.loadQuestionCandidates({ append: true })
  assert.deepEqual(calls[1].options, {
    limit: DEFAULT_PAGE_SIZE,
    offset: 1,
    revision: 'revision-1',
  })
  pending[1]({
    items: [{ sample_id: 'candidate-2' }],
    total: 2,
    next_offset: null,
    revision: 'revision-1',
  })
  await more
  assert.deepEqual(context.generationTaskDetail.candidates, [
    { sample_id: 'candidate-1' },
    { sample_id: 'candidate-2' },
  ])
  assert.equal(context.generationTaskDetail.candidateNextOffset, null)

  const stale = handlers.loadQuestionCandidates({ append: false })
  context.sessionEpoch.current = 2
  pending[2]({
    items: [{ sample_id: 'stale-candidate' }],
    total: 1,
    next_offset: null,
    revision: 'revision-2',
  })
  await stale
  assert.equal(context.generationTaskDetail.candidateRevision, 'revision-1')
  assert.deepEqual(context.generationTaskDetail.candidates, [
    { sample_id: 'candidate-1' },
    { sample_id: 'candidate-2' },
  ])
})
