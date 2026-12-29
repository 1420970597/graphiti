import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'
import { createHookHarness, findElement, textOf } from './helpers/hook-harness.js'

let vite
let JobEventDetails
let JobProgress
let jobsApi
let withJobEventsMetadata

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'job-event-pagination-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ JobEventDetails, JobProgress } = await vite.ssrLoadModule('/src/main.jsx'))
  ;({ jobsApi } = await vite.ssrLoadModule('/src/api.js'))
  ;({ withJobEventsMetadata } = await vite.ssrLoadModule('/src/job-pagination.js'))
})

after(async () => {
  await vite?.close()
})

async function flushPromises() {
  await new Promise((resolve) => setImmediate(resolve))
  await new Promise((resolve) => setImmediate(resolve))
}

function event(eventId, eventType = 'progress') {
  return {
    event_id: eventId,
    job_id: 'job-1',
    event_type: eventType,
    status: 'running',
    progress: 50,
    attempt: 1,
    occurred_at: '2026-01-02T03:04:05Z',
  }
}

test('JobProgress turns a failed status poll into an actionable retry control', () => {
  const retried = []
  const job = {
    job_id: 'job-poll-error',
    job_type: 'document_ingest',
    status: 'running',
    progress: 20,
    pollError: '请求超时，请稍后重试',
  }
  const harness = createHookHarness(JobProgress, {
    job,
    canCancel: false,
    onRetryPoll: (target) => retried.push(target.job_id),
  })
  const retry = findElement(harness.tree, (element) => (
    typeof element.props?.onClick === 'function' && textOf(element).includes('重试读取状态')
  ))
  assert.ok(retry, 'a poll failure exposes a retry action')
  assert.match(textOf(harness.tree), /请求超时，请稍后重试/)
  retry.props.onClick()
  assert.deepEqual(retried, ['job-poll-error'])
  harness.unmount()
})

test('job event details surface a failed read and let the user retry immediately', async () => {
  const calls = []
  jobsApi.events = async (jobId, limit, options = {}) => {
    calls.push({ jobId, limit, beforeEventId: options.beforeEventId ?? null })
    if (calls.length === 1) throw new Error('offline')
    return withJobEventsMetadata([event(1, 'succeeded')], {
      total: 1,
      limit: 10,
      hasMore: false,
      nextBeforeEventId: null,
    })
  }

  const harness = createHookHarness(JobEventDetails, {
    job: { job_id: 'job-1', job_type: 'document_ingest', status: 'succeeded' },
  })
  const details = findElement(harness.tree, (element) => element.type === 'details')
  details.props.onToggle({ currentTarget: { open: true } })
  await flushPromises()

  assert.equal(calls.length, 1)
  assert.match(textOf(harness.tree), /读取失败：offline/)
  const retry = findElement(harness.tree, (element) => (
    typeof element.props?.onClick === 'function' && textOf(element).includes('重试读取')
  ))
  assert.ok(retry, 'failed event read exposes a retry action')

  retry.props.onClick()
  await flushPromises()
  assert.equal(calls.length, 2)
  assert.doesNotMatch(textOf(harness.tree), /读取失败：offline/)
  assert.match(textOf(harness.tree), /已完成/)
  harness.unmount()
})

test('job event details surface truncation and load older pages with the cursor', async () => {
  const calls = []
  jobsApi.events = async (jobId, limit, options = {}) => {
    calls.push({ jobId, limit, beforeEventId: options.beforeEventId ?? null })
    if (options.beforeEventId === null || options.beforeEventId === undefined) {
      return withJobEventsMetadata(
        [event(3), event(4, 'succeeded')],
        { total: 4, limit: 2, hasMore: true, nextBeforeEventId: 3 },
      )
    }
    if (options.beforeEventId === 3) {
      return withJobEventsMetadata(
        [event(1, 'enqueued'), event(2, 'claimed')],
        { total: 4, limit: 2, hasMore: false, nextBeforeEventId: null },
      )
    }
    return []
  }

  const harness = createHookHarness(JobEventDetails, {
    job: { job_id: 'job-1', job_type: 'document_ingest', status: 'succeeded' },
  })
  const details = findElement(harness.tree, (element) => element.type === 'details')
  assert.ok(details)
  details.props.onToggle({ currentTarget: { open: true } })
  await flushPromises()

  assert.deepEqual(calls, [
    { jobId: 'job-1', limit: 10, beforeEventId: null },
  ])
  const loadingText = textOf(harness.tree)
  assert.match(loadingText, /已显示 2 \/ 共 4 条记录，仅显示部分历史/)
  const loadOlder = findElement(harness.tree, (element) => (
    typeof element.props?.onClick === 'function' && textOf(element).includes('加载更早记录')
  ))
  assert.ok(loadOlder, 'truncated event history exposes a continuation control')

  loadOlder.props.onClick()
  await flushPromises()

  assert.deepEqual(calls, [
    { jobId: 'job-1', limit: 10, beforeEventId: null },
    { jobId: 'job-1', limit: 10, beforeEventId: 3 },
  ])
  const completeText = textOf(harness.tree)
  assert.match(completeText, /已显示 4 \/ 共 4 条记录/)
  assert.doesNotMatch(completeText, /仅显示部分历史/)
  assert.equal(
    findElement(harness.tree, (element) => (
      typeof element.props?.onClick === 'function' && textOf(element).includes('加载更早记录')
    )),
    null,
  )
  harness.unmount()
})
