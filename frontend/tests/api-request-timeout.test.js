import assert from 'node:assert/strict'
import test from 'node:test'
import { datasetsApi, documentsApi, jobsApi, samplesApi } from '../src/api.js'

// Mirrors the transport policy in api.js: ordinary reads/writes/polling settle
// in 30s, synchronously long operations get 10 minutes.
const ORDINARY_TIMEOUT_MS = 30_000
const LONG_TIMEOUT_MS = 10 * 60_000
const SESSION_KEY = 'graphitiBusinessToken'

function setupTransport(handler) {
  const previousFetch = globalThis.fetch
  const previousSessionStorage = globalThis.sessionStorage
  const calls = []
  globalThis.sessionStorage = {
    getItem(key) {
      return key === SESSION_KEY ? 'synthetic-session' : null
    },
    setItem() {},
    removeItem() {},
  }
  globalThis.fetch = (url, options = {}) => {
    const call = { url, options, signal: options.signal }
    calls.push(call)
    return handler(call)
  }
  return {
    calls,
    restore() {
      globalThis.fetch = previousFetch
      globalThis.sessionStorage = previousSessionStorage
    },
  }
}

function abortError() {
  return new DOMException('The operation was aborted.', 'AbortError')
}

// Synthetic transport behavior: a request (or body read) that never settles
// until its signal aborts, exactly like fetch.
function hangUntilAbort(signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason ?? abortError())
      return
    }
    signal.addEventListener('abort', () => reject(signal.reason ?? abortError()), { once: true })
  })
}

function jsonResponse(payload, { status = 200 } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => null },
    json: async () => payload,
  }
}

function blobResponse({ blob = new Blob(['synthetic-bytes']), headers = {} } = {}) {
  return {
    ok: true,
    status: 200,
    headers: { get: (name) => headers[name] ?? null },
    blob: async () => blob,
  }
}

async function waitFor(predicate) {
  for (let attempt = 0; attempt < 20 && !predicate(); attempt += 1) {
    await new Promise((resolve) => setImmediate(resolve))
  }
  assert.equal(predicate(), true, 'expected transport step to start')
}

test('a read that never returns headers times out once and releases the tick', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const fixture = setupTransport(({ signal }) => hangUntilAbort(signal))
  try {
    const pending = jobsApi.get('job-synthetic')
    t.mock.timers.tick(ORDINARY_TIMEOUT_MS)
    await assert.rejects(pending, (error) => {
      assert.equal(error.name, 'TimeoutError')
      assert.match(error.message, /请求超时/)
      return true
    })
    assert.equal(fixture.calls.length, 1, 'a timed-out read must not be retried')
    assert.equal(fixture.calls[0].url, '/api/v1/jobs/job-synthetic')
  } finally {
    fixture.restore()
  }
})

test('the budget keeps running while a successful response body is consumed', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let bodyStarted = false
  const fixture = setupTransport(({ signal }) => Promise.resolve({
    ok: true,
    status: 200,
    headers: { get: () => null },
    json: () => {
      bodyStarted = true
      return hangUntilAbort(signal)
    },
  }))
  try {
    const pending = jobsApi.get('job-synthetic')
    await waitFor(() => bodyStarted)
    t.mock.timers.tick(ORDINARY_TIMEOUT_MS)
    await assert.rejects(pending, { name: 'TimeoutError' })
  } finally {
    fixture.restore()
  }
})

test('a completed long request clears its timer and caller listener', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const listeners = { added: 0, removed: 0 }
  const callerSignal = {
    aborted: false,
    reason: undefined,
    addEventListener() {
      listeners.added += 1
    },
    removeEventListener() {
      listeners.removed += 1
    },
  }
  const fixture = setupTransport(() => Promise.resolve(blobResponse({
    headers: {
      'Content-Disposition': 'attachment; filename="synthetic-export.jsonl"',
      'X-Dataset-Schema-Version': 'alpaca-v1',
      'X-Dataset-Export-ID': 'export-synthetic-1',
    },
  })))
  try {
    const result = await datasetsApi.export({ format: 'jsonl' }, { signal: callerSignal })
    assert.equal(result.fileName, 'synthetic-export.jsonl')
    assert.equal(result.schemaVersion, 'alpaca-v1')
    assert.equal(result.exportId, 'export-synthetic-1')
    assert.deepEqual(listeners, { added: 1, removed: 1 })
    t.mock.timers.tick(LONG_TIMEOUT_MS)
    assert.equal(fixture.calls[0].signal.aborted, false, 'timer must be cleared after success')
  } finally {
    fixture.restore()
  }
})

test('a caller abort settles the request immediately without a timeout', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const controller = new AbortController()
  const fixture = setupTransport(({ signal }) => hangUntilAbort(signal))
  try {
    const pending = datasetsApi.export({ format: 'jsonl' }, { signal: controller.signal })
    controller.abort()
    await assert.rejects(pending, (error) => {
      assert.equal(error.name, 'AbortError')
      return true
    })
    assert.equal(fixture.calls.length, 1)
    t.mock.timers.tick(LONG_TIMEOUT_MS)
    assert.equal(fixture.calls[0].signal.aborted, true)
  } finally {
    fixture.restore()
  }
})

test('synchronous long writes survive the ordinary budget and stop at the long one', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const fixture = setupTransport(({ signal }) => hangUntilAbort(signal))
  try {
    const pending = [
      datasetsApi.export({ format: 'grpo' }),
      samplesApi.score('sample-1', {}),
      documentsApi.applyChunkProfile('doc-1', {}),
    ]
    const settlements = Promise.all(pending.map((request) => assert.rejects(request, {
      name: 'TimeoutError',
      message: /服务端可能已处理/,
    })))
    t.mock.timers.tick(ORDINARY_TIMEOUT_MS)
    const earlyAborts = fixture.calls.filter(({ signal }) => signal.aborted).map(({ url }) => url)
    t.mock.timers.tick(LONG_TIMEOUT_MS - ORDINARY_TIMEOUT_MS)
    await settlements
    assert.deepEqual(earlyAborts, [], 'all three synchronous writes use the long budget')
    assert.equal(fixture.calls.length, 3, 'timed-out writes must not be retried')
  } finally {
    fixture.restore()
  }
})

test('a caller cancellation reason survives reading an HTTP error body', async () => {
  const controller = new AbortController()
  const reason = new Error('synthetic caller cancellation')
  let bodyStarted = false
  const fixture = setupTransport(({ signal }) => Promise.resolve({
    ok: false,
    status: 503,
    json: () => {
      bodyStarted = true
      return hangUntilAbort(signal)
    },
  }))
  try {
    const pending = datasetsApi.export({}, { signal: controller.signal })
    await waitFor(() => bodyStarted)
    controller.abort(reason)
    await assert.rejects(pending, (error) => error === reason)
  } finally {
    fixture.restore()
  }
})

test('binary downloads keep blob, filename and session headers', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const fixture = setupTransport(() => Promise.resolve(blobResponse({
    blob: new Blob(['synthetic-png'], { type: 'image/png' }),
    headers: { 'Content-Disposition': 'inline; filename="page-2.png"' },
  })))
  try {
    const result = await documentsApi.pageImage('doc-1', 2)
    assert.equal(result.fileName, 'page-2.png')
    assert.equal(result.blob.size, 'synthetic-png'.length)
    assert.equal(fixture.calls[0].url, '/api/v1/documents/doc-1/pages/2/image')
    assert.equal(fixture.calls[0].options.headers.Authorization, 'Bearer synthetic-session')
    t.mock.timers.tick(ORDINARY_TIMEOUT_MS)
    assert.equal(fixture.calls[0].signal.aborted, false)
  } finally {
    fixture.restore()
  }
})

test('a hung poll times out and the next poll still succeeds', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  let calls = 0
  const fixture = setupTransport(({ signal }) => {
    calls += 1
    if (calls === 1) return hangUntilAbort(signal)
    return Promise.resolve(jsonResponse({ job_id: 'job-1', status: 'running' }))
  })
  try {
    const first = jobsApi.get('job-1')
    t.mock.timers.tick(ORDINARY_TIMEOUT_MS)
    await assert.rejects(first, { name: 'TimeoutError' })
    const second = await jobsApi.get('job-1')
    assert.equal(second.status, 'running')
    assert.equal(calls, 2)
  } finally {
    fixture.restore()
  }
})

test('genuine HTTP errors still keep their status and localized message', async () => {
  const fixture = setupTransport(() => Promise.resolve(jsonResponse(
    { detail: '合成服务错误' },
    { status: 500 },
  )))
  try {
    await assert.rejects(jobsApi.get('job-1'), (error) => {
      assert.equal(error.status, 500)
      assert.equal(error.message, '合成服务错误')
      return true
    })
  } finally {
    fixture.restore()
  }
})

test('a non-ok response with a hung error body still times out instead of faking a status', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const fixture = setupTransport(({ signal }) => Promise.resolve({
    ok: false,
    status: 503,
    headers: { get: () => null },
    json: () => hangUntilAbort(signal),
  }))
  try {
    const pending = jobsApi.get('job-1')
    await waitFor(() => fixture.calls.length === 1)
    t.mock.timers.tick(ORDINARY_TIMEOUT_MS)
    await assert.rejects(pending, { name: 'TimeoutError' })
  } finally {
    fixture.restore()
  }
})
