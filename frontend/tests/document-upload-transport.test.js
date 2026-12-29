import assert from 'node:assert/strict'
import { afterEach, test } from 'node:test'
import { documentsApi, isAbortError } from '../src/api.js'
import { FakeXMLHttpRequest } from './helpers/fake-xhr.js'

const SESSION_TOKEN = 'synthetic-session-token'

function installTransport({ token = SESSION_TOKEN } = {}) {
  const previousSessionStorage = globalThis.sessionStorage
  const previousXhr = globalThis.XMLHttpRequest
  globalThis.sessionStorage = {
    getItem: (key) => (key === 'graphitiBusinessToken' ? token : null),
  }
  globalThis.XMLHttpRequest = FakeXMLHttpRequest
  FakeXMLHttpRequest.reset()
  return () => {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.XMLHttpRequest = previousXhr
    FakeXMLHttpRequest.reset()
  }
}

let restoreTransport = null
afterEach(() => {
  restoreTransport?.()
  restoreTransport = null
})

async function captureError(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  assert.fail('expected the upload transport to reject')
}

function syntheticFile(content = 'synthetic upload content') {
  return new Blob([content], { type: 'text/plain' })
}

const METADATA = {
  corpus_id: 'corpus-a',
  group_id: 'graph-a',
  title: 'Synthetic title',
  authorization_note: '',
  chunk_min_characters: 0,
  chunk_max_characters: 512,
  chunking_strategy_version: 'recursive-boundaries-v2',
}

test('upload sends metadata as multipart fields and never in the URL', async () => {
  restoreTransport = installTransport()
  const pending = documentsApi.upload(syntheticFile(), METADATA)

  const [xhr] = FakeXMLHttpRequest.instances
  assert.equal(xhr.method, 'POST')
  assert.equal(xhr.url, '/api/v1/documents')
  assert.equal(new URL(xhr.url, 'http://localhost').search, '')
  assert.equal(xhr.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
  assert.equal(xhr.headers['Content-Type'], undefined)
  assert.ok(xhr.body instanceof FormData)
  assert.ok(xhr.body.get('file') instanceof Blob)
  for (const [key, value] of Object.entries(METADATA)) {
    if (value === '') {
      assert.equal(xhr.body.has(key), false, key)
    } else {
      assert.equal(xhr.body.get(key), String(value), key)
    }
  }

  xhr.respond({ status: 201, body: { document_id: 'doc-1' } })
  assert.deepEqual(await pending, { document_id: 'doc-1' })
})

test('upload without a session token omits Authorization', async () => {
  restoreTransport = installTransport({ token: null })
  const pending = documentsApi.upload(syntheticFile(), METADATA)

  const [xhr] = FakeXMLHttpRequest.instances
  assert.equal(xhr.headers.Authorization, undefined)

  xhr.respond({ status: 201, body: { document_id: 'doc-1' } })
  await pending
})

test('upload reports determinate and indeterminate send progress before server processing', async () => {
  restoreTransport = installTransport()
  const events = []
  const pending = documentsApi.upload(syntheticFile(), METADATA, {
    onProgress: (event) => events.push(event),
  })

  const [xhr] = FakeXMLHttpRequest.instances
  xhr.emitUploadProgress({ loaded: 25, total: 100 })
  xhr.emitUploadProgress({ loaded: 40, total: 0, lengthComputable: false })
  xhr.emitUploadLoad()

  assert.deepEqual(events, [
    { phase: 'upload', loaded: 25, total: 100 },
    { phase: 'upload', loaded: 40, total: null },
    { phase: 'processing', loaded: 40, total: null },
  ])

  xhr.respond({ status: 201, body: { document_id: 'doc-1' } })
  await pending
})

test('upload sets a bounded size-aware timeout and accepts a configured timeout', async () => {
  restoreTransport = installTransport()
  const small = documentsApi.upload(syntheticFile(), METADATA)
  const large = documentsApi.upload(
    new Blob([new Uint8Array(2 * 1024 * 1024)], { type: 'text/plain' }),
    METADATA,
  )
  const configured = documentsApi.upload(syntheticFile(), METADATA, { timeoutMs: 45_000 })
  const invalid = documentsApi.upload(syntheticFile(), METADATA, { timeoutMs: 0 })

  const [smallXhr, largeXhr, configuredXhr, invalidXhr] = FakeXMLHttpRequest.instances
  assert.ok(Number.isFinite(smallXhr.timeout) && smallXhr.timeout >= 10 * 60_000)
  assert.ok(largeXhr.timeout > smallXhr.timeout)
  assert.equal(configuredXhr.timeout, 45_000)
  assert.equal(invalidXhr.timeout, smallXhr.timeout)

  for (const xhr of [smallXhr, largeXhr, configuredXhr, invalidXhr]) {
    xhr.respond({ status: 201, body: { document_id: 'doc-1' } })
  }
  await Promise.all([small, large, configured, invalid])
})

test('upload timeout rejects with registration-uncertain recovery and preserves progress and metadata', async () => {
  restoreTransport = installTransport()
  const events = []
  const controller = new AbortController()
  const metadata = {
    ...METADATA,
    author: 'Staff college',
    source_url: 'https://sources.example/book',
    authorization_note: 'Authorized for offline training.',
    usage_note: 'Evaluation only.',
  }
  const pending = documentsApi.upload(syntheticFile(), metadata, {
    signal: controller.signal,
    onProgress: (event) => events.push(event),
  })

  const [xhr] = FakeXMLHttpRequest.instances
  assert.ok(Number.isFinite(xhr.timeout) && xhr.timeout > 0)
  assert.equal(xhr.body.get('author'), 'Staff college')
  assert.equal(xhr.body.get('source_url'), 'https://sources.example/book')
  assert.equal(xhr.body.get('authorization_note'), 'Authorized for offline training.')
  assert.equal(xhr.body.get('usage_note'), 'Evaluation only.')

  xhr.emitUploadProgress({ loaded: 25, total: 100 })
  xhr.emitUploadLoad()
  xhr.emitTimeout()

  const error = await captureError(pending)
  assert.equal(error.name, 'TimeoutError')
  assert.match(error.message, /上传超时/)
  assert.match(error.message, /可能.*登记/)
  assert.match(error.message, /刷新.*确认/)
  assert.deepEqual(events, [
    { phase: 'upload', loaded: 25, total: 100 },
    { phase: 'processing', loaded: 25, total: 100 },
  ])

  xhr.emitUploadProgress({ loaded: 100, total: 100 })
  xhr.respond({ status: 201, body: { document_id: 'late-document' } })
  controller.abort()
  assert.deepEqual(events, [
    { phase: 'upload', loaded: 25, total: 100 },
    { phase: 'processing', loaded: 25, total: 100 },
  ])
})

test('upload rejects abort and ignores late progress and completion callbacks', async () => {
  restoreTransport = installTransport()
  const controller = new AbortController()
  const events = []
  const pending = documentsApi.upload(syntheticFile(), METADATA, {
    signal: controller.signal,
    onProgress: (event) => events.push(event),
  })

  const [xhr] = FakeXMLHttpRequest.instances
  assert.ok(Number.isFinite(xhr.timeout) && xhr.timeout > 0)
  controller.abort()
  assert.equal(xhr.aborted, true)

  xhr.emitUploadProgress({ loaded: 50, total: 100 })
  xhr.emitUploadLoad()
  xhr.respond({ status: 201, body: { document_id: 'late-document' } })

  const error = await captureError(pending)
  assert.equal(isAbortError(error), true)
  assert.deepEqual(events, [])
})

test('upload does not start when the signal is already aborted', async () => {
  restoreTransport = installTransport()
  const controller = new AbortController()
  controller.abort()

  const error = await captureError(
    documentsApi.upload(syntheticFile(), METADATA, { signal: controller.signal }),
  )

  assert.equal(isAbortError(error), true)
  assert.equal(FakeXMLHttpRequest.instances.length, 0)
})

test('upload maps validation errors through the shared API error formatter', async () => {
  restoreTransport = installTransport()
  const pending = documentsApi.upload(syntheticFile(), METADATA)

  const [xhr] = FakeXMLHttpRequest.instances
  xhr.respond({
    status: 422,
    body: {
      detail: [{
        type: 'string_too_long',
        loc: ['body', 'title'],
        msg: 'String should have at most 500 characters',
      }],
    },
  })

  const error = await captureError(pending)
  assert.equal(error.message, 'body.title: String should have at most 500 characters')
  assert.equal(error.status, 422)
})

test('upload keeps the operation fallback for malformed and non-JSON error bodies', async () => {
  restoreTransport = installTransport()

  for (const [response, expected] of [
    [{ status: 413, body: 'not json' }, '上传失败 (413)'],
    [{ status: 500, body: { detail: { secret: 'synthetic-object-secret' } } }, '上传失败 (500)'],
    [{ status: 409, body: { detail: 'synthetic conflict detail' } }, 'synthetic conflict detail'],
  ]) {
    FakeXMLHttpRequest.reset()
    const pending = documentsApi.upload(syntheticFile(), METADATA)
    FakeXMLHttpRequest.instances[0].respond(response)
    const error = await captureError(pending)
    assert.equal(error.message, expected)
    assert.equal(error.status, response.status)
    assert.equal(error.message.includes('synthetic-object-secret'), false)
  }
})

test('upload reports a network failure distinctly from a server error', async () => {
  restoreTransport = installTransport()
  const pending = documentsApi.upload(syntheticFile(), METADATA)

  FakeXMLHttpRequest.instances[0].fail()

  const error = await captureError(pending)
  assert.equal(error.name, 'Error')
  assert.match(error.message, /网络/)
})

test('upload requires a document ID before accepting a successful HTTP response', async () => {
  restoreTransport = installTransport()

  for (const body of ['', 'synthetic non-JSON response', null, {}, { document_id: ' ' }]) {
    FakeXMLHttpRequest.reset()
    const pending = documentsApi.upload(syntheticFile(), METADATA)
    FakeXMLHttpRequest.instances[0].respond({ status: 201, body })

    const error = await captureError(pending)
    assert.equal(error.message, '无法确认文档登记结果，请刷新文档列表后再试。')
  }
})
