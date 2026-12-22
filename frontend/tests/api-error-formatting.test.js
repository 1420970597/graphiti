import assert from 'node:assert/strict'
import test from 'node:test'
import { datasetsApi, documentsApi, scenariosApi } from '../src/api.js'

const SESSION_TOKEN = 'synthetic-session-token'
const SUBMITTED_SECRET = 'synthetic-submitted-secret'
const INPUT_SECRET = 'synthetic-input-secret'
const CTX_SECRET = 'synthetic-ctx-secret'
const OBJECT_SECRET = 'synthetic-object-secret'
const EXPECTED_VALIDATION_MESSAGE = (
  'body.scenario.name: Field required; '
  + 'body.steps.0.prompt: String should have at least 1 character'
)

function errorResponse(status, body, { invalidJson = false } = {}) {
  return {
    ok: false,
    status,
    headers: { get: () => null },
    async json() {
      if (invalidJson) throw new SyntaxError('synthetic non-JSON error response')
      return body
    },
  }
}

async function withErrorResponse({ status = 422, body = {}, invalidJson = false }, run) {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem(key) {
      return key === 'graphitiBusinessToken' ? SESSION_TOKEN : null
    },
  }
  globalThis.fetch = async (url, options) => {
    calls.push({ url: String(url), options })
    return errorResponse(status, body, { invalidJson })
  }
  try {
    await run(calls)
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
  }
}

async function captureError(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  assert.fail('expected API wrapper to reject')
}

function validationPayload() {
  return {
    detail: [
      {
        type: 'missing',
        loc: ['body', 'scenario', 'name'],
        msg: 'Field required',
        input: { value: INPUT_SECRET },
        ctx: { secret: CTX_SECRET },
        url: 'https://errors.example/synthetic-validation',
      },
      {
        type: 'string_too_short',
        loc: ['body', 'steps', 0, 'prompt'],
        msg: 'String should have at least 1 character',
        input: SUBMITTED_SECRET,
        ctx: { min_length: 1, secret: CTX_SECRET },
      },
    ],
  }
}

function uploadMetadata() {
  return {
    title: SUBMITTED_SECRET,
    corpus_id: 'corpus-1',
    group_id: 'graph-1',
    chunking_strategy_version: 'recursive-boundaries-v2',
  }
}

test('normal requests format FastAPI validation loc and msg arrays with status and auth intact', async () => {
  await withErrorResponse({ status: 422, body: validationPayload() }, async (calls) => {
    const error = await captureError(scenariosApi.list())

    assert.equal(error.message, EXPECTED_VALIDATION_MESSAGE)
    assert.equal(error.status, 422)
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, '/api/v1/scenarios/templates')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
    assert.equal(calls[0].options.body, undefined)
    assert.equal(error.message.includes(SUBMITTED_SECRET), false)
    assert.equal(error.message.includes(INPUT_SECRET), false)
    assert.equal(error.message.includes(CTX_SECRET), false)
    assert.equal(error.message.includes('[object Object]'), false)
  })
})

test('normal requests retain string detail and preserve request semantics', async () => {
  await withErrorResponse({ status: 409, body: { detail: 'synthetic conflict detail' } }, async (calls) => {
    const decision = { decision: 'approved', note: SUBMITTED_SECRET }
    const error = await captureError(scenariosApi.review('template-1', 2, decision))

    assert.equal(error.message, 'synthetic conflict detail')
    assert.equal(error.status, 409)
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, '/api/v1/scenarios/templates/template-1/versions/2/review')
    assert.equal(calls[0].options.method, 'POST')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
    assert.equal(calls[0].options.headers['Content-Type'], 'application/json')
    assert.deepEqual(JSON.parse(calls[0].options.body), decision)
  })
})

test('normal requests fall back for empty, malformed, unknown, and non-JSON error shapes', async () => {
  const fallbackCases = [
    { name: 'empty string detail', body: { detail: '' } },
    { name: 'blank string detail', body: { detail: '   ' } },
    { name: 'empty array detail', body: { detail: [] } },
    {
      name: 'mixed malformed array entries',
      body: {
        detail: [
          { loc: ['body', 'name'], msg: 'Field required' },
          { loc: 'body', msg: 'Malformed location' },
        ],
      },
    },
    {
      name: 'invalid loc part',
      body: { detail: [{ loc: ['body', { secret: OBJECT_SECRET }], msg: 'Field required' }] },
    },
    {
      name: 'blank validation message',
      body: { detail: [{ loc: ['body', 'name'], msg: '   ' }] },
    },
    { name: 'object detail', body: { detail: { message: OBJECT_SECRET } } },
    { name: 'array root payload', body: [{ detail: 'ignored' }] },
    { name: 'null detail', body: { detail: null } },
    { name: 'null payload', body: null },
    { name: 'non-JSON body', body: null, invalidJson: true },
  ]

  for (const fallbackCase of fallbackCases) {
    await withErrorResponse(
      { status: 422, body: fallbackCase.body, invalidJson: fallbackCase.invalidJson },
      async () => {
        const error = await captureError(scenariosApi.list())
        assert.equal(error.message, '请求失败 (422)', fallbackCase.name)
        assert.equal(error.status, 422, fallbackCase.name)
        assert.equal(error.message.includes(OBJECT_SECRET), false, fallbackCase.name)
        assert.equal(error.message.includes('[object Object]'), false, fallbackCase.name)
      },
    )
  }
})

test('blob download formats validation arrays and preserves download fallback wording', async () => {
  await withErrorResponse({ status: 422, body: validationPayload() }, async (calls) => {
    const error = await captureError(datasetsApi.downloadExport('export/1'))

    assert.equal(error.message, EXPECTED_VALIDATION_MESSAGE)
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, '/api/v1/datasets/exports/export%2F1/download')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
  })

  await withErrorResponse(
    { status: 503, body: { detail: [{ loc: ['body', 'export'], msg: '' }] } },
    async () => {
      const error = await captureError(documentsApi.pageImage('doc/1', 2))
      assert.equal(error.message, '下载失败 (503)')
    },
  )
})

test('dataset export formats validation arrays and preserves export fallback wording', async () => {
  const values = { format: 'grpo', task_id: 'task-1', note: SUBMITTED_SECRET }
  await withErrorResponse({ status: 422, body: validationPayload() }, async (calls) => {
    const error = await captureError(datasetsApi.export(values))

    assert.equal(error.message, EXPECTED_VALIDATION_MESSAGE)
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, '/api/v1/datasets/export')
    assert.equal(calls[0].options.method, 'POST')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
    assert.equal(calls[0].options.headers['Content-Type'], 'application/json')
    assert.deepEqual(JSON.parse(calls[0].options.body), values)
    assert.equal(error.message.includes(SUBMITTED_SECRET), false)
  })

  await withErrorResponse(
    { status: 400, body: { detail: { message: OBJECT_SECRET } } },
    async () => {
      const error = await captureError(datasetsApi.export(values))
      assert.equal(error.message, '导出失败 (400)')
      assert.equal(error.message.includes(OBJECT_SECRET), false)
      assert.equal(error.message.includes('[object Object]'), false)
    },
  )
})

test('multipart upload formats validation arrays without echoing submitted values, input, or ctx', async () => {
  await withErrorResponse({ status: 422, body: validationPayload() }, async (calls) => {
    const file = new Blob(['synthetic upload content'], { type: 'text/plain' })
    const error = await captureError(documentsApi.upload(file, uploadMetadata()))

    assert.equal(error.message, EXPECTED_VALIDATION_MESSAGE)
    assert.equal(calls.length, 1)
    const url = new URL(calls[0].url, 'http://localhost')
    assert.equal(url.pathname, '/api/v1/documents')
    assert.equal(url.searchParams.get('title'), SUBMITTED_SECRET)
    assert.equal(calls[0].options.method, 'POST')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
    assert.ok(calls[0].options.body instanceof FormData)
    assert.ok(calls[0].options.body.get('file') instanceof Blob)
    assert.equal(error.message.includes(SUBMITTED_SECRET), false)
    assert.equal(error.message.includes(INPUT_SECRET), false)
    assert.equal(error.message.includes(CTX_SECRET), false)
    assert.equal(error.message.includes('[object Object]'), false)
  })
})

test('multipart upload retains string detail and falls back for malformed error shapes', async () => {
  await withErrorResponse({ status: 422, body: { detail: 'synthetic upload rejected' } }, async () => {
    const error = await captureError(
      documentsApi.upload(new Blob(['synthetic']), uploadMetadata()),
    )
    assert.equal(error.message, 'synthetic upload rejected')
  })

  const fallbackCases = [
    { detail: [] },
    { detail: { message: OBJECT_SECRET } },
    { detail: [{ loc: ['body', 'file'], msg: '' }] },
    null,
  ]
  for (const body of fallbackCases) {
    await withErrorResponse({ status: 422, body }, async () => {
      const error = await captureError(
        documentsApi.upload(new Blob(['synthetic']), uploadMetadata()),
      )
      assert.equal(error.message, '上传失败 (422)')
      assert.equal(error.message.includes(OBJECT_SECRET), false)
      assert.equal(error.message.includes('[object Object]'), false)
    })
  }

  await withErrorResponse({ status: 500, body: null, invalidJson: true }, async () => {
    const error = await captureError(
      documentsApi.upload(new Blob(['synthetic']), uploadMetadata()),
    )
    assert.equal(error.message, '上传失败 (500)')
  })
})
