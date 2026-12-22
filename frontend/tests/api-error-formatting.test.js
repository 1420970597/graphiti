import assert from 'node:assert/strict'
import test from 'node:test'
import { datasetsApi, documentsApi, samplesApi, scenariosApi } from '../src/api.js'
import { FakeXMLHttpRequest } from './helpers/fake-xhr.js'

const SESSION_TOKEN = 'synthetic-session-token'
const SUBMITTED_SECRET = 'synthetic-submitted-secret'
const INPUT_SECRET = 'synthetic-input-secret'
const CTX_SECRET = 'synthetic-ctx-secret'
const OBJECT_SECRET = 'synthetic-object-secret'
const FORCE_ID_SECRET = 'synthetic-force-id'
const UNIT_ID_SECRET = 'synthetic-unit-id'
const UNKNOWN_FIELD_SECRET = 'synthetic_extra_field'
const PATH_SECRET = 'synthetic path secret'
const RUBRIC_DIMENSION_LABEL = 'synthetic_dimension_label'
const RUBRIC_WEIGHT_LABEL = 'synthetic_weight_label'
const RUBRIC_DIMENSION_INPUT = 123
const RUBRIC_WEIGHT_INPUT = 'synthetic-heavy-weight'
const RUBRIC_MINIMUM_INPUT = 'synthetic-not-a-number'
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

async function withUploadTransport(run) {
  const previousSessionStorage = globalThis.sessionStorage
  const previousXhr = globalThis.XMLHttpRequest
  globalThis.sessionStorage = {
    getItem(key) {
      return key === 'graphitiBusinessToken' ? SESSION_TOKEN : null
    },
  }
  globalThis.XMLHttpRequest = FakeXMLHttpRequest
  FakeXMLHttpRequest.reset()
  try {
    await run()
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.XMLHttpRequest = previousXhr
    FakeXMLHttpRequest.reset()
  }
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

test('custom 422 validation messages use fixed safe wording without echoing submitted ids', async () => {
  const payload = {
    detail: [
      {
        type: 'value_error',
        loc: ['body'],
        msg: `Value error, duplicate force id: ${FORCE_ID_SECRET}`,
        input: { secret: INPUT_SECRET },
        ctx: { error: CTX_SECRET },
      },
      {
        type: 'synthetic_custom_validator',
        loc: ['body', 'forces', 0],
        msg: `duplicate unit id: ${UNIT_ID_SECRET}`,
        input: SUBMITTED_SECRET,
      },
    ],
  }
  await withErrorResponse({ status: 422, body: payload }, async (calls) => {
    const values = { name: 'Synthetic scenario', forces: [{ id: FORCE_ID_SECRET }] }
    const error = await captureError(scenariosApi.create(values))

    assert.equal(error.message, 'body: Invalid input; body.forces.0: Invalid input')
    assert.equal(error.status, 422)
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, '/api/v1/scenarios/templates')
    assert.equal(calls[0].options.method, 'POST')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
    assert.deepEqual(JSON.parse(calls[0].options.body), values)
    assert.equal(error.message.includes(FORCE_ID_SECRET), false)
    assert.equal(error.message.includes(UNIT_ID_SECRET), false)
    assert.equal(error.message.includes(INPUT_SECRET), false)
    assert.equal(error.message.includes(CTX_SECRET), false)
    assert.equal(error.message.includes(SUBMITTED_SECRET), false)
    assert.equal(error.message.includes('Value error'), false)
  })
})

test('extra field 422 locations hide unknown field names and keep safe parent paths', async () => {
  await withErrorResponse(
    {
      status: 422,
      body: {
        detail: [{
          type: 'extra_forbidden',
          loc: ['body', UNKNOWN_FIELD_SECRET],
          msg: 'Extra inputs are not permitted',
          input: SUBMITTED_SECRET,
        }],
      },
    },
    async (calls) => {
      const values = { name: 'Synthetic scenario', [UNKNOWN_FIELD_SECRET]: SUBMITTED_SECRET }
      const error = await captureError(scenariosApi.create(values))

      assert.equal(error.message, 'body: Extra inputs are not permitted')
      assert.equal(error.status, 422)
      assert.equal(calls.length, 1)
      assert.deepEqual(JSON.parse(calls[0].options.body), values)
      assert.equal(error.message.includes(UNKNOWN_FIELD_SECRET), false)
      assert.equal(error.message.includes(SUBMITTED_SECRET), false)
      assert.equal(error.message.includes('[object Object]'), false)
    },
  )
})

test('unexpected validation path segments use fixed safe location wording', async () => {
  const payload = {
    detail: [
      {
        type: 'int_parsing',
        loc: ['body', `synthetic field: ${PATH_SECRET}`],
        msg: 'Input should be a valid integer',
      },
      {
        type: 'value_error',
        loc: ['synthetic-root', PATH_SECRET],
        msg: `Value error, ${PATH_SECRET}`,
      },
    ],
  }
  await withErrorResponse({ status: 422, body: payload }, async () => {
    const error = await captureError(scenariosApi.list())

    assert.equal(error.message, 'request: Input should be a valid integer; request: Invalid input')
    assert.equal(error.status, 422)
    assert.equal(error.message.includes(PATH_SECRET), false)
  })
})

test('score 422 map-entry locations hide rubric dimension and weight labels while retaining field paths', async () => {
  // Synthetic ScoreCandidatesRequest/Rubric validation shape for map value errors.
  const payload = {
    detail: [
      {
        type: 'string_type',
        loc: ['body', 'rubric', 'dimensions', RUBRIC_DIMENSION_LABEL],
        msg: 'Input should be a valid string',
        input: RUBRIC_DIMENSION_INPUT,
      },
      {
        type: 'float_parsing',
        loc: ['body', 'rubric', 'weights', RUBRIC_WEIGHT_LABEL],
        msg: 'Input should be a valid number, unable to parse string as a number',
        input: RUBRIC_WEIGHT_INPUT,
      },
    ],
  }
  const values = {
    rubric: {
      version: 'synthetic-rubric-v1',
      dimensions: { [RUBRIC_DIMENSION_LABEL]: RUBRIC_DIMENSION_INPUT },
      weights: { [RUBRIC_WEIGHT_LABEL]: RUBRIC_WEIGHT_INPUT },
    },
    candidates: [
      { completion_id: 'synthetic-candidate-1', answer: 'Synthetic answer one' },
      { completion_id: 'synthetic-candidate-2', answer: 'Synthetic answer two' },
    ],
  }
  await withErrorResponse({ status: 422, body: payload }, async (calls) => {
    const error = await captureError(samplesApi.score('sample-1', values))

    assert.equal(
      error.message,
      'body.rubric.dimensions: Input should be a valid string; '
      + 'body.rubric.weights: Input should be a valid number, unable to parse string as a number',
    )
    assert.equal(error.status, 422)
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, '/api/v1/samples/sample-1/score')
    assert.equal(calls[0].options.method, 'POST')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
    assert.deepEqual(JSON.parse(calls[0].options.body), values)
    assert.equal(error.message.includes(RUBRIC_DIMENSION_LABEL), false)
    assert.equal(error.message.includes(RUBRIC_WEIGHT_LABEL), false)
    assert.equal(error.message.includes(RUBRIC_WEIGHT_INPUT), false)
  })
})

test('score 422 retains rubric schema field paths and hides submitted values', async () => {
  // Synthetic ScoreCandidatesRequest/Rubric validation shape for schema field errors.
  const payload = {
    detail: [
      {
        type: 'missing',
        loc: ['body', 'rubric', 'version'],
        msg: 'Field required',
        input: {
          dimensions: { [RUBRIC_DIMENSION_LABEL]: 'Synthetic definition' },
          weights: [RUBRIC_WEIGHT_INPUT],
          minimum_score: RUBRIC_MINIMUM_INPUT,
        },
      },
      {
        type: 'dict_type',
        loc: ['body', 'rubric', 'weights'],
        msg: 'Input should be a valid dictionary',
        input: [RUBRIC_WEIGHT_INPUT],
      },
      {
        type: 'float_parsing',
        loc: ['body', 'rubric', 'minimum_score'],
        msg: 'Input should be a valid number, unable to parse string as a number',
        input: RUBRIC_MINIMUM_INPUT,
      },
    ],
  }
  const values = {
    rubric: {
      dimensions: { [RUBRIC_DIMENSION_LABEL]: 'Synthetic definition' },
      weights: [RUBRIC_WEIGHT_INPUT],
      minimum_score: RUBRIC_MINIMUM_INPUT,
    },
    candidates: [
      { completion_id: 'synthetic-candidate-1', answer: 'Synthetic answer one' },
      { completion_id: 'synthetic-candidate-2', answer: 'Synthetic answer two' },
    ],
  }
  await withErrorResponse({ status: 422, body: payload }, async (calls) => {
    const error = await captureError(samplesApi.score('sample-1', values))

    assert.equal(
      error.message,
      'body.rubric.version: Field required; '
      + 'body.rubric.weights: Input should be a valid dictionary; '
      + 'body.rubric.minimum_score: Input should be a valid number, unable to parse string as a number',
    )
    assert.equal(error.status, 422)
    assert.equal(calls.length, 1)
    assert.deepEqual(JSON.parse(calls[0].options.body), values)
    assert.equal(error.message.includes(RUBRIC_DIMENSION_LABEL), false)
    assert.equal(error.message.includes(RUBRIC_WEIGHT_LABEL), false)
    assert.equal(error.message.includes(RUBRIC_WEIGHT_INPUT), false)
    assert.equal(error.message.includes(RUBRIC_MINIMUM_INPUT), false)
  })
})

test('validation detail arrays on non-422 responses use operation-specific fallbacks', async () => {
  await withErrorResponse({ status: 409, body: validationPayload() }, async (calls) => {
    const error = await captureError(
      scenariosApi.review('template-1', 2, { approved: true, note: SUBMITTED_SECRET }),
    )
    assert.equal(error.message, '请求失败 (409)')
    assert.equal(error.status, 409)
    assert.equal(calls.length, 1)
  })

  await withErrorResponse({ status: 400, body: validationPayload() }, async () => {
    const error = await captureError(datasetsApi.export({ format: 'alpaca', task_id: 'task-1' }))
    assert.equal(error.message, '导出失败 (400)')
  })

  await withErrorResponse({ status: 400, body: validationPayload() }, async () => {
    const error = await captureError(datasetsApi.downloadExport('export-1'))
    assert.equal(error.message, '下载失败 (400)')
  })

  await withUploadTransport(async () => {
    const pending = captureError(documentsApi.upload(new Blob(['synthetic']), uploadMetadata()))
    FakeXMLHttpRequest.instances[0].respond({ status: 400, body: validationPayload() })
    const error = await pending
    assert.equal(error.message, '上传失败 (400)')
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
  await withUploadTransport(async () => {
    const file = new Blob(['synthetic upload content'], { type: 'text/plain' })
    const pending = captureError(documentsApi.upload(file, uploadMetadata()))
    const [xhr] = FakeXMLHttpRequest.instances
    xhr.respond({ status: 422, body: validationPayload() })
    const error = await pending

    assert.equal(error.message, EXPECTED_VALIDATION_MESSAGE)
    assert.equal(xhr.url, '/api/v1/documents')
    assert.equal(new URL(xhr.url, 'http://localhost').search, '')
    assert.equal(xhr.body.get('title'), SUBMITTED_SECRET)
    assert.equal(xhr.method, 'POST')
    assert.equal(xhr.headers.Authorization, `Bearer ${SESSION_TOKEN}`)
    assert.ok(xhr.body instanceof FormData)
    assert.ok(xhr.body.get('file') instanceof Blob)
    assert.equal(error.message.includes(SUBMITTED_SECRET), false)
    assert.equal(error.message.includes(INPUT_SECRET), false)
    assert.equal(error.message.includes(CTX_SECRET), false)
    assert.equal(error.message.includes('[object Object]'), false)
  })
})

test('multipart upload retains string detail and falls back for malformed error shapes', async () => {
  await withUploadTransport(async () => {
    const pending = captureError(documentsApi.upload(new Blob(['synthetic']), uploadMetadata()))
    FakeXMLHttpRequest.instances[0].respond({
      status: 422,
      body: { detail: 'synthetic upload rejected' },
    })
    const error = await pending
    assert.equal(error.message, 'synthetic upload rejected')
  })

  const fallbackCases = [
    { detail: [] },
    { detail: { message: OBJECT_SECRET } },
    { detail: [{ loc: ['body', 'file'], msg: '' }] },
    null,
  ]
  for (const body of fallbackCases) {
    await withUploadTransport(async () => {
      const pending = captureError(documentsApi.upload(new Blob(['synthetic']), uploadMetadata()))
      FakeXMLHttpRequest.instances[0].respond({ status: 422, body })
      const error = await pending
      assert.equal(error.message, '上传失败 (422)')
      assert.equal(error.message.includes(OBJECT_SECRET), false)
      assert.equal(error.message.includes('[object Object]'), false)
    })
  }

  await withUploadTransport(async () => {
    const pending = captureError(documentsApi.upload(new Blob(['synthetic']), uploadMetadata()))
    FakeXMLHttpRequest.instances[0].respond({ status: 500, body: 'not-json' })
    const error = await pending
    assert.equal(error.message, '上传失败 (500)')
  })
})
