import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { authApi, datasetsApi, documentsApi } from '../src/api.js'
import {
  formatExportFailure,
  formatExportPreparationFailure,
  formatExportPreviewWarning,
  formatExportPreviewWarnings,
  formatExportSampleIssue,
  formatIngestionFailureToast,
  formatIngestionSubmitFailure,
  formatLoginFailure,
} from '../src/user-facing-errors.js'

const SESSION_KEY = 'graphitiBusinessToken'
const RAW_USERNAME = 'synthetic-login-user'
const RAW_PASSWORD = 'synthetic-login-password'
const RAW_PROVIDER_MARKER = 'RAW_PROVIDER_RESPONSE_MARKER'
const USER_TEXT_MARKER = 'SYNTHETIC_USER_DOCUMENT_TEXT'
const SECRET_MARKER = 'sk-synthetic-secret-marker'
const URL_MARKER = 'https://secret.example.invalid/private'
const UNKNOWN_MARKER = 'SYNTHETIC_UNKNOWN_ERROR_MARKER'

const EXPORT_REQUEST = {
  format: 'alpaca',
  task_id: null,
  include_think: false,
  sample_ids: [],
  scenario_id: null,
  scenario_snapshot_version: null,
  coverage_units: [],
  corpus_ids: [],
  graph_scopes: [],
}

function createMemoryStorage() {
  const values = new Map()
  return {
    getItem(key) {
      return values.has(key) ? values.get(key) : null
    },
    setItem(key, value) {
      values.set(key, String(value))
    },
    removeItem(key) {
      values.delete(key)
    },
  }
}

function jsonResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => null },
    async json() {
      return body
    },
    async blob() {
      return new Blob(['synthetic export content'])
    },
  }
}

async function withSyntheticTransport(handler, run) {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const sessionStorage = createMemoryStorage()
  const calls = []
  globalThis.sessionStorage = sessionStorage
  globalThis.fetch = async (url, options) => {
    const call = { url: String(url), options }
    calls.push(call)
    return handler(call)
  }
  try {
    await run({ calls, sessionStorage })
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
  assert.fail('expected call to reject')
}

function assertChineseFallback(message, forbidden = []) {
  assert.match(message, /[\u4e00-\u9fff]/)
  assert.match(message, /重试|管理员|检查|刷新|完成|提交|确认|取消|修复|调整/)
  for (const marker of forbidden) {
    assert.equal(message.includes(marker), false, `unexpected raw text: ${marker}`)
  }
}

function sourceBetween(source, startMarker, endMarker) {
  const start = source.indexOf(startMarker)
  const end = source.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return source.slice(start, end)
}

test('timeouts give operation-specific recovery without echoing the error text', () => {
  const error = Object.assign(new Error(UNKNOWN_MARKER), { name: 'TimeoutError' })
  for (const message of [
    formatLoginFailure(error),
    formatExportFailure(error, 'preview'),
    formatExportFailure(error, 'export'),
    formatIngestionSubmitFailure(error),
  ]) {
    assert.match(message, /超时/)
    assert.equal(message.includes(UNKNOWN_MARKER), false)
  }
  assert.match(formatExportFailure(error, 'export'), /服务端可能.*导出历史/)
  assert.match(formatIngestionSubmitFailure(error), /服务端可能.*处理记录/)
})

test('login credential and request failures return actionable Chinese without raw server text', async () => {
  const rawDetail = 'username or password is invalid'
  await withSyntheticTransport(
    () => jsonResponse(401, { detail: rawDetail }),
    async ({ calls, sessionStorage }) => {
      sessionStorage.setItem(SESSION_KEY, 'synthetic-stale-token')
      const error = await captureError(authApi.login(RAW_USERNAME, RAW_PASSWORD))

      assert.equal(error.status, 401)
      assert.equal(error.message, rawDetail)
      assert.equal(sessionStorage.getItem(SESSION_KEY), null)
      assert.equal(calls.length, 1)
      assert.equal(calls[0].url, '/api/v1/auth/login')
      assert.equal(calls[0].options.method, 'POST')
      assert.deepEqual(JSON.parse(calls[0].options.body), {
        username: RAW_USERNAME,
        password: RAW_PASSWORD,
      })

      const message = formatLoginFailure(error)
      assert.match(message, /用户名或密码不正确/)
      assert.match(message, /检查后重试/)
      assert.match(message, /联系管理员/)
      for (const forbidden of [
        rawDetail,
        'username',
        'password',
        'invalid',
        RAW_USERNAME,
        RAW_PASSWORD,
        '不存在',
      ]) {
        assert.equal(message.includes(forbidden), false)
      }
    },
  )

  for (const caseItem of [
    {
      name: 'service failure',
      status: 503,
      detail: `business audit record could not be persisted ${SECRET_MARKER}`,
      expected: /登录服务暂时不可用，请稍后重试/,
    },
    {
      name: 'invalid input',
      status: 422,
      detail: `validation detail ${RAW_PASSWORD} ${SECRET_MARKER}`,
      expected: /检查用户名和密码后重试/,
    },
    {
      name: 'unknown failure',
      status: 418,
      detail: `${UNKNOWN_MARKER} ${URL_MARKER}`,
      expected: /登录失败，请稍后重试；如仍无法登录，请联系管理员/,
    },
  ]) {
    await withSyntheticTransport(
      () => jsonResponse(caseItem.status, { detail: caseItem.detail }),
      async () => {
        const error = await captureError(authApi.login(RAW_USERNAME, RAW_PASSWORD))
        assert.equal(error.status, caseItem.status, caseItem.name)
        const message = formatLoginFailure(error)
        assert.match(message, caseItem.expected, caseItem.name)
        assertChineseFallback(message, [
          caseItem.detail,
          SECRET_MARKER,
          RAW_PASSWORD,
          UNKNOWN_MARKER,
          URL_MARKER,
        ])
      },
    )
  }

  for (const networkError of [
    new TypeError(`Failed to fetch ${SECRET_MARKER}`),
    new Error('synthetic network failure'),
  ]) {
    await withSyntheticTransport(
      () => {
        throw networkError
      },
      async () => {
        const error = await captureError(authApi.login(RAW_USERNAME, RAW_PASSWORD))
        const message = formatLoginFailure(error)
        assert.match(message, /无法连接登录服务，请检查网络后重试/)
        assertChineseFallback(message, [SECRET_MARKER, RAW_PASSWORD, 'Failed to fetch'])
      },
    )
  }
})

test('successful login still returns identity after storing the bearer token', async () => {
  const expectedIdentity = {
    subject: 'synthetic-user',
    user_id: null,
    roles: ['read_only'],
    corpus_ids: ['corpus-a'],
    graph_scopes: ['graph-a'],
  }
  await withSyntheticTransport(
    ({ url }) => {
      if (url === '/api/v1/auth/login') {
        return jsonResponse(200, { access_token: 'synthetic-access-token' })
      }
      if (url === '/api/v1/me') {
        return jsonResponse(200, expectedIdentity)
      }
      throw new Error(`unexpected URL ${url}`)
    },
    async ({ calls, sessionStorage }) => {
      const identity = await authApi.login(RAW_USERNAME, RAW_PASSWORD)
      assert.deepEqual(identity, expectedIdentity)
      assert.equal(sessionStorage.getItem(SESSION_KEY), 'synthetic-access-token')
      assert.equal(calls.length, 2)
      assert.equal(calls[1].url, '/api/v1/me')
      assert.equal(calls[1].options.headers.Authorization, 'Bearer synthetic-access-token')
    },
  )
})

test('export preflight localizes known warnings and sample issues without exposing raw English', async () => {
  const previewPayload = {
    format: 'alpaca',
    schema_version: 'alpaca-v1',
    matching_approved_sample_count: 3,
    eligible_sample_count: 2,
    invalid_sample_count: 1,
    sample_issues: [
      {
        sample_id: 'sample-synthetic-1',
        errors: ['disabled export source documents: doc-synthetic-secret'],
        warnings: ['Configured output omits this sample’s think field.'],
      },
      {
        sample_id: 'sample-synthetic-2',
        errors: [`${RAW_PROVIDER_MARKER} ${USER_TEXT_MARKER}`],
        warnings: [`${SECRET_MARKER} ${URL_MARKER}`],
      },
    ],
    sample_issues_truncated: false,
    warnings: [
      'Only approved samples within the caller’s accessible scopes are considered.',
      'production code version must be explicitly configured and cannot be unknown',
      `${RAW_PROVIDER_MARKER} ${URL_MARKER}`,
    ],
  }

  await withSyntheticTransport(
    () => jsonResponse(200, previewPayload),
    async ({ calls, sessionStorage }) => {
      sessionStorage.setItem(SESSION_KEY, 'synthetic-session-token')
      const preview = await datasetsApi.preview(EXPORT_REQUEST)

      assert.equal(calls.length, 1)
      assert.equal(calls[0].url, '/api/v1/datasets/export/preview')
      assert.equal(calls[0].options.method, 'POST')
      assert.equal(calls[0].options.headers.Authorization, 'Bearer synthetic-session-token')
      assert.equal(calls[0].options.headers['Content-Type'], 'application/json')
      assert.deepEqual(JSON.parse(calls[0].options.body), EXPORT_REQUEST)
      assert.deepEqual(preview, previewPayload)
      assert.equal(preview.matching_approved_sample_count, 3)
      assert.equal(preview.eligible_sample_count, 2)
      assert.equal(preview.invalid_sample_count, 1)

      const warnings = formatExportPreviewWarnings(preview.warnings)
      assert.equal(warnings.length, 3)
      assert.equal(warnings[0], '仅统计当前账号可访问范围内已批准的样本。')
      assert.match(warnings[1], /生产环境尚未配置明确的代码版本/)
      assert.match(warnings[1], /BUSINESS_CODE_VERSION/)
      assert.match(warnings[1], /VCS_REF/)
      assert.match(warnings[1], /联系管理员/)
      assert.match(warnings[1], /重新预检/)
      assert.match(warnings[2], /未识别的提醒/)
      assert.match(warnings[2], /重新运行预检/)

      const issues = preview.sample_issues.map(formatExportSampleIssue)
      assert.equal(issues[0].sample_id, 'sample-synthetic-1')
      assert.match(issues[0].errors[0], /禁用导出的来源文档/)
      assert.match(issues[0].errors[0], /导出策略/)
      assert.match(issues[0].warnings[0], /think/)
      assert.match(issues[0].warnings[0], /省略/)
      assert.equal(issues[1].sample_id, 'sample-synthetic-2')
      assert.match(issues[1].errors[0], /未通过导出预检校验/)
      assert.match(issues[1].errors[0], /重新运行预检/)
      assert.match(issues[1].warnings[0], /未识别的预检提醒/)

      const renderedText = [
        ...warnings,
        ...issues.flatMap((issue) => [...issue.errors, ...issue.warnings]),
      ].join('\n')
      for (const forbidden of [
        'Only approved samples',
        'production code version',
        'Configured output omits',
        'disabled export source documents',
        'doc-synthetic-secret',
        RAW_PROVIDER_MARKER,
        USER_TEXT_MARKER,
        SECRET_MARKER,
        URL_MARKER,
      ]) {
        assert.equal(renderedText.includes(forbidden), false, `unexpected raw text: ${forbidden}`)
      }
    },
  )

  assert.match(
    formatExportPreviewWarning({
      code: 'PRODUCTION_CODE_VERSION_UNCONFIGURED',
      message: `${RAW_PROVIDER_MARKER} ${SECRET_MARKER}`,
    }),
    /生产环境尚未配置明确的代码版本/,
  )
  assert.equal(
    formatExportPreviewWarning({ code: 'APPROVED_SCOPE_ONLY', message: SECRET_MARKER }),
    '仅统计当前账号可访问范围内已批准的样本。',
  )
  assert.equal(
    formatExportPreviewWarning({ code: 'THINK_FIELD_OMITTED', message: URL_MARKER }),
    '当前输出设置会省略该样本的 think 字段。',
  )
  assert.match(
    formatExportPreviewWarning(
      'The estimated artifact exceeds the export byte limit (1024); narrow the filters or choose a smaller format.',
    ),
    /容器格式/,
  )
  assert.match(
    formatExportPreviewWarning(
      'The estimated artifact exceeds the export byte limit (1024); narrow the filters or choose a smaller format.',
    ),
    /实际导出会重新测量/,
  )
  const codedIssue = formatExportSampleIssue({
    sample_id: 'sample-coded',
    error_codes: ['DISABLED_SOURCE_DOCUMENT'],
    errors: [`${RAW_PROVIDER_MARKER}`],
    warning_codes: ['THINK_FIELD_OMITTED'],
    warnings: [`${SECRET_MARKER}`],
  })
  assert.match(codedIssue.errors[0], /已禁用导出的来源文档/)
  assert.equal(codedIssue.warnings[0], '当前输出设置会省略该样本的 think 字段。')
  assert.equal(formatExportPreviewWarnings(null).length, 0)

  const malformedValue = { toString: null }
  const [malformedWarning, codedWarning] = formatExportPreviewWarnings(
    [{ message: malformedValue, code: malformedValue }, '', 'untranslated warning'],
    [null, null, 'APPROVED_SCOPE_ONLY'],
  )
  assert.match(malformedWarning, /预检返回了未识别的提醒/)
  assert.equal(codedWarning, '仅统计当前账号可访问范围内已批准的样本。')
})

test('export failures preserve transport errors and localize known reasons, fallbacks, and network failures', async () => {
  const cases = [
    {
      name: 'production code version',
      status: 422,
      detail: 'production code version must be explicitly configured and cannot be unknown',
      operation: 'preview',
      expected: [/生产环境尚未配置明确的代码版本/, /BUSINESS_CODE_VERSION/, /联系管理员配置/, /重新运行预检/],
      forbidden: ['production code version', 'explicitly configured'],
    },
    {
      name: 'production code version export',
      status: 422,
      detail: 'production code version must be explicitly configured and cannot be unknown',
      operation: 'export',
      expected: [/生产环境尚未配置明确的代码版本/, /无法继续导出/],
      forbidden: ['production code version'],
    },
    {
      name: 'parquet dependency',
      status: 501,
      detail: `Parquet validation dependency is unavailable ${RAW_PROVIDER_MARKER}`,
      operation: 'preview',
      expected: [/缺少 Parquet 导出或校验依赖/, /JSONL\/ZIP/, /联系管理员/],
      forbidden: ['Parquet validation dependency', RAW_PROVIDER_MARKER],
    },
    {
      name: 'forbidden preview',
      status: 403,
      detail: `DRF permission denied ${SECRET_MARKER}`,
      operation: 'preview',
      expected: [/当前账号无权对该筛选执行导出预检/, /调整筛选范围或联系管理员/],
      forbidden: [SECRET_MARKER],
    },
    {
      name: 'service unavailable export',
      status: 503,
      detail: `${RAW_PROVIDER_MARKER} ${URL_MARKER}`,
      operation: 'export',
      expected: [/导出服务暂时不可用，请稍后重试/, /联系管理员/],
      forbidden: [RAW_PROVIDER_MARKER, URL_MARKER],
    },
    {
      name: 'conflict preview',
      status: 409,
      detail: `disabled export source documents: ${USER_TEXT_MARKER}`,
      operation: 'preview',
      expected: [/已禁用导出的来源文档/, /检查来源导出策略/],
      forbidden: ['disabled export source documents', USER_TEXT_MARKER],
    },
    {
      name: 'unknown failure',
      status: 418,
      detail: `${UNKNOWN_MARKER} ${SECRET_MARKER}`,
      operation: 'export',
      expected: [/导出失败，请稍后重试/, /管理员并查看服务端日志/],
      forbidden: [UNKNOWN_MARKER, SECRET_MARKER],
    },
  ]

  for (const caseItem of cases) {
    await withSyntheticTransport(
      () => jsonResponse(caseItem.status, { detail: caseItem.detail }),
      async ({ calls, sessionStorage }) => {
        sessionStorage.setItem(SESSION_KEY, 'synthetic-session-token')
        const error = await captureError(datasetsApi.export(EXPORT_REQUEST))

        assert.equal(error.status, caseItem.status, caseItem.name)
        assert.equal(error.message, caseItem.detail, caseItem.name)
        assert.equal(calls[0].url, '/api/v1/datasets/export', caseItem.name)
        assert.equal(calls[0].options.method, 'POST', caseItem.name)
        assert.equal(calls[0].options.headers.Authorization, 'Bearer synthetic-session-token', caseItem.name)
        assert.deepEqual(JSON.parse(calls[0].options.body), EXPORT_REQUEST, caseItem.name)

        const message = formatExportFailure(error, caseItem.operation)
        for (const expected of caseItem.expected) {
          assert.match(message, expected, caseItem.name)
        }
        assertChineseFallback(message, caseItem.forbidden)
      },
    )
  }

  await withSyntheticTransport(
    () => {
      throw new TypeError(`Failed to fetch ${SECRET_MARKER}`)
    },
    async () => {
      const error = await captureError(datasetsApi.export(EXPORT_REQUEST))
      assert.equal(error.status, undefined)
      const message = formatExportFailure(error, 'preview')
      assert.match(message, /无法连接导出预检服务，请检查网络后重试/)
      assertChineseFallback(message, [SECRET_MARKER, 'Failed to fetch'])
    },
  )

  const unknownMessage = formatExportFailure(new Error(`${UNKNOWN_MARKER} ${URL_MARKER}`), 'export')
  assert.match(unknownMessage, /导出失败，请稍后重试；如持续失败，请联系管理员/)
  assertChineseFallback(unknownMessage, [UNKNOWN_MARKER, URL_MARKER])
  assert.equal(
    formatExportPreparationFailure(new Error('场景快照筛选值无效')),
    '场景快照筛选值无效',
  )
  const preparationFallback = formatExportPreparationFailure(
    new SyntaxError(`合成内部筛选上下文 ${UNKNOWN_MARKER} ${URL_MARKER}`),
  )
  assert.match(preparationFallback, /导出预检失败，请稍后重试/)
  assertChineseFallback(preparationFallback, [UNKNOWN_MARKER, URL_MARKER])
})

test('ingestion submission failures and terminal toasts reuse safe diagnostics and never echo raw errors', async () => {
  const unresolvedDetail =
    '3 pages still need OCR or image review; enrich them first or explicitly set '
    + 'allow_unresolved_pages=true to ingest extracted text only'
  await withSyntheticTransport(
    () => jsonResponse(409, { detail: unresolvedDetail }),
    async ({ calls, sessionStorage }) => {
      sessionStorage.setItem(SESSION_KEY, 'synthetic-session-token')
      const error = await captureError(documentsApi.ingest('doc-1', false, 'synthetic-idempotency-key'))

      assert.equal(error.status, 409)
      assert.equal(error.message, unresolvedDetail)
      assert.equal(calls[0].url, '/api/v1/documents/doc-1/ingest')
      assert.equal(calls[0].options.method, 'POST')
      assert.equal(calls[0].options.headers.Authorization, 'Bearer synthetic-session-token')
      assert.equal(calls[0].options.headers['Idempotency-Key'], 'synthetic-idempotency-key')

      const toast = formatIngestionSubmitFailure(error)
      assert.match(toast, /^图谱入库失败：/)
      assert.match(toast, /待识别页面/)
      assert.match(toast, /完成页面识别|仅使用已提取文本/)
      assertChineseFallback(toast, [
        'pages still need OCR',
        'allow_unresolved_pages',
        'enrich them first',
        RAW_PROVIDER_MARKER,
      ])
    },
  )

  const rawPublicMessage =
    'Graphiti ingestion failed [INGEST_DOCUMENT_IN_PROGRESS] '
    + `(stage=preflight; retryable=no; document=doc-1): ${RAW_PROVIDER_MARKER} ${USER_TEXT_MARKER}. `
    + `Guidance: ${SECRET_MARKER} ${URL_MARKER}`
  await withSyntheticTransport(
    () => jsonResponse(409, { detail: rawPublicMessage }),
    async () => {
      const error = await captureError(documentsApi.ingest('doc-1', false, 'synthetic-key'))
      assert.equal(error.status, 409)
      const toast = formatIngestionSubmitFailure(error)
      assert.match(toast, /^图谱入库失败：/)
      assert.match(toast, /该文档正在入图/)
      assert.match(toast, /等待当前入图任务完成/)
      assertChineseFallback(toast, [
        'Graphiti ingestion failed',
        'INGEST_DOCUMENT_IN_PROGRESS',
        RAW_PROVIDER_MARKER,
        USER_TEXT_MARKER,
        SECRET_MARKER,
        URL_MARKER,
      ])
    },
  )

  for (const caseItem of [
    {
      name: 'missing document',
      status: 404,
      detail: `document not found ${RAW_PROVIDER_MARKER}`,
      expected: /未找到该文档/,
    },
    {
      name: 'forbidden document',
      status: 403,
      detail: `sample corpus scope is not assigned ${SECRET_MARKER}`,
      expected: /无权对该文档提交入图任务/,
    },
    {
      name: 'no extractable chunks',
      status: 422,
      detail: `document has no extractable text chunks ${URL_MARKER}`,
      expected: /文档没有可提取的文本分块/,
    },
    {
      name: 'service failure',
      status: 500,
      detail: `${RAW_PROVIDER_MARKER} ${SECRET_MARKER}`,
      expected: /入图服务暂时不可用/,
    },
    {
      name: 'unknown failure',
      status: 418,
      detail: `${UNKNOWN_MARKER} ${URL_MARKER}`,
      expected: /请查看文档详情或处理记录中的诊断/,
    },
  ]) {
    await withSyntheticTransport(
      () => jsonResponse(caseItem.status, { detail: caseItem.detail }),
      async () => {
        const error = await captureError(documentsApi.ingest('doc-1', false, 'synthetic-key'))
        assert.equal(error.status, caseItem.status, caseItem.name)
        const toast = formatIngestionSubmitFailure(error)
        assert.match(toast, /^图谱入库失败：/, caseItem.name)
        assert.match(toast, caseItem.expected, caseItem.name)
        assertChineseFallback(toast, [
          caseItem.detail,
          RAW_PROVIDER_MARKER,
          SECRET_MARKER,
          URL_MARKER,
          UNKNOWN_MARKER,
        ])
      },
    )
  }

  await withSyntheticTransport(
    () => {
      throw new TypeError(`Failed to fetch ${SECRET_MARKER}`)
    },
    async () => {
      const error = await captureError(documentsApi.ingest('doc-1', false, 'synthetic-key'))
      const toast = formatIngestionSubmitFailure(error)
      assert.match(toast, /^图谱入库失败：无法连接入图服务，请检查网络后重试/)
      assertChineseFallback(toast, [SECRET_MARKER, 'Failed to fetch'])
    },
  )

  const structuredToast = formatIngestionSubmitFailure({
    ingestion_diagnostic: {
      code: 'INGEST_MODEL_UNAVAILABLE',
      stage: 'extraction',
      retryable: true,
      summary: `${RAW_PROVIDER_MARKER} ${USER_TEXT_MARKER}`,
      guidance: `${SECRET_MARKER} ${URL_MARKER}`,
    },
  })
  assert.match(structuredToast, /模型服务暂时不可用/)
  assert.match(structuredToast, /自动退避重试/)
  assertChineseFallback(structuredToast, [
    RAW_PROVIDER_MARKER,
    USER_TEXT_MARKER,
    SECRET_MARKER,
    URL_MARKER,
  ])

  const failedJobToast = formatIngestionFailureToast({
    job_id: 'job-failed',
    job_type: 'document_ingest',
    document_id: 'doc-1',
    status: 'failed',
    error:
      'Graphiti ingestion failed [INGEST_MODEL_RESPONSE_INVALID] '
      + `(stage=validation; retryable=no; document=doc-1; chunk=chunk-1; pages=2-2): `
      + `${RAW_PROVIDER_MARKER} ${USER_TEXT_MARKER}. Guidance: ${SECRET_MARKER} ${URL_MARKER}`,
  })
  assert.match(failedJobToast, /^图谱入库失败：/)
  assert.match(failedJobToast, /模型返回结构/)
  assert.match(failedJobToast, /结构化输出/)
  assertChineseFallback(failedJobToast, [
    'Graphiti ingestion failed',
    'INGEST_MODEL_RESPONSE_INVALID',
    RAW_PROVIDER_MARKER,
    USER_TEXT_MARKER,
    SECRET_MARKER,
    URL_MARKER,
  ])

  const retryJobToast = formatIngestionFailureToast({
    job_id: 'job-retry',
    job_type: 'document_ingest',
    document_id: 'doc-retry',
    status: 'failed',
    error:
      'Graphiti ingestion failed [INGEST_MODEL_UNAVAILABLE] '
      + `(stage=extraction; retryable=yes; document=doc-retry): ${RAW_PROVIDER_MARKER}. `
      + `Guidance: ${SECRET_MARKER}`,
  })
  assert.match(retryJobToast, /模型服务暂时不可用/)
  assert.match(retryJobToast, /自动退避重试/)
  assertChineseFallback(retryJobToast, [
    'Graphiti ingestion failed',
    'INGEST_MODEL_UNAVAILABLE',
    RAW_PROVIDER_MARKER,
    SECRET_MARKER,
  ])

  const unknownJobToast = formatIngestionFailureToast({
    job_id: 'job-unknown',
    job_type: 'document_ingest',
    document_id: 'doc-unknown',
    status: 'failed',
    error: `Graphiti ingestion failed: ${RAW_PROVIDER_MARKER} ${SECRET_MARKER}`,
  })
  assert.match(unknownJobToast, /^图谱入库失败/)
  assert.match(unknownJobToast, /查看文档详情或处理记录中的诊断/)
  assertChineseFallback(unknownJobToast, [
    'Graphiti ingestion failed',
    RAW_PROVIDER_MARKER,
    SECRET_MARKER,
  ])

  const missingErrorToast = formatIngestionFailureToast({
    job_id: 'job-missing-error',
    job_type: 'document_ingest',
    document_id: 'doc-missing-error',
    status: 'failed',
    error: null,
  })
  assert.match(missingErrorToast, /^图谱入库失败/)
  assert.match(missingErrorToast, /查看文档详情或处理记录中的诊断/)
  assert.equal(missingErrorToast.includes('服务端未提供错误详情'), false)
})

test('business error paths use localized helpers while preserving session, toast, counts, gates, and diagnostics', () => {
  const mainSource = workspaceSource
  const errorsSource = readFileSync(new URL('../src/user-facing-errors.js', import.meta.url), 'utf8')
  const apiSource = readFileSync(new URL('../src/api.js', import.meta.url), 'utf8')

  const loginBody = sourceBetween(mainSource, 'async function login(event)', 'function openUserForm(')
  assert.match(loginBody, /if \(sessionEpoch\.current === epoch\) setLoginError\(formatLoginFailure\(error\)\)/)
  assert.doesNotMatch(loginBody, /setLoginError\(error\.message\)/)
  assert.match(loginBody, /resetPrivateWorkspaceState\(\)/)
  assert.match(loginBody, /setIdentity\(normalizeIdentity\(result\)\)/)
  assert.match(loginBody, /setTokenPresent\(true\)/)
  assert.match(loginBody, /setLoginOpen\(false\)/)
  assert.doesNotMatch(loginBody, /notify\(/)
  assert.match(mainSource, /setLoginError\('登录状态已失效，请重新登录'\)/)

  const terminalBody = sourceBetween(
    mainSource,
    'function handleTerminalJob(job)',
    'function trackJob(',
  )
  assert.ok(terminalBody.includes("if (job.status === 'succeeded') notify('success', '文档内容已写入图谱')"))
  assert.ok(terminalBody.includes("if (job.status === 'failed') notify('danger', formatIngestionFailureToast(job))"))
  assert.ok(terminalBody.includes("if (job.status === 'cancelled') notify('info', '文档图谱入库已取消')"))
  assert.doesNotMatch(terminalBody, /图谱入库失败：\$\{job\.error/)

  const ingestBody = sourceBetween(
    mainSource,
    'async function ingestDocument(document)',
    'async function refreshGenerationTasks()',
  )
  assert.ok(ingestBody.includes("notify('danger', formatIngestionSubmitFailure(error))"))
  assert.doesNotMatch(ingestBody, /图谱入库失败：\$\{error\.message\}/)
  assert.ok(ingestBody.includes("notify('danger', '当前账号无文档图谱入库权限。')"))
  assert.match(ingestBody, /trackJob\(accepted/)

  const previewBody = sourceBetween(
    mainSource,
    'async function previewDatasetExport()',
    'async function reloadExportHistory(',
  )
  assert.ok(previewBody.includes('formatExportPreparationFailure(error)'))
  assert.ok(previewBody.includes("formatExportFailure(error, 'preview')"))
  const previewRequestStart = previewBody.indexOf('await datasetsApi.preview(request)')
  assert.ok(previewRequestStart > 0)
  const previewRequestCatch = previewBody.slice(previewRequestStart)
  assert.ok(previewRequestCatch.includes("formatExportFailure(error, 'preview')"))
  assert.doesNotMatch(previewRequestCatch, /setExportPreviewState\(\{ loading: false, error: error\.message \}\)/)

  const exportBody = sourceBetween(
    mainSource,
    'async function exportDataset(event)',
    'async function previewDatasetExport()',
  )
  assert.ok(exportBody.includes("formatExportFailure(error, 'export')"))
  assert.doesNotMatch(exportBody, /setExportState\(\{\s*loading: false,\s*error: error\.message/)
  assert.match(exportBody, /resolveDatasetExportAvailability\(currentPreview\)/)
  assert.match(exportBody, /if \(!availability\.canDownload\)/)

  const exportsView = sourceBetween(mainSource, 'function renderExports()', 'function renderSettings()')
  assert.ok(exportsView.includes('formatExportPreviewWarnings('))
  assert.ok(exportsView.includes('currentExportPreview?.warnings'))
  assert.ok(exportsView.includes('.map(formatExportSampleIssue)'))
  assert.match(exportsView, /resolveDatasetExportAvailability\(currentExportPreview\)/)
  assert.match(exportsView, /条样本匹配预检。\$\{currentExportPreview\.eligible_sample_count\} 条通过/)
  assert.match(exportsView, /运行预检/)
  assert.match(exportsView, /确认并下载/)
  assert.doesNotMatch(exportsView, /currentExportPreview\?\.warnings\?\.map/)
  assert.doesNotMatch(exportsView, /currentExportPreview\.sample_issues\.map/)

  assert.match(mainSource, /<IngestionFailureDiagnostics/)
  assert.match(apiSource, /const error = new Error\(await readErrorMessage\(response, `导出失败/)
  assert.match(apiSource, /error\.status = response\.status/)
  assert.doesNotMatch(errorsSource, /console\./)
})
