import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let buildDatasetExportRequest
let DatasetExportSubmissionControls
let performDatasetExport
let resolveDatasetExportAvailability

const filters = {
  format: 'alpaca',
  includeThink: false,
  taskId: 'task-synthetic',
  sampleIds: ['sample-synthetic-1'],
  scenarioSnapshotKey: JSON.stringify(['scenario-synthetic', '3']),
  coverageUnits: ['entity'],
  corpusIds: ['corpus-synthetic'],
  graphScopes: ['scope-synthetic'],
}
let request
let zeroPreview
let positivePreview

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    plugins: [{
      name: 'export-download-flow-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    buildDatasetExportRequest,
    DatasetExportSubmissionControls,
    performDatasetExport,
    resolveDatasetExportAvailability,
  } = await vite.ssrLoadModule('/src/main.jsx'))
  request = buildDatasetExportRequest(filters)
  zeroPreview = preview()
  positivePreview = preview({
    matching_approved_sample_count: 2,
    eligible_sample_count: 2,
  })
})

after(async () => {
  await vite?.close()
})

function preview(overrides = {}) {
  return {
    requestKey: JSON.stringify(request),
    format: 'alpaca',
    schema_version: 'alpaca-v1',
    matching_approved_sample_count: 0,
    eligible_sample_count: 0,
    invalid_sample_count: 0,
    sample_issues: [],
    sample_issues_truncated: false,
    warnings: [],
    ...overrides,
  }
}

function submitButton(markup) {
  return markup.match(/<button\b[^>]*\btype="submit"[^>]*>[\s\S]*?<\/button>/)?.[0] ?? ''
}

test('zero matching approved preview disables download and explains missing approved samples', () => {
  const availability = resolveDatasetExportAvailability(zeroPreview)
  assert.equal(availability.canDownload, false)
  assert.equal(availability.title, '缺少已批准样本')
  assert.match(availability.description, /没有已批准样本/)
  assert.match(availability.description, /无法确认并下载/)

  const markup = renderToStaticMarkup(React.createElement(DatasetExportSubmissionControls, {
    preview: zeroPreview,
    onPreview: () => {},
  }))
  const submit = submitButton(markup)
  assert.match(markup, /缺少已批准样本/)
  assert.match(markup, /当前筛选范围内没有已批准样本/)
  assert.match(submit, /确认并下载/)
  assert.match(submit, /\bdisabled=""/)
})

test('zero passing preview with matching approved samples blocks without exposing sample issues', () => {
  const failingPreview = preview({
    matching_approved_sample_count: 2,
    eligible_sample_count: 0,
    invalid_sample_count: 2,
    sample_issues: [{
      sample_id: 'sample-synthetic-secret',
      errors: ['synthetic private validation detail'],
      warnings: [],
    }],
  })
  const availability = resolveDatasetExportAvailability(failingPreview)
  assert.equal(availability.canDownload, false)
  assert.equal(availability.title, '预检没有通过的样本')
  assert.match(availability.description, /已批准样本/)
  assert.match(availability.description, /无法确认并下载/)
  assert.doesNotMatch(availability.description, /sample-synthetic-secret|synthetic private validation detail/)

  const markup = renderToStaticMarkup(React.createElement(DatasetExportSubmissionControls, {
    preview: failingPreview,
    onPreview: () => {},
  }))
  assert.match(markup, /预检没有通过的样本/)
  assert.match(submitButton(markup), /\bdisabled=""/)
})

test('zero, missing, malformed, and stale previews never call the export API or confirmation', async () => {
  const previousFetch = globalThis.fetch
  let fetchCalls = 0
  globalThis.fetch = async () => {
    fetchCalls += 1
    throw new Error('export API must not be called for blocked previews')
  }
  try {
    const blockedCases = [
      { exportPreview: zeroPreview, request, error: /没有已批准样本/ },
      {
        exportPreview: preview({
          matching_approved_sample_count: 2,
          eligible_sample_count: 0,
          invalid_sample_count: 0,
        }),
        request,
        error: /没有通过预检的已批准样本/,
      },
      {
        exportPreview: preview({
          matching_approved_sample_count: 2,
          eligible_sample_count: undefined,
          invalid_sample_count: 0,
        }),
        request,
        error: /没有通过预检的已批准样本/,
      },
      { exportPreview: null, request, error: /请先对当前筛选运行服务端预检/ },
      {
        exportPreview: positivePreview,
        request: buildDatasetExportRequest({ ...filters, graphScopes: ['scope-other'] }),
        error: /请先对当前筛选运行服务端预检/,
      },
    ]
    for (const blocked of blockedCases) {
      const outcome = await performDatasetExport({
        request: blocked.request,
        exportPreview: blocked.exportPreview,
        format: filters.format,
        includeThink: filters.includeThink,
        confirm: () => {
          throw new Error('blocked export must not ask for confirmation')
        },
      })
      assert.equal(outcome.status, 'blocked')
      assert.match(outcome.error, blocked.error)
    }
    assert.equal(fetchCalls, 0)
  } finally {
    globalThis.fetch = previousFetch
  }
})

test('positive preview preserves all filters and exports through one confirmed API request', async () => {
  const confirmations = []
  const calls = []
  let beforeRequestCount = 0
  const expectedResult = {
    blob: { size: 10 },
    fileName: 'synthetic-dataset.jsonl',
    schemaVersion: 'alpaca-v1',
  }
  const outcome = await performDatasetExport({
    request,
    exportPreview: positivePreview,
    format: filters.format,
    includeThink: filters.includeThink,
    confirm: (message) => {
      confirmations.push(message)
      return true
    },
    exportRequest: async (payload) => {
      calls.push(payload)
      return expectedResult
    },
    beforeRequest: () => {
      beforeRequestCount += 1
    },
  })

  assert.equal(outcome.status, 'exported')
  assert.equal(outcome.result, expectedResult)
  assert.equal(outcome.preview, positivePreview)
  assert.equal(beforeRequestCount, 1)
  assert.equal(confirmations.length, 1)
  assert.match(confirmations[0], /将请求导出 2 条已批准样本/)
  assert.match(confirmations[0], /格式为 alpaca/)
  assert.match(confirmations[0], /跳过 think 步骤/)
  assert.equal(calls.length, 1)
  assert.deepEqual(calls[0], request)
  assert.deepEqual(calls[0], {
    format: 'alpaca',
    task_id: 'task-synthetic',
    include_think: false,
    sample_ids: ['sample-synthetic-1'],
    scenario_id: 'scenario-synthetic',
    scenario_snapshot_version: 3,
    coverage_units: ['entity'],
    corpus_ids: ['corpus-synthetic'],
    graph_scopes: ['scope-synthetic'],
  })

  const markup = renderToStaticMarkup(React.createElement(DatasetExportSubmissionControls, {
    preview: positivePreview,
    onPreview: () => {},
  }))
  const submit = submitButton(markup)
  assert.match(submit, /确认并下载/)
  assert.doesNotMatch(submit, /\bdisabled=/)
  assert.doesNotMatch(markup, /缺少已批准样本|预检没有通过的样本/)
})

test('existing invalid-sample blocking, cancellation, and stale completion stay safe', async () => {
  const partialPreview = preview({
    matching_approved_sample_count: 2,
    eligible_sample_count: 1,
    invalid_sample_count: 1,
  })
  const availability = resolveDatasetExportAvailability(partialPreview)
  assert.equal(availability.canDownload, false)
  assert.equal(availability.title, '预检存在未通过样本')
  assert.match(availability.description, /已批准样本/)
  const partialMarkup = renderToStaticMarkup(React.createElement(DatasetExportSubmissionControls, {
    preview: partialPreview,
    onPreview: () => {},
  }))
  assert.match(submitButton(partialMarkup), /\bdisabled=""/)

  let cancelledCalls = 0
  const cancelled = await performDatasetExport({
    request,
    exportPreview: positivePreview,
    format: filters.format,
    includeThink: filters.includeThink,
    confirm: () => false,
    exportRequest: async () => {
      cancelledCalls += 1
      return { blob: { size: 1 } }
    },
  })
  assert.equal(cancelled.status, 'cancelled')
  assert.equal(cancelledCalls, 0)

  let current = true
  let staleCalls = 0
  const stale = await performDatasetExport({
    request,
    exportPreview: positivePreview,
    format: filters.format,
    includeThink: filters.includeThink,
    confirm: () => true,
    isCurrent: () => current,
    exportRequest: async () => {
      staleCalls += 1
      current = false
      return { blob: { size: 1 } }
    },
  })
  assert.equal(stale.status, 'stale')
  assert.equal(staleCalls, 1)
})
