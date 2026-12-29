import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { documentsApi } from '../src/api.js'
import { FakeXMLHttpRequest } from './helpers/fake-xhr.js'

let vite
let buildDatasetExportRequest
let buildDocumentUploadMetadata
let buildSampleReviewUpdate
let canSubmitGraphReview
let canApproveSampleReview
let clearSessionBrowserData
let createEmptyPreferenceSelection
let deriveExportFilterOptions
let filterApprovedExportSamples
let filterScopedDocuments
let generationSnapshotPanelState
let generationTemplatePanelState
let getWorkspaceCapabilities
let GRAPH_REVIEW_PAGE_RANGE_LIMIT
let GraphReviewSourcePreview
let graphReviewPageRange
let isSelectedSampleDetailReady
let pageNumbersForEvidence
let selectCurrentExportPreview
let shouldRenderGraphReviewDialog

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'high-priority-ui-test-entrypoint',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    server: { middlewareMode: true, watch: null },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  const main = await vite.ssrLoadModule('/src/main.jsx')
  ;({
    buildDatasetExportRequest,
    buildDocumentUploadMetadata,
    buildSampleReviewUpdate,
    canSubmitGraphReview,
    clearSessionBrowserData,
    createEmptyPreferenceSelection,
    deriveExportFilterOptions,
    filterApprovedExportSamples,
    filterScopedDocuments,
    generationSnapshotPanelState,
    generationTemplatePanelState,
    getWorkspaceCapabilities,
    GRAPH_REVIEW_PAGE_RANGE_LIMIT,
    GraphReviewSourcePreview,
    graphReviewPageRange,
    isSelectedSampleDetailReady,
    pageNumbersForEvidence,
    selectCurrentExportPreview,
    shouldRenderGraphReviewDialog,
  } = main)
})

after(async () => {
  await vite?.close()
})

test('role capabilities exactly match document, scoring, review, and export routes', () => {
  assert.equal(typeof getWorkspaceCapabilities, 'function')
  const readOnly = getWorkspaceCapabilities(['read_only'])
  assert.deepEqual(readOnly, {
    documentWrites: false,
    teacherScoring: false,
    sampleReview: false,
    graphReview: false,
    graphProfileWrites: false,
    exportPreview: false,
    exportDownload: false,
    exportRevoke: false,
    deletionRequest: false,
    generationTemplateWrite: false,
    generationTemplateReview: false,
    systemSettings: false,
  })

  const reviewer = getWorkspaceCapabilities(['reviewer'])
  assert.equal(reviewer.sampleReview, true)
  assert.equal(reviewer.graphReview, true)
  assert.equal(reviewer.documentWrites, false)
  assert.equal(reviewer.teacherScoring, false)
  assert.equal(reviewer.exportPreview, false)
  assert.equal(reviewer.exportDownload, false)
  assert.equal(reviewer.generationTemplateWrite, false)
  assert.equal(reviewer.generationTemplateReview, true)
  assert.equal(reviewer.systemSettings, false)

  for (const role of ['data_preparer']) {
    const capabilities = getWorkspaceCapabilities([role])
    assert.equal(capabilities.documentWrites, true)
    assert.equal(capabilities.teacherScoring, true)
    assert.equal(capabilities.exportPreview, true)
    assert.equal(capabilities.exportDownload, true)
    assert.equal(capabilities.sampleReview, false)
    assert.equal(capabilities.graphReview, false)
    assert.equal(capabilities.graphProfileWrites, false)
    assert.equal(capabilities.exportRevoke, false)
    assert.equal(capabilities.deletionRequest, false)
    assert.equal(capabilities.generationTemplateWrite, false)
    assert.equal(capabilities.generationTemplateReview, false)
    assert.equal(capabilities.systemSettings, false)
  }

  for (const role of ['data_admin', 'system_admin']) {
    const capabilities = getWorkspaceCapabilities([role])
    assert.equal(capabilities.documentWrites, true)
    assert.equal(capabilities.teacherScoring, true)
    assert.equal(capabilities.exportPreview, true)
    assert.equal(capabilities.exportDownload, true)
    assert.equal(capabilities.exportRevoke, true)
    assert.equal(capabilities.deletionRequest, true)
    assert.equal(capabilities.sampleReview, true)
    assert.equal(capabilities.graphReview, true)
    assert.equal(capabilities.graphProfileWrites, true)
    assert.equal(capabilities.generationTemplateWrite, true)
    assert.equal(capabilities.generationTemplateReview, role === 'system_admin')
    assert.equal(capabilities.systemSettings, role === 'system_admin')
  }

  const combined = getWorkspaceCapabilities(['read_only', 'reviewer', 'data_preparer'])
  assert.equal(combined.sampleReview, true)
  assert.equal(combined.documentWrites, true)
  assert.equal(combined.generationTemplateWrite, false)
  assert.equal(combined.generationTemplateReview, true)
  assert.equal(combined.exportRevoke, false)
  assert.equal(combined.systemSettings, false)
})

test('new sample details default both DPO selectors to no selection', () => {
  assert.equal(typeof createEmptyPreferenceSelection, 'function')
  assert.deepEqual(createEmptyPreferenceSelection(), { chosen: '', rejected: '' })
})

test('approval defaults to no DPO pair and only submits an explicit distinct choice with reason', () => {
  assert.equal(typeof buildSampleReviewUpdate, 'function')
  const completions = [
    { completion_id: 'candidate-a', answer: 'answer A' },
    { completion_id: 'candidate-b', answer: 'answer B' },
    { completion_id: 'candidate-c', answer: 'answer A' },
  ]

  assert.deepEqual(buildSampleReviewUpdate({
    status: 'approved', reason: '', chosen: '', rejected: '', completions,
  }), { status: 'approved' })
  // A non-DPO approval ignores the reason server-side, so the client must not
  // send one and imply an audit record that is never stored.
  assert.deepEqual(buildSampleReviewUpdate({
    status: 'approved', reason: 'not stored', chosen: '', rejected: '', completions,
  }), { status: 'approved' })
  assert.throws(() => buildSampleReviewUpdate({
    status: 'approved', reason: '', chosen: 'candidate-a', rejected: '', completions,
  }), /chosen.*rejected|两个|两个不同/)
  assert.throws(() => buildSampleReviewUpdate({
    status: 'approved', reason: '', chosen: 'candidate-a', rejected: 'candidate-a', completions,
  }), /不同/)
  assert.throws(() => buildSampleReviewUpdate({
    status: 'approved', reason: '', chosen: 'candidate-a', rejected: 'candidate-c', completions,
  }), /不同/)
  assert.throws(() => buildSampleReviewUpdate({
    status: 'approved', reason: '', chosen: 'missing', rejected: 'candidate-b', completions,
  }), /已评分候选/)
  assert.throws(() => buildSampleReviewUpdate({
    status: 'approved', reason: ' ', chosen: 'candidate-b', rejected: 'candidate-a', completions,
  }), /原因/)
  assert.deepEqual(buildSampleReviewUpdate({
    status: 'approved',
    reason: '  答案 B 更完整  ',
    chosen: 'candidate-b',
    rejected: 'candidate-a',
    completions,
  }), {
    status: 'approved',
    reason: '答案 B 更完整',
    chosen: 'answer B',
    rejected: 'answer A',
  })
})

test('approval never pairs placeholder completion identities', () => {
  assert.throws(() => buildSampleReviewUpdate({
    status: 'approved',
    reason: 'why',
    chosen: 'candidate-a',
    rejected: 'candidate-b',
    completions: [
      { completion_id: '', answer: 'answer A' },
      { completion_id: '', answer: 'answer B' },
    ],
  }), /已评分候选/)
  assert.throws(() => buildSampleReviewUpdate({
    status: 'approved',
    reason: 'why',
    chosen: 'candidate-a',
    rejected: 'candidate-b',
    completions: [
      { completion_id: 'candidate-a', answer: '' },
      { completion_id: 'candidate-b', answer: 'answer B' },
    ],
  }), /已评分候选/)
})

test('rejection keeps its reason and never inherits an incomplete preference pair', () => {
  assert.equal(typeof buildSampleReviewUpdate, 'function')
  assert.deepEqual(buildSampleReviewUpdate({
    status: 'rejected',
    reason: '  evidence is insufficient  ',
    chosen: 'candidate-a',
    rejected: '',
    completions: [{ completion_id: 'candidate-a', answer: 'answer A' }],
  }), { status: 'rejected', reason: 'evidence is insufficient' })
  assert.throws(() => buildSampleReviewUpdate({
    status: 'rejected', reason: ' ', chosen: '', rejected: '', completions: [],
  }), /原因/)
})

test('stale sample details are unusable during selection changes, loading, and failures', () => {
  assert.equal(typeof isSelectedSampleDetailReady, 'function')
  const oldSample = { sample_id: 'sample-old' }
  assert.equal(isSelectedSampleDetailReady(oldSample, 'sample-new', { loading: false, error: '' }), false)
  assert.equal(isSelectedSampleDetailReady(oldSample, 'sample-old', { loading: true, error: '' }), false)
  assert.equal(isSelectedSampleDetailReady(oldSample, 'sample-old', { loading: false, error: 'failed' }), false)
  assert.equal(isSelectedSampleDetailReady(null, 'sample-old', { loading: false, error: '' }), false)
  assert.equal(isSelectedSampleDetailReady(oldSample, 'sample-old', { loading: false, error: '' }), true)
})

test('graph evidence dialog belongs to documents and source previews gate verdict submission', () => {
  assert.equal(typeof shouldRenderGraphReviewDialog, 'function')
  assert.equal(typeof canSubmitGraphReview, 'function')
  const relation = { uuid: 'edge-1' }
  assert.equal(shouldRenderGraphReviewDialog('documents', relation), true)
  assert.equal(shouldRenderGraphReviewDialog('exports', relation), false)
  assert.equal(shouldRenderGraphReviewDialog('documents', null), false)

  const evidence = [{ episode_id: 'episode-1', document_id: 'doc-1', page_start: 4, page_end: 5 }]
  assert.equal(canSubmitGraphReview({
    saving: false,
    evidenceState: { loading: false, error: '' },
    sourceStates: { 'episode-1': { loading: true, error: '' } },
    evidence,
  }), false)
  assert.equal(canSubmitGraphReview({
    saving: false,
    evidenceState: { loading: false, error: '' },
    sourceStates: { 'episode-1': { loading: false, error: 'image unavailable' } },
    evidence,
  }), false)
  assert.equal(canSubmitGraphReview({
    saving: false,
    evidenceState: { loading: false, error: '' },
    sourceStates: { 'episode-1': { loading: false, error: '' } },
    evidence,
  }), true)
  assert.equal(canSubmitGraphReview({
    saving: true,
    evidenceState: { loading: false, error: '' },
    sourceStates: { 'episode-1': { loading: false, error: '' } },
    evidence,
  }), false)
})

test('PDF source pages and locators render inline in the evidence dialog component', () => {
  assert.equal(typeof GraphReviewSourcePreview, 'function')
  assert.equal(typeof pageNumbersForEvidence, 'function')
  const evidence = {
    episode_id: 'episode-1',
    document_id: 'doc-1',
    source_title: 'Field manual',
    page_start: 4,
    page_end: 6,
    source_locators: [{ block_start: 8, block_end: 9 }],
    usage_note: 'Internal evaluation only.',
    excerpt: 'source excerpt',
  }
  assert.deepEqual(pageNumbersForEvidence(evidence), [4, 5, 6])
  assert.deepEqual(pageNumbersForEvidence({ episode_id: 'episode-2', document_id: 'doc-2' }), [])

  const html = renderToStaticMarkup(React.createElement(GraphReviewSourcePreview, {
    evidence,
    onLoadPageImage: async () => { throw new Error('not run during SSR') },
    onStateChange: () => {},
  }))
  assert.match(html, /原始页面核对/)
  assert.match(html, /第 4 页/)
  assert.match(html, /块 9-10/)
  assert.match(html, /source excerpt/)
  assert.match(html, /用途说明：Internal evaluation only\./)
  assert.match(html, /复核保存前请对照原始页面与来源定位/)
})

test('evidence page ranges reject invalid or unsafe numeric endpoints', () => {
  assert.equal(GRAPH_REVIEW_PAGE_RANGE_LIMIT, 10000)
  assert.equal(typeof graphReviewPageRange, 'function')
  const single = {
    episode_id: 'episode-single',
    document_id: 'doc-single',
    page_start: 4,
    page_end: null,
  }
  assert.deepEqual(pageNumbersForEvidence(single), [4])
  assert.deepEqual(pageNumbersForEvidence({ ...single, page_end: 4 }), [4])
  assert.deepEqual(pageNumbersForEvidence({ ...single, page_end: 6 }), [4, 5, 6])
  assert.equal(graphReviewPageRange(single).status, 'ready')
  assert.equal(
    graphReviewPageRange({ episode_id: 'episode-none', document_id: 'doc-none' }).status,
    'none',
  )
  assert.deepEqual(pageNumbersForEvidence(), [])

  for (const pageStart of [0, -1, 1.5, '4', NaN, Infinity, -Infinity, Number.MAX_SAFE_INTEGER + 1, 1e20]) {
    const evidence = { ...single, page_start: pageStart, page_end: undefined }
    const range = graphReviewPageRange(evidence)
    assert.equal(range.status, 'invalid')
    assert.deepEqual(range.pageNumbers, [])
    assert.deepEqual(pageNumbersForEvidence(evidence), [])
  }
  for (const pageEnd of [3, 4.5, '6', NaN, Infinity, -Infinity, Number.MAX_SAFE_INTEGER + 1, 1e20]) {
    const evidence = { ...single, page_start: 4, page_end: pageEnd }
    const range = graphReviewPageRange(evidence)
    assert.equal(range.status, 'invalid')
    assert.deepEqual(range.pageNumbers, [])
  }
  const missingDocument = graphReviewPageRange({
    episode_id: 'episode-no-doc',
    page_start: 4,
    page_end: 5,
  })
  assert.equal(missingDocument.status, 'invalid')
  assert.deepEqual(missingDocument.pageNumbers, [])
  assert.equal(graphReviewPageRange(null).status, 'invalid')
})

test('evidence page ranges are bounded before allocation and report a localized limit status', () => {
  const evidence = {
    episode_id: 'episode-range',
    document_id: 'doc-range',
    page_start: 2,
    page_end: 5,
  }
  const exceeded = graphReviewPageRange(evidence, 3)
  assert.equal(exceeded.status, 'exceeded')
  assert.deepEqual(exceeded.pageNumbers, [])
  assert.match(exceeded.message, /超过支持上限/)
  assert.match(exceeded.message, /最多 3 页/)
  assert.deepEqual(pageNumbersForEvidence(evidence, 3), [])
  assert.equal(graphReviewPageRange(evidence, 4).status, 'ready')
  assert.deepEqual(pageNumbersForEvidence(evidence, 4), [2, 3, 4, 5])

  const overDefaultLimit = {
    ...evidence,
    page_start: 1,
    page_end: GRAPH_REVIEW_PAGE_RANGE_LIMIT + 1,
  }
  const bounded = graphReviewPageRange(overDefaultLimit)
  assert.equal(bounded.status, 'exceeded')
  assert.deepEqual(bounded.pageNumbers, [])
  assert.match(bounded.message, /最多 10000 页/)
  assert.deepEqual(pageNumbersForEvidence(overDefaultLimit), [])

  const beyondArrayLength = { ...evidence, page_start: 1, page_end: 2 ** 32 }
  assert.equal(graphReviewPageRange(beyondArrayLength).status, 'exceeded')
  assert.deepEqual(pageNumbersForEvidence(beyondArrayLength), [])

  const unsafe = { ...evidence, page_start: 1, page_end: Number.MAX_SAFE_INTEGER + 1 }
  assert.equal(graphReviewPageRange(unsafe).status, 'invalid')
  assert.deepEqual(pageNumbersForEvidence(unsafe), [])
})

test('invalid or oversized evidence ranges block review submission and show localized status', () => {
  const readyState = { loading: false, error: '' }
  const readySourceStates = { 'episode-1': { loading: false, error: '' } }
  const validEvidence = {
    episode_id: 'episode-1',
    document_id: 'doc-1',
    page_start: 4,
    page_end: 5,
  }
  assert.equal(canSubmitGraphReview({
    saving: false,
    evidenceState: readyState,
    sourceStates: readySourceStates,
    evidence: [validEvidence],
  }), true)
  for (const evidence of [
    { episode_id: 'episode-1', document_id: 'doc-1', page_start: 0, page_end: 2 },
    {
      episode_id: 'episode-1',
      document_id: 'doc-1',
      page_start: 1,
      page_end: Number.MAX_SAFE_INTEGER + 1,
    },
    {
      episode_id: 'episode-1',
      document_id: 'doc-1',
      page_start: 1,
      page_end: GRAPH_REVIEW_PAGE_RANGE_LIMIT + 1,
    },
  ]) {
    assert.equal(canSubmitGraphReview({
      saving: false,
      evidenceState: readyState,
      sourceStates: readySourceStates,
      evidence: [evidence],
    }), false)
  }

  const exceededEvidence = {
    episode_id: 'episode-limit',
    document_id: 'doc-limit',
    source_title: 'Synthetic Limit Manual',
    page_start: 1,
    page_end: GRAPH_REVIEW_PAGE_RANGE_LIMIT + 1,
    excerpt: 'Synthetic limit excerpt',
  }
  let imageCalls = 0
  const exceededMarkup = renderToStaticMarkup(React.createElement(GraphReviewSourcePreview, {
    evidence: exceededEvidence,
    onLoadPageImage: async () => {
      imageCalls += 1
      throw new Error('not run during SSR')
    },
    onStateChange: () => {},
  }))
  assert.equal(imageCalls, 0)
  assert.match(exceededMarkup, /页码范围超出支持上限/)
  assert.match(exceededMarkup, /最多 10000 页/)
  assert.match(exceededMarkup, /role="alert"/)
  assert.doesNotMatch(exceededMarkup, /graph-review-page-controls/)
  assert.doesNotMatch(exceededMarkup, /正在加载第/)

  const invalidMarkup = renderToStaticMarkup(React.createElement(GraphReviewSourcePreview, {
    evidence: {
      ...exceededEvidence,
      page_start: Number.MAX_SAFE_INTEGER + 1,
      page_end: undefined,
    },
    onLoadPageImage: async () => { throw new Error('not run during SSR') },
    onStateChange: () => {},
  }))
  assert.match(invalidMarkup, /来源页码无效/)
  assert.match(invalidMarkup, /无效或不安全/)
  assert.match(invalidMarkup, /role="alert"/)
  assert.doesNotMatch(invalidMarkup, /graph-review-page-controls/)
})

test('template failures are errors with retry state rather than empty or loading results', () => {
  assert.equal(typeof generationTemplatePanelState, 'function')
  assert.equal(generationTemplatePanelState({ loading: true, error: '' }, []), 'loading')
  assert.equal(generationTemplatePanelState({ loading: false, error: 'network down' }, []), 'error')
  assert.equal(generationTemplatePanelState({ loading: false, error: '' }, []), 'empty')
  assert.equal(generationTemplatePanelState({ loading: false, error: '' }, [{}]), 'ready')
})

test('snapshot failures have their own error state instead of a perpetual loading placeholder', () => {
  assert.equal(typeof generationSnapshotPanelState, 'function')
  const result = { task_id: 'task-1', snapshot: null }
  assert.equal(generationSnapshotPanelState(result, { loading: true, error: '' }), 'loading')
  assert.equal(generationSnapshotPanelState(result, { loading: false, error: 'snapshot denied' }), 'error')
  assert.equal(generationSnapshotPanelState(result, { loading: false, error: '' }), 'idle')
  assert.equal(generationSnapshotPanelState({ ...result, snapshot: { snapshot_version: 3 } }, { loading: false, error: '' }), 'ready')
})

test('export filters include graph_scopes and invalidate previews when scopes change', () => {
  const samples = [
    {
      sample_id: 'sample-a', task_id: 'task-a', scenario_id: 'scenario-a', scenario_version: '1',
      status: 'approved', coverage_units: [], evidence: [],
      metadata: { graph_scope: 'scope-a' },
    },
    {
      sample_id: 'sample-b', task_id: 'task-a', scenario_id: 'scenario-a', scenario_version: '1',
      status: 'approved', coverage_units: [], evidence: [],
      metadata: { graph_scope: 'scope-b' },
    },
  ]
  const documents = [
    { document_id: 'doc-a', corpus_id: 'corpus-a', group_id: 'scope-a' },
    { document_id: 'doc-c', corpus_id: 'corpus-c', group_id: 'scope-c' },
  ]
  assert.deepEqual(
    deriveExportFilterOptions(samples, documents, ['scope-a', 'scope-b']).graphScopes,
    ['scope-a', 'scope-b', 'scope-c'],
  )

  const baseFilters = {
    format: 'alpaca', includeThink: true, taskId: '', sampleIds: [],
    scenarioSnapshotKey: '', coverageUnits: [], corpusIds: [], graphScopes: ['scope-a'],
  }
  const baseRequest = buildDatasetExportRequest(baseFilters)
  assert.deepEqual(baseRequest.graph_scopes, ['scope-a'])
  const preview = { requestKey: JSON.stringify(baseRequest), eligible_sample_count: 1 }
  const changedRequest = buildDatasetExportRequest({ ...baseFilters, graphScopes: ['scope-b'] })
  assert.notEqual(JSON.stringify(changedRequest), JSON.stringify(baseRequest))
  assert.equal(selectCurrentExportPreview(preview, changedRequest), null)
  assert.deepEqual(filterApprovedExportSamples(samples, baseRequest, documents), [samples[0]])
  assert.deepEqual(filterApprovedExportSamples(samples, changedRequest, documents), [samples[1]])
})

test('session browser cleanup removes both tracked tasks and the bearer token', () => {
  assert.equal(typeof clearSessionBrowserData, 'function')
  const values = new Map([
    ['graphitiBusinessJobs', '[{"job_id":"private-job"}]'],
    ['graphitiBusinessToken', 'private-token'],
    ['unrelatedPreference', 'keep'],
  ])
  const storage = {
    getItem: (key) => values.get(key) ?? null,
    removeItem: (key) => values.delete(key),
  }
  clearSessionBrowserData(storage, storage)
  assert.equal(values.has('graphitiBusinessJobs'), false)
  assert.equal(values.has('graphitiBusinessToken'), false)
  assert.equal(values.get('unrelatedPreference'), 'keep')
})

test('document upload metadata includes optional usage_note and trims provided values', () => {
  assert.equal(typeof buildDocumentUploadMetadata, 'function')
  const values = new Map([
    ['title', '  Field manual  '],
    ['author', ' Staff college '],
    ['source_url', ' https://sources.example/book '],
    ['authorization_note', ' Authorized for offline training. '],
    ['usage_note', ' Evaluation only. '],
    ['corpus_id', ' books '],
    ['group_id', ' books-graph '],
    ['chunk_min_characters', '800'],
    ['chunk_max_characters', '4000'],
    ['chunk_overlap_characters', '400'],
    ['chunking_strategy_version', ' recursive-sentence-first-v1 '],
  ])
  const metadata = buildDocumentUploadMetadata({ get: (key) => values.get(key) ?? null })
  assert.equal(metadata.usage_note, 'Evaluation only.')
  assert.equal(metadata.authorization_note, 'Authorized for offline training.')
  assert.equal(metadata.title, 'Field manual')
  assert.equal(metadata.chunking_strategy_version, 'recursive-sentence-first-v1')
  const legacyFormMetadata = buildDocumentUploadMetadata({ get: () => null })
  assert.equal(legacyFormMetadata.usage_note, '')
  assert.equal(legacyFormMetadata.chunking_strategy_version, 'recursive-boundaries-v3')
  const legacyValueMetadata = buildDocumentUploadMetadata({
    get: (key) => (key === 'chunking_strategy_version' ? 'unversioned-legacy' : null),
  })
  assert.equal(legacyValueMetadata.chunking_strategy_version, 'recursive-boundaries-v3')
})

test('document upload request sends the chunk strategy version as a multipart field', async () => {
  const previousSessionStorage = globalThis.sessionStorage
  const previousXhr = globalThis.XMLHttpRequest
  globalThis.sessionStorage = {
    getItem: (key) => (key === 'graphitiBusinessToken' ? 'token-1' : null),
  }
  globalThis.XMLHttpRequest = FakeXMLHttpRequest
  FakeXMLHttpRequest.reset()
  try {
    const metadata = buildDocumentUploadMetadata({
      get: (key) => ({
        title: ' Field manual ',
        corpus_id: ' books ',
        group_id: ' books-graph ',
        chunk_min_characters: '800',
        chunk_max_characters: '4000',
        chunk_overlap_characters: '400',
        chunking_strategy_version: 'recursive-sentence-first-v1',
      })[key] ?? null,
    })
    const pending = documentsApi.upload(new Blob(['hello'], { type: 'text/plain' }), metadata)
    const [xhr] = FakeXMLHttpRequest.instances
    assert.equal(xhr.method, 'POST')
    assert.equal(xhr.url, '/api/v1/documents')
    assert.equal(new URL(xhr.url, 'http://localhost').search, '')
    assert.equal(xhr.body.get('chunking_strategy_version'), 'recursive-sentence-first-v1')
    assert.equal(xhr.body.get('title'), 'Field manual')
    assert.ok(xhr.body.get('file') instanceof Blob)
    xhr.respond({ status: 201, body: { document_id: 'doc-1', file_name: 'book.txt', chunk_count: 1 } })
    const result = await pending
    assert.equal(result.document_id, 'doc-1')

    const legacyMetadata = buildDocumentUploadMetadata({ get: () => null })
    const legacyPending = documentsApi.upload(
      new Blob(['legacy'], { type: 'text/plain' }),
      legacyMetadata,
    )
    const legacyXhr = FakeXMLHttpRequest.instances[1]
    assert.equal(legacyXhr.body.get('chunking_strategy_version'), 'recursive-boundaries-v3')
    assert.notEqual(legacyXhr.body.get('chunking_strategy_version'), 'unversioned-legacy')
    legacyXhr.respond({ status: 201, body: { document_id: 'doc-2' } })
    await legacyPending
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.XMLHttpRequest = previousXhr
    FakeXMLHttpRequest.reset()
  }
})

test('filters documents to the selected corpus and assigned workspace scopes', () => {
  assert.equal(typeof filterScopedDocuments, 'function')
  const documents = [
    { document_id: 'doc-a', corpus_id: 'corpus-a', group_id: 'graph-a' },
    { document_id: 'doc-b', corpus_id: 'corpus-b', group_id: 'graph-a' },
    { document_id: 'doc-c', corpus_id: 'corpus-a', group_id: 'graph-c' },
  ]
  const preparer = {
    roles: ['data_preparer'],
    corpus_ids: ['corpus-a'],
    graph_scopes: ['graph-a'],
  }
  assert.deepEqual(filterScopedDocuments(documents, preparer), [documents[0]])
  assert.deepEqual(filterScopedDocuments(documents, preparer, 'corpus-b'), [])
  assert.deepEqual(
    filterScopedDocuments(documents, { roles: ['data_admin'], corpus_ids: null, graph_scopes: null }),
    documents,
  )
  assert.deepEqual(filterScopedDocuments(documents, null, 'corpus-a'), [documents[0], documents[2]])
})
