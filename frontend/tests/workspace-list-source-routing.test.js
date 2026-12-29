// The workspace has two kinds of list readers: tables that page one bounded
// window at a time, and surfaces (overview metrics, export filters) that need
// the full authorized list. These harnesses prove a page response can never
// shrink the full list and a review page can never overwrite export samples.

import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

import { createRequestState, beginRequest, isCurrentRequest } from '../src/request-state.js'
import {
  DEFAULT_PAGE_SIZE,
  OVERVIEW_DOCUMENT_WINDOW_SIZE,
  pageRequestKey,
  probePageSize,
  readListMetadata,
  splitProbedPage,
} from '../src/pagination.js'
import { preserveReviewSampleSelection } from '../src/review-sample-selection.js'
import { mergeReviewTokens, pruneBatchReviewSelection, upsertSampleRows } from '../src/batch-review.js'
import { DOCUMENT_SEARCH_MAX_LENGTH, GRAPH_SCOPE_MAX_LENGTH, SAMPLE_SEARCH_MAX_LENGTH, textLimitError } from '../src/input-limits.js'
import { formatUserFacingError } from '../src/user-facing-errors.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

function flowBody(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

function flush() {
  return new Promise((resolve) => setImmediate(resolve))
}

function normalizeRecordList(value) {
  return Array.isArray(value) ? value : []
}

function normalizeSampleList(value) {
  return Array.isArray(value) ? value.filter((item) => item && typeof item.sample_id === 'string') : []
}

function createDocumentPageHarness() {
  const state = {
    documentPage: { offset: 0, hasMore: false, total: null },
    documentCorpus: '',
    documentSearch: 'needle',
    documents: [],
    documentPageItems: [],
    documentState: { loading: false, error: '' },
    listCalls: [],
    listArguments: [],
  }
  const sessionEpoch = { current: 1 }
  const documentListRequest = createRequestState()
  const documentsApi = {
    list: (corpus, options) => {
      const request = deferred()
      state.listCalls.push(request)
      state.listArguments.push({ corpus, options })
      return request.promise
    },
  }
  const body = flowBody('function reloadDocuments(', 'function reloadOverviewDocuments(')
  const build = () => new Function(
    'documentPage',
    'documentCorpus',
    'documentSearch',
    'documentListRequest',
    'sessionEpoch',
    'beginRequest',
    'isCurrentRequest',
    'pageRequestKey',
    'probePageSize',
    'splitProbedPage',
    'DEFAULT_PAGE_SIZE',
    'normalizeRecordList',
    'readListMetadata',
    'documentsApi',
    'setDocumentState',
    'setDocumentPage',
    'setDocumentPageItems',
    'setDocuments',
    'textLimitError',
    'GRAPH_SCOPE_MAX_LENGTH',
    'DOCUMENT_SEARCH_MAX_LENGTH',
    'formatUserFacingError',
    `${body}\nreturn reloadDocuments`,
  )(
    state.documentPage,
    state.documentCorpus,
    state.documentSearch,
    { current: documentListRequest },
    sessionEpoch,
    beginRequest,
    isCurrentRequest,
    pageRequestKey,
    probePageSize,
    splitProbedPage,
    DEFAULT_PAGE_SIZE,
    normalizeRecordList,
    readListMetadata,
    documentsApi,
    (value) => { state.documentState = value },
    (value) => { state.documentPage = value },
    (value) => { state.documentPageItems = value },
    (value) => { state.documents = value },
    textLimitError,
    GRAPH_SCOPE_MAX_LENGTH,
    DOCUMENT_SEARCH_MAX_LENGTH,
    formatUserFacingError,
  )
  return {
    reloadDocuments: (offset) => build()(offset),
    setSearch(value) { state.documentSearch = value },
    get documents() { return state.documents },
    get documentPageItems() { return state.documentPageItems },
    get documentPage() { return state.documentPage },
    get listCalls() { return state.listCalls },
    get listArguments() { return state.listArguments },
  }
}

function createOverviewDocumentsHarness() {
  const state = {
    documents: [],
    documentPageItems: [],
    documentState: { loading: false, error: '' },
    listCalls: [],
    listArguments: [],
  }
  const sessionEpoch = { current: 1 }
  const documentAllRequest = createRequestState()
  const documentsApi = {
    list: (corpus, options, requestOptions) => {
      const request = deferred()
      state.listCalls.push(request)
      state.listArguments.push({ corpus, options, requestOptions })
      return request.promise
    },
  }
  const body = flowBody('function reloadOverviewDocuments(', 'function reloadDocumentStats(')
  const reloadOverviewDocuments = new Function(
    'beginRequest',
    'isCurrentRequest',
    'documentAllRequest',
    'sessionEpoch',
    'setDocumentState',
    'documentsApi',
    'setDocuments',
    'normalizeRecordList',
    'OVERVIEW_DOCUMENT_WINDOW_SIZE',
    'formatUserFacingError',
    `${body}\nreturn reloadOverviewDocuments`,
  )(
    beginRequest,
    isCurrentRequest,
    { current: documentAllRequest },
    sessionEpoch,
    (value) => { state.documentState = value },
    documentsApi,
    (value) => { state.documents = value },
    normalizeRecordList,
    OVERVIEW_DOCUMENT_WINDOW_SIZE,
    formatUserFacingError,
  )
  return {
    reloadOverviewDocuments,
    get documents() { return state.documents },
    get documentPageItems() { return state.documentPageItems },
    get listCalls() { return state.listCalls },
    get listArguments() { return state.listArguments },
  }
}

function createSamplePageHarness() {
  const state = {
    samples: [],
    reviewSamples: [],
    samplePage: { offset: 0, hasMore: false, total: null },
    sampleState: { loading: false, error: '' },
    selectedSampleId: 'sample-0',
    sampleFilter: '',
    sampleSearch: '',
    reviewTokens: {},
    batchSelection: new Map(),
    pageCalls: [],
    pageArguments: [],
  }
  const sessionEpoch = { current: 1 }
  const sampleListRequest = createRequestState()
  const samplesApi = {
    page: (options) => {
      const request = deferred()
      state.pageCalls.push(request)
      state.pageArguments.push(options)
      return request.promise
    },
  }
  const body = flowBody('async function loadSamplePage(', 'const visibleReviewSamples =')
  const build = () => new Function(
    'sessionEpoch',
    'sampleFilter',
    'sampleSearch',
    'samplePage',
    'sampleListRequest',
    'beginRequest',
    'isCurrentRequest',
    'pageRequestKey',
    'setSampleState',
    'samplesApi',
    'reviewSamples',
    'setReviewSamples',
    'setSamplePage',
    'setSelectedSampleId',
    'preserveReviewSampleSelection',
    'normalizeSampleList',
    'DEFAULT_PAGE_SIZE',
    'samples',
    'setSamples',
    'reviewTokens',
    'setReviewTokens',
    'setBatchReviewSelection',
    'mergeReviewTokens',
    'pruneBatchReviewSelection',
    'upsertSampleRows',
    'batchReviewRun',
    'reviewWindowRef',
    'setReviewWindow',
    'textLimitError',
    'SAMPLE_SEARCH_MAX_LENGTH',
    'formatUserFacingError',
    `${body}\nreturn loadSamplePage`,
  )(
    sessionEpoch,
    state.sampleFilter,
    state.sampleSearch,
    state.samplePage,
    { current: sampleListRequest },
    beginRequest,
    isCurrentRequest,
    pageRequestKey,
    (value) => { state.sampleState = value },
    samplesApi,
    state.reviewSamples,
    (value) => { state.reviewSamples = value },
    (value) => { state.samplePage = value },
    (value) => { state.selectedSampleId = value },
    preserveReviewSampleSelection,
    normalizeSampleList,
    DEFAULT_PAGE_SIZE,
    state.samples,
    (value) => { state.samples = value },
    state.reviewTokens,
    (value) => { state.reviewTokens = value },
    (value) => { state.batchSelection = typeof value === 'function' ? value(state.batchSelection) : value },
    mergeReviewTokens,
    pruneBatchReviewSelection,
    upsertSampleRows,
    { current: null },
    { current: { key: '', ready: false } },
    () => {},
    textLimitError,
    SAMPLE_SEARCH_MAX_LENGTH,
    formatUserFacingError,
  )
  return {
    loadSamplePage: (options) => build()(options),
    setSearch(value) { state.sampleSearch = value },
    get samples() { return state.samples },
    get reviewSamples() { return state.reviewSamples },
    get samplePage() { return state.samplePage },
    get pageCalls() { return state.pageCalls },
    get pageArguments() { return state.pageArguments },
  }
}

test('a documents page response never replaces the full document list', async () => {
  const harness = createDocumentPageHarness()
  harness.reloadDocuments(0)
  harness.listCalls[0].resolve(
    Array.from({ length: DEFAULT_PAGE_SIZE + 1 }, (_, index) => ({ document_id: `doc-${index}` })),
  )
  await flush()

  assert.equal(harness.documentPageItems.length, DEFAULT_PAGE_SIZE)
  assert.deepEqual(harness.documents, [])
  assert.deepEqual(harness.listArguments[0], {
    corpus: '',
    options: { search: 'needle', limit: DEFAULT_PAGE_SIZE + 1, offset: 0 },
  })
  assert.deepEqual(harness.documentPage, { offset: 0, hasMore: true, total: null })
})

test('a late document page for an older search cannot settle', async () => {
  const harness = createDocumentPageHarness()
  harness.reloadDocuments(0)
  harness.setSearch('newer')
  harness.reloadDocuments(0)

  harness.listCalls[0].resolve([{ document_id: 'old-search' }])
  await flush()
  assert.deepEqual(harness.documentPageItems, [])

  harness.listCalls[1].resolve([{ document_id: 'new-search' }])
  await flush()
  assert.deepEqual(harness.documentPageItems, [{ document_id: 'new-search' }])
})

test('the overview reader loads only a bounded recent document window', async () => {
  const harness = createOverviewDocumentsHarness()
  harness.reloadOverviewDocuments()
  harness.listCalls[0].resolve([{ document_id: 'doc-a' }, { document_id: 'doc-b' }])
  await flush()

  assert.deepEqual(harness.documents.map((item) => item.document_id), ['doc-a', 'doc-b'])
  assert.deepEqual(harness.documentPageItems, [])
  assert.equal(harness.listArguments[0].corpus, '')
  assert.equal(harness.listArguments[0].options.limit, OVERVIEW_DOCUMENT_WINDOW_SIZE)
  assert.equal(harness.listArguments[0].requestOptions.signal instanceof AbortSignal, true)
})

test('a review page never overwrites export samples and sends the search to the API', async () => {
  const harness = createSamplePageHarness()
  harness.setSearch('needle')
  const run = harness.loadSamplePage()
  harness.pageCalls[0].resolve({
    items: [{ sample_id: 'sample-a' }],
    total: 1,
    next_offset: null,
  })
  await run

  assert.deepEqual(harness.reviewSamples.map((item) => item.sample_id), ['sample-a'])
  assert.deepEqual(harness.samples, [])
  assert.deepEqual(harness.pageArguments[0], {
    status: '',
    search: 'needle',
    limit: DEFAULT_PAGE_SIZE,
    offset: 0,
  })
  assert.deepEqual(harness.samplePage, { offset: 0, nextOffset: null, total: 1 })
})

test('switching the review search resets the offset and drops the old response', async () => {
  const harness = createSamplePageHarness()
  harness.setSearch('first')
  const first = harness.loadSamplePage()
  harness.setSearch('second')
  const second = harness.loadSamplePage()

  harness.pageCalls[1].resolve({ items: [{ sample_id: 'second' }], total: 1, next_offset: null })
  await second
  harness.pageCalls[0].resolve({ items: [{ sample_id: 'first' }], total: 1, next_offset: null })
  await first

  assert.deepEqual(harness.reviewSamples.map((item) => item.sample_id), ['second'])
  assert.equal(harness.samplePage.offset, 0)
  assert.equal(harness.pageArguments[1].offset, 0)
})

test('terminal document jobs refresh the reader that owns the current page', () => {
  const body = flowBody('function handleTerminalJob(', 'function trackJob(')
  assert.match(body, /refreshDocumentsForCurrentView\(\)/)
  assert.doesNotMatch(body, /reloadDocuments\(\)/)
})
