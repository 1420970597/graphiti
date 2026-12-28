// Bounded batch review through the real AppContent wiring: explicit selection,
// serial single-sample writes, truthful partial outcomes, and session fences.
import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { createServer } from 'vite'
import {
  createHookHarness,
  findElement,
  findAllElements,
  textOf,
} from './helpers/hook-harness.js'
import {
  MAX_BATCH_REVIEW_SELECTION,
  batchReviewTargets,
  classifyBatchReviewError,
  mergeReviewTokens,
  pruneBatchReviewSelection,
  summarizeBatchReviewOutcomes,
  toggleBatchReviewSelection,
  upsertSampleRows,
} from '../src/batch-review.js'

let vite
let AppContent
let preloadWorkspacePage
let authApi
let documentsApi
let jobsApi
let samplesApi
let realReview

function memoryStorage() {
  const values = new Map()
  return {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, String(value)),
    removeItem: (key) => values.delete(key),
    clear: () => values.clear(),
  }
}

function installBrowserGlobals() {
  globalThis.window = {
    location: { hash: '' },
    addEventListener() {},
    removeEventListener() {},
    history: { replaceState() {}, pushState() {} },
    setInterval: () => 0,
    clearInterval() {},
    // The review page defers its first read through a timer; run it at once so
    // the harness can settle the page without a browser event loop.
    setTimeout: (callback) => { callback(); return 0 },
    clearTimeout() {},
    confirm: () => true,
  }
  globalThis.sessionStorage = memoryStorage()
  globalThis.localStorage = memoryStorage()
}

before(async () => {
  installBrowserGlobals()
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'batch-review-test-entrypoint',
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
  ;({ AppContent, preloadWorkspacePage } = await vite.ssrLoadModule('/src/main.jsx'))
  ;({ authApi, documentsApi, jobsApi, samplesApi } = await vite.ssrLoadModule('/src/api.js'))
  realReview = samplesApi.review
})

after(async () => {
  samplesApi.review = realReview
  await vite?.close()
})

function deferred() {
  let resolve
  let reject
  const promise = new Promise((settle, fail) => {
    resolve = settle
    reject = fail
  })
  return { promise, resolve, reject }
}

async function flushPromises() {
  await Promise.resolve()
  await Promise.resolve()
  await new Promise((resolve) => setImmediate(resolve))
}

function installSyntheticFormData(t) {
  const RealFormData = globalThis.FormData
  class SyntheticFormData extends RealFormData {
    constructor(form) {
      super()
      for (const [key, value] of form?.entries ?? []) this.set(key, value)
    }
  }
  globalThis.FormData = SyntheticFormData
  t.after(() => { globalThis.FormData = RealFormData })
}

function formWithField(tree, name) {
  return findElement(tree, (element) => (
    element.type === 'form'
    && typeof element.props.onSubmit === 'function'
    && findAllElements(element.props.children, (child) => child.props?.name === name).length > 0
  ))
}

function currentPage(harness) {
  const host = findElement(harness.tree, (element) => typeof element.props?.renderPage === 'function')
  assert.ok(host, 'workspace page host should render')
  return host.props.renderPage()
}

function currentPageOrNull(harness) {
  const host = findElement(harness.tree, (element) => typeof element.props?.renderPage === 'function')
  return host ? host.props.renderPage() : null
}

async function navigate(harness, label) {
  const link = findElement(harness.tree, (element) => (
    element.props?.['aria-label'] === label && typeof element.props?.onClick === 'function'
  ))
  assert.ok(link, `navigation link ${label} should render`)
  if (label === '审核与评分') await preloadWorkspacePage('review')
  link.props.onClick({ preventDefault() {} })
}

function sampleRecord(sampleId, status = 'needs_review', overrides = {}) {
  return {
    sample_id: sampleId,
    task_id: 'synthetic-task',
    scenario_id: 'synthetic-scenario',
    scenario_version: '1',
    question: `合成问题 ${sampleId}？`,
    answer: `合成答案 ${sampleId}`,
    status,
    evidence: [],
    completions: [],
    provenance: { model_id: 'synthetic-model' },
    metadata: {},
    ...overrides,
  }
}

async function renderApp(t, { roles = ['reviewer'] } = {}) {
  installSyntheticFormData(t)
  globalThis.sessionStorage.clear()
  authApi.login = async (username) => ({
    token: 'synthetic-token',
    user_id: 'user-1',
    username,
    roles,
  })
  authApi.logout = async () => {}
  documentsApi.formats = async () => ({ max_file_bytes: 1024 * 1024, extensions: ['.md'] })
  jobsApi.list = async () => []
  samplesApi.counts = async () => ({ total: 0, by_status: {}, by_task: {} })
  samplesApi.get = async (sampleId) => sampleRecord(sampleId)
  samplesApi.review = async (sampleId) => sampleRecord(sampleId, 'approved')
  const harness = createHookHarness(
    AppContent,
    { sessionEpoch: { current: 0 } },
    { runEffects: false },
  )
  // Settle the mount-only effects without a token so later renders do not
  // replay them as uninitialized.
  harness.flushEffects()
  const loginForm = formWithField(harness.tree, 'username')
  assert.ok(loginForm, 'login form should render')
  loginForm.props.onSubmit({
    preventDefault() {},
    currentTarget: { entries: [['username', 'synthetic-user'], ['password', 'synthetic-pass']] },
  })
  await flushPromises()
  // Settle the workspace-entry effects (hash routing, job snapshot, overview
  // counts) before a test navigates, so navigation owns the latest route.
  harness.flushEffects()
  await flushPromises()
  return harness
}

async function openReview(harness, { samples, tokens, nextOffset = null }) {
  samplesApi.page = async () => ({
    items: samples,
    total: samples.length,
    limit: 50,
    offset: 0,
    next_offset: nextOffset,
    review_tokens: tokens,
  })
  await navigate(harness, '审核与评分')
  harness.flushEffects()
  await flushPromises()
}

function sampleCheckboxes(harness) {
  const page = currentPageOrNull(harness)
  if (!page) return []
  return findAllElements(page, (element) => (
    element.type === 'input'
    && element.props?.type === 'checkbox'
    && String(element.props?.['aria-label'] ?? '').startsWith('选择样本 ')
  ))
}

function buttonWithText(harness, text) {
  const page = currentPageOrNull(harness)
  if (!page) return null
  return findElement(page, (element) => (
    typeof element.props?.onClick === 'function' && textOf(element) === text
  ))
}

function batchCountText(harness) {
  const page = currentPageOrNull(harness)
  if (!page) return ''
  const node = findElement(page, (element) => (
    element.props?.['aria-live'] === 'polite' && textOf(element).startsWith('已选择 ')
  ))
  return node ? textOf(node) : ''
}

function selectSample(harness, sampleId) {
  const checkbox = sampleCheckboxes(harness).find((element) => (
    element.props['aria-label'].includes(` ${sampleId} `)
  ))
  assert.ok(checkbox, `checkbox for ${sampleId} should render`)
  checkbox.props.onChange({ target: { checked: true } })
}

function reviewSearchInput(harness) {
  const input = findElement(currentPage(harness), (element) => (
    element.props?.['aria-label'] === '搜索样本' && typeof element.props?.onChange === 'function'
  ))
  assert.ok(input, 'review search input should render')
  return input
}

function sampleRowButton(harness, sampleId) {
  const button = findElement(currentPageOrNull(harness), (element) => (
    element.type === 'button'
    && element.props?.['aria-pressed'] !== undefined
    && textOf(element).includes(sampleId)
  ))
  assert.ok(button, `queue row button for ${sampleId} should render`)
  return button
}

async function submitBatch(harness, label) {
  const button = buttonWithText(harness, label)
  assert.ok(button, `batch button ${label} should render`)
  button.props.onClick()
  await flushPromises()
}

test('pure selection helpers stay bounded and drop changed content', () => {
  const tokens = { 'sample-a': 'token-a', 'sample-b': 'token-b' }
  const samples = [
    sampleRecord('sample-a'),
    sampleRecord('sample-b'),
    sampleRecord('sample-c', 'approved'),
  ]
  let selection = new Map()
  selection = toggleBatchReviewSelection(selection, 'sample-a', tokens['sample-a'])
  selection = toggleBatchReviewSelection(selection, 'sample-c', 'token-c')
  // Toggling only stores the pair; the prune against visible rows is what
  // drops a selection that is not batchable.
  assert.deepEqual([...selection.keys()], ['sample-a', 'sample-c'])
  assert.deepEqual([...pruneBatchReviewSelection(selection, samples, tokens).keys()], ['sample-a'])
  assert.deepEqual(
    [...pruneBatchReviewSelection(selection, samples, { 'sample-a': 'changed' }).keys()],
    [],
  )
  assert.equal(MAX_BATCH_REVIEW_SELECTION, 20)
  assert.deepEqual(mergeReviewTokens({ old: '1' }, { new: '2' }, { append: true }), {
    old: '1',
    new: '2',
  })
  assert.deepEqual(mergeReviewTokens({ old: '1' }, { new: '2' }), { new: '2' })
  assert.equal(classifyBatchReviewError({ status: 412 }), 'refused')
  assert.equal(classifyBatchReviewError({ status: 409 }), 'refused')
  assert.equal(classifyBatchReviewError({ status: 401 }), 'unauthorized')
  assert.equal(classifyBatchReviewError(new Error('network')), 'unknown')
  assert.deepEqual(
    summarizeBatchReviewOutcomes(
      [{ result: 'completed' }, { result: 'refused' }, { result: 'unknown' }],
      2,
    ),
    { completed: 1, refused: 1, unauthorized: 0, unknown: 1, remaining: 2, total: 5 },
  )
})

test('overlapping pages upsert by id and duplicate rows produce one write each', () => {
  // A row that appears on two offset pages keeps its first position but the
  // newest payload, so a review never acts on a stale duplicate.
  const merged = upsertSampleRows(
    [sampleRecord('sample-a'), sampleRecord('sample-b')],
    [sampleRecord('sample-b', 'approved'), sampleRecord('sample-c')],
  )
  assert.deepEqual(merged.map((sample) => [sample.sample_id, sample.status]), [
    ['sample-a', 'needs_review'],
    ['sample-b', 'approved'],
    ['sample-c', 'needs_review'],
  ])
  assert.deepEqual(
    upsertSampleRows([], [sampleRecord('sample-a'), sampleRecord('sample-a'), sampleRecord('sample-b')])
      .map((sample) => sample.sample_id),
    ['sample-a', 'sample-b'],
  )

  // The selection bound is a bound on writes: repeated row ids for one checked
  // sample still produce exactly one target.
  const rows = Array.from(
    { length: MAX_BATCH_REVIEW_SELECTION },
    (_, index) => sampleRecord(`sample-${index}`),
  )
  rows.push(sampleRecord('sample-0'))
  const tokens = Object.fromEntries(
    rows.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  const selection = new Map(
    rows.map((sample) => [sample.sample_id, tokens[sample.sample_id]]),
  )
  assert.equal(selection.size, MAX_BATCH_REVIEW_SELECTION)
  assert.equal(batchReviewTargets(selection, rows, tokens).length, MAX_BATCH_REVIEW_SELECTION)
})

test('stale rows cannot be selected or submitted while the next window loads', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b')]
  const tokens = { 'sample-a': 'token-a', 'sample-b': 'token-b' }
  await openReview(harness, { samples, tokens })
  selectSample(harness, 'sample-a')
  // Capture the old render's submit handler: its closure still has the
  // selection, but the shared window ref has already been invalidated.
  const staleSubmit = buttonWithText(harness, '批量批准所选')
  assert.ok(staleSubmit)
  let writes = 0
  samplesApi.review = async (sampleId) => {
    writes += 1
    return sampleRecord(sampleId, 'approved')
  }
  const pending = deferred()
  samplesApi.page = () => pending.promise
  reviewSearchInput(harness).props.onChange({ target: { value: 'narrowed' } })
  // The debounce has not started the read yet, but the old rows are invalid.
  assert.ok(sampleCheckboxes(harness).every((checkbox) => checkbox.props.disabled))
  staleSubmit.props.onClick()
  await flushPromises()
  assert.equal(writes, 0, 'a stale window never becomes a write')
  harness.flushEffects()
  await flushPromises()
  pending.resolve({
    items: [sampleRecord('sample-a')],
    total: 1,
    review_tokens: { 'sample-a': 'token-a' },
  })
  await flushPromises()
  assert.equal(sampleCheckboxes(harness)[0].props.disabled, false)
  assert.match(batchCountText(harness), /已选择 0 \/ 20/)
})

test('a failed refresh closes the batch window before a stale submit runs', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a')]
  const tokens = { 'sample-a': 'token-a' }
  await openReview(harness, { samples, tokens })
  selectSample(harness, 'sample-a')
  const staleSubmit = buttonWithText(harness, '批量批准所选')
  assert.ok(staleSubmit)
  let writes = 0
  samplesApi.review = async (sampleId) => {
    writes += 1
    return sampleRecord(sampleId, 'approved')
  }
  samplesApi.page = async () => { throw new Error('synthetic page failure') }
  reviewSearchInput(harness).props.onChange({ target: { value: 'broken' } })
  harness.flushEffects()
  await flushPromises()
  staleSubmit.props.onClick()
  await flushPromises()
  assert.equal(writes, 0)
  assert.ok(findElement(currentPage(harness), (element) => (
    element.props?.title === '读取审核队列失败'
  )))
})

test('a filter change stops unsent writes but keeps the sent outcome and remainder', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b')]
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens, nextOffset: 50 })
  const loadMore = buttonWithText(harness, '加载更多样本')
  assert.ok(loadMore)

  const calls = []
  samplesApi.review = (sampleId) => {
    const request = deferred()
    calls.push({ sampleId, request })
    return request.promise
  }
  const pageCalls = []
  const loadedPage = samplesApi.page
  samplesApi.page = async (parameters = {}) => {
    pageCalls.push(parameters)
    if (parameters.search === 'narrowed') {
      return {
        items: [sampleRecord('sample-d')],
        total: 1,
        review_tokens: { 'sample-d': 'token-d' },
      }
    }
    return loadedPage(parameters)
  }

  selectSample(harness, 'sample-a')
  selectSample(harness, 'sample-b')
  await submitBatch(harness, '批量批准所选')
  assert.equal(calls.length, 1)

  // Pagination/append is fenced while the batch owns the queue window.
  const appendsBefore = pageCalls.length
  loadMore.props.onClick()
  await flushPromises()
  assert.equal(pageCalls.length, appendsBefore)

  // A new filter cancels unsent writes but not the one already in flight.
  reviewSearchInput(harness).props.onChange({ target: { value: 'narrowed' } })
  harness.flushEffects()
  await flushPromises()
  calls[0].request.resolve(sampleRecord('sample-a', 'approved'))
  await flushPromises()

  assert.equal(calls.length, 1, 'the cancelled batch sends no further write')
  const summary = findElement(currentPage(harness), (element) => (
    typeof element.props?.description === 'string'
    && element.props.description.includes('已完成 1 条')
  ))
  assert.ok(summary, 'the settled write is still reported')
  assert.match(summary.props.description, /剩余 1 条未提交/)
})

test('batch rejection sends the shared reason and batch approval does not', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a')]
  const tokens = { 'sample-a': 'token-a' }
  await openReview(harness, { samples, tokens })
  const calls = []
  samplesApi.review = async (sampleId, values) => {
    calls.push({ sampleId, values })
    return sampleRecord(sampleId, values.status)
  }
  const reasonInput = findElement(currentPage(harness), (element) => (
    typeof element.props?.onChange === 'function'
    && String(element.props?.placeholder ?? '').includes('拒绝原因')
  ))
  assert.ok(reasonInput)
  reasonInput.props.onChange({ target: { value: '证据不足' } })

  selectSample(harness, 'sample-a')
  await submitBatch(harness, '批量批准所选')
  assert.deepEqual(calls[0].values, { status: 'approved' })

  selectSample(harness, 'sample-a')
  await submitBatch(harness, '批量拒绝所选')
  assert.deepEqual(calls[1].values, { status: 'rejected', reason: '证据不足' })

  // The stored reason is shown for the rejection only.
  const outcome = findAllElements(currentPage(harness), (element) => (
    element.type === 'li' && Array.isArray(element.props?.children)
  )).map((element) => textOf(element))
  assert.ok(outcome.some((label) => label.includes('sample-a') && label.includes('拒绝原因：证据不足')))
})

test('navigating away stops unsent writes and keeps the settled outcome', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b')]
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens })
  const calls = []
  samplesApi.review = (sampleId) => {
    const request = deferred()
    calls.push({ sampleId, request })
    return request.promise
  }
  selectSample(harness, 'sample-a')
  selectSample(harness, 'sample-b')
  await submitBatch(harness, '批量批准所选')
  assert.equal(calls.length, 1)

  await navigate(harness, '帮助手册')
  harness.flushEffects()
  await flushPromises()
  calls[0].request.resolve(sampleRecord('sample-a', 'approved'))
  await flushPromises()
  assert.equal(calls.length, 1, 'navigation cancels the next unsent write')

  await navigate(harness, '审核与评分')
  harness.flushEffects()
  await flushPromises()
  const summary = findElement(currentPage(harness), (element) => (
    typeof element.props?.description === 'string'
    && element.props.description.includes('已完成 1 条')
  ))
  assert.ok(summary, 'the settled write survives the navigation')
  assert.match(summary.props.description, /剩余 1 条未提交/)
})

test('the open detail is reconciled from the live selection after a batch', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b')]
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens })
  const detailReads = []
  samplesApi.get = async (sampleId) => {
    detailReads.push(sampleId)
    return sampleRecord(sampleId)
  }
  sampleRowButton(harness, 'sample-a').props.onClick()
  harness.flushEffects()
  await flushPromises()
  assert.deepEqual(detailReads, ['sample-a'])

  const calls = []
  samplesApi.review = (sampleId) => {
    const request = deferred()
    calls.push({ sampleId, request })
    return request.promise
  }
  selectSample(harness, 'sample-a')
  selectSample(harness, 'sample-b')
  await submitBatch(harness, '批量批准所选')
  assert.equal(calls.length, 1)

  // Move the open detail to b while a's write is still pending.
  sampleRowButton(harness, 'sample-b').props.onClick()
  harness.flushEffects()
  await flushPromises()
  assert.deepEqual(detailReads, ['sample-a', 'sample-b'])

  calls[0].request.resolve(sampleRecord('sample-a', 'approved'))
  await flushPromises()
  assert.equal(calls.length, 2)
  calls[1].request.resolve(sampleRecord('sample-b', 'approved'))
  await flushPromises()
  harness.flushEffects()
  await flushPromises()
  // Only the detail that is open now is reloaded, not the batch-start closure.
  assert.deepEqual(detailReads, ['sample-a', 'sample-b', 'sample-b'])
})

test('the review queue only offers explicit checks for batchable rows', async (t) => {
  const harness = await renderApp(t)
  const samples = [
    sampleRecord('sample-a'),
    sampleRecord('sample-b'),
    sampleRecord('sample-c', 'approved'),
    sampleRecord('sample-d'),
  ]
  await openReview(harness, {
    samples,
    tokens: { 'sample-a': 'token-a', 'sample-b': 'token-b', 'sample-c': 'token-c' },
  })

  const checkboxes = sampleCheckboxes(harness)
  assert.equal(checkboxes.length, 4)
  assert.deepEqual(checkboxes.map((element) => element.props.disabled), [
    false,
    false,
    true,
    true,
  ])
  assert.match(checkboxes[0].props['aria-label'], /sample-a/)
  assert.equal(batchCountText(harness), '已选择 0 / 20 条（仅限当前可见的待审核样本）')
})

test('selection is bounded to 20 and clears when the review filter changes', async (t) => {
  const harness = await renderApp(t)
  const samples = Array.from(
    { length: MAX_BATCH_REVIEW_SELECTION + 1 },
    (_, index) => sampleRecord(`sample-${index}`),
  )
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens })

  for (const sample of samples.slice(0, MAX_BATCH_REVIEW_SELECTION)) {
    selectSample(harness, sample.sample_id)
  }
  assert.match(batchCountText(harness), /已选择 20 \/ 20/)
  const lastCheckbox = sampleCheckboxes(harness).at(-1)
  assert.equal(lastCheckbox.props.disabled, true)
  lastCheckbox.props.onChange({ target: { checked: true } })
  assert.match(batchCountText(harness), /已选择 20 \/ 20/)

  const searchInput = findElement(currentPage(harness), (element) => (
    element.props?.['aria-label'] === '搜索样本' && typeof element.props.onChange === 'function'
  ))
  assert.ok(searchInput)
  searchInput.props.onChange({ target: { value: 'narrowed' } })
  harness.flushEffects()
  await flushPromises()
  assert.match(batchCountText(harness), /已选择 0 \/ 20/)
})

test('batch writes run serially and report partial outcomes without retrying', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b'), sampleRecord('sample-c')]
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens })

  const calls = []
  samplesApi.review = (sampleId, values, options) => {
    const request = deferred()
    calls.push({ sampleId, values, options, request })
    return request.promise
  }
  selectSample(harness, 'sample-a')
  selectSample(harness, 'sample-b')
  await submitBatch(harness, '批量批准所选')

  assert.equal(calls.length, 1, 'the second write waits for the first to settle')
  assert.equal(calls[0].sampleId, 'sample-a')
  assert.deepEqual(calls[0].values, { status: 'approved' })
  assert.deepEqual(calls[0].options, { ifMatch: '"token-sample-a"' })

  calls[0].request.resolve(sampleRecord('sample-a', 'approved'))
  await flushPromises()
  assert.equal(calls.length, 2, 'the second write starts only after the first settles')
  assert.equal(calls[1].sampleId, 'sample-b')

  calls[1].request.reject(
    Object.assign(new Error('dataset sample changed; reload before reviewing'), { status: 412 }),
  )
  await flushPromises()

  assert.equal(calls.length, 2, 'a refused write is never retried')
  const summary = findAllElements(currentPage(harness), (element) => (
    typeof element.props?.description === 'string'
    && element.props.description.includes('已完成 1 条')
  ))
  assert.equal(summary.length, 1)
  assert.match(summary[0].props.description, /被拒绝 1 条/)
  assert.doesNotMatch(summary[0].props.description, /剩余/)
  const outcomeLabels = findAllElements(currentPage(harness), (element) => (
    element.type === 'li' && Array.isArray(element.props?.children)
  )).map((element) => textOf(element))
  assert.ok(outcomeLabels.some((label) => label.includes('sample-a') && label.includes('已提交')))
  assert.ok(outcomeLabels.some((label) => label.includes('sample-b') && label.includes('被拒绝')))
})

test('a 401 during a batch ends the session and leaves no follow-on write', async (t) => {
  const originalFetch = globalThis.fetch
  t.after(() => { globalThis.fetch = originalFetch })
  const harness = await renderApp(t, { roles: ['reviewer'] })
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b')]
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens })
  // Use the real API layer so its 401 handling drives the workspace reset.
  samplesApi.review = realReview
  globalThis.sessionStorage.setItem('graphitiBusinessToken', 'synthetic-token')

  const reviewed = []
  globalThis.fetch = async (url) => {
    reviewed.push(String(url))
    return new Response(JSON.stringify({ detail: 'Business login required' }), {
      status: 401,
      headers: { 'Content-Type': 'application/json' },
    })
  }
  selectSample(harness, 'sample-a')
  selectSample(harness, 'sample-b')
  await submitBatch(harness, '批量批准所选')
  await flushPromises()

  assert.equal(reviewed.length, 1, 'a 401 stops the serial loop before the next write')
  assert.equal(formWithField(harness.tree, 'username') !== null, true, 'login recovery renders')
  assert.equal(
    findElement(harness.tree, (element) => textOf(element).includes('批量审核结果')),
    null,
  )
})

test('a 403 during a batch stops the writes but still reports and reconciles what settled', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b'), sampleRecord('sample-c')]
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens })

  // Count the queue reloads so the batch's own list reconciliation is visible.
  const pageCalls = []
  const loadedPage = samplesApi.page
  samplesApi.page = async (parameters = {}) => {
    pageCalls.push(parameters)
    return loadedPage(parameters)
  }

  // Open a detail so the batch has to reconcile it from the live selection.
  const detailReads = []
  samplesApi.get = async (sampleId) => {
    detailReads.push(sampleId)
    return sampleRecord(sampleId)
  }
  sampleRowButton(harness, 'sample-a').props.onClick()
  harness.flushEffects()
  await flushPromises()
  assert.deepEqual(detailReads, ['sample-a'])

  const calls = []
  samplesApi.review = async (sampleId) => {
    calls.push(sampleId)
    if (sampleId === 'sample-b') {
      throw Object.assign(new Error('insufficient business role'), { status: 403 })
    }
    return sampleRecord(sampleId, 'approved')
  }
  selectSample(harness, 'sample-a')
  selectSample(harness, 'sample-b')
  selectSample(harness, 'sample-c')
  const pageCallsBefore = pageCalls.length
  await submitBatch(harness, '批量批准所选')
  harness.flushEffects()
  await flushPromises()

  // A 403 is still unauthorized and stops the serial loop, but it denies the
  // action rather than ending the session: the settled results stay visible.
  assert.deepEqual(calls, ['sample-a', 'sample-b'], 'no write follows a 403')
  const summary = findElement(currentPage(harness), (element) => (
    typeof element.props?.description === 'string'
    && element.props.description.includes('已完成 1 条')
  ))
  assert.ok(summary, 'the settled outcomes are published')
  assert.match(summary.props.description, /无权限 1 条/)
  assert.match(summary.props.description, /剩余 1 条未提交/)
  assert.equal(pageCalls.length, pageCallsBefore + 1, 'the review queue reloads after the batch')
  assert.deepEqual(detailReads, ['sample-a', 'sample-a'], 'the open detail reloads after the batch')
})

test('a late batch response after logout cannot touch the newer workspace', async (t) => {
  const harness = await renderApp(t)
  const samples = [sampleRecord('sample-a'), sampleRecord('sample-b')]
  const tokens = Object.fromEntries(
    samples.map((sample) => [sample.sample_id, `token-${sample.sample_id}`]),
  )
  await openReview(harness, { samples, tokens })

  const calls = []
  samplesApi.review = (sampleId) => {
    const request = deferred()
    calls.push({ sampleId, request })
    return request.promise
  }
  selectSample(harness, 'sample-a')
  selectSample(harness, 'sample-b')
  await submitBatch(harness, '批量批准所选')
  assert.equal(calls.length, 1)

  const sessionAction = findElement(harness.tree, (element) => (
    typeof element.props?.onLogout === 'function' && element.props.tokenPresent === true
  ))
  assert.ok(sessionAction)
  sessionAction.props.onLogout()
  await flushPromises()

  calls[0].request.resolve(sampleRecord('sample-a', 'approved'))
  await flushPromises()
  assert.equal(calls.length, 1, 'the late result must not start the next write')

  // A new login starts from a clean review workspace.
  const loginForm = formWithField(harness.tree, 'username')
  assert.ok(loginForm)
  loginForm.props.onSubmit({
    preventDefault() {},
    currentTarget: { entries: [['username', 'next-user'], ['password', 'next-pass']] },
  })
  await flushPromises()
  await navigate(harness, '审核与评分')
  harness.flushEffects()
  await flushPromises()

  assert.match(batchCountText(harness), /已选择 0 \/ 20/)
  assert.equal(
    findElement(currentPage(harness), (element) => textOf(element).includes('批量审核结果')),
    null,
  )
})
