import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { DEFAULT_PAGE_SIZE } from '../src/pagination.js'
import { STAGE_EVIDENCE_UNAVAILABLE } from '../src/review-stage-evidence.js'
import {
  createHookHarness,
  findElement,
  findAllElements,
  textOf,
} from './helpers/hook-harness.js'

let vite
let AppContent
let DocumentDetailView
let DropdownField
let GenerationUncoveredUnits
let GraphEvidenceExcerpt
let GraphResolutionDetails
let GraphReviewSourcePreview
let authApi
let accountApi
let datasetsApi
let documentsApi
let generationApi
let graphApi
let jobsApi
let samplesApi
let scenariosApi
let usersApi

const DEFAULT_CHUNK_STRATEGY = 'recursive-boundaries-v2'
const SELECTED_CHUNK_STRATEGY = 'recursive-sentence-first-v1'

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
    setTimeout: () => 0,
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
      name: 'app-wiring-test-entrypoint',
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
  ;({
    AppContent,
    DocumentDetailView,
    DropdownField,
    GenerationUncoveredUnits,
    GraphReviewSourcePreview,
  } = await vite.ssrLoadModule('/src/main.jsx'))
  ;({ GraphEvidenceExcerpt } = await vite.ssrLoadModule('/src/GraphEvidenceSource.jsx'))
  ;({ GraphResolutionDetails } = await vite.ssrLoadModule('/src/GraphResolutionDetails.jsx'))
  ;({
    authApi,
    accountApi,
    datasetsApi,
    documentsApi,
    generationApi,
    graphApi,
    jobsApi,
    samplesApi,
    scenariosApi,
    usersApi,
  } = await vite.ssrLoadModule('/src/api.js'))
})

after(async () => {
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

function findInPage(harness, predicate) {
  return findElement(currentPage(harness), predicate)
}

function findAllInPage(harness, predicate) {
  return findAllElements(currentPage(harness), predicate)
}

function modal(harness, title) {
  return findInPage(harness, (element) => element.props?.title === title && element.props?.onClose)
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

async function renderApp(t, { roles = ['system_admin'] } = {}) {
  installSyntheticFormData(t)
  authApi.login = async (username) => ({
    token: 'synthetic-token',
    user_id: 'user-1',
    username,
    roles,
  })
  documentsApi.formats = async () => ({
    max_file_bytes: 1024 * 1024,
    extensions: ['.md'],
  })
  const harness = createHookHarness(AppContent, { sessionEpoch: { current: 0 } }, { runEffects: false })
  const loginForm = formWithField(harness.tree, 'username')
  assert.ok(loginForm, 'login form should render')
  loginForm.props.onSubmit({
    preventDefault() {},
    currentTarget: { entries: [['username', 'synthetic-user'], ['password', 'synthetic-pass']] },
  })
  await flushPromises()
  assert.equal(formWithField(harness.tree, 'username'), null, 'login form closes after login')
  return harness
}

function navigate(harness, label) {
  const link = findElement(harness.tree, (element) => (
    element.props?.['aria-label'] === label && typeof element.props?.onClick === 'function'
  ))
  assert.ok(link, `navigation link ${label} should render`)
  link.props.onClick({ preventDefault() {} })
}

function graphSearchResult({
  scope = 'scope-a',
  query = 'alpha',
  relation = {},
  entities = [],
} = {}) {
  return {
    graph_scope: scope,
    query,
    evidence_count: 1,
    candidate_limit: 10,
    candidate_limit_reached: false,
    unverified_source_count: 0,
    entities,
    relations: [{
      uuid: 'relation-1',
      name: 'SYNTHETIC_LINK',
      fact: 'Synthetic fact.',
      source_name: 'Synthetic Facility',
      target_name: 'Synthetic Team',
      source_node_uuid: 'entity-1',
      target_node_uuid: 'entity-2',
      evidence: [],
      evidence_review: { status: 'supported', history: [] },
      retrieval_rank: 1,
      rrf_score: 0.5,
      ...relation,
    }],
  }
}

function reviewSampleSummary(sampleId, question) {
  return {
    sample_id: sampleId,
    question,
    status: 'needs_review',
    evidence: [{ kind: 'graph_edge', source_id: 'edge-a' }],
    completions: [],
  }
}

function reviewSampleDetail(overrides = {}) {
  return {
    sample_id: 'sample-valid',
    task_id: 'task-1',
    scenario_id: 'scenario-1',
    scenario_version: '3',
    question: 'Synthetic review question?',
    think: 'Synthetic think.',
    answer: 'Synthetic answer.',
    instruction: '',
    scenario_context: '{"synthetic":true}',
    evidence: [
      {
        kind: 'graph_edge',
        source_id: 'edge:42',
        document_id: 'document-1',
        source_title: 'Synthetic Source',
        page_start: 2,
        page_end: 2,
        excerpt: 'GRAPH EDGE EXCERPT',
        source_locators: [],
      },
      {
        kind: 'episode',
        source_id: 'shared',
        document_id: 'document-1',
        source_title: 'Synthetic Source',
        page_start: 1,
        page_end: 1,
        excerpt: 'EPISODE EXCERPT',
        source_locators: [],
      },
      {
        kind: 'graph_edge',
        source_id: 'shared',
        document_id: 'document-1',
        source_title: 'Synthetic Source',
        page_start: 3,
        page_end: 3,
        excerpt: 'SHARED EDGE EXCERPT',
        source_locators: [],
      },
      {
        kind: 'scenario_field',
        source_id: 'field-1',
        field_path: 'situation.force_level',
        excerpt: 'SCENARIO FIELD EXCERPT',
      },
    ],
    coverage_units: [],
    completions: [],
    rubric: null,
    status: 'needs_review',
    provenance: {
      graph_version: 'evidence-sha256:synthetic',
      scenario_snapshot_id: 'scenario-1:3',
      model_id: 'generation-model',
      prompt_version: 'question.v1;think.think.v1;answer.answer.v1',
      generator_version: 'generator.v1',
      schema_version: 'dataset.sample.v2',
      generation_stages: {
        question: {
          model_id: 'model-q',
          prompt_version: 'question.v1',
          parameters: { temperature: 0.2 },
        },
        think: {
          model_id: 'model-t',
          prompt_version: 'think.v1',
          parameters: { temperature: 0.2 },
        },
        answer: {
          model_id: 'model-a',
          prompt_version: 'answer.v1',
          parameters: { temperature: 0.2 },
        },
      },
    },
    metadata: {
      include_think: true,
      answer_template_version: 'answer-template-1',
      think_template_version: 'think-template-1',
      coverage_goals: ['关系识别'],
      graph_scope: 'scope-a',
      scenario_evidence_version: 'scenario-evidence.v1',
      stage_sources_version: 'stage-sources.v1',
      stage_sources: {
        question: {
          prompt_version: 'question.v1',
          source_keys: ['graph_edge:edge:42', 'episode:shared'],
          source_sha256: 'a'.repeat(64),
          goal: '关系识别',
          budget: 2,
        },
        think: {
          prompt_version: 'think.v1',
          source_keys: ['episode:shared', 'graph_edge:shared'],
          source_sha256: 'b'.repeat(64),
        },
        answer: {
          prompt_version: 'answer.v1',
          source_keys: ['episode:shared', 'graph_edge:shared'],
          source_sha256: 'b'.repeat(64),
        },
      },
    },
    ...overrides,
  }
}

test('registration dialog resets to the default strategy on reopen and submits the selected value', async (t) => {
  const harness = await renderApp(t)
  navigate(harness, '文档与图谱')

  const openButton = findInPage(harness, (element) => element.props?.children === '登记文档')
  assert.ok(openButton)
  openButton.props.onClick()
  await flushPromises()

  const strategyField = () => findInPage(harness, (element) => (
    element.props?.name === 'chunking_strategy_version'
  ))
  assert.equal(strategyField().props.value, DEFAULT_CHUNK_STRATEGY)
  strategyField().props.onValueChange(SELECTED_CHUNK_STRATEGY)
  assert.equal(strategyField().props.value, SELECTED_CHUNK_STRATEGY)

  const registration = modal(harness, '登记文档')
  assert.ok(registration)
  const cancel = findElement(registration, (element) => (
    element.props?.children === '取消' && typeof element.props?.onClick === 'function'
  ))
  assert.ok(cancel)
  cancel.props.onClick()
  assert.equal(strategyField(), null)

  findInPage(harness, (element) => element.props?.children === '登记文档').props.onClick()
  await flushPromises()
  assert.equal(strategyField().props.value, DEFAULT_CHUNK_STRATEGY)

  const uploadCalls = []
  documentsApi.upload = async (file, metadata, options) => {
    uploadCalls.push({ file, metadata, options })
    return {
      document_id: 'document-new',
      corpus_id: metadata.corpus_id,
      group_id: metadata.group_id,
      title: 'Synthetic Document',
    }
  }
  strategyField().props.onValueChange(SELECTED_CHUNK_STRATEGY)
  const hiddenField = createHookHarness(DropdownField, strategyField().props)
  const hiddenStrategyInput = findElement(hiddenField.tree, (element) => (
    element.type === 'input' && element.props?.name === 'chunking_strategy_version'
  ))
  assert.equal(hiddenStrategyInput.props.value, SELECTED_CHUNK_STRATEGY)
  hiddenField.unmount()

  const registrationForm = findElement(modal(harness, '登记文档'), (element) => (
    element.type === 'form' && typeof element.props.onSubmit === 'function'
  ))
  assert.ok(registrationForm)
  const file = new File(['# synthetic'], 'synthetic.md', { type: 'text/markdown' })
  registrationForm.props.onSubmit({
    preventDefault() {},
    currentTarget: {
      entries: [
        ['file', file],
        ['corpus_id', ' corpus-synthetic '],
        ['group_id', 'group-synthetic'],
        ['chunking_strategy_version', hiddenStrategyInput.props.value],
        ['chunk_min_characters', '800'],
        ['chunk_max_characters', '4000'],
        ['chunk_overlap_characters', '400'],
      ],
    },
  })
  await flushPromises()

  assert.equal(uploadCalls.length, 1)
  assert.equal(uploadCalls[0].file, file)
  assert.equal(uploadCalls[0].metadata.chunking_strategy_version, SELECTED_CHUNK_STRATEGY)
  assert.equal(uploadCalls[0].metadata.corpus_id, 'corpus-synthetic')
  assert.equal(uploadCalls[0].metadata.group_id, 'group-synthetic')
  assert.equal(uploadCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(strategyField(), null, 'the dialog closes after a successful upload')
  harness.unmount()
})

test('graph search sends the edited scope and query, clears prior results on scope change, and ignores a late response', async (t) => {
  const harness = await renderApp(t)
  navigate(harness, '文档与图谱')

  const scopeInput = () => findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
  const queryInput = () => findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
  scopeInput().props.onChange({ target: { value: ' scope-a ' } })
  queryInput().props.onChange({ target: { value: ' alpha ' } })
  const calls = []
  const first = deferred()
  graphApi.search = (scope, query) => {
    calls.push({ scope, query })
    return calls.length === 1 ? first.promise : Promise.resolve(graphSearchResult({ scope, query }))
  }

  const searchForm = () => findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  ))
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.deepEqual(calls[0], { scope: 'scope-a', query: 'alpha' })

  // Editing the scope clears the in-flight request, so its late result is dropped.
  scopeInput().props.onChange({ target: { value: 'scope-b' } })
  assert.equal(scopeInput().props.value, 'scope-b')
  assert.equal(queryInput().props.value, ' alpha ')
  first.resolve(graphSearchResult({ scope: 'scope-a', query: 'alpha' }))
  await flushPromises()
  assert.equal(findInPage(harness, (element) => element.type?.name === 'GraphNeighborhood'), null)

  queryInput().props.onChange({ target: { value: 'beta' } })
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.deepEqual(calls[1], { scope: 'scope-b', query: 'beta' })
  const neighborhood = findInPage(harness, (element) => element.type?.name === 'GraphNeighborhood')
  assert.ok(neighborhood)
  assert.equal(neighborhood.props.relations.length, 1)
  assert.match(textOf(currentPage(harness)), /第 1 名/)
  assert.match(textOf(currentPage(harness)), /RRF 排序分 0\.5/)
  assert.match(textOf(currentPage(harness)), /仅用于本次检索排序，不代替人工复核/)
  assert.match(textOf(currentPage(harness)), /命中实体/)
  assert.match(textOf(currentPage(harness)), /检索主题：beta/)
  assert.ok(findInPage(harness, (element) => String(element.props?.className ?? '').includes('graph-relation-option')))
  harness.unmount()
})

test('graph search validates input and reports empty relations, candidate limits, and unverified sources', async (t) => {
  const harness = await renderApp(t)
  navigate(harness, '文档与图谱')
  const searchForm = () => findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  ))

  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  const errorCallout = findInPage(harness, (element) => element.props?.title === '图谱检索失败')
  assert.equal(errorCallout?.props.description, '请填写图谱范围和至少 2 个字符的检索主题。')

  findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
    .props.onChange({ target: { value: 'scope-a' } })
  findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
    .props.onChange({ target: { value: 'alpha' } })
  graphApi.search = async (scope, query) => ({
    graph_scope: scope,
    query,
    evidence_count: 0,
    candidate_limit: 10,
    candidate_limit_reached: true,
    unverified_source_count: 2,
    entities: [],
    relations: [],
  })
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.match(textOf(currentPage(harness)), /当前检索没有返回关系。/)
  assert.ok(findInPage(harness, (element) => element.props?.title === '检索候选达到上限'))
  assert.ok(findInPage(harness, (element) => element.props?.title === '部分来源未通过校验'))
  harness.unmount()
})

test('relation evidence renders resolution details only for resolution admins and hands the excerpt the real chunk reader', async (t) => {
  const harness = await renderApp(t)
  navigate(harness, '文档与图谱')
  const evidence = {
    episode_id: 'episode-1',
    document_id: 'document-1',
    chunk_id: 'chunk-1',
    chunk_sha256: 'a'.repeat(64),
    file_sha256: 'b'.repeat(64),
    excerpt: 'Synthetic excerpt.',
    source_title: 'Synthetic Source',
    page_start: 1,
    page_end: 1,
    source_locators: [{ kind: 'pdf_page', page_start: 1, page_end: 1 }],
  }
  const chunkCalls = []
  documentsApi.getChunks = async (documentId, chunkIds) => {
    chunkCalls.push({ documentId, chunkIds })
    return [{
      chunk_id: 'chunk-1',
      document_id: 'document-1',
      text: 'FULL SYNTHETIC SOURCE TEXT',
      text_sha256: 'a'.repeat(64),
    }]
  }
  graphApi.search = async (scope, query) => graphSearchResult({
    scope,
    query,
    relation: { evidence: [evidence] },
  })

  findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
    .props.onChange({ target: { value: 'scope-a' } })
  findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
    .props.onChange({ target: { value: 'alpha' } })
  findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  )).props.onSubmit({ preventDefault() {} })
  await flushPromises()

  const resolution = findInPage(harness, (element) => element.type === GraphResolutionDetails)
  assert.ok(resolution, 'resolution details render for system admins')
  assert.deepEqual(resolution.props.roles, ['system_admin'])

  const meta = findInPage(harness, (element) => (
    element.props?.pageStart === 1 && Array.isArray(element.props?.locators)
  ))
  assert.ok(meta)
  assert.equal(meta.props.pageEnd, 1)
  assert.deepEqual(meta.props.locators, evidence.source_locators)

  const beforeReviewExcerpt = findInPage(harness, (element) => element.type === GraphEvidenceExcerpt)
  assert.ok(beforeReviewExcerpt)
  assert.equal(beforeReviewExcerpt.props.evidence.episode_id, 'episode-1')
  assert.equal(beforeReviewExcerpt.props.getChunks, documentsApi.getChunks)
  assert.ok(findInPage(harness, (element) => element.props?.className === 'evidence-item'))
  assert.ok(findInPage(harness, (element) => element.props?.className === 'evidence-heading'))

  const detailRequests = []
  documentsApi.get = async (documentId) => {
    detailRequests.push(documentId)
    return { document_id: documentId, pages: [], source_blocks: [], chunks: [] }
  }
  findInPage(harness, (element) => element.props?.['aria-label'] === '查看引用原文页').props.onClick()
  await flushPromises()
  assert.deepEqual(detailRequests, ['document-1'])
  const detailView = findInPage(harness, (element) => element.type === DocumentDetailView)
  assert.ok(detailView)
  assert.equal(detailView.props.document.document_id, 'document-1')

  const reviewButton = findInPage(harness, (element) => (
    ['复核证据', '更新复核'].includes(element.props?.children)
  ))
  assert.ok(reviewButton)
  reviewButton.props.onClick()
  await flushPromises()
  assert.equal(chunkCalls.length, 1)
  const reviewPreview = findInPage(harness, (element) => element.type === GraphReviewSourcePreview)
  assert.ok(reviewPreview)
  assert.equal(reviewPreview.props.evidence.episode_id, 'episode-1')
  assert.equal(typeof reviewPreview.props.evidence.full_excerpt, 'string')
  assert.match(textOf(currentPage(harness)), /来源片段 · 1/)
  assert.match(textOf(currentPage(harness)), /1 条来源证据/)

  const excerptElement = findInPage(harness, (element) => element.type === GraphEvidenceExcerpt)
  assert.ok(excerptElement)
  assert.equal(excerptElement.props.getChunks, documentsApi.getChunks)

  const excerpt = createHookHarness(GraphEvidenceExcerpt, excerptElement.props)
  const toggle = findElement(excerpt.tree, (element) => element.props?.className === 'graph-evidence-full-toggle')
  assert.ok(toggle)
  toggle.props.onClick()
  await flushPromises()
  assert.deepEqual(chunkCalls.at(-1), { documentId: 'document-1', chunkIds: ['chunk-1'] })
  assert.equal(chunkCalls.length, 2)
  assert.match(textOf(excerpt.tree), /FULL SYNTHETIC SOURCE TEXT/)
  excerpt.unmount()
  harness.unmount()
})

async function settleReviewWorkspace(t, harness) {
  const apiSnapshot = new Map()
  for (const api of [
    scenariosApi, documentsApi, samplesApi, usersApi, datasetsApi, graphApi, accountApi,
    jobsApi, generationApi,
  ]) {
    apiSnapshot.set(api, Object.fromEntries(
      Object.entries(api).filter(([, value]) => typeof value === 'function'),
    ))
  }
  t.after(() => {
    for (const [api, entries] of apiSnapshot) Object.assign(api, entries)
  })
  for (const api of apiSnapshot.keys()) {
    for (const key of Object.keys(api)) {
      if (typeof api[key] === 'function') api[key] = async () => ({ items: [] })
    }
  }
  harness.flushEffects()
  await flushPromises()
  harness.flushEffects()
}

test('the authorized Review detail shows recorded stage input evidence and keeps stale details out', async (t) => {
  const harness = await renderApp(t, { roles: ['reviewer'] })
  await settleReviewWorkspace(t, harness)
  const timers = []
  const originalSetTimeout = window.setTimeout
  window.setTimeout = (callback) => {
    timers.push(callback)
    return timers.length
  }
  t.after(() => { window.setTimeout = originalSetTimeout })

  const pageRequest = deferred()
  const pageCalls = []
  samplesApi.page = (options) => {
    pageCalls.push(options)
    return pageRequest.promise
  }
  const detailRequests = []
  samplesApi.get = (sampleId) => {
    const request = deferred()
    detailRequests.push({ sampleId, request })
    return request.promise
  }

  navigate(harness, '审核与评分')
  harness.flushEffects()
  assert.equal(timers.length, 1, 'the Review list load is the only page timer')
  timers[0]()
  assert.deepEqual(pageCalls, [{ status: '', search: '', limit: DEFAULT_PAGE_SIZE, offset: 0 }])

  // The list and the selected detail stay deferred so the loading state is real.
  pageRequest.resolve({
    items: [
      reviewSampleSummary('sample-valid', 'First synthetic question'),
      reviewSampleSummary('sample-invalid', 'Second synthetic question'),
    ],
    total: 2,
    next_offset: null,
  })
  await flushPromises()
  harness.flushEffects()
  assert.equal(detailRequests[0].sampleId, 'sample-valid')
  assert.match(textOf(currentPage(harness)), /正在读取样本详情/)

  detailRequests[0].request.resolve(reviewSampleDetail())
  await flushPromises()

  const stageSources = (stage) => findAllInPage(harness, (element) => (
    element.props?.['data-stage'] === stage
    && String(element.props?.className ?? '').includes('review-stage-source')
  ))
  assert.deepEqual(
    stageSources('question').map((element) => element.props['data-source-key']),
    ['graph_edge:edge:42', 'episode:shared'],
  )
  assert.deepEqual(
    stageSources('answer').map((element) => element.props['data-source-key']),
    ['episode:shared', 'graph_edge:shared'],
  )
  assert.equal(stageSources('think').length, 2)
  const pageText = textOf(currentPage(harness))
  assert.match(pageText, /阶段来源仅表示生成时记录的证据键与顺序/)
  assert.match(pageText, /模型 model-q · 提示 question\.v1/)
  assert.match(pageText, /模型 model-t · 提示 think\.v1 · 模板 think-template-1/)
  assert.match(pageText, /模型 model-a · 提示 answer\.v1 · 模板 answer-template-1/)
  assert.match(pageText, /覆盖目标 关系识别 · 问题预算 2/)
  assert.match(pageText, /场景字段：situation\.force_level/)
  assert.match(pageText, /摘录：SCENARIO FIELD EXCERPT/)

  // Selecting the second sample starts a new detail request; a late response
  // from the previous selection must not replace the current one.
  const queueItems = findAllInPage(harness, (element) => (
    typeof element.props?.onClick === 'function'
    && String(element.props?.className ?? '').split(/\s+/).includes('review-queue-item')
  ))
  assert.equal(queueItems.length, 2)
  queueItems[1].props.onClick()
  harness.flushEffects()
  assert.equal(detailRequests[1].sampleId, 'sample-invalid')
  queueItems[0].props.onClick()
  harness.flushEffects()
  assert.equal(detailRequests[2].sampleId, 'sample-valid')

  const invalid = reviewSampleDetail({ sample_id: 'sample-invalid' })
  invalid.metadata.stage_sources_version = 'stage-sources.v2'
  detailRequests[1].request.resolve(invalid)
  await flushPromises()
  assert.equal(
    findInPage(harness, (element) => element.props?.title === '阶段输入证据不可用'),
    null,
  )

  detailRequests[2].request.resolve(reviewSampleDetail())
  await flushPromises()
  assert.match(textOf(currentPage(harness)), /阶段输入证据/)

  // A malformed recorded version shows the fixed warning, not a guessed join,
  // while the existing flat evidence entry stays readable.
  queueItems[1].props.onClick()
  harness.flushEffects()
  detailRequests[3].request.resolve(invalid)
  await flushPromises()
  const warning = findInPage(harness, (element) => element.props?.title === '阶段输入证据不可用')
  assert.ok(warning)
  assert.equal(warning.props.description, STAGE_EVIDENCE_UNAVAILABLE)
  assert.match(textOf(currentPage(harness)), /摘录：SCENARIO FIELD EXCERPT/)
  assert.equal(stageSources('question').length, 0)
  harness.unmount()
})

test('teacher scoring does not prefill or submit disabled legacy sample think', async (t) => {
  const harness = await renderApp(t, { roles: ['data_preparer'] })
  await settleReviewWorkspace(t, harness)
  const initialSetTimeout = window.setTimeout
  let loadPage
  window.setTimeout = (callback) => { loadPage = callback; return 1 }
  t.after(() => { window.setTimeout = initialSetTimeout })

  const sample = reviewSampleDetail()
  sample.metadata.include_think = false
  delete sample.metadata.stage_sources.think
  delete sample.provenance.generation_stages.think
  samplesApi.page = async () => ({
    items: [reviewSampleSummary(sample.sample_id, sample.question)],
    total: 1,
    next_offset: null,
  })
  samplesApi.get = async () => sample
  let scoringRequest
  samplesApi.score = async (sampleId, body) => {
    scoringRequest = { sampleId, ...body }
    return sample
  }

  navigate(harness, '审核与评分')
  harness.flushEffects()
  loadPage()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()
  const candidateFields = (rows) => findAllInPage(harness, (element) => (
    element.props?.rows === rows && typeof element.props?.onChange === 'function'
  ))
  assert.deepEqual(candidateFields(2).map((field) => field.props.value), ['', ''])
  candidateFields(4)[1].props.onChange({ target: { value: 'Other synthetic answer.' } })
  const scoreForm = formWithField(currentPage(harness), 'rubric_version')
  assert.ok(scoreForm)
  await scoreForm.props.onSubmit({
    preventDefault() {},
    currentTarget: { entries: [['rubric_version', 'rubric.v1'], ['dimensions', '{"scope":"Scope"}']] },
  })
  assert.equal(scoringRequest?.sampleId, sample.sample_id)
  assert.deepEqual(scoringRequest.candidates, [
    { completion_id: 'candidate-a', answer: sample.answer },
    { completion_id: 'candidate-b', answer: 'Other synthetic answer.' },
  ])
  harness.unmount()
})

test('uncovered generation units render a candidate label only when one matches', () => {
  const markup = renderToStaticMarkup(React.createElement(GenerationUncoveredUnits, {
    result: {
      uncovered_coverage_unit_ids: ['unit-1', 'unit-2'],
      candidate_coverage_units: [
        { unit_id: 'unit-1', label: 'Synthetic Label' },
        { unit_id: 'unit-3', label: 'Not Uncovered' },
      ],
    },
  }))
  assert.match(markup, /未覆盖关系单元（2）/)
  assert.match(markup, /<span>Synthetic Label<\/span><code>unit-1<\/code>/)
  assert.match(markup, /<li><code>unit-2<\/code><\/li>/)
  assert.doesNotMatch(markup, /unit-3|Not Uncovered/)
  assert.equal(
    renderToStaticMarkup(React.createElement(GenerationUncoveredUnits, {
      result: { uncovered_coverage_unit_ids: [], candidate_coverage_units: [] },
    })),
    '',
  )
})

test('authorized job refresh restores a completed generation result', async (t) => {
  const harness = await renderApp(t)
  const listCalls = []
  jobsApi.list = async (options) => {
    listCalls.push(options)
    return [{
      job_id: 'job-generation',
      job_type: 'dataset_generation',
      status: 'succeeded',
      result: { task_id: 'task-1', sample_ids: ['sample-1'] },
      updated_at: '2026-01-02T03:04:05.000000Z',
    }]
  }
  for (const api of [scenariosApi, documentsApi, samplesApi, usersApi, datasetsApi, graphApi, accountApi]) {
    for (const key of Object.keys(api)) {
      if (typeof api[key] === 'function') api[key] = async () => ({ items: [] })
    }
  }
  generationApi.getTask = async () => ({ scenario_id: 'scenario-1', scenario_snapshot_version: 1 })
  scenariosApi.getSnapshot = async () => ({ has_instantiation: false })
  harness.flushEffects()
  await flushPromises()
  await flushPromises()

  assert.deepEqual(listCalls, [{ limit: 100 }])
  navigate(harness, '数据生成')
  assert.match(textOf(currentPage(harness)), /最近生成结果/)
  assert.match(textOf(currentPage(harness)), /任务 task-1/)
  harness.unmount()
})

test('the active-job poll dispatches terminal handling once and stops polling', async (t) => {
  const harness = await renderApp(t)
  const intervals = []
  window.setInterval = (fn, ms) => {
    intervals.push({ fn, ms })
    return intervals.length
  }
  window.clearInterval = () => {}
  const running = {
    job_id: 'job-doc',
    job_type: 'document_ingest',
    status: 'running',
    document_id: 'document-1',
    updated_at: '2026-01-02T03:04:05.000001Z',
  }
  jobsApi.list = async () => [running]
  const pollCalls = []
  jobsApi.get = async (jobId) => {
    pollCalls.push(jobId)
    return { ...running, status: 'succeeded' }
  }
  for (const api of [scenariosApi, samplesApi, usersApi, datasetsApi, graphApi, accountApi]) {
    for (const key of Object.keys(api)) {
      if (typeof api[key] === 'function') api[key] = async () => ({ items: [] })
    }
  }
  let documentListCalls = 0
  documentsApi.list = async () => {
    documentListCalls += 1
    return []
  }
  documentsApi.formats = async () => ({ max_file_bytes: 1024, extensions: ['.md'] })

  harness.flushEffects()
  await flushPromises()
  await flushPromises()
  harness.flushEffects()

  assert.equal(intervals.length, 1, 'an active job starts the poll interval')
  assert.equal(intervals[0].ms, 5000)
  assert.deepEqual(pollCalls, ['job-doc'], 'the effect polls immediately')
  assert.equal(documentListCalls, 1, 'terminal handling reloads documents once')

  intervals[0].fn()
  await flushPromises()
  assert.deepEqual(pollCalls, ['job-doc'], 'the cleared poll no longer runs')
  harness.unmount()
})

test('a non-admin can search but sees neither resolution details nor graph scores', async (t) => {
  const harness = await renderApp(t, { roles: ['read_only'] })
  navigate(harness, '文档与图谱')
  graphApi.search = async (scope, query) => graphSearchResult({
    scope,
    query,
    relation: { evidence: [{ episode_id: 'episode-1', document_id: 'document-1', chunk_id: 'chunk-1', excerpt: 'Synthetic excerpt.' }] },
  })
  findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
    .props.onChange({ target: { value: 'scope-a' } })
  findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
    .props.onChange({ target: { value: 'alpha' } })
  findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  )).props.onSubmit({ preventDefault() {} })
  await flushPromises()

  assert.equal(findInPage(harness, (element) => element.type === GraphResolutionDetails), null)
  assert.match(textOf(currentPage(harness)), /第 1 名/)
  assert.doesNotMatch(textOf(currentPage(harness)), /RRF 排序分/)
  harness.unmount()
})

test('export format changes drive format guidance and invalidate a completed preflight', async (t) => {
  const harness = await renderApp(t)
  navigate(harness, '数据集导出')

  const formatField = () => findInPage(harness, (element) => element.props?.label === '数据格式')
  assert.deepEqual(formatField().props.options, [
    { value: 'alpaca', label: 'Alpaca SFT（JSONL）' },
    { value: 'sharegpt', label: 'ShareGPT SFT（JSONL）' },
    { value: 'grpo', label: 'GRPO（Parquet）' },
    { value: 'dpo', label: 'DPO（JSONL）' },
    { value: 'llamafactory_sft', label: 'LLaMA-Factory SFT（ZIP）' },
    { value: 'llamafactory_dpo', label: 'LLaMA-Factory DPO（ZIP）' },
  ])

  const calloutTitles = () => findAllInPage(harness, (element) => typeof element.props?.title === 'string')
    .map((element) => element.props.title)
  formatField().props.onValueChange('grpo')
  assert.ok(calloutTitles().includes('Parquet 依赖'))
  formatField().props.onValueChange('llamafactory_dpo')
  assert.ok(calloutTitles().includes('偏好对要求'))
  assert.ok(calloutTitles().includes('LLaMA-Factory ZIP 包'))
  formatField().props.onValueChange('alpaca')
  assert.equal(calloutTitles().includes('LLaMA-Factory ZIP 包'), false)

  const previewCalls = []
  const preview = deferred()
  datasetsApi.preview = (request) => {
    previewCalls.push(request)
    return preview.promise
  }
  findInPage(harness, (element) => element.props?.children === '运行预检').props.onClick()
  assert.equal(previewCalls.length, 1)
  assert.equal(previewCalls[0].format, 'alpaca')
  preview.resolve({
    requestKey: JSON.stringify(previewCalls[0]),
    matching_approved_sample_count: 1,
    eligible_sample_count: 1,
    invalid_sample_count: 0,
    schema_version: 'synthetic-v1',
    warnings: ['Synthetic raw warning'],
    warning_codes: ['SCOPE_APPROVED'],
    sample_issues: [],
    sample_issues_truncated: false,
  })
  const preflightWarning = () => findInPage(harness, (element) => (
    element.props?.title === '预检提醒'
    && element.props?.description === '仅统计当前账号可访问范围内已批准的样本。'
  ))
  await flushPromises()
  assert.ok(preflightWarning())

  formatField().props.onValueChange('sharegpt')
  assert.equal(preflightWarning(), null)
  harness.unmount()
})

test('read-only workspaces hide document registration and export controls', async (t) => {
  const harness = await renderApp(t, { roles: ['read_only'] })
  navigate(harness, '文档与图谱')
  assert.equal(findInPage(harness, (element) => element.props?.children === '登记文档'), null)
  navigate(harness, '数据集导出')
  assert.equal(findInPage(harness, (element) => element.props?.label === '数据格式'), null)
  harness.unmount()
})

test('DocumentDetailView applies only the current chunk preview and sends the adopted payload', async (t) => {
  const calls = []
  const pending = []
  documentsApi.previewChunkProfile = (documentId, profile) => {
    calls.push({ kind: 'preview', documentId, profile })
    const request = deferred()
    pending.push(request)
    return request.promise
  }
  documentsApi.applyChunkProfile = async (documentId, payload) => {
    calls.push({ kind: 'apply', documentId, payload })
  }

  const document = {
    document_id: 'document-1',
    corpus_id: 'corpus-1',
    group_id: 'group-1',
    source_format: 'md',
    source_url: '',
    authorization_note: '',
    usage_note: '',
    file_sha256: 'a'.repeat(64),
    author: 'Synthetic Author',
    parser_version: 'parser-1',
    page_count: 0,
    status: 'parsed',
    ingest_status: 'not_started',
    chunking_strategy_version: SELECTED_CHUNK_STRATEGY,
    chunk_min_characters: 100,
    chunk_max_characters: 1000,
    chunk_overlap_characters: 50,
    chunks: [],
    pages: [],
    source_blocks: [{ block_id: 'block-1', sequence: 0, block_type: 'paragraph', text: 'Synthetic block.', locator: { kind: 'paragraph' } }],
    integrity_report: null,
  }
  const refreshed = []
  const harness = createHookHarness(DocumentDetailView, {
    document,
    loading: false,
    pageOffset: 0,
    onPageOffsetChange: () => {},
    selectedPageNumber: null,
    onSelectedPageChange: () => {},
    onRefresh: async () => { refreshed.push(true) },
    enrichmentJobs: [],
    onCancelJob: () => {},
    onEnrichPages: async () => null,
    onLoadPageImage: async () => {
      throw new Error('page image loader must not run in this harness')
    },
    canWrite: true,
    canManageExportPolicy: false,
    onExportPolicySaved: () => {},
  })

  const fieldControl = (label) => {
    const field = findElement(harness.tree, (element) => element.props?.label === label)
    assert.ok(field, `${label} field should render`)
    const control = findElement(field.props.children, (element) => typeof element.props?.onChange === 'function')
    assert.ok(control, `${label} control should render`)
    return control
  }
  assert.equal(
    findElement(harness.tree, (element) => element.props?.label === '分块策略').props.value,
    SELECTED_CHUNK_STRATEGY,
  )
  const previewButton = () => findElement(harness.tree, (element) => element.props?.children === '预览分块')
  const applyButton = () => findElement(harness.tree, (element) => element.props?.children === '应用配置')

  fieldControl('最小字符数').props.onChange({ target: { value: '120' } })
  previewButton().props.onClick()
  await flushPromises()
  assert.equal(calls.at(-1).kind, 'preview')
  assert.equal(calls.at(-1).profile.chunk_min_characters, 120)

  // A late response for the previous profile must not become adoptable.
  fieldControl('最小字符数').props.onChange({ target: { value: '140' } })
  pending.at(-1).resolve({
    chunking_strategy_version: SELECTED_CHUNK_STRATEGY,
    chunk_min_characters: 120,
    chunk_max_characters: 1000,
    chunk_overlap_characters: 50,
    source_blocks_sha256: 'c'.repeat(64),
    preview_sha256: 'd'.repeat(64),
    chunks: [],
  })
  await flushPromises()
  assert.equal(applyButton().props.disabled, true)
  assert.match(textOf(harness.tree), /分块来源 已保存分块/)
  assert.doesNotMatch(textOf(harness.tree), /临时预览（未应用）/)

  // The current response is adoptable and apply sends exactly that payload.
  previewButton().props.onClick()
  await flushPromises()
  assert.equal(calls.at(-1).profile.chunk_min_characters, 140)
  pending.at(-1).resolve({
    chunking_strategy_version: SELECTED_CHUNK_STRATEGY,
    chunk_min_characters: 140,
    chunk_max_characters: 1000,
    chunk_overlap_characters: 50,
    source_blocks_sha256: 'e'.repeat(64),
    preview_sha256: 'f'.repeat(64),
    chunks: [],
  })
  await flushPromises()
  assert.equal(applyButton().props.disabled, false)
  applyButton().props.onClick()
  await flushPromises()
  const applied = calls.at(-1)
  assert.equal(applied.kind, 'apply')
  assert.equal(applied.payload.chunk_min_characters, 140)
  assert.equal(applied.payload.chunk_max_characters, 1000)
  assert.equal(applied.payload.chunk_overlap_characters, 50)
  assert.equal(applied.payload.source_blocks_sha256, 'e'.repeat(64))
  assert.equal(applied.payload.preview_sha256, 'f'.repeat(64))
  assert.equal(refreshed.length, 1)
  harness.unmount()
})
