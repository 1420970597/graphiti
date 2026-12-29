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
let preloadWorkspacePage
let authApi
let accountApi
let datasetsApi
let documentsApi
let generationApi
let generationTemplatesApi
let graphApi
let jobsApi
let samplesApi
let scenariosApi
let systemSettingsApi
let usersApi

const DEFAULT_CHUNK_STRATEGY = 'recursive-boundaries-v3'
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
    preloadWorkspacePage,
  } = await vite.ssrLoadModule('/src/main.jsx'))
  ;({ GraphEvidenceExcerpt } = await vite.ssrLoadModule('/src/GraphEvidenceSource.jsx'))
  ;({ GraphResolutionDetails } = await vite.ssrLoadModule('/src/GraphResolutionDetails.jsx'))
  ;({
    authApi,
    accountApi,
    datasetsApi,
    documentsApi,
    generationApi,
    generationTemplatesApi,
    graphApi,
    jobsApi,
    samplesApi,
    scenariosApi,
    systemSettingsApi,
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

async function renderApp(t, { roles = ['system_admin'], identity = {} } = {}) {
  installSyntheticFormData(t)
  const verifiedIdentity = {
    subject: 'synthetic-user',
    user_id: 'user-1',
    username: 'synthetic-user',
    roles,
    corpus_ids: null,
    graph_scopes: null,
    ...identity,
  }
  authApi.me = async () => verifiedIdentity
  authApi.login = async () => verifiedIdentity
  authApi.logout = async () => {}
  documentsApi.formats = async () => ({
    max_file_bytes: 1024 * 1024,
    extensions: ['.md'],
  })
  const harness = createHookHarness(AppContent, { sessionEpoch: { current: 0 } }, { runEffects: false })
  harness.flushEffects()
  await flushPromises()
  assert.equal(formWithField(harness.tree, 'username'), null, 'login form stays closed for a verified session')
  return harness
}

const LAZY_PAGE_ROUTES = new Map([
  ['场景库', 'scenarios'],
  ['文档与图谱', 'documents'],
  ['数据生成', 'generation'],
  ['审核与评分', 'review'],
  ['数据集导出', 'exports'],
])

async function navigate(harness, label) {
  const link = findElement(harness.tree, (element) => (
    element.props?.['aria-label'] === label && typeof element.props?.onClick === 'function'
  ))
  assert.ok(link, `navigation link ${label} should render`)
  // AppContent renders a lazy page synchronously once its module is cached.
  // Warm that cache first so the harness can inspect the page in the same tick.
  const lazyRoute = LAZY_PAGE_ROUTES.get(label)
  if (lazyRoute) await preloadWorkspacePage(lazyRoute)
  link.props.onClick({ preventDefault() {} })
}

function graphSearchResult({
  scope = 'scope-a',
  query = 'alpha',
  relation = {},
  relations,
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
    relations: relations ?? [{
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

function syntheticRelations(count) {
  return Array.from({ length: count }, (_, index) => ({
    uuid: `relation-${index + 1}`,
    name: 'SYNTHETIC_LINK',
    fact: `Synthetic fact ${index + 1}.`,
    source_name: 'Synthetic Facility',
    target_name: 'Synthetic Team',
    source_node_uuid: 'entity-1',
    target_node_uuid: 'entity-2',
    evidence: [],
    evidence_review: { status: 'supported', history: [] },
    retrieval_rank: index + 1,
    rrf_score: 0.5,
  }))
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

test('a lazy page shows its loading state first and renders after the route module resolves', async (t) => {
  const harness = await renderApp(t)
  // Settle the workspace-entry effects before navigating so the route sync
  // effect does not reset the page back to the initial hash.
  harness.flushEffects()
  const link = findElement(harness.tree, (element) => (
    element.props?.['aria-label'] === '数据生成' && typeof element.props?.onClick === 'function'
  ))
  assert.ok(link, 'generation navigation link should render')
  link.props.onClick({ preventDefault() {} })

  const host = findElement(harness.tree, (element) => typeof element.props?.renderPage === 'function')
  const refreshButton = () => findInPage(harness, (element) => element.props?.children === '刷新任务')
  assert.match(textOf(host.props.renderPage()), /正在加载数据生成/)

  harness.flushEffects()
  // The effect starts the same cached import the preload seam exposes; await it
  // so the test does not depend on how many event-loop turns Vite needs.
  await preloadWorkspacePage('generation')
  await flushPromises()
  assert.ok(refreshButton(), textOf(currentPage(harness)).slice(0, 300))
})

test('registration dialog resets to the default strategy on reopen and submits the selected value', async (t) => {
  const harness = await renderApp(t)
  await navigate(harness, '文档与图谱')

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
  await navigate(harness, '文档与图谱')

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

test('graph search applies exact filters, keeps the submitted snapshot across refresh, clears on scope change, and drops a stale filtered response', async (t) => {
  const harness = await renderApp(t)
  await navigate(harness, '文档与图谱')
  const scopeInput = () => findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
  const queryInput = () => findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
  const entityFilter = () => findInPage(harness, (element) => element.props?.placeholder === '选择或输入可见实体 UUID')
  const relationFilter = () => findInPage(harness, (element) => element.props?.placeholder === '选择或输入可见关系类型')
  const searchForm = () => findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  ))

  scopeInput().props.onChange({ target: { value: 'scope-a' } })
  queryInput().props.onChange({ target: { value: 'alpha' } })
  const calls = []
  graphApi.search = async (scope, query, limit, filters) => {
    calls.push({ scope, query, limit, filters })
    return graphSearchResult({
      scope,
      query,
      entities: [
        { uuid: 'entity-1', name: 'Alpha One', summary: '', labels: [] },
        { uuid: 'entity-2', name: 'Beta Two', summary: '', labels: [] },
      ],
    })
  }
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.deepEqual(calls[0], {
    scope: 'scope-a',
    query: 'alpha',
    limit: 10,
    filters: { entity_uuid: '', relation_type: '' },
  })
  assert.ok(findInPage(harness, (element) => element.type === 'option' && element.props?.value === 'entity-1'))
  assert.ok(findInPage(harness, (element) => element.type === 'option' && element.props?.value === 'SYNTHETIC_LINK'))

  entityFilter().props.onChange({ target: { value: 'entity-1' } })
  relationFilter().props.onChange({ target: { value: 'SYNTHETIC_LINK' } })
  const first = deferred()
  graphApi.search = (scope, query, limit, filters) => {
    calls.push({ scope, query, limit, filters })
    return first.promise
  }
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.deepEqual(calls[1].filters, { entity_uuid: 'entity-1', relation_type: 'SYNTHETIC_LINK' })

  entityFilter().props.onChange({ target: { value: 'entity-2' } })
  graphApi.search = async (scope, query, limit, filters) => {
    calls.push({ scope, query, limit, filters })
    return graphSearchResult({
      scope,
      query,
      relation: { uuid: 'relation-2', fact: 'Second filtered fact.' },
    })
  }
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.deepEqual(calls[2].filters, { entity_uuid: 'entity-2', relation_type: 'SYNTHETIC_LINK' })

  first.resolve(graphSearchResult({
    scope: 'scope-a',
    query: 'alpha',
    relation: { uuid: 'relation-1', fact: 'Stale filtered fact.' },
  }))
  await flushPromises()
  assert.match(textOf(currentPage(harness)), /Second filtered fact/)
  assert.doesNotMatch(textOf(currentPage(harness)), /Stale filtered fact/)
  const appliedFilters = findInPage(harness, (element) => (
    String(element.props?.className ?? '').includes('graph-applied-filters')
  ))
  assert.ok(appliedFilters)
  assert.deepEqual(
    findAllElements(appliedFilters.props.children, (element) => element.props?.text !== undefined)
      .map((element) => element.props.text),
    ['实体 entity-2', '关系类型 SYNTHETIC_LINK'],
  )

  findInPage(harness, (element) => element.props?.['aria-label'] === '清除实体筛选').props.onClick()
  assert.equal(entityFilter().props.value, '')
  assert.equal(relationFilter().props.value, 'SYNTHETIC_LINK')

  const correction = findInPage(harness, (element) => element.type?.name === 'GraphEndpointCorrection')
  assert.ok(correction)
  correction.props.onRefreshRequested()
  await flushPromises()
  assert.deepEqual(calls[3].filters, { entity_uuid: 'entity-2', relation_type: 'SYNTHETIC_LINK' })
  assert.equal(entityFilter().props.value, 'entity-2')

  scopeInput().props.onChange({ target: { value: 'scope-b' } })
  assert.equal(entityFilter().props.value, '')
  assert.equal(relationFilter().props.value, '')
  harness.unmount()
})

test('graph search forwards the selected page size, keeps the snapshot on rerun, and reports truncation', async (t) => {
  const harness = await renderApp(t)
  await navigate(harness, '文档与图谱')
  const scopeInput = () => findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
  const queryInput = () => findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
  const searchForm = () => findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  ))
  const limitField = () => findInPage(harness, (element) => (
    element.type === DropdownField && element.props?.label === '每页条数'
  ))
  const truncationNotice = () => findInPage(harness, (element) => (
    element.props?.title === '结果达到本次上限'
  ))

  scopeInput().props.onChange({ target: { value: 'scope-a' } })
  queryInput().props.onChange({ target: { value: 'alpha' } })
  const calls = []
  graphApi.search = async (scope, query, limit, filters) => {
    calls.push({ scope, query, limit, filters })
    return graphSearchResult({
      scope,
      query,
      relations: syntheticRelations(query === 'beta' ? 1 : limit),
    })
  }

  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.equal(calls[0].limit, 10)
  assert.ok(truncationNotice(), 'a full page is reported as possibly truncated')
  assert.match(truncationNotice().props.description, /本次最多返回 10 条关系/)
  assert.match(truncationNotice().props.description, /可调大每页条数（最多 25）/)

  // Changing the page size re-runs the visible query with the same scope and filters.
  limitField().props.onValueChange('25')
  await flushPromises()
  assert.deepEqual(calls[1], {
    scope: 'scope-a',
    query: 'alpha',
    limit: 25,
    filters: { entity_uuid: '', relation_type: '' },
  })
  assert.match(truncationNotice().props.description, /本次最多返回 25 条关系/)

  // A short page is not reported as truncated.
  queryInput().props.onChange({ target: { value: 'beta' } })
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.equal(calls[2].limit, 25, 'the chosen page size persists across searches')
  assert.equal(truncationNotice(), null)
  harness.unmount()
})

test('a failed same-scope graph search clears stale filter choices but keeps the input draft', async (t) => {
  const harness = await renderApp(t)
  await navigate(harness, '文档与图谱')
  const scopeInput = () => findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
  const queryInput = () => findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
  const entityFilter = () => findInPage(harness, (element) => element.props?.placeholder === '选择或输入可见实体 UUID')
  const searchForm = () => findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  ))
  const catalogOption = (value) => findInPage(harness, (element) => (
    element.type === 'option' && element.props?.value === value
  ))

  scopeInput().props.onChange({ target: { value: 'scope-a' } })
  queryInput().props.onChange({ target: { value: 'alpha' } })
  graphApi.search = async (scope, query) => graphSearchResult({
    scope,
    query,
    entities: [{ uuid: 'entity-1', name: 'Alpha One', summary: '', labels: [] }],
  })
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.ok(catalogOption('entity-1'))
  assert.ok(catalogOption('SYNTHETIC_LINK'))

  entityFilter().props.onChange({ target: { value: 'entity-1' } })
  graphApi.search = async () => { throw new Error('graph search failed') }
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()

  assert.ok(findInPage(harness, (element) => element.props?.title === '图谱检索失败'))
  assert.equal(catalogOption('entity-1'), null)
  assert.equal(catalogOption('SYNTHETIC_LINK'), null)
  assert.equal(entityFilter().props.value, 'entity-1')
  harness.unmount()
})

test('graph search validates input and reports empty relations, candidate limits, and unverified sources', async (t) => {
  const harness = await renderApp(t)
  await navigate(harness, '文档与图谱')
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
  await navigate(harness, '文档与图谱')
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
    jobsApi, generationApi, generationTemplatesApi, systemSettingsApi,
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

  await navigate(harness, '审核与评分')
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

  await navigate(harness, '审核与评分')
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

test('review question queue filters, edits, locks, and keeps revision and review history visible', async (t) => {
  const harness = await renderApp(t, { roles: ['reviewer'] })
  await settleReviewWorkspace(t, harness)
  const originalSetTimeout = window.setTimeout
  let loadPage
  window.setTimeout = (callback) => { loadPage = callback; return 1 }
  t.after(() => { window.setTimeout = originalSetTimeout })
  let currentSample = reviewSampleDetail()
  currentSample.metadata.question_review = {
    version: 'question-review.v1',
    original_question: 'Original generated question?',
    original_question_sha256: 'a'.repeat(64),
    locked: false,
    revisions: [{
      revision: 1,
      previous_question: 'Original generated question?',
      question: 'Synthetic review question?',
      actor: 'reviewer-old',
      edited_at: '2026-12-29T07:00:00+00:00',
      reason: '初始澄清',
    }],
    review_history: [{
      status: 'needs_review',
      actor: 'reviewer-old',
      reviewed_at: '2026-12-29T07:05:00+00:00',
      reason: '待复核',
    }],
  }
  const pageCalls = []
  const editCalls = []
  const lockCalls = []
  samplesApi.page = async (options) => {
    pageCalls.push(options)
    return { items: [currentSample], total: 1, next_offset: null }
  }
  samplesApi.get = async () => currentSample
  samplesApi.updateQuestion = async (sampleId, values) => {
    editCalls.push({ sampleId, values })
    const review = currentSample.metadata.question_review
    currentSample = {
      ...currentSample,
      question: values.question,
      status: 'needs_review',
      metadata: {
        ...currentSample.metadata,
        question_review: {
          ...review,
          revisions: [
            ...review.revisions,
            {
              revision: review.revisions.length + 1,
              previous_question: currentSample.question,
              question: values.question,
              actor: 'reviewer-1',
              edited_at: '2026-12-29T08:00:00+00:00',
              reason: values.reason || '',
            },
          ],
        },
      },
    }
    return currentSample
  }
  samplesApi.setQuestionLock = async (sampleId, values) => {
    lockCalls.push({ sampleId, values })
    currentSample = {
      ...currentSample,
      metadata: {
        ...currentSample.metadata,
        question_review: {
          ...currentSample.metadata.question_review,
          locked: values.locked,
          locked_by: values.locked ? 'reviewer-1' : null,
          locked_at: values.locked ? '2026-12-29T09:00:00+00:00' : null,
        },
      },
    }
    return currentSample
  }

  await navigate(harness, '审核与评分')
  harness.flushEffects()
  assert.equal(typeof loadPage, 'function')
  loadPage()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()

  const queueItem = findInPage(harness, (element) => (
    String(element.props?.className ?? '').split(/\s+/).includes('review-queue-item')
  ))
  assert.match(textOf(queueItem), /问题已修订/)
  let pageText = textOf(currentPage(harness))
  assert.match(pageText, /原始生成问题/)
  assert.match(pageText, /问题修订记录（1）/)
  assert.match(pageText, /审核记录（1）/)
  assert.match(pageText, /修改前：Original generated question\?/)

  findInPage(harness, (element) => (
    element.type === DropdownField && element.props?.label === '问题锁定'
  )).props.onValueChange('locked')
  harness.flushEffects()
  loadPage()
  await flushPromises()
  assert.deepEqual(pageCalls.at(-1), {
    status: '',
    search: '',
    limit: DEFAULT_PAGE_SIZE,
    offset: 0,
    questionLocked: true,
  })
  findInPage(harness, (element) => (
    element.type === DropdownField && element.props?.label === '问题锁定'
  )).props.onValueChange('unlocked')
  harness.flushEffects()
  loadPage()
  await flushPromises()
  assert.deepEqual(pageCalls.at(-1), {
    status: '',
    search: '',
    limit: DEFAULT_PAGE_SIZE,
    offset: 0,
    questionLocked: false,
  })

  findInPage(harness, (element) => element.props?.['aria-label'] === '编辑问题')
    .props.onChange({ target: { value: 'Revised synthetic question?' } })
  findInPage(harness, (element) => element.props?.['aria-label'] === '问题修订或锁定说明')
    .props.onChange({ target: { value: '澄清范围' } })
  const saveButton = findInPage(harness, (element) => element.props?.children === '保存问题修订')
  assert.equal(saveButton.props.disabled, false)
  await saveButton.props.onClick()
  await flushPromises()
  assert.deepEqual(editCalls, [{
    sampleId: 'sample-valid',
    values: { question: 'Revised synthetic question?', reason: '澄清范围' },
  }])
  const editNotice = findInPage(harness, (element) => (
    element.props?.title === '问题操作已完成'
    && element.props?.description === '问题修订已保存，样本已重置为待审核。'
  ))
  assert.ok(editNotice)
  assert.equal(
    findInPage(harness, (element) => element.props?.['aria-label'] === '编辑问题').props.value,
    'Revised synthetic question?',
  )
  assert.match(textOf(currentPage(harness)), /问题修订记录（2）/)

  const lockButton = findInPage(harness, (element) => element.props?.children === '锁定问题')
  await lockButton.props.onClick()
  await flushPromises()
  assert.deepEqual(lockCalls[0], {
    sampleId: 'sample-valid',
    values: { locked: true },
  })
  assert.ok(findInPage(harness, (element) => (
    element.props?.title === '问题操作已完成'
    && element.props?.description === '问题已锁定。'
  )))
  assert.equal(
    findInPage(harness, (element) => element.props?.['aria-label'] === '编辑问题').props.disabled,
    true,
  )
  const unlockButton = findInPage(harness, (element) => element.props?.children === '取消锁定')
  await unlockButton.props.onClick()
  await flushPromises()
  assert.deepEqual(lockCalls[1], {
    sampleId: 'sample-valid',
    values: { locked: false },
  })
  assert.equal(
    findInPage(harness, (element) => element.props?.['aria-label'] === '编辑问题').props.disabled,
    false,
  )

  samplesApi.updateQuestion = async () => { throw new Error('问题已被其他审核者修改') }
  findInPage(harness, (element) => element.props?.['aria-label'] === '编辑问题')
    .props.onChange({ target: { value: 'Another synthetic question?' } })
  await findInPage(harness, (element) => element.props?.children === '保存问题修订').props.onClick()
  await flushPromises()
  const errorCallout = findInPage(harness, (element) => (
    element.props?.title === '问题操作未完成'
  ))
  assert.ok(errorCallout)
  assert.match(errorCallout.props.description, /其他审核者修改/)
  assert.equal(
    findInPage(harness, (element) => element.props?.['aria-label'] === '编辑问题').props.value,
    'Another synthetic question?',
  )
  harness.unmount()
})

test('review question controls stay read-only without sample review permission', async (t) => {
  const harness = await renderApp(t, { roles: ['data_preparer'] })
  await settleReviewWorkspace(t, harness)
  const originalSetTimeout = window.setTimeout
  let loadPage
  window.setTimeout = (callback) => { loadPage = callback; return 1 }
  t.after(() => { window.setTimeout = originalSetTimeout })
  const sample = reviewSampleDetail()
  samplesApi.page = async () => ({ items: [sample], total: 1, next_offset: null })
  samplesApi.get = async () => sample

  await navigate(harness, '审核与评分')
  harness.flushEffects()
  loadPage()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()

  assert.equal(
    findInPage(harness, (element) => element.props?.['aria-label'] === '编辑问题'),
    null,
  )
  assert.equal(
    findInPage(harness, (element) => element.props?.children === '保存问题修订'),
    null,
  )
  assert.equal(
    findInPage(harness, (element) => element.props?.children === '锁定问题'),
    null,
  )
  const pageText = textOf(currentPage(harness))
  assert.match(pageText, /当前账号仅可查看问题与证据，不能编辑、锁定或审核。/)
  assert.match(pageText, /来源证据/)
  assert.ok(findInPage(harness, (element) => (
    element.type === DropdownField && element.props?.label === '问题锁定'
  )))
  harness.unmount()
})

test('review question details preserve accept/reject actions and evidence visibility', async (t) => {
  const harness = await renderApp(t, { roles: ['reviewer'] })
  await settleReviewWorkspace(t, harness)
  const originalSetTimeout = window.setTimeout
  let loadPage
  window.setTimeout = (callback) => { loadPage = callback; return 1 }
  t.after(() => { window.setTimeout = originalSetTimeout })
  let currentSample = {
    ...reviewSampleDetail(),
    metadata: {
      ...reviewSampleDetail().metadata,
      question_review: {
        version: 'question-review.v1',
        original_question: 'Synthetic review question?',
        locked: false,
        revisions: [],
        review_history: [],
      },
    },
  }
  samplesApi.page = async () => ({ items: [currentSample], total: 1, next_offset: null })
  samplesApi.get = async () => currentSample
  const reviewCalls = []
  samplesApi.review = async (sampleId, values) => {
    reviewCalls.push({ sampleId, values })
    currentSample = {
      ...currentSample,
      status: values.status,
      review_reason: values.status === 'rejected' ? values.reason : currentSample.review_reason,
    }
    return currentSample
  }

  await navigate(harness, '审核与评分')
  harness.flushEffects()
  loadPage()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()

  const pageText = textOf(currentPage(harness))
  assert.match(pageText, /来源证据/)
  assert.match(pageText, /GRAPH EDGE EXCERPT/)
  findInPage(harness, (element) => (
    typeof element.props?.onChange === 'function'
    && typeof element.props?.placeholder === 'string'
    && element.props.placeholder.includes('拒绝或设置 DPO 偏好对时保存')
  )).props.onChange({ target: { value: '证据不足' } })
  await findInPage(harness, (element) => element.props?.children === '拒绝样本').props.onClick()
  await flushPromises()
  assert.deepEqual(reviewCalls[0], {
    sampleId: 'sample-valid',
    values: { status: 'rejected', reason: '证据不足' },
  })
  assert.match(textOf(currentPage(harness)), /拒绝原因：证据不足/)

  await findInPage(harness, (element) => element.props?.children === '批准样本').props.onClick()
  await flushPromises()
  assert.deepEqual(reviewCalls[1], {
    sampleId: 'sample-valid',
    values: { status: 'approved' },
  })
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
  for (const api of [scenariosApi, generationTemplatesApi, documentsApi, samplesApi, usersApi, datasetsApi, graphApi, accountApi]) {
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
  await navigate(harness, '数据生成')
  assert.match(textOf(currentPage(harness)), /最近生成结果/)
  assert.match(textOf(currentPage(harness)), /任务 task-1/)
  harness.unmount()
})

async function stubGenerationPageApis() {
  for (const api of [scenariosApi, generationTemplatesApi, documentsApi, samplesApi, usersApi, datasetsApi, graphApi, accountApi]) {
    for (const key of Object.keys(api)) {
      if (typeof api[key] === 'function') api[key] = async () => ({ items: [] })
    }
  }
  generationApi.getTask = async () => ({ scenario_id: 'scenario-1', scenario_snapshot_version: 1 })
  scenariosApi.getSnapshot = async () => ({ has_instantiation: false })
}

// The page harness walks the element tree without executing function
// components, so locate the wired inventory host in AppContent's tree and
// render it with the exact props the results panel passes.
function coverageInventoryMarkup(harness) {
  const host = findInPage(harness, (element) => (
    typeof element.type === 'function' && element.type.name === 'GenerationCoverageInventories'
  ))
  assert.ok(host, 'AppContent wires the coverage inventories into the restored result panel')
  assert.ok(host.props.result && typeof host.props.result === 'object')
  return {
    result: host.props.result,
    markup: renderToStaticMarkup(React.createElement(host.type, host.props)),
  }
}

test('restored generation results render the relation and source coverage inventories', async (t) => {
  const harness = await renderApp(t)
  jobsApi.list = async () => [{
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    status: 'succeeded',
    result: {
      task_id: 'task-1',
      sample_ids: ['sample-1'],
      relation_type_coverage: [
        {
          relation_type: 'relates_to',
          candidate_unit_ids: ['graph_edge:1'],
          covered_unit_ids: ['graph_edge:1'],
          uncovered_unit_ids: [],
          candidate_unit_count: 2,
          covered_unit_count: 1,
          uncovered_unit_count: 1,
        },
        {
          candidate_unit_ids: ['graph_edge:2'],
          candidate_unit_count: 1,
          covered_unit_count: 0,
          uncovered_unit_count: 1,
        },
        {
          relation_type: ' RELATES_TO ',
          candidate_unit_count: 1,
          covered_unit_count: 1,
          uncovered_unit_count: 0,
        },
      ],
      source_coverage: [
        {
          document_id: 'document-1',
          candidate_unit_ids: ['graph_edge:1', 'graph_edge:2'],
          covered_unit_ids: ['graph_edge:1'],
          uncovered_unit_ids: ['graph_edge:2'],
          candidate_unit_count: 2,
          covered_unit_count: 1,
          uncovered_unit_count: 1,
        },
      ],
    },
    updated_at: '2026-01-02T03:04:05.000000Z',
  }]
  await stubGenerationPageApis()
  harness.flushEffects()
  await flushPromises()
  await flushPromises()

  await navigate(harness, '数据生成')
  const { result: wiredResult, markup } = coverageInventoryMarkup(harness)
  assert.equal(wiredResult.task_id, 'task-1')
  assert.equal(wiredResult.relation_type_coverage?.length, 3, 'server inventories reach the wired result')
  assert.equal(wiredResult.source_coverage?.length, 1)

  assert.match(markup, /关系类型覆盖清单/)
  assert.match(markup, /relates_to/)
  assert.match(markup, /候选单元 2/)
  assert.match(markup, /已覆盖 1/)
  assert.match(markup, /未覆盖 1/)
  assert.match(markup, /非穷尽/)
  const relationSection = markup.slice(markup.indexOf('关系类型覆盖清单'), markup.indexOf('来源覆盖清单'))
  const relationRows = relationSection.split('<li>').slice(1)
  assert.equal(relationRows.length, 3, 'entries without identity stay visible without a label')
  const identityMissingRow = relationRows[1].slice(0, relationRows[1].indexOf('</li>'))
  assert.match(identityMissingRow, /不可用/)
  assert.doesNotMatch(identityMissingRow, /关系|来源|未知/)
  assert.match(relationRows[2], /<code> RELATES_TO <\/code>/, 'nonblank identities stay exact')

  const sourceSection = markup.slice(markup.indexOf('来源覆盖清单'))
  assert.match(sourceSection, /document-1/)
  assert.match(sourceSection, /候选单元 2/)
  assert.match(sourceSection, /非穷尽/)
  assert.equal((sourceSection.match(/<li>/g) ?? []).length, 1)
  harness.unmount()
})

test('malformed restored coverage inventories render invalid-data feedback', async (t) => {
  const harness = await renderApp(t)
  jobsApi.list = async () => [{
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    status: 'succeeded',
    result: {
      task_id: 'task-1',
      sample_ids: ['sample-1'],
      relation_type_coverage: [null],
      source_coverage: null,
    },
    updated_at: '2026-01-02T03:04:05.000000Z',
  }]
  await stubGenerationPageApis()
  harness.flushEffects()
  await flushPromises()
  await flushPromises()

  await navigate(harness, '数据生成')
  const { markup } = coverageInventoryMarkup(harness)
  assert.equal((markup.match(/覆盖清单数据格式无效，无法展示。/g) ?? []).length, 2)
  assert.doesNotMatch(markup, /旧结果未记录该清单|服务端未返回可归属的候选单元/)
  harness.unmount()
})

test('legacy restored results without inventory fields never render as zero coverage', async (t) => {
  const harness = await renderApp(t)
  jobsApi.list = async () => [{
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    status: 'succeeded',
    result: { task_id: 'task-1', sample_ids: ['sample-1'] },
    updated_at: '2026-01-02T03:04:05.000000Z',
  }]
  await stubGenerationPageApis()
  harness.flushEffects()
  await flushPromises()
  await flushPromises()

  await navigate(harness, '数据生成')
  const { result: wiredResult, markup } = coverageInventoryMarkup(harness)
  assert.equal(wiredResult.task_id, 'task-1')
  assert.equal(wiredResult.relation_type_coverage, undefined, 'legacy results keep missing fields missing')
  assert.equal(wiredResult.source_coverage, undefined)
  assert.equal((markup.match(/<li>/g) ?? []).length, 0, 'legacy results must not fabricate inventory rows')
  assert.equal((markup.match(/旧结果未记录该清单，不能视为零覆盖。/g) ?? []).length, 2)
  for (const countText of ['候选单元 0', '已覆盖 0', '未覆盖 0']) {
    assert.doesNotMatch(markup, new RegExp(countText))
  }
  assert.match(markup, /非穷尽/)
  harness.unmount()
})

test('generation page wires published template selection and the management library', async (t) => {
  const harness = await renderApp(t)
  await stubGenerationPageApis()
  scenariosApi.list = async () => ({
    items: [publishedScenarioFixture()],
    total: 1,
  })
  const thinkTemplate = {
    template_id: 'think-1',
    version: 2,
    template_kind: 'think',
    name: 'Think evidence steps',
    description: 'Synthetic think template',
    content: 'Inspect evidence and list limits.',
    reviewer: 'assigned-reviewer',
    reviewed_by: 'api-reviewer',
    status: 'published',
    enabled: true,
    updated_at: '2026-01-02T03:04:05Z',
  }
  const answerTemplate = {
    template_id: 'answer-1',
    version: 3,
    template_kind: 'answer',
    name: 'Official answer style',
    description: 'Synthetic answer template',
    content: 'Answer in a structured official style.',
    reviewer: 'assigned-reviewer',
    reviewed_by: 'api-reviewer',
    status: 'published',
    enabled: true,
    updated_at: '2026-01-02T03:04:05Z',
  }
  generationTemplatesApi.list = async () => ({
    items: [thinkTemplate, answerTemplate],
    total: 2,
  })
  harness.flushEffects()
  await flushPromises()
  await flushPromises()
  await navigate(harness, '数据生成')
  harness.flushEffects()
  await flushPromises()
  await flushPromises()

  const thinkDropdown = findInPage(harness, (element) => (
    element.type === DropdownField
    && element.props?.label === '已发布 think 步骤模板（可选）'
  ))
  assert.ok(thinkDropdown)
  assert.equal(thinkDropdown.props.options.length, 2)
  thinkDropdown.props.onValueChange('think-1:2')
  harness.flushEffects()
  const answerDropdown = findInPage(harness, (element) => (
    element.type === DropdownField
    && element.props?.label === '已发布公文答案模板（可选）'
  ))
  assert.ok(answerDropdown)
  answerDropdown.props.onValueChange('answer-1:3')
  harness.flushEffects()
  assert.match(textOf(currentPage(harness)), /Think evidence steps v2/)
  assert.match(textOf(currentPage(harness)), /Official answer style v3/)

  const library = findInPage(harness, (element) => (
    typeof element.type === 'function' && element.type.name === 'GenerationTemplateLibrary'
  ))
  assert.ok(library)
  assert.equal(library.props.items.length, 2)
  assert.equal(library.props.registryState.loading, false)
  assert.equal(typeof library.props.onOpenCreate, 'function')
  assert.equal(typeof library.props.onSubmitForReview, 'function')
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
  for (const api of [scenariosApi, generationTemplatesApi, samplesApi, usersApi, datasetsApi, graphApi, accountApi]) {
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
  await navigate(harness, '文档与图谱')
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
  await navigate(harness, '数据集导出')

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

test('trainer-only export is opt-in and only offered for LLaMA-Factory formats', async (t) => {
  const harness = await renderApp(t)
  await navigate(harness, '数据集导出')

  const formatField = () => findInPage(harness, (element) => element.props?.label === '数据格式')
  const trainerOnly = () => findInPage(harness, (element) => (
    element.type === 'input' && element.props?.['aria-label'] === '仅训练列副本'
  ))
  assert.equal(trainerOnly(), null, 'Alpaca is the default and has no trainer-only option')

  formatField().props.onValueChange('llamafactory_sft')
  assert.equal(trainerOnly().props.checked, false, 'the canonical package stays the default')

  const previewCalls = []
  datasetsApi.preview = async (request) => {
    previewCalls.push(request)
    return {
      matching_approved_sample_count: 1,
      eligible_sample_count: 1,
      invalid_sample_count: 0,
      schema_version: 'llamafactory.sft.zip.v2',
      trainer_only: request.trainer_only === true,
      warnings: [],
      sample_issues: [],
      sample_issues_truncated: false,
    }
  }
  trainerOnly().props.onChange({ target: { checked: true } })
  assert.equal(trainerOnly().props.checked, true)
  findInPage(harness, (element) => element.props?.children === '运行预检').props.onClick()
  await flushPromises()
  assert.equal(previewCalls.length, 1)
  assert.equal(previewCalls[0].trainer_only, true)

  formatField().props.onValueChange('llamafactory_dpo')
  assert.equal(trainerOnly().props.checked, true, 'the opt-in stays visible for the other ZIP format')
  formatField().props.onValueChange('dpo')
  assert.equal(trainerOnly(), null)
  harness.unmount()
})

test('export page scopes samples by every source corpus and shows the server preflight count', async (t) => {
  const harness = await renderApp(t)
  const evidence = (documentId, kind = 'episode') => ({ kind, document_id: documentId })
  const sample = (sampleId, overrides = {}) => ({
    sample_id: sampleId, task_id: 'task-1', scenario_id: 'scenario-1',
    scenario_version: '1', status: 'approved', coverage_units: [],
    evidence: [evidence('document-a')],
    ...overrides,
  })
  const samples = [
    sample('sample-plain'),
    sample('sample-mixed', {
      evidence: [evidence('document-a'), evidence('document-b', 'graph_edge')],
    }),
    sample('sample-pinned', { metadata: { correction_document_ids: ['document-c'] } }),
    sample('sample-correction-only', {
      evidence: [{ kind: 'scenario_field', field_path: 'situation' }],
      metadata: { correction_document_ids: ['document-c'] },
    }),
    sample('sample-scenario-only', {
      evidence: [{ kind: 'scenario_field', field_path: 'situation' }],
    }),
    sample('sample-unknown', { evidence: [evidence('document-missing')] }),
  ]
  samplesApi.list = async () => samples
  documentsApi.list = async () => [
    { document_id: 'document-a', corpus_id: 'corpus-a', group_id: 'scope-a' },
    { document_id: 'document-b', corpus_id: 'corpus-b', group_id: 'scope-a' },
    { document_id: 'document-c', corpus_id: 'corpus-c', group_id: 'scope-a' },
  ]
  datasetsApi.listExports = async () => []
  jobsApi.list = async () => []
  let previewCalls = 0
  datasetsApi.preview = async () => {
    previewCalls += 1
    return {
      matching_approved_sample_count: 0,
      eligible_sample_count: 0,
      invalid_sample_count: 0,
      schema_version: 'synthetic-v1',
      warnings: [],
      warning_codes: [],
      sample_issues: [],
      sample_issues_truncated: false,
    }
  }

  harness.flushEffects()
  await flushPromises()
  await navigate(harness, '数据集导出')
  harness.flushEffects()
  await flushPromises()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()

  const summary = () => textOf(findInPage(harness, (element) => (
    element.props?.className === 'export-summary'
  )))
  const countBadge = () => findInPage(harness, (element) => (
    typeof element.props?.text === 'string' && element.props.text.includes('条已批准')
  ))
  const corpusField = () => findInPage(harness, (element) => (
    element.props?.label === '语料库' && typeof element.props?.onValuesChange === 'function'
  ))
  const chooseCorpora = (values) => corpusField().props.onValuesChange(values)

  assert.match(summary(), /^6条本地已批准样本符合当前筛选（估算/)
  assert.match(countBadge().props.text, /6 条已批准（估算）/)
  assert.deepEqual(corpusField().props.options, ['corpus-a', 'corpus-b', 'corpus-c'])

  chooseCorpora(['corpus-a'])
  assert.match(summary(), /^1条本地已批准样本符合当前筛选（估算/)
  chooseCorpora(['corpus-a', 'corpus-b'])
  assert.match(summary(), /^2条本地已批准样本符合当前筛选（估算/)
  chooseCorpora(['corpus-a', 'corpus-b', 'corpus-c'])
  assert.match(summary(), /^4条本地已批准样本符合当前筛选（估算/)
  chooseCorpora(['corpus-c'])
  assert.match(summary(), /^1条本地已批准样本符合当前筛选（估算/)

  findInPage(harness, (element) => element.props?.children === '运行预检').props.onClick()
  await flushPromises()
  assert.equal(previewCalls, 1)
  assert.match(summary(), /^0条样本匹配预检。/)
  assert.equal(countBadge(), null)
  assert.equal(
    findInPage(harness, (element) => element.props?.children === '确认并下载').props.disabled,
    true,
  )
  assert.ok(findInPage(harness, (element) => element.props?.title === '缺少已批准样本'))

  chooseCorpora(['corpus-a'])
  assert.match(summary(), /^1条本地已批准样本符合当前筛选（估算/)
  assert.match(countBadge().props.text, /1 条已批准（估算）/)
  harness.unmount()
})

test('read-only workspaces hide document registration and export controls', async (t) => {
  const harness = await renderApp(t, { roles: ['read_only'] })
  await navigate(harness, '文档与图谱')
  assert.equal(findInPage(harness, (element) => element.props?.children === '登记文档'), null)
  await navigate(harness, '数据集导出')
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

function publishedScenarioFixture(overrides = {}) {
  return {
    template_id: 'library-inventory',
    version: 3,
    name: '馆藏清点',
    description: '合成馆藏清点基线',
    initial_situation: { branch: 'reading-room' },
    forces: [],
    objectives: ['核对在架图书'],
    constraints: [],
    parameters: { staff: 2, shift: 'morning' },
    source_reference: '',
    status: 'published',
    updated_at: '2026-01-02T03:04:05Z',
    ...overrides,
  }
}

function syntheticInstance(overrides = {}) {
  return {
    scenario_id: 'scenario-synthetic-1',
    template_id: 'library-inventory',
    template_version: 3,
    snapshot_version: 1,
    graph_scope: 'library-scope',
    input_parameters: { staff: 3 },
    overrides: { description: '实例化说明' },
    diff: [{
      path: '/description',
      before: '合成馆藏清点基线',
      after: '实例化说明',
      before_present: true,
      after_present: true,
    }],
    snapshot: {
      scenario_id: 'scenario-synthetic-1',
      template_id: 'library-inventory',
      template_version: 3,
      snapshot_version: 1,
      graph_scope: 'library-scope',
      data: {},
      has_instantiation: true,
      created_at: '2026-01-02T03:04:05Z',
    },
    created_at: '2026-01-02T03:04:05Z',
    ...overrides,
  }
}

async function openScenarioLibrary(harness, items = [publishedScenarioFixture()]) {
  await navigate(harness, '场景库')
  scenariosApi.list = async () => ({ items, total: items.length })
  const refresh = findInPage(harness, (element) => element.props?.children === '刷新')
  assert.ok(refresh, 'scenario library refresh action should render')
  refresh.props.onClick()
  await flushPromises()
}

function scenarioRowActions(harness, templateId, version) {
  return findAllInPage(harness, (element) => (
    typeof element.props?.onInstantiate === 'function'
    && element.props?.scenario?.template_id === templateId
    && element.props?.scenario?.version === version
  ))[0] ?? null
}

function openInstantiation(harness, templateId = 'library-inventory', version = 3) {
  const actions = scenarioRowActions(harness, templateId, version)
  assert.ok(actions, 'scenario row actions should render')
  actions.props.onInstantiate(actions.props.scenario)
  return actions
}

function instantiateModal(harness) {
  return findInPage(harness, (element) => (
    typeof element.props?.title === 'string'
    && element.props.title.startsWith('实例化「')
    && element.props?.onClose
  ))
}

function inModal(harness, predicate) {
  const dialog = instantiateModal(harness)
  assert.ok(dialog, 'instantiation dialog should be open')
  return findElement(dialog.props.children, predicate)
}

function instantiationForm(harness) {
  return inModal(harness, (element) => (
    element.type === 'form' && typeof element.props?.onSubmit === 'function'
  ))
}

function instantiationScopeInput(harness) {
  return inModal(harness, (element) => element.props?.name === 'graph_scope')
}

function instantiationFields(harness) {
  return inModal(harness, (element) => (
    typeof element.props?.onFieldChange === 'function'
    && element.props?.template?.template_id === 'library-inventory'
  ))
}

test('scenario library instantiation is role-exact, validates typed fields, and shows the server result', async (t) => {
  const harness = await renderApp(t, {
    roles: ['data_preparer'],
    identity: { graph_scopes: ['library-scope'] },
  })
  await openScenarioLibrary(harness, [
    publishedScenarioFixture(),
    publishedScenarioFixture({ version: 4, status: 'draft', description: '合成草稿' }),
  ])

  const draftActions = scenarioRowActions(harness, 'library-inventory', 4)
  assert.equal(draftActions.props.canInstantiateScenarios, true)
  draftActions.props.onInstantiate(draftActions.props.scenario)
  assert.equal(instantiateModal(harness), null, 'a draft version cannot open the instantiation dialog')

  openInstantiation(harness)
  const dialog = instantiateModal(harness)
  assert.ok(dialog)
  assert.match(dialog.props.title, /馆藏清点/)
  assert.match(dialog.props.description, /不可变版本/)

  instantiationScopeInput(harness).props.onChange({ target: { value: 'library-scope' } })
  instantiationFields(harness).props.onFieldChange('parametersJson', '[]')
  instantiationForm(harness).props.onSubmit({ preventDefault() {} })

  const errorCallout = inModal(harness, (element) => element.props?.title === '实例化未完成')
  assert.ok(errorCallout)
  assert.match(errorCallout.props.description, /JSON 对象/)

  const calls = []
  scenariosApi.instantiate = async (templateId, version, request) => {
    calls.push({ templateId, version, request })
    return syntheticInstance()
  }
  instantiationFields(harness).props.onFieldChange('parametersJson', '{"staff":3}')
  instantiationFields(harness).props.onFieldChange('overridesJson', '{"description":"实例化说明"}')
  instantiationForm(harness).props.onSubmit({ preventDefault() {} })
  await flushPromises()

  assert.deepEqual(calls, [{
    templateId: 'library-inventory',
    version: 3,
    request: {
      template_id: 'library-inventory',
      template_version: 3,
      graph_scope: 'library-scope',
      input_parameters: { staff: 3 },
      overrides: { description: '实例化说明' },
    },
  }])
  const resultText = textOf(instantiateModal(harness))
  assert.match(resultText, /服务端已创建场景快照/)
  assert.match(resultText, /模板 v3 已固定 · 快照 v1/)
  assert.match(resultText, /scenario-synthetic-1/)
  assert.match(resultText, /library-scope/)
  const changeList = inModal(harness, (element) => Array.isArray(element.props?.changes))
  assert.deepEqual(changeList.props.changes, syntheticInstance().diff)

  scenariosApi.instantiate = async () => syntheticInstance({ diff: [] })
  instantiationForm(harness).props.onSubmit({ preventDefault() {} })
  await flushPromises()
  const emptyChangeList = inModal(harness, (element) => Array.isArray(element.props?.changes))
  assert.deepEqual(emptyChangeList.props.changes, [])
  assert.equal(emptyChangeList.props.emptyText, '实例与模板字段一致，无覆盖差异。')

  const close = inModal(harness, (element) => (
    element.props?.children === '关闭' && typeof element.props?.onClick === 'function'
  ))
  close.props.onClick()
  assert.equal(instantiateModal(harness), null, 'the settled dialog can be closed')
  harness.unmount()
})

test('scenario library instantiation rejects an unauthorized graph scope before any request', async (t) => {
  const harness = await renderApp(t, {
    roles: ['data_preparer'],
    identity: { graph_scopes: ['library-scope'] },
  })
  await openScenarioLibrary(harness)
  openInstantiation(harness)

  const calls = []
  scenariosApi.instantiate = async (...args) => { calls.push(args); return syntheticInstance() }
  instantiationScopeInput(harness).props.onChange({ target: { value: 'other-scope' } })
  instantiationForm(harness).props.onSubmit({ preventDefault() {} })

  assert.deepEqual(calls, [])
  const errorCallout = inModal(harness, (element) => element.props?.title === '实例化未完成')
  assert.ok(errorCallout)
  assert.match(errorCallout.props.description, /other-scope 不在当前账号授权范围内/)
  harness.unmount()
})

test('scenario instantiation requires assignments for preparers and permits administrator scopes', async (t) => {
  for (const [role, graph_scopes, expectedCalls] of [
    ['data_preparer', null, 0],
    ['data_admin', ['assigned-scope'], 1],
    ['system_admin', [], 1],
  ]) {
    const harness = await renderApp(t, { roles: [role], identity: { graph_scopes } })
    await openScenarioLibrary(harness)
    openInstantiation(harness)
    const calls = []
    scenariosApi.instantiate = async (...args) => { calls.push(args); return syntheticInstance() }
    instantiationScopeInput(harness).props.onChange({ target: { value: 'library-scope' } })
    instantiationForm(harness).props.onSubmit({ preventDefault() {} })
    await flushPromises()
    assert.equal(calls.length, expectedCalls, role)
    harness.unmount()
  }
})

test('scenario instantiation accepts one submit before the dialog re-renders', async (t) => {
  const harness = await renderApp(t, { roles: ['data_admin'] })
  await openScenarioLibrary(harness)
  openInstantiation(harness)
  instantiationScopeInput(harness).props.onChange({ target: { value: 'library-scope' } })

  const pending = deferred()
  let calls = 0
  scenariosApi.instantiate = () => { calls += 1; return pending.promise }
  const submit = instantiationForm(harness).props.onSubmit
  const close = instantiateModal(harness).props.onClose
  submit({ preventDefault() {} })
  submit({ preventDefault() {} })
  close()
  assert.equal(calls, 1)
  assert.ok(instantiateModal(harness))

  pending.resolve(syntheticInstance())
  await flushPromises()
  assert.match(textOf(instantiateModal(harness)), /服务端已创建场景快照/)
  harness.unmount()
})

test('scenario library instantiation ignores a superseded late response', async (t) => {
  const harness = await renderApp(t, { roles: ['data_admin'] })
  await openScenarioLibrary(harness)
  openInstantiation(harness)

  const pending = deferred()
  scenariosApi.instantiate = () => pending.promise
  instantiationScopeInput(harness).props.onChange({ target: { value: 'library-scope' } })
  instantiationForm(harness).props.onSubmit({ preventDefault() {} })
  await flushPromises()

  const close = inModal(harness, (element) => (
    element.props?.children === '关闭' && typeof element.props?.onClick === 'function'
  ))
  assert.equal(close.props.disabled, true, 'the owner dialog stays open while its request is pending')
  assert.match(textOf(instantiateModal(harness)), /正在创建快照…/)

  openInstantiation(harness)
  assert.doesNotMatch(textOf(instantiateModal(harness)), /正在创建快照…/)

  pending.resolve(syntheticInstance({ template_version: 9, snapshot_version: 9 }))
  await flushPromises()

  const reopened = instantiateModal(harness)
  assert.doesNotMatch(textOf(reopened), /模板 v9 已固定/)
  assert.doesNotMatch(textOf(reopened), /模板 v3 已固定 · 快照 v1/)
  harness.unmount()
})

test('scenario library instantiation entry is hidden from roles the API does not accept', async (t) => {
  const harness = await renderApp(t, { roles: ['reviewer'] })
  await openScenarioLibrary(harness)
  const actions = scenarioRowActions(harness, 'library-inventory', 3)
  assert.equal(actions.props.canInstantiateScenarios, false)
  actions.props.onInstantiate(actions.props.scenario)
  assert.equal(instantiateModal(harness), null, 'the entry guard rejects a role the API does not accept')
  harness.unmount()
})

function chunkDetailDocument() {
  return {
    document_id: 'document-chunk-cancel',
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
}

function chunkPreviewPayload(profile) {
  return {
    chunking_strategy_version: profile.chunking_strategy_version,
    chunk_min_characters: profile.chunk_min_characters,
    chunk_max_characters: profile.chunk_max_characters,
    chunk_overlap_characters: profile.chunk_overlap_characters,
    source_blocks_sha256: 'e'.repeat(64),
    preview_sha256: 'f'.repeat(64),
    chunks: [],
  }
}

test('chunk preview and apply cancellation abort requests, render cancelled status, and do not surface stale AbortError', async (t) => {
  const previousPreview = documentsApi.previewChunkProfile
  const previousApply = documentsApi.applyChunkProfile
  t.after(() => {
    documentsApi.previewChunkProfile = previousPreview
    documentsApi.applyChunkProfile = previousApply
  })
  const previewCalls = []
  const applyCalls = []
  documentsApi.previewChunkProfile = (documentId, profile, options) => {
    const request = deferred()
    previewCalls.push({ documentId, profile, options, request })
    return request.promise
  }
  documentsApi.applyChunkProfile = (documentId, payload, options) => {
    const request = deferred()
    applyCalls.push({ documentId, payload, options, request })
    return request.promise
  }
  let refreshCalls = 0
  const harness = createHookHarness(DocumentDetailView, {
    document: chunkDetailDocument(),
    loading: false,
    pageOffset: 0,
    onPageOffsetChange: () => {},
    selectedPageNumber: null,
    onSelectedPageChange: () => {},
    onRefresh: async () => { refreshCalls += 1 },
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
  const buttonByText = (text) => findElement(harness.tree, (element) => (
    typeof element.props?.onClick === 'function' && element.props?.children === text
  ))
  const buttonByLabel = (label) => findElement(harness.tree, (element) => (
    typeof element.props?.onClick === 'function' && element.props?.['aria-label'] === label
  ))

  buttonByText('预览分块').props.onClick()
  await flushPromises()
  assert.equal(previewCalls.length, 1)
  assert.equal(previewCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(previewCalls[0].options.signal.aborted, false)
  const cancelPreview = buttonByLabel('取消预览分块')
  assert.ok(cancelPreview, 'preview cancel control should be accessible while loading')
  cancelPreview.props.onClick()
  assert.equal(previewCalls[0].options.signal.aborted, true)
  const cancelledPreview = findElement(harness.tree, (element) => element.props?.title === '分块预览已取消')
  assert.ok(cancelledPreview)
  assert.match(cancelledPreview.props.description, /已中止本次分块预览/)
  const abortError = new Error('The operation was aborted.')
  abortError.name = 'AbortError'
  previewCalls[0].request.reject(abortError)
  await flushPromises()
  assert.ok(findElement(harness.tree, (element) => element.props?.title === '分块预览已取消'))
  assert.equal(findElement(harness.tree, (element) => element.props?.title === '分块配置未完成'), null)

  buttonByText('预览分块').props.onClick()
  await flushPromises()
  previewCalls[1].request.resolve(chunkPreviewPayload(previewCalls[1].profile))
  await flushPromises()
  assert.equal(buttonByText('应用配置').props.disabled, false)

  buttonByText('应用配置').props.onClick()
  await flushPromises()
  assert.equal(applyCalls.length, 1)
  assert.equal(applyCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(applyCalls[0].options.signal.aborted, false)
  const cancelApply = buttonByLabel('取消应用分块配置')
  assert.ok(cancelApply, 'apply cancel control should be accessible while loading')
  cancelApply.props.onClick()
  assert.equal(applyCalls[0].options.signal.aborted, true)
  const cancelledApply = findElement(harness.tree, (element) => element.props?.title === '分块应用已取消')
  assert.ok(cancelledApply)
  assert.match(cancelledApply.props.description, /已中止等待应用分块配置/)
  applyCalls[0].request.reject(abortError)
  await flushPromises()
  assert.ok(findElement(harness.tree, (element) => element.props?.title === '分块应用已取消'))
  assert.equal(findElement(harness.tree, (element) => element.props?.title === '分块配置未完成'), null)

  // A detail refresh supersedes a pending apply: abort it without showing the raw error.
  buttonByText('应用配置').props.onClick()
  await flushPromises()
  assert.equal(applyCalls.length, 2)
  assert.equal(applyCalls[1].options.signal.aborted, false)
  buttonByText('刷新详情').props.onClick()
  assert.equal(applyCalls[1].options.signal.aborted, true)
  assert.equal(refreshCalls, 1)
  applyCalls[1].request.reject(abortError)
  await flushPromises()
  assert.equal(refreshCalls, 1, 'a stale aborted apply must not trigger another refresh')
  assert.ok(findElement(harness.tree, (element) => element.props?.title === '分块应用已取消'))
  assert.equal(findElement(harness.tree, (element) => element.props?.title === '分块配置未完成'), null)
  harness.unmount()
})

test('export preview and export abort on navigation and a completed export cannot download after leaving', async (t) => {
  const previousDocument = globalThis.document
  const previousCreateObjectURL = URL.createObjectURL
  const previousRevokeObjectURL = URL.revokeObjectURL
  const downloads = []
  globalThis.document = {
    createElement: () => ({
      href: '',
      download: '',
      click() { downloads.push(this.download) },
      remove() {},
    }),
    body: { append() {} },
  }
  URL.createObjectURL = () => 'blob:synthetic-export'
  URL.revokeObjectURL = () => {}
  t.after(() => {
    globalThis.document = previousDocument
    URL.createObjectURL = previousCreateObjectURL
    URL.revokeObjectURL = previousRevokeObjectURL
  })

  const harness = await renderApp(t)
  await settleReviewWorkspace(t, harness)
  samplesApi.list = async () => []
  documentsApi.list = async () => []
  datasetsApi.listExports = async () => []
  samplesApi.counts = async () => ({ total: 0, by_status: {}, by_task: {} })

  const previewCalls = []
  datasetsApi.preview = (values, options) => {
    const request = deferred()
    previewCalls.push({ values, options, request })
    return request.promise
  }
  await navigate(harness, '数据集导出')
  harness.flushEffects()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()

  findInPage(harness, (element) => element.props?.children === '运行预检').props.onClick()
  await flushPromises()
  assert.equal(previewCalls.length, 1)
  assert.equal(previewCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(previewCalls[0].options.signal.aborted, false)
  await navigate(harness, '帮助手册')
  harness.flushEffects()
  await flushPromises()
  assert.equal(previewCalls[0].options.signal.aborted, true)
  previewCalls[0].request.resolve({
    matching_approved_sample_count: 1,
    eligible_sample_count: 1,
    invalid_sample_count: 0,
    schema_version: 'synthetic-v1',
    warnings: [],
    warning_codes: [],
    sample_issues: [],
    sample_issues_truncated: false,
  })
  await flushPromises()

  await navigate(harness, '数据集导出')
  harness.flushEffects()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()
  datasetsApi.preview = async () => ({
    matching_approved_sample_count: 1,
    eligible_sample_count: 1,
    invalid_sample_count: 0,
    schema_version: 'synthetic-v1',
    warnings: [],
    warning_codes: [],
    sample_issues: [],
    sample_issues_truncated: false,
  })
  findInPage(harness, (element) => element.props?.children === '运行预检').props.onClick()
  await flushPromises()
  const exportForm = findInPage(harness, (element) => (
    element.type === 'form'
    && findAllElements(element.props.children, (child) => child.props?.children === '确认并下载').length > 0
  ))
  assert.ok(exportForm)
  const exportCalls = []
  datasetsApi.export = (values, options) => {
    const request = deferred()
    exportCalls.push({ values, options, request })
    return request.promise
  }
  exportForm.props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.equal(exportCalls.length, 1)
  assert.equal(exportCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(exportCalls[0].options.signal.aborted, false)
  await navigate(harness, '帮助手册')
  harness.flushEffects()
  await flushPromises()
  assert.equal(exportCalls[0].options.signal.aborted, true)
  exportCalls[0].request.resolve({
    blob: 'synthetic-blob',
    fileName: 'dataset.jsonl',
    schemaVersion: 'synthetic-v1',
    artifactKind: 'canonical',
    projectionSchemaVersion: '',
    exportId: 'export-1',
  })
  await flushPromises()
  assert.deepEqual(downloads, [], 'a late export completion must not download after route navigation')
  harness.unmount()
})

test('graph search cancellation and navigation abort the active request and suppress late results', async (t) => {
  const harness = await renderApp(t)
  await settleReviewWorkspace(t, harness)
  await navigate(harness, '文档与图谱')
  harness.flushEffects()
  await flushPromises()
  const scopeInput = () => findInPage(harness, (element) => element.props?.list === 'graph-scope-options')
  const queryInput = () => findInPage(harness, (element) => element.props?.placeholder === '输入检索主题')
  scopeInput().props.onChange({ target: { value: 'scope-a' } })
  queryInput().props.onChange({ target: { value: 'alpha' } })
  const calls = []
  graphApi.search = (scope, query, limit, filters, options) => {
    const request = deferred()
    calls.push({ scope, query, limit, filters, options, request })
    return request.promise
  }
  const searchForm = () => findInPage(harness, (element) => (
    element.type === 'form' && element.props?.className === 'toolbar graph-search-toolbar'
  ))
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.equal(calls.length, 1)
  assert.equal(calls[0].options.signal instanceof AbortSignal, true)
  assert.equal(calls[0].options.signal.aborted, false)
  const cancel = findInPage(harness, (element) => element.props?.children === '取消检索')
  assert.ok(cancel)
  cancel.props.onClick()
  assert.equal(calls[0].options.signal.aborted, true)
  assert.ok(findInPage(harness, (element) => element.props?.title === '检索已取消'))
  calls[0].request.resolve(graphSearchResult({ scope: 'scope-a', query: 'alpha' }))
  await flushPromises()
  assert.equal(findInPage(harness, (element) => element.type?.name === 'GraphNeighborhood'), null)
  assert.doesNotMatch(textOf(currentPage(harness)), /检索结果/)

  queryInput().props.onChange({ target: { value: 'beta' } })
  searchForm().props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.equal(calls.length, 2)
  assert.equal(calls[1].options.signal.aborted, false)
  await navigate(harness, '帮助手册')
  harness.flushEffects()
  await flushPromises()
  assert.equal(calls[1].options.signal.aborted, true)
  harness.unmount()
})

function reviewQueueButton(harness, question) {
  const button = findInPage(harness, (element) => (
    typeof element.props?.onClick === 'function'
    && String(element.props?.className ?? '').split(/\s+/).includes('review-queue-item')
    && textOf(element).includes(question)
  ))
  assert.ok(button, `review queue item ${question} should render`)
  return button
}

function fillValidScoreCandidates(harness) {
  const candidateFields = (rows) => findAllInPage(harness, (element) => (
    element.props?.rows === rows && typeof element.props?.onChange === 'function'
  ))
  const answerFields = candidateFields(4)
  answerFields[1].props.onChange({ target: { value: 'Synthetic second answer.' } })
}

async function submitScoreForm(harness) {
  const form = formWithField(currentPage(harness), 'rubric_version')
  assert.ok(form, 'score form should render')
  return form.props.onSubmit({
    preventDefault() {},
    currentTarget: {
      entries: [['rubric_version', 'rubric.v1'], ['dimensions', '{"scope":"Scope"}']],
    },
  })
}

test('teacher scoring cancellation aborts score requests, resets across samples, and guards stale failures', async (t) => {
  const harness = await renderApp(t, { roles: ['data_preparer'] })
  await settleReviewWorkspace(t, harness)
  const originalSetTimeout = window.setTimeout
  let loadPage
  window.setTimeout = (callback) => { loadPage = callback; return 1 }
  t.after(() => { window.setTimeout = originalSetTimeout })
  const details = []
  samplesApi.page = async () => ({
    items: [
      reviewSampleSummary('sample-a', 'First synthetic question'),
      reviewSampleSummary('sample-b', 'Second synthetic question'),
    ],
    total: 2,
    next_offset: null,
  })
  samplesApi.get = async (sampleId, options) => {
    details.push({ sampleId, options })
    return reviewSampleDetail({
      sample_id: sampleId,
      question: sampleId === 'sample-a' ? 'First synthetic question' : 'Second synthetic question',
    })
  }
  const scoreCalls = []
  samplesApi.score = (sampleId, body, options) => {
    const request = deferred()
    scoreCalls.push({ sampleId, body, options, request })
    return request.promise
  }
  await navigate(harness, '审核与评分')
  harness.flushEffects()
  assert.equal(typeof loadPage, 'function')
  loadPage()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()
  assert.ok(details[0].options.signal instanceof AbortSignal)
  fillValidScoreCandidates(harness)

  const pendingA1 = submitScoreForm(harness)
  await flushPromises()
  assert.equal(scoreCalls.length, 1)
  assert.equal(scoreCalls[0].sampleId, 'sample-a')
  assert.equal(scoreCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(scoreCalls[0].options.signal.aborted, false)
  assert.equal(typeof scoreCalls[0].options.idempotencyKey, 'string')
  assert.ok(scoreCalls[0].options.idempotencyKey.length > 0)

  findInPage(harness, (element) => element.props?.children === '取消评分').props.onClick()
  assert.equal(scoreCalls[0].options.signal.aborted, true)
  assert.ok(findInPage(harness, (element) => element.props?.title === '评分已取消'))
  scoreCalls[0].request.reject(new Error('synthetic old score failure'))
  await pendingA1
  await flushPromises()
  assert.ok(findInPage(harness, (element) => element.props?.title === '评分已取消'))
  assert.equal(findInPage(harness, (element) => element.props?.title === '评分失败'), null)

  // Retrying the same sample reuses the idempotency key even after a cancel.
  const pendingA2 = submitScoreForm(harness)
  await flushPromises()
  assert.equal(scoreCalls.length, 2)
  assert.equal(scoreCalls[1].options.idempotencyKey, scoreCalls[0].options.idempotencyKey)
  assert.equal(scoreCalls[1].options.signal.aborted, false)

  reviewQueueButton(harness, 'Second synthetic question').props.onClick()
  harness.flushEffects()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()
  assert.equal(scoreCalls[1].options.signal.aborted, true, 'changing sample must abort the current score')
  scoreCalls[1].request.reject(abortErrorForTest())
  await pendingA2
  await flushPromises()
  assert.equal(details.at(-1).sampleId, 'sample-b')
  assert.equal(details.at(-1).options.signal instanceof AbortSignal, true)
  assert.equal(details.at(-1).options.signal.aborted, false)
  assert.equal(findInPage(harness, (element) => element.props?.title === '评分已取消'), null)
  assert.equal(findInPage(harness, (element) => element.props?.title === '评分失败'), null)

  fillValidScoreCandidates(harness)
  const pendingB = submitScoreForm(harness)
  await flushPromises()
  assert.equal(scoreCalls.length, 3)
  assert.equal(scoreCalls[2].sampleId, 'sample-b')
  assert.equal(scoreCalls[2].options.signal.aborted, false)
  await navigate(harness, '帮助手册')
  harness.flushEffects()
  await flushPromises()
  assert.equal(scoreCalls[2].options.signal.aborted, true, 'navigation must abort the current score')
  scoreCalls[2].request.reject(abortErrorForTest())
  await pendingB
  await flushPromises()
  harness.unmount()
})

function abortErrorForTest() {
  const error = new Error('The operation was aborted.')
  error.name = 'AbortError'
  return error
}

test('logout aborts the active teacher score and resets its cancellation state', async (t) => {
  const harness = await renderApp(t, { roles: ['data_preparer'] })
  await settleReviewWorkspace(t, harness)
  const originalSetTimeout = window.setTimeout
  let loadPage
  window.setTimeout = (callback) => { loadPage = callback; return 1 }
  t.after(() => { window.setTimeout = originalSetTimeout })
  authApi.logout = async () => {}
  samplesApi.page = async () => ({
    items: [reviewSampleSummary('sample-a', 'First synthetic question')],
    total: 1,
    next_offset: null,
  })
  samplesApi.get = async (sampleId) => reviewSampleDetail({ sample_id: sampleId })
  const scoreCalls = []
  samplesApi.score = (sampleId, body, options) => {
    const request = deferred()
    scoreCalls.push({ sampleId, body, options, request })
    return request.promise
  }
  await navigate(harness, '审核与评分')
  harness.flushEffects()
  loadPage()
  await flushPromises()
  harness.flushEffects()
  await flushPromises()
  fillValidScoreCandidates(harness)
  const pending = submitScoreForm(harness)
  await flushPromises()
  assert.equal(scoreCalls.length, 1)
  assert.equal(scoreCalls[0].options.signal.aborted, false)
  const topbar = findElement(harness.tree, (element) => (
    typeof element.props?.onLogout === 'function' && typeof element.props?.onLogin === 'function'
  ))
  assert.ok(topbar)
  topbar.props.onLogout()
  harness.flushEffects()
  assert.equal(scoreCalls[0].options.signal.aborted, true)
  scoreCalls[0].request.reject(abortErrorForTest())
  await pending
  await flushPromises()
  assert.ok(formWithField(harness.tree, 'username'), 'login form should be visible after logout')
  harness.unmount()
})

test('settings and generation list controllers abort on route navigation', async (t) => {
  const harness = await renderApp(t)
  await settleReviewWorkspace(t, harness)

  const usersCalls = []
  const settingsCalls = []
  usersApi.list = (options) => {
    const request = deferred()
    usersCalls.push({ options, request })
    return request.promise
  }
  systemSettingsApi.get = (options) => {
    const request = deferred()
    settingsCalls.push({ options, request })
    return request.promise
  }
  await navigate(harness, '系统设置')
  harness.flushEffects()
  await flushPromises()
  assert.equal(usersCalls.length, 1)
  assert.equal(settingsCalls.length, 1)
  assert.equal(usersCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(settingsCalls[0].options.signal instanceof AbortSignal, true)
  assert.equal(usersCalls[0].options.signal.aborted, false)
  assert.equal(settingsCalls[0].options.signal.aborted, false)
  await navigate(harness, '帮助手册')
  harness.flushEffects()
  await flushPromises()
  assert.equal(usersCalls[0].options.signal.aborted, true)
  assert.equal(settingsCalls[0].options.signal.aborted, true)
  usersCalls[0].request.reject(abortErrorForTest())
  settingsCalls[0].request.reject(abortErrorForTest())
  await flushPromises()

  const templateCalls = []
  const generationTemplateCalls = []
  const taskListCalls = []
  const countCalls = []
  scenariosApi.list = (search, status, options) => {
    const request = deferred()
    templateCalls.push({ search, status, options, request })
    return request.promise
  }
  generationTemplatesApi.list = (_params, options) => {
    const request = deferred()
    generationTemplateCalls.push({ options, request })
    return request.promise
  }
  generationApi.listTasks = (options) => {
    const request = deferred()
    taskListCalls.push({ options, request })
    return request.promise
  }
  samplesApi.counts = (_params, options) => {
    const request = deferred()
    countCalls.push({ options, request })
    return request.promise
  }
  await navigate(harness, '数据生成')
  harness.flushEffects()
  await flushPromises()
  assert.equal(templateCalls.length, 1)
  assert.equal(generationTemplateCalls.length, 1)
  assert.equal(taskListCalls.length, 1)
  assert.equal(countCalls.length, 1)
  for (const call of [templateCalls[0], generationTemplateCalls[0], taskListCalls[0], countCalls[0]]) {
    assert.equal(call.options.signal instanceof AbortSignal, true)
    assert.equal(call.options.signal.aborted, false)
  }
  await navigate(harness, '帮助手册')
  harness.flushEffects()
  await flushPromises()
  for (const call of [templateCalls[0], generationTemplateCalls[0], taskListCalls[0], countCalls[0]]) {
    assert.equal(call.options.signal.aborted, true)
  }
  templateCalls[0].request.reject(abortErrorForTest())
  generationTemplateCalls[0].request.reject(abortErrorForTest())
  taskListCalls[0].request.reject(abortErrorForTest())
  countCalls[0].request.reject(abortErrorForTest())
  await flushPromises()
  harness.unmount()
})
