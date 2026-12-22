import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  DEFAULT_CHUNK_STRATEGY_VERSION,
  LEGACY_CHUNK_STRATEGY_VERSION,
  buildChunkProfileApplyPayload,
  buildChunkProfileRequest,
  createChunkPreviewContext,
  isCurrentChunkProfileRequest,
} from '../src/chunkProfileState.js'

let vite
let DocumentDetailView
let buildDocumentUploadMetadata

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'chunk-strategy-ui-test-entrypoint',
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
  ;({ DocumentDetailView, buildDocumentUploadMetadata } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const SOURCE_HASH = 'a'.repeat(64)
const PREVIEW_HASH = 'b'.repeat(64)
const SCOPE = {
  documentId: 'document-1',
  corpusId: 'corpus-1',
  groupId: 'group-1',
}

function detailDocument(strategy) {
  return {
    document_id: 'document-1',
    corpus_id: 'corpus-1',
    group_id: 'group-1',
    source_format: 'md',
    source_url: 'https://example.test/source',
    authorization_note: 'internal use',
    usage_note: 'training',
    file_sha256: 'a'.repeat(64),
    author: 'Synthetic Author',
    parser_version: 'parser-1',
    page_count: 0,
    status: 'parsed',
    ingest_status: 'not_started',
    chunking_strategy_version: strategy,
    chunk_min_characters: 100,
    chunk_max_characters: 1000,
    chunk_overlap_characters: 50,
    chunks: [],
    pages: [],
    source_blocks: [],
    integrity_report: null,
  }
}

function renderDocumentDetail(strategy) {
  return renderToStaticMarkup(React.createElement(DocumentDetailView, {
    document: detailDocument(strategy),
    loading: false,
    pageOffset: 0,
    onPageOffsetChange: () => {},
    selectedPageNumber: null,
    onSelectedPageChange: () => {},
    onRefresh: () => {},
    enrichmentJobs: [],
    onCancelJob: () => {},
    onEnrichPages: async () => null,
    onLoadPageImage: async () => {
      throw new Error('page image loader must not run during static markup')
    },
    canWrite: false,
    canManageExportPolicy: false,
    onExportPolicySaved: () => {},
  }))
}

function visibleText(markup) {
  return markup.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim()
}

function readMainSource() {
  return readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
}

function readStylesSource() {
  return readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')
}

test('document detail renders saved and historical strategy values without numeric coercion', () => {
  const legacy = visibleText(renderDocumentDetail(LEGACY_CHUNK_STRATEGY_VERSION))
  assert.match(legacy, /切片策略 unversioned-legacy/)
  assert.match(legacy, /分块来源 已保存分块/)
  assert.match(legacy, /目标 100–1000 字符 · 目标重叠 50/)
  assert.match(legacy, /0 个片段/)
  assert.doesNotMatch(legacy, /切片策略 2\b/)

  const saved = visibleText(renderDocumentDetail('recursive-sentence-first-v1'))
  assert.match(saved, /切片策略 recursive-sentence-first-v1/)

  const numeric = visibleText(renderDocumentDetail(2))
  assert.match(numeric, /切片策略 历史未记录/)
  assert.doesNotMatch(numeric, /切片策略 2\b/)

  const missing = visibleText(renderDocumentDetail(undefined))
  assert.match(missing, /切片策略 历史未记录/)
})

function validPreview(request, overrides = {}) {
  return {
    chunking_strategy_version: request.chunking_strategy_version,
    chunk_min_characters: request.chunk_min_characters,
    chunk_max_characters: request.chunk_max_characters,
    chunk_overlap_characters: request.chunk_overlap_characters,
    source_blocks_sha256: SOURCE_HASH,
    preview_sha256: PREVIEW_HASH,
    chunks: [],
    ...overrides,
  }
}

test('chunk preview adopts only the current response and expires after a strategy change', () => {
  const sourceSnapshot = 'document-1:source-blocks'
  const profileSnapshot = 'document-1:saved-profile'
  const baseForm = {
    chunk_min_characters: '120',
    chunk_max_characters: '1200',
    chunk_overlap_characters: '60',
  }
  const requestA = buildChunkProfileRequest({
    ...baseForm,
    chunking_strategy_version: DEFAULT_CHUNK_STRATEGY_VERSION,
  })
  const previewA = validPreview(requestA)
  const contextA = createChunkPreviewContext({
    preview: previewA,
    request: requestA,
    sourceSnapshot,
    profileSnapshot,
    ...SCOPE,
  })
  assert.ok(contextA)
  const applyArgs = {
    preview: previewA,
    context: contextA,
    request: requestA,
    sourceSnapshot,
    profileSnapshot,
    ...SCOPE,
  }
  assert.deepEqual(buildChunkProfileApplyPayload(applyArgs), {
    chunking_strategy_version: DEFAULT_CHUNK_STRATEGY_VERSION,
    chunk_min_characters: 120,
    chunk_max_characters: 1200,
    chunk_overlap_characters: 60,
    source_blocks_sha256: SOURCE_HASH,
    preview_sha256: PREVIEW_HASH,
  })

  // Changing the strategy bumps the request id and invalidates the adopted preview.
  const requestB = buildChunkProfileRequest({
    ...baseForm,
    chunking_strategy_version: 'recursive-sentence-first-v1',
  })
  const requestGuard = {
    requestId: 1,
    latestRequestId: 2,
    sourceSnapshot,
    latestSourceSnapshot: sourceSnapshot,
    profileSnapshot: 'document-1:120:1200:60',
    latestProfileSnapshot: 'document-1:120:1200:60',
  }
  assert.equal(isCurrentChunkProfileRequest(requestGuard), false)
  assert.equal(isCurrentChunkProfileRequest({ ...requestGuard, requestId: 2 }), true)
  assert.equal(buildChunkProfileApplyPayload({ ...applyArgs, request: requestB }), null)

  // A late response for the previous profile cannot be adopted under the new one.
  assert.equal(createChunkPreviewContext({
    preview: previewA,
    request: requestB,
    sourceSnapshot,
    profileSnapshot,
    ...SCOPE,
  }), null)

  const previewB = validPreview(requestB)
  const contextB = createChunkPreviewContext({
    preview: previewB,
    request: requestB,
    sourceSnapshot,
    profileSnapshot,
    ...SCOPE,
  })
  assert.ok(contextB)
  assert.equal(
    buildChunkProfileApplyPayload({
      ...applyArgs,
      preview: previewB,
      context: contextB,
      request: requestB,
    }).chunking_strategy_version,
    'recursive-sentence-first-v1',
  )

  // A refreshed document source expires the preview even before the strategy changes.
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    sourceSnapshot: 'document-1:refreshed-source-blocks',
  }), null)
})

test('registration metadata keeps the strategy as a string and normalizes historical values', () => {
  function metadata(entries) {
    const formData = new FormData()
    for (const [key, value] of Object.entries(entries)) formData.set(key, value)
    return buildDocumentUploadMetadata(formData)
  }

  const missing = metadata({ corpus_id: ' corpus-1 ', group_id: 'group-1' })
  assert.equal(missing.chunking_strategy_version, DEFAULT_CHUNK_STRATEGY_VERSION)
  assert.equal(missing.corpus_id, 'corpus-1')

  const legacy = metadata({ chunking_strategy_version: LEGACY_CHUNK_STRATEGY_VERSION })
  assert.equal(legacy.chunking_strategy_version, DEFAULT_CHUNK_STRATEGY_VERSION)

  const selected = metadata({ chunking_strategy_version: ' recursive-sentence-first-v1 ' })
  assert.equal(selected.chunking_strategy_version, 'recursive-sentence-first-v1')
  assert.equal(typeof selected.chunking_strategy_version, 'string')
})

test('registration dialog offers the supported strategies and resets to the default when reopened', () => {
  // The registration modal is inline JSX inside the unexported AppContent and
  // has no DOM renderer in this Node-only harness, so its state wiring stays a
  // narrow static contract. Strategy parsing itself is covered behaviorally
  // above and in chunk-strategy-state.test.js.
  const mainSource = readMainSource()
  assert.match(mainSource, /useState\(DEFAULT_CHUNK_STRATEGY_VERSION\)/)
  const openStart = mainSource.indexOf('async function openDocumentDialog()')
  assert.notEqual(openStart, -1)
  const nextFunctionOffset = mainSource.slice(openStart + 1).search(/\n  (?:async )?function /)
  const openBody = mainSource.slice(openStart, nextFunctionOffset === -1 ? undefined : openStart + 1 + nextFunctionOffset)
  assert.match(openBody, /setDocumentChunkStrategy\(DEFAULT_CHUNK_STRATEGY_VERSION\)/)
  const registrationStart = mainSource.indexOf('<Modal title="登记文档"')
  assert.notEqual(registrationStart, -1)
  const registrationEnd = mainSource.indexOf('</Modal>', registrationStart)
  const registration = mainSource.slice(registrationStart, registrationEnd)
  assert.match(registration, /name="chunking_strategy_version"/)
  assert.match(registration, /options=\{CHUNK_STRATEGY_OPTIONS\}/)
})

test('document detail seeds the chunk editor from the saved strategy through the resolver', () => {
  // The editor lives in the chunks tab, which Radix Tabs does not render in
  // static markup, and this harness has no DOM to open it. The resolver itself
  // and its historical values are tested above and in chunk-strategy-state.test.js.
  const mainSource = readMainSource()
  assert.match(
    mainSource,
    /chunking_strategy_version:\s*resolveInitialChunkStrategyVersion\(document\.chunking_strategy_version\)/,
  )
})

test('help manual briefly distinguishes chunk priorities without accuracy claims', () => {
  // Help copy lives in the unexported AppContent render tree; this is a
  // content contract, not an implementation-detail match.
  const mainSource = readMainSource()
  assert.match(mainSource, /段落\s*→\s*换行\s*→\s*句末/)
  assert.match(mainSource, /段落\s*→\s*句末\s*→\s*换行/)
  const helpStart = mainSource.indexOf('function renderHelp()')
  assert.notEqual(helpStart, -1)
  const helpEnd = mainSource.indexOf('const pageBody = {', helpStart)
  const helpSection = mainSource.slice(helpStart, helpEnd)
  const strategyStart = helpSection.indexOf('分块策略')
  assert.notEqual(strategyStart, -1)
  const strategyEnd = helpSection.indexOf('</section>', strategyStart)
  const strategyHelp = helpSection.slice(strategyStart, strategyEnd)
  assert.match(strategyHelp, /换行优先/)
  assert.match(strategyHelp, /句末优先/)
  assert.doesNotMatch(strategyHelp, /原版/)
  assert.match(strategyHelp, /软换行/)
  assert.match(strategyHelp, /段落\s*→\s*换行\s*→\s*句末/)
  assert.match(strategyHelp, /段落\s*→\s*句末\s*→\s*换行/)
  assert.match(strategyHelp, /重新预览/)
  assert.doesNotMatch(strategyHelp, /准确|最佳|更准|推荐/)
})

// CSS is static source by nature and this Node-only harness has no browser or
// layout engine, so style contracts stay static checks rather than behavior
// tests. They only assert rules that protect layout and overflow.
function cssRuleBody(selector, source = readStylesSource()) {
  const escaped = selector.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  const match = source.match(new RegExp(`(?:^|\\n)\\s*${escaped}\\s*\\{([^}]*)\\}`))
  return match?.[1] ?? ''
}

test('chunk profile toolbar uses compact four-part layout with mobile wrapping', () => {
  const stylesSource = readStylesSource()
  assert.match(stylesSource, /\.chunk-profile-fields\s*\{[^}]*minmax\(220px, 1\.4fr\)/)
  assert.match(stylesSource, /\.chunk-profile-fields\s*\{[^}]*repeat\(3, minmax\(100px, 1fr\)\)/)
  const mobileStart = stylesSource.indexOf('@media (max-width: 760px)')
  assert.notEqual(mobileStart, -1)
  const mobileStyles = stylesSource.slice(mobileStart)
  assert.match(mobileStyles, /\.chunk-profile-strategy\s*\{[^}]*grid-column:\s*1 \/ -1/)
  assert.match(
    mobileStyles,
    /\.chunk-profile-fields\s*\{[^}]*grid-template-columns:\s*repeat\(2, minmax\(0, 1fr\)\)/,
  )
})

test('document detail constrains grid tracks and chunk controls without hiding wide tables', () => {
  const stylesSource = readStylesSource()
  const constrainedRules = [
    ['.document-detail-content', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.document-detail-content', /min-width:\s*0/],
    ['.document-detail-tabs', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.document-detail-tab-content', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.document-detail-content > *', /min-width:\s*0/],
    ['.document-detail-tab-content > *', /min-width:\s*0/],
    ['.document-detail-toolbar', /min-width:\s*0/],
    ['.document-detail-meta', /min-width:\s*0/],
    ['.document-chunks-section', /min-width:\s*0/],
    ['.document-source-blocks', /min-width:\s*0/],
    ['.document-integrity-report', /grid-template-columns:\s*minmax\(0,\s*1fr\)/],
    ['.page-enrichment-toolbar', /min-width:\s*0/],
    ['.page-enrichment-toolbar', /flex-wrap:\s*wrap/],
    ['.page-batch-controls', /min-width:\s*0/],
    ['.page-batch-controls', /flex-wrap:\s*wrap/],
    ['.chunk-profile-toolbar', /min-width:\s*0/],
    ['.chunk-profile-toolbar', /flex-wrap:\s*wrap/],
    ['.chunk-profile-fields', /min-width:\s*0/],
    ['.chunk-profile-fields', /max-width:\s*min\(820px,\s*100%\)/],
    ['.chunk-profile-fields > *', /min-width:\s*0/],
    ['.chunk-profile-fields .openui-input', /width:\s*100%/],
    ['.chunk-profile-fields .openui-input', /min-width:\s*0/],
    ['.chunk-profile-fields .openui-select-trigger', /width:\s*100%/],
    ['.chunk-profile-fields .openui-select-trigger', /min-width:\s*0/],
    ['.chunk-profile-actions', /min-width:\s*0/],
    ['.chunk-profile-actions', /flex-wrap:\s*wrap/],
    ['.document-detail-content .table-wrap', /overflow-x:\s*auto/],
  ]
  for (const [selector, pattern] of constrainedRules) {
    const body = cssRuleBody(selector, stylesSource)
    assert.ok(body, `${selector} rule should exist`)
    assert.match(body, pattern, `${selector} should match ${pattern}`)
    assert.doesNotMatch(body, /overflow(-x)?:\s*(hidden|clip)/, `${selector} must not hide overflow`)
  }
  const mobileStart = stylesSource.indexOf('@media (max-width: 760px)')
  const mobileStyles = stylesSource.slice(mobileStart)
  assert.match(
    mobileStyles,
    /\.chunk-profile-fields\s*\{[^}]*grid-template-columns:\s*repeat\(2, minmax\(0, 1fr\)\)/,
  )
  assert.match(stylesSource, /\.ops-table\s*\{[^}]*min-width:\s*700px/)
})
