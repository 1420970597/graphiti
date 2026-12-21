import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let DocumentDetailView

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'document-detail-tabs-test-entrypoint',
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
  ;({ DocumentDetailView } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function detailDocument(sourceFormat) {
  const isPdf = sourceFormat === 'pdf'
  return {
    document_id: isPdf ? 'document-pdf' : 'document-markdown',
    corpus_id: 'corpus-1',
    group_id: 'group-1',
    source_format: sourceFormat,
    source_url: 'https://example.test/source',
    authorization_note: 'internal use',
    usage_note: 'training',
    file_sha256: 'a'.repeat(64),
    author: 'Synthetic Author',
    parser_version: 'parser-1',
    page_count: 0,
    status: 'parsed',
    ingest_status: 'not_started',
    chunking_strategy_version: 'recursive-boundaries-v2',
    chunk_min_characters: 100,
    chunk_max_characters: 1000,
    chunk_overlap_characters: 50,
    chunks: [],
    pages: [],
    source_blocks: [],
    integrity_report: isPdf
      ? {
          declared_page_count: 1,
          parsed_page_count: 1,
          structure_complete: true,
          declared_page_count_verified: true,
          missing_pages: [],
          duplicate_text_pages: [],
          empty_text_pages: [],
          unresolved_visual_pages: [],
          visual_pages: [],
        }
      : null,
  }
}

function renderDocumentDetail(sourceFormat) {
  return renderToStaticMarkup(React.createElement(DocumentDetailView, {
    document: detailDocument(sourceFormat),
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

function tabButtons(html) {
  return [...html.matchAll(/<button\b[^>]*\brole="tab"[^>]*>[\s\S]*?<\/button>/g)].map(
    (match) => match[0],
  )
}

function visibleText(markup) {
  return markup.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim()
}

function assertActivePanelMatchesTrigger(html, triggerMarkup) {
  const controls = triggerMarkup.match(/aria-controls="([^"]+)"/)?.[1]
  assert.ok(controls, 'active tab should reference its tab panel')
  const panel = html.match(/<div\b[^>]*\brole="tabpanel"[^>]*>/)?.[0]
  assert.ok(panel, 'active tab panel should render')
  assert.match(panel, new RegExp(`id="${controls}"`))
}

test('PDF document detail tabs render both triggers with roles and visible Chinese labels', () => {
  const html = renderDocumentDetail('pdf')
  const tabs = tabButtons(html)

  assert.equal(tabs.length, 2)
  assert.match(html, /aria-label="文档详情视图"/)
  assert.equal(visibleText(tabs[0]), '页面与识别')
  assert.equal(visibleText(tabs[1]), '分块预览')
  assert.match(tabs[0], /aria-selected="true"/)
  assert.match(tabs[0], /data-state="active"/)
  assert.match(tabs[1], /aria-selected="false"/)
  assert.match(tabs[1], /data-state="inactive"/)
  assertActivePanelMatchesTrigger(html, tabs[0])
  assert.match(html, /逐页解析状态/)
})

test('non-PDF document detail tabs render structural sources and chunks with sources active', () => {
  const html = renderDocumentDetail('md')
  const tabs = tabButtons(html)

  assert.equal(tabs.length, 2)
  assert.equal(visibleText(tabs[0]), '结构与来源')
  assert.equal(visibleText(tabs[1]), '分块预览')
  assert.match(tabs[0], /aria-selected="true"/)
  assert.match(tabs[0], /data-state="active"/)
  assert.match(tabs[1], /aria-selected="false"/)
  assert.match(tabs[1], /data-state="inactive"/)
  assertActivePanelMatchesTrigger(html, tabs[0])
  assert.match(html, /文档结构/)
  assert.doesNotMatch(html, /逐页解析状态/)
})
