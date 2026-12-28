import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let OverviewRecentDocuments
let dataTableScrollRegionAttributes

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'mobile-overview-layout-test-entrypoint',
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
  ;({ OverviewRecentDocuments, dataTableScrollRegionAttributes } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

function mediaBlock(query) {
  const marker = `@media ${query} {`
  const start = stylesSource.indexOf(marker)
  assert.notEqual(start, -1, `missing ${marker}`)
  let depth = 0
  for (let index = start; index < stylesSource.length; index += 1) {
    if (stylesSource[index] === '{') depth += 1
    if (stylesSource[index] === '}') {
      depth -= 1
      if (depth === 0) return stylesSource.slice(start, index + 1)
    }
  }
  throw new Error(`unterminated ${marker}`)
}

function ruleBodies(css, selector) {
  const normalize = (value) => value.trim().replace(/\s+/g, ' ')
  const target = normalize(selector)
  return [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)]
    .filter((match) => match[1].split(',').map(normalize).includes(target))
    .map((match) => match[2])
    .join(' ')
}

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim()
}

function buttons(markup) {
  return [...markup.matchAll(/<button\b[^>]*>[\s\S]*?<\/button>/g)].map((match) => match[0])
}

function findButton(markup, label) {
  return buttons(markup).find((button) => visibleText(button).includes(label)) ?? null
}

const documents = [
  {
    document_id: 'synthetic-doc-failed',
    title: '合成舰队手册',
    file_name: 'synthetic-fleet.pdf',
    file_sha256: 'a'.repeat(64),
    corpus_id: 'synthetic-corpus-alpha',
    group_id: 'synthetic-graph-alpha',
    source_format: 'pdf',
    page_count: 12,
    source_block_count: 0,
    chunk_count: 4,
    parse_status: 'parsed',
    ingest_status: 'failed',
    ingest_error: '合成入库错误',
    unresolved_pages: [],
  },
  {
    document_id: 'synthetic-doc-done',
    title: '合成指南',
    file_name: 'synthetic-guide.docx',
    file_sha256: 'b'.repeat(64),
    corpus_id: 'synthetic-corpus-beta',
    group_id: 'synthetic-graph-beta',
    source_format: 'docx',
    page_count: 0,
    source_block_count: 8,
    chunk_count: 6,
    parse_status: 'parsed',
    ingest_status: 'completed',
    ingest_error: null,
    unresolved_pages: [],
  },
]

const jobs = [{
  job_id: 'synthetic-job-failed',
  job_type: 'document_ingest',
  document_id: 'synthetic-doc-failed',
  status: 'failed',
  stage: 'ingestion_chunk_failed',
  progress: 100,
  error: '合成入库错误',
}]

test('overview recent documents keeps desktop columns, status, and permission-gated retry actions', () => {
  const writerMarkup = renderToStaticMarkup(React.createElement(OverviewRecentDocuments, {
    documents,
    jobs,
    canWrite: true,
    submittingIds: new Set(),
    onRetry: () => {},
  }))
  const headers = [...writerMarkup.matchAll(/<th\b[^>]*>[\s\S]*?<\/th>/g)]
    .map((match) => visibleText(match[0]))
  assert.deepEqual(headers, ['文档', '语料范围', '格式', '状态', '操作'])
  assert.match(writerMarkup, /class="table-wrap overview-recent-documents"/)
  const writerText = visibleText(writerMarkup)
  assert.match(writerText, /合成舰队手册/)
  assert.match(writerText, /synthetic-corpus-alpha/)
  assert.match(writerText, /PDF · 12 页/)
  assert.match(writerText, /DOCX · 8 个结构块/)
  assert.match(writerText, /处理失败/)
  assert.match(writerText, /已完成/)
  assert.ok(findButton(writerMarkup, '重试写入图谱'))

  const readOnlyMarkup = renderToStaticMarkup(React.createElement(OverviewRecentDocuments, {
    documents,
    jobs,
    canWrite: false,
    submittingIds: new Set(),
    onRetry: () => {},
  }))
  assert.equal(findButton(readOnlyMarkup, '重试写入图谱'), null)
  assert.match(visibleText(readOnlyMarkup), /处理失败/)

  const submittingMarkup = renderToStaticMarkup(React.createElement(OverviewRecentDocuments, {
    documents,
    jobs,
    canWrite: true,
    submittingIds: new Set(['synthetic-doc-failed']),
    onRetry: () => {},
  }))
  const submittingButton = findButton(submittingMarkup, '正在提交…')
  assert.ok(submittingButton)
  assert.match(submittingButton, /\sdisabled(?:=""|=|\s|>)/)
})

test('scrollable recent-document table exposes a labelled keyboard-focusable region only when it overflows', () => {
  assert.equal(dataTableScrollRegionAttributes({
    scrollable: false,
    scrollLabel: '最近文档表格',
    scrollHintId: 'hint-id',
  }), null)
  assert.equal(dataTableScrollRegionAttributes({
    scrollable: true,
    scrollLabel: '',
    scrollHintId: 'hint-id',
  }), null)
  assert.deepEqual(dataTableScrollRegionAttributes({
    scrollable: true,
    scrollLabel: '最近文档表格',
    scrollHintId: 'hint-id',
  }), {
    tabindex: '0',
    role: 'region',
    'aria-label': '最近文档表格',
    'aria-describedby': 'hint-id',
  })
  assert.deepEqual(dataTableScrollRegionAttributes({
    scrollable: true,
    scrollLabel: '最近文档表格',
  }), {
    tabindex: '0',
    role: 'region',
    'aria-label': '最近文档表格',
  })

  assert.match(mainSource, /className="overview-recent-documents"/)
  assert.match(mainSource, /scrollLabel="最近文档表格，可横向滚动查看格式、状态和操作"/)
  assert.match(mainSource, /scrollHint="左右滑动，或聚焦表格后用方向键查看格式、状态与操作"/)
  assert.match(mainSource, /dataTableScrollRegionAttributes\(/)
  assert.match(ruleBodies(stylesSource, '.table-scroll-hint'), /background:\s*#f8faf9;/)
  assert.match(
    ruleBodies(stylesSource, '.overview-recent-documents .openui-table-container:focus-visible'),
    /outline:\s*2px solid var\(--teal\);/,
  )

  const mobile = mediaBlock('(max-width: 760px)')
  assert.match(
    ruleBodies(mobile, '.overview-recent-documents .ops-table .openui-table-head:first-child'),
    /position:\s*static;/,
  )
  assert.match(
    ruleBodies(mobile, '.overview-recent-documents .ops-table .openui-table-cell:first-child'),
    /position:\s*static;/,
  )
  assert.match(ruleBodies(mobile, '.overview-recent-documents .ops-table .openui-table-cell:first-child'), /box-shadow:\s*none;/)
})

test('mobile toast is placed in the sticky sidebar flow below navigation instead of overlaying overview content', () => {
  assert.equal((mainSource.match(/className="toast-region"/g) ?? []).length, 1)
  const sidebarStart = mainSource.indexOf('<aside className="sidebar">')
  const sidebarEnd = mainSource.indexOf('</aside>', sidebarStart)
  const toastStart = mainSource.indexOf('className="toast-region"')
  assert.ok(sidebarStart >= 0 && sidebarEnd > sidebarStart)
  assert.ok(toastStart > sidebarStart && toastStart < sidebarEnd, 'toast should render inside the sidebar')

  const mobile = mediaBlock('(max-width: 760px)')
  const toastRule = ruleBodies(mobile, '.toast-region')
  assert.match(toastRule, /position:\s*static;/)
  assert.match(toastRule, /width:\s*auto;/)
  assert.match(toastRule, /margin:\s*4px 0 8px;/)
  assert.match(ruleBodies(stylesSource, '.toast-region'), /position:\s*fixed;/)
})
