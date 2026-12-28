import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let getWorkspaceCapabilities
let OverviewRecentDocuments
let overviewIngestFailureHint

const mainSource = workspaceSource
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'overview-ingest-failure-test-entrypoint',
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
  ;({ getWorkspaceCapabilities, OverviewRecentDocuments, overviewIngestFailureHint } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function documentFixture(overrides = {}) {
  return {
    document_id: 'doc-1',
    title: 'Synthetic Field Manual',
    file_name: 'manual.pdf',
    corpus_id: 'corpus-1',
    group_id: 'scope-1',
    source_format: 'pdf',
    page_count: 2,
    source_block_count: 0,
    chunk_count: 4,
    parse_status: 'parsed',
    ingest_status: 'not_started',
    ingest_error: null,
    unresolved_pages: [],
    ...overrides,
  }
}

function jobFixture(overrides = {}) {
  return {
    job_id: 'job-1',
    job_type: 'document_ingest',
    document_id: 'doc-1',
    status: 'queued',
    ...overrides,
  }
}

function renderDocuments({
  documents = [documentFixture()],
  jobs = [],
  canWrite = false,
  submittingIds = new Set(),
} = {}) {
  return renderToStaticMarkup(React.createElement(OverviewRecentDocuments, {
    documents,
    jobs,
    canWrite,
    submittingIds,
    loading: false,
    onRetry: () => {},
  }))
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

function isDisabled(button) {
  return /\sdisabled(?:=""|=|\s|>)/.test(button)
}

test('normal pending documents stay pending without a failure count or retry action', () => {
  const html = renderDocuments({ canWrite: true })
  const text = visibleText(html)

  assert.match(text, /待入图谱/)
  assert.doesNotMatch(text, /处理失败|重试写入图谱/)
  assert.equal(findButton(html, '重试写入图谱'), null)
})

test('failed ingestion shows failed state and a writable retry action', () => {
  const html = renderDocuments({
    documents: [documentFixture({ ingest_status: 'failed', ingest_error: 'Synthetic failure' })],
    canWrite: true,
  })
  const text = visibleText(html)
  const retry = findButton(html, '重试写入图谱')

  assert.match(text, /处理失败/)
  assert.match(html, /openui-tag-danger/)
  assert.ok(retry, 'writable failure should expose retry')
  assert.equal(isDisabled(retry), false)
  assert.doesNotMatch(text, /待入图谱/)
})

test('role capabilities gate failure retry while keeping failure state visible', () => {
  for (const roles of [[], ['read_only'], ['reviewer'], ['read_only', 'reviewer']]) {
    const html = renderDocuments({
      documents: [documentFixture({ ingest_status: 'failed' })],
      canWrite: getWorkspaceCapabilities(roles).documentWrites,
    })
    const text = visibleText(html)

    assert.match(text, /处理失败/, JSON.stringify(roles))
    assert.equal(findButton(html, '重试写入图谱'), null, JSON.stringify(roles))
    assert.doesNotMatch(text, /重试写入图谱/, JSON.stringify(roles))
  }
  for (const roles of [['data_preparer'], ['data_admin'], ['system_admin']]) {
    const html = renderDocuments({
      documents: [documentFixture({ ingest_status: 'failed' })],
      canWrite: getWorkspaceCapabilities(roles).documentWrites,
    })
    assert.ok(findButton(html, '重试写入图谱'), JSON.stringify(roles))
  }
})

test('failed ingestion metric hint follows document write capability by role', () => {
  for (const roles of [[], ['read_only'], ['reviewer'], ['read_only', 'reviewer']]) {
    assert.equal(
      overviewIngestFailureHint(getWorkspaceCapabilities(roles)),
      '查看失败详情',
      JSON.stringify(roles),
    )
  }
  for (const roles of [['data_preparer'], ['data_admin'], ['system_admin']]) {
    assert.equal(
      overviewIngestFailureHint(getWorkspaceCapabilities(roles)),
      '打开文档处理并重试',
      JSON.stringify(roles),
    )
  }
})

test('failed documents with unresolved pages remain retryable under existing confirmation flow', () => {
  const html = renderDocuments({
    documents: [documentFixture({ ingest_status: 'failed', unresolved_pages: [2, 4] })],
    canWrite: true,
  })
  assert.ok(findButton(html, '重试写入图谱'))
})

test('already active ingestion takes precedence over stale failure state and hides retry', () => {
  for (const status of ['queued', 'running', 'retry_wait']) {
    const html = renderDocuments({
      documents: [documentFixture({ ingest_status: 'failed' })],
      jobs: [jobFixture({ status })],
      canWrite: true,
    })
    const text = visibleText(html)

    assert.equal(findButton(html, '重试写入图谱'), null, status)
    assert.doesNotMatch(text, /处理失败/, status)
    if (status === 'queued') assert.match(text, /排队中/, status)
    if (status === 'running') assert.match(text, /处理中/, status)
    if (status === 'retry_wait') assert.match(text, /等待重试/, status)
  }
})

test('cancelled job history does not change failed document state or block retry', () => {
  const html = renderDocuments({
    documents: [documentFixture({ ingest_status: 'failed', ingest_error: 'Ingestion cancelled by user' })],
    jobs: [jobFixture({ status: 'cancelled' })],
    canWrite: true,
  })
  const text = visibleText(html)

  assert.match(text, /处理失败/)
  assert.doesNotMatch(text, /已取消/)
  assert.ok(findButton(html, '重试写入图谱'))
})

test('submitting retry uses the existing disabled progress label', () => {
  const html = renderDocuments({
    documents: [documentFixture({ ingest_status: 'failed' })],
    canWrite: true,
    submittingIds: new Set(['doc-1']),
  })
  const submit = findButton(html, '正在提交…')

  assert.ok(submit)
  assert.equal(isDisabled(submit), true)
  assert.equal(findButton(html, '重试写入图谱'), null)
})

test('overview counts failed documents separately, scopes documents, and reuses ingestDocument', () => {
  const overviewStart = mainSource.indexOf('  function renderOverview()')
  const overviewEnd = mainSource.indexOf('  function renderScenarios()', overviewStart)
  assert.ok(overviewStart >= 0 && overviewEnd > overviewStart)
  const overview = mainSource.slice(overviewStart, overviewEnd)

  assert.match(overview, /const capabilities = getWorkspaceCapabilities\(identity\?\.roles \?\? \[\]\)/)
  assert.match(overview, /const scopedDocuments = filterScopedDocuments\(documents, identity\)/)
  assert.match(overview, /documents: scopedDocuments/)
  assert.match(overview, /queue\.documentsFailedIngestion > 0/)
  assert.match(overview, /metric metric-action metric-danger/)
  assert.match(overview, /入库失败文档/)
  assert.match(overview, /<strong>\{queue\.documentsFailedIngestion\}<\/strong>/)
  assert.match(overview, /<small>\{overviewIngestFailureHint\(capabilities\)\}<\/small>/)
  assert.match(overview, /canWrite=\{capabilities\.documentWrites\}/)
  assert.match(overview, /onRetry=\{ingestDocument\}/)
  assert.match(overview, /submittingIds=\{ingestSubmittingIds\}/)
  assert.match(overview, /<OverviewRecentDocuments/)

  const ingestStart = mainSource.indexOf('  async function ingestDocument(document) {')
  const ingestEnd = mainSource.indexOf('  async function refreshGenerationTasks()', ingestStart)
  assert.ok(ingestStart >= 0 && ingestEnd > ingestStart)
  const ingestBody = mainSource.slice(ingestStart, ingestEnd)
  assert.match(ingestBody, /window\.confirm\(/)
  assert.match(ingestBody, /allowUnresolved/)
  assert.match(ingestBody, /isCurrentSessionEpoch\(/)
  assert.match(ingestBody, /trackJob\(accepted/)
  assert.match(ingestBody, /makeIdempotencyKey\(`ingest-\$\{document\.document_id\}`\)/)
  assert.doesNotMatch(mainSource, /documentsApi\.retry/)
})

test('failure metric uses red state and overview metric layout stays responsive', () => {
  assert.match(
    stylesSource,
    /\.metric-action\.metric-danger\s*\{[^}]*border-color:[^}]*background:/s,
  )
  assert.match(
    stylesSource,
    /\.metric-action\.metric-danger > span > svg,\s*\.metric-action\.metric-danger strong\s*\{[^}]*color:\s*var\(--red\);/s,
  )
  const mobile = stylesSource.slice(stylesSource.indexOf('@media (max-width: 1050px)'))
  assert.match(
    mobile,
    /\.metric-grid\.overview-metrics\s*\{[^}]*grid-template-columns:\s*repeat\(2,\s*minmax\(0,\s*1fr\)\);/s,
  )
})
