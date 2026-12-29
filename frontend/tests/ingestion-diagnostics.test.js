import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  formatIngestionDiagnosticCopyText,
  normalizeIngestionDiagnostic,
  parseIngestionErrorText,
  resolveIngestionDiagnostic,
} from '../src/ingestion-diagnostics.js'

const RAW_PROVIDER_MARKER = 'RAW_PROVIDER_RESPONSE_MARKER'
const USER_TEXT_MARKER = 'SYNTHETIC_USER_DOCUMENT_TEXT'
const SECRET_MARKER = 'sk-synthetic-secret-marker'
const URL_MARKER = 'https://secret.example.invalid/private'

let vite
let IngestionFailureDiagnostics
let DocumentListRow

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'ingestion-diagnostics-test-entrypoint',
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
  ;({ IngestionFailureDiagnostics } = await vite.ssrLoadModule('/src/IngestionFailureDiagnostics.jsx'))
  ;({ DocumentListRow } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim()
}

test('parses sanitized ingestion error text and ignores unlocalized raw summary', () => {
  const diagnostic = parseIngestionErrorText(
    'Graphiti ingestion failed [INGEST_MODEL_RESPONSE_INVALID] '
    + '(stage=validation; retryable=no; document=doc-1; chunk=synthetic:doc-1:1; pages=2-2): '
    + `${RAW_PROVIDER_MARKER} ${USER_TEXT_MARKER}. Guidance: ${SECRET_MARKER} ${URL_MARKER}`,
  )

  assert.ok(diagnostic)
  assert.equal(diagnostic.code, 'INGEST_MODEL_RESPONSE_INVALID')
  assert.equal(diagnostic.stage, 'validation')
  assert.equal(diagnostic.stageLabel, '模型输出校验')
  assert.equal(diagnostic.retryable, false)
  assert.equal(diagnostic.retryLabel, '确定性失败，不会自动重试')
  assert.equal(diagnostic.documentId, 'doc-1')
  assert.equal(diagnostic.chunkId, 'synthetic:doc-1:1')
  assert.equal(diagnostic.pageStart, 2)
  assert.equal(diagnostic.pageEnd, 2)
  assert.match(diagnostic.summary, /模型返回结构/)
  assert.match(diagnostic.guidance, /结构化输出/)
  for (const forbidden of [RAW_PROVIDER_MARKER, USER_TEXT_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(JSON.stringify(diagnostic).includes(forbidden), false)
  }
})

test('normalizes structured diagnostics and rejects unsafe identifiers', () => {
  const diagnostic = normalizeIngestionDiagnostic({
    code: 'INGEST_MODEL_UNAVAILABLE',
    stage: 'extraction',
    retryable: true,
    summary: `${RAW_PROVIDER_MARKER} ${URL_MARKER}`,
    guidance: `${SECRET_MARKER} ${USER_TEXT_MARKER}`,
    document_id: `doc-1 ${USER_TEXT_MARKER}`,
    chunk_id: 'safe-chunk:1',
    page_start: 3,
    page_end: 1,
  })

  assert.ok(diagnostic)
  assert.equal(diagnostic.code, 'INGEST_MODEL_UNAVAILABLE')
  assert.equal(diagnostic.stageLabel, '图谱抽取')
  assert.equal(diagnostic.retryLabel, '可重试的临时失败')
  assert.equal(diagnostic.documentId, '')
  assert.equal(diagnostic.chunkId, 'safe-chunk:1')
  assert.equal(diagnostic.pageStart, null)
  assert.equal(diagnostic.pageEnd, null)
  assert.equal(JSON.stringify(diagnostic).includes(RAW_PROVIDER_MARKER), false)
  assert.equal(JSON.stringify(diagnostic).includes(SECRET_MARKER), false)
  assert.equal(JSON.stringify(diagnostic).includes(URL_MARKER), false)
})

test('unknown codes use generic guidance without echoing server text', () => {
  const diagnostic = normalizeIngestionDiagnostic({
    code: 'INGEST_FUTURE_UNKNOWN',
    stage: 'validation',
    retryable: false,
    summary: `${RAW_PROVIDER_MARKER} ${URL_MARKER}`,
    guidance: `${SECRET_MARKER} ${USER_TEXT_MARKER}`,
  })

  assert.ok(diagnostic)
  assert.equal(diagnostic.code, 'INGEST_FUTURE_UNKNOWN')
  assert.match(diagnostic.summary, /未分类的错误码/)
  assert.match(diagnostic.guidance, /处理记录日志/)
  for (const forbidden of [RAW_PROVIDER_MARKER, USER_TEXT_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(JSON.stringify(diagnostic).includes(forbidden), false)
  }
})

test('resolves diagnostic from job error, document diagnostic, or legacy errors', () => {
  const fromJob = resolveIngestionDiagnostic({
    document: {
      document_id: 'doc-1',
      ingest_diagnostic: {
        code: 'INGEST_NO_CHUNKS',
        stage: 'preflight',
        retryable: false,
        document_id: 'doc-1',
      },
    },
    job: {
      document_id: 'doc-1',
      error: 'Graphiti ingestion failed [INGEST_MODEL_RESPONSE_INVALID] '
        + '(stage=validation; retryable=no; document=doc-1; chunk=chunk-1; pages=2-2): hidden. '
        + 'Guidance: hidden.',
    },
  })
  const fromDocument = resolveIngestionDiagnostic({
    document: {
      document_id: 'doc-2',
      ingest_diagnostic: {
        code: 'INGEST_NO_CHUNKS',
        stage: 'preflight',
        retryable: false,
        document_id: 'doc-2',
      },
      ingest_error: 'Graphiti ingestion failed [INGEST_DOCUMENT_NOT_READY] '
        + '(stage=preflight; retryable=no): hidden. Guidance: hidden.',
    },
    job: null,
  })

  assert.equal(fromJob.code, 'INGEST_MODEL_RESPONSE_INVALID')
  assert.equal(fromJob.chunkId, 'chunk-1')
  assert.equal(fromDocument.code, 'INGEST_NO_CHUNKS')
  assert.equal(fromDocument.documentId, 'doc-2')
  assert.equal(resolveIngestionDiagnostic({
    document: { document_id: 'doc-3', ingest_error: 'Ingestion cancelled by user' },
    job: { document_id: 'doc-3', error: 'Cancelled by user' },
  }), null)
})

test('copy text contains only sanitized stage, location, code, and guidance', () => {
  const diagnostic = parseIngestionErrorText(
    'Graphiti ingestion failed [INGEST_PROVENANCE_CONFLICT] '
    + '(stage=provenance; retryable=no; document=doc-1; chunk=synthetic:doc-1:1; pages=2-2): '
    + `${RAW_PROVIDER_MARKER}. Guidance: ${URL_MARKER}`,
  )
  const text = formatIngestionDiagnosticCopyText(diagnostic, {
    jobId: 'job-1',
    documentId: 'doc-1',
    rawProviderResponse: RAW_PROVIDER_MARKER,
    userText: USER_TEXT_MARKER,
  })

  assert.match(text, /错误码: INGEST_PROVENANCE_CONFLICT/)
  assert.match(text, /失败阶段: 来源一致性校验/)
  assert.match(text, /文档: doc-1/)
  assert.match(text, /分块: synthetic:doc-1:1/)
  assert.match(text, /第 2-2 页/)
  assert.match(text, /作业: job-1/)
  assert.match(text, /处理建议:/)
  for (const forbidden of [RAW_PROVIDER_MARKER, USER_TEXT_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(text.includes(forbidden), false)
  }
})

test('diagnostics component renders stage, document/chunk, code, retry state, and copy action', () => {
  const markup = renderToStaticMarkup(React.createElement(IngestionFailureDiagnostics, {
    diagnostic: {
      code: 'INGEST_MODEL_RESPONSE_INVALID',
      stage: 'validation',
      retryable: false,
      document_id: 'doc-1',
      chunk_id: 'synthetic:doc-1:1',
      page_start: 2,
      page_end: 2,
    },
    documentId: 'doc-1',
    jobId: 'job-1',
  }))
  const text = visibleText(markup)

  assert.match(markup, /aria-label="图谱入库失败诊断"/)
  assert.match(text, /INGEST_MODEL_RESPONSE_INVALID/)
  assert.match(text, /确定性失败，不会自动重试/)
  assert.match(text, /失败阶段/)
  assert.match(text, /模型输出校验/)
  assert.match(text, /文档/)
  assert.match(text, /doc-1/)
  assert.match(text, /分块/)
  assert.match(text, /synthetic:doc-1:1/)
  assert.match(text, /第 2-2 页/)
  assert.match(text, /处理建议/)
  assert.match(text, /复制诊断/)
  assert.doesNotMatch(text, /RAW_PROVIDER|SYNTHETIC_USER|sk-synthetic/)
})

function renderDocumentRow({ document, jobs = [] }) {
  return renderToStaticMarkup(React.createElement(
    'table',
    null,
    React.createElement(
      'tbody',
      null,
      React.createElement(DocumentListRow, {
        document,
        jobs,
        canWrite: true,
        submitting: false,
        onOpenDetails: () => {},
        onIngest: () => {},
        onCancelJob: () => {},
      }),
    ),
  ))
}

test('document row shows failed ingestion diagnostics and keeps legacy errors visible', () => {
  const failedMarkup = renderDocumentRow({
    document: {
      document_id: 'doc-1',
      title: 'Synthetic document',
      file_name: 'doc-1.pdf',
      file_sha256: 'a'.repeat(64),
      corpus_id: 'synthetic-corpus',
      group_id: 'synthetic-graph',
      source_format: 'pdf',
      page_count: 2,
      source_block_count: 0,
      chunk_count: 2,
      parse_status: 'parsed',
      ingest_status: 'failed',
      ingest_error: 'Graphiti ingestion failed [INGEST_MODEL_RESPONSE_INVALID] '
        + '(stage=validation; retryable=no; document=doc-1; chunk=synthetic:doc-1:1; pages=2-2): '
        + `${RAW_PROVIDER_MARKER}. Guidance: ${URL_MARKER}`,
      ingest_diagnostic: {
        code: 'INGEST_MODEL_RESPONSE_INVALID',
        stage: 'validation',
        retryable: false,
        document_id: 'doc-1',
        chunk_id: 'synthetic:doc-1:1',
        page_start: 2,
        page_end: 2,
        summary: `${RAW_PROVIDER_MARKER} ${USER_TEXT_MARKER}`,
        guidance: `${SECRET_MARKER} ${URL_MARKER}`,
      },
      unresolved_pages: [],
    },
    jobs: [{
      job_id: 'job-failed',
      job_type: 'document_ingest',
      document_id: 'doc-1',
      status: 'failed',
      progress: 50,
      error: 'Graphiti ingestion failed [INGEST_MODEL_RESPONSE_INVALID] '
        + '(stage=validation; retryable=no; document=doc-1; chunk=synthetic:doc-1:1; pages=2-2): '
        + `${RAW_PROVIDER_MARKER}. Guidance: ${URL_MARKER}`,
    }],
  })
  const failedText = visibleText(failedMarkup)
  assert.match(failedText, /INGEST_MODEL_RESPONSE_INVALID/)
  assert.match(failedText, /模型输出校验/)
  assert.match(failedText, /synthetic:doc-1:1/)
  assert.match(failedText, /第 2-2 页/)
  assert.match(failedText, /复制诊断/)
  assert.match(failedText, /查看处理记录/)
  assert.match(failedText, /查看日志/)
  for (const forbidden of [RAW_PROVIDER_MARKER, USER_TEXT_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(failedText.includes(forbidden), false)
  }

  const legacyMarkup = renderDocumentRow({
    document: {
      document_id: 'doc-legacy',
      title: '',
      file_name: 'legacy.pdf',
      file_sha256: 'b'.repeat(64),
      corpus_id: 'synthetic-corpus',
      group_id: 'synthetic-graph',
      source_format: 'pdf',
      page_count: 1,
      source_block_count: 0,
      chunk_count: 1,
      parse_status: 'parsed',
      ingest_status: 'failed',
      ingest_error: 'worker warning',
      unresolved_pages: [],
    },
    jobs: [],
  })
  assert.match(visibleText(legacyMarkup), /图谱入库失败/)
  assert.doesNotMatch(visibleText(legacyMarkup), /worker warning/)
})

test('active retry progress shows diagnostics parsed from job error without raw provider text', () => {
  const markup = renderDocumentRow({
    document: {
      document_id: 'doc-retry',
      title: 'Retry document',
      file_name: 'retry.pdf',
      file_sha256: 'c'.repeat(64),
      corpus_id: 'synthetic-corpus',
      group_id: 'synthetic-graph',
      source_format: 'pdf',
      page_count: 1,
      source_block_count: 0,
      chunk_count: 1,
      parse_status: 'parsed',
      ingest_status: 'processing',
      ingest_error: null,
      unresolved_pages: [],
    },
    jobs: [{
      job_id: 'job-retry',
      job_type: 'document_ingest',
      document_id: 'doc-retry',
      status: 'retry_wait',
      progress: 10,
      stage: 'ingesting',
      error: 'Graphiti ingestion failed [INGEST_MODEL_UNAVAILABLE] '
        + '(stage=extraction; retryable=yes; document=doc-retry; chunk=chunk-retry; pages=1-1): '
        + `${RAW_PROVIDER_MARKER} ${URL_MARKER}. Guidance: ${SECRET_MARKER}`,
    }],
  })
  const text = visibleText(markup)

  assert.match(text, /可重试的临时失败/)
  assert.match(text, /图谱抽取/)
  assert.match(text, /chunk-retry/)
  assert.match(text, /第 1-1 页/)
  assert.match(text, /复制诊断/)
  assert.match(text, /查看处理记录/)
  assert.match(text, /查看日志/)
  for (const forbidden of [RAW_PROVIDER_MARKER, SECRET_MARKER, URL_MARKER]) {
    assert.equal(text.includes(forbidden), false)
  }
})

test('stale failed terminal jobs do not override current document diagnostics or completed state', () => {
  const baseDocument = {
    title: 'Synthetic document',
    file_name: 'doc.pdf',
    file_sha256: 'd'.repeat(64),
    corpus_id: 'synthetic-corpus',
    group_id: 'synthetic-graph',
    source_format: 'pdf',
    page_count: 1,
    source_block_count: 0,
    chunk_count: 1,
    parse_status: 'parsed',
    unresolved_pages: [],
  }
  const oldFailedJob = {
    job_id: 'job-old-failed',
    job_type: 'document_ingest',
    document_id: 'doc-completed',
    status: 'failed',
    progress: 20,
    error: 'Graphiti ingestion failed [INGEST_MODEL_RESPONSE_INVALID] '
      + '(stage=validation; retryable=no; document=doc-completed): old failure. Guidance: old.',
  }

  const completedMarkup = renderDocumentRow({
    document: {
      ...baseDocument,
      document_id: 'doc-completed',
      ingest_status: 'completed',
      ingest_error: null,
      ingest_diagnostic: null,
    },
    jobs: [oldFailedJob],
  })
  const completedText = visibleText(completedMarkup)
  assert.match(completedText, /已完成/)
  assert.doesNotMatch(completedText, /INGEST_MODEL_RESPONSE_INVALID/)
  assert.doesNotMatch(completedText, /old failure/)
  assert.doesNotMatch(completedText, /图谱入库失败诊断/)

  const failedMarkup = renderDocumentRow({
    document: {
      ...baseDocument,
      document_id: 'doc-failed',
      ingest_status: 'failed',
      ingest_error: 'Graphiti ingestion failed [INGEST_SOURCE_SNAPSHOT_MISMATCH] '
        + '(stage=source_validation; retryable=no; document=doc-failed): current failure. Guidance: current.',
      ingest_diagnostic: {
        code: 'INGEST_SOURCE_SNAPSHOT_MISMATCH',
        stage: 'source_validation',
        retryable: false,
        document_id: 'doc-failed',
      },
    },
    jobs: [{ ...oldFailedJob, document_id: 'doc-failed' }],
  })
  const failedText = visibleText(failedMarkup)
  assert.match(failedText, /INGEST_SOURCE_SNAPSHOT_MISMATCH/)
  assert.match(failedText, /来源校验/)
  assert.doesNotMatch(failedText, /INGEST_MODEL_RESPONSE_INVALID/)

  const legacyFailedMarkup = renderDocumentRow({
    document: {
      ...baseDocument,
      document_id: 'doc-failed',
      ingest_status: 'failed',
      ingest_error: 'worker warning',
      ingest_diagnostic: null,
    },
    jobs: [{ ...oldFailedJob, document_id: 'doc-failed' }],
  })
  const legacyFailedText = visibleText(legacyFailedMarkup)
  assert.match(legacyFailedText, /图谱入库失败/)
  assert.doesNotMatch(legacyFailedText, /worker warning/)
  assert.doesNotMatch(legacyFailedText, /INGEST_MODEL_RESPONSE_INVALID/)

  const preflightMarkup = renderDocumentRow({
    document: {
      ...baseDocument,
      document_id: 'doc-preflight',
      ingest_status: 'not_started',
      ingest_error: null,
      ingest_diagnostic: null,
    },
    jobs: [{
      job_id: 'job-preflight-failed',
      job_type: 'document_ingest',
      document_id: 'doc-preflight',
      status: 'failed',
      progress: 0,
      error: 'Graphiti ingestion failed [INGEST_DOCUMENT_NOT_READY] '
        + '(stage=preflight; retryable=no; document=doc-preflight): preflight failure. Guidance: preflight.',
    }],
  })
  const preflightText = visibleText(preflightMarkup)
  assert.match(preflightText, /INGEST_DOCUMENT_NOT_READY/)
  assert.match(preflightText, /入图前检查/)
})
