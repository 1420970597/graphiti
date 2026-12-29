import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let DocumentListRow

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'document-list-row-test-entrypoint',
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
  ;({ DocumentListRow } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function documentFixture(overrides = {}) {
  return {
    document_id: 'doc-1',
    title: '',
    file_name: 'fleet-guide.pdf',
    file_sha256: 'a'.repeat(64),
    corpus_id: 'corpus-1',
    group_id: 'group-1',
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
    progress: 0,
    stage: 'document_ingestion',
    error: null,
    ...overrides,
  }
}

function renderRow({
  document = documentFixture(),
  jobs = [],
  canWrite = true,
  submitting = false,
} = {}) {
  return renderToStaticMarkup(React.createElement(
    'table',
    null,
    React.createElement(
      'tbody',
      null,
      React.createElement(DocumentListRow, {
        document,
        jobs,
        canWrite,
        submitting,
        onOpenDetails: () => {},
        onIngest: () => {},
        onCancelJob: () => {},
      }),
    ),
  ))
}

function cells(markup) {
  return [...markup.matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)].map((match) => match[1])
}

function titleCell(markup) {
  return cells(markup)[0] ?? ''
}

function statusCell(markup) {
  return cells(markup)[4] ?? ''
}

function actionsCell(markup) {
  return cells(markup)[5] ?? ''
}

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/\s+/g, ' ')
    .trim()
}

function countOccurrences(text, needle) {
  return text.split(needle).length - 1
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

test('active ingest job shows one status and keeps progress, cancellation, unresolved pages, errors, and events', () => {
  const html = renderRow({
    document: documentFixture({
      ingest_status: 'processing',
      unresolved_pages: [2, 5],
      ingest_error: 'worker warning',
    }),
    jobs: [jobFixture({ status: 'queued', progress: 0, stage: 'document_ingestion' })],
    canWrite: true,
  })
  const status = statusCell(html)
  const actions = actionsCell(html)
  const text = visibleText(status)

  assert.equal(countOccurrences(text, '排队中'), 1, 'queued status must render once')
  assert.doesNotMatch(text, /处理中/, 'document status must not duplicate the active job status')
  assert.match(status, /class="job-progress"/)
  assert.match(status, /<progress[^>]*value="0"/)
  assert.match(text, /2 页待识别/)
  assert.match(text, /图谱入库失败/)
  assert.doesNotMatch(text, /worker warning/)
  assert.match(text, /处理记录/)
  assert.ok(findButton(status, '取消任务'), 'writers should be able to cancel active ingestion')
  assert.equal(findButton(actions, '写入图谱'), null)
  assert.ok(findButton(actions, '查看详情'))
})

test('unknown document status and job stage render Chinese fallback labels without raw values', () => {
  const unknownStatusMarkup = renderRow({
    document: documentFixture({
      parse_status: 'synthetic_unknown_parse_status',
      ingest_status: 'not_started',
    }),
    jobs: [],
  })
  const unknownStatusText = visibleText(statusCell(unknownStatusMarkup))
  assert.match(unknownStatusText, /状态待确认/)
  assert.doesNotMatch(unknownStatusText, /synthetic_unknown_parse_status/)

  const prototypeStatusMarkup = renderRow({
    document: documentFixture({
      parse_status: 'toString',
      ingest_status: 'not_started',
    }),
    jobs: [],
  })
  const prototypeStatusText = visibleText(statusCell(prototypeStatusMarkup))
  assert.match(prototypeStatusText, /状态待确认/)
  assert.doesNotMatch(prototypeStatusText, /toString/)

  const unknownStageMarkup = renderRow({
    document: documentFixture({ ingest_status: 'processing' }),
    jobs: [jobFixture({
      status: 'queued',
      stage: 'synthetic_unknown_job_stage',
    })],
    canWrite: true,
  })
  const unknownStageText = visibleText(statusCell(unknownStageMarkup))
  assert.match(unknownStageText, /阶段待确认/)
  assert.doesNotMatch(unknownStageText, /synthetic_unknown_job_stage/)

  const prototypeStageMarkup = renderRow({
    document: documentFixture({ ingest_status: 'processing' }),
    jobs: [jobFixture({
      status: 'queued',
      stage: 'constructor',
    })],
    canWrite: true,
  })
  const prototypeStageText = visibleText(statusCell(prototypeStageMarkup))
  assert.match(prototypeStageText, /阶段待确认/)
  assert.doesNotMatch(prototypeStageText, /constructor/)
})

test('read-only viewers see active progress and history without cancel or submit controls', () => {
  const html = renderRow({
    document: documentFixture({ ingest_status: 'processing' }),
    jobs: [jobFixture({ status: 'running', progress: 40, stage: 'ingesting' })],
    canWrite: false,
  })
  const status = statusCell(html)
  const actions = actionsCell(html)
  const text = visibleText(status)

  assert.equal(countOccurrences(text, '处理中'), 1)
  assert.match(status, /class="job-progress"/)
  assert.match(status, /<progress[^>]*value="40"/)
  assert.match(text, /处理记录/)
  assert.equal(findButton(status, '取消任务'), null)
  assert.equal(findButton(actions, '写入图谱'), null)
  assert.ok(findButton(actions, '查看详情'))
})

test('active retry_wait job is preferred over earlier terminal history', () => {
  const jobs = [
    jobFixture({
      job_id: 'job-old-failed',
      status: 'failed',
      progress: 100,
      stage: 'ingesting',
      error: 'old failure',
    }),
    jobFixture({
      job_id: 'job-active-retry',
      status: 'retry_wait',
      progress: 30,
      stage: 'ingesting',
    }),
  ]
  const html = renderRow({
    document: documentFixture({ ingest_status: 'processing' }),
    jobs,
    canWrite: true,
  })
  const status = statusCell(html)
  const actions = actionsCell(html)
  const text = visibleText(status)

  assert.equal(countOccurrences(text, '等待重试'), 1)
  assert.doesNotMatch(text, /处理失败/, 'stale terminal job status must not replace active progress')
  assert.doesNotMatch(text, /old failure/)
  assert.match(status, /<progress[^>]*value="30"/)
  assert.ok(findButton(status, '取消任务'))
  assert.equal(findButton(actions, '写入图谱'), null)
})

test('stale terminal job before an active queued job cannot hide progress or duplicate queued status', () => {
  const terminalCases = [
    { status: 'failed', label: '处理失败' },
    { status: 'cancelled', label: '已取消' },
    { status: 'succeeded', label: '已完成' },
  ]
  for (const terminalCase of terminalCases) {
    const jobs = [
      jobFixture({
        job_id: `job-old-${terminalCase.status}`,
        status: terminalCase.status,
        progress: 100,
        stage: 'completed',
        error: terminalCase.status === 'failed' ? 'old failure' : null,
      }),
      jobFixture({
        job_id: 'job-active-queued',
        status: 'queued',
        progress: 0,
        stage: 'document_ingestion',
      }),
    ]
    const html = renderRow({
      document: documentFixture({ ingest_status: 'processing' }),
      jobs,
      canWrite: true,
    })
    const status = statusCell(html)
    const actions = actionsCell(html)
    const text = visibleText(status)

    assert.equal(countOccurrences(text, '排队中'), 1, terminalCase.status)
    assert.doesNotMatch(text, new RegExp(terminalCase.label), terminalCase.status)
    assert.doesNotMatch(text, /old failure/, terminalCase.status)
    assert.match(status, /<progress[^>]*value="0"/, terminalCase.status)
    assert.ok(findButton(status, '取消任务'), terminalCase.status)
    assert.equal(findButton(actions, '写入图谱'), null, terminalCase.status)
  }
})

test('terminal history does not block retry or masquerade as current document status', () => {
  const cases = [
    {
      name: 'cancelled history with failed document',
      document: documentFixture({
        ingest_status: 'failed',
        ingest_error: 'Ingestion cancelled by user',
      }),
      job: jobFixture({ status: 'cancelled', progress: 20, error: 'Cancelled by user' }),
      expectedStatus: '处理失败',
      forbiddenStatus: '已取消',
    },
    {
      name: 'succeeded history with not_started document',
      document: documentFixture({ ingest_status: 'not_started' }),
      job: jobFixture({ status: 'succeeded', progress: 100, stage: 'completed' }),
      expectedStatus: '待入图谱',
      forbiddenStatus: '已完成',
    },
    {
      name: 'failed history with not_started document',
      document: documentFixture({ ingest_status: 'not_started' }),
      job: jobFixture({ status: 'failed', progress: 100, error: 'old failure' }),
      expectedStatus: '待入图谱',
      forbiddenStatus: '处理失败',
    },
  ]
  for (const scenario of cases) {
    const html = renderRow({
      document: scenario.document,
      jobs: [scenario.job],
      canWrite: true,
    })
    const status = statusCell(html)
    const actions = actionsCell(html)
    const text = visibleText(status)

    assert.match(text, new RegExp(scenario.expectedStatus), scenario.name)
    assert.doesNotMatch(text, new RegExp(scenario.forbiddenStatus), scenario.name)
    assert.doesNotMatch(status, /class="job-progress"/, scenario.name)
    assert.match(text, /处理记录/, scenario.name)
    const submit = findButton(actions, '写入图谱')
    assert.ok(submit, scenario.name)
    assert.equal(isDisabled(submit), false, scenario.name)
    assert.ok(findButton(actions, '查看详情'), scenario.name)
  }
})

test('submit action is limited to writable parsed not_started or failed documents without active ingestion', () => {
  const cases = [
    {
      name: 'parsed not_started writer',
      document: { parse_status: 'parsed', ingest_status: 'not_started' },
      canWrite: true,
      expected: true,
    },
    {
      name: 'parsed failed writer',
      document: { parse_status: 'parsed', ingest_status: 'failed' },
      canWrite: true,
      expected: true,
    },
    {
      name: 'parsed processing writer',
      document: { parse_status: 'parsed', ingest_status: 'processing' },
      canWrite: true,
      expected: false,
    },
    {
      name: 'parsed completed writer',
      document: { parse_status: 'parsed', ingest_status: 'completed' },
      canWrite: true,
      expected: false,
    },
    {
      name: 'unparsed writer',
      document: { parse_status: 'pending', ingest_status: 'not_started' },
      canWrite: true,
      expected: false,
    },
    {
      name: 'parse failed writer',
      document: { parse_status: 'failed', ingest_status: 'not_started' },
      canWrite: true,
      expected: false,
    },
    {
      name: 'read only parsed not_started',
      document: { parse_status: 'parsed', ingest_status: 'not_started' },
      canWrite: false,
      expected: false,
    },
    {
      name: 'read only parsed failed',
      document: { parse_status: 'parsed', ingest_status: 'failed' },
      canWrite: false,
      expected: false,
    },
  ]
  for (const scenario of cases) {
    const html = renderRow({
      document: documentFixture(scenario.document),
      jobs: [],
      canWrite: scenario.canWrite,
    })
    const actions = actionsCell(html)
    const submit = findButton(actions, '写入图谱')

    assert.equal(Boolean(submit), scenario.expected, scenario.name)
    assert.ok(findButton(actions, '查看详情'), scenario.name)
  }
})

test('submitting state keeps the ingest action disabled and labelled in progress', () => {
  const html = renderRow({
    document: documentFixture({ ingest_status: 'failed' }),
    jobs: [jobFixture({ status: 'cancelled' })],
    canWrite: true,
    submitting: true,
  })
  const actions = actionsCell(html)
  const submit = findButton(actions, '正在提交…')

  assert.ok(submit)
  assert.equal(isDisabled(submit), true)
  assert.equal(findButton(actions, '写入图谱'), null)
  assert.match(visibleText(statusCell(html)), /处理记录/)
})

test('unresolved pages stay visible and writable documents keep the existing ingest action', () => {
  const html = renderRow({
    document: documentFixture({ unresolved_pages: [3, 4] }),
    jobs: [],
    canWrite: true,
  })

  assert.match(visibleText(statusCell(html)), /2 页待识别/)
  assert.ok(findButton(actionsCell(html), '写入图谱'))
})

test('active ingest lookup is scoped to the current document and document_ingest job type', () => {
  const jobs = [
    jobFixture({
      job_id: 'job-other-doc',
      document_id: 'doc-2',
      status: 'running',
      progress: 55,
    }),
    jobFixture({
      job_id: 'job-page-enrichment',
      document_id: 'doc-1',
      job_type: 'page_enrichment',
      status: 'running',
      progress: 60,
    }),
    jobFixture({
      job_id: 'job-generation',
      document_id: 'doc-1',
      job_type: 'dataset_generation',
      status: 'running',
      progress: 70,
    }),
    jobFixture({
      job_id: 'job-old-doc-1',
      document_id: 'doc-1',
      status: 'failed',
      progress: 100,
      error: 'old doc failure',
    }),
  ]
  const html = renderRow({
    document: documentFixture({ document_id: 'doc-1' }),
    jobs,
    canWrite: true,
  })
  const status = statusCell(html)
  const actions = actionsCell(html)

  assert.doesNotMatch(status, /class="job-progress"/)
  assert.doesNotMatch(visibleText(status), /处理中|old doc failure/)
  assert.match(visibleText(status), /处理记录/)
  const submit = findButton(actions, '写入图谱')
  assert.ok(submit)
  assert.equal(isDisabled(submit), false)

  const otherHtml = renderRow({
    document: documentFixture({ document_id: 'doc-2', ingest_status: 'processing' }),
    jobs,
    canWrite: true,
  })
  const otherStatus = statusCell(otherHtml)

  assert.match(otherStatus, /class="job-progress"/)
  assert.equal(countOccurrences(visibleText(otherStatus), '处理中'), 1)
  assert.match(otherStatus, /<progress[^>]*value="55"/)
  assert.equal(findButton(actionsCell(otherHtml), '写入图谱'), null)
})

test('document title cell avoids repeating the filename and keeps the hash summary', () => {
  const hash = `abcdef123456${'0'.repeat(52)}`

  const noTitleHtml = renderRow({
    document: documentFixture({ title: '', file_name: 'fleet-guide.pdf', file_sha256: hash }),
  })
  const noTitleText = visibleText(titleCell(noTitleHtml))
  assert.equal(countOccurrences(noTitleText, 'fleet-guide.pdf'), 1)
  assert.match(noTitleText, /fleet-guide\.pdf/)
  assert.doesNotMatch(noTitleText, /fleet-guide\.pdf · SHA-256/)
  assert.match(noTitleText, /SHA-256 abcdef123456…/)

  const sameTitleHtml = renderRow({
    document: documentFixture({
      title: 'fleet-guide.pdf',
      file_name: 'fleet-guide.pdf',
      file_sha256: hash,
    }),
  })
  const sameTitleText = visibleText(titleCell(sameTitleHtml))
  assert.equal(countOccurrences(sameTitleText, 'fleet-guide.pdf'), 1)
  assert.doesNotMatch(sameTitleText, /fleet-guide\.pdf · SHA-256/)
  assert.match(sameTitleText, /SHA-256 abcdef123456…/)

  const spacedTitleHtml = renderRow({
    document: documentFixture({ title: '  ', file_name: 'fleet-guide.pdf', file_sha256: hash }),
  })
  const spacedTitleText = visibleText(titleCell(spacedTitleHtml))
  assert.equal(countOccurrences(spacedTitleText, 'fleet-guide.pdf'), 1)
  assert.doesNotMatch(spacedTitleText, /fleet-guide\.pdf · SHA-256/)
  assert.match(spacedTitleText, /SHA-256 abcdef123456…/)

  const distinctTitleHtml = renderRow({
    document: documentFixture({
      title: 'Fleet Operations Manual',
      file_name: 'fleet-guide.pdf',
      file_sha256: hash,
    }),
  })
  const distinctTitleText = visibleText(titleCell(distinctTitleHtml))
  assert.match(distinctTitleText, /Fleet Operations Manual/)
  assert.equal(countOccurrences(distinctTitleText, 'fleet-guide.pdf'), 1)
  assert.match(distinctTitleText, /fleet-guide\.pdf · SHA-256 abcdef123456…/)
  assert.match(distinctTitleHtml, /class="document-name"/)
})
