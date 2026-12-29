import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  createHookHarness,
  findElement,
  textOf,
} from './helpers/hook-harness.js'

let vite
let GraphEvidenceSource
let GraphReviewSourcePreview
let GraphEvidenceExcerpt
let GraphEvidenceSourceMeta
let GRAPH_EVIDENCE_EXCERPT_LIMIT
let GRAPH_EVIDENCE_LOCATOR_DISPLAY_LIMIT
let classifyGraphEvidenceSourceError
let formatBlockRangeLabel
let formatCharRangeLabel
let formatSectionPathLabel
let formatSourceLocatorDetails
let formatSourceLocatorSummary
let formatTableRowLabel
let graphEvidenceContextKey
let graphEvidenceExpansionPlan
let isCurrentGraphEvidenceResponse
let loadGraphEvidenceChunk
let summarizeEvidenceLocators
let truncateEvidenceExcerpt
let validPageRange

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'graph-evidence-source-test-entrypoint',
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
  GraphEvidenceSource = await vite.ssrLoadModule('/src/GraphEvidenceSource.jsx')
  ;({
    GraphEvidenceExcerpt,
    GraphEvidenceSourceMeta,
    GRAPH_EVIDENCE_EXCERPT_LIMIT,
    GRAPH_EVIDENCE_LOCATOR_DISPLAY_LIMIT,
    classifyGraphEvidenceSourceError,
    formatBlockRangeLabel,
    formatCharRangeLabel,
    formatSectionPathLabel,
    formatSourceLocatorDetails,
    formatSourceLocatorSummary,
    formatTableRowLabel,
    graphEvidenceContextKey,
    graphEvidenceExpansionPlan,
    isCurrentGraphEvidenceResponse,
    loadGraphEvidenceChunk,
    summarizeEvidenceLocators,
    truncateEvidenceExcerpt,
    validPageRange,
  } = GraphEvidenceSource)
  ;({ GraphReviewSourcePreview } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function pdfLocators(count) {
  return Array.from({ length: count }, (_, index) => {
    const isTable = index % 11 === 10
    const page = index < Math.ceil(count / 2) ? 1 : 2
    const locator = {
      kind: isTable ? 'table_row' : 'pdf_page',
      block_start: index,
      block_end: index,
      page_start: page,
      page_end: page,
      char_start: index % 7 === 0 ? 0 : 5,
      char_end: (index % 7 === 0 ? 0 : 5) + 12,
      section_path: ['Fleet Doctrine', `Section ${index + 1}`],
    }
    if (isTable) {
      locator.table_index = index === 10 ? 0 : 1
      locator.row_index = 0
    }
    if (index === 0) locator.enrichment_model_ids = ['vision-a', '', '   ']
    return locator
  })
}

const nonPdfLocators = [
  {
    kind: 'paragraph',
    block_start: 0,
    block_end: 0,
    char_start: 0,
    char_end: 5,
    section_path: ['Chapter A'],
  },
  {
    kind: 'table_row',
    block_start: 1,
    block_end: 1,
    char_start: 5,
    char_end: 9,
    section_path: ['Chapter A', 'Table 1'],
    table_index: 0,
    row_index: 0,
  },
  {
    kind: 'heading',
    block_start: 2,
    block_end: 2,
    char_start: 0,
    char_end: 3,
    section_path: ['Chapter B'],
  },
]

test('review source header summarizes many locators once instead of concatenating all locations', () => {
  const evidence = {
    episode_id: 'episode-1',
    document_id: 'document-1',
    source_title: 'Synthetic Field Manual',
    page_start: 1,
    page_end: 2,
    source_locators: pdfLocators(61),
    excerpt: 'Synthetic review excerpt',
  }
  const html = renderToStaticMarkup(React.createElement(GraphReviewSourcePreview, {
    evidence,
    onLoadPageImage: async () => { throw new Error('not run during SSR') },
    onStateChange: () => {},
  }))

  assert.match(html, /<details[^>]*class="graph-evidence-locators"[^>]*>[\s\S]*?<summary>查看 61 个来源定位<\/summary>/)
  assert.equal((html.match(/61 个来源定位/g) || []).length, 1)
  const inline = html.slice(0, html.indexOf('<details'))
  assert.equal((inline.match(/第 1-2 页/g) || []).length, 1)
  assert.doesNotMatch(inline, /第 1 页/)
  assert.doesNotMatch(inline, /块 61/)
  assert.match(html, /块 61/)
  assert.match(html, /Synthetic review excerpt/)
})

test('many PDF locators keep compact summary and complete expanded rows across 61, 131, and 34 entries', () => {
  for (const count of [61, 131, 34]) {
    const markup = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
      title: 'Synthetic Field Manual',
      pageStart: 1,
      pageEnd: 2,
      locators: pdfLocators(count),
    }))

    assert.equal((markup.match(new RegExp(`${count} 个来源定位`, 'g')) || []).length, 1)
    assert.match(markup, new RegExp(`<summary>查看 ${count} 个来源定位</summary>`))
    assert.equal((markup.match(/<li>/g) || []).length, count)
    const inline = markup.slice(0, markup.indexOf('<details'))
    assert.equal((inline.match(/第 1-2 页/g) || []).length, 1)
    assert.doesNotMatch(inline, /第 1 页|块 \d/)
    assert.ok(markup.includes('<li>PDF 页 · 第 1 页 · 块 1 · 章节 Fleet Doctrine / Section 1 · 字符 0-12 · 增强模型 vision-a</li>'))
    assert.ok(markup.includes('<li>表格行 · 第 1 页 · 块 11 · 表 1 · 行 1 · 章节 Fleet Doctrine / Section 11 · 字符 5-17</li>'))
    assert.match(markup, /<li>[^<]*第 2 页[^<]*<\/li>/)
    assert.ok(markup.includes(`块 ${count}`))
    assert.doesNotMatch(markup, /增强模型\s*(?:、|<\/li>)/)
  }
})

test('huge locator arrays summarize and render within bounds without argument spread errors', () => {
  const count = 200_000
  const locators = Array.from({ length: count }, (_, index) => ({
    kind: index % 2 ? 'pdf_page' : 'paragraph',
    block_start: index,
    block_end: index,
    page_start: index % 3 === 0 ? 1 : index % 3 === 1 ? 2 : 3,
    page_end: index % 3 === 0 ? 1 : index % 3 === 1 ? 2 : 3,
  }))
  let summary
  assert.doesNotThrow(() => {
    summary = summarizeEvidenceLocators({ locators })
  })
  assert.equal(summary.count, count)
  assert.equal(summary.pageRange.label, '第 1-3 页')
  assert.equal(summary.rows.length, GRAPH_EVIDENCE_LOCATOR_DISPLAY_LIMIT)
  assert.equal(summary.truncated, true)
  assert.equal(summary.omittedRowCount, count - GRAPH_EVIDENCE_LOCATOR_DISPLAY_LIMIT)

  const markup = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
    title: 'Huge Manual',
    locators,
  }))
  assert.match(markup, /查看 200000 个来源定位/)
  assert.match(markup, /仅显示前 500 个来源定位/)
  assert.match(markup, /其余 199500 个因展示上限未展开/)
  assert.equal((markup.match(/<li>/g) || []).length, GRAPH_EVIDENCE_LOCATOR_DISPLAY_LIMIT)
})

test('single and empty locators render directly without disclosure or fabricated locations', () => {
  const singleSimple = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
    title: 'Synthetic Manual',
    locators: [{ block_start: 8, block_end: 9 }],
  }))
  assert.match(singleSimple, /块 9-10/)
  assert.doesNotMatch(singleSimple, /<details/)
  assert.doesNotMatch(singleSimple, /个来源定位/)

  const singleRich = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
    showTitle: false,
    locators: [{
      kind: 'table_row',
      block_start: 0,
      block_end: 0,
      table_index: 0,
      row_index: 0,
      char_start: 0,
      char_end: 0,
      section_path: ['Chapter'],
      enrichment_model_ids: ['ocr-a', ''],
    }],
  }))
  assert.match(singleRich, /块 1 · 表 1 · 行 1 · 章节 Chapter · 字符 0-0 · 增强模型 ocr-a/)
  assert.doesNotMatch(singleRich, /<details/)
  assert.doesNotMatch(singleRich, /第 \d/)

  const emptyFallback = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
    title: 'Synthetic Manual',
    locators: [],
    fallbackLabel: '来源定位不可用',
  }))
  assert.match(emptyFallback, /Synthetic Manual/)
  assert.match(emptyFallback, /来源定位不可用/)
  assert.doesNotMatch(emptyFallback, /<details/)

  const chunkEmpty = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
    showTitle: false,
    pageStart: 3,
    pageEnd: 3,
    locators: [],
    fallbackLabel: '来源定位不可用',
  }))
  assert.match(chunkEmpty, /第 3 页/)
  assert.match(chunkEmpty, /来源定位不可用/)

  const emptyLocator = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
    showTitle: false,
    locators: [{}],
    fallbackLabel: '来源定位不可用',
  }))
  assert.match(emptyLocator, /来源定位不可用/)
  assert.doesNotMatch(emptyLocator, /<details/)
})

test('non-PDF locators show a structural brief and no fabricated page numbers', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphEvidenceSourceMeta, {
    title: 'Plain Notes',
    locators: nonPdfLocators,
  }))
  assert.doesNotMatch(markup, /第 \d/)
  assert.match(markup, /段落、表格行、标题/)
  assert.match(markup, /块 1-3/)
  assert.equal((markup.match(/3 个来源定位/g) || []).length, 1)
  assert.match(markup, /<summary>查看 3 个来源定位<\/summary>/)
  assert.match(markup, /段落 · 块 1 · 章节 Chapter A · 字符 0-5/)
  assert.match(markup, /表格行 · 块 2 · 表 1 · 行 1 · 章节 Chapter A \/ Table 1 · 字符 5-9/)
  assert.match(markup, /标题 · 块 3 · 章节 Chapter B · 字符 0-3/)

  const reviewMarkup = renderToStaticMarkup(React.createElement(GraphReviewSourcePreview, {
    evidence: {
      episode_id: 'episode-plain',
      document_id: 'document-plain',
      source_title: 'Plain Notes',
      source_locators: nonPdfLocators,
      excerpt: 'Plain source excerpt',
    },
    onLoadPageImage: async () => { throw new Error('not run during SSR') },
    onStateChange: () => {},
  }))
  assert.match(reviewMarkup, /Plain Notes/)
  assert.match(reviewMarkup, /来源定位核对/)
  assert.match(reviewMarkup, /查看 3 个来源定位/)
  assert.doesNotMatch(reviewMarkup, /第 \d/)
})

test('locator formatting preserves raw coordinates, zero values, types, pages, and models', () => {
  assert.equal(validPageRange(4, 4).label, '第 4 页')
  assert.equal(validPageRange(4, 6).label, '第 4-6 页')
  assert.equal(validPageRange(0, 1), null)
  assert.equal(validPageRange(1, Number.MAX_SAFE_INTEGER + 1), null)
  assert.equal(validPageRange(Number.MAX_SAFE_INTEGER + 1, null), null)
  assert.equal(formatBlockRangeLabel(0, 0), '块 1')
  assert.equal(formatBlockRangeLabel(0, 2), '块 1-3')
  assert.equal(formatTableRowLabel(0, 0), '表 1 · 行 1')
  assert.equal(formatTableRowLabel(2, 3), '表 3 · 行 4')
  assert.equal(formatCharRangeLabel(0, 0), '字符 0-0')
  assert.equal(formatCharRangeLabel(0, 12), '字符 0-12')
  assert.equal(formatSectionPathLabel(['A', 'B']), '章节 A / B')
  assert.equal(formatSectionPathLabel([]), '')

  const locator = {
    kind: 'table_row',
    block_start: 0,
    block_end: 0,
    page_start: 1,
    page_end: 1,
    char_start: 0,
    char_end: 10,
    section_path: ['A'],
    table_index: 0,
    row_index: 0,
    enrichment_model_ids: ['m1', ' ', ''],
  }
  assert.equal(
    formatSourceLocatorDetails(locator),
    '表格行 · 第 1 页 · 块 1 · 表 1 · 行 1 · 章节 A · 字符 0-10 · 增强模型 m1',
  )
  assert.equal(
    formatSourceLocatorSummary(locator, { sourcePageRange: { start: 1, end: 2 } }),
    '块 1 · 表 1 · 行 1 · 章节 A · 字符 0-10 · 增强模型 m1',
  )
  assert.equal(
    formatSourceLocatorSummary(locator),
    '第 1 页 · 块 1 · 表 1 · 行 1 · 章节 A · 字符 0-10 · 增强模型 m1',
  )
  const directory = summarizeEvidenceLocators({ pageStart: 1, pageEnd: 2, locators: [locator] })
  assert.equal(directory.count, 1)
  assert.equal(directory.pageRange.label, '第 1-2 页')
  assert.match(directory.rows[0].label, /^表格行 · 第 1 页 · /)
  assert.doesNotMatch(directory.rows[0].summaryLabel, /第 1 页/)

  const withoutModels = { ...locator, enrichment_model_ids: ['', '   '] }
  assert.doesNotMatch(formatSourceLocatorDetails(withoutModels), /增强模型/)
})

test('long excerpts default to about 140 characters with a concise note and explicit full-source control', () => {
  const longText = `${'A'.repeat(140)}TAIL-UNIQUE`
  assert.equal(GRAPH_EVIDENCE_EXCERPT_LIMIT, 140)
  assert.deepEqual(truncateEvidenceExcerpt(longText), {
    text: `${'A'.repeat(140)}…`,
    truncated: true,
    length: longText.length,
  })
  assert.deepEqual(truncateEvidenceExcerpt('短文本'), {
    text: '短文本',
    truncated: false,
    length: 3,
  })

  let calls = 0
  const evidence = {
    episode_id: 'episode-excerpt',
    document_id: 'document-excerpt',
    chunk_id: 'chunk-excerpt',
    chunk_sha256: 'a'.repeat(64),
    file_sha256: 'b'.repeat(64),
    excerpt: longText,
  }
  const markup = renderToStaticMarkup(React.createElement(GraphEvidenceExcerpt, {
    evidence,
    sessionKey: 'user-a',
    roles: ['read_only'],
    graphScope: 'scope-a',
    relationKey: 'relation-a',
    getChunks: async () => {
      calls += 1
      return []
    },
  }))
  assert.equal(calls, 0)
  assert.ok(markup.includes(`${'A'.repeat(140)}…`))
  assert.doesNotMatch(markup, /TAIL-UNIQUE/)
  assert.match(markup, /摘录节选（前 140 字）/)
  assert.doesNotMatch(markup, /非完整来源分块/)
  assert.match(markup, /class="graph-evidence-full-toggle"/)
  assert.match(markup, /aria-expanded="false"/)
  assert.match(markup, /查看完整来源分块/)
  assert.doesNotMatch(markup, /正在读取完整来源分块|graph-evidence-full-panel/)

  const shortMarkup = renderToStaticMarkup(React.createElement(GraphEvidenceExcerpt, {
    evidence: { ...evidence, excerpt: '短摘录' },
    sessionKey: 'user-a',
    roles: ['read_only'],
    graphScope: 'scope-a',
    relationKey: 'relation-a',
    getChunks: async () => [],
  }))
  assert.match(shortMarkup, /短摘录/)
  assert.doesNotMatch(shortMarkup, /摘录节选/)
  assert.match(shortMarkup, /查看完整来源分块/)

  const preloadedMarkup = renderToStaticMarkup(React.createElement(GraphEvidenceExcerpt, {
    evidence: { ...evidence, excerpt: '短摘录', full_excerpt: '已取得的完整来源正文' },
    sessionKey: 'user-a',
    roles: ['read_only'],
    graphScope: 'scope-a',
    relationKey: 'relation-a',
    getChunks: async () => {
      throw new Error('preloaded sources must not request again')
    },
  }))
  assert.match(preloadedMarkup, /查看完整来源分块/)
  assert.doesNotMatch(preloadedMarkup, /正在读取完整来源分块/)
})

test('review dialog keeps preloaded full text and existing review details without another request', () => {
  const evidence = {
    episode_id: 'episode-review',
    document_id: 'document-review',
    source_title: 'Review Manual',
    excerpt: 'short review excerpt',
    full_excerpt: 'FULL PRELOADED SOURCE',
    source_locators: [{ block_start: 8, block_end: 9 }],
    usage_note: 'Internal evaluation only.',
  }
  let imageCalls = 0
  const markup = renderToStaticMarkup(React.createElement(GraphReviewSourcePreview, {
    evidence,
    onLoadPageImage: async () => {
      imageCalls += 1
      throw new Error('not run during SSR')
    },
    onStateChange: () => {},
  }))
  assert.equal(imageCalls, 0)
  assert.match(markup, /Review Manual/)
  assert.match(markup, /块 9-10/)
  assert.match(markup, /short review excerpt/)
  assert.match(markup, /<summary>查看完整来源分块 · \d+ 字<\/summary>/)
  assert.match(markup, /FULL PRELOADED SOURCE/)
  assert.match(markup, /用途说明：Internal evaluation only\./)
  assert.match(markup, /来源定位核对/)
  assert.doesNotMatch(markup, /正在读取完整来源分块/)
})

test('expansion planning never loads while collapsed, preloaded, or in the current loaded context', () => {
  assert.equal(typeof graphEvidenceExpansionPlan, 'function')
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'idle',
    loadedContextKey: '',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: true, load: true })
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'loading',
    loadedContextKey: 'scope-a|relation|episode',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: true, load: false })
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'ready',
    loadedContextKey: 'scope-a|relation|episode',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: true, load: false })
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: true,
    allowed: true,
    status: 'ready',
    loadedContextKey: 'scope-a|relation|episode',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: false, load: false })
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: false,
    allowed: false,
    status: 'idle',
    loadedContextKey: '',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: false, load: false })
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: false,
    allowed: true,
    preloaded: true,
    status: 'idle',
    loadedContextKey: '',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: true, load: false })
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'ready',
    loadedContextKey: 'old-context',
    contextKey: 'new-context',
  }), { expanded: true, load: true })
  assert.deepEqual(graphEvidenceExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'error',
    loadedContextKey: 'scope-a|relation|episode',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: true, load: true })
})

test('stale async responses from other accounts, graphs, relations, or requests are ignored', () => {
  const baseEvidence = {
    episode_id: 'episode-a',
    document_id: 'document-a',
    chunk_id: 'chunk-a',
    chunk_sha256: 'a'.repeat(64),
    file_sha256: 'b'.repeat(64),
  }
  const baseContext = {
    sessionKey: 'user-a',
    roles: ['read_only', 'reviewer'],
    graphScope: 'scope-a',
    relationKey: 'relation-a',
    evidence: baseEvidence,
  }
  const contextKey = graphEvidenceContextKey(baseContext)
  assert.equal(graphEvidenceContextKey({ ...baseContext, roles: ['reviewer', 'read_only'] }), contextKey)
  assert.notEqual(graphEvidenceContextKey({ ...baseContext, sessionKey: 'user-b' }), contextKey)
  assert.notEqual(graphEvidenceContextKey({ ...baseContext, roles: ['read_only'] }), contextKey)
  assert.notEqual(graphEvidenceContextKey({ ...baseContext, graphScope: 'scope-b' }), contextKey)
  assert.notEqual(graphEvidenceContextKey({ ...baseContext, relationKey: 'relation-b' }), contextKey)
  assert.notEqual(
    graphEvidenceContextKey({
      ...baseContext,
      evidence: { ...baseEvidence, chunk_sha256: 'c'.repeat(64) },
    }),
    contextKey,
  )

  const current = {
    requestId: 2,
    activeRequestId: 2,
    contextKey,
    activeContextKey: contextKey,
    sessionKey: 'user-a|read_only,reviewer',
    activeSessionKey: 'user-a|read_only,reviewer',
    allowed: true,
  }
  assert.equal(isCurrentGraphEvidenceResponse(current), true)
  assert.equal(isCurrentGraphEvidenceResponse({ ...current, requestId: 1 }), false)
  assert.equal(isCurrentGraphEvidenceResponse({ ...current, activeContextKey: 'other' }), false)
  assert.equal(isCurrentGraphEvidenceResponse({ ...current, activeContextKey: '' }), false)
  assert.equal(isCurrentGraphEvidenceResponse({ ...current, activeSessionKey: 'user-b' }), false)
  assert.equal(isCurrentGraphEvidenceResponse({ ...current, allowed: false }), false)

  const staleError = classifyGraphEvidenceSourceError(new Error('来源分块已变化，请重新检索'))
  assert.equal(staleError.status, 'stale')
  assert.match(staleError.message, /来源分块已变化/)
  const missingError = classifyGraphEvidenceSourceError(new Error('来源记录缺少文档或分块标识'))
  assert.equal(missingError.status, 'error')
  assert.match(missingError.message, /缺少文档或分块标识/)
  const networkError = classifyGraphEvidenceSourceError(new Error('Failed to fetch'))
  assert.equal(networkError.status, 'error')
  assert.match(networkError.message, /完整来源读取失败/)
})

test('full-source loading validates real chunk fields, identity, and sha256 mismatch rejection', async () => {
  const hashA = 'a'.repeat(64)
  const hashB = 'b'.repeat(64)
  const evidence = {
    document_id: 'document-1',
    chunk_id: 'chunk-1',
    chunk_sha256: hashA,
    file_sha256: hashB,
  }
  const validChunk = {
    document_id: 'document-1',
    chunk_id: 'chunk-1',
    text: '完整正文',
    text_sha256: hashA,
  }
  let calls = 0
  let args = null
  const loaded = await loadGraphEvidenceChunk(evidence, async (documentId, chunkIds) => {
    calls += 1
    args = [documentId, chunkIds]
    return [{ ...validChunk }]
  })
  assert.deepEqual(loaded, {
    document_id: 'document-1',
    chunk_id: 'chunk-1',
    full_excerpt: '完整正文',
  })
  assert.equal(calls, 1)
  assert.deepEqual(args, ['document-1', ['chunk-1']])

  calls = 0
  await assert.rejects(
    loadGraphEvidenceChunk({ ...evidence, document_id: '' }, async () => {
      calls += 1
      return []
    }),
    /缺少文档或分块标识/,
  )
  assert.equal(calls, 0)

  calls = 0
  await assert.rejects(
    loadGraphEvidenceChunk(
      { document_id: 'document-1', chunk_id: 'chunk-1' },
      async () => {
        calls += 1
        return [{ document_id: 'document-1', chunk_id: 'chunk-1', text: '正文' }]
      },
    ),
    /有效分块摘要/,
  )
  assert.equal(calls, 0)

  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { document_id: 'document-1', chunk_id: 'chunk-1', text: '正文' },
    ]),
    /缺少有效摘要/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { ...validChunk, text_sha256: 'not-a-sha256' },
    ]),
    /缺少有效摘要/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { ...validChunk, text_sha256: hashB },
    ]),
    /来源分块已变化/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { ...validChunk, document_id: 'document-2' },
    ]),
    /与当前文档或分块标识不一致/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { ...validChunk, chunk_id: 'chunk-2' },
    ]),
    /与当前文档或分块标识不一致/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { ...validChunk, text: '' },
    ]),
    /缺少正文文本/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => ({ chunks: [validChunk] })),
    /响应无效/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [{ ...validChunk }, { ...validChunk }]),
    /与当前文档或分块标识不一致/,
  )
})

test('full-source wrapper rejects duplicate, extra, and missing chunks using the shared contract without exposing raw text', async () => {
  const rawText = 'RAW WRAPPER SOURCE TEXT'
  const hashA = 'a'.repeat(64)
  const evidence = {
    document_id: 'document-1',
    chunk_id: 'chunk-1',
    chunk_sha256: hashA,
    file_sha256: 'b'.repeat(64),
  }
  const validChunk = {
    document_id: 'document-1',
    chunk_id: 'chunk-1',
    text: rawText,
    text_sha256: hashA,
  }

  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [validChunk, { ...validChunk }]),
    /与当前文档或分块标识不一致/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      validChunk,
      { ...validChunk, chunk_id: 'chunk-2', text: 'unrelated' },
    ]),
    /与当前文档或分块标识不一致/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => []),
    /来源分块已变化/,
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { ...validChunk, document_id: 'document-2' },
    ]),
    (error) => {
      assert.match(error.message, /与当前文档或分块标识不一致/)
      assert.ok(!error.message.includes(rawText))
      return true
    },
  )
  await assert.rejects(
    loadGraphEvidenceChunk(evidence, async () => [
      { ...validChunk, text_sha256: 'b'.repeat(64) },
    ]),
    (error) => {
      assert.match(error.message, /来源分块已变化/)
      assert.ok(!error.message.includes(rawText))
      return true
    },
  )
  await assert.rejects(
    loadGraphEvidenceChunk({ ...evidence, chunk_sha256: 'A'.repeat(64) }, async () => []),
    /有效分块摘要/,
  )
})

test('review source preview loads the selected page and renders locator, declaration, and full text', async () => {
  const originalCreate = URL.createObjectURL
  const originalRevoke = URL.revokeObjectURL
  URL.createObjectURL = () => 'blob:synthetic-page'
  URL.revokeObjectURL = () => {}
  try {
    const calls = []
    const stateChanges = []
    const evidence = {
      episode_id: 'episode-preview',
      document_id: 'document-preview',
      source_title: 'Synthetic Manual',
      page_start: 1,
      page_end: 2,
      source_locators: [{ kind: 'pdf_page', page_start: 1, page_end: 2, block_start: 3, block_end: 4 }],
      author: 'Synthetic Author',
      source_url: 'https://example.test/source',
      authorization_note: 'Internal use.',
      usage_note: 'Evaluation only.',
      excerpt: 'Short excerpt.',
      full_excerpt: 'FULL PRELOADED SYNTHETIC TEXT',
    }
    const harness = createHookHarness(GraphReviewSourcePreview, {
      evidence,
      onLoadPageImage: async (documentId, pageNumber) => {
        calls.push([documentId, pageNumber])
        return { blob: new Blob(['page']) }
      },
      onStateChange: (state) => stateChanges.push(state),
    })

    assert.deepEqual(calls, [['document-preview', 1]])
    const meta = findElement(harness.tree, (element) => element.type === GraphEvidenceSourceMeta)
    assert.equal(meta.props.pageStart, 1)
    assert.equal(meta.props.pageEnd, 2)
    assert.deepEqual(meta.props.locators, evidence.source_locators)

    const text = textOf(harness.tree)
    assert.match(text, /作者：Synthetic Author/)
    assert.match(text, /来源：https:\/\/example\.test\/source/)
    assert.match(text, /授权说明：Internal use\./)
    assert.match(text, /用途说明：Evaluation only\./)
    assert.match(text, new RegExp(`查看完整来源分块 · ${evidence.full_excerpt.length} 字`))
    assert.match(text, /FULL PRELOADED SYNTHETIC TEXT/)

    findElement(harness.tree, (element) => element.props?.['aria-label'] === '下一来源页')
      .props.onClick()
    assert.deepEqual(calls.at(-1), ['document-preview', 2])
    assert.ok(stateChanges.some((state) => state.loading))
    harness.unmount()
  } finally {
    URL.createObjectURL = originalCreate
    URL.revokeObjectURL = originalRevoke
  }
})

test('main document views keep compact source metadata without a deprecated locator helper', () => {
  const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
  // Absence contract: the compact metadata component replaced this old helper.
  assert.doesNotMatch(mainSource, /sourceLocatorLabel\(/)
  // The sample-review evidence list now renders the scenario field path and
  // excerpt as separate readable lines; the Review app harness covers the
  // rendered fixture, so this stays an absence check for the old either/or
  // fallback.
  assert.doesNotMatch(mainSource, /ref\.excerpt \|\| ref\.field_path/)
})

test('graph evidence source styles remain mobile-safe and keyboard-visible', () => {
  const styles = readFileSync(new URL('../src/GraphEvidenceSource.css', import.meta.url), 'utf8')
  assert.match(styles, /\.graph-evidence-source-meta[\s\S]*?min-width:\s*0/)
  assert.match(styles, /overflow-wrap:\s*anywhere/)
  assert.match(styles, /word-break:\s*break-word/)
  assert.match(styles, /:focus-visible/)
  assert.match(styles, /max-width:\s*100%/)
  assert.match(styles, /@media\s*\(max-width:\s*760px\)/)
})
