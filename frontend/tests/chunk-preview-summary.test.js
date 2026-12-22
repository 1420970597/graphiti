import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

let vite
let ChunkLengthStatus
let ChunkPreviewSummary
let buildChunkPreviewModel
let chunkLengthStatus
let chunkPageSlice
let describeChunkLengthDistribution
let describeChunkOverlapConstraint
let effectiveChunkOverlapCharacters
let filterChunkEntries
let formatChunkStrategyLabel
let formatChunkTargetLabel
let resolveChunkProfile
let summarizeChunkLengths
let truncateUnicode
let unicodeLength

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    ChunkLengthStatus,
    ChunkPreviewSummary,
    buildChunkPreviewModel,
    chunkLengthStatus,
    chunkPageSlice,
    describeChunkLengthDistribution,
    describeChunkOverlapConstraint,
    effectiveChunkOverlapCharacters,
    filterChunkEntries,
    formatChunkStrategyLabel,
    formatChunkTargetLabel,
    resolveChunkProfile,
    summarizeChunkLengths,
    truncateUnicode,
    unicodeLength,
  } = await vite.ssrLoadModule('/src/ChunkPreviewSummary.jsx'))
})

after(async () => {
  await vite?.close()
})

test('counts and truncates by Unicode code points like Python len', () => {
  assert.equal(unicodeLength('A😀𠀀'), 3)
  assert.equal(unicodeLength('😀'.repeat(261)), 261)

  const exact = truncateUnicode('😀'.repeat(260), 260)
  assert.equal(exact.truncated, false)
  assert.equal(exact.text, '😀'.repeat(260))
  assert.equal(exact.length, 260)

  const truncated = truncateUnicode('😀'.repeat(261), 260)
  assert.equal(truncated.truncated, true)
  assert.equal(truncated.length, 261)
  assert.equal(truncated.text, `${'😀'.repeat(260)}…`)
  assert.equal(truncated.text.includes('\uFFFD'), false)
  assert.equal(Array.from(truncated.text).length, 261)
  assert.equal(truncated.text.slice(0, -1), '😀'.repeat(260))
})

test('resolves the active profile from the saved snapshot or returned preview only', () => {
  const savedDocument = {
    chunk_min_characters: 100,
    chunk_max_characters: 500,
    chunk_overlap_characters: 40,
    chunking_strategy_version: 'recursive-boundaries-v2',
  }
  const saved = resolveChunkProfile(savedDocument, null)
  assert.equal(saved.isPreview, false)
  assert.equal(saved.sourceLabel, '已保存分块')
  assert.equal(saved.chunk_min_characters, 100)
  assert.equal(saved.chunk_max_characters, 500)
  assert.equal(saved.chunk_overlap_characters, 40)
  assert.equal(saved.chunking_strategy_version, 'recursive-boundaries-v2')
  assert.equal(formatChunkStrategyLabel(saved), 'recursive-boundaries-v2')

  const preview = resolveChunkProfile(savedDocument, {
    chunk_min_characters: 20,
    chunk_max_characters: 80,
    chunk_overlap_characters: 5,
    chunking_strategy_version: 'recursive-boundaries-v3',
    chunks: [],
  })
  assert.equal(preview.isPreview, true)
  assert.equal(preview.sourceLabel, '临时预览（未应用）')
  assert.equal(preview.chunk_min_characters, 20)
  assert.equal(preview.chunk_max_characters, 80)
  assert.equal(preview.chunk_overlap_characters, 5)
  assert.equal(preview.chunking_strategy_version, 'recursive-boundaries-v3')
  assert.equal(formatChunkStrategyLabel(preview), 'recursive-boundaries-v3')

  const previewWithoutProfile = resolveChunkProfile(savedDocument, { chunks: [] })
  assert.equal(previewWithoutProfile.isPreview, true)
  assert.equal(previewWithoutProfile.chunk_min_characters, null)
  assert.equal(previewWithoutProfile.chunk_max_characters, null)
  assert.equal(previewWithoutProfile.chunk_overlap_characters, null)
  assert.equal(previewWithoutProfile.chunking_strategy_version, '')
  assert.equal(formatChunkStrategyLabel(previewWithoutProfile), '未记录')
  assert.equal(formatChunkTargetLabel(previewWithoutProfile), '目标阈值未记录 · 目标重叠未记录')
  assert.equal(formatChunkStrategyLabel(resolveChunkProfile({})), '历史未记录')

  const previewModel = buildChunkPreviewModel({
    document: {
      ...savedDocument,
      chunks: [{ sequence: 0, text: 'saved chunk that must not leak' }],
    },
    chunkPreview: { chunks: [] },
  })
  assert.equal(previewModel.entries.length, 0)
  assert.equal(previewModel.summary.count, 0)
  assert.equal(previewModel.profile.sourceLabel, '临时预览（未应用）')
})

test('summarizes the full displayed chunk list instead of only the current page', () => {
  const chunks = Array.from({ length: 25 }, (_, index) => ({
    sequence: index,
    text: 'x'.repeat(index === 0 ? 10 : index === 24 ? 900 : 200 + index),
    overlap_characters: index === 0 ? 0 : index === 24 ? 30 : 10,
  }))
  const model = buildChunkPreviewModel({
    document: {
      chunk_min_characters: 100,
      chunk_max_characters: 500,
      chunk_overlap_characters: 40,
      chunking_strategy_version: 'recursive-boundaries-v2',
      chunks,
    },
  })

  assert.equal(model.summary.count, 25)
  assert.equal(model.summary.min, 10)
  assert.equal(model.summary.median, 212)
  assert.equal(model.summary.max, 900)
  assert.equal(model.summary.minOverlap, 0)
  assert.equal(model.summary.maxOverlap, 30)
  assert.equal(model.summary.belowMin, 1)
  assert.equal(model.summary.overMax, 1)
  assert.equal(model.summary.anomalyCount, 2)

  const firstPage = chunkPageSlice(model.entries, 0, 20)
  assert.equal(firstPage.items.length, 20)
  assert.equal(firstPage.total, 25)
  assert.equal(firstPage.hasNext, true)
  assert.equal(model.summary.max, 900)

  const lastPage = chunkPageSlice(model.entries, 1, 20)
  assert.equal(lastPage.items.length, 5)
  assert.equal(lastPage.items[4].sequence, 24)
  assert.equal(lastPage.hasNext, false)
})

test('summarizes large chunk lists without spreading arrays into Math.min or Math.max', () => {
  const chunkCount = 200_000
  const chunks = Array.from({ length: chunkCount }, (_, index) => ({
    sequence: index,
    text: 'x',
    overlap_characters: index,
  }))
  const summary = summarizeChunkLengths(chunks, {
    chunk_min_characters: 1,
    chunk_max_characters: 2,
  })
  assert.equal(summary.count, chunkCount)
  assert.equal(summary.minOverlap, 0)
  assert.equal(summary.maxOverlap, chunkCount - 1)
})

test('computes each chunk length and status once and summarizes the same entries', () => {
  let textReads = 0
  let overlapReads = 0
  const chunks = Array.from({ length: 3 }, (_, index) => ({
    sequence: index,
    get text() {
      textReads += 1
      return index === 0 ? 'short' : 'x'.repeat(120)
    },
    get overlap_characters() {
      overlapReads += 1
      return index
    },
  }))
  const model = buildChunkPreviewModel({
    document: {
      chunk_min_characters: 10,
      chunk_max_characters: 100,
      chunk_overlap_characters: 5,
      chunks,
    },
  })
  assert.equal(textReads, chunks.length)
  assert.equal(overlapReads, chunks.length)
  assert.equal(model.summary.count, chunks.length)
  assert.equal(model.summary.min, 5)
  assert.equal(model.summary.maxOverlap, 2)
  assert.equal(model.entries[0].length, 5)
})

test('anomaly filtering preserves original sequence and can restore the complete list', () => {
  const model = buildChunkPreviewModel({
    document: {
      chunk_min_characters: 100,
      chunk_max_characters: 500,
      chunks: Array.from({ length: 25 }, (_, index) => ({
        sequence: index * 2 + 1,
        text: 'x'.repeat(index === 0 ? 20 : index === 24 ? 800 : 200),
        overlap_characters: 0,
      })),
    },
  })
  assert.equal(model.entries.length, 25)

  const anomalies = filterChunkEntries(model.entries, true)
  assert.deepEqual(anomalies.map((entry) => entry.sequence), [1, 49])
  assert.deepEqual(anomalies.map((entry) => entry.index), [0, 24])
  assert.equal(anomalies[0].belowMin, true)
  assert.equal(anomalies[1].overMax, true)

  const anomalyPage = chunkPageSlice(anomalies, 0, 20)
  assert.equal(anomalyPage.total, 2)

  const full = filterChunkEntries(model.entries, false)
  assert.equal(full.length, 25)
  const clamped = chunkPageSlice(full, 99, 20)
  assert.equal(clamped.page, 1)
  assert.equal(clamped.start, 20)
  assert.equal(clamped.hasNext, false)
})

test('empty lists, zero minimum, and historical missing thresholds do not fabricate issues', () => {
  const empty = summarizeChunkLengths([], {
    chunk_min_characters: 100,
    chunk_max_characters: 500,
  })
  assert.equal(empty.count, 0)
  assert.equal(empty.min, null)
  assert.equal(empty.median, null)
  assert.equal(empty.max, null)
  assert.equal(empty.belowMin, 0)
  assert.equal(empty.overMax, 0)
  assert.equal(empty.anomalyCount, 0)
  assert.doesNotMatch(describeChunkLengthDistribution(empty), /低于最小|超过最大/)

  const zeroMinChunks = [{ sequence: 0, text: 'abc', overlap_characters: 0 }]
  const zeroMinProfile = resolveChunkProfile({
    chunk_min_characters: 0,
    chunk_max_characters: 500,
    chunk_overlap_characters: 0,
  })
  const zeroSummary = summarizeChunkLengths(zeroMinChunks, zeroMinProfile)
  assert.equal(zeroSummary.belowMin, 0)
  assert.equal(zeroSummary.overMax, 0)
  assert.equal(zeroSummary.anomalyCount, 0)
  assert.equal(chunkLengthStatus(zeroMinChunks[0], zeroMinProfile).belowMin, false)

  const legacyProfile = resolveChunkProfile({
    chunking_strategy_version: 'unversioned-legacy',
  })
  const legacySummary = summarizeChunkLengths(
    [{ sequence: 0, text: 'x'.repeat(5000), overlap_characters: 0 }],
    legacyProfile,
  )
  assert.equal(legacyProfile.chunk_min_characters, null)
  assert.equal(legacyProfile.chunk_max_characters, null)
  assert.equal(legacySummary.belowMin, null)
  assert.equal(legacySummary.overMax, null)
  assert.equal(legacySummary.anomalyCount, 0)
  assert.doesNotMatch(describeChunkLengthDistribution(legacySummary), /低于最小|超过最大/)
})

test('summary renders length distribution and anomaly filter without repeating source or strategy', () => {
  const document = {
    chunk_min_characters: 100,
    chunk_max_characters: 500,
    chunk_overlap_characters: 40,
    chunking_strategy_version: 'recursive-boundaries-v2',
  }
  const savedChunks = [
    { sequence: 0, text: 'x'.repeat(20), overlap_characters: 0 },
    { sequence: 1, text: 'y'.repeat(200), overlap_characters: 10 },
    { sequence: 2, text: 'z'.repeat(600), overlap_characters: 20 },
  ]
  const savedModel = buildChunkPreviewModel({
    document: { ...document, chunks: savedChunks },
  })
  const savedHtml = renderToStaticMarkup(React.createElement(ChunkPreviewSummary, {
    profile: savedModel.profile,
    summary: savedModel.summary,
    showOnlyAnomalies: false,
    onToggleOnlyAnomalies: () => {},
  }))
  assert.match(savedHtml, /最短 20/)
  assert.match(savedHtml, /中位 200/)
  assert.match(savedHtml, /最长 600/)
  assert.match(savedHtml, /实际重叠 0–20/)
  assert.match(savedHtml, /低于最小 1/)
  assert.match(savedHtml, /超过最大 1/)
  assert.match(savedHtml, /仅看异常（2）/)
  assert.match(savedHtml, /aria-pressed="false"/)
  assert.match(savedHtml, /type="button"/)
  assert.doesNotMatch(savedHtml, /已保存分块|切片策略|recursive-boundaries-v2|目标 100–500|不阻止应用/)

  const previewChunks = [
    { sequence: 0, text: 'p'.repeat(40), overlap_characters: 5 },
    { sequence: 1, text: 'q'.repeat(120), overlap_characters: 10 },
  ]
  const previewModel = buildChunkPreviewModel({
    document: { ...document, chunks: savedChunks },
    chunkPreview: {
      chunk_min_characters: 50,
      chunk_max_characters: 100,
      chunk_overlap_characters: 10,
      chunking_strategy_version: 'recursive-boundaries-v3',
      chunks: previewChunks,
    },
  })
  const previewHtml = renderToStaticMarkup(React.createElement(ChunkPreviewSummary, {
    profile: previewModel.profile,
    summary: previewModel.summary,
    showOnlyAnomalies: true,
    onToggleOnlyAnomalies: () => {},
  }))
  assert.match(previewHtml, /chunk-preview-summary is-preview/)
  assert.doesNotMatch(previewHtml, /临时预览（未应用）|已保存分块|recursive-boundaries-v3/)
  assert.match(previewHtml, /最短 40/)
  assert.match(previewHtml, /中位 80/)
  assert.match(previewHtml, /最长 120/)
  assert.match(previewHtml, /实际重叠 5–10/)
  assert.match(previewHtml, /低于最小 1/)
  assert.match(previewHtml, /超过最大 1/)
  assert.match(previewHtml, /恢复完整列表（2）/)
  assert.match(previewHtml, /aria-pressed="true"/)

  const rowHtml = renderToStaticMarkup(React.createElement(ChunkLengthStatus, {
    entry: { length: 20, belowMin: true, overMax: false },
  }))
  assert.match(rowHtml, />20</)
  assert.match(rowHtml, /低于目标/)
  assert.doesNotMatch(rowHtml, /超过上限/)
})

test('target labels and distribution keep saved or preview values without a duplicate actual label', () => {
  const savedProfile = resolveChunkProfile({
    chunk_min_characters: 100,
    chunk_max_characters: 500,
    chunk_overlap_characters: 40,
    chunking_strategy_version: 'recursive-boundaries-v2',
  })
  assert.equal(formatChunkTargetLabel(savedProfile), '目标 100–500 字符 · 目标重叠 40')

  const unicodeSummary = summarizeChunkLengths(
    [{ sequence: 0, text: '😀'.repeat(120), overlap_characters: 12 }],
    savedProfile,
  )
  assert.equal(unicodeSummary.min, 120)
  assert.equal(unicodeSummary.max, 120)
  assert.equal(
    describeChunkLengthDistribution(unicodeSummary),
    '最短 120 · 中位 120 · 最长 120 · 实际重叠 12 · 低于最小 0 · 超过最大 0',
  )

  const previewProfile = resolveChunkProfile(
    {
      chunk_min_characters: 100,
      chunk_max_characters: 500,
      chunk_overlap_characters: 40,
      chunking_strategy_version: 'recursive-boundaries-v2',
    },
    {
      chunk_min_characters: 30,
      chunk_max_characters: 60,
      chunk_overlap_characters: 5,
      chunking_strategy_version: 'recursive-boundaries-v3',
      chunks: [],
    },
  )
  assert.equal(formatChunkTargetLabel(previewProfile), '目标 30–60 字符 · 目标重叠 5')
  assert.equal(formatChunkStrategyLabel(previewProfile), 'recursive-boundaries-v3')
  assert.equal(
    describeChunkLengthDistribution(summarizeChunkLengths([], previewProfile)),
    '暂无片段长度统计。',
  )
})

test('document detail memoizes the chunk model by document snapshot and preview reference', () => {
  assert.match(mainSource, /const chunkDocumentSnapshot = useMemo\(/)
  assert.match(
    mainSource,
    /const chunkView = useMemo\(\s*\(\) => buildChunkPreviewModel\(\{ document: chunkDocumentSnapshot, chunkPreview \}\),\s*\[chunkDocumentSnapshot, chunkPreview\],\s*\)/,
  )
  assert.doesNotMatch(mainSource, /savedChunks:|formatChunkActualLabel/)
  assert.match(mainSource, /切片策略 \{formatChunkStrategyLabel\(chunkView\.profile\)\}/)
  assert.match(mainSource, /分块来源 <strong/)
  assert.match(mainSource, /<span>\{formatChunkTargetLabel\(chunkView\.profile\)\}<\/span>/)
  assert.match(mainSource, /<span className="toolbar-count">\{chunkCount\} 个片段<\/span>/)
})

test('effective overlap caps distinguish configured target, actual overlap, and shortened content', () => {
  assert.equal(effectiveChunkOverlapCharacters(200, 256), 85)
  assert.equal(effectiveChunkOverlapCharacters(40, 500), 40)
  assert.equal(effectiveChunkOverlapCharacters(0, 256), 0)
  assert.equal(effectiveChunkOverlapCharacters(200, null), 200)
  assert.equal(effectiveChunkOverlapCharacters(null, 256), null)

  const savedDocument = {
    chunk_min_characters: 0,
    chunk_max_characters: 256,
    chunk_overlap_characters: 200,
    chunking_strategy_version: 'recursive-boundaries-v2',
    chunks: [
      { sequence: 0, text: 'a'.repeat(167), overlap_characters: 0 },
      { sequence: 1, text: 'b'.repeat(247), overlap_characters: 79 },
      { sequence: 2, text: 'c'.repeat(247), overlap_characters: 66 },
    ],
  }
  // Historical saved chunks carry no effective field: never derive a new cap
  // that their measured overlap could contradict.
  const model = buildChunkPreviewModel({ document: savedDocument })
  assert.equal(model.profile.effective_overlap_characters, null)
  assert.equal(formatChunkTargetLabel(model.profile), '目标 0–256 字符 · 目标重叠 200')
  assert.equal(model.summary.targetOverlap, 200)
  assert.equal(model.summary.effectiveOverlap, null)
  assert.equal(model.summary.overlapLimited, false)
  assert.equal(model.summary.minOverlap, 0)
  assert.equal(model.summary.maxOverlap, 79)
  assert.equal(
    describeChunkOverlapConstraint(model.summary, model.profile),
    '配置目标重叠 200；实际重叠 0–79；未记录有效上限，不能据此推断新上限。',
  )

  const html = renderToStaticMarkup(React.createElement(ChunkPreviewSummary, {
    profile: model.profile,
    summary: model.summary,
    showOnlyAnomalies: false,
    onToggleOnlyAnomalies: () => {},
  }))
  assert.match(html, /配置目标重叠 200/)
  assert.doesNotMatch(html, /有效上限 85/)
  assert.match(html, /实际重叠 0–79/)
  assert.match(html, /未记录有效上限/)
  assert.doesNotMatch(html, /a{10}|b{10}|c{10}/)

  const preview = resolveChunkProfile(savedDocument, {
    chunk_min_characters: 0,
    chunk_max_characters: 256,
    chunk_overlap_characters: 200,
    effective_overlap_characters: 85,
    chunking_strategy_version: 'recursive-boundaries-v2',
    chunks: [],
  })
  assert.equal(preview.isPreview, true)
  assert.equal(preview.effective_overlap_characters, 85)
  assert.equal(formatChunkTargetLabel(preview), '目标 0–256 字符 · 目标重叠 200（最大长度约束下有效上限 85）')
  assert.equal(resolveChunkProfile({
    chunk_min_characters: 0,
    chunk_max_characters: 256,
    chunk_overlap_characters: 40,
    effective_overlap_characters: 90,
  }).effective_overlap_characters, null)
  // A missing field that older payloads defaulted to 0 is not a real cap.
  assert.equal(resolveChunkProfile({
    chunk_min_characters: 0,
    chunk_max_characters: 256,
    chunk_overlap_characters: 200,
    diagnostics: { effective_overlap_characters: 0 },
  }).effective_overlap_characters, null)

  // A fresh preview may derive the cap with the current rule.
  const derivedPreview = resolveChunkProfile(savedDocument, {
    chunk_min_characters: 0,
    chunk_max_characters: 256,
    chunk_overlap_characters: 200,
    chunks: [],
  })
  assert.equal(derivedPreview.effective_overlap_characters, 85)

  // A recorded cap the displayed chunks already exceed is not presented as
  // applying to them.
  const contradicted = buildChunkPreviewModel({
    document: {
      chunk_min_characters: 0,
      chunk_max_characters: 256,
      chunk_overlap_characters: 200,
      effective_overlap_characters: 85,
      chunks: [{ sequence: 0, text: 'x'.repeat(220), overlap_characters: 150 }],
    },
  })
  assert.equal(contradicted.profile.effective_overlap_characters, null)
  assert.equal(formatChunkTargetLabel(contradicted.profile), '目标 0–256 字符 · 目标重叠 200')
  assert.match(
    describeChunkOverlapConstraint(contradicted.summary, contradicted.profile),
    /配置目标重叠 200；实际重叠 150；未记录有效上限/,
  )
  assert.doesNotMatch(
    describeChunkOverlapConstraint(contradicted.summary, contradicted.profile),
    /有效上限 85/,
  )

  const reducedProfile = resolveChunkProfile({
    chunk_min_characters: 0,
    chunk_max_characters: 500,
    chunk_overlap_characters: 40,
    chunking_strategy_version: 'recursive-boundaries-v2',
  })
  const reducedModel = buildChunkPreviewModel({
    document: {
      chunk_min_characters: 0,
      chunk_max_characters: 500,
      chunk_overlap_characters: 40,
      chunking_strategy_version: 'recursive-boundaries-v2',
      chunks: [
        { sequence: 0, text: 'x'.repeat(200), overlap_characters: 0 },
        { sequence: 1, text: 'y'.repeat(210), overlap_characters: 10 },
      ],
    },
  })
  assert.equal(reducedProfile.effective_overlap_characters, null)
  assert.equal(reducedModel.summary.overlapLimited, false)
  assert.equal(
    describeChunkOverlapConstraint(reducedModel.summary, reducedModel.profile),
    '配置目标重叠 40；实际重叠 0–10；未记录有效上限，不能据此推断新上限。',
  )
})
