import React, { useEffect, useId, useRef, useState } from 'react'
import { loadGraphReviewEvidence } from './graph-review-evidence.js'
import './GraphEvidenceSource.css'

export const GRAPH_EVIDENCE_EXCERPT_LIMIT = 140

export const SOURCE_LOCATOR_KIND_LABELS = {
  pdf_page: 'PDF 页',
  paragraph: '段落',
  heading: '标题',
  list_item: '列表项',
  table_row: '表格行',
  code_block: '代码块',
  text_block: '文本块',
}

function safeText(value) {
  return typeof value === 'string' ? value : ''
}

function hasChunkReference(evidence) {
  return Boolean(safeText(evidence?.document_id) && safeText(evidence?.chunk_id))
}

export function validPageRange(pageStart, pageEnd) {
  if (!Number.isInteger(pageStart) || pageStart < 1) return null
  if (pageEnd == null) {
    return { start: pageStart, end: pageStart, label: `第 ${pageStart} 页` }
  }
  if (!Number.isInteger(pageEnd) || pageEnd < pageStart) return null
  return {
    start: pageStart,
    end: pageEnd,
    label: pageStart === pageEnd ? `第 ${pageStart} 页` : `第 ${pageStart}-${pageEnd} 页`,
  }
}

function pageRangeCovered(pageRange, sourcePageRange) {
  return Boolean(
    pageRange
    && sourcePageRange
    && pageRange.start >= sourcePageRange.start
    && pageRange.end <= sourcePageRange.end,
  )
}

export function formatBlockRangeLabel(blockStart, blockEnd) {
  if (!Number.isInteger(blockStart) || blockStart < 0) return ''
  if (Number.isInteger(blockEnd) && blockEnd >= blockStart) {
    return blockEnd === blockStart
      ? `块 ${blockStart + 1}`
      : `块 ${blockStart + 1}-${blockEnd + 1}`
  }
  return `块 ${blockStart + 1}`
}

export function formatCharRangeLabel(charStart, charEnd) {
  if (!Number.isInteger(charStart) || charStart < 0) return ''
  if (!Number.isInteger(charEnd) || charEnd < charStart) return ''
  return `字符 ${charStart}-${charEnd}`
}

export function formatTableRowLabel(tableIndex, rowIndex) {
  const parts = []
  if (Number.isInteger(tableIndex) && tableIndex >= 0) parts.push(`表 ${tableIndex + 1}`)
  if (Number.isInteger(rowIndex) && rowIndex >= 0) parts.push(`行 ${rowIndex + 1}`)
  return parts.join(' · ')
}

export function formatSectionPathLabel(sectionPath) {
  if (!Array.isArray(sectionPath)) return ''
  const parts = sectionPath.filter((part) => typeof part === 'string' && part.length > 0)
  if (!parts.length) return ''
  return `章节 ${parts.join(' / ')}`
}

export function sourceLocatorKindLabel(kind) {
  if (typeof kind !== 'string' || !kind) return ''
  return SOURCE_LOCATOR_KIND_LABELS[kind] ?? kind
}

export function formatSourceLocatorSummary(locator, { sourcePageRange = null } = {}) {
  if (!locator || typeof locator !== 'object' || Array.isArray(locator)) return ''
  const pieces = []
  const pageRange = validPageRange(locator.page_start, locator.page_end)
  if (pageRange && !pageRangeCovered(pageRange, sourcePageRange)) pieces.push(pageRange.label)
  pieces.push(...formatLocatorDetailsPieces(locator, { includeKind: false, includePage: false, includeModels: true }))
  if (!pieces.length && !(pageRange && pageRangeCovered(pageRange, sourcePageRange))) {
    const kindLabel = sourceLocatorKindLabel(locator.kind)
    if (kindLabel) pieces.push(kindLabel)
  }
  return pieces.join(' · ')
}

function formatEnrichmentModelLabel(locator) {
  if (!Array.isArray(locator?.enrichment_model_ids)) return ''
  const models = locator.enrichment_model_ids.filter(
    (modelId) => typeof modelId === 'string' && modelId.trim().length > 0,
  )
  return models.length ? `增强模型 ${models.join('、')}` : ''
}

function formatLocatorDetailsPieces(
  locator,
  { includeKind = false, includePage = false, includeModels = false } = {},
) {
  if (!locator || typeof locator !== 'object' || Array.isArray(locator)) return []
  const pieces = []
  if (includeKind) {
    const kindLabel = sourceLocatorKindLabel(locator.kind)
    if (kindLabel) pieces.push(kindLabel)
  }
  if (includePage) {
    const pageRange = validPageRange(locator.page_start, locator.page_end)
    if (pageRange) pieces.push(pageRange.label)
  }
  const blockLabel = formatBlockRangeLabel(locator.block_start, locator.block_end)
  if (blockLabel) pieces.push(blockLabel)
  const tableLabel = formatTableRowLabel(locator.table_index, locator.row_index)
  if (tableLabel) pieces.push(tableLabel)
  const sectionLabel = formatSectionPathLabel(locator.section_path)
  if (sectionLabel) pieces.push(sectionLabel)
  const charLabel = formatCharRangeLabel(locator.char_start, locator.char_end)
  if (charLabel) pieces.push(charLabel)
  if (includeModels) {
    const modelLabel = formatEnrichmentModelLabel(locator)
    if (modelLabel) pieces.push(modelLabel)
  }
  return pieces
}

export function formatSourceLocatorDetails(locator) {
  return formatLocatorDetailsPieces(locator, {
    includeKind: true,
    includePage: true,
    includeModels: true,
  }).join(' · ')
}

export function summarizeEvidenceLocators({ pageStart = null, pageEnd = null, locators = [] } = {}) {
  const safeLocators = Array.isArray(locators) ? locators : []
  let pageRange = validPageRange(pageStart, pageEnd)
  const locatorPages = safeLocators
    .map((locator) => validPageRange(locator?.page_start, locator?.page_end))
    .filter(Boolean)
  if (!pageRange && locatorPages.length) {
    const start = Math.min(...locatorPages.map((range) => range.start))
    const end = Math.max(...locatorPages.map((range) => range.end))
    pageRange = validPageRange(start, end)
  }
  const rows = safeLocators.map((locator, index) => ({
    index,
    label: formatSourceLocatorDetails(locator),
    summaryLabel: formatSourceLocatorSummary(locator, { sourcePageRange: pageRange }),
  }))
  const kinds = []
  let minBlock = null
  let maxBlock = null
  for (const locator of safeLocators) {
    if (!locator || typeof locator !== 'object') continue
    const kindLabel = sourceLocatorKindLabel(locator.kind)
    if (kindLabel && !kinds.includes(kindLabel)) kinds.push(kindLabel)
    if (Number.isInteger(locator.block_start) && locator.block_start >= 0) {
      minBlock = minBlock === null
        ? locator.block_start
        : Math.min(minBlock, locator.block_start)
      const blockEnd = Number.isInteger(locator.block_end) && locator.block_end >= locator.block_start
        ? locator.block_end
        : locator.block_start
      maxBlock = maxBlock === null ? blockEnd : Math.max(maxBlock, blockEnd)
    }
  }
  let structureBrief = ''
  if (safeLocators.length > 0 && !pageRange) {
    const parts = []
    const kindBrief = kinds.length > 3
      ? `${kinds.slice(0, 3).join('、')}等`
      : kinds.join('、')
    if (kindBrief) parts.push(kindBrief)
    if (minBlock !== null && maxBlock !== null) {
      parts.push(minBlock === maxBlock
        ? `块 ${minBlock + 1}`
        : `块 ${minBlock + 1}-${maxBlock + 1}`)
    }
    structureBrief = parts.length ? parts.join(' · ') : '结构定位'
  }
  return {
    count: safeLocators.length,
    pageRange,
    rows,
    kinds,
    structureBrief,
  }
}

export function truncateEvidenceExcerpt(excerpt, limit = GRAPH_EVIDENCE_EXCERPT_LIMIT) {
  const value = safeText(excerpt)
  const chars = Array.from(value)
  const max = Number.isInteger(limit) && limit >= 0 ? limit : GRAPH_EVIDENCE_EXCERPT_LIMIT
  if (chars.length <= max) {
    return { text: value, truncated: false, length: chars.length }
  }
  return {
    text: `${chars.slice(0, max).join('')}…`,
    truncated: true,
    length: chars.length,
  }
}

export function graphEvidenceContextKey({
  sessionKey = '',
  roles = [],
  graphScope = '',
  relationKey = '',
  evidence = {},
} = {}) {
  const roleKey = Array.isArray(roles) ? [...roles].map(String).sort().join(',') : ''
  return JSON.stringify([
    safeText(sessionKey),
    roleKey,
    safeText(graphScope),
    safeText(relationKey),
    safeText(evidence?.episode_id),
    safeText(evidence?.document_id),
    safeText(evidence?.chunk_id),
    safeText(evidence?.chunk_sha256),
    safeText(evidence?.file_sha256),
  ])
}

export function graphEvidenceExpansionPlan({
  expanded = false,
  allowed = true,
  preloaded = false,
  status = 'idle',
  loadedContextKey = '',
  contextKey = '',
} = {}) {
  if (!allowed) return { expanded: false, load: false }
  if (expanded) return { expanded: false, load: false }
  if (preloaded) return { expanded: true, load: false }
  const loadedCurrent = Boolean(contextKey) && loadedContextKey === contextKey
  return {
    expanded: true,
    load: !(loadedCurrent && (status === 'loading' || status === 'ready')),
  }
}

export function isCurrentGraphEvidenceResponse({
  requestId,
  activeRequestId,
  contextKey,
  activeContextKey,
  sessionKey,
  activeSessionKey,
  allowed = true,
} = {}) {
  return Boolean(allowed)
    && requestId === activeRequestId
    && Boolean(contextKey)
    && contextKey === activeContextKey
    && sessionKey === activeSessionKey
}

export function classifyGraphEvidenceSourceError(error) {
  const raw = typeof error?.message === 'string'
    ? error.message.trim()
    : String(error ?? '').trim()
  if (!raw) return { status: 'error', message: '完整来源读取失败，请稍后重试。' }
  const normalized = raw.toLocaleLowerCase()
  if (
    raw.includes('来源分块已变化')
    || raw.includes('来源分块与当前文档或分块标识不一致')
    || raw.includes('摘要')
    || normalized.includes('sha256')
    || normalized.includes('hash')
  ) {
    return {
      status: 'stale',
      message: '来源分块已变化或与当前证据不一致，请重新检索后重试。',
    }
  }
  if (raw.includes('来源记录缺少文档或分块标识')) {
    return { status: 'error', message: raw }
  }
  return { status: 'error', message: `完整来源读取失败：${raw}` }
}

export async function loadGraphEvidenceChunk(evidence, getChunks) {
  if (!evidence || typeof evidence !== 'object') {
    throw new Error('来源记录缺少文档或分块标识')
  }
  const documentId = safeText(evidence.document_id)
  const chunkId = safeText(evidence.chunk_id)
  const expectedChunkSha256 = safeText(evidence.chunk_sha256)
  if (!documentId || !chunkId) throw new Error('来源记录缺少文档或分块标识')
  if (!/^[0-9a-f]{64}$/.test(expectedChunkSha256)) {
    throw new Error('来源记录缺少有效分块摘要')
  }
  if (typeof getChunks !== 'function') throw new Error('完整来源读取不可用')
  const guardedGetChunks = async (requestedDocumentId, requestedChunkIds) => {
    const chunks = await getChunks(requestedDocumentId, requestedChunkIds)
    if (!Array.isArray(chunks)) throw new Error('来源分块响应无效')
    const requestedIds = new Set(requestedChunkIds)
    for (const chunk of chunks) {
      if (
        !chunk
        || typeof chunk !== 'object'
        || chunk.document_id !== requestedDocumentId
        || typeof chunk.chunk_id !== 'string'
        || !requestedIds.has(chunk.chunk_id)
      ) {
        throw new Error('来源分块与当前文档或分块标识不一致')
      }
      if (typeof chunk.text !== 'string' || chunk.text.length === 0) {
        throw new Error('来源分块响应缺少正文文本')
      }
      if (typeof chunk.text_sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(chunk.text_sha256)) {
        throw new Error('来源分块响应缺少有效摘要')
      }
    }
    return chunks
  }
  const loaded = await loadGraphReviewEvidence({ evidence: [evidence] }, guardedGetChunks)
  const item = loaded?.[0]
  if (!item || typeof item.full_excerpt !== 'string' || item.full_excerpt.length === 0) {
    throw new Error('来源分块响应缺少正文文本')
  }
  return {
    document_id: item.document_id,
    chunk_id: item.chunk_id,
    full_excerpt: item.full_excerpt,
  }
}

export function GraphEvidenceSourceMeta({
  title = '',
  fallbackTitle = '',
  pageStart = null,
  pageEnd = null,
  locators = [],
  showTitle = true,
  titleTag: TitleTag = 'span',
  fallbackLabel = '',
  className = '',
}) {
  const resolvedTitle = safeText(title) || safeText(fallbackTitle)
  const summary = summarizeEvidenceLocators({ pageStart, pageEnd, locators })
  const singleRow = summary.count === 1 ? summary.rows[0] : null
  const singleLabel = singleRow?.summaryLabel || ''
  const showFallback = Boolean(fallbackLabel) && (
    summary.count === 0 || (summary.count === 1 && !singleRow?.label)
  )
  return <div className={`graph-evidence-source-meta${className ? ` ${className}` : ''}`}>
    {showTitle && resolvedTitle && <TitleTag className="graph-evidence-source-title">{resolvedTitle}</TitleTag>}
    {summary.pageRange && <span className="graph-evidence-source-pages">{summary.pageRange.label}</span>}
    {summary.count > 1 && summary.structureBrief && <span className="graph-evidence-source-structure">{summary.structureBrief}</span>}
    {summary.count === 1 && singleLabel && <span className="graph-evidence-locator-single">{singleLabel}</span>}
    {showFallback && <span className="graph-evidence-locator-fallback">{fallbackLabel}</span>}
    {summary.count > 1 && <details className="graph-evidence-locators">
      <summary>查看 {summary.count} 个来源定位</summary>
      <ol className="graph-evidence-locator-list" aria-label="完整来源定位" title="字符区间为原始 0 起始、右开偏移">
        {summary.rows.map((row) => <li key={row.index}>{row.label || `来源定位 ${row.index + 1}`}</li>)}
      </ol>
    </details>}
  </div>
}

export function GraphEvidenceExcerpt({
  evidence,
  sessionKey = '',
  roles = [],
  graphScope = '',
  relationKey = '',
  getChunks,
}) {
  const preloadedFullText = typeof evidence?.full_excerpt === 'string' ? evidence.full_excerpt : null
  const preloaded = preloadedFullText !== null
  const canExpand = hasChunkReference(evidence)
  const excerptInfo = truncateEvidenceExcerpt(evidence?.excerpt)
  const contextKey = graphEvidenceContextKey({
    sessionKey,
    roles,
    graphScope,
    relationKey,
    evidence,
  })
  const panelId = useId()
  const requestRef = useRef(0)
  const mountedRef = useRef(true)
  const contextKeyRef = useRef(contextKey)
  const sessionKeyRef = useRef(safeText(sessionKey))
  const allowedRef = useRef(canExpand || preloaded)
  contextKeyRef.current = contextKey
  sessionKeyRef.current = safeText(sessionKey)
  allowedRef.current = canExpand || preloaded
  const [expanded, setExpanded] = useState(false)
  const [loadState, setLoadState] = useState({
    status: 'idle',
    contextKey: '',
    fullText: '',
    error: '',
  })

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestRef.current += 1
    }
  }, [])

  useEffect(() => {
    requestRef.current += 1
    setExpanded(false)
    setLoadState({ status: 'idle', contextKey: '', fullText: '', error: '' })
  }, [contextKey])

  async function requestFullSource() {
    if (preloaded) {
      setLoadState({
        status: 'ready',
        contextKey,
        fullText: preloadedFullText,
        error: '',
      })
      return
    }
    if (!canExpand) {
      setLoadState({
        status: 'error',
        contextKey,
        fullText: '',
        error: '来源记录缺少文档或分块标识',
      })
      return
    }
    const requestId = ++requestRef.current
    const requestContextKey = contextKey
    const requestSessionKey = safeText(sessionKey)
    setLoadState({
      status: 'loading',
      contextKey: requestContextKey,
      fullText: '',
      error: '',
    })
    try {
      const loaded = await loadGraphEvidenceChunk(evidence, getChunks)
      if (!mountedRef.current || !isCurrentGraphEvidenceResponse({
        requestId,
        activeRequestId: requestRef.current,
        contextKey: requestContextKey,
        activeContextKey: contextKeyRef.current,
        sessionKey: requestSessionKey,
        activeSessionKey: sessionKeyRef.current,
        allowed: allowedRef.current,
      })) return
      setLoadState({
        status: 'ready',
        contextKey: requestContextKey,
        fullText: loaded.full_excerpt,
        error: '',
      })
    } catch (error) {
      if (!mountedRef.current || !isCurrentGraphEvidenceResponse({
        requestId,
        activeRequestId: requestRef.current,
        contextKey: requestContextKey,
        activeContextKey: contextKeyRef.current,
        sessionKey: requestSessionKey,
        activeSessionKey: sessionKeyRef.current,
        allowed: allowedRef.current,
      })) return
      const classified = classifyGraphEvidenceSourceError(error)
      setLoadState({
        status: classified.status,
        contextKey: requestContextKey,
        fullText: '',
        error: classified.message,
      })
    }
  }

  function toggleFullSource() {
    const currentStatus = loadState.contextKey === contextKey ? loadState.status : 'idle'
    const plan = graphEvidenceExpansionPlan({
      expanded,
      allowed: canExpand || preloaded,
      preloaded,
      status: currentStatus,
      loadedContextKey: loadState.contextKey,
      contextKey,
    })
    setExpanded(plan.expanded)
    if (plan.expanded && plan.load) {
      void requestFullSource()
    }
  }

  const currentState = loadState.contextKey === contextKey
    ? loadState
    : { status: 'idle', contextKey: '', fullText: '', error: '' }

  if (excerptInfo.length === 0 && !canExpand && !preloaded) return null

  return <div className="graph-evidence-excerpt-block">
    {excerptInfo.length > 0 && <p className="graph-evidence-excerpt">{excerptInfo.text}</p>}
    {excerptInfo.truncated && <p className="graph-evidence-excerpt-note">
      摘录节选（前 {GRAPH_EVIDENCE_EXCERPT_LIMIT} 字）
    </p>}
    {(canExpand || preloaded) && <>
      <button
        type="button"
        className="graph-evidence-full-toggle"
        aria-expanded={expanded}
        aria-controls={panelId}
        onClick={toggleFullSource}
      >{expanded ? '收起完整来源分块' : '查看完整来源分块'}</button>
      {expanded && <div
        id={panelId}
        className="graph-evidence-full-panel"
        role="region"
        aria-label="完整来源分块"
      >
        {preloaded
          ? <p className="graph-evidence-full-text">{preloadedFullText}</p>
          : <>
            {currentState.status === 'loading' && <p className="graph-evidence-full-state" role="status">
              正在读取完整来源分块…
            </p>}
            {currentState.status === 'error' && <div className="graph-evidence-full-error">
              <p role="alert">{currentState.error}</p>
              <button type="button" className="graph-evidence-retry" onClick={() => { void requestFullSource() }}>重试</button>
            </div>}
            {currentState.status === 'stale' && <div className="graph-evidence-full-stale">
              <p role="alert">{currentState.error}</p>
              <button type="button" className="graph-evidence-retry" onClick={() => { void requestFullSource() }}>重试</button>
            </div>}
            {currentState.status === 'ready' && <p className="graph-evidence-full-text">{currentState.fullText}</p>}
          </>}
      </div>}
    </>}
  </div>
}
