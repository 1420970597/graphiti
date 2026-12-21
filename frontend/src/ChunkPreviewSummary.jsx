import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Tag } from '@openuidev/react-ui/Tag'

export const CHUNK_TEXT_PREVIEW_LIMIT = 260

export function unicodeLength(value) {
  return typeof value === 'string' ? Array.from(value).length : 0
}

export function truncateUnicode(value, limit = CHUNK_TEXT_PREVIEW_LIMIT) {
  const text = typeof value === 'string' ? value : ''
  const chars = Array.from(text)
  const max = Number.isInteger(limit) && limit >= 0 ? limit : CHUNK_TEXT_PREVIEW_LIMIT
  if (chars.length <= max) {
    return { text, truncated: false, length: chars.length }
  }
  return {
    text: `${chars.slice(0, max).join('')}…`,
    truncated: true,
    length: chars.length,
  }
}

function nonNegativeInteger(value) {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 ? value : null
}

function positiveInteger(value) {
  return typeof value === 'number' && Number.isInteger(value) && value > 0 ? value : null
}

export function resolveChunkProfile(document = {}, chunkPreview = null) {
  const isPreview = chunkPreview !== null && chunkPreview !== undefined
  const source = isPreview ? chunkPreview : (document ?? {})
  const strategy = typeof source?.chunking_strategy_version === 'string'
    ? source.chunking_strategy_version.trim()
    : ''
  return {
    isPreview,
    sourceLabel: isPreview ? '临时预览（未应用）' : '已保存分块',
    chunking_strategy_version: strategy,
    chunk_min_characters: nonNegativeInteger(source?.chunk_min_characters),
    chunk_max_characters: positiveInteger(source?.chunk_max_characters),
    chunk_overlap_characters: nonNegativeInteger(source?.chunk_overlap_characters),
  }
}

export function formatChunkStrategyLabel(profile = {}) {
  const strategy = typeof profile?.chunking_strategy_version === 'string'
    ? profile.chunking_strategy_version.trim()
    : ''
  if (strategy) return strategy
  return profile?.isPreview ? '未记录' : '历史未记录'
}

export function formatChunkTargetLabel(profile = {}) {
  const min = nonNegativeInteger(profile?.chunk_min_characters)
  const max = positiveInteger(profile?.chunk_max_characters)
  const overlap = nonNegativeInteger(profile?.chunk_overlap_characters)
  let target = '目标阈值未记录'
  if (min !== null && max !== null) {
    target = `目标 ${min}–${max} 字符`
  } else if (min !== null) {
    target = `目标 ≥${min} 字符`
  } else if (max !== null) {
    target = `目标 ≤${max} 字符`
  }
  const overlapLabel = overlap !== null ? `目标重叠 ${overlap}` : '目标重叠未记录'
  return `${target} · ${overlapLabel}`
}

function formatOverlapRange(min, max) {
  if (min === null || min === undefined || max === null || max === undefined) return '无'
  return min === max ? String(max) : `${min}–${max}`
}

export function chunkLengthStatus(chunk, profile = {}) {
  const length = unicodeLength(chunk?.text)
  const min = nonNegativeInteger(profile?.chunk_min_characters)
  const max = positiveInteger(profile?.chunk_max_characters)
  const overlap = nonNegativeInteger(chunk?.overlap_characters) ?? 0
  const belowMin = min !== null && min > 0 && length < min
  const overMax = max !== null && length > max
  return {
    length,
    overlap,
    belowMin,
    overMax,
    anomalous: belowMin || overMax,
  }
}

function summarizeEntries(entries, profile) {
  const minThreshold = nonNegativeInteger(profile?.chunk_min_characters)
  const maxThreshold = positiveInteger(profile?.chunk_max_characters)
  const count = entries.length
  if (!count) {
    return {
      count: 0,
      min: null,
      median: null,
      max: null,
      minOverlap: null,
      maxOverlap: null,
      minThreshold,
      maxThreshold,
      belowMin: minThreshold === null ? null : 0,
      overMax: maxThreshold === null ? null : 0,
      anomalyCount: 0,
    }
  }

  const lengths = new Array(count)
  let minOverlap = Number.POSITIVE_INFINITY
  let maxOverlap = 0
  let belowMin = 0
  let overMax = 0
  let anomalyCount = 0
  for (let index = 0; index < count; index += 1) {
    const entry = entries[index]
    lengths[index] = entry.length
    if (entry.overlap < minOverlap) minOverlap = entry.overlap
    if (entry.overlap > maxOverlap) maxOverlap = entry.overlap
    if (entry.belowMin) belowMin += 1
    if (entry.overMax) overMax += 1
    if (entry.anomalous) anomalyCount += 1
  }
  lengths.sort((left, right) => left - right)
  const middle = Math.floor(count / 2)
  const median = count % 2 === 1
    ? lengths[middle]
    : (lengths[middle - 1] + lengths[middle]) / 2
  return {
    count,
    min: lengths[0],
    median,
    max: lengths[count - 1],
    minOverlap,
    maxOverlap,
    minThreshold,
    maxThreshold,
    belowMin: minThreshold === null ? null : belowMin,
    overMax: maxThreshold === null ? null : overMax,
    anomalyCount,
  }
}

export function summarizeChunkLengths(chunks = [], profile = {}) {
  const list = Array.isArray(chunks) ? chunks : []
  return summarizeEntries(list.map((chunk) => chunkLengthStatus(chunk, profile)), profile)
}

export function describeChunkLengthDistribution(summary = {}) {
  if (!summary?.count) return '暂无片段长度统计。'
  const parts = [
    `最短 ${summary.min}`,
    `中位 ${summary.median}`,
    `最长 ${summary.max}`,
    `实际重叠 ${formatOverlapRange(summary.minOverlap, summary.maxOverlap)}`,
  ]
  if (summary.belowMin === null && summary.overMax === null) {
    parts.push('目标阈值未记录')
  } else {
    parts.push(summary.belowMin === null ? '最小阈值未记录' : `低于最小 ${summary.belowMin}`)
    parts.push(summary.overMax === null ? '最大阈值未记录' : `超过最大 ${summary.overMax}`)
  }
  return parts.join(' · ')
}

function compareChunkEntries(left, right) {
  const leftSequence = Number.isInteger(left.chunk?.sequence) ? left.chunk.sequence : left.index
  const rightSequence = Number.isInteger(right.chunk?.sequence) ? right.chunk.sequence : right.index
  return leftSequence - rightSequence || left.index - right.index
}

export function buildChunkPreviewModel({ document = {}, chunkPreview = null } = {}) {
  const profile = resolveChunkProfile(document, chunkPreview)
  const sourceChunks = profile.isPreview ? chunkPreview?.chunks : document?.chunks
  const rawChunks = Array.isArray(sourceChunks) ? sourceChunks : []
  const entries = rawChunks
    .map((chunk, index) => ({ chunk, index }))
    .sort(compareChunkEntries)
    .map(({ chunk, index }, sortedIndex) => ({
      chunk,
      index: sortedIndex,
      sequence: Number.isInteger(chunk?.sequence) ? chunk.sequence : sortedIndex,
      ...chunkLengthStatus(chunk, profile),
    }))
  return {
    profile,
    entries,
    summary: summarizeEntries(entries, profile),
  }
}

export function filterChunkEntries(entries = [], onlyAnomalies = false) {
  const list = Array.isArray(entries) ? entries : []
  return onlyAnomalies ? list.filter((entry) => entry?.anomalous) : list
}

export function chunkPageSlice(entries = [], page = 0, pageSize = 20) {
  const list = Array.isArray(entries) ? entries : []
  const size = positiveInteger(pageSize) ?? 20
  const lastPage = Math.max(0, Math.ceil(list.length / size) - 1)
  const requestedPage = Number.isInteger(page) && page >= 0 ? page : 0
  const currentPage = Math.min(requestedPage, lastPage)
  const start = currentPage * size
  const end = Math.min(start + size, list.length)
  return {
    page: currentPage,
    start,
    end,
    total: list.length,
    items: list.slice(start, end),
    hasPrevious: currentPage > 0,
    hasNext: end < list.length,
  }
}

export function ChunkLengthStatus({ entry }) {
  return <>
    <span className="chunk-length-value">{entry?.length ?? 0}</span>
    {entry?.belowMin && <Tag size="sm" variant="warning" text="低于目标" />}
    {entry?.overMax && <Tag size="sm" variant="danger" text="超过上限" />}
  </>
}

export function ChunkPreviewSummary({
  profile = {},
  summary = {},
  showOnlyAnomalies = false,
  onToggleOnlyAnomalies,
}) {
  const anomalyCount = summary.anomalyCount ?? 0
  const canFilter = anomalyCount > 0 && typeof onToggleOnlyAnomalies === 'function'
  return <div
    className={`chunk-preview-summary${profile.isPreview ? ' is-preview' : ''}`}
    role="group"
    aria-label="分块长度分布"
  >
    <p className="chunk-preview-distribution">{describeChunkLengthDistribution(summary)}</p>
    {canFilter && <div className="chunk-preview-summary-actions">
      <Button
        type="button"
        size="small"
        variant={showOnlyAnomalies ? 'primary' : 'secondary'}
        aria-pressed={showOnlyAnomalies}
        onClick={() => onToggleOnlyAnomalies(!showOnlyAnomalies)}
      >
        {showOnlyAnomalies ? `恢复完整列表（${summary.count}）` : `仅看异常（${anomalyCount}）`}
      </Button>
    </div>}
  </div>
}

export default ChunkPreviewSummary
