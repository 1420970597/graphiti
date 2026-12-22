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

export function effectiveChunkOverlapCharacters(overlap, maxCharacters) {
  const target = nonNegativeInteger(overlap)
  if (target === null) return null
  const max = positiveInteger(maxCharacters)
  if (max === null) return target
  return Math.min(target, Math.max(0, Math.floor((max - 1) / 3)))
}

function plausibleRecordedOverlap(recorded, overlap, maxCharacters) {
  if (recorded === null) return null
  if (overlap !== null && recorded > overlap) return null
  // Older payloads defaulted a missing field to 0; that cannot be a real cap
  // when a positive overlap was configured under a usable maximum.
  if (recorded === 0 && overlap !== null && overlap > 0) {
    if (maxCharacters === null || maxCharacters > 1) return null
  }
  return recorded
}

export function resolveChunkProfile(document = {}, chunkPreview = null) {
  const isPreview = chunkPreview !== null && chunkPreview !== undefined
  const source = isPreview ? chunkPreview : (document ?? {})
  const strategy = typeof source?.chunking_strategy_version === 'string'
    ? source.chunking_strategy_version.trim()
    : ''
  const min = nonNegativeInteger(source?.chunk_min_characters)
  const max = positiveInteger(source?.chunk_max_characters)
  const overlap = nonNegativeInteger(source?.chunk_overlap_characters)
  const recordedEffective = plausibleRecordedOverlap(
    nonNegativeInteger(source?.effective_overlap_characters)
      ?? nonNegativeInteger(source?.diagnostics?.effective_overlap_characters),
    overlap,
    max,
  )
  // A saved result only shows what the backend recorded. Deriving the cap with
  // today's rule could display a limit below the overlap those historical
  // chunks actually used; previews are fresh, so they may derive it.
  const effectiveOverlap = isPreview
    ? (recordedEffective ?? effectiveChunkOverlapCharacters(overlap, max))
    : recordedEffective
  return {
    isPreview,
    sourceLabel: isPreview ? '临时预览（未应用）' : '已保存分块',
    chunking_strategy_version: strategy,
    chunk_min_characters: min,
    chunk_max_characters: max,
    chunk_overlap_characters: overlap,
    effective_overlap_characters: effectiveOverlap,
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
  const overlapLabel = overlap !== null
    ? `目标重叠 ${overlap}`
    : '目标重叠未记录'
  const effectiveOverlap = nonNegativeInteger(profile?.effective_overlap_characters)
  const overlapLabelWithLimit = overlap !== null
    && effectiveOverlap !== null
    && effectiveOverlap < overlap
    ? `目标重叠 ${overlap}（最大长度约束下有效上限 ${effectiveOverlap}）`
    : overlapLabel
  return `${target} · ${overlapLabelWithLimit}`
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
  const targetOverlap = nonNegativeInteger(profile?.chunk_overlap_characters)
  const effectiveOverlap = nonNegativeInteger(profile?.effective_overlap_characters)
  const overlapLimited = (maxOverlap = null) =>
    targetOverlap !== null
    && effectiveOverlap !== null
    && effectiveOverlap < targetOverlap
    && (maxOverlap === null || maxOverlap <= effectiveOverlap)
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
      targetOverlap,
      effectiveOverlap,
      overlapLimited: overlapLimited(),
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
    targetOverlap,
    effectiveOverlap,
    overlapLimited: overlapLimited(maxOverlap),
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

export function describeChunkOverlapConstraint(summary = {}, profile = {}) {
  const target = nonNegativeInteger(summary?.targetOverlap)
    ?? nonNegativeInteger(profile?.chunk_overlap_characters)
  if (target === null || target === 0) return ''
  const effective = nonNegativeInteger(summary?.effectiveOverlap)
    ?? nonNegativeInteger(profile?.effective_overlap_characters)
  const max = positiveInteger(profile?.chunk_max_characters)
  const count = nonNegativeInteger(summary?.count) ?? 0
  const actual = count > 0
    ? `实际重叠 ${formatOverlapRange(summary?.minOverlap, summary?.maxOverlap)}`
    : ''
  const measuredMax = nonNegativeInteger(summary?.maxOverlap)
  const capExceeded = effective !== null && measuredMax !== null && measuredMax > effective
  if (capExceeded) {
    // Do not present a cap the displayed historical chunks already exceed.
    return [
      `配置目标重叠 ${target}`,
      ...(actual ? [actual] : []),
      '未记录适用于这些片段的有效上限，不能据此推断新上限',
    ].join('；') + '。'
  }
  if (effective !== null && effective < target) {
    const cap = max !== null
      ? `受最大字符数 ${max} 限制，有效上限 ${effective}`
      : `有效上限 ${effective}`
    const impact = count > 0 && summary.maxOverlap < effective
      ? '短块或结构前缀仍会进一步减少重叠'
      : '短块或结构前缀会自动减少重叠'
    return [
      `配置目标重叠 ${target}`,
      cap,
      ...(actual ? [actual] : []),
      `${impact}，重复内容不超过新增正文的一半`,
    ].join('；') + '。'
  }
  if (count > 0 && summary?.maxOverlap < target) {
    return `配置目标重叠 ${target}；${actual}；未记录有效上限，不能据此推断新上限。`
  }
  return ''
}

function compareChunkEntries(left, right) {
  const leftSequence = Number.isInteger(left.chunk?.sequence) ? left.chunk.sequence : left.index
  const rightSequence = Number.isInteger(right.chunk?.sequence) ? right.chunk.sequence : right.index
  return leftSequence - rightSequence || left.index - right.index
}

export function buildChunkPreviewModel({ document = {}, chunkPreview = null } = {}) {
  let profile = resolveChunkProfile(document, chunkPreview)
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
  let summary = summarizeEntries(entries, profile)
  if (
    summary.effectiveOverlap !== null
    && summary.maxOverlap !== null
    && summary.maxOverlap > summary.effectiveOverlap
  ) {
    // The displayed chunks already exceed the recorded cap: keep them visible
    // but do not present the cap as applying to them.
    profile = { ...profile, effective_overlap_characters: null }
    summary = summarizeEntries(entries, profile)
  }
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
  const overlapConstraint = describeChunkOverlapConstraint(summary, profile)
  return <div
    className={`chunk-preview-summary${profile.isPreview ? ' is-preview' : ''}`}
    role="group"
    aria-label="分块长度分布"
  >
    <p className="chunk-preview-distribution">{describeChunkLengthDistribution(summary)}</p>
    {overlapConstraint && <p className="chunk-preview-overlap-note">{overlapConstraint}</p>}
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
