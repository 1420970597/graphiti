// Bounded batch review helpers.
//
// Batch review is a client-side loop over the existing single-sample review
// endpoint. It never widens what the queue shows: only explicitly selected,
// currently visible needs_review rows that carry a content revision token
// qualify. Every row keeps its own request, audit record and outcome.

export const MAX_BATCH_REVIEW_SELECTION = 20

export function createEmptyBatchReviewState() {
  return { running: false, action: '', error: '', outcomes: [], summary: null }
}

// The page envelope is optional for older servers: keep only well-formed
// sample-id/token pairs instead of trusting arbitrary JSON.
export function normalizeReviewTokens(value) {
  const tokens = {}
  if (!value || typeof value !== 'object' || Array.isArray(value)) return tokens
  for (const [sampleId, token] of Object.entries(value)) {
    if (typeof sampleId === 'string' && sampleId && typeof token === 'string' && token) {
      tokens[sampleId] = token
    }
  }
  return tokens
}

export function mergeReviewTokens(current, pageTokens, { append = false } = {}) {
  const incoming = normalizeReviewTokens(pageTokens)
  if (!append) return incoming
  const merged = { ...(current ?? {}) }
  return Object.assign(merged, incoming)
}

function sampleRowId(row) {
  return typeof row?.sample_id === 'string' ? row.sample_id : ''
}

// Offset pages can overlap when rows change between requests. Merge by sample
// id so a row appears once, at its first position, with the newest payload.
export function upsertSampleRows(current, incoming) {
  const rows = []
  const indexById = new Map()
  const sources = [
    ...(Array.isArray(current) ? current : []),
    ...(Array.isArray(incoming) ? incoming : []),
  ]
  for (const row of sources) {
    const sampleId = sampleRowId(row)
    if (sampleId && indexById.has(sampleId)) {
      rows[indexById.get(sampleId)] = row
      continue
    }
    if (sampleId) indexById.set(sampleId, rows.length)
    rows.push(row)
  }
  return rows
}

export function isBatchReviewEligible(sample, tokens) {
  const sampleId = typeof sample?.sample_id === 'string' ? sample.sample_id : ''
  return Boolean(
    sampleId
    && sample.status === 'needs_review'
    // A stored DPO decision belongs to the single-item flow, where the
    // preference pair and its reason are shown together. Batch never
    // approves or rewrites a preference implicitly.
    && !sample.chosen
    && !sample.rejected
    && typeof tokens?.[sampleId] === 'string'
    && tokens[sampleId],
  )
}

// Keep only selections that are still visible and whose content token did not
// change. A changed token means the reviewer's captured revision is stale, so
// the explicit selection has to be made again rather than silently retargeted.
export function pruneBatchReviewSelection(selection, samples, tokens) {
  const next = new Map()
  if (!(selection instanceof Map)) return next
  const visible = new Map()
  for (const sample of Array.isArray(samples) ? samples : []) {
    if (isBatchReviewEligible(sample, tokens)) visible.set(sample.sample_id, tokens[sample.sample_id])
  }
  for (const [sampleId, token] of selection) {
    if (visible.get(sampleId) === token) next.set(sampleId, token)
  }
  return next
}

export function toggleBatchReviewSelection(
  selection,
  sampleId,
  token,
  { limit = MAX_BATCH_REVIEW_SELECTION } = {},
) {
  const current = selection instanceof Map ? new Map(selection) : new Map()
  if (current.has(sampleId)) {
    current.delete(sampleId)
    return current
  }
  if (typeof sampleId !== 'string' || !sampleId) return current
  if (typeof token !== 'string' || !token) return current
  if (current.size >= limit) return current
  current.set(sampleId, token)
  return current
}

// Resolve the selection against the current visible window, preserving the
// queue order so the serial loop matches what the reviewer sees. Duplicate row
// ids collapse to one target: the bound is on writes, not rendered checkboxes.
export function batchReviewTargets(selection, samples, tokens) {
  const rows = Array.isArray(samples) ? samples : []
  const targets = []
  const seen = new Set()
  for (let index = 0; index < rows.length; index += 1) {
    const sample = rows[index]
    const sampleId = sample?.sample_id
    if (typeof sampleId !== 'string' || !sampleId || seen.has(sampleId)) continue
    if (!(selection instanceof Map) || !selection.has(sampleId)) continue
    if (!isBatchReviewEligible(sample, tokens)) continue
    const token = selection.get(sampleId)
    if (tokens[sampleId] !== token) continue
    seen.add(sampleId)
    targets.push({ sampleId, token, index })
  }
  return targets
}

export function classifyBatchReviewError(error) {
  const status = Number(error?.status)
  if (status === 401 || status === 403) return 'unauthorized'
  if (status === 412 || status === 409 || status === 422) return 'refused'
  if (Number.isInteger(status) && status >= 400 && status < 500) return 'refused'
  // Network failures, timeouts and server errors leave the write outcome
  // unknown: it may have committed, so it must never be retried automatically.
  return 'unknown'
}

export function summarizeBatchReviewOutcomes(outcomes, remaining = 0) {
  const counts = { completed: 0, refused: 0, unauthorized: 0, unknown: 0 }
  for (const outcome of Array.isArray(outcomes) ? outcomes : []) {
    if (outcome?.result === 'completed') counts.completed += 1
    else if (outcome?.result === 'unauthorized') counts.unauthorized += 1
    else if (outcome?.result === 'refused') counts.refused += 1
    else counts.unknown += 1
  }
  const left = Math.max(0, Number(remaining) || 0)
  return {
    ...counts,
    remaining: left,
    total: counts.completed + counts.refused + counts.unauthorized + counts.unknown + left,
  }
}

export function formatBatchReviewSummary(summary) {
  if (!summary) return ''
  const parts = []
  if (summary.completed) parts.push(`已完成 ${summary.completed} 条`)
  if (summary.refused) parts.push(`被拒绝 ${summary.refused} 条（内容已变化或校验失败，未重试）`)
  if (summary.unauthorized) parts.push(`无权限 ${summary.unauthorized} 条`)
  if (summary.unknown) parts.push(`结果未知 ${summary.unknown} 条（请刷新核对，未重试）`)
  if (summary.remaining) parts.push(`剩余 ${summary.remaining} 条未提交`)
  return parts.length ? `${parts.join('；')}。` : '没有提交任何样本。'
}

export function formatBatchReviewOutcome(outcome) {
  switch (outcome?.result) {
    case 'completed':
      return '已提交'
    case 'refused':
      return '被拒绝，未重试'
    case 'unauthorized':
      return '无权限'
    default:
      return '结果未知，未重试'
  }
}
