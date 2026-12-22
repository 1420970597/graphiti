// Small normalizers for API payloads. They keep every valid legacy field and
// only default the values the UI dereferences, so one malformed record cannot
// crash a whole page.

export function isRecord(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

export function normalizeRecordList(value) {
  return Array.isArray(value) ? value.filter(isRecord) : []
}

// Roles only grant capabilities when they arrive as exact strings in an array.
// Never coerce a scalar, object, or substring into a role.
export function normalizeRoleList(value) {
  return Array.isArray(value) ? value.filter((role) => typeof role === 'string') : []
}

export function normalizeIdentity(value) {
  if (!isRecord(value)) return null
  return {
    ...value,
    subject: typeof value.subject === 'string' ? value.subject : '',
    roles: normalizeRoleList(value.roles),
    corpus_ids: Array.isArray(value.corpus_ids)
      ? value.corpus_ids.filter((item) => typeof item === 'string')
      : null,
    graph_scopes: Array.isArray(value.graph_scopes)
      ? value.graph_scopes.filter((item) => typeof item === 'string')
      : null,
  }
}

export function documentSourceFormatLabel(value) {
  if (typeof value !== 'string') return '未知格式'
  const format = value.trim()
  return format ? format.toUpperCase() : '未知格式'
}

export function normalizeRewardTotal(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value)
    return Number.isFinite(parsed) ? parsed : null
  }
  return null
}

export function formatRewardScore(reward) {
  const total = normalizeRewardTotal(isRecord(reward) ? reward.total : null)
  return total === null ? '未评分' : total.toFixed(3)
}

export function bestCompletionRewardTotal(completions) {
  if (!Array.isArray(completions)) return null
  const totals = completions
    .map((completion) => normalizeRewardTotal(isRecord(completion?.reward) ? completion.reward.total : null))
    .filter((total) => total !== null)
  return totals.length ? Math.max(...totals) : null
}

export function formatBestCompletionReward(completions) {
  const total = bestCompletionRewardTotal(completions)
  return total === null ? '未评分' : `最高分 ${total.toFixed(3)}`
}

export function normalizeCompletionList(value) {
  if (!Array.isArray(value)) return []
  return value.filter(isRecord).map((item) => ({
    ...item,
    completion_id: typeof item.completion_id === 'string' ? item.completion_id : '',
    answer: typeof item.answer === 'string' ? item.answer : '',
    think: typeof item.think === 'string' ? item.think : '',
  }))
}

export function normalizeSample(value) {
  if (!isRecord(value)) return null
  return {
    ...value,
    completions: normalizeCompletionList(value.completions),
    evidence: Array.isArray(value.evidence) ? value.evidence.filter(isRecord) : [],
  }
}

export function normalizeSampleList(value) {
  return Array.isArray(value) ? value.map(normalizeSample).filter(Boolean) : []
}

export function normalizeUser(value) {
  if (!isRecord(value)) return null
  return {
    ...value,
    user_id: typeof value.user_id === 'string' ? value.user_id : '',
    username: typeof value.username === 'string' ? value.username : '',
    roles: normalizeRoleList(value.roles),
    corpus_ids: Array.isArray(value.corpus_ids)
      ? value.corpus_ids.filter((item) => typeof item === 'string')
      : null,
    graph_scopes: Array.isArray(value.graph_scopes)
      ? value.graph_scopes.filter((item) => typeof item === 'string')
      : null,
  }
}

export function normalizeUserList(value) {
  return Array.isArray(value) ? value.map(normalizeUser).filter(Boolean) : []
}
