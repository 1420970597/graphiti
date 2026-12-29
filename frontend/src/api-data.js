// Small normalizers for API payloads. They keep every valid legacy field and
// only default the values the UI dereferences, so one malformed record cannot
// crash a whole page.

export function isRecord(value) {
  return Boolean(value) && typeof value === 'object' && !Array.isArray(value)
}

export function normalizeRecordList(value) {
  return Array.isArray(value) ? value.filter(isRecord) : []
}

function strictStringArray(value) {
  return Array.isArray(value) && value.every((item) => typeof item === 'string')
}

function nullableStrictStringArray(value) {
  return value === null || strictStringArray(value)
}

function stringList(value) {
  return Array.isArray(value) ? value.filter((item) => typeof item === 'string') : []
}

// Roles only grant capabilities when they arrive as exact strings in an array.
// Never coerce a scalar, object, or substring into a role.
export function normalizeRoleList(value) {
  return stringList(value)
}

export function isVerifiedSessionIdentity(identity) {
  return isRecord(identity)
    && typeof identity.subject === 'string'
    && identity.subject.trim() !== ''
    && (identity.user_id === null || typeof identity.user_id === 'string')
    && strictStringArray(identity.roles)
    && identity.roles.length > 0
    && nullableStrictStringArray(identity.corpus_ids)
    && nullableStrictStringArray(identity.graph_scopes)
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

// Keep only display fields that React can safely render. A missing or dirty
// total becomes null, and dimensions are dropped when they cannot be
// serialized (circular values, BigInt) so rendering never throws.
export function normalizeReward(value) {
  if (!isRecord(value)) return null
  let dimensions = null
  if (isRecord(value.dimensions)) {
    try {
      if (typeof JSON.stringify(value.dimensions) === 'string') dimensions = value.dimensions
    } catch {
      dimensions = null
    }
  }
  return {
    ...value,
    total: normalizeRewardTotal(value.total),
    rationale: typeof value.rationale === 'string' ? value.rationale : '',
    reward_model_version: typeof value.reward_model_version === 'string'
      ? value.reward_model_version
      : '',
    dimensions,
  }
}

export function formatRewardScore(reward) {
  const total = normalizeRewardTotal(isRecord(reward) ? reward.total : null)
  return total === null ? '未评分' : total.toFixed(3)
}

export function bestCompletionRewardTotal(completions) {
  if (!Array.isArray(completions)) return null
  let best = null
  for (const completion of completions) {
    const total = normalizeRewardTotal(isRecord(completion?.reward) ? completion.reward.total : null)
    if (total !== null && (best === null || total > best)) best = total
  }
  return best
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
    reward: normalizeReward(item.reward),
  }))
}

export function normalizeSample(value) {
  if (!isRecord(value)) return null
  return {
    ...value,
    sample_id: typeof value.sample_id === 'string' ? value.sample_id : '',
    completions: normalizeCompletionList(value.completions),
    evidence: Array.isArray(value.evidence) ? value.evidence.filter(isRecord) : [],
  }
}

export function normalizeSampleList(value) {
  return Array.isArray(value) ? value.map(normalizeSample).filter(Boolean) : []
}

// Display values stay readable for every record. mutationSafe is the separate
// gate for edit/toggle requests: a row with a missing user_id, mixed role or
// scope arrays, or non-nullable dirty scopes must never submit a mutation with
// a synthetic identity or a silent scope/role default.
export function normalizeUser(value) {
  if (!isRecord(value)) return null
  const userId = typeof value.user_id === 'string' ? value.user_id.trim() : ''
  return {
    ...value,
    user_id: userId,
    username: typeof value.username === 'string' ? value.username : '',
    roles: normalizeRoleList(value.roles),
    corpus_ids: Array.isArray(value.corpus_ids) ? stringList(value.corpus_ids) : null,
    graph_scopes: Array.isArray(value.graph_scopes) ? stringList(value.graph_scopes) : null,
    mutationSafe: Boolean(userId)
      && userId === value.user_id
      && typeof value.is_active === 'boolean'
      && strictStringArray(value.roles)
      && value.roles.length > 0
      && nullableStrictStringArray(value.corpus_ids)
      && nullableStrictStringArray(value.graph_scopes),
  }
}

export function normalizeUserList(value) {
  return Array.isArray(value) ? value.map(normalizeUser).filter(Boolean) : []
}

// Session descriptors are display-only: the API returns an opaque id and
// timestamps, never the bearer token or its hash. Rows without an id cannot be
// acted on, so they are dropped instead of rendered with a synthetic identity.
export function normalizeSessionList(value) {
  const sessions = isRecord(value) && Array.isArray(value.sessions) ? value.sessions : []
  return sessions
    .filter(isRecord)
    .map((session) => ({
      session_id: typeof session.session_id === 'string' ? session.session_id : '',
      created_at: typeof session.created_at === 'string' ? session.created_at : '',
      expires_at: typeof session.expires_at === 'string' ? session.expires_at : '',
      current: session.current === true,
    }))
    .filter((session) => session.session_id)
}

// Runtime policy values are display-only here. A missing or dirty boolean is
// shown as the safe default (off) rather than coerced from a string, and the
// override stays null when the deployment default, not a saved value, applies.
export function normalizeSystemSettings(value) {
  const source = isRecord(value) ? value : {}
  return {
    scenario_review_separation: source.scenario_review_separation === true,
    scenario_review_separation_override:
      typeof source.scenario_review_separation_override === 'boolean'
        ? source.scenario_review_separation_override
        : null,
    scenario_review_separation_updated_at:
      typeof source.scenario_review_separation_updated_at === 'string'
        ? source.scenario_review_separation_updated_at
        : '',
    scenario_review_separation_updated_by:
      typeof source.scenario_review_separation_updated_by === 'string'
        ? source.scenario_review_separation_updated_by
        : '',
  }
}

export function readUserScopeField(value, existing) {
  const text = String(value ?? '')
  // Single-line inputs strip CR/LF. Preserve the original array when the
  // displayed value is unchanged, including commas within a scope ID.
  if (existing !== undefined && text === (existing?.join(', ') ?? '').replace(/[\r\n]/g, '')) {
    return existing
  }
  const items = text.split(',').map((item) => item.trim()).filter(Boolean)
  return items.length ? items : null
}
