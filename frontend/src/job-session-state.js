import { formatUserFacingError } from './user-facing-errors.js'

export const JOB_STORAGE_KEY = 'graphitiBusinessJobs'
const SESSION_TOKEN_KEY = 'graphitiBusinessToken'
const ACTIVE_JOB_STATUSES = new Set(['queued', 'running', 'retry_wait'])
const TERMINAL_JOB_STATUSES = new Set(['succeeded', 'failed', 'cancelled'])
const MAX_RECENT_JOBS = 100

// Local-only UI context that may be backfilled when a server projection omits it.
// Server-owned fields (status, progress, stage, cancellation, result, error,
// updated_at, ...) always come from the server record, including explicit
// false/null/0/'' values.
export const LOCAL_JOB_CONTEXT_FIELDS = Object.freeze([
  'cancellationRequestSeq',
  'cancellationSaving',
  'document_title',
  'graphScope',
  'page_numbers',
  'pollError',
  'sessionTracked',
  'snapshot',
])

// Request sequence of the newest server response applied to a job. It is local
// metadata and is never rendered or sent back to the API. It is only a fallback
// ordering signal for servers that do not expose a record version.
export const JOB_SERVER_SEQ_FIELD = 'serverSeq'

let serverJobSeq = 0

export function nextServerJobSeq() {
  serverJobSeq += 1
  return serverJobSeq
}

export function withServerJobSeq(job, seq = nextServerJobSeq()) {
  return { ...job, [JOB_SERVER_SEQ_FIELD]: seq }
}

function serverJobSeqOf(job) {
  const seq = job?.[JOB_SERVER_SEQ_FIELD]
  return typeof seq === 'number' && Number.isFinite(seq) ? seq : null
}

// ISO-8601 timestamps as emitted by the job queue (microsecond precision,
// optional fractional seconds, `Z` or a numeric offset). Date only keeps
// milliseconds, so the fraction is compared as an integer of microseconds.
const SERVER_TIMESTAMP_PATTERN =
  /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:?\d{2})?$/

export function serverTimestampMicros(value) {
  if (typeof value !== 'string') return null
  const match = SERVER_TIMESTAMP_PATTERN.exec(value.trim())
  if (!match) return null
  const [, year, month, day, hour, minute, second, fraction = '', zone = 'Z'] = match
  const [y, mo, d, h, mi, s] = [year, month, day, hour, minute, second].map(Number)
  if (mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || s > 59) return null
  let offsetMinutes = 0
  if (zone !== 'Z') {
    const sign = zone.startsWith('-') ? -1 : 1
    const digits = zone.slice(1).replace(':', '')
    const zoneHours = Number(digits.slice(0, 2))
    const zoneMinutes = Number(digits.slice(2, 4))
    if (zoneHours > 23 || zoneMinutes > 59) return null
    offsetMinutes = sign * (zoneHours * 60 + zoneMinutes)
  }
  const wholeMilliseconds = Date.UTC(y, mo - 1, d, h, mi, s)
  const fractionMicros = Number((fraction + '000000').slice(0, 6))
  return (wholeMilliseconds - offsetMinutes * 60_000) * 1000 + fractionMicros
}

export function jobServerVersionMicros(job) {
  return serverTimestampMicros(job?.updated_at)
}

export function isTerminalJob(job) {
  return TERMINAL_JOB_STATUSES.has(job?.status)
}

/**
 * Compare two server projections of the same job.
 *
 * Returns 1 when `incoming` is newer, -1 when `current` is newer and 0 when
 * they cannot be distinguished.
 *
 * The primary version is the server record time (`updated_at`). The queue
 * writes it inside its write lock on every state change, so it orders records
 * by the server state they describe, independent of when the client sent the
 * requests. Request order is only a narrow fallback for old servers or
 * fixtures that omit the time, and for exactly equal times: a response issued
 * later may legitimately observe a retry/reset. With no version information at
 * all, a terminal record is never moved back to an active state.
 */
export function compareJobRecordVersions(incoming, current) {
  const incomingTime = jobServerVersionMicros(incoming)
  const currentTime = jobServerVersionMicros(current)
  if (incomingTime !== null && currentTime !== null && incomingTime !== currentTime) {
    return incomingTime > currentTime ? 1 : -1
  }
  const incomingSeq = serverJobSeqOf(incoming)
  const currentSeq = serverJobSeqOf(current)
  if (incomingSeq !== null && currentSeq !== null && incomingSeq !== currentSeq) {
    return incomingSeq > currentSeq ? 1 : -1
  }
  if (isTerminalJob(current) && !isTerminalJob(incoming)) return -1
  return 0
}

export function shouldAcceptServerJob(current, incoming) {
  return !current || compareJobRecordVersions(incoming, current) >= 0
}

/**
 * Merge one server projection over the current local record.
 *
 * Server-owned fields always come from the server record: an explicit
 * `false`/`null`/`0`/`''` value wins over local data. Only
 * LOCAL_JOB_CONTEXT_FIELDS are backfilled from the current local record, and
 * only when the server record omits the field entirely (a partial response);
 * an explicit `null` clears the local value.
 */
export function mergeJobServerRecord(localJob, serverJob) {
  const merged = { ...serverJob }
  for (const field of LOCAL_JOB_CONTEXT_FIELDS) {
    if (serverJob?.[field] === undefined && localJob?.[field] !== undefined) {
      merged[field] = localJob[field]
    }
  }
  return merged
}

export function clearLegacyJobStorage(localStore) {
  try {
    const store = localStore ?? globalThis.localStorage
    if (store && typeof store.removeItem === 'function') {
      store.removeItem(JOB_STORAGE_KEY)
    }
  } catch {
    // Browser storage can be unavailable; cleanup must not block the session.
  }
}

export function clearSessionBrowserData(localStore, sessionStore) {
  clearLegacyJobStorage(localStore)
  try {
    const store = sessionStore ?? globalThis.sessionStorage
    if (store && typeof store.removeItem === 'function') {
      store.removeItem(SESSION_TOKEN_KEY)
    }
  } catch {
    // Best-effort cleanup when session storage is restricted.
  }
}

export function isCurrentSessionEpoch(requestEpoch, currentEpoch) {
  return requestEpoch === currentEpoch
}

export function isCurrentSessionRequest(active, requestEpoch, currentEpoch) {
  return Boolean(active) && isCurrentSessionEpoch(requestEpoch, currentEpoch)
}

export function isActiveJob(job) {
  return ACTIVE_JOB_STATUSES.has(job?.status)
}

function validJobs(jobs) {
  return Array.isArray(jobs)
    ? jobs.filter((job) => job && typeof job.job_id === 'string')
    : []
}

export function retainRecentJobs(jobs) {
  const recent = []
  const seen = new Set()
  for (const job of validJobs(jobs)) {
    if (seen.has(job.job_id)) continue
    seen.add(job.job_id)
    if (recent.length < MAX_RECENT_JOBS || isActiveJob(job)) recent.push(job)
  }
  return recent
}

/**
 * Apply one server record to the recent-job list.
 *
 * Returns the accepted list plus the record that won, so callers can decide
 * terminal side effects from the same acceptance decision that was applied to
 * the state instead of re-deriving it from a possibly stale copy.
 */
export function applyServerJobRecord(jobs, incoming, seq = null) {
  const currentJobs = validJobs(jobs)
  if (!incoming || typeof incoming !== 'object' || typeof incoming.job_id !== 'string') {
    return { jobs: currentJobs, applied: false, previous: null, job: null }
  }
  const candidate = seq === null ? incoming : withServerJobSeq(incoming, seq)
  const index = currentJobs.findIndex((job) => job.job_id === candidate.job_id)
  if (index < 0) {
    return {
      jobs: retainRecentJobs([candidate, ...currentJobs]),
      applied: true,
      previous: null,
      job: candidate,
    }
  }
  const current = currentJobs[index]
  if (!shouldAcceptServerJob(current, candidate)) {
    return { jobs: currentJobs, applied: false, previous: current, job: current }
  }
  const next = currentJobs.slice()
  next[index] = candidate
  return { jobs: retainRecentJobs(next), applied: true, previous: current, job: candidate }
}

export function updateRecentJob(jobs, updatedJob) {
  const currentJobs = validJobs(jobs)
  // Only an existing record is updated here; a tracked job is prepended by the
  // session's track path.
  if (!currentJobs.some((job) => job.job_id === updatedJob?.job_id)) return currentJobs
  const outcome = applyServerJobRecord(currentJobs, updatedJob)
  return outcome.applied ? outcome.jobs : currentJobs
}

export function hasGenerationResult(job) {
  const result = job?.result?.result ?? job?.result
  return Boolean(result?.task_id && Array.isArray(result.sample_ids))
}

function selectLatestGenerationJob(jobs) {
  return jobs.find((job) => (
    job?.job_type === 'dataset_generation'
    && job?.status === 'succeeded'
    && hasGenerationResult(job)
  )) ?? null
}

/**
 * Merge an authorized job list snapshot into the session job list.
 *
 * Each remote record is accepted or rejected with the same record-version
 * comparison used for poll, enqueue and cancel responses. A snapshot only
 * replaces a job whose applied record is not newer, so a late list response
 * cannot roll back newer poll, cancel or enqueue responses.
 *
 * Returns the merged list, the history generation job worth restoring (only
 * when nothing generation-shaped is tracked locally and no result was already
 * restored), and the records actually applied from this snapshot.
 */
export function reconcileAuthorizedJobs(
  currentJobs,
  remoteJobs,
  { hasGenerationResult: alreadyRestored = false, snapshotSeq } = {},
) {
  const current = validJobs(currentJobs)
  const remote = validJobs(remoteJobs)
  const snapshot = typeof snapshotSeq === 'number' && Number.isFinite(snapshotSeq)
    ? snapshotSeq
    : null
  const remoteById = new Map()
  for (const job of remote) {
    if (!remoteById.has(job.job_id)) remoteById.set(job.job_id, job)
  }

  const seen = new Set()
  const merged = []
  const appliedJobs = []
  for (const localJob of current) {
    if (seen.has(localJob.job_id)) continue
    seen.add(localJob.job_id)
    const remoteJob = remoteById.get(localJob.job_id)
    if (!remoteJob) {
      merged.push(localJob)
      continue
    }
    const candidate = snapshot === null ? remoteJob : withServerJobSeq(remoteJob, snapshot)
    if (!shouldAcceptServerJob(localJob, candidate)) {
      merged.push(localJob)
      continue
    }
    const next = mergeJobServerRecord(localJob, remoteJob)
    if (snapshot !== null) next[JOB_SERVER_SEQ_FIELD] = snapshot
    merged.push(next)
    appliedJobs.push(next)
  }
  for (const remoteJob of remote) {
    if (seen.has(remoteJob.job_id)) continue
    seen.add(remoteJob.job_id)
    const next = snapshot === null
      ? remoteJob
      : { ...remoteJob, [JOB_SERVER_SEQ_FIELD]: snapshot }
    merged.push(next)
    appliedJobs.push(next)
  }

  const jobs = retainRecentJobs(merged)
  const hasLocalGeneration = current.some((job) => job?.job_type === 'dataset_generation')
  const generationJob = alreadyRestored || hasLocalGeneration
    ? null
    : selectLatestGenerationJob(jobs)
  return { jobs, generationJob, appliedJobs }
}

/**
 * The single in-memory authority for jobs in one authenticated session.
 *
 * Every mutation is applied synchronously to the stored list before React is
 * notified, so a list snapshot that resolves after a poll or enqueue response
 * reconciles against that newer record instead of a stale render snapshot. The
 * same acceptance decision that updates the list also decides whether a
 * terminal side effect runs; rejected responses never notify or restore.
 *
 * Callbacks run outside React state updaters. `getJobs` is the authoritative
 * view for request code, and `reset` is the session boundary.
 */
export function createJobSession({
  onChange = () => {},
  onTerminal = () => {},
  onGenerationJob = () => {},
  nextSeq = nextServerJobSeq,
} = {}) {
  let jobs = []
  const handledTerminalJobs = new Set()

  function commit(nextJobs) {
    jobs = nextJobs
    onChange(nextJobs)
  }

  function find(jobId) {
    return jobs.find((job) => job.job_id === jobId) ?? null
  }

  function dispatchTerminal(job) {
    if (!job?.sessionTracked || !isTerminalJob(job)) return false
    if (handledTerminalJobs.has(job.job_id)) return false
    handledTerminalJobs.add(job.job_id)
    onTerminal(job)
    return true
  }

  function versionKey(job) {
    if (!job) return ''
    return `${job.updated_at ?? ''}|${serverJobSeqOf(job) ?? ''}`
  }

  return {
    getJobs() {
      return jobs
    },

    reset() {
      handledTerminalJobs.clear()
      commit([])
    },

    beginEnqueue() {
      return nextSeq()
    },

    track(job, context = {}, seq = nextSeq()) {
      const current = find(job.job_id)
      const localContext = {}
      for (const [field, value] of Object.entries(context ?? {})) {
        if (LOCAL_JOB_CONTEXT_FIELDS.includes(field) && value !== undefined) {
          localContext[field] = value
        }
      }
      const candidate = withServerJobSeq({
        ...mergeJobServerRecord({ ...current, ...localContext }, job),
        sessionTracked: true,
      }, seq)
      if (current && !shouldAcceptServerJob(current, candidate)) return current
      commit(retainRecentJobs([
        candidate,
        ...jobs.filter((item) => item.job_id !== candidate.job_id),
      ]))
      dispatchTerminal(candidate)
      return candidate
    },

    beginList() {
      return nextSeq()
    },

    applyList(remoteJobs, { snapshotSeq, hasGenerationResult: alreadyRestored = false } = {}) {
      const reconciled = reconcileAuthorizedJobs(jobs, remoteJobs, {
        hasGenerationResult: alreadyRestored,
        snapshotSeq,
      })
      // Jobs restored while active still need to refresh their documents or
      // restore their generation result when they finish during this session.
      const nextJobs = reconciled.jobs.map((job) => (
        isActiveJob(job) && !job.sessionTracked ? { ...job, sessionTracked: true } : job
      ))
      commit(nextJobs)
      for (const job of reconciled.appliedJobs) dispatchTerminal(job)
      if (reconciled.generationJob) onGenerationJob(reconciled.generationJob)
      return { ...reconciled, jobs: nextJobs }
    },

    beginPoll(jobId) {
      const current = find(jobId)
      return { jobId, seq: nextSeq(), observedVersion: versionKey(current) }
    },

    applyPollResponse(jobId, latest, seq) {
      const current = find(jobId)
      if (!current) return { jobs, applied: false, previous: null, job: null }
      if (!latest || typeof latest !== 'object') {
        return { jobs, applied: false, previous: current, job: current }
      }
      const merged = { ...mergeJobServerRecord(current, latest), pollError: '' }
      const outcome = applyServerJobRecord(jobs, merged, seq)
      if (!outcome.applied) return outcome
      commit(outcome.jobs)
      dispatchTerminal(outcome.job)
      return outcome
    },

    applyPollError(request, message) {
      if (!request) return false
      const current = find(request.jobId)
      // A stale error never overwrites a newer record or a terminal state.
      if (!current || isTerminalJob(current)) return false
      if (versionKey(current) !== request.observedVersion) return false
      const pollError = formatUserFacingError(message, { prefix: '任务状态刷新失败' })
      commit(jobs.map((job) => (
        job.job_id === request.jobId ? { ...job, pollError } : job
      )))
      return true
    },

    beginCancel(jobId) {
      const token = nextSeq()
      const current = find(jobId)
      commit(jobs.map((job) => (
        job.job_id === jobId
          ? {
            ...job,
            cancellationSaving: true,
            cancellationRequestSeq: token,
            pollError: '',
          }
          : job
      )))
      return { jobId, token, observedVersion: versionKey(current) }
    },

    settleCancel(request, { latest = null, error = null } = {}) {
      if (!request) return { applied: false, job: null }
      const current = find(request.jobId)
      if (!current) return { applied: false, job: null }
      const ownsCancellation = current.cancellationRequestSeq == null
        || current.cancellationRequestSeq === request.token
      let next = current
      if (ownsCancellation) {
        // The saving flag belongs to this request: clear it even when the
        // returned record loses the version comparison and is discarded.
        next = { ...current, cancellationSaving: false, cancellationRequestSeq: null }
      }
      let applied = false
      if (latest?.job_id === request.jobId) {
        const candidate = withServerJobSeq(mergeJobServerRecord(next, latest), request.token)
        if (shouldAcceptServerJob(current, candidate)) {
          next = candidate
          applied = true
        }
      }
      if (error && ownsCancellation && !isTerminalJob(current)) {
        if (versionKey(current) === request.observedVersion) {
          next = {
            ...next,
            pollError: formatUserFacingError(error, { prefix: '取消请求失败' }),
          }
        }
      }
      if (next !== current) {
        commit(jobs.map((job) => (job.job_id === request.jobId ? next : job)))
      }
      if (applied) dispatchTerminal(next)
      return { applied, job: next }
    },
  }
}
