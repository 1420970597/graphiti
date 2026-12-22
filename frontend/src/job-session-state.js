export const JOB_STORAGE_KEY = 'graphitiBusinessJobs'
const SESSION_TOKEN_KEY = 'graphitiBusinessToken'
const ACTIVE_JOB_STATUSES = new Set(['queued', 'running', 'retry_wait'])
const MAX_RECENT_JOBS = 100

// Local-only UI context that may be backfilled when a server projection omits it.
// Server-owned fields (status, progress, stage, cancellation, result, error, ...)
// always come from the server record, including explicit false/null/0/'' values.
export const LOCAL_JOB_CONTEXT_FIELDS = Object.freeze([
  'cancellationSaving',
  'document_title',
  'graphScope',
  'page_numbers',
  'pollError',
  'snapshot',
])

// Request sequence of the newest server response applied to a job. It is local
// metadata and is never rendered or sent back to the API.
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

export function updateRecentJob(jobs, updatedJob) {
  const updatedSeq = serverJobSeqOf(updatedJob)
  const next = jobs.map((job) => {
    if (job.job_id !== updatedJob.job_id) return job
    const currentSeq = serverJobSeqOf(job)
    // A response from an older request must not replace newer server state.
    if (updatedSeq !== null && currentSeq !== null && currentSeq > updatedSeq) return job
    return updatedJob
  })
  return !isActiveJob(updatedJob) && next.length > MAX_RECENT_JOBS
    ? retainRecentJobs(next)
    : next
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

function mergeAuthorizedJob(localJob, remoteJob) {
  const merged = { ...remoteJob }
  for (const field of LOCAL_JOB_CONTEXT_FIELDS) {
    if (remoteJob[field] === undefined && localJob[field] !== undefined) {
      merged[field] = localJob[field]
    }
  }
  return merged
}

/**
 * Merge an authorized job list snapshot into the session job list.
 *
 * Server-owned fields always come from the server record: an explicit
 * `false`/`null`/`0`/`''` value wins over local data. Only
 * LOCAL_JOB_CONTEXT_FIELDS are backfilled from the local record, and only when
 * the server record omits the field entirely (a partial response); an explicit
 * `null` clears the local value.
 *
 * Freshness: every server response is stamped with a monotonically increasing
 * request sequence (nextServerJobSeq). A snapshot only replaces a job whose
 * applied sequence is not newer than the sequence captured when the request was
 * issued, so a late snapshot cannot roll back newer poll, cancel or enqueue
 * responses.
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
  for (const localJob of current) {
    if (seen.has(localJob.job_id)) continue
    seen.add(localJob.job_id)
    const remoteJob = remoteById.get(localJob.job_id)
    if (!remoteJob) {
      merged.push(localJob)
      continue
    }
    const localSeq = serverJobSeqOf(localJob)
    if (snapshot !== null && localSeq !== null && localSeq > snapshot) {
      // A server response from a request issued after this list snapshot
      // already updated the job; keep it instead of applying older data.
      merged.push(localJob)
      continue
    }
    const next = mergeAuthorizedJob(localJob, remoteJob)
    if (snapshot !== null) next[JOB_SERVER_SEQ_FIELD] = snapshot
    merged.push(next)
  }
  for (const remoteJob of remote) {
    if (seen.has(remoteJob.job_id)) continue
    seen.add(remoteJob.job_id)
    merged.push(snapshot === null
      ? remoteJob
      : { ...remoteJob, [JOB_SERVER_SEQ_FIELD]: snapshot })
  }

  const jobs = retainRecentJobs(merged)
  const hasLocalGeneration = current.some((job) => job?.job_type === 'dataset_generation')
  const generationJob = alreadyRestored || hasLocalGeneration
    ? null
    : selectLatestGenerationJob(jobs)
  return { jobs, generationJob }
}
