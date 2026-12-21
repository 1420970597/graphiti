export const JOB_STORAGE_KEY = 'graphitiBusinessJobs'
const SESSION_TOKEN_KEY = 'graphitiBusinessToken'
const ACTIVE_JOB_STATUSES = new Set(['queued', 'running', 'retry_wait'])
const MAX_RECENT_JOBS = 100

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
  const next = jobs.map((job) => job.job_id === updatedJob.job_id ? updatedJob : job)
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

export function reconcileAuthorizedJobs(
  currentJobs,
  remoteJobs,
  { hasGenerationResult: alreadyRestored = false } = {},
) {
  const current = validJobs(currentJobs)
  const remote = validJobs(remoteJobs)
  const remoteById = new Map()
  for (const job of remote) {
    if (!remoteById.has(job.job_id)) remoteById.set(job.job_id, job)
  }

  const merged = current.map((localJob) => {
    const remoteJob = remoteById.get(localJob.job_id)
    return remoteJob ? { ...remoteJob, ...localJob } : localJob
  })
  for (const remoteJob of remote) merged.push(remoteJob)

  const jobs = retainRecentJobs(merged)
  const hasLocalGeneration = current.some((job) => job?.job_type === 'dataset_generation')
  const generationJob = alreadyRestored || hasLocalGeneration
    ? null
    : selectLatestGenerationJob(jobs)
  return { jobs, generationJob }
}
