export const JOB_STORAGE_KEY = 'graphitiBusinessJobs'
const SESSION_TOKEN_KEY = 'graphitiBusinessToken'
const MAX_RESTORED_JOBS = 100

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

function validJobs(jobs) {
  return Array.isArray(jobs)
    ? jobs.filter((job) => job && typeof job.job_id === 'string')
    : []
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

  const seen = new Set()
  const merged = []
  for (const localJob of current) {
    if (seen.has(localJob.job_id)) continue
    seen.add(localJob.job_id)
    const remoteJob = remoteById.get(localJob.job_id)
    merged.push(remoteJob ? { ...remoteJob, ...localJob } : localJob)
  }
  for (const remoteJob of remote) {
    if (seen.has(remoteJob.job_id)) continue
    seen.add(remoteJob.job_id)
    merged.push(remoteJob)
  }

  const jobs = merged.slice(0, MAX_RESTORED_JOBS)
  const hasLocalGeneration = current.some((job) => job?.job_type === 'dataset_generation')
  const generationJob = alreadyRestored || hasLocalGeneration
    ? null
    : selectLatestGenerationJob(jobs)
  return { jobs, generationJob }
}
