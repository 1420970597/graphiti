import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  JOB_STORAGE_KEY,
  clearLegacyJobStorage,
  clearSessionBrowserData,
  compareJobRecordVersions,
  createJobSession,
  isActiveJob,
  isCurrentSessionEpoch,
  isCurrentSessionRequest,
  isTerminalJob,
  jobServerVersionMicros,
  mergeJobServerRecord,
  reconcileAuthorizedJobs,
  retainRecentJobs,
  serverTimestampMicros,
  shouldAcceptServerJob,
  updateRecentJob,
  withServerJobSeq,
} from '../src/job-session-state.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

function jobFixture(index, overrides = {}) {
  return {
    job_id: `job-${index}`,
    job_type: 'document_ingest',
    status: 'succeeded',
    ...overrides,
  }
}

// Server record times within one millisecond: only microseconds distinguish them.
function t(microseconds) {
  return `2026-01-02T03:04:05.${String(microseconds).padStart(6, '0')}Z`
}

function activeJob(overrides = {}) {
  return { job_id: 'job-active', job_type: 'document_ingest', status: 'running', ...overrides }
}

function terminalJob(overrides = {}) {
  return { job_id: 'job-terminal', job_type: 'document_ingest', status: 'succeeded', ...overrides }
}

// Synthetic UI fixture: the same callbacks main.jsx wires into React state, but
// with a plain array and recorded side effects so interleavings are explicit.
function createUiFixture() {
  const states = []
  const terminal = []
  const restored = []
  let generationResult = null
  const session = createJobSession({
    onChange: (jobs) => states.push(jobs),
    onTerminal: (job) => {
      terminal.push(job)
      if (job.job_type === 'dataset_generation' && job.status === 'succeeded') {
        const result = job.result?.result ?? job.result
        if (result?.task_id && Array.isArray(result.sample_ids)) {
          generationResult = result
          restored.push(job)
        }
      }
    },
    onGenerationJob: (job) => {
      generationResult = job.result?.result ?? job.result
      restored.push(job)
    },
  })
  return {
    session,
    states,
    terminal,
    restored,
    get generationResult() { return generationResult },
    jobs: () => session.getJobs(),
  }
}

test('legacy job cache is removed tolerantly while preserving other preferences', () => {
  assert.equal(JOB_STORAGE_KEY, 'graphitiBusinessJobs')
  const values = new Map([
    [JOB_STORAGE_KEY, '[{"job_id":"private-job"}]'],
    ['unrelatedPreference', 'keep'],
  ])
  const store = {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: (key) => values.delete(key),
  }

  clearLegacyJobStorage(store)
  assert.equal(values.has(JOB_STORAGE_KEY), false)
  assert.equal(values.get('unrelatedPreference'), 'keep')

  assert.doesNotThrow(() => clearLegacyJobStorage({
    removeItem() {
      throw new Error('local storage unavailable')
    },
  }))
})

test('session cleanup still removes the bearer token when localStorage throws', () => {
  const sessionValues = new Map([
    ['graphitiBusinessToken', 'private-token'],
    ['sessionPreference', 'keep'],
  ])
  const sessionStore = {
    removeItem: (key) => sessionValues.delete(key),
  }
  const throwingLocalStore = {
    removeItem() {
      throw new Error('local storage denied')
    },
  }

  assert.doesNotThrow(() => clearSessionBrowserData(throwingLocalStore, sessionStore))
  assert.equal(sessionValues.has('graphitiBusinessToken'), false)
  assert.equal(sessionValues.get('sessionPreference'), 'keep')

  const localValues = new Map([
    [JOB_STORAGE_KEY, '[{"job_id":"private-job"}]'],
    ['theme', 'dark'],
  ])
  const otherSessionValues = new Map([['graphitiBusinessToken', 'token']])
  clearSessionBrowserData(
    { removeItem: (key) => localValues.delete(key) },
    { removeItem: (key) => otherSessionValues.delete(key) },
  )
  assert.equal(localValues.has(JOB_STORAGE_KEY), false)
  assert.equal(localValues.get('theme'), 'dark')
  assert.equal(otherSessionValues.has('graphitiBusinessToken'), false)
})

test('session reset drops prior jobs and a late poll cannot restore or dispatch them', () => {
  const terminal = []
  const session = createJobSession({ onTerminal: (job) => terminal.push(job) })
  session.track({
    job_id: 'job-old-session',
    job_type: 'document_ingest',
    status: 'running',
  })
  const poll = session.beginPoll('job-old-session')
  session.reset()

  assert.deepEqual(session.getJobs(), [])
  const outcome = session.applyPollResponse('job-old-session', {
    job_id: 'job-old-session',
    job_type: 'document_ingest',
    status: 'succeeded',
  }, poll.seq)
  assert.equal(outcome.applied, false)
  assert.deepEqual(session.getJobs(), [])
  assert.deepEqual(terminal, [])
})

test('workspace jobs stay empty and never read or persist the legacy browser cache', () => {
  // Absence contract for the App entry: no code path may reintroduce the
  // browser job cache. The tolerant removal itself runs behaviorally above.
  assert.match(mainSource, /const \[jobs, setJobs\] = useState\(\[\]\)/)
  assert.doesNotMatch(mainSource, /readStoredJobs/)
  assert.doesNotMatch(mainSource, /JOB_STORAGE_KEY/)
  assert.doesNotMatch(mainSource, /localStorage\.(?:getItem|setItem)\(/)
  assert.doesNotMatch(mainSource, /JSON\.stringify\(jobs/)
  assert.doesNotMatch(mainSource, /graphitiBusinessJobs/)

  const mountStart = mainSource.indexOf('const savedToken = sessionStorage.getItem(SESSION_TOKEN_KEY)')
  assert.ok(mountStart > 0)
  const mountBody = mainSource.slice(Math.max(0, mountStart - 220), mountStart + 800)
  assert.match(mountBody, /clearLegacyJobStorage\(\)/)
  assert.match(mainSource, /clearLegacyJobStorage\(\)\s*\ncreateRoot\(/)
})

test('authorized job list restores jobs and the latest completed generation result', () => {
  const completed = {
    job_id: 'job-completed',
    job_type: 'dataset_generation',
    status: 'succeeded',
    result: { task_id: 'task-1', sample_ids: ['sample-1'] },
  }
  const remoteJobs = [
    { job_id: 'job-doc', job_type: 'document_ingest', status: 'running' },
    { job_id: 'job-failed-gen', job_type: 'dataset_generation', status: 'failed', result: {} },
    completed,
  ]

  const restored = reconcileAuthorizedJobs([], remoteJobs, { hasGenerationResult: false })
  assert.deepEqual(restored.jobs.map((job) => job.job_id), [
    'job-doc',
    'job-failed-gen',
    'job-completed',
  ])
  assert.equal(restored.generationJob, completed)
  assert.equal(
    reconcileAuthorizedJobs([], remoteJobs, { hasGenerationResult: true }).generationJob,
    null,
  )

  const many = Array.from({ length: 120 }, (_, index) => ({ job_id: `job-${index}` }))
  assert.equal(reconcileAuthorizedJobs([], many).jobs.length, 100)
})

test('authorized list refresh keeps newer local server state and in-memory context', () => {
  const localTracked = withServerJobSeq({
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    status: 'running',
    progress: 70,
    stage: 'answer_generation',
    graphScope: 'scope-local',
    snapshot: { scenario_id: 'scenario-1', has_instantiation: true },
    pollError: '',
  }, 5)
  const remoteJobs = [
    {
      job_id: 'job-generation',
      job_type: 'dataset_generation',
      status: 'queued',
      progress: 0,
      graph_scope: 'scope-server',
    },
    {
      job_id: 'job-old-completed',
      job_type: 'dataset_generation',
      status: 'succeeded',
      result: { task_id: 'task-old', sample_ids: ['sample-old'] },
    },
    { job_id: 'job-doc', job_type: 'document_ingest', status: 'running' },
  ]

  // The list request (sequence 4) was issued before the poll response (5) was applied.
  const restored = reconcileAuthorizedJobs([localTracked], remoteJobs, {
    hasGenerationResult: false,
    snapshotSeq: 4,
  })
  assert.equal(restored.jobs[0].job_id, 'job-generation')
  assert.equal(restored.jobs[0].status, 'running')
  assert.equal(restored.jobs[0].progress, 70)
  assert.equal(restored.jobs[0].graphScope, 'scope-local')
  assert.equal(restored.jobs[0].graph_scope, undefined)
  assert.deepEqual(restored.jobs[0].snapshot, localTracked.snapshot)
  assert.equal(restored.jobs[0].serverSeq, 5)
  assert.equal(restored.generationJob, null)

  // A snapshot from a later request (6) is newer and replaces the server fields.
  const refreshed = reconcileAuthorizedJobs([localTracked], remoteJobs, {
    hasGenerationResult: false,
    snapshotSeq: 6,
  })
  assert.equal(refreshed.jobs[0].status, 'queued')
  assert.equal(refreshed.jobs[0].progress, 0)
  assert.equal(refreshed.jobs[0].graph_scope, 'scope-server')
  assert.equal(refreshed.jobs[0].graphScope, 'scope-local')
  assert.deepEqual(refreshed.jobs[0].snapshot, localTracked.snapshot)
  assert.equal(refreshed.jobs[0].serverSeq, 6)

  const localOnly = reconcileAuthorizedJobs(
    [{
      job_id: 'local-only',
      job_type: 'document_ingest',
      status: 'queued',
      document_title: 'Doc',
    }],
    [{ job_id: 'remote-only', job_type: 'document_ingest', status: 'succeeded' }],
  )
  assert.deepEqual(localOnly.jobs.map((job) => job.job_id), ['local-only', 'remote-only'])
  assert.equal(localOnly.jobs[0].document_title, 'Doc')
})

test('server job state replaces stale local state and clears cancellation', () => {
  const localTracked = {
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    status: 'running',
    progress: 10,
    stage: 'generating_answers',
    cancellation_requested: true,
    error: 'previous attempt failed',
    result: null,
    graphScope: 'scope-local',
    snapshot: { scenario_id: 'scenario-1', has_instantiation: true },
    pollError: '',
  }
  const remoteJob = {
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    task_id: 'task-1',
    status: 'succeeded',
    progress: 100,
    stage: 'completed',
    cancellation_requested: false,
    error: null,
    result: { task_id: 'task-1', sample_ids: ['sample-1'] },
    page_numbers: null,
  }

  const { jobs, generationJob } = reconcileAuthorizedJobs([localTracked], [remoteJob])
  assert.equal(jobs.length, 1)
  const [job] = jobs
  assert.equal(job.status, 'succeeded')
  assert.equal(job.progress, 100)
  assert.equal(job.stage, 'completed')
  assert.equal(job.cancellation_requested, false)
  assert.equal(job.error, null)
  assert.equal(job.task_id, 'task-1')
  assert.equal(job.page_numbers, null)
  assert.deepEqual(job.result, remoteJob.result)
  // Only explicit UI context is kept from the local record.
  assert.equal(job.graphScope, 'scope-local')
  assert.deepEqual(job.snapshot, localTracked.snapshot)
  assert.equal(job.pollError, '')
  // A local generation job still owns the generation view.
  assert.equal(generationJob, null)
})

test('explicit server null/false/zero values win while falsy local context is kept', () => {
  const localTracked = {
    job_id: 'job-enrichment',
    job_type: 'page_enrichment',
    status: 'running',
    progress: 30,
    cancellationSaving: false,
    page_numbers: [1, 2],
    pollError: '',
  }
  const remoteJob = {
    job_id: 'job-enrichment',
    job_type: 'page_enrichment',
    status: 'queued',
    progress: 0,
    stage: null,
    error: null,
    result: null,
    cancellation_requested: false,
    page_numbers: null,
  }

  const [job] = reconcileAuthorizedJobs([localTracked], [remoteJob]).jobs
  assert.equal(job.status, 'queued')
  assert.equal(job.progress, 0)
  assert.equal(job.stage, null)
  assert.equal(job.error, null)
  assert.equal(job.result, null)
  assert.equal(job.cancellation_requested, false)
  assert.equal(job.page_numbers, null)
  // Falsy local context is present context, not a missing value.
  assert.equal(job.cancellationSaving, false)
  assert.equal(job.pollError, '')
})

test('duplicate and out-of-order server records keep one job per job_id', () => {
  const remoteJobs = [
    { job_id: 'job-1', job_type: 'document_ingest', status: 'succeeded', progress: 100 },
    { job_id: 'job-2', job_type: 'document_ingest', status: 'running', progress: 20 },
    { job_id: 'job-1', job_type: 'document_ingest', status: 'running', progress: 10 },
  ]

  const fresh = reconcileAuthorizedJobs([], remoteJobs)
  assert.deepEqual(fresh.jobs.map((job) => job.job_id), ['job-1', 'job-2'])
  assert.equal(fresh.jobs[0].status, 'succeeded')
  assert.equal(fresh.jobs[0].progress, 100)

  const merged = reconcileAuthorizedJobs(
    [{
      job_id: 'job-1',
      job_type: 'document_ingest',
      status: 'running',
      snapshot: { scenario_id: 'scenario-1' },
    }],
    remoteJobs,
  )
  assert.deepEqual(merged.jobs.map((job) => job.job_id), ['job-1', 'job-2'])
  assert.equal(merged.jobs[0].status, 'succeeded')
  assert.deepEqual(merged.jobs[0].snapshot, { scenario_id: 'scenario-1' })
})

test('a late old authorized snapshot cannot overwrite newer local server state', () => {
  const running = {
    job_id: 'job-1',
    job_type: 'dataset_generation',
    status: 'running',
    progress: 10,
    cancellation_requested: true,
  }
  const succeeded = {
    job_id: 'job-1',
    job_type: 'dataset_generation',
    status: 'succeeded',
    progress: 100,
    cancellation_requested: false,
    result: { task_id: 'task-1', sample_ids: ['sample-1'] },
  }
  // A poll response issued at sequence 5 already applied the terminal record.
  const current = [withServerJobSeq({ ...running, ...succeeded }, 5)]

  // The list request issued at sequence 4 returns its older snapshot late.
  const late = reconcileAuthorizedJobs(current, [running], { snapshotSeq: 4 })
  assert.equal(late.jobs.length, 1)
  assert.equal(late.jobs[0].status, 'succeeded')
  assert.equal(late.jobs[0].progress, 100)
  assert.equal(late.jobs[0].cancellation_requested, false)
  assert.deepEqual(late.jobs[0].result, succeeded.result)
  assert.equal(late.jobs[0].serverSeq, 5)
})

test('server snapshots apply in request order regardless of arrival order', () => {
  const first = reconcileAuthorizedJobs(
    [],
    [{ job_id: 'job-1', status: 'running', progress: 10 }],
    { snapshotSeq: 1 },
  )
  const second = reconcileAuthorizedJobs(
    first.jobs,
    [{ job_id: 'job-1', status: 'succeeded', progress: 100 }],
    { snapshotSeq: 2 },
  )
  const lateFirst = reconcileAuthorizedJobs(
    second.jobs,
    [{ job_id: 'job-1', status: 'running', progress: 10 }],
    { snapshotSeq: 1 },
  )
  assert.equal(lateFirst.jobs[0].status, 'succeeded')
  assert.equal(lateFirst.jobs[0].progress, 100)
  assert.equal(lateFirst.jobs[0].serverSeq, 2)
})

test('out-of-order server updates never replace newer job data', () => {
  const current = [withServerJobSeq({ job_id: 'job-1', status: 'succeeded', progress: 100 }, 5)]
  const stale = withServerJobSeq({ job_id: 'job-1', status: 'running', progress: 10 }, 4)
  const [kept] = updateRecentJob(current, stale)
  assert.equal(kept.status, 'succeeded')
  assert.equal(kept.progress, 100)

  const fresh = withServerJobSeq({ job_id: 'job-1', status: 'running', progress: 20 }, 6)
  const [applied] = updateRecentJob(current, fresh)
  assert.equal(applied.status, 'running')
  assert.equal(applied.progress, 20)
})

test('active job statuses share one definition across session retention and polling', () => {
  assert.equal(typeof isActiveJob, 'function')
  for (const status of ['queued', 'running', 'retry_wait']) {
    assert.equal(isActiveJob({ job_id: 'job-active', status }), true)
  }
  for (const status of ['succeeded', 'failed', 'cancelled', 'unknown', undefined]) {
    assert.equal(isActiveJob({ job_id: 'job-terminal', status }), false)
  }
  assert.equal(isActiveJob(null), false)
  assert.doesNotMatch(mainSource, /const ACTIVE_JOB_STATUSES\b/)
  assert.doesNotMatch(mainSource, /function isActiveJob\(/)
})

test('authorized refresh keeps active jobs beyond the 100-job window and drops old terminal jobs', () => {
  const activeStatuses = { 105: 'running', 110: 'retry_wait', 115: 'queued' }
  const remoteJobs = Array.from({ length: 120 }, (_, index) => jobFixture(index, {
    status: activeStatuses[index] ?? 'succeeded',
  }))
  const restored = reconcileAuthorizedJobs([], remoteJobs)
  const recentIds = remoteJobs.slice(0, 100).map((job) => job.job_id)

  assert.deepEqual(restored.jobs.slice(0, 100).map((job) => job.job_id), recentIds)
  assert.deepEqual(
    restored.jobs.slice(100).map((job) => [job.job_id, job.status]),
    [
      ['job-105', 'running'],
      ['job-110', 'retry_wait'],
      ['job-115', 'queued'],
    ],
  )
  assert.equal(restored.jobs.some((job) => ['job-100', 'job-119'].includes(job.job_id)), false)

  const refreshed = reconcileAuthorizedJobs(restored.jobs, remoteJobs)
  assert.deepEqual(refreshed.jobs.map((job) => job.job_id), restored.jobs.map((job) => job.job_id))

  const finished = restored.jobs.map((job) => (
    ['job-105', 'job-110', 'job-115'].includes(job.job_id)
      ? { ...job, status: job.job_id === 'job-115' ? 'failed' : 'succeeded' }
      : job
  ))
  const cleaned = reconcileAuthorizedJobs(finished, remoteJobs.slice(0, 100))
  assert.deepEqual(cleaned.jobs.map((job) => job.job_id), recentIds)
  assert.equal(cleaned.jobs.length, 100)
})

test('tracking a job after restoring 100 jobs retains active jobs at 41+ and outside the window', () => {
  const restoredJobs = Array.from({ length: 100 }, (_, index) => jobFixture(index, {
    status: index === 45 ? 'running' : index === 99 ? 'retry_wait' : 'succeeded',
  }))
  const tracked = {
    job_id: 'job-new',
    job_type: 'dataset_generation',
    status: 'queued',
    snapshot: { scenario_id: 'scenario-new' },
  }
  const next = retainRecentJobs([tracked, ...restoredJobs])

  assert.equal(next.length, 101)
  assert.deepEqual(
    next.slice(0, 5).map((job) => job.job_id),
    ['job-new', 'job-0', 'job-1', 'job-2', 'job-3'],
  )
  assert.deepEqual(
    next.slice(0, 100).map((job) => job.job_id),
    ['job-new', ...Array.from({ length: 99 }, (_, index) => `job-${index}`)],
  )
  assert.equal(next[46].job_id, 'job-45')
  assert.equal(next[46].status, 'running')
  assert.equal(next[100].job_id, 'job-99')
  assert.equal(next[100].status, 'retry_wait')

  const deduplicated = retainRecentJobs([
    { ...tracked, job_id: 'job-45', status: 'running', progress: 80, snapshot: { scenario_id: 'newer' } },
    ...restoredJobs,
  ])
  assert.equal(deduplicated.filter((job) => job.job_id === 'job-45').length, 1)
  assert.equal(deduplicated[0].progress, 80)
  assert.deepEqual(deduplicated[0].snapshot, { scenario_id: 'newer' })

  // The real session store keeps the active overflow jobs when a new job is
  // tracked after restoring a full window.
  const session = createJobSession()
  session.applyList(restoredJobs, { snapshotSeq: session.beginList() })
  session.track(tracked)
  assert.equal(session.getJobs().length, 101)
  assert.equal(session.getJobs()[0].job_id, 'job-new')
  assert.equal(session.getJobs()[46].job_id, 'job-45')
  assert.equal(session.getJobs()[46].status, 'running')
  assert.equal(session.getJobs()[100].job_id, 'job-99')
  assert.equal(session.getJobs()[100].status, 'retry_wait')
  assert.doesNotMatch(mainSource, /\.slice\(0, 40\)/)
  assert.match(mainSource, /jobs\.slice\(0, 5\)\.map/)
})

test('out-of-window jobs stay only while active and are cleared after terminal updates', () => {
  const recentJobs = Array.from({ length: 100 }, (_, index) => jobFixture(index))
  const overflowJobs = [
    jobFixture(100, { status: 'queued' }),
    jobFixture(101, { status: 'failed' }),
    jobFixture(102, { status: 'running' }),
  ]
  const retained = retainRecentJobs([...recentJobs, ...overflowJobs])
  assert.deepEqual(
    retained.map((job) => job.job_id),
    [...recentJobs.map((job) => job.job_id), 'job-100', 'job-102'],
  )

  const updated = retained.map((job) => (
    job.job_id === 'job-100' ? { ...job, status: 'succeeded' } : job
  ))
  const afterSuccess = retainRecentJobs(updated)
  assert.deepEqual(
    afterSuccess.map((job) => job.job_id),
    [...recentJobs.map((job) => job.job_id), 'job-102'],
  )

  const cancelled = afterSuccess.map((job) => (
    job.job_id === 'job-102' ? { ...job, status: 'cancelled' } : job
  ))
  assert.deepEqual(
    retainRecentJobs(cancelled).map((job) => job.job_id),
    recentJobs.map((job) => job.job_id),
  )

  const reconciled = reconcileAuthorizedJobs([], [...recentJobs, jobFixture(100, { status: 'running' })])
  assert.equal(reconciled.jobs.length, 101)
  const reconciledDone = reconciled.jobs.map((job) => (
    job.job_id === 'job-100' ? { ...job, status: 'failed' } : job
  ))
  assert.equal(reconcileAuthorizedJobs(reconciledDone, recentJobs).jobs.length, 100)
})

test('polling and cancellation terminal updates prune out-of-window jobs', () => {
  const recentJobs = Array.from({ length: 100 }, (_, index) => jobFixture(index))
  const overflow = jobFixture(100, { status: 'running' })
  const current = [...recentJobs, overflow]

  const running = updateRecentJob(current, { ...overflow, progress: 50 })
  assert.equal(running.length, 101)
  assert.equal(running[100].progress, 50)
  assert.equal(running[100].status, 'running')

  const succeeded = updateRecentJob(running, { ...overflow, status: 'succeeded' })
  assert.deepEqual(succeeded.map((job) => job.job_id), recentJobs.map((job) => job.job_id))
  assert.equal(succeeded.length, 100)

  const cancelled = updateRecentJob(current, { ...overflow, status: 'cancelled' })
  assert.deepEqual(cancelled.map((job) => job.job_id), recentJobs.map((job) => job.job_id))
  assert.equal(cancelled.length, 100)
})

test('session epoch guards reject late job results and errors after logout', () => {
  assert.equal(isCurrentSessionEpoch(3, 3), true)
  assert.equal(isCurrentSessionEpoch(3, 4), false)
  assert.equal(isCurrentSessionRequest(true, 3, 3), true)
  assert.equal(isCurrentSessionRequest(false, 3, 3), false)
  assert.equal(isCurrentSessionRequest(true, 3, 4), false)

  const sessionEpoch = { current: 3 }
  const applied = []
  const applyLateCallback = (active, epoch, value) => {
    if (!isCurrentSessionRequest(active, epoch, sessionEpoch.current)) return
    applied.push(value)
  }

  applyLateCallback(true, 3, 'current-result')
  sessionEpoch.current += 1
  applyLateCallback(true, 3, 'stale-result')
  sessionEpoch.current = 5
  applyLateCallback(true, 3, new Error('stale-error'))
  assert.deepEqual(applied, ['current-result'])
})

test('job list, polling, cancellation, and tracked submissions use session epoch guards', () => {
  // Thin App effect wiring: the session transitions are exercised behaviorally
  // above and the poll path in app-wiring.test.js. These checks only pin the
  // epoch-guard placement a DOM-less harness cannot drive directly.
  const listStart = mainSource.indexOf('jobsApi.list({ limit: 100 }).then((remoteJobs) => {')
  assert.ok(listStart > 0)
  const listEnd = mainSource.indexOf('}, [tokenPresent, identityKey])', listStart)
  assert.ok(listEnd > listStart)
  const listBlock = mainSource.slice(listStart, listEnd)
  assert.match(listBlock, /isCurrentSessionRequest\(active, epoch, sessionEpoch\.current\)/)
  assert.match(listBlock, /\.catch\(\(\) => \{\s*if \(!isCurrentSessionRequest\(active, epoch, sessionEpoch\.current\)\) return/)
  assert.match(listBlock, /jobSession\.applyList\(/)
  const listEffectStart = mainSource.lastIndexOf('useEffect(', listStart)
  const listEffectLead = mainSource.slice(listEffectStart, listStart)
  assert.match(listEffectLead, /const epoch = sessionEpoch\.current/)
  assert.match(listEffectLead, /if \(!tokenPresent \|\| !identity\) return undefined/)

  const pollStart = mainSource.indexOf('const pollController = createBoundedPollController')
  const pollEffectStart = mainSource.lastIndexOf('useEffect(', pollStart)
  const pollEnd = mainSource.indexOf('}, [tokenPresent, hasActiveJobs])', pollStart)
  assert.ok(pollStart > 0 && pollEnd > pollStart)
  const pollBlock = mainSource.slice(pollEffectStart, pollEnd)
  assert.match(pollBlock, /const epoch = sessionEpoch\.current/)
  assert.match(pollBlock, /isCurrentSessionRequest\(active, epoch, sessionEpoch\.current\)/)
  assert.match(pollBlock, /createBoundedPollController\(/)
  assert.match(pollBlock, /maxConcurrency: JOB_POLL_MAX_CONCURRENCY/)
  assert.match(pollBlock, /maxBackoffMs: JOB_POLL_MAX_BACKOFF_MS/)
  assert.match(pollBlock, /watchDocumentVisibility\(/)
  assert.match(pollBlock, /jobSession\.beginPoll\(/)
  assert.match(pollBlock, /jobSession\.applyPollResponse\(/)
  assert.match(pollBlock, /jobSession\.applyPollError\(/)
  assert.ok(
    pollBlock.indexOf('if (!isCurrent()) return\n        if (!pollRequest) return\n        jobSession.applyPollResponse')
      >= 0,
  )
  assert.ok(
    pollBlock.indexOf('if (!isCurrent()) return\n        if (!pollRequest) return\n        jobSession.applyPollError')
      >= 0,
  )
  assert.ok((pollBlock.match(/if \(!isCurrent\(\)\) return/g) ?? []).length >= 2)

  const cancelStart = mainSource.indexOf('async function cancelJob(job)')
  const cancelEnd = mainSource.indexOf('async function refreshDocumentDetails', cancelStart)
  assert.ok(cancelStart > 0 && cancelEnd > cancelStart)
  const cancelBlock = mainSource.slice(cancelStart, cancelEnd)
  assert.match(cancelBlock, /const epoch = sessionEpoch\.current/)
  assert.match(cancelBlock, /jobsApi\.cancel\(job\.job_id\)/)
  assert.ok(
    (cancelBlock.match(/isCurrentSessionEpoch\(epoch, sessionEpoch\.current\)/g) ?? []).length >= 2,
  )
  const cancelAfterAwait = cancelBlock.slice(cancelBlock.indexOf('jobsApi.cancel'))
  assert.ok(
    cancelAfterAwait.indexOf('isCurrentSessionEpoch')
      < cancelAfterAwait.indexOf('jobSession.settleCancel'),
  )

  for (const [name, next] of [
    ['async function enrichPages', 'async function ingestDocument'],
    ['async function ingestDocument', 'async function refreshGenerationTasks'],
    ['async function createGenerationTask', 'async function reloadSamples'],
  ]) {
    const start = mainSource.indexOf(name)
    const end = mainSource.indexOf(next, start)
    assert.ok(start > 0 && end > start, `missing function boundary for ${name}`)
    const block = mainSource.slice(start, end)
    assert.match(block, /const epoch = sessionEpoch\.current/)
    const trackIndex = block.indexOf('trackJob(')
    assert.ok(trackIndex > 0, `${name} should still call trackJob`)
    assert.match(
      block.slice(0, trackIndex),
      /isCurrentSessionEpoch\(epoch, sessionEpoch\.current\)/,
    )
  }
})

test('every job request is issued a monotonically increasing sequence', () => {
  const ui = createUiFixture()
  const listSeq = ui.session.beginList()
  const tracked = ui.session.track(activeJob({ updated_at: t(1) }))
  const poll = ui.session.beginPoll(tracked.job_id)
  const cancel = ui.session.beginCancel(tracked.job_id)

  assert.ok(listSeq < tracked.serverSeq)
  assert.ok(tracked.serverSeq < poll.seq)
  assert.ok(poll.seq < cancel.token)

  ui.session.applyPollResponse(tracked.job_id, terminalJob({
    job_id: tracked.job_id,
    updated_at: t(2),
  }), poll.seq)
  assert.equal(ui.session.getJobs()[0].serverSeq, poll.seq)
  assert.equal(ui.session.getJobs()[0].cancellationSaving, true)
  ui.session.settleCancel(cancel, {
    latest: terminalJob({ job_id: tracked.job_id, updated_at: t(2) }),
  })
  assert.equal(ui.session.getJobs()[0].cancellationSaving, false)
})

test('unresolved-page ingest confirmation describes extracted-text coverage without a duplicate queue toast', () => {
  const start = mainSource.indexOf('async function ingestDocument')
  const end = mainSource.indexOf('async function refreshGenerationTasks', start)
  assert.ok(start > 0 && end > start)
  const block = mainSource.slice(start, end)

  assert.match(
    block,
    /这些待识别页中已提取的文字也会写入图谱，尚未识别的内容不纳入。是否仅用已提取的文本继续？/,
  )
  assert.match(block, /allowUnresolved = window\.confirm\(/)
  const confirmIndex = block.indexOf('allowUnresolved = window.confirm(')
  const cancelIndex = block.indexOf('if (!allowUnresolved) return')
  const ingestIndex = block.indexOf('documentsApi.ingest(')
  assert.ok(confirmIndex > 0, 'confirmation prompt should be present')
  assert.ok(
    cancelIndex > confirmIndex,
    'cancelling confirmation should return before submitting the ingest request',
  )
  assert.ok(ingestIndex > cancelIndex, 'ingest request should follow confirmation handling')
  assert.match(block, /documentsApi\.ingest\(\s*document\.document_id,\s*allowUnresolved,/)
  assert.match(block, /trackJob\(accepted, \{ document_title: document\.title \|\| document\.file_name \}, requestSeq\)/)
  assert.doesNotMatch(
    block,
    /notify\([^)]*入图任务已排队|文档图谱入库任务已排队/,
  )
  assert.doesNotMatch(block, /未识别页面不会进入图谱|确认显式跳过这些页面/)
})

test('server record times parse with microsecond precision and offsets', () => {
  assert.equal(
    serverTimestampMicros('2026-01-02T03:04:05.123002Z')
      - serverTimestampMicros('2026-01-02T03:04:05.123001Z'),
    1,
  )
  assert.equal(
    serverTimestampMicros('2026-01-02T03:04:05.123456+00:00'),
    serverTimestampMicros('2026-01-02T03:04:05.123456Z'),
  )
  assert.equal(
    serverTimestampMicros('2026-01-02T11:04:05.5+08:00'),
    serverTimestampMicros('2026-01-02T03:04:05.500000Z'),
  )
  assert.equal(
    serverTimestampMicros('2026-01-02 03:04:05'),
    serverTimestampMicros('2026-01-02T03:04:05Z'),
  )
  for (const value of [null, undefined, '', 'not-a-time', '2026-13-02T03:04:05Z']) {
    assert.equal(serverTimestampMicros(value), null)
  }
  // Explicit null is missing, never the epoch.
  assert.equal(jobServerVersionMicros({ updated_at: null }), null)
  assert.equal(jobServerVersionMicros({}), null)
})

test('the server record time, not the request sequence, orders responses', () => {
  const newer = { job_id: 'job-1', status: 'succeeded', updated_at: t(2), serverSeq: 3 }
  const older = { job_id: 'job-1', status: 'running', updated_at: t(1), serverSeq: 9 }
  assert.equal(compareJobRecordVersions(older, newer), -1)
  assert.equal(shouldAcceptServerJob(newer, older), false)
  assert.equal(shouldAcceptServerJob(older, newer), true)

  const [kept] = updateRecentJob([newer], older)
  assert.equal(kept.status, 'succeeded')
  assert.equal(kept.updated_at, t(2))
})

test('real retry and reset transitions are accepted when the record version advances', () => {
  const running = { job_id: 'job-1', status: 'running', updated_at: t(2), serverSeq: 3 }
  const retryWait = { job_id: 'job-1', status: 'retry_wait', updated_at: t(1), serverSeq: 8 }
  assert.equal(shouldAcceptServerJob(retryWait, running), true)
  assert.equal(shouldAcceptServerJob(running, retryWait), false)

  const reset = { job_id: 'job-1', status: 'queued', updated_at: t(3), serverSeq: 1 }
  assert.equal(shouldAcceptServerJob(running, reset), true)
})

test('records without a server time fall back narrowly to request order and terminal protection', () => {
  const running = { job_id: 'job-1', status: 'running' }
  const succeeded = { job_id: 'job-1', status: 'succeeded' }
  // Without a version, a terminal projection may replace an active one but
  // never the other way around.
  assert.equal(compareJobRecordVersions(succeeded, running), 0)
  assert.equal(shouldAcceptServerJob(running, succeeded), true)
  assert.equal(compareJobRecordVersions(running, succeeded), -1)
  assert.equal(shouldAcceptServerJob(succeeded, running), false)

  // Request order is the documented fallback for old servers; it can describe
  // a real retry or reset that the record itself cannot distinguish.
  assert.equal(compareJobRecordVersions(
    { ...running, serverSeq: 6 },
    { ...succeeded, serverSeq: 5 },
  ), 1)
  assert.equal(compareJobRecordVersions(
    { ...running, updated_at: null, serverSeq: 6 },
    { ...succeeded, updated_at: null, serverSeq: 5 },
  ), 1)
})

test('authorized list snapshots compare record versions with microsecond precision', () => {
  const local = withServerJobSeq(activeJob({
    job_id: 'job-1',
    progress: 10,
    updated_at: t(1002),
  }), 9)
  const olderRemote = activeJob({
    job_id: 'job-1',
    status: 'queued',
    progress: 0,
    updated_at: t(1001),
  })

  const rejected = reconcileAuthorizedJobs([local], [olderRemote], { snapshotSeq: 10 })
  assert.equal(rejected.jobs[0].status, 'running')
  assert.equal(rejected.jobs[0].progress, 10)
  assert.equal(rejected.jobs[0].updated_at, t(1002))
  assert.equal(rejected.appliedJobs.length, 0)

  // One microsecond inside the same millisecond is enough to apply.
  const accepted = reconcileAuthorizedJobs([local], [{
    ...olderRemote,
    status: 'succeeded',
    progress: 100,
    updated_at: t(1003),
  }], { snapshotSeq: 10 })
  assert.equal(accepted.jobs[0].status, 'succeeded')
  assert.equal(accepted.jobs[0].progress, 100)
  assert.equal(accepted.appliedJobs.length, 1)
})

test('a late enqueue replay never puts an old queued record back over succeeded', () => {
  const ui = createUiFixture()
  const tracked = ui.session.track(activeJob({
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    updated_at: t(2),
  }))
  const poll = ui.session.beginPoll(tracked.job_id)
  ui.session.applyPollResponse(tracked.job_id, terminalJob({
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    updated_at: t(4),
    result: { task_id: 'task-1', sample_ids: ['sample-1'] },
  }), poll.seq)
  assert.equal(ui.terminal.length, 1)

  // The idempotent replay of the earlier enqueue returns its original queued record.
  ui.session.track(activeJob({
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    updated_at: t(1),
  }), { snapshot: { scenario_id: 'late-replay' } })

  const [job] = ui.jobs()
  assert.equal(job.status, 'succeeded')
  assert.equal(job.updated_at, t(4))
  assert.equal(job.snapshot, undefined)
  assert.equal(ui.terminal.length, 1)
})

test('a list snapshot resolving after same-batch poll and enqueue updates keeps newer records', () => {
  const ui = createUiFixture()
  const snapshotSeq = ui.session.beginList()
  const tracked = ui.session.track(activeJob({ job_id: 'job-a', updated_at: t(2) }))
  const poll = ui.session.beginPoll(tracked.job_id)
  ui.session.applyPollResponse(tracked.job_id, terminalJob({
    job_id: 'job-a',
    updated_at: t(4),
  }), poll.seq)
  ui.session.track(activeJob({ job_id: 'job-b', updated_at: t(3) }))

  // The list was issued first and returns an older projection for job-a and no job-b.
  ui.session.applyList([activeJob({ job_id: 'job-a', updated_at: t(1) })], { snapshotSeq })

  const jobs = ui.jobs()
  assert.deepEqual(jobs.map((job) => job.job_id), ['job-b', 'job-a'])
  assert.equal(jobs.find((job) => job.job_id === 'job-a').status, 'succeeded')
  assert.equal(jobs.find((job) => job.job_id === 'job-a').updated_at, t(4))
  assert.equal(jobs.find((job) => job.job_id === 'job-b').status, 'running')
})

test('a stale list record cannot trigger a terminal handler', () => {
  const ui = createUiFixture()
  ui.session.track(activeJob({ job_id: 'job-stale', updated_at: t(3) }))

  ui.session.applyList([terminalJob({
    job_id: 'job-stale',
    updated_at: t(2),
  })], { snapshotSeq: 5 })

  assert.equal(ui.terminal.length, 0)
  assert.equal(ui.jobs()[0].status, 'running')
  assert.equal(ui.jobs()[0].updated_at, t(3))
})

test('a list-won terminal generation runs the handler once and restores the result once', () => {
  const ui = createUiFixture()
  ui.session.track(activeJob({
    job_id: 'job-gen',
    job_type: 'dataset_generation',
    updated_at: t(2),
  }), { snapshot: { scenario_id: 'scenario-1' } })
  const succeeded = terminalJob({
    job_id: 'job-gen',
    job_type: 'dataset_generation',
    updated_at: t(3),
    result: { task_id: 'task-1', sample_ids: ['sample-1'] },
  })

  // The list wins running -> succeeded; activeJobKey becomes empty and no poll runs.
  ui.session.applyList([succeeded], { snapshotSeq: ui.session.beginList() })
  assert.equal(ui.terminal.length, 1)
  assert.equal(ui.restored.length, 1)
  assert.equal(ui.generationResult.task_id, 'task-1')

  // A later identical snapshot stays quiet.
  ui.session.applyList([succeeded], {
    snapshotSeq: ui.session.beginList(),
    hasGenerationResult: true,
  })
  assert.equal(ui.terminal.length, 1)
  assert.equal(ui.restored.length, 1)
})

test('initial history stays quiet while restoring the latest generation result once', () => {
  const ui = createUiFixture()
  const history = [
    terminalJob({
      job_id: 'job-new-gen',
      job_type: 'dataset_generation',
      result: { task_id: 'task-new', sample_ids: ['sample-new'] },
    }),
    terminalJob({
      job_id: 'job-old-gen',
      job_type: 'dataset_generation',
      result: { task_id: 'task-old', sample_ids: ['sample-old'] },
    }),
    terminalJob({ job_id: 'job-doc', job_type: 'document_ingest' }),
  ]

  ui.session.applyList(history, { snapshotSeq: ui.session.beginList() })
  assert.equal(ui.terminal.length, 0)
  assert.equal(ui.restored.length, 1)
  assert.equal(ui.generationResult.task_id, 'task-new')

  // Only the initial history restore runs; an already visible result is not replaced.
  ui.session.applyList(history, {
    snapshotSeq: ui.session.beginList(),
    hasGenerationResult: true,
  })
  assert.equal(ui.restored.length, 1)
})

test('a tracked generation owns the result view while history stays quiet', () => {
  const ui = createUiFixture()
  ui.session.track(activeJob({
    job_id: 'job-live',
    job_type: 'dataset_generation',
    updated_at: t(5),
  }))
  ui.session.applyList([terminalJob({
    job_id: 'job-history',
    job_type: 'dataset_generation',
    result: { task_id: 'task-history', sample_ids: ['sample-history'] },
  })], { snapshotSeq: ui.session.beginList() })

  assert.equal(ui.terminal.length, 0)
  assert.equal(ui.restored.length, 0)
  assert.equal(ui.generationResult, null)
})

test('cancellationSaving is cleared by its own request even when the record is discarded', () => {
  const ui = createUiFixture()
  const tracked = ui.session.track(activeJob({ job_id: 'job-cancel', updated_at: t(2) }))
  const cancel = ui.session.beginCancel(tracked.job_id)
  assert.equal(ui.jobs()[0].cancellationSaving, true)

  const poll = ui.session.beginPoll(tracked.job_id)
  ui.session.applyPollResponse(tracked.job_id, terminalJob({
    job_id: 'job-cancel',
    updated_at: t(4),
  }), poll.seq)
  assert.equal(ui.terminal.length, 1)

  // The cancel response carries an older running record and loses the comparison.
  const settlement = ui.session.settleCancel(cancel, {
    latest: activeJob({ job_id: 'job-cancel', updated_at: t(3) }),
  })
  assert.equal(settlement.applied, false)
  const [job] = ui.jobs()
  assert.equal(job.cancellationSaving, false)
  assert.equal(job.cancellationRequestSeq, null)
  assert.equal(job.status, 'succeeded')
  assert.equal(ui.terminal.length, 1)
})

test('a missing poll or cancel projection is a no-op that still settles its saving flag', () => {
  const ui = createUiFixture()
  const tracked = ui.session.track(activeJob({ job_id: 'job-empty', updated_at: t(1) }))
  const poll = ui.session.beginPoll(tracked.job_id)
  ui.session.applyPollResponse(tracked.job_id, null, poll.seq)
  assert.equal(ui.jobs()[0].status, 'running')
  assert.equal(ui.jobs()[0].updated_at, t(1))

  const cancel = ui.session.beginCancel(tracked.job_id)
  ui.session.settleCancel(cancel, { latest: null })
  assert.equal(ui.jobs()[0].cancellationSaving, false)
  assert.equal(ui.jobs()[0].cancellationRequestSeq, null)
})

test('stale poll and cancel errors never overwrite a newer record or terminal state', () => {
  const ui = createUiFixture()
  const tracked = ui.session.track(activeJob({ job_id: 'job-error', updated_at: t(1) }))
  const poll = ui.session.beginPoll(tracked.job_id)
  const cancel = ui.session.beginCancel(tracked.job_id)
  const newerPoll = ui.session.beginPoll(tracked.job_id)
  ui.session.applyPollResponse(tracked.job_id, terminalJob({
    job_id: 'job-error',
    updated_at: t(5),
  }), newerPoll.seq)

  assert.equal(ui.session.applyPollError(poll, 'stale network error'), false)
  ui.session.settleCancel(cancel, { error: new Error('stale cancel error') })

  const [job] = ui.jobs()
  assert.equal(job.pollError, '')
  assert.equal(job.cancellationSaving, false)
  assert.equal(job.status, 'succeeded')
  assert.equal(ui.terminal.length, 1)
})

test('local UI context is backfilled from the current record, not a request-time closure', () => {
  const current = {
    job_id: 'job-context',
    job_type: 'document_ingest',
    status: 'running',
    updated_at: t(4),
    document_title: 'Current title',
    graphScope: 'current-scope',
    snapshot: { scenario_id: 'current' },
    pollError: '',
  }
  // A server projection explicitly clears page_numbers while omitting local-only fields.
  const merged = mergeJobServerRecord(current, {
    job_id: 'job-context',
    job_type: 'document_ingest',
    status: 'running',
    updated_at: t(5),
    page_numbers: null,
  })
  assert.equal(merged.page_numbers, null)
  assert.equal(merged.document_title, 'Current title')
  assert.equal(merged.graphScope, 'current-scope')
  assert.deepEqual(merged.snapshot, { scenario_id: 'current' })
  assert.equal(merged.pollError, '')
  assert.equal(merged.updated_at, t(5))
})

test('in-flight jobs restored from the list receive terminal effects once', () => {
  const ui = createUiFixture()
  const running = activeJob({ job_type: 'dataset_generation', updated_at: t(1) })
  ui.session.applyList([running], { snapshotSeq: ui.session.beginList() })
  assert.equal(ui.terminal.length, 0)

  const poll = ui.session.beginPoll(running.job_id)
  const completed = {
    ...running,
    status: 'succeeded',
    updated_at: t(2),
    result: { task_id: 'task-restored', sample_ids: ['sample-restored'] },
  }
  ui.session.applyPollResponse(running.job_id, completed, poll.seq)
  ui.session.applyList([completed], {
    snapshotSeq: ui.session.beginList(),
    hasGenerationResult: true,
  })
  assert.equal(ui.terminal.length, 1)
  assert.equal(ui.generationResult.task_id, 'task-restored')
})

test('equal-time cancel responses cannot replace a later poll record', () => {
  const ui = createUiFixture()
  const running = activeJob({ progress: 10, updated_at: t(1) })
  ui.session.track(running)
  const cancel = ui.session.beginCancel(running.job_id)
  const poll = ui.session.beginPoll(running.job_id)
  ui.session.applyPollResponse(running.job_id, { ...running, progress: 80 }, poll.seq)

  const outcome = ui.session.settleCancel(cancel, { latest: running })
  assert.equal(outcome.applied, false)
  assert.equal(ui.jobs()[0].progress, 80)
  assert.equal(ui.jobs()[0].serverSeq, poll.seq)
  assert.equal(ui.jobs()[0].cancellationSaving, false)
})

test('enqueue context only fills pages the server omitted', () => {
  const ui = createUiFixture()
  const running = activeJob({ job_type: 'document_page_enrichment' })
  assert.deepEqual(
    ui.session.track({ ...running, page_numbers: [2] }, { page_numbers: [1, 2] }).page_numbers,
    [2],
  )
  assert.equal(
    ui.session.track({ ...running, page_numbers: null }, { page_numbers: [1, 2] }).page_numbers,
    null,
  )
  assert.deepEqual(ui.session.track(running, { page_numbers: [1, 2] }).page_numbers, [1, 2])
})

test('equal-time enqueue uses its request start order when it settles after a poll', () => {
  const ui = createUiFixture()
  const running = activeJob({ progress: 10, updated_at: t(1) })
  ui.session.track(running)
  const enqueueSeq = ui.session.beginEnqueue()
  const poll = ui.session.beginPoll(running.job_id)
  ui.session.applyPollResponse(running.job_id, { ...running, progress: 80 }, poll.seq)
  ui.session.track(running, {}, enqueueSeq)

  assert.equal(ui.jobs()[0].progress, 80)
  assert.equal(ui.jobs()[0].serverSeq, poll.seq)
})
