import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  JOB_STORAGE_KEY,
  clearLegacyJobStorage,
  clearSessionBrowserData,
  isCurrentSessionEpoch,
  isCurrentSessionRequest,
  reconcileAuthorizedJobs,
} from '../src/job-session-state.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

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

test('workspace jobs stay empty and never read or persist the legacy browser cache', () => {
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

test('authorized list refresh preserves in-memory tracked context and newer progress', () => {
  const localTracked = {
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    status: 'running',
    progress: 70,
    stage: 'answer_generation',
    graphScope: 'scope-local',
    snapshot: { scenario_id: 'scenario-1', has_instantiation: true },
    pollError: '',
  }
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

  const restored = reconcileAuthorizedJobs([localTracked], remoteJobs, {
    hasGenerationResult: false,
  })
  assert.equal(restored.jobs[0].job_id, 'job-generation')
  assert.equal(restored.jobs[0].status, 'running')
  assert.equal(restored.jobs[0].progress, 70)
  assert.equal(restored.jobs[0].graphScope, 'scope-local')
  assert.equal(restored.jobs[0].graph_scope, 'scope-server')
  assert.deepEqual(restored.jobs[0].snapshot, localTracked.snapshot)
  assert.equal(restored.generationJob, null)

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
  const listStart = mainSource.indexOf('jobsApi.list({ limit: 100 }).then((remoteJobs) => {')
  assert.ok(listStart > 0)
  const listEnd = mainSource.indexOf('}, [tokenPresent, identityKey])', listStart)
  assert.ok(listEnd > listStart)
  const listBlock = mainSource.slice(listStart, listEnd)
  assert.match(listBlock, /isCurrentSessionRequest\(active, epoch, sessionEpoch\.current\)/)
  assert.match(listBlock, /\.catch\(\(\) => \{\s*if \(!isCurrentSessionRequest\(active, epoch, sessionEpoch\.current\)\) return/)
  assert.match(listBlock, /reconcileAuthorizedJobs\(/)
  const listEffectStart = mainSource.lastIndexOf('useEffect(', listStart)
  const listEffectLead = mainSource.slice(listEffectStart, listStart)
  assert.match(listEffectLead, /const epoch = sessionEpoch\.current/)
  assert.match(listEffectLead, /if \(!tokenPresent \|\| !identity\) return undefined/)

  const pollStart = mainSource.indexOf('async function pollJobs()')
  const pollEffectStart = mainSource.lastIndexOf('useEffect(', pollStart)
  const pollEnd = mainSource.indexOf('}, [tokenPresent, activeJobKey])', pollStart)
  assert.ok(pollStart > 0 && pollEnd > pollStart)
  const pollBlock = mainSource.slice(pollEffectStart, pollEnd)
  assert.match(pollBlock, /const epoch = sessionEpoch\.current/)
  assert.match(pollBlock, /isCurrentSessionRequest\(active, epoch, sessionEpoch\.current\)/)
  assert.match(pollBlock, /if \(!isActiveJob\(updated\)\) handleTerminalJob\(updated\)/)
  assert.ok(
    pollBlock.indexOf('if (!isCurrent()) return')
      < pollBlock.indexOf('handleTerminalJob(updated)'),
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
    cancelAfterAwait.indexOf('isCurrentSessionEpoch') < cancelAfterAwait.indexOf('handleTerminalJob'),
  )
  assert.ok(cancelAfterAwait.indexOf('isCurrentSessionEpoch') < cancelAfterAwait.indexOf('setJobs'))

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

test('unresolved-page ingest confirmation and queue toast describe extracted-text coverage', () => {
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
  assert.match(
    block,
    /setToast\(allowUnresolved \? '入图任务已排队，仅使用已提取的文本' : '文档图谱入库任务已排队'\)/,
  )
  assert.doesNotMatch(block, /未识别页面不会进入图谱|确认显式跳过这些页面/)
})
