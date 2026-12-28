import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'

let vite
let createJobSession

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'job-session-app-entry-test',
      enforce: 'pre',
      transform(code, id) {
        return id.endsWith('/src/main.jsx')
          ? code.replace("createRoot(document.getElementById('app')).render(<App />)", '')
          : undefined
      },
    }],
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ createJobSession } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function deferred() {
  let resolve
  const promise = new Promise((settle) => { resolve = settle })
  return { promise, resolve }
}

function job(overrides = {}) {
  return {
    job_id: 'job-generation',
    job_type: 'dataset_generation',
    status: 'running',
    ...overrides,
  }
}

test('the App entry job session settles delayed list, poll, and enqueue responses once', async () => {
  const terminal = []
  const restored = []
  const session = createJobSession({
    onTerminal: (record) => terminal.push(record),
    onGenerationJob: (record) => restored.push(record),
  })
  const listed = deferred()

  // The generation is tracked, then a list request is issued before the poll.
  session.track(job({ updated_at: '2026-01-02T03:04:05.000002Z' }), {
    snapshot: { scenario_id: 'synthetic' },
  })
  const snapshotSeq = session.beginList()
  const pollRequest = session.beginPoll('job-generation')
  session.applyPollResponse('job-generation', job({
    status: 'succeeded',
    updated_at: '2026-01-02T03:04:05.000004Z',
    result: { task_id: 'task-1', sample_ids: ['sample-1'] },
  }), pollRequest.seq)
  assert.equal(terminal.length, 1)

  // The list resolves late with the older running projection.
  listed.resolve([job({ updated_at: '2026-01-02T03:04:05.000001Z' })])
  session.applyList(await listed.promise, {
    snapshotSeq,
    hasGenerationResult: true,
  })

  assert.equal(session.getJobs()[0].status, 'succeeded')
  assert.equal(session.getJobs()[0].updated_at, '2026-01-02T03:04:05.000004Z')
  assert.deepEqual(session.getJobs()[0].snapshot, { scenario_id: 'synthetic' })
  assert.equal(terminal.length, 1)
  assert.equal(restored.length, 0)

  // A replayed enqueue with the old queued record cannot roll the job back.
  session.track(job({ updated_at: '2026-01-02T03:04:05.000003Z' }))
  assert.equal(session.getJobs()[0].status, 'succeeded')
  assert.equal(terminal.length, 1)
})
