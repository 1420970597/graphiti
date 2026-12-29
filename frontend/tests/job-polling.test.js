import assert from 'node:assert/strict'
import test from 'node:test'
import {
  JOB_POLL_MAX_BACKOFF_MS,
  createBoundedPollController,
  isDocumentVisible,
  pollBackoffMs,
  watchDocumentVisibility,
} from '../src/job-polling.js'

async function flushPromises() {
  await Promise.resolve()
  await Promise.resolve()
  await new Promise((resolve) => setImmediate(resolve))
}

function createFakeClock(start = 0) {
  let time = start
  let nextId = 1
  const timers = new Map()
  return {
    now: () => time,
    setTimeout(callback, delay) {
      const id = nextId
      nextId += 1
      timers.set(id, { callback, at: time + Math.max(0, Number(delay) || 0) })
      return id
    },
    clearTimeout(id) {
      timers.delete(id)
    },
    pendingDelays() {
      return [...timers.values()].map((timer) => timer.at - time).sort((a, b) => a - b)
    },
    advance(ms) {
      const target = time + ms
      while (true) {
        const due = [...timers.entries()]
          .filter(([, timer]) => timer.at <= target)
          .sort((a, b) => a[1].at - b[1].at || a[0] - b[0])[0]
        if (!due) break
        const [id, timer] = due
        timers.delete(id)
        time = timer.at
        timer.callback()
      }
      time = target
    },
  }
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((settle, fail) => {
    resolve = settle
    reject = fail
  })
  return { promise, resolve, reject }
}

test('poll backoff doubles on failures and is capped at 30 seconds', () => {
  assert.equal(pollBackoffMs(1), 10_000)
  assert.equal(pollBackoffMs(2), 20_000)
  assert.equal(pollBackoffMs(3), 30_000)
  assert.equal(pollBackoffMs(4), JOB_POLL_MAX_BACKOFF_MS)
  assert.equal(pollBackoffMs(30), JOB_POLL_MAX_BACKOFF_MS)
})

test('bounded poller never exceeds the concurrency limit and polls every key', async () => {
  const keys = Array.from({ length: 12 }, (_, index) => `job-${index}`)
  const pending = new Map()
  const calls = []
  const results = []
  let active = 0
  let maxActive = 0
  const clock = createFakeClock()
  const controller = createBoundedPollController({
    getKeys: () => keys,
    poll: (key) => {
      calls.push(key)
      active += 1
      maxActive = Math.max(maxActive, active)
      const request = deferred()
      pending.set(key, request)
      return request.promise.finally(() => {
        active -= 1
      })
    },
    onResult: (key) => results.push(key),
    maxConcurrency: 5,
    intervalMs: 5000,
    timeoutMs: 60_000,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
  })

  controller.start()
  assert.deepEqual(calls, keys.slice(0, 5))
  assert.equal(maxActive, 5)

  while (results.length < keys.length) {
    const next = [...pending.entries()].find(([, request]) => !request.settled)
    assert.ok(next, 'a request should be in flight')
    const [key, request] = next
    request.settled = true
    request.resolve({ job_id: key })
    pending.delete(key)
    await flushPromises()
  }

  assert.equal(maxActive, 5)
  assert.equal(calls.length, 12)
  assert.deepEqual(results, keys)
  controller.stop()
})

test('failed polls back off exponentially and a success resets the interval', async () => {
  const clock = createFakeClock()
  let attempts = 0
  let succeed = false
  const errors = []
  const results = []
  const controller = createBoundedPollController({
    getKeys: () => ['job-1'],
    poll: () => {
      attempts += 1
      return succeed
        ? Promise.resolve({ job_id: 'job-1', status: 'running' })
        : Promise.reject(new Error('offline'))
    },
    onError: (_key, error) => errors.push(error.message),
    onResult: (key) => results.push(key),
    intervalMs: 5000,
    maxBackoffMs: 30_000,
    timeoutMs: 60_000,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
  })

  controller.start()
  await flushPromises()
  assert.equal(attempts, 1)
  assert.deepEqual(errors, ['offline'])
  assert.deepEqual(clock.pendingDelays(), [10_000])

  clock.advance(9999)
  await flushPromises()
  assert.equal(attempts, 1)
  clock.advance(1)
  await flushPromises()
  assert.equal(attempts, 2)
  assert.deepEqual(clock.pendingDelays(), [20_000])

  clock.advance(20_000)
  await flushPromises()
  assert.equal(attempts, 3)
  assert.deepEqual(clock.pendingDelays(), [30_000])

  clock.advance(30_000)
  await flushPromises()
  assert.equal(attempts, 4)
  assert.deepEqual(clock.pendingDelays(), [30_000], 'backoff is capped')

  succeed = true
  clock.advance(30_000)
  await flushPromises()
  assert.equal(attempts, 5)
  assert.deepEqual(results, ['job-1'])
  assert.deepEqual(clock.pendingDelays(), [5000], 'success returns to the base interval')
  controller.stop()
})

test('a timed-out poll aborts the request and retries after backoff', async () => {
  const clock = createFakeClock()
  const signals = []
  const errors = []
  const controller = createBoundedPollController({
    getKeys: () => ['job-slow'],
    poll: (_key, { signal }) => {
      signals.push(signal)
      return new Promise(() => {})
    },
    onError: (_key, error) => errors.push(error),
    timeoutMs: 15_000,
    intervalMs: 5000,
    maxBackoffMs: 30_000,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
  })

  controller.start()
  await flushPromises()
  assert.equal(signals.length, 1)
  assert.equal(clock.pendingDelays().includes(15_000), true)

  clock.advance(15_000)
  await flushPromises()
  assert.equal(signals[0].aborted, true)
  assert.equal(errors.length, 1)
  assert.equal(errors[0].name, 'TimeoutError')
  assert.equal(controller.getPendingCount(), 0)
  assert.deepEqual(clock.pendingDelays(), [10_000])
  controller.stop()
})

test('visibility pause aborts in-flight polls and resumes with a fresh request', async () => {
  const clock = createFakeClock()
  const pending = []
  const signals = []
  const results = []
  const errors = []
  const controller = createBoundedPollController({
    getKeys: () => ['job-1'],
    poll: (_key, { signal }) => {
      const request = deferred()
      signals.push(signal)
      pending.push(request)
      return request.promise
    },
    onResult: (key, value) => results.push(value),
    onError: (_key, error) => errors.push(error),
    isVisible: () => true,
    intervalMs: 5000,
    timeoutMs: 60_000,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
  })

  controller.start()
  await flushPromises()
  assert.equal(pending.length, 1)

  controller.setVisible(false)
  assert.equal(signals[0].aborted, true)
  assert.equal(controller.getPendingCount(), 0)
  assert.deepEqual(clock.pendingDelays(), [], 'hidden pages schedule no wake timer')

  // A late result from the paused request is stale and must be ignored.
  pending[0].resolve({ stale: true })
  await flushPromises()
  assert.deepEqual(results, [])
  assert.deepEqual(errors, [])

  controller.setVisible(true)
  await flushPromises()
  assert.equal(pending.length, 2, 'resume polls immediately')
  pending[1].resolve({ fresh: true })
  await flushPromises()
  assert.deepEqual(results, [{ fresh: true }])
  assert.deepEqual(errors, [])
  controller.stop()
})

test('a stale response from a previous request cannot replace a newer one', async () => {
  const clock = createFakeClock()
  const pending = []
  const results = []
  const controller = createBoundedPollController({
    getKeys: () => ['job-1'],
    poll: () => {
      const request = deferred()
      pending.push(request)
      return request.promise
    },
    onResult: (_key, value) => results.push(value),
    intervalMs: 5000,
    timeoutMs: 60_000,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
  })

  controller.start()
  await flushPromises()
  controller.setVisible(false)
  controller.setVisible(true)
  await flushPromises()
  assert.equal(pending.length, 2)

  // The old request settles after a newer request was already started.
  pending[0].resolve({ version: 1 })
  await flushPromises()
  assert.deepEqual(results, [])
  pending[1].resolve({ version: 2 })
  await flushPromises()
  assert.deepEqual(results, [{ version: 2 }])
  controller.stop()
})

test('manual retry bypasses backoff, refuses overlap, and resumes after a terminal one-shot', async () => {
  const clock = createFakeClock()
  let active = true
  let attempts = 0
  let pendingRequest = null
  const results = []
  const errors = []
  const controller = createBoundedPollController({
    getKeys: () => (active ? ['job-1'] : []),
    shouldContinue: () => active,
    poll: () => {
      attempts += 1
      const request = deferred()
      pendingRequest = request
      return request.promise
    },
    onResult: (key) => results.push(key),
    onError: (_key, error) => errors.push(error),
    intervalMs: 5000,
    timeoutMs: 60_000,
    now: clock.now,
    setTimeout: clock.setTimeout,
    clearTimeout: clock.clearTimeout,
  })

  controller.start()
  await flushPromises()
  assert.equal(attempts, 1)
  assert.equal(controller.retry('job-1'), false, 'an in-flight poll cannot be duplicated')

  pendingRequest.reject(new Error('temporary'))
  await flushPromises()
  assert.equal(errors.length, 1)
  assert.deepEqual(clock.pendingDelays(), [10_000])

  assert.equal(controller.retry('job-1'), true)
  await flushPromises()
  assert.equal(attempts, 2, 'retry runs immediately instead of waiting for backoff')

  active = false
  pendingRequest.resolve({ status: 'succeeded' })
  await flushPromises()
  assert.deepEqual(results, ['job-1'])
  assert.equal(controller.getPendingCount(), 0)
  assert.deepEqual(clock.pendingDelays(), [], 'terminal keys stop polling')
  controller.stop()
})

test('document visibility helper and subscription handle missing or hidden documents', () => {
  assert.equal(isDocumentVisible(undefined), true)
  assert.equal(isDocumentVisible({ visibilityState: 'visible' }), true)
  assert.equal(isDocumentVisible({ visibilityState: 'hidden' }), false)

  const listeners = new Map()
  const doc = {
    visibilityState: 'visible',
    addEventListener(type, handler) {
      listeners.set(type, handler)
    },
    removeEventListener(type) {
      listeners.delete(type)
    },
  }
  const states = []
  const stop = watchDocumentVisibility((visible) => states.push(visible), doc)
  doc.visibilityState = 'hidden'
  listeners.get('visibilitychange')()
  doc.visibilityState = 'visible'
  listeners.get('visibilitychange')()
  stop()
  assert.deepEqual(states, [false, true])
  assert.equal(listeners.size, 0)
})
