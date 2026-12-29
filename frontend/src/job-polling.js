import {
  beginAbortableRequest,
  createRequestState,
  invalidateRequest,
  isCurrentRequest,
  settleRequest,
} from './request-state.js'

export const JOB_POLL_INTERVAL_MS = 5000
export const JOB_POLL_MAX_CONCURRENCY = 5
export const JOB_POLL_MAX_BACKOFF_MS = 30_000
export const JOB_POLL_REQUEST_TIMEOUT_MS = 15_000
export const JOB_EVENT_POLL_INTERVAL_MS = 10_000
export const JOB_EVENT_POLL_MAX_BACKOFF_MS = 30_000
export const JOB_EVENT_POLL_REQUEST_TIMEOUT_MS = 15_000

function defaultSetTimeout(callback, delay) {
  if (typeof globalThis.window?.setTimeout === 'function') {
    return globalThis.window.setTimeout(callback, delay)
  }
  return globalThis.setTimeout(callback, delay)
}

function defaultClearTimeout(timerId) {
  if (typeof globalThis.window?.clearTimeout === 'function') {
    globalThis.window.clearTimeout(timerId)
    return
  }
  globalThis.clearTimeout(timerId)
}

export function pollBackoffMs(
  failureCount,
  { intervalMs = JOB_POLL_INTERVAL_MS, maxBackoffMs = JOB_POLL_MAX_BACKOFF_MS } = {},
) {
  const interval = Number.isFinite(intervalMs) && intervalMs > 0
    ? intervalMs
    : JOB_POLL_INTERVAL_MS
  const cap = Number.isFinite(maxBackoffMs) && maxBackoffMs >= interval
    ? maxBackoffMs
    : Math.max(interval, JOB_POLL_MAX_BACKOFF_MS)
  const failures = Math.max(1, Math.trunc(Number(failureCount) || 1))
  return Math.min(cap, interval * (2 ** Math.min(failures, 20)))
}

export function isDocumentVisible(doc = globalThis.document) {
  if (!doc) return true
  if (typeof doc.visibilityState === 'string') return doc.visibilityState !== 'hidden'
  return doc.hidden !== true
}

export function watchDocumentVisibility(onChange, doc = globalThis.document) {
  if (!doc || typeof doc.addEventListener !== 'function') return () => {}
  const handleVisibilityChange = () => onChange(isDocumentVisible(doc))
  doc.addEventListener('visibilitychange', handleVisibilityChange)
  return () => {
    if (typeof doc.removeEventListener === 'function') {
      doc.removeEventListener('visibilitychange', handleVisibilityChange)
    }
  }
}

export function createPollTimeoutError() {
  const error = new Error('请求超时，请稍后重试')
  error.name = 'TimeoutError'
  return error
}

/**
 * Poll a dynamic set of keys through one bounded worker pool.
 *
 * Each key has its own request-state token and abort controller, failure
 * count, and next eligible time. Timers are single-shot wakeups rather than a
 * fixed interval, so concurrency never exceeds `maxConcurrency`, failed keys
 * back off exponentially up to `maxBackoffMs`, and hidden pages pause without
 * scheduling background work. Stopping, hiding, or superseding a key aborts
 * its in-flight request and invalidates its token so stale responses and
 * errors cannot settle into the session.
 */
export function createBoundedPollController({
  getKeys,
  poll,
  onStart = () => null,
  onResult = () => {},
  onError = () => {},
  shouldContinue = () => true,
  canPoll = () => true,
  isVisible = () => true,
  getSessionEpoch = () => 0,
  maxConcurrency = JOB_POLL_MAX_CONCURRENCY,
  intervalMs = JOB_POLL_INTERVAL_MS,
  maxBackoffMs = JOB_POLL_MAX_BACKOFF_MS,
  timeoutMs = JOB_POLL_REQUEST_TIMEOUT_MS,
  now = () => Date.now(),
  setTimeout: scheduleTimeout = defaultSetTimeout,
  clearTimeout: cancelTimeout = defaultClearTimeout,
} = {}) {
  const states = new Map()
  let started = false
  let stopped = false
  let visible = true
  let inFlightCount = 0
  let wakeTimer = null
  let wakeAt = Infinity

  function currentKeys() {
    let raw = []
    try {
      raw = typeof getKeys === 'function' ? getKeys() : []
    } catch {
      raw = []
    }
    if (!Array.isArray(raw)) return []
    const keys = []
    const seen = new Set()
    for (const key of raw) {
      if (seen.has(key)) continue
      seen.add(key)
      try {
        if (!shouldContinue(key)) continue
      } catch {
        continue
      }
      keys.push(key)
    }
    return keys
  }

  function createState() {
    return {
      failures: 0,
      nextEligibleAt: 0,
      inFlight: false,
      requestState: createRequestState(),
      token: null,
      timeoutId: null,
    }
  }

  function clearWakeTimer() {
    if (wakeTimer !== null) {
      cancelTimeout(wakeTimer)
      wakeTimer = null
    }
    wakeAt = Infinity
  }

  function releaseRequest(state) {
    if (state.timeoutId !== null) {
      cancelTimeout(state.timeoutId)
      state.timeoutId = null
    }
    if (state.inFlight) {
      state.inFlight = false
      inFlightCount = Math.max(0, inFlightCount - 1)
    }
    state.token = null
  }

  function invalidateState(state) {
    if (state.timeoutId !== null) {
      cancelTimeout(state.timeoutId)
      state.timeoutId = null
    }
    invalidateRequest(state.requestState)
    if (state.inFlight) {
      state.inFlight = false
      inFlightCount = Math.max(0, inFlightCount - 1)
    }
    state.token = null
  }

  let controller

  function startPoll(key, state) {
    if (!canPoll()) return
    const epoch = getSessionEpoch()
    const request = beginAbortableRequest(state.requestState, { sessionEpoch: epoch, key })
    if (!request) return
    state.inFlight = true
    inFlightCount += 1
    state.token = request.token
    let timeoutError = null
    let context = null
    try {
      context = onStart(key)
    } catch {
      context = null
    }
    let rejectTimeout
    const timeoutPromise = new Promise((_, reject) => {
      rejectTimeout = reject
    })
    state.timeoutId = scheduleTimeout(() => {
      if (state.token !== request.token) return
      timeoutError = createPollTimeoutError()
      try {
        request.controller.abort(timeoutError)
      } catch {
        // Best effort: the request is already invalidated below.
      }
      rejectTimeout(timeoutError)
    }, timeoutMs)

    let pending
    try {
      pending = Promise.resolve(poll(key, { signal: request.signal, timeoutMs }))
    } catch (error) {
      pending = Promise.reject(error)
    }

    Promise.race([pending, timeoutPromise]).then((result) => {
      if (state.token !== request.token) return
      if (!isCurrentRequest(state.requestState, request.token, { sessionEpoch: epoch, key })) {
        releaseRequest(state)
        return
      }
      if (!settleRequest(state.requestState, request.token, { sessionEpoch: epoch, key })) return
      releaseRequest(state)
      if (stopped || !started || !canPoll()) return
      state.failures = 0
      state.nextEligibleAt = now() + intervalMs
      try {
        onResult(key, result, context)
      } catch {
        // A consumer callback must not break the polling loop.
      }
      run()
    }, (error) => {
      if (state.token !== request.token) return
      if (!isCurrentRequest(state.requestState, request.token, { sessionEpoch: epoch, key })) {
        releaseRequest(state)
        return
      }
      if (!settleRequest(state.requestState, request.token, { sessionEpoch: epoch, key })) return
      releaseRequest(state)
      if (stopped || !started || !canPoll()) return
      const failure = timeoutError ?? error
      state.failures += 1
      state.nextEligibleAt = now() + pollBackoffMs(state.failures, {
        intervalMs,
        maxBackoffMs,
      })
      try {
        onError(key, failure, context)
      } catch {
        // A consumer callback must not break the polling loop.
      }
      run()
    })
  }

  function syncStates(keys) {
    const keySet = new Set(keys)
    for (const [key, state] of [...states]) {
      if (keySet.has(key)) continue
      invalidateState(state)
      states.delete(key)
    }
    for (const key of keys) {
      if (!states.has(key)) states.set(key, createState())
    }
  }

  function scheduleWake(keys) {
    if (!started || stopped || !visible || !isVisible() || !canPoll()) {
      clearWakeTimer()
      return
    }
    const nowMs = now()
    let nextWake = Infinity
    for (const key of keys) {
      const state = states.get(key)
      if (!state || state.inFlight) continue
      if (state.nextEligibleAt > nowMs) nextWake = Math.min(nextWake, state.nextEligibleAt)
    }
    if (nextWake === Infinity) {
      clearWakeTimer()
      return
    }
    if (wakeTimer !== null && wakeAt === nextWake) return
    clearWakeTimer()
    wakeAt = nextWake
    const delay = Math.max(0, nextWake - nowMs)
    wakeTimer = scheduleTimeout(() => {
      wakeTimer = null
      wakeAt = Infinity
      run()
    }, delay)
  }

  function run() {
    if (!started || stopped) return
    const keys = currentKeys()
    syncStates(keys)
    if (!visible || !isVisible() || !canPoll()) {
      clearWakeTimer()
      return
    }
    const nowMs = now()
    let slots = Math.max(1, Math.trunc(maxConcurrency || 1)) - inFlightCount
    if (slots > 0) {
      for (const key of keys) {
        if (slots <= 0) break
        const state = states.get(key)
        if (!state || state.inFlight || state.nextEligibleAt > nowMs) continue
        startPoll(key, state)
        slots -= 1
      }
    }
    scheduleWake(keys)
  }

  controller = {
    start() {
      if (started && !stopped) return
      started = true
      stopped = false
      visible = isVisible()
      if (visible) run()
    },
    stop() {
      stopped = true
      started = false
      clearWakeTimer()
      for (const state of states.values()) invalidateState(state)
      states.clear()
      inFlightCount = 0
    },
    sync() {
      if (!started || stopped) return
      run()
    },
    setVisible(nextVisible) {
      const next = Boolean(nextVisible)
      if (next === visible) {
        if (next && started && !stopped) run()
        return
      }
      visible = next
      if (!visible) {
        clearWakeTimer()
        for (const state of states.values()) {
          if (state.inFlight) invalidateState(state)
        }
        return
      }
      if (!started || stopped) return
      const nowMs = now()
      for (const state of states.values()) {
        state.nextEligibleAt = Math.min(state.nextEligibleAt, nowMs)
      }
      run()
    },
    retry(key) {
      if (!started || stopped || !visible || !isVisible() || !canPoll()) return false
      if (!currentKeys().includes(key)) return false
      let state = states.get(key)
      if (!state) {
        state = createState()
        states.set(key, state)
      }
      if (state.inFlight) return false
      state.failures = 0
      state.nextEligibleAt = now()
      run()
      return true
    },
    getPendingCount() {
      return inFlightCount
    },
  }

  return controller
}
