import assert from 'node:assert/strict'
import test from 'node:test'
import { authApi } from '../src/api.js'

const SESSION_KEY = 'graphitiBusinessToken'
const OLD_SESSION = 'synthetic-session-old'
const NEW_SESSION = 'synthetic-session-new'

function createDeferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

function createMemoryStorage(initialValue) {
  const values = new Map(initialValue === undefined ? [] : [[SESSION_KEY, initialValue]])
  return {
    getItem(key) {
      return values.has(key) ? values.get(key) : null
    },
    setItem(key, value) {
      values.set(key, String(value))
    },
    removeItem(key) {
      values.delete(key)
    },
  }
}

function setupDelayedLogoutTransport() {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const response = createDeferred()
  const sessionStorage = createMemoryStorage(OLD_SESSION)
  const calls = []
  globalThis.sessionStorage = sessionStorage
  globalThis.fetch = (url, options) => {
    calls.push({ url, options })
    return response.promise
  }
  return {
    calls,
    response,
    sessionStorage,
    restore() {
      globalThis.sessionStorage = previousSessionStorage
      globalThis.fetch = previousFetch
    },
  }
}

function assertLogoutRequest(calls) {
  assert.equal(calls.length, 1)
  assert.equal(calls[0].url, '/api/v1/auth/logout')
  assert.equal(calls[0].options.method, 'POST')
  assert.equal(calls[0].options.headers.Authorization, `Bearer ${OLD_SESSION}`)
}

test('successful logout clears the old session before a delayed response and keeps a newer session', async () => {
  const transport = setupDelayedLogoutTransport()
  try {
    const pending = authApi.logout()

    assert.equal(transport.sessionStorage.getItem(SESSION_KEY), null)
    assertLogoutRequest(transport.calls)

    transport.sessionStorage.setItem(SESSION_KEY, NEW_SESSION)
    transport.response.resolve({ ok: true, status: 204, json: async () => null })
    await pending

    assert.equal(transport.sessionStorage.getItem(SESSION_KEY), NEW_SESSION)
  } finally {
    transport.restore()
  }
})

test('failed logout clears the old session, still calls the API, and keeps a newer session', async () => {
  const transport = setupDelayedLogoutTransport()
  try {
    const pending = authApi.logout()

    assert.equal(transport.sessionStorage.getItem(SESSION_KEY), null)
    assertLogoutRequest(transport.calls)

    transport.sessionStorage.setItem(SESSION_KEY, NEW_SESSION)
    const rejection = assert.rejects(pending, /synthetic network failure/)
    transport.response.reject(new Error('synthetic network failure'))
    await rejection

    assert.equal(transport.sessionStorage.getItem(SESSION_KEY), NEW_SESSION)
  } finally {
    transport.restore()
  }
})
