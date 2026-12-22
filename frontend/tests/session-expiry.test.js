import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { afterEach, test } from 'node:test'
import {
  authApi,
  datasetsApi,
  documentsApi,
  jobsApi,
  registerSessionExpiryHandler,
} from '../src/api.js'
import { isSessionExpiryExemptPath } from '../src/session-expiry.js'
import { FakeXMLHttpRequest } from './helpers/fake-xhr.js'

const SESSION_KEY = 'graphitiBusinessToken'
const TOKEN = 'synthetic-session-token'
const verifiedIdentity = {
  subject: 'synthetic-user',
  user_id: 'synthetic-user-id',
  roles: ['read_only'],
  corpus_ids: [],
  graph_scopes: null,
}

const cleanups = []
afterEach(() => {
  while (cleanups.length) cleanups.pop()()
})

function createMemoryStorage(initialToken = TOKEN) {
  const values = new Map()
  if (initialToken !== undefined) values.set(SESSION_KEY, initialToken)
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

function deferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

function installFetch(handler, { token = TOKEN } = {}) {
  const previousFetch = globalThis.fetch
  const previousStorage = globalThis.sessionStorage
  const storage = createMemoryStorage(token)
  const calls = []
  globalThis.sessionStorage = storage
  globalThis.fetch = (url, options = {}) => {
    const call = { url: String(url), options }
    calls.push(call)
    return handler(call)
  }
  cleanups.push(() => {
    globalThis.fetch = previousFetch
    globalThis.sessionStorage = previousStorage
  })
  return { calls, storage }
}

function registerHandler() {
  const events = []
  const unregister = registerSessionExpiryHandler(() => events.push('expired'))
  cleanups.push(unregister)
  return events
}

function jsonResponse(status, body = { detail: 'synthetic detail' }) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => null },
    async json() {
      return body
    },
  }
}

async function captureError(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  assert.fail('expected the request to reject')
}

test('a JSON 401 clears the token and notifies the expiry handler once', async () => {
  const events = registerHandler()
  const transport = installFetch(() => Promise.resolve(jsonResponse(401)))

  const error = await captureError(jobsApi.get('job-1'))

  assert.equal(error.status, 401)
  assert.equal(transport.storage.getItem(SESSION_KEY), null)
  assert.deepEqual(events, ['expired'])
})

test('concurrent 401 responses transition the session only once', async () => {
  const events = registerHandler()
  const responses = []
  const transport = installFetch(() => new Promise((resolve) => responses.push(resolve)))

  const pending = [jobsApi.get('job-1'), jobsApi.get('job-2')]
  assert.equal(transport.calls.length, 2)
  assert.equal(transport.calls[0].options.headers.Authorization, `Bearer ${TOKEN}`)

  responses[0](jsonResponse(401))
  responses[1](jsonResponse(401))
  await Promise.allSettled(pending)

  assert.equal(transport.storage.getItem(SESSION_KEY), null)
  assert.deepEqual(events, ['expired'])
})

test('a late 401 cannot end a session re-established with the same token value', async () => {
  const events = registerHandler()
  const oldResponse = deferred()
  const transport = installFetch((call) => {
    if (call.url === `/api/v1/jobs/job-old`) return oldResponse.promise
    if (call.url === '/api/v1/auth/login') {
      return Promise.resolve(jsonResponse(200, { access_token: TOKEN }))
    }
    if (call.url === '/api/v1/me') return Promise.resolve(jsonResponse(200, verifiedIdentity))
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })

  const pending = jobsApi.get('job-old')
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), verifiedIdentity)
  // The new session happens to carry the same token value as the old one.
  assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN)

  oldResponse.resolve(jsonResponse(401))
  await assert.rejects(pending)

  assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN)
  assert.deepEqual(events, [])
})

test('/me 401 stays under startup verification and does not end the session globally', async () => {
  const events = registerHandler()
  const transport = installFetch(() => Promise.resolve(jsonResponse(401)))

  const error = await captureError(authApi.me())

  assert.equal(error.status, 401)
  assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN)
  assert.deepEqual(events, [])
})

test('login and logout 401s keep their own error semantics', async () => {
  const events = registerHandler()
  installFetch(() => Promise.resolve(jsonResponse(401)))

  await assert.rejects(authApi.login('synthetic-user', 'synthetic-password'))
  await assert.rejects(authApi.logout(), { status: 401 })

  assert.deepEqual(events, [])
})

test('403, other server errors, and transport failures keep the session', async () => {
  const events = registerHandler()
  let transport = installFetch(() => Promise.resolve(jsonResponse(403)))
  await assert.rejects(jobsApi.get('job-1'))
  assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN)

  for (const status of [400, 404, 429, 500, 503]) {
    transport = installFetch(() => Promise.resolve(jsonResponse(status)))
    await assert.rejects(jobsApi.get('job-1'))
    assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN, `status ${status}`)
  }

  transport = installFetch(() => Promise.reject(new TypeError('synthetic network failure')))
  await assert.rejects(jobsApi.get('job-1'))
  assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN)
  assert.deepEqual(events, [])
})

test('an aborted request still rejects as aborted without ending the session', async () => {
  const events = registerHandler()
  const controller = new AbortController()
  const transport = installFetch(({ options }) => new Promise((resolve, reject) => {
    options.signal.addEventListener('abort', () => reject(options.signal.reason), { once: true })
  }))

  const pending = datasetsApi.downloadExport('export-1', { signal: controller.signal })
  controller.abort()
  const error = await captureError(pending)

  assert.equal(error.name, 'AbortError')
  assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN)
  assert.deepEqual(events, [])
})

test('aborting after headers arrive prevents a 401 from ending the session', async () => {
  const events = registerHandler()
  const controller = new AbortController()
  const headers = deferred()
  const transport = installFetch(() => headers.promise)

  const pending = datasetsApi.downloadExport('export-1', { signal: controller.signal })
  headers.resolve(jsonResponse(401))
  controller.abort()

  await assert.rejects(pending, { name: 'AbortError' })
  assert.equal(transport.storage.getItem(SESSION_KEY), TOKEN)
  assert.deepEqual(events, [])
})

test('a blob download 401 ends the session like an ordinary request', async () => {
  const events = registerHandler()
  const transport = installFetch(() => Promise.resolve(jsonResponse(401)))

  const error = await captureError(datasetsApi.downloadExport('export-1'))

  assert.equal(error.status, 401)
  assert.equal(transport.storage.getItem(SESSION_KEY), null)
  assert.deepEqual(events, ['expired'])
})

test('a dataset export 401 ends the session', async () => {
  const events = registerHandler()
  const transport = installFetch(() => Promise.resolve(jsonResponse(401)))

  const error = await captureError(datasetsApi.export({ format: 'jsonl' }))

  assert.equal(error.status, 401)
  assert.equal(transport.storage.getItem(SESSION_KEY), null)
  assert.deepEqual(events, ['expired'])
})

test('a document upload 401 ends the session from the XHR transport', async () => {
  const events = []
  const unregister = registerSessionExpiryHandler(() => {
    events.push('expired')
    // The workspace reset aborts the upload controller; the upload must keep
    // its own 401 error instead of turning into an abort.
    FakeXMLHttpRequest.instances[0]?.abort()
  })
  cleanups.push(unregister)
  const previousXhr = globalThis.XMLHttpRequest
  const previousStorage = globalThis.sessionStorage
  const storage = createMemoryStorage()
  globalThis.sessionStorage = storage
  globalThis.XMLHttpRequest = FakeXMLHttpRequest
  FakeXMLHttpRequest.reset()
  cleanups.push(() => {
    globalThis.XMLHttpRequest = previousXhr
    globalThis.sessionStorage = previousStorage
    FakeXMLHttpRequest.reset()
  })

  const pending = documentsApi.upload(new Blob(['synthetic upload']), {})
  const [xhr] = FakeXMLHttpRequest.instances
  assert.equal(xhr.headers.Authorization, `Bearer ${TOKEN}`)
  xhr.respond({ status: 401, body: { detail: 'synthetic detail' } })
  const error = await captureError(pending)

  assert.equal(error.status, 401)
  assert.equal(error.name, 'Error')
  assert.equal(storage.getItem(SESSION_KEY), null)
  assert.deepEqual(events, ['expired'])
})

test('central 401 handling clears the token even without a registered handler', async () => {
  const transport = installFetch(() => Promise.resolve(jsonResponse(401)))

  await assert.rejects(jobsApi.get('job-1'))

  assert.equal(transport.storage.getItem(SESSION_KEY), null)
})

test('auth routes and /me are exempt from global session expiry', () => {
  for (const path of ['/auth/login', '/auth/logout', '/me', '/auth/logout?reason=expired']) {
    assert.equal(isSessionExpiryExemptPath(path), true, path)
  }
  for (const path of ['/jobs/job-1', '/datasets/export', '/documents', '/me/extra', '/']) {
    assert.equal(isSessionExpiryExemptPath(path), false, path)
  }
})

test('the workspace expiry handler reuses the existing session lifecycle', () => {
  const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
  const start = mainSource.indexOf('useEffect(() => registerSessionExpiryHandler(() => {')
  assert.ok(start >= 0, 'the expiry handler must be registered on mount')
  const end = mainSource.indexOf('}), [])', start)
  assert.ok(end > start)
  const wiring = mainSource.slice(start, end)

  for (const expected of [
    'clearSessionBrowserData(undefined, sessionStorage)',
    'resetPrivateWorkspaceState()',
    'setTokenPresent(false)',
    'setAuthChecking(false)',
    "setAuthVerificationError('')",
    'setLoginOpen(true)',
    "setLoginError('登录状态已失效，请重新登录')",
    'setLoginSaving(false)',
  ]) {
    assert.equal(wiring.includes(expected), true, expected)
  }
})
