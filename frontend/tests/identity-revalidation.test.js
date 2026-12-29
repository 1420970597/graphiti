import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { afterEach, test } from 'node:test'
import {
  authApi,
  datasetsApi,
  documentsApi,
  jobsApi,
  registerIdentityRefreshHandler,
  registerSessionExpiryHandler,
  usersApi,
} from '../src/api.js'
import { isIdentityRevalidationExemptPath } from '../src/session-expiry.js'
import { FakeXMLHttpRequest } from './helpers/fake-xhr.js'

const ADMIN_IDENTITY = {
  subject: 'synthetic-admin',
  user_id: 'synthetic-admin-id',
  roles: ['system_admin'],
  corpus_ids: null,
  graph_scopes: null,
}
const DEMOTED_IDENTITY = {
  subject: 'synthetic-admin',
  user_id: 'synthetic-admin-id',
  roles: ['read_only'],
  corpus_ids: ['corpus-a'],
  graph_scopes: ['graph-a'],
}
const NEXT_IDENTITY = {
  subject: 'synthetic-next',
  user_id: 'synthetic-next-id',
  roles: ['read_only'],
  corpus_ids: [],
  graph_scopes: [],
}

const cleanups = []
afterEach(() => {
  while (cleanups.length) cleanups.pop()()
})

function jsonResponse(status, body = null) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => null },
    async json() {
      return body
    },
    async blob() {
      return new Blob(['synthetic-bytes'])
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

async function settle() {
  for (let index = 0; index < 8; index += 1) {
    await new Promise((resolve) => setImmediate(resolve))
  }
}

async function captureError(promise) {
  try {
    await promise
  } catch (error) {
    return error
  }
  assert.fail('expected request to reject')
}

function installFetch(handler) {
  const previousFetch = globalThis.fetch
  const previousDocument = globalThis.document
  const calls = []
  globalThis.document = { cookie: '' }
  globalThis.fetch = (url, options = {}) => {
    const call = { url: String(url), options }
    calls.push(call)
    return handler(call)
  }
  cleanups.push(() => {
    globalThis.fetch = previousFetch
    globalThis.document = previousDocument
  })
  return calls
}

function registerHandlers() {
  const identities = []
  const expiries = []
  const unregisterIdentity = registerIdentityRefreshHandler((identity) => identities.push(identity))
  const unregisterExpiry = registerSessionExpiryHandler(() => expiries.push('expired'))
  cleanups.push(unregisterIdentity, unregisterExpiry)
  return { identities, expiries }
}

function loginResponse() {
  return jsonResponse(200, {
    access_token: 'synthetic-access-token',
    csrf_token: 'synthetic-csrf-token',
  })
}

test('a 403 revalidates /me once and publishes the demoted identity without failing the session', async () => {
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    if (call.url === '/api/v1/users') {
      return Promise.resolve(jsonResponse(403, { detail: 'insufficient business role' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()

  meResponse = jsonResponse(200, DEMOTED_IDENTITY)
  const error = await captureError(usersApi.list())
  await settle()

  assert.equal(error.status, 403)
  assert.equal(error.message, 'insufficient business role')
  assert.deepEqual(identities, [DEMOTED_IDENTITY])
  assert.deepEqual(expiries, [])
  assert.deepEqual(calls.map((call) => call.url), ['/api/v1/users', '/api/v1/me'])
  assert.equal(calls[1].options.credentials, 'same-origin')
})

test('403 revalidation deduplicates concurrent requests and keeps the original error', async () => {
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    if (call.url.startsWith('/api/v1/jobs/')) {
      return Promise.resolve(jsonResponse(403, { detail: 'insufficient business role' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()

  const pendingMe = deferred()
  meResponse = pendingMe.promise
  const results = await Promise.all([jobsApi.get('job-a'), jobsApi.get('job-b')].map(captureError))
  await settle()

  assert.deepEqual(results.map((error) => error.status), [403, 403])
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)
  assert.deepEqual(identities, [])
  assert.deepEqual(expiries, [])

  pendingMe.resolve(jsonResponse(200, DEMOTED_IDENTITY))
  await settle()
  assert.deepEqual(identities, [DEMOTED_IDENTITY])
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)
})

test('403 revalidation handles deactivated accounts through the existing session expiry lifecycle', async () => {
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    if (call.url === '/api/v1/users') {
      return Promise.resolve(jsonResponse(403, { detail: 'insufficient business role' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()

  meResponse = jsonResponse(401, { detail: 'business session is invalid or expired' })
  await captureError(usersApi.list())
  await settle()

  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)
  assert.deepEqual(identities, [])
  assert.deepEqual(expiries, ['expired'])

  // Once expired, repeated late 403s from the old session must not revalidate
  // or notify the expiry handler a second time.
  await captureError(usersApi.list())
  await settle()
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)
  assert.deepEqual(expiries, ['expired'])
})

test('403 from /me is not revalidated recursively while a failed refresh keeps the session', async () => {
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    if (call.url === '/api/v1/users') {
      return Promise.resolve(jsonResponse(403, { detail: 'insufficient business role' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()

  // A standalone /me 403 stays under its caller (startup verification owns it).
  meResponse = jsonResponse(403, { detail: 'insufficient business role' })
  assert.equal((await captureError(authApi.me())).status, 403)
  await settle()
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)
  assert.deepEqual(identities, [])
  assert.deepEqual(expiries, [])

  // A transient refresh failure is swallowed and does not end the session.
  meResponse = jsonResponse(503, { detail: 'temporary failure' })
  await captureError(usersApi.list())
  await settle()
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 2)
  assert.deepEqual(identities, [])
  assert.deepEqual(expiries, [])

  // Repeated 403s within the cooldown do not start a retry storm.
  await captureError(usersApi.list())
  await captureError(usersApi.list())
  await settle()
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 2)

  // After the cooldown a later 403 is allowed to revalidate again.
  const originalNow = Date.now
  Date.now = () => originalNow() + 10_000
  cleanups.push(() => { Date.now = originalNow })
  await captureError(usersApi.list())
  await settle()
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 3)
})

test('a credential-rejecting refresh from a 403 expires via /me 403 too', async () => {
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    if (call.url === '/api/v1/users') {
      return Promise.resolve(jsonResponse(403, { detail: 'insufficient business role' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()

  meResponse = jsonResponse(403, { detail: 'insufficient business role' })
  await captureError(usersApi.list())
  await settle()
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)
  assert.deepEqual(identities, [])
  assert.deepEqual(expiries, ['expired'])
})

test('a late revalidation response from the old session cannot touch the next login', async () => {
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/auth/logout') return Promise.resolve(jsonResponse(204))
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    if (call.url === '/api/v1/users') {
      return Promise.resolve(jsonResponse(403, { detail: 'insufficient business role' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()

  const oldMe = deferred()
  meResponse = oldMe.promise
  await captureError(usersApi.list())
  await settle()
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)

  await authApi.logout()
  meResponse = jsonResponse(200, NEXT_IDENTITY)
  assert.deepEqual(await authApi.login('synthetic-next', 'synthetic-password'), NEXT_IDENTITY)

  // The old session's refresh now returns a credential rejection; it must not
  // expire or rewrite the newer session.
  oldMe.resolve(jsonResponse(401, { detail: 'business session is invalid or expired' }))
  await settle()
  assert.deepEqual(identities, [])
  assert.deepEqual(expiries, [])
})

test('a document upload 403 also triggers one shared identity revalidation', async () => {
  const previousXhr = globalThis.XMLHttpRequest
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  FakeXMLHttpRequest.reset()
  globalThis.XMLHttpRequest = FakeXMLHttpRequest
  cleanups.push(() => {
    globalThis.XMLHttpRequest = previousXhr
    FakeXMLHttpRequest.reset()
  })
  const { identities, expiries } = registerHandlers()
  meResponse = jsonResponse(200, DEMOTED_IDENTITY)

  const pending = documentsApi.upload(new Blob(['synthetic document']), { title: 'Synthetic' })
  const [xhr] = FakeXMLHttpRequest.instances
  xhr.respond({ status: 403, body: { detail: 'insufficient business role' } })
  const error = await captureError(pending)
  await settle()

  assert.equal(error.status, 403)
  assert.deepEqual(identities, [DEMOTED_IDENTITY])
  assert.deepEqual(expiries, [])
})

test('a dataset export 403 revalidates identity and keeps the cookie CSRF contract', async () => {
  let meResponse = jsonResponse(200, ADMIN_IDENTITY)
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(meResponse)
    if (call.url === '/api/v1/datasets/export') {
      return Promise.resolve(jsonResponse(403, { detail: 'insufficient business role' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()
  meResponse = jsonResponse(200, DEMOTED_IDENTITY)

  const error = await captureError(datasetsApi.export({ format: 'jsonl' }))
  await settle()

  assert.equal(error.status, 403)
  assert.deepEqual(identities, [DEMOTED_IDENTITY])
  assert.deepEqual(expiries, [])
  const exportCall = calls.find((call) => call.url === '/api/v1/datasets/export')
  assert.equal(exportCall.options.credentials, 'same-origin')
  assert.equal(exportCall.options.headers['X-CSRF-Token'], 'synthetic-csrf-token')
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 1)
})

test('a 401 still expires the active cookie session once without identity revalidation', async () => {
  const calls = installFetch((call) => {
    if (call.url === '/api/v1/auth/login') return Promise.resolve(loginResponse())
    if (call.url === '/api/v1/me') return Promise.resolve(jsonResponse(200, ADMIN_IDENTITY))
    if (call.url === '/api/v1/jobs/job-a') {
      return Promise.resolve(jsonResponse(401, { detail: 'business session is invalid or expired' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  assert.deepEqual(await authApi.login('synthetic-user', 'synthetic-password'), ADMIN_IDENTITY)
  calls.length = 0
  const { identities, expiries } = registerHandlers()

  assert.equal((await captureError(jobsApi.get('job-a'))).status, 401)
  await settle()
  assert.deepEqual(expiries, ['expired'])
  assert.deepEqual(identities, [])
  assert.equal(calls.filter((call) => call.url === '/api/v1/me').length, 0)
})

test('startup /me verification restores the in-memory session marker for later 401 expiry', async () => {
  installFetch((call) => {
    if (call.url === '/api/v1/me') return Promise.resolve(jsonResponse(200, ADMIN_IDENTITY))
    if (call.url === '/api/v1/jobs/job-a') {
      return Promise.resolve(jsonResponse(401, { detail: 'business session is invalid or expired' }))
    }
    throw new Error(`unexpected synthetic request: ${call.url}`)
  })
  const { expiries } = registerHandlers()

  // Mimic a page reload with an existing httpOnly cookie: startup verifies
  // identity before any workspace request is issued.
  assert.deepEqual(await authApi.me(), ADMIN_IDENTITY)
  assert.equal((await captureError(jobsApi.get('job-a'))).status, 401)
  await settle()
  assert.deepEqual(expiries, ['expired'])
})

test('identity revalidation exempts only the auth routes it owns', () => {
  for (const path of ['/me', '/auth/login', '/auth/logout', '/me?x=1']) {
    assert.equal(isIdentityRevalidationExemptPath(path), true, path)
  }
  for (const path of ['/users', '/documents', '/jobs/job-1', '/me/extra', '/auth/sessions']) {
    assert.equal(isIdentityRevalidationExemptPath(path), false, path)
  }
})

test('the workspace refreshes identity and clears old private state for a different account', () => {
  const source = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
  const start = source.indexOf('useEffect(() => registerIdentityRefreshHandler((result) => {')
  assert.ok(start >= 0, 'workspace must register the centralized identity refresh handler')
  const end = source.indexOf('}), [])', start)
  assert.ok(end > start)
  const wiring = source.slice(start, end)
  for (const expected of [
    'if (!isVerifiedSessionIdentity(result)) return',
    'const nextIdentity = normalizeIdentity(result)',
    'if (!nextIdentity) return',
    'resetPrivateWorkspaceState()',
    'setIdentity(nextIdentity)',
  ]) {
    assert.equal(wiring.includes(expected), true, expected)
  }
})
