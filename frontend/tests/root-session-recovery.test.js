import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'
import { authApi } from '../src/api.js'

const SESSION_KEY = 'graphitiBusinessToken'
const OLD_TOKEN = 'synthetic-old-token'
const NEW_TOKEN = 'synthetic-new-token'
const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

let vite
let beginWorkspaceRootLogout

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'root-session-recovery-test-entrypoint',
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
  ;({ beginWorkspaceRootLogout } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function createDeferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

function createMemoryStorage(initialToken) {
  const values = new Map(initialToken === undefined ? [] : [[SESSION_KEY, initialToken]])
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

test('fresh login verifies the raw /me contract before mounting and cleans a malformed token', () => {
  assert.match(
    mainSource,
    /const result = await authApi\.login\(username, password, \{\s*shouldApply: \(\) => sessionEpoch\.current === epoch,\s*\}\)/,
  )
  assert.match(mainSource, /if \(!result\) return/)
  assert.match(mainSource, /if \(!isVerifiedSessionIdentity\(result\)\) \{/)
  const loginBody = mainSource.slice(
    mainSource.indexOf('async function login(event)'),
    mainSource.indexOf('function openUserForm('),
  )
  const malformed = loginBody.slice(
    loginBody.indexOf('if (!isVerifiedSessionIdentity(result)) {'),
    loginBody.indexOf("throw new Error('登录响应缺少有效账户信息')"),
  )
  assert.match(malformed, /sessionStorage\.removeItem\(SESSION_TOKEN_KEY\)/)
  assert.match(malformed, /resetPrivateWorkspaceState\(\)/)
  assert.match(malformed, /setTokenPresent\(false\)/)
  assert.match(malformed, /setLoginOpen\(true\)/)
  assert.doesNotMatch(malformed, /setIdentity\(/)
  assert.doesNotMatch(malformed, /setTokenPresent\(true\)/)
})

test('root logout starts the authenticated revocation before clearing the old token and does not wait for it', async () => {
  const previousFetch = globalThis.fetch
  const previousSessionStorage = globalThis.sessionStorage
  const response = createDeferred()
  const storage = createMemoryStorage(OLD_TOKEN)
  const calls = []
  globalThis.sessionStorage = storage
  globalThis.fetch = (url, options) => {
    calls.push({ url: String(url), options })
    return response.promise
  }
  try {
    const sessionEpoch = { current: 3 }
    const pending = beginWorkspaceRootLogout({ sessionEpoch, storage })

    // The request carries the old bearer token, and the client is already
    // logged out locally even though the server response is still stalled.
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, '/api/v1/auth/logout')
    assert.equal(calls[0].options.method, 'POST')
    assert.equal(calls[0].options.headers.Authorization, `Bearer ${OLD_TOKEN}`)
    assert.equal(storage.getItem(SESSION_KEY), null)
    assert.equal(sessionEpoch.current, 4)

    storage.setItem(SESSION_KEY, NEW_TOKEN)
    response.resolve({ ok: true, status: 204, json: async () => null })
    await pending
    assert.equal(storage.getItem(SESSION_KEY), NEW_TOKEN)
  } finally {
    globalThis.fetch = previousFetch
    globalThis.sessionStorage = previousSessionStorage
  }
})

test('root logout swallows a failed revocation so recovery still reaches login', async () => {
  const previousFetch = globalThis.fetch
  const previousSessionStorage = globalThis.sessionStorage
  const response = createDeferred()
  const storage = createMemoryStorage(OLD_TOKEN)
  globalThis.sessionStorage = storage
  globalThis.fetch = () => response.promise
  try {
    const pending = beginWorkspaceRootLogout({ sessionEpoch: { current: 0 }, storage })
    assert.equal(storage.getItem(SESSION_KEY), null)
    response.reject(new Error('synthetic logout failure'))
    assert.equal(await pending, null)
  } finally {
    globalThis.fetch = previousFetch
    globalThis.sessionStorage = previousSessionStorage
  }
})

test('a login that settles after its shell was invalidated is discarded with its issued token', async () => {
  const previousFetch = globalThis.fetch
  const previousSessionStorage = globalThis.sessionStorage
  const storage = createMemoryStorage()
  globalThis.sessionStorage = storage
  let loginSettled = false
  globalThis.fetch = async (url) => {
    if (url === '/api/v1/auth/login') {
      return {
        ok: true,
        status: 200,
        headers: { get: () => null },
        async json() {
          return { access_token: 'synthetic-issued-token' }
        },
      }
    }
    if (url === '/api/v1/me') {
      loginSettled = true
      return {
        ok: true,
        status: 200,
        headers: { get: () => null },
        async json() {
          return { subject: 'synthetic-user', roles: ['read_only'] }
        },
      }
    }
    throw new Error(`unexpected URL ${url}`)
  }
  try {
    const result = await authApi.login('synthetic-user', 'synthetic-password', {
      shouldApply: () => false,
    })
    assert.equal(result, null)
    assert.equal(loginSettled, true)
    assert.equal(storage.getItem(SESSION_KEY), null)
  } finally {
    globalThis.fetch = previousFetch
    globalThis.sessionStorage = previousSessionStorage
  }
})
