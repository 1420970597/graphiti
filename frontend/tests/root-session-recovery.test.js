import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'
import { authApi } from '../src/api.js'

const SESSION_KEY = 'graphitiBusinessToken'
const OLD_TOKEN = 'synthetic-old-token'
const NEW_TOKEN = 'synthetic-new-token'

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

const verifiedIdentity = {
  subject: 'synthetic-user',
  user_id: 'synthetic-user-id',
  roles: ['read_only'],
  corpus_ids: [],
  graph_scopes: null,
}

function jsonResponse(value) {
  return { ok: true, status: 200, json: async () => value }
}

test('a late credential response leaves a newer session intact without requesting identity', async (t) => {
  const previousSessionStorage = globalThis.sessionStorage
  t.after(() => { globalThis.sessionStorage = previousSessionStorage })
  const storage = createMemoryStorage()
  const credentials = createDeferred()
  const fetch = t.mock.method(globalThis, 'fetch', (url) => (
    url === '/api/v1/auth/login' ? credentials.promise : Promise.resolve(jsonResponse(verifiedIdentity))
  ))
  globalThis.sessionStorage = storage
  let current = true
  const pending = authApi.login('old-user', 'synthetic-password', { shouldApply: () => current })
  current = false
  storage.setItem(SESSION_KEY, NEW_TOKEN)
  credentials.resolve(jsonResponse({ access_token: OLD_TOKEN }))

  assert.equal(await pending, null)
  assert.equal(storage.getItem(SESSION_KEY), NEW_TOKEN)
  assert.deepEqual(fetch.mock.calls.map(({ arguments: args }) => args[0]), ['/api/v1/auth/login'])
})

for (const rejectIdentity of [false, true]) {
  test(`a late identity ${rejectIdentity ? 'failure' : 'success'} leaves the newer session intact`, async () => {
    const previousFetch = globalThis.fetch
    const previousSessionStorage = globalThis.sessionStorage
    const storage = createMemoryStorage()
    const identityRequested = createDeferred()
    const identityResponse = createDeferred()
    let current = true
    globalThis.sessionStorage = storage
    globalThis.fetch = (url, options) => {
      if (url === '/api/v1/auth/login') return Promise.resolve(jsonResponse({ access_token: OLD_TOKEN }))
      identityRequested.resolve(options.headers.Authorization)
      return identityResponse.promise
    }
    try {
      const pending = authApi.login('old-user', 'synthetic-password', { shouldApply: () => current })
      assert.equal(await identityRequested.promise, `Bearer ${OLD_TOKEN}`)
      current = false
      storage.setItem(SESSION_KEY, NEW_TOKEN)
      if (rejectIdentity) identityResponse.reject(new Error('synthetic identity failure'))
      else identityResponse.resolve(jsonResponse(verifiedIdentity))

      assert.equal(await pending, null)
      assert.equal(storage.getItem(SESSION_KEY), NEW_TOKEN)
    } finally {
      globalThis.fetch = previousFetch
      globalThis.sessionStorage = previousSessionStorage
    }
  })
}

test('a current login publishes a token only after a complete identity is verified', async () => {
  const previousFetch = globalThis.fetch
  const previousSessionStorage = globalThis.sessionStorage
  const storage = createMemoryStorage()
  globalThis.sessionStorage = storage
  try {
    for (const value of [null, false, { subject: 'partial' }, verifiedIdentity]) {
      let tokenDuringIdentity
      globalThis.fetch = async (url) => {
        if (url === '/api/v1/auth/login') return jsonResponse({ access_token: OLD_TOKEN })
        tokenDuringIdentity = storage.getItem(SESSION_KEY)
        return jsonResponse(value)
      }
      const pending = authApi.login('synthetic-user', 'synthetic-password')
      if (value === verifiedIdentity) {
        assert.deepEqual(await pending, verifiedIdentity)
        assert.equal(storage.getItem(SESSION_KEY), OLD_TOKEN)
      } else {
        await assert.rejects(pending, /登录响应缺少有效账户信息/)
        assert.equal(storage.getItem(SESSION_KEY), null)
      }
      assert.equal(tokenDuringIdentity, null)
    }
  } finally {
    globalThis.fetch = previousFetch
    globalThis.sessionStorage = previousSessionStorage
  }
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
