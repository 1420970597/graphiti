import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'
import { authApi } from '../src/api.js'
import {
  formatSessionVerificationFailure,
  isSessionCredentialRejection,
} from '../src/user-facing-errors.js'

const SESSION_KEY = 'graphitiBusinessToken'
const SAVED_TOKEN = 'synthetic-saved-token'
const RAW_SERVER_MARKER = 'RAW_SERVER_VERIFICATION_MARKER'
const RAW_NETWORK_MARKER = 'RAW_NETWORK_VERIFICATION_MARKER'

let vite
let isVerifiedSessionIdentity
let resolveAuthView

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'saved-token-verification-test-entrypoint',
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
  ;({ isVerifiedSessionIdentity, resolveAuthView } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function createMemoryStorage() {
  const values = new Map()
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

function jsonResponse(status, body) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: () => null },
    async json() {
      return body
    },
  }
}

async function withSyntheticMeTransport(handler, run) {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const sessionStorage = createMemoryStorage()
  sessionStorage.setItem(SESSION_KEY, SAVED_TOKEN)
  const calls = []
  globalThis.sessionStorage = sessionStorage
  globalThis.fetch = async (url, options) => {
    const call = { url: String(url), options }
    calls.push(call)
    return handler(call)
  }
  try {
    await run({ calls, sessionStorage })
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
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

function sourceBetween(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

function assertSafeChinese(message, forbidden = []) {
  assert.equal(typeof message, 'string')
  assert.match(message, /[\u4e00-\u9fff]/)
  assert.match(message, /重试|重新登录/)
  for (const marker of forbidden) {
    assert.equal(message.includes(marker), false, `unexpected raw text: ${marker}`)
  }
}

test('saved-token verification clears credentials only for explicit 401 and 403', async () => {
  assert.equal(typeof isSessionCredentialRejection, 'function')
  assert.equal(typeof formatSessionVerificationFailure, 'function')

  await withSyntheticMeTransport(
    () => jsonResponse(401, { detail: RAW_SERVER_MARKER }),
    async ({ calls, sessionStorage }) => {
      const error = await captureError(authApi.me())
      assert.equal(error.status, 401)
      assert.equal(isSessionCredentialRejection(error), true)
      assert.equal(calls[0].url, '/api/v1/me')
      assert.equal(calls[0].options.headers.Authorization, `Bearer ${SAVED_TOKEN}`)
      assert.equal(sessionStorage.getItem(SESSION_KEY), SAVED_TOKEN)
    },
  )

  await withSyntheticMeTransport(
    () => jsonResponse(403, { detail: RAW_SERVER_MARKER }),
    async () => {
      const error = await captureError(authApi.me())
      assert.equal(error.status, 403)
      assert.equal(isSessionCredentialRejection(error), true)
    },
  )

  for (const status of [400, 404, 429, 500, 502, 503]) {
    await withSyntheticMeTransport(
      () => jsonResponse(status, { detail: RAW_SERVER_MARKER }),
      async ({ sessionStorage }) => {
        const error = await captureError(authApi.me())
        assert.equal(error.status, status)
        assert.equal(isSessionCredentialRejection(error), false, `status ${status} must remain retryable`)
        const message = formatSessionVerificationFailure(error)
        assertSafeChinese(message, [RAW_SERVER_MARKER])
        assert.match(message, /重新登录/)
        assert.equal(sessionStorage.getItem(SESSION_KEY), SAVED_TOKEN)
      },
    )
  }
})

test('saved-token verification keeps credentials and localizes transport failures', async () => {
  await withSyntheticMeTransport(
    () => Promise.reject(new TypeError(`Failed to fetch: ${RAW_NETWORK_MARKER}`)),
    async ({ sessionStorage }) => {
      const error = await captureError(authApi.me())
      assert.equal(isSessionCredentialRejection(error), false)
      const message = formatSessionVerificationFailure(error)
      assertSafeChinese(message, [RAW_NETWORK_MARKER])
      assert.match(message, /网络/)
      assert.match(message, /重新登录/)
      assert.equal(sessionStorage.getItem(SESSION_KEY), SAVED_TOKEN)
    },
  )

  await withSyntheticMeTransport(
    () => ({
      ok: true,
      status: 200,
      headers: { get: () => null },
      async json() {
        throw new SyntaxError(`Unexpected token: ${RAW_SERVER_MARKER}`)
      },
    }),
    async () => {
      const error = await captureError(authApi.me())
      assert.equal(isSessionCredentialRejection(error), false)
      assertSafeChinese(formatSessionVerificationFailure(error), [RAW_SERVER_MARKER])
    },
  )

  await withSyntheticMeTransport(
    () => jsonResponse(502, { detail: RAW_SERVER_MARKER }),
    async () => {
      const error = await captureError(authApi.me())
      const message = formatSessionVerificationFailure(error)
      assertSafeChinese(message, [RAW_SERVER_MARKER])
      assert.match(message, /暂时不可用|稍后重试/)
    },
  )
})

test('auth view exposes a retryable verification failure without mounting the workspace', () => {
  assert.equal(typeof resolveAuthView, 'function')
  assert.equal(resolveAuthView({
    authChecking: false,
    tokenPresent: false,
    identity: null,
    verificationError: '暂时无法验证登录状态，请稍后重试。',
  }), 'verification-error')
  assert.equal(resolveAuthView({
    authChecking: true,
    tokenPresent: false,
    identity: null,
    verificationError: '暂时无法验证登录状态，请稍后重试。',
  }), 'loading')
  assert.equal(resolveAuthView({
    authChecking: false,
    tokenPresent: false,
    identity: null,
    verificationError: '',
  }), 'login')
  assert.equal(resolveAuthView({
    authChecking: false,
    tokenPresent: true,
    identity: { subject: 'synthetic-user' },
    verificationError: 'stale error must not hide a confirmed workspace',
  }), 'workspace')
})

test('malformed /me success payloads are not accepted as verified identities', () => {
  assert.equal(typeof isVerifiedSessionIdentity, 'function')
  assert.equal(isVerifiedSessionIdentity(null), false)
  assert.equal(isVerifiedSessionIdentity('synthetic-user'), false)
  assert.equal(isVerifiedSessionIdentity([]), false)
  assert.equal(isVerifiedSessionIdentity({}), false)
  assert.equal(isVerifiedSessionIdentity({ subject: '  ' }), false)
  assert.equal(isVerifiedSessionIdentity({ subject: 'synthetic-user' }), true)
  assert.equal(isVerifiedSessionIdentity({ user_id: 'synthetic-user-id' }), true)
})

test('saved-token startup wiring retains token on unverifiable failures and guards stale responses', () => {
  const authEffect = sourceBetween(
    'const savedToken = sessionStorage.getItem(SESSION_TOKEN_KEY)',
    '}, [])',
  )
  assert.match(authEffect, /if \(!active \|\| sessionEpoch\.current !== epoch\) return/)
  assert.ok((authEffect.match(/if \(!active \|\| sessionEpoch\.current !== epoch\) return/g) ?? []).length >= 2)
  assert.match(authEffect, /authVerificationRequest\.current !== requestId/)
  assert.match(authEffect, /sessionStorage\.getItem\(SESSION_TOKEN_KEY\) !== savedToken/)
  assert.match(authEffect, /if \(isSessionCredentialRejection\(error\)\) \{/)
  assert.match(authEffect, /clearSessionBrowserData\(undefined, sessionStorage\)/)
  assert.match(authEffect, /resetPrivateWorkspaceState\(\)/)
  assert.match(authEffect, /setLoginError\('登录状态已失效，请重新登录'\)/)
  assert.match(authEffect, /setAuthVerificationError\(formatSessionVerificationFailure\(error\)\)/)
  assert.match(authEffect, /if \(!isVerifiedSessionIdentity\(result\)\) \{/)
  assert.match(authEffect, /setAuthVerificationError\(formatSessionVerificationFailure\(null\)\)/)
  assert.match(authEffect, /setAuthVerificationError\(''\)/)
  assert.match(authEffect, /setIdentity\(result\)/)
  assert.match(authEffect, /setTokenPresent\(true\)/)
  assert.match(authEffect, /setAuthChecking\(false\)/)

  const credentialFailure = sourceBetween(
    'if (isSessionCredentialRejection(error)) {',
    '} else {',
  )
  assert.match(credentialFailure, /clearSessionBrowserData\(undefined, sessionStorage\)/)
  const unavailableFailure = sourceBetween(
    '} else {\n          setTokenPresent(false)',
    '    retrySessionVerificationRef.current = verify',
  )
  assert.doesNotMatch(unavailableFailure, /clearSessionBrowserData/)
  assert.doesNotMatch(unavailableFailure, /resetPrivateWorkspaceState/)
  assert.match(unavailableFailure, /setAuthVerificationError\(formatSessionVerificationFailure\(error\)\)/)
  assert.match(unavailableFailure, /setTokenPresent\(false\)/)

  assert.match(mainSource, /const \[authVerificationError, setAuthVerificationError\] = useState\(''\)/)
  assert.match(mainSource, /const authVerificationRequest = useRef\(0\)/)
  assert.match(mainSource, /retrySessionVerificationRef\.current = verify/)
  assert.match(mainSource, /retrySessionVerificationRef\.current = \(\) => \{\}/)
  assert.match(mainSource, /focus\(\)/)

  const gate = sourceBetween("if (authView !== 'workspace') {", '<div className="app-shell">')
  assert.match(gate, /authView === 'verification-error'/)
  assert.match(gate, /role="alert"/)
  assert.match(gate, /title="无法验证登录状态"/)
  assert.match(gate, /description=\{authVerificationError\}/)
  assert.match(gate, /ref=\{retrySessionVerificationButton\}/)
  assert.match(gate, /onClick=\{\(\) => retrySessionVerificationRef\.current\(\)\}/)
  assert.match(gate, />重试<\/Button>/)
  assert.match(gate, />重新登录<\/Button>/)
  assert.match(mainSource, /retrySessionVerificationButton\.current\?\.focus\(\)/)
  assert.doesNotMatch(gate, /app-shell|primary-nav|sidebar|page-content/)
})
