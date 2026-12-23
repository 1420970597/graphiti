import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'

let vite
let resolveAuthView
let workspaceRouteFromHash

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'auth-gate-test-entrypoint',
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
  ;({
    resolveAuthView,
    workspaceRouteFromHash,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function sourceBetween(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  const end = mainSource.indexOf(endMarker, start + startMarker.length)
  assert.ok(start >= 0, `missing start marker: ${startMarker}`)
  assert.ok(end > start, `missing end marker: ${endMarker}`)
  return mainSource.slice(start, end)
}

test('auth view keeps the workspace hidden until session identity is confirmed', () => {
  assert.equal(typeof resolveAuthView, 'function')
  assert.equal(resolveAuthView({
    authChecking: true,
    tokenPresent: false,
    identity: null,
  }), 'loading')
  assert.equal(resolveAuthView({
    authChecking: false,
    tokenPresent: true,
    identity: null,
  }), 'loading')
  assert.equal(resolveAuthView({
    authChecking: false,
    tokenPresent: false,
    identity: null,
  }), 'login')
  assert.equal(resolveAuthView({
    authChecking: false,
    tokenPresent: false,
    identity: null,
  }), 'login')
  assert.equal(resolveAuthView({
    authChecking: false,
    tokenPresent: true,
    identity: { subject: 'synthetic-user' },
  }), 'workspace')
  assert.equal(resolveAuthView({}), 'login')
})

test('workspace routes restore deep links and existing hashes only after login', () => {
  assert.equal(typeof workspaceRouteFromHash, 'function')
  assert.equal(workspaceRouteFromHash('#documents'), 'documents')
  assert.equal(workspaceRouteFromHash('#settings'), 'settings')
  assert.equal(workspaceRouteFromHash('review'), 'review')
  assert.equal(workspaceRouteFromHash(''), 'overview')
  assert.equal(workspaceRouteFromHash('#synthetic-unknown'), 'overview')

  assert.match(
    mainSource,
    /const \[page, setPage\] = useState\(\(\) => workspaceRouteFromHash\(window\.location\.hash\)\)/,
  )
  const hashEffect = sourceBetween(
    "if (authView !== 'workspace') return undefined\n    const handleHash",
    '}, [authView])',
  )
  const gateAt = hashEffect.indexOf("if (authView !== 'workspace') return undefined")
  const listenAt = hashEffect.indexOf("window.addEventListener('hashchange', handleHash)")
  const replaceAt = hashEffect.indexOf("window.history.replaceState(null, '', `#${initialRoute}`)")
  assert.ok(gateAt >= 0 && gateAt < listenAt && listenAt < replaceAt)
  assert.match(hashEffect, /const initialRoute = workspaceRouteFromHash\(window\.location\.hash\)/)
})

test('unauthenticated users see only the auth loading or login experience', () => {
  const gateStart = mainSource.indexOf("if (authView !== 'workspace') {")
  const shellStart = mainSource.indexOf('<div className="app-shell">', gateStart)
  assert.ok(gateStart >= 0 && shellStart > gateStart)
  const gate = mainSource.slice(gateStart, shellStart)
  const shell = sourceBetween('<div className="app-shell">', 'function Field(')

  assert.match(gate, /className="auth-gate"/)
  assert.match(gate, /role="status"/)
  assert.match(gate, /正在验证登录状态/)
  assert.match(gate, /\{loginOpen && <Modal title="登录"/)
  assert.match(gate, /<form className="form-grid" onSubmit=\{login\}>/)
  assert.match(
    gate,
    /<Callout variant="danger" title="登录失败" description=\{loginError\} \/>/,
  )
  assert.match(gate, /<Button variant="primary" type="submit" disabled=\{loginSaving\}>/)
  assert.doesNotMatch(gate, /app-shell|primary-nav|sidebar|page-content|WorkspacePageContent/)

  assert.equal((mainSource.match(/<Modal title="登录"/g) ?? []).length, 1)
  assert.doesNotMatch(shell, /\{loginOpen && <Modal title="登录"/)
})

test('saved-token verification covers loading, failure, and logout reset with epoch guards', () => {
  assert.match(
    mainSource,
    /const \[tokenPresent, setTokenPresent\] = useState\(false\)/,
  )
  assert.match(
    mainSource,
    /const \[authChecking, setAuthChecking\] = useState\(\(\) => Boolean\(sessionStorage\.getItem\(SESSION_TOKEN_KEY\)\)\)/,
  )
  const authEffect = sourceBetween(
    'const savedToken = sessionStorage.getItem(SESSION_TOKEN_KEY)',
    '}, [])',
  )
  assert.ok((authEffect.match(/if \(!active \|\| sessionEpoch\.current !== epoch\) return/g) ?? []).length >= 2)
  assert.match(authEffect, /setIdentity\(normalizeIdentity\(result\)\)/)
  assert.match(authEffect, /setTokenPresent\(true\)/)
  assert.match(authEffect, /setAuthChecking\(false\)/)
  assert.match(authEffect, /clearSessionBrowserData\(undefined, sessionStorage\)/)
  assert.match(authEffect, /resetPrivateWorkspaceState\(\)/)
  assert.match(authEffect, /setTokenPresent\(false\)/)
  assert.match(authEffect, /setLoginOpen\(true\)/)
  assert.match(authEffect, /setLoginError\('登录状态已失效，请重新登录'\)/)

  const logout = sourceBetween('  function logout() {', '\n  }\n')
  assert.match(logout, /clearSessionBrowserData\(undefined, sessionStorage\)/)
  assert.match(logout, /resetPrivateWorkspaceState\(\)/)
  assert.match(logout, /setTokenPresent\(false\)/)
  assert.match(logout, /setAuthChecking\(false\)/)
  assert.match(logout, /setLoginOpen\(true\)/)
  assert.match(logout, /setLoginError\(''\)/)
})

test('login focuses the username field and keeps the auth gate responsive on narrow screens', () => {
  assert.match(mainSource, /const loginUsernameInput = useRef\(null\)/)
  assert.match(mainSource, /loginUsernameInput\.current\?\.focus\(\)/)
  assert.match(
    mainSource,
    /<Input ref=\{loginUsernameInput\} name="username" autoComplete="username" autoFocus required maxLength=\{nativeMaxLength\(USERNAME_MAX_LENGTH\)\} \/>/,
  )
  assert.match(mainSource, /if \(authView !== 'login' \|\| !loginOpen\) return/)
  assert.match(stylesSource, /\.auth-gate\s*\{[^}]*min-height:\s*100vh;[^}]*min-height:\s*100dvh;/s)
  assert.match(stylesSource, /\.auth-loading\s*\{[^}]*text-align:\s*center;/s)
  const mobileStart = stylesSource.indexOf('@media (max-width: 760px)')
  const mobileEnd = stylesSource.indexOf('@media (max-width: 430px)', mobileStart)
  assert.ok(mobileStart >= 0 && mobileEnd > mobileStart)
  assert.match(stylesSource.slice(mobileStart, mobileEnd), /\.auth-gate\s*\{\s*padding:\s*14px;\s*\}/)
})
