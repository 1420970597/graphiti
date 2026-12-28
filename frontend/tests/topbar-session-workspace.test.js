import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let TopbarSessionAction
let WorkspaceIdentityMark

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'topbar-session-workspace-test-entrypoint',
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
    TopbarSessionAction,
    WorkspaceIdentityMark,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const stylesSource = readFileSync(new URL('../src/styles.css', import.meta.url), 'utf8')

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

test('topbar session action shows visible text on a native keyboard-accessible OpenUI button', () => {
  const logoutMarkup = renderToStaticMarkup(React.createElement(TopbarSessionAction, {
    tokenPresent: true,
    onLogout: () => {},
    onLogin: () => {},
  }))
  assert.match(logoutMarkup, /^<button\b/)
  assert.match(logoutMarkup, /\btype="button"/)
  assert.match(logoutMarkup, /class="[^"]*openui-button-base[^"]*openui-button-base-tertiary[^"]*openui-button-base-small[^"]*topbar-session-action[^"]*"/)
  assert.match(logoutMarkup, /\baria-label="退出登录"/)
  assert.match(logoutMarkup, /\btitle="退出登录"/)
  assert.match(logoutMarkup, /<svg\b/)
  assert.equal(visibleText(logoutMarkup), '退出登录')
  assert.doesNotMatch(logoutMarkup, /openui-icon-button/)

  const loginMarkup = renderToStaticMarkup(React.createElement(TopbarSessionAction, {
    tokenPresent: false,
    onLogout: () => {},
    onLogin: () => {},
  }))
  assert.match(loginMarkup, /^<button\b/)
  assert.match(loginMarkup, /\btype="button"/)
  assert.match(loginMarkup, /\baria-label="登录"/)
  assert.match(loginMarkup, /\btitle="登录"/)
  assert.equal(visibleText(loginMarkup), '登录')

  let logoutCalls = 0
  let loginCalls = 0
  const loggedInAction = TopbarSessionAction({
    tokenPresent: true,
    onLogout: () => { logoutCalls += 1 },
    onLogin: () => { loginCalls += 1 },
  })
  loggedInAction.props.onClick()
  assert.equal(logoutCalls, 1)
  assert.equal(loginCalls, 0)

  const loggedOutAction = TopbarSessionAction({
    tokenPresent: false,
    onLogout: () => { logoutCalls += 1 },
    onLogin: () => { loginCalls += 1 },
  })
  loggedOutAction.props.onClick()
  assert.equal(logoutCalls, 1)
  assert.equal(loginCalls, 1)
})

test('single workspace identity drops the fake dropdown affordance and keeps working navigation', () => {
  const markup = renderToStaticMarkup(React.createElement(WorkspaceIdentityMark))
  assert.equal(
    markup,
    '<div class="workspace-mark"><span>研</span><div><strong>业务工作区</strong><small>Graphiti Studio</small></div></div>',
  )
  assert.doesNotMatch(markup, /<svg|<button|aria-haspopup/i)
  assert.doesNotMatch(mainSource, /ChevronDown/)
  assert.doesNotMatch(stylesSource, /\.workspace-mark\s*>\s*svg/)

  const shellStart = mainSource.indexOf('<div className="app-shell">')
  const shellEnd = mainSource.indexOf('function Field(', shellStart)
  assert.ok(shellStart >= 0 && shellEnd > shellStart)
  const shell = mainSource.slice(shellStart, shellEnd)

  assert.match(shell, /<WorkspaceIdentityMark \/>/)
  assert.match(shell, /<nav className="primary-nav" aria-label="主导航">\{visibleNavigation\.map\(/)
  assert.match(shell, /<a className="brand" href="#overview"/)
  assert.match(shell, /<a href="#help"/)
  assert.match(
    shell,
    /<TopbarSessionAction tokenPresent=\{tokenPresent\} onLogout=\{logout\} onLogin=\{\(\) => setLoginOpen\(true\)\} \/>/,
  )
  assert.doesNotMatch(shell, /IconButton[^\n]*LogOut/)
})

test('logout keeps clearing the current session and mobile topbar rules remain intact', () => {
  const logoutStart = mainSource.indexOf('  function logout() {')
  const logoutEnd = mainSource.indexOf('\n  }\n', logoutStart)
  assert.ok(logoutStart >= 0 && logoutEnd > logoutStart)
  const logoutBody = mainSource.slice(logoutStart, logoutEnd)
  assert.match(logoutBody, /authApi\.logout\(\)\.catch\(\(\) => \{\}\)/)
  assert.match(logoutBody, /clearSessionBrowserData\(undefined, sessionStorage\)/)
  assert.match(logoutBody, /resetPrivateWorkspaceState\(\)/)
  assert.match(logoutBody, /setTokenPresent\(false\)/)
  assert.match(logoutBody, /setLoginOpen\(true\)/)
  assert.match(logoutBody, /setLoginError\(''\)/)

  assert.match(stylesSource, /\.topbar-actions\s*\{[^}]*flex:\s*0 0 auto;/s)
  assert.match(stylesSource, /\.topbar-session-action\s*\{[^}]*white-space:\s*nowrap;/s)
  assert.match(
    stylesSource,
    /\.topbar-session-action:focus-visible\s*\{[^}]*outline:\s*2px solid var\(--teal\);/s,
  )

  const mobileStart = stylesSource.indexOf('@media (max-width: 760px)')
  const mobileEnd = stylesSource.indexOf('@media (max-width: 430px)', mobileStart)
  assert.ok(mobileStart >= 0 && mobileEnd > mobileStart)
  const mobile = stylesSource.slice(mobileStart, mobileEnd)
  assert.match(mobile, /\.topbar\s*\{[^}]*height:\s*44px;/s)
  assert.match(mobile, /\.topbar-date\s*\{\s*display:\s*none;\s*\}/)
  assert.match(mobile, /\.topbar-actions\s*\{\s*gap:\s*7px;\s*\}/)
})
