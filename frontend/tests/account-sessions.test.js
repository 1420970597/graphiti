import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'

import { normalizeSessionList } from '../src/api-data.js'

let vite
let getVisibleNavigation
let shouldLoadAccountSessions

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'account-sessions-test-entrypoint',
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
    getVisibleNavigation,
    shouldLoadAccountSessions,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

test('account navigation is available to every role without opening settings', () => {
  for (const roles of [undefined, [], ['read_only'], ['reviewer'], ['data_preparer']]) {
    const ids = getVisibleNavigation(roles).map((item) => item.id)
    assert.ok(ids.includes('account'), JSON.stringify(roles))
    assert.ok(!ids.includes('settings'), JSON.stringify(roles))
  }
  const adminIds = getVisibleNavigation(['system_admin']).map((item) => item.id)
  assert.ok(adminIds.includes('account'))
  assert.ok(adminIds.includes('settings'))
})

test('account session loading only runs for the account page of an authenticated session', () => {
  assert.equal(shouldLoadAccountSessions({ page: 'account', tokenPresent: true }), true)
  assert.equal(shouldLoadAccountSessions({ page: 'account', tokenPresent: false }), false)
  assert.equal(shouldLoadAccountSessions({ page: 'settings', tokenPresent: true }), false)
  assert.equal(shouldLoadAccountSessions({ page: 'overview', tokenPresent: true }), false)
})

test('session descriptors keep only display fields and drop malformed rows', () => {
  const normalized = normalizeSessionList({
    sessions: [
      {
        session_id: 'session-a',
        created_at: '2026-01-01T00:00:00+00:00',
        expires_at: '2026-01-02T00:00:00+00:00',
        current: true,
        token_hash: 'must-not-be-used',
      },
      { session_id: '', current: true },
      { session_id: 'session-b', current: 'true' },
      'not-a-record',
    ],
  })

  assert.deepEqual(normalized, [
    {
      session_id: 'session-a',
      created_at: '2026-01-01T00:00:00+00:00',
      expires_at: '2026-01-02T00:00:00+00:00',
      current: true,
    },
    {
      session_id: 'session-b',
      created_at: '',
      expires_at: '',
      current: false,
    },
  ])
  assert.deepEqual(normalizeSessionList(null), [])
  assert.deepEqual(normalizeSessionList({ sessions: 'nope' }), [])
})

test('account page renders self-service controls without the settings access gate', () => {
  const start = mainSource.indexOf('  function renderAccount()')
  const end = mainSource.indexOf('  function renderSettings()', start)
  assert.ok(start >= 0 && end > start)
  const accountView = mainSource.slice(start, end)

  assert.doesNotMatch(accountView, /settingsAccess/)
  assert.match(accountView, /修改密码/)
  assert.match(accountView, /当前密码/)
  assert.match(accountView, /确认新密码/)
  assert.match(accountView, /撤销其他会话/)
  assert.match(accountView, /当前会话/)
  assert.match(accountView, /退出此会话/)
  assert.match(mainSource, /account: renderAccount,/)
})
