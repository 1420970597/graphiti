import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let AccountIdentityScopes
let UserAccountIdentity
let copyAccountId
let describeScopeAssignment
let shortenAccountId

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const fullUserId = '12345678-1234-4abc-9def-1234567890ab'

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'user-scope-display-test-entrypoint',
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
  ;({ AccountIdentityScopes, UserAccountIdentity } = await vite.ssrLoadModule('/src/UserScopeDisplay.jsx'))
  ;({ copyAccountId, describeScopeAssignment, shortenAccountId } = await vite.ssrLoadModule('/src/user-scope-display.js'))
})

after(async () => {
  await vite?.close()
})

test('scope labels follow role semantics without rewriting assignments', () => {
  assert.equal(
    describeScopeAssignment(['system_admin'], null),
    '全部范围（系统管理员）',
  )
  assert.equal(
    describeScopeAssignment(['system_admin'], ['corpus-explicit']),
    '全部范围（系统管理员）',
  )
  assert.equal(
    describeScopeAssignment(['data_admin'], []),
    '全部范围（数据管理员）',
  )
  assert.equal(
    describeScopeAssignment(['data_admin', 'system_admin'], null),
    '全部范围（系统管理员）',
  )
  assert.equal(
    describeScopeAssignment(['data_preparer'], ['corpus-a', 'corpus-b']),
    'corpus-a · corpus-b',
  )
  assert.equal(describeScopeAssignment(['read_only'], null), '未分配')
  assert.equal(describeScopeAssignment(['read_only'], []), '未分配')
  assert.equal(describeScopeAssignment(['read_only'], ['', '   ', null]), '未分配')
  assert.equal(describeScopeAssignment(['read_only'], 'corpus-a'), '未分配')
  assert.equal(describeScopeAssignment('system_admin', null), '未分配')
  assert.equal(describeScopeAssignment(['reviewer'], ['graph-a']), 'graph-a')
})

test('account page scopes show the full-range administrator label', () => {
  const adminMarkup = renderToStaticMarkup(React.createElement(
    'dl',
    null,
    React.createElement(AccountIdentityScopes, {
      identity: { roles: ['system_admin'], corpus_ids: null, graph_scopes: null },
    }),
  ))
  assert.equal((adminMarkup.match(/全部范围（系统管理员）/g) ?? []).length, 2)
  assert.doesNotMatch(adminMarkup, /未分配/)

  const preparerMarkup = renderToStaticMarkup(React.createElement(
    'dl',
    null,
    React.createElement(AccountIdentityScopes, {
      identity: {
        roles: ['data_preparer'],
        corpus_ids: ['corpus-a', 'corpus-b'],
        graph_scopes: ['graph-a'],
      },
    }),
  ))
  assert.match(preparerMarkup, /corpus-a · corpus-b/)
  assert.match(preparerMarkup, /graph-a/)
  assert.doesNotMatch(preparerMarkup, /全部范围/)
})

test('user list keeps the username primary and shortens the account UUID', () => {
  const markup = renderToStaticMarkup(React.createElement(UserAccountIdentity, {
    user: { username: 'alice', user_id: fullUserId, roles: ['read_only'] },
  }))
  const usernameAt = markup.indexOf('<strong>alice</strong>')
  const codeAt = markup.indexOf('<code')
  assert.ok(usernameAt >= 0 && codeAt > usernameAt)
  assert.equal(shortenAccountId(fullUserId), '12345678…90ab')
  const codeText = markup.slice(codeAt).match(/<code[^>]*>([\s\S]*?)<\/code>/)?.[1]
  assert.equal(codeText, '12345678…90ab')
  assert.match(markup, new RegExp(`title="${fullUserId}"`))
  assert.match(markup, /aria-label="复制 alice 的完整账户 ID"/)
  assert.match(markup, /复制完整账户 ID/)
})

test('user list renders a safe fallback when the account has no ID', () => {
  const markup = renderToStaticMarkup(React.createElement(UserAccountIdentity, {
    user: { username: 'bob' },
  }))
  assert.match(markup, /<strong>bob<\/strong>/)
  assert.match(markup, /未提供账户 ID/)
  assert.doesNotMatch(markup, /复制/)
})

test('account IDs copy in full and reject empty or unavailable clipboards', async () => {
  const writes = []
  await copyAccountId(fullUserId, { writeText: async (value) => { writes.push(value) } })
  assert.deepEqual(writes, [fullUserId])
  await assert.rejects(copyAccountId('', { writeText: async () => {} }), /缺少可复制的账户 ID/)
  await assert.rejects(copyAccountId(fullUserId, null), /不支持剪贴板写入/)
  await assert.rejects(copyAccountId(fullUserId, {}), /不支持剪贴板写入/)
})

test('account and settings surfaces use the shared scope display helpers', () => {
  const accountStart = mainSource.indexOf('  function renderAccount()')
  const settingsStart = mainSource.indexOf('  function renderSettings()')
  const helpStart = mainSource.indexOf('  function renderHelp()')
  assert.ok(accountStart >= 0 && settingsStart > accountStart && helpStart > settingsStart)
  const accountView = mainSource.slice(accountStart, settingsStart)
  const settingsView = mainSource.slice(settingsStart, helpStart)

  assert.match(accountView, /<AccountIdentityScopes identity=\{identity\} \/>/)
  assert.match(settingsView, /<UserAccountIdentity user=\{user\} \/>/)
  assert.match(settingsView, /describeScopeAssignment\(user\.roles, user\.corpus_ids\)/)
  assert.match(settingsView, /describeScopeAssignment\(user\.roles, user\.graph_scopes\)/)
})
