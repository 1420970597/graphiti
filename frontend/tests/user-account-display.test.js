import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  GLOBAL_SCOPE_LABEL,
  USER_ID_PREVIEW_LENGTH,
  compactUserId,
  describeUserScope,
} from '../src/user-account-display.js'

const USER_ID = '2f1c9a7e-8b3d-4c5a-9e6f-0123456789ab'

let vite
let SystemUserRow

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'user-account-display-test-entrypoint',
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
  ;({ SystemUserRow } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

function renderRow(user) {
  return renderToStaticMarkup(React.createElement(
    'table',
    null,
    React.createElement(
      'tbody',
      null,
      React.createElement(SystemUserRow, {
        user: { mutationSafe: true, is_active: true, ...user },
        identity: { subject: 'system-admin' },
        userSaving: false,
        onEdit: () => {},
        onToggleActive: () => {},
      }),
    ),
  ))
}

function cells(markup) {
  return [...markup.matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)].map((match) => match[1])
}

function visibleText(markup) {
  return markup
    .replace(/<[^>]+>/g, ' ')
    .replace(/&nbsp;/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&#x27;/g, "'")
    .replace(/\s+/g, ' ')
    .trim()
}

test('empty scopes mean global only for system administrators', () => {
  assert.equal(GLOBAL_SCOPE_LABEL, '全部范围（系统管理员）')
  for (const scopes of [null, undefined, [], ['', '  ']]) {
    assert.equal(describeUserScope(scopes, ['system_admin']), GLOBAL_SCOPE_LABEL)
  }
  for (const roles of [
    ['data_admin'],
    ['read_only'],
    ['reviewer', 'data_preparer'],
    [],
    null,
    undefined,
  ]) {
    assert.equal(describeUserScope([], roles), '未分配')
    assert.equal(describeUserScope(null, roles), '未分配')
  }
})

test('assigned scopes stay explicit for every role', () => {
  assert.equal(describeUserScope(['corpus-a', 'corpus-b'], ['system_admin']), 'corpus-a · corpus-b')
  assert.equal(describeUserScope([' corpus-a ', ''], ['read_only']), 'corpus-a')
})

test('user IDs are compacted while the full value remains reconstructable', () => {
  assert.equal(USER_ID_PREVIEW_LENGTH, 8)
  assert.equal(compactUserId(USER_ID), '2f1c9a7e…')
  assert.equal(compactUserId(`  ${USER_ID}  `), '2f1c9a7e…')
  assert.ok(USER_ID.startsWith(compactUserId(USER_ID).slice(0, -1)))
  assert.equal(compactUserId('short-id'), 'short-id')
  assert.equal(compactUserId(''), '')
  assert.equal(compactUserId(null), '')
  assert.equal(compactUserId(undefined), '')
})

test('system administrator row explains empty scope assignments as global', () => {
  const html = renderRow({
    username: 'ops-admin',
    user_id: USER_ID,
    roles: ['system_admin'],
    corpus_ids: null,
    graph_scopes: [],
  })
  const rowCells = cells(html)
  assert.equal(visibleText(rowCells[2]), GLOBAL_SCOPE_LABEL)
  assert.equal(visibleText(rowCells[3]), GLOBAL_SCOPE_LABEL)
})

test('other roles keep empty scope assignments as unassigned', () => {
  for (const roles of [['read_only'], ['data_admin'], ['reviewer'], []]) {
    const html = renderRow({
      username: 'scoped-user',
      user_id: USER_ID,
      roles,
      corpus_ids: null,
      graph_scopes: [],
    })
    const rowCells = cells(html)
    assert.equal(visibleText(rowCells[2]), '未分配', roles.join(','))
    assert.equal(visibleText(rowCells[3]), '未分配', roles.join(','))
  }
})

test('account cell de-emphasizes the user ID and keeps the full value available', () => {
  const html = renderRow({
    username: 'ops-admin',
    user_id: USER_ID,
    roles: ['system_admin'],
    corpus_ids: null,
    graph_scopes: null,
  })
  const account = cells(html)[0]
  const text = visibleText(account)
  assert.match(text, /ops-admin/)
  assert.match(text, /2f1c9a7e…/)
  assert.doesNotMatch(text, new RegExp(USER_ID))
  assert.match(account, new RegExp(`title="${USER_ID}"`))
  assert.match(account, /class="secondary-text user-id-line"/)
  assert.match(account, /class="user-id-compact"/)
})
