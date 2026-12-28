import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let DocumentListRow
let getVisibleNavigation
let getWorkspaceCapabilities
let resolveSettingsAccess
let shouldLoadSettingsUsers

const mainSource = workspaceSource
const baseNavigationIds = [
  'overview',
  'scenarios',
  'documents',
  'generation',
  'review',
  'exports',
  'account',
  'help',
]

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'settings-role-visibility-test-entrypoint',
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
    DocumentListRow,
    getVisibleNavigation,
    getWorkspaceCapabilities,
    resolveSettingsAccess,
    shouldLoadSettingsUsers,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

test('settings navigation is hidden unless the account has system_admin', () => {
  const adminIds = [
    'overview',
    'scenarios',
    'documents',
    'generation',
    'review',
    'exports',
    'account',
    'settings',
    'help',
  ]
  assert.deepEqual(getVisibleNavigation(['system_admin']).map((item) => item.id), adminIds)
  assert.deepEqual(getVisibleNavigation(['read_only', 'system_admin']).map((item) => item.id), adminIds)
  assert.equal(
    getVisibleNavigation(['system_admin']).find((item) => item.id === 'settings')?.label,
    '系统设置',
  )

  for (const roles of [
    undefined,
    null,
    [],
    ['read_only'],
    ['reviewer'],
    ['data_preparer'],
    ['data_admin'],
    ['read_only', 'reviewer', 'data_preparer'],
  ]) {
    assert.deepEqual(
      getVisibleNavigation(roles).map((item) => item.id),
      baseNavigationIds,
      JSON.stringify(roles),
    )
    assert.equal(getWorkspaceCapabilities(roles).systemSettings, false, JSON.stringify(roles))
  }
})

test('settings route access waits for identity then grants or denies by actual role', () => {
  assert.equal(resolveSettingsAccess(null), 'pending')
  assert.equal(resolveSettingsAccess(undefined), 'pending')
  assert.equal(resolveSettingsAccess(''), 'pending')

  for (const identity of [
    {},
    { roles: null },
    { roles: 'system_admin' },
    { roles: [] },
    { roles: ['read_only'] },
    { roles: ['reviewer'] },
    { roles: ['data_preparer'] },
    { roles: ['data_admin'] },
    { roles: ['read_only', 'reviewer', 'data_preparer'] },
  ]) {
    assert.equal(resolveSettingsAccess(identity), 'denied', JSON.stringify(identity))
  }

  assert.equal(resolveSettingsAccess({ roles: ['system_admin'] }), 'granted')
  assert.equal(resolveSettingsAccess({ roles: ['read_only', 'system_admin'] }), 'granted')
})

test('settings user loading never runs for unresolved or non-admin identities', () => {
  const settingsPage = { page: 'settings', tokenPresent: true }
  assert.equal(shouldLoadSettingsUsers({ ...settingsPage, identity: null }), false)
  assert.equal(shouldLoadSettingsUsers({ ...settingsPage, identity: { roles: ['read_only'] } }), false)
  assert.equal(shouldLoadSettingsUsers({ ...settingsPage, identity: { roles: ['data_admin'] } }), false)
  assert.equal(shouldLoadSettingsUsers({ ...settingsPage, identity: { roles: ['system_admin'] } }), true)
  assert.equal(shouldLoadSettingsUsers({
    page: 'overview',
    tokenPresent: true,
    identity: { roles: ['system_admin'] },
  }), false)
  assert.equal(shouldLoadSettingsUsers({
    page: 'settings',
    tokenPresent: false,
    identity: { roles: ['system_admin'] },
  }), false)
})

test('session changes recompute settings visibility and loading from the current identity', () => {
  const transitions = [
    { identity: null, access: 'pending', settingsVisible: false, canLoad: false },
    { identity: { roles: ['system_admin'] }, access: 'granted', settingsVisible: true, canLoad: true },
    { identity: null, access: 'pending', settingsVisible: false, canLoad: false },
    { identity: { roles: ['read_only'] }, access: 'denied', settingsVisible: false, canLoad: false },
    { identity: { roles: ['data_admin'] }, access: 'denied', settingsVisible: false, canLoad: false },
    { identity: { roles: ['system_admin'] }, access: 'granted', settingsVisible: true, canLoad: true },
  ]

  for (const step of transitions) {
    assert.equal(resolveSettingsAccess(step.identity), step.access)
    assert.equal(
      getVisibleNavigation(step.identity?.roles ?? []).some((item) => item.id === 'settings'),
      step.settingsVisible,
    )
    assert.equal(shouldLoadSettingsUsers({
      page: 'settings',
      tokenPresent: Boolean(step.identity),
      identity: step.identity,
    }), step.canLoad)
  }
})

test('settings UI guards pending and denied routes before exposing admin controls', () => {
  const renderSettingsStart = mainSource.indexOf('  function renderSettings()')
  const renderSettingsEnd = mainSource.indexOf('  function renderHelp()', renderSettingsStart)
  assert.ok(renderSettingsStart >= 0 && renderSettingsEnd > renderSettingsStart)
  const settingsView = mainSource.slice(renderSettingsStart, renderSettingsEnd)

  assert.match(settingsView, /if \(settingsAccess === 'pending'\)/)
  assert.match(settingsView, /role="status"/)
  assert.match(settingsView, /正在确认账号权限/)
  assert.match(settingsView, /if \(settingsAccess !== 'granted'\)/)
  assert.match(settingsView, /title="无系统设置权限" description="当前账号不能管理用户与角色。"/)
  assert.equal((mainSource.match(/无系统设置权限/g) ?? []).length, 1)
  assert.doesNotMatch(settingsView, /identity\?\.roles\?\.includes\('system_admin'\)/)

  const pendingAt = settingsView.indexOf("settingsAccess === 'pending'")
  const deniedAt = settingsView.indexOf("settingsAccess !== 'granted'")
  const adminHeadingAt = settingsView.indexOf('title="系统设置"')
  const usersHeadingAt = settingsView.indexOf('<h2>用户与角色</h2>')
  assert.ok(pendingAt >= 0 && pendingAt < deniedAt && deniedAt < adminHeadingAt)
  assert.ok(adminHeadingAt < usersHeadingAt)

  const shellStart = mainSource.indexOf('<div className="app-shell">')
  const shellEnd = mainSource.indexOf('function Field(', shellStart)
  assert.ok(shellStart >= 0 && shellEnd > shellStart)
  const shell = mainSource.slice(shellStart, shellEnd)
  assert.match(shell, /\{visibleNavigation\.map\(/)
  assert.doesNotMatch(shell, /\{navigation\.map\(/)

  const usersEffectStart = mainSource.indexOf(
    'if (!shouldLoadSettingsUsers({ page, tokenPresent, identity }))',
  )
  assert.ok(usersEffectStart >= 0)
  const usersEffectEnd = mainSource.indexOf(
    '}, [page, tokenPresent, identity])',
    usersEffectStart,
  )
  const usersEffect = mainSource.slice(usersEffectStart, usersEffectEnd)
  const guardReturnAt = usersEffect.indexOf('return undefined')
  const listCallAt = usersEffect.indexOf('usersApi.list()')
  assert.ok(guardReturnAt >= 0 && listCallAt > guardReturnAt)

  const reloadUsersStart = mainSource.indexOf('  function reloadUsers()')
  const reloadUsersEnd = mainSource.indexOf(
    '  async function reloadGenerationTemplates()',
    reloadUsersStart,
  )
  const reloadUsersView = mainSource.slice(reloadUsersStart, reloadUsersEnd)
  const reloadGuardAt = reloadUsersView.indexOf("resolveSettingsAccess(identity) !== 'granted'")
  const reloadListAt = reloadUsersView.indexOf('usersApi.list()')
  assert.ok(reloadGuardAt >= 0 && reloadListAt > reloadGuardAt)
})

test('document write actions remain gated by documentWrites on page and row entry points', () => {
  for (const roles of [[], ['read_only'], ['reviewer'], ['read_only', 'reviewer']]) {
    assert.equal(getWorkspaceCapabilities(roles).documentWrites, false, JSON.stringify(roles))
  }
  for (const roles of [['data_preparer'], ['data_admin'], ['system_admin']]) {
    assert.equal(getWorkspaceCapabilities(roles).documentWrites, true, JSON.stringify(roles))
  }

  const document = {
    document_id: 'doc-1',
    title: 'Synthetic Field Manual',
    file_name: 'manual.pdf',
    file_sha256: 'a'.repeat(64),
    corpus_id: 'corpus-1',
    group_id: 'scope-1',
    source_format: 'pdf',
    page_count: 1,
    source_block_count: 0,
    chunk_count: 1,
    parse_status: 'parsed',
    ingest_status: 'not_started',
    ingest_error: null,
    unresolved_pages: [],
  }
  const noop = () => {}
  const renderRow = (roles) => renderToStaticMarkup(React.createElement(
    'table',
    null,
    React.createElement(
      'tbody',
      null,
      React.createElement(DocumentListRow, {
        document,
        jobs: [],
        canWrite: getWorkspaceCapabilities(roles).documentWrites,
        submitting: false,
        onOpenDetails: noop,
        onIngest: noop,
        onCancelJob: noop,
      }),
    ),
  ))

  const readOnlyRow = renderRow(['read_only'])
  assert.doesNotMatch(readOnlyRow, /写入图谱/)
  assert.match(readOnlyRow, /查看详情/)

  const writerRow = renderRow(['data_preparer'])
  assert.match(writerRow, /写入图谱/)

  const documentsStart = mainSource.indexOf('  function renderDocuments()')
  const documentsEnd = mainSource.indexOf('  function renderGeneration()', documentsStart)
  assert.ok(documentsStart >= 0 && documentsEnd > documentsStart)
  const documentsView = mainSource.slice(documentsStart, documentsEnd)

  assert.match(
    documentsView,
    /action=\{capabilities\.documentWrites && <Button[^\n]*>登记文档<\/Button>\}/,
  )
  assert.match(
    documentsView,
    /\{capabilities\.documentWrites && documentDialogOpen && <Modal title="登记文档"/,
  )
  assert.ok(
    (documentsView.match(/canWrite=\{capabilities\.documentWrites\}/g) ?? []).length >= 2,
  )
})
