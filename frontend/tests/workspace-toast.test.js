import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let WorkspaceToast
let workspaceToast
let dismissWorkspaceToast
let workspaceToastAutoDismissMs

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ WorkspaceToast } = await vite.ssrLoadModule('/src/WorkspaceToast.jsx'))
  ;({ dismissWorkspaceToast, workspaceToastAutoDismissMs } = await vite.ssrLoadModule('/src/workspace-toast.js'))
})

after(async () => {
  await vite?.close()
})

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const toastSource = readFileSync(new URL('../src/WorkspaceToast.jsx', import.meta.url), 'utf8')

function renderToast(toast) {
  return renderToStaticMarkup(React.createElement(WorkspaceToast, { toast, onDismiss: () => {} }))
}

test('failure and permission notifications render as assertive alerts that stay until dismissed', () => {
  for (const toast of [
    { id: 3, variant: 'danger', text: '当前账号无取消任务权限。' },
    { id: 4, variant: 'danger', text: '发布失败：服务端拒绝了请求' },
  ]) {
    const markup = renderToast(toast)
    assert.match(markup, /openui-callout-danger/)
    assert.match(markup, new RegExp(toast.text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')))
    const alertRegion = markup.slice(markup.indexOf('role="alert"'))
    assert.match(alertRegion, /aria-live="assertive"/)
    assert.match(alertRegion, /aria-atomic="true"/)
    assert.match(alertRegion, /openui-callout-danger/)
    assert.equal(markup.match(/openui-callout-danger/g)?.length, 1)
    assert.equal(workspaceToastAutoDismissMs(toast), null, `${toast.text} must not auto-dismiss`)
  }
})

test('routine notifications render as a polite status region and remain auto-dismissible', () => {
  const markup = renderToast({ id: 5, variant: 'success', text: '文档内容已写入图谱' })
  assert.match(markup, /openui-callout-success/)
  assert.match(markup, /role="status"/)
  const statusRegion = markup.slice(markup.indexOf('role="status"'), markup.indexOf('role="alert"'))
  assert.match(statusRegion, /aria-live="polite"/)
  assert.match(statusRegion, /aria-atomic="true"/)
  assert.match(statusRegion, /文档内容已写入图谱/)
  assert.equal(markup.match(/openui-callout-success/g)?.length, 1)
  assert.equal(workspaceToastAutoDismissMs({ id: 5, variant: 'success', text: '' }), 3200)
  assert.equal(workspaceToastAutoDismissMs({ id: 6, variant: 'info', text: '' }), 3200)
  assert.equal(workspaceToastAutoDismissMs({ id: 7, variant: 'warning', text: '' }), null)
  assert.equal(workspaceToastAutoDismissMs(null), null)
})

test('the notification exposes a keyboard-focusable close button with an accessible name', () => {
  const markup = renderToast({ id: 8, variant: 'danger', text: '提交审核失败：服务端拒绝了请求' })
  const button = markup.match(/<button[^>]*aria-label="关闭通知"[^>]*>/)?.[0] ?? ''
  assert.match(button, /type="button"/)
  assert.doesNotMatch(button, /tabindex="-1"|disabled/)
  assert.match(toastSource, /<ToastCallout key=\{toast\.id\}/)
  assert.match(toastSource, /onClick=\{\(\) => onDismiss\(toast\.id\)\}/)
})

test('a stale auto-dismiss timer cannot clear a newer notification', () => {
  const older = { id: 11, variant: 'success', text: '旧通知' }
  const newer = { id: 12, variant: 'danger', text: '新通知' }
  assert.equal(dismissWorkspaceToast(newer, older.id), newer)
  assert.equal(dismissWorkspaceToast(older, older.id), null)
  assert.equal(dismissWorkspaceToast(null, older.id), null)
  const timerEffect = mainSource.slice(
    mainSource.indexOf('const autoDismissMs = workspaceToastAutoDismissMs(toast)'),
    mainSource.indexOf('}, [toast])'),
  )
  assert.match(timerEffect, /setToast\(\(current\) => dismissWorkspaceToast\(current, id\)\)/)
})

test('toast severity is explicit at every entry point instead of inferred from Chinese copy', () => {
  assert.doesNotMatch(mainSource, /toast\.includes\('失败'\)/)
  assert.doesNotMatch(mainSource, /includes\('失败'\) \? 'danger'/)

  for (const expected of [
    /notify\('danger', '当前账号无取消任务权限。'\)/,
    /notify\('danger', '当前账号无文档图谱入库权限。'\)/,
    /notify\('danger', formatIngestionFailureToast\(job\)\)/,
    /notify\('danger', formatIngestionSubmitFailure\(error\)\)/,
    /notify\('danger', formatUserFacingError\(error, \{ prefix: '发布失败' \}\)\)/,
    /notify\('danger', formatUserFacingError\(error, \{ prefix: '提交审核失败' \}\)\)/,
    /notify\('danger', formatUserFacingError\(error, \{ prefix: '停用失败' \}\)\)/,
    /notify\('danger', formatUserFacingError\(error, \{ prefix: '页面视觉识别任务提交失败' \}\)\)/,
    /notify\('success', '文档内容已写入图谱'\)/,
    /notify\('info', '文档图谱入库已取消'\)/,
  ]) {
    assert.match(mainSource, expected)
  }

  for (const line of mainSource.split('\n')) {
    if (!line.includes('notify(') || line.includes('function notify(')) continue
    const argument = line.slice(line.indexOf('notify(') + 'notify('.length)
    assert.match(
      argument,
      /^(?:'[a-z]+'|[A-Za-z]+ \? '[a-z]+' : '[a-z]+'),/,
      `notification variant must be explicit: ${line.trim()}`,
    )
  }
})
