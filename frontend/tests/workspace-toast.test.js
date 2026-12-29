import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let WorkspaceToast
let WORKSPACE_TOAST_LIMIT
let enqueueWorkspaceToast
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
  ;({
    WORKSPACE_TOAST_LIMIT,
    enqueueWorkspaceToast,
    dismissWorkspaceToast,
    workspaceToastAutoDismissMs,
  } = await vite.ssrLoadModule('/src/workspace-toast.js'))
})

after(async () => {
  await vite?.close()
})

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const toastSource = readFileSync(new URL('../src/WorkspaceToast.jsx', import.meta.url), 'utf8')

function renderToast(toast) {
  return renderToStaticMarkup(React.createElement(WorkspaceToast, { toast, onDismiss: () => {} }))
}

function renderToasts(toasts) {
  return renderToStaticMarkup(React.createElement(WorkspaceToast, { toasts, onDismiss: () => {} }))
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

test('queued notifications keep polite and assertive live regions separate with one dismissal control each', () => {
  const markup = renderToasts([
    { id: 51, variant: 'danger', text: '图谱入库失败：服务端拒绝了请求' },
    { id: 52, variant: 'success', text: '文档内容已写入图谱' },
    { id: 53, variant: 'info', text: '文档图谱入库已取消' },
  ])
  const rows = markup.split('<div class="workspace-toast">').slice(1)
  assert.equal(rows.length, 3)

  assert.match(rows[0], /role="alert"/)
  assert.match(rows[0], /aria-live="assertive"/)
  assert.match(rows[0], /aria-atomic="true"/)
  assert.match(rows[0], /openui-callout-danger/)
  assert.match(rows[0], /图谱入库失败：服务端拒绝了请求/)
  assert.doesNotMatch(rows[0], /role="status"|openui-callout-success|openui-callout-info/)

  for (const [index, text, callout] of [
    [1, '文档内容已写入图谱', 'openui-callout-success'],
    [2, '文档图谱入库已取消', 'openui-callout-info'],
  ]) {
    assert.match(rows[index], /role="status"/)
    assert.match(rows[index], /aria-live="polite"/)
    assert.match(rows[index], /aria-atomic="true"/)
    assert.match(rows[index], new RegExp(callout))
    assert.match(rows[index], new RegExp(text))
    assert.doesNotMatch(rows[index], /role="alert"|openui-callout-danger/)
  }

  const buttons = markup.match(/<button[^>]*aria-label="关闭通知"[^>]*>/g) ?? []
  assert.equal(buttons.length, 3)
  for (const button of buttons) {
    assert.match(button, /type="button"/)
    assert.doesNotMatch(button, /tabindex="-1"|disabled/)
  }
})

test('a later success or info notice cannot hide an unread danger notification', () => {
  const failure = { id: 1, variant: 'danger', text: '图谱入库失败：服务端拒绝了请求' }
  const original = [failure]
  let queue = enqueueWorkspaceToast(original, { id: 2, variant: 'success', text: '文档内容已写入图谱' })
  assert.deepEqual(original.map((toast) => toast.id), [1], 'enqueue must not mutate the current queue')
  assert.deepEqual(queue.map((toast) => toast.id), [1, 2])
  assert.equal(queue[0], failure)

  queue = enqueueWorkspaceToast(queue, { id: 3, variant: 'info', text: '文档图谱入库已取消' })
  queue = enqueueWorkspaceToast(queue, { id: 4, variant: 'success', text: '任务已生成 3 条问题样本' })
  assert.equal(queue.length, WORKSPACE_TOAST_LIMIT)
  assert.deepEqual(queue.map((toast) => toast.id), [1, 3, 4])
  assert.equal(queue[0], failure, 'the failure stays queued while transient notices expire')
  assert.equal(workspaceToastAutoDismissMs(queue[0]), null)
  assert.equal(workspaceToastAutoDismissMs(queue[1]), 3200)
  assert.equal(workspaceToastAutoDismissMs(queue[2]), 3200)
})

test('the notification queue stays bounded and drops incoming transient notices when full of persistent notices', () => {
  assert.equal(WORKSPACE_TOAST_LIMIT, 3)

  let queue = []
  for (let id = 1; id <= 7; id += 1) {
    queue = enqueueWorkspaceToast(queue, {
      id,
      variant: id % 2 === 0 ? 'info' : 'success',
      text: `临时通知 ${id}`,
    })
  }
  assert.equal(queue.length, WORKSPACE_TOAST_LIMIT)
  assert.deepEqual(queue.map((toast) => toast.id), [5, 6, 7])

  const oversized = [
    { id: 10, variant: 'success', text: '临时成功' },
    { id: 11, variant: 'warning', text: '生成任务未产出样本' },
    { id: 12, variant: 'danger', text: '发布失败' },
    { id: 13, variant: 'info', text: '临时提示' },
    { id: 14, variant: 'warning', text: '导出策略需要注意' },
  ]
  assert.deepEqual(
    enqueueWorkspaceToast(oversized, null).map((toast) => toast.id),
    [11, 12, 14],
  )

  const persistent = [
    { id: 21, variant: 'danger', text: '发布失败：服务端拒绝了请求' },
    { id: 22, variant: 'warning', text: '生成任务未产出样本' },
    { id: 23, variant: 'danger', text: '页面视觉识别失败' },
  ]
  const unchanged = enqueueWorkspaceToast(persistent, { id: 24, variant: 'info', text: '任务已取消' })
  assert.equal(unchanged, persistent)
  assert.deepEqual(unchanged, persistent)
})

test('a new danger is retained predictably when the queue is at capacity', () => {
  const mixed = [
    { id: 31, variant: 'success', text: '临时成功' },
    { id: 32, variant: 'warning', text: '生成任务未产出样本' },
    { id: 33, variant: 'danger', text: '发布失败' },
  ]
  assert.deepEqual(
    enqueueWorkspaceToast(mixed, { id: 34, variant: 'danger', text: '页面视觉识别失败' }).map((toast) => toast.id),
    [32, 33, 34],
  )

  const warningsAndDanger = [
    { id: 41, variant: 'warning', text: '警告一' },
    { id: 42, variant: 'danger', text: '失败一' },
    { id: 43, variant: 'warning', text: '警告二' },
  ]
  assert.deepEqual(
    enqueueWorkspaceToast(warningsAndDanger, { id: 44, variant: 'danger', text: '失败二' }).map((toast) => toast.id),
    [42, 43, 44],
  )

  const failures = [51, 52, 53].map((id) => ({ id, variant: 'danger', text: `失败 ${id}` }))
  assert.deepEqual(
    enqueueWorkspaceToast(failures, { id: 54, variant: 'danger', text: '新的失败' }).map((toast) => toast.id),
    [52, 53, 54],
    'a full danger queue evicts its oldest entry so the newest failure is still retained',
  )
})

test('dismissing a notification removes only that queue entry', () => {
  const older = { id: 41, variant: 'danger', text: '旧通知' }
  const newer = { id: 42, variant: 'success', text: '新通知' }
  const queue = [older, newer]
  assert.deepEqual(dismissWorkspaceToast(queue, older.id), [newer])
  assert.equal(queue.length, 2)
  assert.equal(dismissWorkspaceToast(queue, 999), queue)
  assert.deepEqual(dismissWorkspaceToast(queue, newer.id), [older])
  assert.deepEqual(dismissWorkspaceToast([older], older.id), [])
  assert.equal(dismissWorkspaceToast(older, older.id), null)
  assert.equal(dismissWorkspaceToast(newer, older.id), newer)
  assert.equal(dismissWorkspaceToast(null, older.id), null)
})

test('a stale auto-dismiss timer cannot clear a newer or queued notification', () => {
  const older = { id: 61, variant: 'success', text: '旧通知' }
  const newer = { id: 62, variant: 'danger', text: '新通知' }
  assert.equal(dismissWorkspaceToast(newer, older.id), newer)
  assert.deepEqual(dismissWorkspaceToast([older, newer], older.id), [newer])
  const timerStart = mainSource.indexOf('const autoDismissMs = workspaceToastAutoDismissMs(toast)')
  const timerEnd = mainSource.indexOf('}, [toasts])', timerStart)
  assert.ok(timerStart >= 0 && timerEnd > timerStart, 'auto-dismiss effect should exist')
  const timerEffect = mainSource.slice(timerStart, timerEnd)
  assert.match(timerEffect, /if \(timers\.has\(toast\.id\)\) continue/)
  assert.match(timerEffect, /setToasts\(\(current\) => dismissWorkspaceToast\(current, id\)\)/)
  assert.match(timerEffect, /window\.clearTimeout\(timer\)/)
  assert.match(mainSource, /useEffect\(\(\) => \(\) => \{[\s\S]*?toastTimers\.current\.clear\(\)/)
})

test('workspace notifications use the bounded queue with one timer per transient notification', () => {
  assert.match(
    mainSource,
    /import \{ dismissWorkspaceToast, enqueueWorkspaceToast, workspaceToastAutoDismissMs \} from '\.\/workspace-toast\.js'/,
  )
  assert.match(mainSource, /const \[toasts, setToasts\] = useState\(\[\]\)/)
  assert.match(mainSource, /const toastTimers = useRef\(new Map\(\)\)/)
  assert.match(mainSource, /setToasts\(\(current\) => enqueueWorkspaceToast\(current, \{/)
  assert.match(mainSource, /<WorkspaceToast toasts=\{toasts\} onDismiss=\{dismissToast\} \/>/)
  assert.match(mainSource, /function resetPrivateWorkspaceState\(\)[\s\S]*?setToasts\(\[\]\)/)
  assert.doesNotMatch(mainSource, /\bsetToast\(/)
})

test('notifications batched in one update keep distinct stable ids', () => {
  const notifyMatch = mainSource.match(/  function notify\(variant, text\) \{[\s\S]*?\n  \}/)
  assert.ok(notifyMatch, 'AppContent should define notify')
  const createNotify = new Function(
    'toastSequence',
    'setToasts',
    'enqueueWorkspaceToast',
    `${notifyMatch[0]}\nreturn notify`,
  )
  const toastSequence = { current: 0 }
  const pendingUpdates = []
  const notify = createNotify(
    toastSequence,
    (update) => pendingUpdates.push(update),
    enqueueWorkspaceToast,
  )

  // React may defer functional state updaters until after multiple notify
  // calls in the same event; the id must be captured when notify is called.
  notify('danger', '图谱入库失败：服务端拒绝了请求')
  notify('success', '文档内容已写入图谱')
  notify('info', '文档图谱入库已取消')
  assert.equal(pendingUpdates.length, 3)

  let toasts = []
  for (const update of pendingUpdates) toasts = update(toasts)
  assert.deepEqual(toasts.map((toast) => toast.id), [1, 2, 3])
  assert.deepEqual(toasts.map((toast) => toast.variant), ['danger', 'success', 'info'])
  assert.equal(new Set(toasts.map((toast) => toast.id)).size, toasts.length)
  assert.equal(toastSequence.current, 3)
})

test('toast severity is explicit at every entry point instead of inferred from Chinese copy', () => {
  assert.doesNotMatch(mainSource, /toast\.includes\('失败'\)/)
  assert.doesNotMatch(mainSource, /includes\('失败'\) \? 'danger'/)

  for (const expected of [
    /notify\('danger', '当前账号无取消任务权限。'\)/,
    /notify\('danger', '当前账号无文档图谱入库权限。'\)/,
    /notify\('danger', formatIngestionFailureToast\(job\)\)/,
    /notify\('danger', formatIngestionSubmitFailure\(error\)\)/,
    /notify\('danger', `发布失败：\$\{error\.message\}`\)/,
    /notify\('danger', `提交审核失败：\$\{error\.message\}`\)/,
    /notify\('danger', `停用失败：\$\{error\.message\}`\)/,
    /notify\('danger', `页面视觉识别任务提交失败：\$\{error\.message\}`\)/,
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
