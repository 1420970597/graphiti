import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

const previousTimeZone = process.env.TZ
process.env.TZ = 'Asia/Shanghai'
const { formatDisplayDate, formatDisplayDateTime } = await import('../src/date-format.js')

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
let vite
let ScenarioUpdatedTime
let TopbarDate

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'date-format-test-entrypoint',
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
    ScenarioUpdatedTime,
    TopbarDate,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
  if (previousTimeZone === undefined) {
    delete process.env.TZ
  } else {
    process.env.TZ = previousTimeZone
  }
})

test('formats local zh-CN dates and full timestamps with seconds', () => {
  assert.equal(formatDisplayDate('2026-12-21T16:00:00Z'), '2026年12月22日')
  assert.equal(formatDisplayDateTime('2026-12-21T16:00:00Z'), '2026年12月22日 00:00:00')
  assert.equal(formatDisplayDate('2026-12-22'), '2026年12月22日')
  assert.equal(formatDisplayDateTime('2026-12-22'), '2026年12月22日 00:00:00')

  const localMoment = new Date(2026, 11, 22, 9, 8, 7)
  const serverTimestamp = localMoment.toISOString()
  assert.equal(formatDisplayDate(localMoment), '2026年12月22日')
  assert.equal(formatDisplayDateTime(localMoment), '2026年12月22日 09:08:07')
  assert.equal(formatDisplayDateTime(serverTimestamp), '2026年12月22日 09:08:07')
  assert.equal(serverTimestamp, localMoment.toISOString())

  const earlier = formatDisplayDateTime('2026-12-22T06:05:09Z')
  const later = formatDisplayDateTime('2026-12-22T06:05:10Z')
  assert.equal(earlier, '2026年12月22日 14:05:09')
  assert.equal(later, '2026年12月22日 14:05:10')
  assert.notEqual(earlier, later)
})

test('safely handles absent and invalid timestamps without rendering Invalid Date', () => {
  for (const value of [null, undefined, '', '   ', new Date('invalid'), NaN]) {
    assert.equal(formatDisplayDate(value), '')
    assert.equal(formatDisplayDateTime(value), '')
  }
  assert.equal(formatDisplayDate('not-a-date'), 'not-a-date')
  assert.equal(formatDisplayDateTime('not-a-date'), 'not-a-date')
  assert.doesNotMatch(formatDisplayDateTime(new Date('invalid')), /Invalid Date/)
})

test('topbar entry point renders today date-only in the shared zh-CN date format', () => {
  const html = renderToStaticMarkup(React.createElement(TopbarDate, {
    now: '2026-12-21T16:00:00Z',
  }))
  assert.equal(html, '<span class="topbar-date">2026年12月22日</span>')
  assert.match(mainSource, /<TopbarDate \/>/)
})

test('scenario list entry point distinguishes same-day updates with full local timestamps', () => {
  const first = renderToStaticMarkup(React.createElement(ScenarioUpdatedTime, {
    value: '2026-12-22T06:05:09Z',
  }))
  const second = renderToStaticMarkup(React.createElement(ScenarioUpdatedTime, {
    value: '2026-12-22T06:05:10Z',
  }))
  assert.equal(first, '2026年12月22日 14:05:09')
  assert.equal(second, '2026年12月22日 14:05:10')
  assert.notEqual(first, second)
  assert.equal(renderToStaticMarkup(React.createElement(ScenarioUpdatedTime, {
    value: null,
  })), '')
  assert.equal(renderToStaticMarkup(React.createElement(ScenarioUpdatedTime, {
    value: 'not-a-date',
  })), 'not-a-date')
  assert.match(mainSource, /<ScenarioUpdatedTime value=\{scenario\.updated_at\} \/>/)
  assert.match(mainSource, /<TableCell>\{formatDisplayDateTime\(manifest\.created_at\)\}<\/TableCell>/)
  assert.match(mainSource, /formatDisplayDateTime\(manifest\.expires_at\)/)
  assert.match(mainSource, /const expired = new Date\(manifest\.expires_at\)\.getTime\(\) <= Date\.now\(\)/)
  assert.match(mainSource, /const revoked = Boolean\(manifest\.revoked_at\)/)
  assert.doesNotMatch(mainSource, /toLocale(?:Date|Time)?String\('zh-CN'/)
})
