import assert from 'node:assert/strict'
import test from 'node:test'
import { documentsApi, graphApi, samplesApi } from '../src/api.js'
import {
  formatExportFailure,
  formatIngestionSubmitFailure,
  formatUserFacingError,
} from '../src/user-facing-errors.js'

const LONG_REQUEST_BUDGET_MS = 10 * 60_000

function abortError() {
  return new DOMException('The operation was aborted.', 'AbortError')
}

function installHungTransport() {
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.fetch = (url, options = {}) => {
    calls.push({ url, options })
    return new Promise((resolve, reject) => {
      if (options.signal?.aborted) {
        reject(options.signal.reason ?? abortError())
        return
      }
      options.signal?.addEventListener(
        'abort',
        () => reject(options.signal.reason ?? abortError()),
        { once: true },
      )
    })
  }
  return {
    calls,
    restore() {
      globalThis.fetch = previousFetch
    },
  }
}

test('long write timeouts keep may-have-completed guidance through error formatting', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const fixture = installHungTransport()
  try {
    const pending = [
      samplesApi.score('sample-1', {}),
      documentsApi.applyChunkProfile('doc-1', {}),
    ]
    const checks = pending.map((requestPromise) => assert.rejects(requestPromise, (error) => {
      assert.equal(error.name, 'TimeoutError')
      assert.match(error.message, /服务端可能已处理/)
      assert.match(error.message, /刷新确认/)
      const rendered = formatUserFacingError(error, { prefix: '操作失败' })
      assert.match(rendered, /^操作失败：请求超时，服务端可能已处理/)
      return true
    }))

    t.mock.timers.tick(LONG_REQUEST_BUDGET_MS)
    await Promise.all(checks)
    assert.equal(fixture.calls.length, 2, 'timed-out writes must not be retried')
    assert.deepEqual(
      fixture.calls.map(({ options }) => options.method),
      ['POST', 'PUT'],
    )
  } finally {
    fixture.restore()
  }
})

test('long read timeouts do not claim the server processed a write', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] })
  const fixture = installHungTransport()
  try {
    const pending = graphApi.search('scope-a', 'synthetic query')
    const check = assert.rejects(pending, (error) => {
      assert.equal(error.name, 'TimeoutError')
      assert.equal(error.message, '请求超时，请稍后重试')
      assert.doesNotMatch(formatUserFacingError(error), /可能已处理/)
      return true
    })

    t.mock.timers.tick(LONG_REQUEST_BUDGET_MS)
    await check
    assert.equal(fixture.calls.length, 1)
  } finally {
    fixture.restore()
  }
})

test('generic timeout and gateway-timeout copy explains uncertain write outcomes', () => {
  const timeout = formatUserFacingError(
    Object.assign(new Error('synthetic transport timeout'), { name: 'TimeoutError' }),
    { prefix: '保存失败' },
  )
  assert.match(timeout, /^保存失败：请求超时/)
  assert.match(timeout, /服务端可能已处理/)
  assert.match(timeout, /刷新确认/)

  const gateway = formatUserFacingError(
    Object.assign(new Error('请求失败 (504)'), { status: 504 }),
    { prefix: '提交失败' },
  )
  assert.match(gateway, /^提交失败：网关超时/)
  assert.match(gateway, /服务端可能已处理/)
  assert.match(gateway, /刷新确认/)

  const exportTimeout = formatExportFailure(
    Object.assign(new Error('导出失败 (504)'), { status: 504 }),
    'export',
  )
  assert.match(exportTimeout, /导出请求超时/)
  assert.match(exportTimeout, /服务端可能已生成导出/)
  assert.match(exportTimeout, /刷新导出历史/)

  const previewTimeout = formatExportFailure(
    Object.assign(new Error('导出预检失败 (504)'), { status: 504 }),
    'preview',
  )
  assert.match(previewTimeout, /导出预检超时/)

  const ingestionTimeout = formatIngestionSubmitFailure(
    Object.assign(new Error('请求失败 (504)'), { status: 504 }),
  )
  assert.match(ingestionTimeout, /图谱入库提交超时/)
  assert.match(ingestionTimeout, /服务端可能已受理/)
  assert.match(ingestionTimeout, /刷新处理记录/)
})
