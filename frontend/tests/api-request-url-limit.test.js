import assert from 'node:assert/strict'
import test from 'node:test'
import { graphApi, scenariosApi } from '../src/api.js'

function setupFetchFixture() {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem() {
      return null
    },
    setItem() {},
    removeItem() {},
  }
  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, method: options.method ?? 'GET' })
    return {
      ok: true,
      status: 200,
      headers: { get: () => null },
      json: async () => ({}),
      blob: async () => new Blob(['synthetic']),
    }
  }
  return {
    calls,
    restore() {
      globalThis.sessionStorage = previousSessionStorage
      globalThis.fetch = previousFetch
    },
  }
}

test('multibyte graph search text is rejected before it becomes an nginx 414 URL', async () => {
  const fixture = setupFetchFixture()
  try {
    await assert.rejects(
      () => graphApi.search('scope-a', '中'.repeat(2_000)),
      /请求地址过长.*请缩短搜索词或筛选条件/,
    )
    assert.equal(fixture.calls.length, 0, 'no request may be sent for an oversized URL')
  } finally {
    fixture.restore()
  }
})

test('a bounded search still reaches fetch unchanged', async () => {
  const fixture = setupFetchFixture()
  try {
    await graphApi.search('scope-a', '证据')
    assert.equal(fixture.calls.length, 1)
    assert.match(fixture.calls[0].url, /^\/api\/v1\/graph\/search\?/)
    assert.match(fixture.calls[0].url, /query=%E8%AF%81%E6%8D%AE/)
  } finally {
    fixture.restore()
  }
})

test('an unbounded scenario search is stopped by the shared URL budget', async () => {
  const fixture = setupFetchFixture()
  try {
    await assert.rejects(
      () => scenariosApi.list('x'.repeat(8_000)),
      /请求地址过长/,
    )
    assert.equal(fixture.calls.length, 0)
  } finally {
    fixture.restore()
  }
})
