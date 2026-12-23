import assert from 'node:assert/strict'
import test from 'node:test'
import { datasetsApi } from '../src/api.js'
import { parseContentDispositionFileName } from '../src/content-disposition.js'

const UNICODE_EXTENDED = `filename*=UTF-8''%E6%95%B0%E6%8D%AE.jsonl`

function responseHeaders(headers) {
  const normalized = new Map(
    Object.entries(headers).map(([name, value]) => [name.toLowerCase(), value]),
  )
  return { get: (name) => normalized.get(name.toLowerCase()) ?? null }
}

async function blobTransport(headers, run) {
  const previousFetch = globalThis.fetch
  const previousSessionStorage = globalThis.sessionStorage
  const calls = []
  globalThis.sessionStorage = {
    getItem() {
      return null
    },
    setItem() {},
    removeItem() {},
  }
  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, options })
    return {
      ok: true,
      status: 200,
      headers: responseHeaders(headers),
      blob: async () => new Blob(['synthetic']),
    }
  }
  try {
    return { result: await run(), calls }
  } finally {
    globalThis.fetch = previousFetch
    globalThis.sessionStorage = previousSessionStorage
  }
}

test('prefers a valid UTF-8 filename* over filename', () => {
  assert.equal(
    parseContentDispositionFileName(`attachment; ${UNICODE_EXTENDED}`),
    '数据.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`attachment; filename="fallback.jsonl"; ${UNICODE_EXTENDED}`),
    '数据.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`attachment; ${UNICODE_EXTENDED}; filename="fallback.jsonl"`),
    '数据.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`attachment; filename*=utf-8'en'%E6%95%B0%E6%8D%AE.jsonl`),
    '数据.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`attachment; filename*="${UNICODE_EXTENDED.split('=')[1]}"`),
    '数据.jsonl',
  )
})

test('keeps semicolons inside a quoted filename', () => {
  assert.equal(
    parseContentDispositionFileName('attachment; filename="data;final.jsonl"'),
    'data;final.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName('attachment; filename="data;final.jsonl"; size=10'),
    'data;final.jsonl',
  )
})

test('falls back from malformed extended values to filename and then the default', () => {
  const withFallback = 'attachment; filename="fallback.jsonl"; filename*='
  assert.equal(
    parseContentDispositionFileName(`${withFallback}%E6%95`, 'dataset.jsonl'),
    'fallback.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`${withFallback}%FF.jsonl`, 'dataset.jsonl'),
    'fallback.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`${withFallback}ISO-8859-1''%E9`, 'dataset.jsonl'),
    'fallback.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`${withFallback}UTF-8`, 'dataset.jsonl'),
    'fallback.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`attachment; filename*=UTF-8''%E6%95`, 'dataset.jsonl'),
    'dataset.jsonl',
  )
})

test('strips path components and control characters from server filenames', () => {
  assert.equal(
    parseContentDispositionFileName('attachment; filename="../../etc/passwd"'),
    'passwd',
  )
  assert.equal(
    parseContentDispositionFileName('attachment; filename="C:\\temp\\report.jsonl"'),
    'report.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName('attachment; filename=C:\\temp\\report.jsonl'),
    'report.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName('attachment; filename="a\\"b.jsonl"'),
    'a"b.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName('attachment; filename="safe\u0000name\u001f.jsonl"'),
    'safename.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName(`attachment; filename*=UTF-8''..%2F..%2Fsecret.jsonl`),
    'secret.jsonl',
  )
})

test('leaves ordinary filenames and extensions intact', () => {
  assert.equal(
    parseContentDispositionFileName('attachment; filename="synthetic-export.jsonl"'),
    'synthetic-export.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName('attachment; filename=synthetic-export.jsonl'),
    'synthetic-export.jsonl',
  )
  assert.equal(
    parseContentDispositionFileName('attachment; filename="数据.jsonl"'),
    '数据.jsonl',
  )
})

test('uses the caller default when the header has no usable filename', () => {
  assert.equal(parseContentDispositionFileName('', 'dataset.jsonl'), 'dataset.jsonl')
  assert.equal(
    parseContentDispositionFileName('attachment; filename=""', 'dataset.jsonl'),
    'dataset.jsonl',
  )
})

test('the dataset export path parses filename* and keeps schema metadata', async () => {
  const { result, calls } = await blobTransport({
    'Content-Disposition': `attachment; filename="fallback.jsonl"; ${UNICODE_EXTENDED}`,
    'X-Dataset-Schema-Version': 'alpaca-v1',
    'X-Dataset-Export-ID': 'export-synthetic-1',
  }, () => datasetsApi.export({ format: 'jsonl' }))
  assert.equal(result.fileName, '数据.jsonl')
  assert.equal(result.schemaVersion, 'alpaca-v1')
  assert.equal(result.exportId, 'export-synthetic-1')
  assert.equal(calls[0].url, '/api/v1/datasets/export')
  assert.equal(calls[0].options.method, 'POST')
})

test('the dataset export path falls back to filename before the format default', async () => {
  const fromFilename = await blobTransport({
    'Content-Disposition': `attachment; filename="fallback.jsonl"; filename*=UTF-8''%FF`,
  }, () => datasetsApi.export({ format: 'jsonl' }))
  assert.equal(fromFilename.result.fileName, 'fallback.jsonl')

  const fromDefault = await blobTransport({}, () => datasetsApi.export({ format: 'grpo' }))
  assert.equal(fromDefault.result.fileName, 'dataset.parquet')
})

test('the historical download path parses filename* for a stored export', async () => {
  const { result, calls } = await blobTransport({
    'Content-Disposition': `attachment; filename="stored.jsonl"; ${UNICODE_EXTENDED}`,
  }, () => datasetsApi.downloadExport('export-synthetic-1'))
  assert.equal(result.fileName, '数据.jsonl')
  assert.equal(calls[0].url, '/api/v1/datasets/exports/export-synthetic-1/download')
})

test('the historical download path keeps its default for an unusable header', async () => {
  const { result } = await blobTransport({
    'Content-Disposition': `attachment; filename*=UTF-8''%E6%95`,
  }, () => datasetsApi.downloadExport('export-synthetic-1'))
  assert.equal(result.fileName, 'dataset.jsonl')
})
