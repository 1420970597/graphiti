import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { documentsApi } from '../src/api.js'
import { createHookHarness, findElement, textOf } from './helpers/hook-harness.js'

let vite
let DocumentDeletionRequest
let DELETION_REQUEST_SEMANTICS
let buildDocumentDeletionRequestPayload
let canRequestDocumentDeletion
let describeDeletionRequestMatch
let shortSourceSnapshot

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    server: { middlewareMode: true, watch: null },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    DocumentDeletionRequest,
    DELETION_REQUEST_SEMANTICS,
    buildDocumentDeletionRequestPayload,
    canRequestDocumentDeletion,
    describeDeletionRequestMatch,
    shortSourceSnapshot,
  } = await vite.ssrLoadModule('/src/DocumentDeletionRequest.jsx'))
})

after(async () => {
  await vite?.close()
})

const SNAPSHOT = 'a'.repeat(64)
const DOCUMENT = {
  document_id: 'doc-1',
  title: 'Synthetic field manual',
  pages: [{ page_number: 1 }, { page_number: 2 }],
  source_blocks: [{ sequence: 0 }],
  chunks: [{ sequence: 0 }, { sequence: 1 }, { sequence: 2 }],
}

function view({
  request = null,
  documentStatus = 'parsed',
  ingestStatus = 'completed',
  snapshot = SNAPSHOT,
  documentId = 'doc-1',
  sourceSummary = { page_count: 2, source_block_count: 1, chunk_count: 3 },
} = {}) {
  return {
    document_id: documentId,
    document_status: documentStatus,
    ingest_status: ingestStatus,
    current_source_snapshot_sha256: snapshot,
    source_summary: sourceSummary,
    request,
  }
}

function pendingRequest(overrides = {}) {
  return {
    request_id: 'request-1',
    status: 'pending',
    requested_at: '2026-12-22T12:00:00+00:00',
    source_matches_current: true,
    downstream_impact: 'unassessed',
    ...overrides,
  }
}

function flushPromises() {
  return new Promise((resolve) => setImmediate(resolve))
}

function deferred() {
  let resolve
  let reject
  const promise = new Promise((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })
  return { promise, resolve, reject }
}

function reasonInput(harness) {
  return findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  )
}

function submitForm(harness) {
  return findElement(harness.tree, (element) => element.type === 'form')
}

function submitButton(harness) {
  return findElement(harness.tree, (element) => element.props?.type === 'submit')
}

test('validates the bounded reason and the immutable source version', () => {
  assert.deepEqual(
    buildDocumentDeletionRequestPayload({
      sourceSnapshotSha256: SNAPSHOT,
      reason: '  Rights holder request  ',
    }),
    { source_snapshot_sha256: SNAPSHOT, reason: 'Rights holder request' },
  )
  assert.throws(
    () => buildDocumentDeletionRequestPayload({ sourceSnapshotSha256: SNAPSHOT, reason: '  ' }),
    /原因/,
  )
  assert.throws(
    () => buildDocumentDeletionRequestPayload({
      sourceSnapshotSha256: SNAPSHOT,
      reason: 'x'.repeat(2_001),
    }),
    /2000/,
  )
  assert.throws(
    () => buildDocumentDeletionRequestPayload({ sourceSnapshotSha256: 'not-a-snapshot', reason: 'x' }),
    /来源版本/,
  )
})

test('only data and system admins can request deletion', () => {
  assert.equal(canRequestDocumentDeletion(['data_admin']), true)
  assert.equal(canRequestDocumentDeletion(['system_admin']), true)
  assert.equal(canRequestDocumentDeletion(['data_preparer', 'reviewer', 'read_only']), false)
  assert.equal(canRequestDocumentDeletion(null), false)
})

test('describes request match state without assuming an executable deletion', () => {
  assert.equal(describeDeletionRequestMatch(null), 'none')
  assert.equal(describeDeletionRequestMatch(pendingRequest()), 'pending')
  assert.equal(
    describeDeletionRequestMatch(pendingRequest({ source_matches_current: false })),
    'mismatched',
  )
  assert.equal(shortSourceSnapshot(SNAPSHOT), 'aaaaaaaaaaaa…')
  assert.equal(shortSourceSnapshot(''), '')
})

test('readers see the authorized pending status and its source match only', () => {
  const html = renderToStaticMarkup(React.createElement(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    initialView: view({ request: pendingRequest(), snapshot: null }),
    canManage: false,
  }))
  assert.match(html, /处理副本删除请求/)
  assert.match(html, /待审核意向/)
  assert.match(html, /仅登记/)
  assert.match(html, /不会删除原文件、页面、抽取文本、图谱、样本或导出/)
  assert.match(html, /下游影响/)
  assert.match(html, /未评估/)
  assert.match(html, /待审核（尚未执行）/)
  assert.match(html, /仅管理员可见/)
  assert.doesNotMatch(html, /aaaaaaaaaaaa…/)
  assert.doesNotMatch(html, /登记原因/)
  assert.doesNotMatch(html, /登记待审核删除请求/)
  assert.doesNotMatch(html, /request-1[^<]*Rights/)
})

test('a mismatched request keeps the preview clear and cannot be overwritten', () => {
  const html = renderToStaticMarkup(React.createElement(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    initialView: view({ request: pendingRequest({ source_matches_current: false }) }),
    canManage: true,
  }))
  assert.match(html, /来源不一致/)
  assert.match(html, /请求来源与当前文档不一致/)
  assert.match(html, /历史请求会保留/)
  assert.doesNotMatch(html, /登记原因/)
  assert.doesNotMatch(html, /登记待审核删除请求/)
})

test('admins preview stored page, block and chunk counts before submitting', () => {
  const html = renderToStaticMarkup(React.createElement(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    initialView: view(),
    canManage: true,
  }))
  assert.match(html, /尚无请求/)
  assert.match(html, /2 页 · 1 个结构块 · 3 个片段/)
  assert.match(html, /登记原因（必填）/)
  assert.match(html, /登记待审核删除请求/)
  assert.match(html, new RegExp(DELETION_REQUEST_SEMANTICS.slice(0, 12)))
})

test('document API reads and creates the deletion intake endpoint', async () => {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem: (key) => (key === 'graphitiBusinessToken' ? 'token-1' : null),
  }
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options })
    return {
      ok: true,
      status: calls.length === 1 ? 200 : 201,
      json: async () => ({ request_id: 'request-1', status: 'pending' }),
    }
  }
  try {
    const read = await documentsApi.getDeletionRequest('doc/1')
    assert.equal(read.request_id, 'request-1')
    await documentsApi.createDeletionRequest('doc/1', {
      source_snapshot_sha256: SNAPSHOT,
      reason: 'Rights holder request',
    })
    assert.equal(calls[0].url, '/api/v1/documents/doc%2F1/deletion-request')
    assert.equal(calls[0].options.headers.Authorization, 'Bearer token-1')
    assert.equal(calls[1].url, '/api/v1/documents/doc%2F1/deletion-request')
    assert.equal(calls[1].options.method, 'POST')
    assert.deepEqual(JSON.parse(calls[1].options.body), {
      source_snapshot_sha256: SNAPSHOT,
      reason: 'Rights holder request',
    })
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
  }
})

test('a late document response cannot replace the current document view', async () => {
  const loads = []
  const api = {
    getDeletionRequest(documentId) {
      let resolve
      const promise = new Promise((resolvePromise) => { resolve = resolvePromise })
      loads.push({ documentId, resolve })
      return promise
    },
    createDeletionRequest: async () => {
      throw new Error('not used')
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-a',
    document: {
      ...DOCUMENT,
      document_id: 'doc-a',
      pages: [],
      source_blocks: [],
      chunks: [],
    },
    canManage: false,
    api,
  })
  await flushPromises()
  assert.deepEqual(loads.map((load) => load.documentId), ['doc-a'])

  harness.update({
    documentId: 'doc-b',
    document: { ...DOCUMENT, document_id: 'doc-b' },
    canManage: false,
    api,
  })
  await flushPromises()
  assert.deepEqual(loads.map((load) => load.documentId), ['doc-a', 'doc-b'])

  loads[0].resolve(view({ documentStatus: 'late-document-a' }))
  await flushPromises()
  assert.doesNotMatch(textOf(harness.tree), /late-document-a/)

  loads[1].resolve(view({ documentStatus: 'current-document-b' }))
  await flushPromises()
  assert.match(textOf(harness.tree), /current-document-b/)
  assert.doesNotMatch(textOf(harness.tree), /late-document-a/)
  harness.unmount()
})

test('duplicate submits collapse to one request and an unmounted result is ignored', async () => {
  let resolveCreate
  const createCalls = []
  const api = {
    getDeletionRequest: async () => view(),
    createDeletionRequest: (documentId, payload) => {
      createCalls.push({ documentId, payload })
      return new Promise((resolve) => { resolveCreate = resolve })
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  ).props.onChange({ target: { value: 'Rights holder request' } })
  const form = findElement(harness.tree, (element) => element.type === 'form')
  assert.ok(form)
  form.props.onSubmit({ preventDefault() {} })
  form.props.onSubmit({ preventDefault() {} })
  assert.equal(createCalls.length, 1)

  harness.unmount()
  resolveCreate({
    request_id: 'request-1',
    document_id: 'doc-1',
    status: 'pending',
    requested_at: '2026-12-22T12:00:00+00:00',
    requested_by_user_id: 'user-1',
    source_snapshot_sha256: SNAPSHOT,
    page_count: 2,
    source_block_count: 1,
    chunk_count: 3,
    downstream_impact: 'unassessed',
  })
  await flushPromises()
  assert.equal(harness.unmountedUpdates, 0)
})

test('a 409 clears the stale preview and reloads the authorized view', async () => {
  const loadCalls = []
  const api = {
    getDeletionRequest(documentId) {
      loadCalls.push(documentId)
      if (loadCalls.length === 1) return Promise.resolve(view())
      return new Promise(() => {})
    },
    createDeletionRequest: async () => {
      const error = new Error('document source changed; reload the document before requesting deletion')
      error.status = 409
      throw error
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  ).props.onChange({ target: { value: 'Rights holder request' } })
  const form = findElement(harness.tree, (element) => element.type === 'form')
  assert.ok(form)
  form.props.onSubmit({ preventDefault() {} })
  await flushPromises()
  assert.equal(loadCalls.length, 2)
  assert.doesNotMatch(textOf(harness.tree), /当前来源版本/)
  assert.doesNotMatch(textOf(harness.tree), /已登记待审核请求/)
  assert.match(textOf(harness.tree), /正在读取删除请求/)
  harness.unmount()
})

test('the reason is trimmed before the 2000-character bound and NUL text is rejected', () => {
  assert.equal(
    buildDocumentDeletionRequestPayload({
      sourceSnapshotSha256: SNAPSHOT,
      reason: `  ${'x'.repeat(2_000)}  `,
    }).reason.length,
    2_000,
  )
  assert.throws(
    () => buildDocumentDeletionRequestPayload({
      sourceSnapshotSha256: SNAPSHOT,
      reason: 'Rights\u0000holder',
    }),
    /NUL/,
  )
})

test('a same-document detail refresh reloads and ignores the delayed old read', async () => {
  const loads = []
  const api = {
    getDeletionRequest(documentId) {
      let resolve
      const promise = new Promise((resolvePromise) => { resolve = resolvePromise })
      loads.push({ documentId, resolve })
      return promise
    },
    createDeletionRequest: async () => {
      throw new Error('not used')
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  assert.equal(loads.length, 1)

  const changedDetail = {
    ...DOCUMENT,
    pages: [
      { ...DOCUMENT.pages[0], text: 'OCR text changed', ocr_status: 'completed' },
      DOCUMENT.pages[1],
    ],
  }
  harness.update({
    documentId: 'doc-1',
    document: changedDetail,
    canManage: true,
    api,
  })
  await flushPromises()
  assert.equal(loads.length, 2)
  assert.equal(loads[1].documentId, 'doc-1')
  // The stale view is dropped while the same-document reload is pending.
  assert.match(textOf(harness.tree), /正在读取删除请求/)

  loads[0].resolve(view({ documentStatus: 'late-old-detail' }))
  await flushPromises()
  assert.doesNotMatch(textOf(harness.tree), /late-old-detail/)
  assert.match(textOf(harness.tree), /正在读取删除请求/)

  loads[1].resolve(view({ documentStatus: 'fresh-detail' }))
  await flushPromises()
  assert.match(textOf(harness.tree), /fresh-detail/)

  findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  ).props.onChange({ target: { value: 'Draft survives the refresh' } })
  harness.update({
    documentId: 'doc-1',
    document: {
      ...changedDetail,
      chunks: [{ sequence: 0, text_sha256: 'c'.repeat(64) }],
    },
    canManage: true,
    api,
  })
  await flushPromises()
  loads[2].resolve(view({ documentStatus: 'latest-detail' }))
  await flushPromises()
  const draft = findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  )
  // The same document keeps the draft while the stale view is invalidated.
  assert.equal(draft?.props.value, 'Draft survives the refresh')
  harness.unmount()
})

test('a submission settled after the detail changed cannot publish a stale receipt', async () => {
  let resolveCreate
  const api = {
    getDeletionRequest: async () => view(),
    createDeletionRequest: () => new Promise((resolve) => { resolveCreate = resolve }),
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  ).props.onChange({ target: { value: 'Rights holder request' } })
  findElement(harness.tree, (element) => element.type === 'form')
    .props.onSubmit({ preventDefault() {} })

  harness.update({
    documentId: 'doc-1',
    document: {
      ...DOCUMENT,
      chunks: [{ sequence: 0, text_sha256: 'b'.repeat(64) }],
    },
    canManage: true,
    api,
  })
  await flushPromises()

  resolveCreate({
    request_id: 'request-late',
    document_id: 'doc-1',
    status: 'pending',
    requested_at: '2026-12-22T12:00:00+00:00',
    requested_by_user_id: 'user-1',
    source_snapshot_sha256: SNAPSHOT,
    page_count: 2,
    source_block_count: 1,
    chunk_count: 3,
    downstream_impact: 'unassessed',
  })
  await flushPromises()
  assert.doesNotMatch(textOf(harness.tree), /已登记待审核请求/)
  assert.doesNotMatch(textOf(harness.tree), /request-late/)
  assert.ok(findElement(harness.tree, (element) => element.props?.text === '尚无请求'))
  harness.unmount()
})

test('a 409 keeps its failed feedback when the reload finds another pending request', async () => {
  const loadCalls = []
  const api = {
    getDeletionRequest(documentId) {
      loadCalls.push(documentId)
      if (loadCalls.length === 1) return Promise.resolve(view())
      return Promise.resolve(view({ request: pendingRequest({ request_id: 'other-request' }) }))
    },
    createDeletionRequest: async () => {
      const error = new Error('a different deletion request is already pending for this document')
      error.status = 409
      throw error
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  ).props.onChange({ target: { value: 'Rights holder request' } })
  findElement(harness.tree, (element) => element.type === 'form')
    .props.onSubmit({ preventDefault() {} })
  await flushPromises()

  assert.equal(loadCalls.length, 2)
  const failure = findElement(
    harness.tree,
    (element) => element.props?.title === '删除请求未登记',
  )
  assert.ok(failure)
  assert.match(failure.props.description, /已有待处理的删除请求/)
  assert.doesNotMatch(failure.props.description, /already pending/)
  assert.ok(findElement(harness.tree, (element) => element.props?.text === '待审核意向'))
  assert.match(textOf(harness.tree), /other-request/)
  // The form is gone because a request now exists, but the failure stays visible.
  assert.equal(findElement(harness.tree, (element) => element.type === 'form'), null)
  harness.unmount()
})

test('an ambiguous transport failure is reported as unknown and re-reads the view', async () => {
  const loadCalls = []
  const api = {
    getDeletionRequest(documentId) {
      loadCalls.push(documentId)
      return Promise.resolve(view())
    },
    createDeletionRequest: async () => {
      throw new Error('Failed to fetch')
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  findElement(
    harness.tree,
    (element) => typeof element.props?.onChange === 'function' && 'value' in element.props,
  ).props.onChange({ target: { value: 'Rights holder request' } })
  findElement(harness.tree, (element) => element.type === 'form')
    .props.onSubmit({ preventDefault() {} })
  await flushPromises()

  assert.equal(loadCalls.length, 2)
  const unknown = findElement(
    harness.tree,
    (element) => element.props?.title === '提交结果未知',
  )
  assert.ok(unknown)
  assert.match(unknown.props.description, /可能已在服务器登记/)
  assert.equal(
    findElement(harness.tree, (element) => element.props?.title === '删除请求未登记'),
    null,
  )
  harness.unmount()
})

test('only a successful empty read reports that no request exists', async () => {
  let resolveLoad
  let rejectLoad
  const api = {
    getDeletionRequest: () => new Promise((resolve, reject) => {
      resolveLoad = resolve
      rejectLoad = reject
    }),
    createDeletionRequest: async () => {
      throw new Error('not used')
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  // A pending read is an unknown state, not an empty one.
  assert.equal(findElement(harness.tree, (element) => element.props?.text === '尚无请求'), null)
  assert.ok(findElement(harness.tree, (element) => element.props?.text === '正在读取'))

  resolveLoad(view())
  await flushPromises()
  assert.ok(findElement(harness.tree, (element) => element.props?.text === '尚无请求'))

  harness.update({
    documentId: 'doc-1',
    document: { ...DOCUMENT, pages: [{ page_number: 1, text: 'changed' }] },
    canManage: true,
    api,
  })
  await flushPromises()
  rejectLoad(new Error('read failed'))
  await flushPromises()
  // A failed read is unknown too; it must not be presented as "no request".
  assert.equal(findElement(harness.tree, (element) => element.props?.text === '尚无请求'), null)
  assert.ok(findElement(harness.tree, (element) => element.props?.text === '状态未知'))
  const failure = findElement(
    harness.tree,
    (element) => element.props?.title === '删除请求不可用',
  )
  assert.ok(failure)
  assert.match(failure.props.description, /读取删除请求失败，请稍后重试/)
  assert.doesNotMatch(failure.props.description, /read failed/)
  harness.unmount()
})

test('an explicit same-content detail refresh re-reads intake state and keeps the draft', async () => {
  const loads = []
  const api = {
    getDeletionRequest(documentId) {
      loads.push(documentId)
      return Promise.resolve(view())
    },
    createDeletionRequest: async () => {
      throw new Error('not used')
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  assert.equal(loads.length, 1)
  reasonInput(harness).props.onChange({ target: { value: 'Draft survives an unchanged refresh' } })

  // The parent fetched the document again and the content is byte-identical.
  harness.update({ documentId: 'doc-1', document: { ...DOCUMENT }, canManage: true, api })
  await flushPromises()
  assert.equal(loads.length, 2)
  assert.equal(reasonInput(harness)?.props.value, 'Draft survives an unchanged refresh')
  harness.unmount()
})

test('a stale-source 409 keeps submission disabled until the document detail is refreshed', async () => {
  const loads = []
  const creates = []
  const snapshotA = 'a'.repeat(64)
  const snapshotB = 'b'.repeat(64)
  const api = {
    getDeletionRequest() {
      loads.push(loads.length)
      return Promise.resolve(loads.length === 1
        ? view({ snapshot: snapshotA })
        : view({
          snapshot: snapshotB,
          sourceSummary: { page_count: 3, source_block_count: 1, chunk_count: 3 },
        }))
    },
    createDeletionRequest(documentId, payload) {
      creates.push(payload)
      const error = new Error(
        'document source changed; reload the document before requesting deletion',
      )
      error.status = 409
      return Promise.reject(error)
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  reasonInput(harness).props.onChange({ target: { value: 'Rights holder request' } })
  submitForm(harness).props.onSubmit({ preventDefault() {} })
  await flushPromises()

  // The intake GET returned the new digest, but the summary on screen still
  // comes from the old document detail.
  assert.equal(loads.length, 2)
  assert.equal(submitButton(harness)?.props.disabled, true)
  assert.doesNotMatch(textOf(harness.tree), /2 页 · 1 个结构块 · 3 个片段/)
  assert.match(textOf(harness.tree), /文档详情已过期/)
  assert.ok(findElement(harness.tree, (element) => element.props?.title === '请重新核对删除请求'))
  // The form cannot send the new digest with the stale summary.
  submitForm(harness)?.props.onSubmit({ preventDefault() {} })
  assert.equal(creates.length, 1)

  const refreshedDocument = {
    ...DOCUMENT,
    pages: [...DOCUMENT.pages, { page_number: 3, text: 'New page after OCR' }],
  }
  harness.update({ documentId: 'doc-1', document: refreshedDocument, canManage: true, api })
  await flushPromises()
  assert.match(textOf(harness.tree), /3 页 · 1 个结构块 · 3 个片段/)
  assert.equal(submitButton(harness)?.props.disabled, false)
  // The failed feedback stays visible across the refresh reload.
  assert.ok(findElement(harness.tree, (element) => element.props?.title === '删除请求未登记'))
  submitForm(harness).props.onSubmit({ preventDefault() {} })
  assert.equal(creates.length, 2)
  assert.equal(creates[1].source_snapshot_sha256, snapshotB)
  harness.unmount()
})

test('a same-document refresh settles an in-flight POST without duplicates or an unowned receipt', async () => {
  const loads = []
  const creates = []
  let resolveCreate
  const api = {
    getDeletionRequest() {
      const call = deferred()
      loads.push(call)
      return call.promise
    },
    createDeletionRequest(documentId, payload) {
      creates.push(payload)
      return new Promise((resolve) => { resolveCreate = resolve })
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  loads[0].resolve(view())
  await flushPromises()
  reasonInput(harness).props.onChange({ target: { value: 'Rights holder request' } })
  submitForm(harness).props.onSubmit({ preventDefault() {} })
  assert.equal(creates.length, 1)

  // A same-document detail refresh arrives while the POST is unsettled.
  harness.update({
    documentId: 'doc-1',
    document: { ...DOCUMENT, chunks: [{ sequence: 0, text_sha256: 'b'.repeat(64) }] },
    canManage: true,
    api,
  })
  await flushPromises()
  assert.equal(loads.length, 2)
  // The refresh read is pending: unknown state, no form, no empty claim.
  assert.equal(submitForm(harness), null)
  assert.equal(findElement(harness.tree, (element) => element.props?.text === '尚无请求'), null)
  assert.ok(findElement(harness.tree, (element) => element.props?.text === '正在读取'))

  loads[1].resolve(view())
  await flushPromises()
  // The old mutation still owns the in-flight slot: no duplicate submit.
  assert.equal(submitButton(harness)?.props.disabled, true)
  submitForm(harness)?.props.onSubmit({ preventDefault() {} })
  assert.equal(creates.length, 1)

  resolveCreate({
    request_id: 'request-late',
    document_id: 'doc-1',
    status: 'pending',
    requested_at: '2026-12-22T12:00:00+00:00',
    requested_by_user_id: 'user-1',
    source_snapshot_sha256: SNAPSHOT,
    page_count: 2,
    source_block_count: 1,
    chunk_count: 3,
    downstream_impact: 'unassessed',
  })
  await flushPromises()
  // Settlement reconciles from a fresh read instead of publishing the receipt.
  assert.equal(loads.length, 3)
  assert.doesNotMatch(textOf(harness.tree), /已登记待审核请求/)
  loads[2].resolve(view({ request: pendingRequest({ request_id: 'reconciled-request' }) }))
  await flushPromises()
  assert.match(textOf(harness.tree), /reconciled-request/)
  assert.doesNotMatch(textOf(harness.tree), /request-late/)
  harness.unmount()
})

test('a stale POST after refresh requires another confirmation and uses the intake counts', async () => {
  const post = deferred()
  const snapshots = []
  const nextSnapshot = 'b'.repeat(64)
  let current = view()
  const api = {
    getDeletionRequest: async () => current,
    createDeletionRequest(_documentId, payload) {
      snapshots.push(payload.source_snapshot_sha256)
      return post.promise
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1', document: DOCUMENT, canManage: true, api,
  })
  await flushPromises()
  reasonInput(harness).props.onChange({ target: { value: 'Rights holder request' } })
  submitForm(harness).props.onSubmit({ preventDefault() {} })
  harness.update({ documentId: 'doc-1', document: { ...DOCUMENT }, canManage: true, api })
  await flushPromises()

  current = view({
    snapshot: nextSnapshot,
    sourceSummary: { page_count: 4, source_block_count: 5, chunk_count: 6 },
  })
  post.reject(Object.assign(new Error('document source changed'), { status: 409 }))
  await flushPromises()
  assert.equal(submitButton(harness).props.disabled, true)
  submitForm(harness).props.onSubmit({ preventDefault() {} })
  assert.deepEqual(snapshots, [SNAPSHOT])

  harness.update({ documentId: 'doc-1', document: { ...DOCUMENT }, canManage: true, api })
  await flushPromises()
  assert.match(textOf(harness.tree), /4 页 · 5 个结构块 · 6 个片段/)
  assert.doesNotMatch(textOf(harness.tree), /2 页 · 1 个结构块 · 3 个片段/)
  assert.equal(reasonInput(harness).props.value, 'Rights holder request')
  assert.equal(submitButton(harness).props.disabled, false)
  harness.unmount()
})

test('a late POST for a signed-out panel is discarded without a reconcile read', async () => {
  const loads = []
  let resolveCreate
  const api = {
    getDeletionRequest() {
      const call = deferred()
      loads.push(call)
      return call.promise
    },
    createDeletionRequest() {
      return new Promise((resolve) => { resolveCreate = resolve })
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  loads[0].resolve(view())
  await flushPromises()
  reasonInput(harness).props.onChange({ target: { value: 'Rights holder request' } })
  submitForm(harness).props.onSubmit({ preventDefault() {} })

  harness.update({ documentId: '', document: undefined, canManage: true, api })
  await flushPromises()
  resolveCreate({
    request_id: 'request-signed-out',
    document_id: 'doc-1',
    status: 'pending',
    requested_at: '2026-12-22T12:00:00+00:00',
    requested_by_user_id: 'user-1',
    source_snapshot_sha256: SNAPSHOT,
    page_count: 2,
    source_block_count: 1,
    chunk_count: 3,
    downstream_impact: 'unassessed',
  })
  await flushPromises()
  assert.doesNotMatch(textOf(harness.tree), /已登记待审核请求/)
  assert.doesNotMatch(textOf(harness.tree), /request-signed-out/)
  assert.equal(loads.length, 1)
  harness.unmount()
})

test('a late POST for a previous document is discarded without a reconcile read', async () => {
  const loads = []
  let resolveCreate
  const api = {
    getDeletionRequest() {
      const call = deferred()
      loads.push(call)
      return call.promise
    },
    createDeletionRequest() {
      return new Promise((resolve) => { resolveCreate = resolve })
    },
  }
  const harness = createHookHarness(DocumentDeletionRequest, {
    documentId: 'doc-1',
    document: DOCUMENT,
    canManage: true,
    api,
  })
  await flushPromises()
  loads[0].resolve(view())
  await flushPromises()
  reasonInput(harness).props.onChange({ target: { value: 'Rights holder request' } })
  submitForm(harness).props.onSubmit({ preventDefault() {} })

  harness.update({
    documentId: 'doc-2',
    document: { ...DOCUMENT, document_id: 'doc-2' },
    canManage: true,
    api,
  })
  await flushPromises()
  assert.equal(loads.length, 2)
  resolveCreate({
    request_id: 'request-other-document',
    document_id: 'doc-1',
    status: 'pending',
    requested_at: '2026-12-22T12:00:00+00:00',
    requested_by_user_id: 'user-1',
    source_snapshot_sha256: SNAPSHOT,
    page_count: 2,
    source_block_count: 1,
    chunk_count: 3,
    downstream_impact: 'unassessed',
  })
  await flushPromises()
  assert.doesNotMatch(textOf(harness.tree), /已登记待审核请求/)
  assert.doesNotMatch(textOf(harness.tree), /request-other-document/)
  // No reconcile read for the previous document's mutation.
  assert.equal(loads.length, 2)
  loads[1].resolve(view({ documentId: 'doc-2', documentStatus: 'current-document-2' }))
  await flushPromises()
  assert.match(textOf(harness.tree), /current-document-2/)
  harness.unmount()
})
