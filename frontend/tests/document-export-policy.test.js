import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { documentsApi } from '../src/api.js'

let vite
let DocumentExportPolicy
let EXPORT_REVOCATION_WARNING
let buildDocumentExportPolicyUpdate
let canManageDocumentExportPolicy
let needsExportRevocationWarning

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    server: { middlewareMode: true, watch: null },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    DocumentExportPolicy,
    EXPORT_REVOCATION_WARNING,
    buildDocumentExportPolicyUpdate,
    canManageDocumentExportPolicy,
    needsExportRevocationWarning,
  } = await vite.ssrLoadModule('/src/DocumentExportPolicy.jsx'))
})

after(async () => {
  await vite?.close()
})

test('validates export policy reason and produces the exact backend update payload', () => {
  assert.deepEqual(buildDocumentExportPolicyUpdate({
    exportEnabled: false,
    reason: '  Rights withdrawal  ',
  }), {
    export_enabled: false,
    reason: 'Rights withdrawal',
  })
  assert.throws(() => buildDocumentExportPolicyUpdate({
    exportEnabled: false, reason: '   ',
  }), /原因/)
  assert.throws(() => buildDocumentExportPolicyUpdate({
    exportEnabled: 'false', reason: 'wrong type',
  }), /布尔/)
  assert.throws(() => buildDocumentExportPolicyUpdate({
    exportEnabled: true, reason: 'x'.repeat(2_001),
  }), /2000/)
})

test('only data and system admins can manage document export policy', () => {
  assert.equal(canManageDocumentExportPolicy(['data_admin']), true)
  assert.equal(canManageDocumentExportPolicy(['system_admin']), true)
  assert.equal(canManageDocumentExportPolicy(['data_preparer']), false)
  assert.equal(canManageDocumentExportPolicy(['reviewer', 'read_only']), false)
  assert.equal(canManageDocumentExportPolicy(null), false)
})

test('warns about revocation only when disabling a currently export-enabled source', () => {
  assert.equal(needsExportRevocationWarning({ export_enabled: true }, false), true)
  assert.equal(needsExportRevocationWarning({ export_enabled: true }, true), false)
  assert.equal(needsExportRevocationWarning({ export_enabled: false }, true), false)
  assert.equal(needsExportRevocationWarning(null, false), false)
})

test('non-admin users see scoped policy details without mutation controls', () => {
  const html = renderToStaticMarkup(React.createElement(DocumentExportPolicy, {
    document: { document_id: 'doc-1', title: 'Field manual' },
    initialPolicy: {
      document_id: 'doc-1',
      export_enabled: false,
      reason: 'Rights request',
      updated_by: 'admin-1',
      updated_at: '2026-12-21T10:00:00+00:00',
    },
    canManage: false,
  }))
  assert.match(html, /导出策略/)
  assert.match(html, /禁止导出/)
  assert.match(html, /Rights request/)
  assert.match(html, /只读/)
  assert.doesNotMatch(html, /type="checkbox"/)
  assert.doesNotMatch(html, /保存导出策略/)
  assert.doesNotMatch(html, /修改原因/)
})

test('policy metadata uses the shared full local timestamp and keeps invalid values visible', () => {
  const updatedAt = new Date(2026, 11, 22, 14, 5, 9).toISOString()
  const html = renderToStaticMarkup(React.createElement(DocumentExportPolicy, {
    documentId: 'doc-1',
    document: { title: 'Field manual' },
    initialPolicy: {
      document_id: 'doc-1',
      export_enabled: true,
      reason: 'exports enabled by default',
      updated_by: 'admin-1',
      updated_at: updatedAt,
    },
    canManage: false,
  }))
  assert.match(html, /更新人 admin-1 · 2026年12月22日 14:05:09/)

  const invalidHtml = renderToStaticMarkup(React.createElement(DocumentExportPolicy, {
    documentId: 'doc-1',
    document: { title: 'Field manual' },
    initialPolicy: {
      document_id: 'doc-1',
      export_enabled: true,
      reason: 'exports enabled by default',
      updated_by: 'admin-1',
      updated_at: 'not-a-date',
    },
    canManage: false,
  }))
  assert.match(invalidHtml, /not-a-date/)
  assert.doesNotMatch(invalidHtml, /Invalid Date/)
})

test('admins see compact reason, enablement, and revocation warning controls', () => {
  const html = renderToStaticMarkup(React.createElement(DocumentExportPolicy, {
    documentId: 'doc-1',
    document: { title: 'Field manual' },
    initialPolicy: {
      document_id: 'doc-1',
      export_enabled: true,
      reason: 'exports enabled by default',
    },
    canManage: true,
  }))
  assert.match(html, /允许导出/)
  assert.match(html, /type="checkbox"/)
  assert.match(html, /修改原因（必填）/)
  assert.match(html, /保存导出策略/)
  assert.match(html, new RegExp(EXPORT_REVOCATION_WARNING.slice(0, 8)))
  assert.match(html, /重新启用不会恢复/)
})

test('document API reads and updates the source export policy endpoint', async () => {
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
      status: 200,
      json: async () => ({ document_id: 'doc-1', export_enabled: false, reason: 'Rights' }),
    }
  }
  try {
    const read = await documentsApi.getExportPolicy('doc/1')
    assert.equal(read.document_id, 'doc-1')
    await documentsApi.updateExportPolicy('doc/1', {
      export_enabled: false,
      reason: 'Rights withdrawal',
    })
    assert.equal(calls[0].url, '/api/v1/documents/doc%2F1/export-policy')
    assert.equal(calls[0].options.headers.Authorization, 'Bearer token-1')
    assert.equal(calls[1].url, '/api/v1/documents/doc%2F1/export-policy')
    assert.equal(calls[1].options.method, 'PUT')
    assert.deepEqual(JSON.parse(calls[1].options.body), {
      export_enabled: false,
      reason: 'Rights withdrawal',
    })
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
  }
})
