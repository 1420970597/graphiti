import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import { createServer } from 'vite'
import {
  DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES,
  formatDocumentFileSize,
  normalizeDocumentMaxBytes,
} from '../src/document-formats.js'

let vite
let documentFileSizeError
let documentUploadButtonLabel
let documentUploadPercent
let documentUploadProgressLabel

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'document-upload-progress-test-entrypoint',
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
    documentFileSizeError,
    documentUploadButtonLabel,
    documentUploadPercent,
    documentUploadProgressLabel,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = workspaceSource

function sourceBetween(startMarker, endMarker) {
  const start = mainSource.indexOf(startMarker)
  assert.notEqual(start, -1, startMarker)
  const end = mainSource.indexOf(endMarker, start)
  assert.notEqual(end, -1, endMarker)
  return mainSource.slice(start, end)
}

test('the file size pre-check reads only file.size and never allocates file content', () => {
  const reads = []
  const oversized = {
    size: DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES + 1,
    slice() { reads.push('slice'); throw new Error('must not read file content') },
    text() { reads.push('text'); throw new Error('must not read file content') },
    arrayBuffer() { reads.push('arrayBuffer'); throw new Error('must not read file content') },
    stream() { reads.push('stream'); throw new Error('must not read file content') },
  }

  const message = documentFileSizeError(oversized)
  assert.match(message, /超过上限/)
  assert.match(message, /512 MiB/)
  assert.deepEqual(reads, [])
  assert.equal(documentFileSizeError({ size: DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES }), '')
  assert.equal(documentFileSizeError({ size: 1024 }, DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES), '')
  assert.equal(documentFileSizeError({ size: 2048 }, 1024), documentFileSizeError({ size: 2048 }, 1024))
  assert.match(documentFileSizeError({ size: 2048 }, 1024), /2 KiB/)
  assert.match(documentFileSizeError({ size: 2048 }, 1024), /1 KiB/)
  assert.equal(documentFileSizeError(null), '')
})

test('the upload limit comes from the server formats response with a documented fallback', () => {
  assert.equal(normalizeDocumentMaxBytes(1024), 1024)
  assert.equal(normalizeDocumentMaxBytes(undefined), DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
  assert.equal(normalizeDocumentMaxBytes('1024'), DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
  assert.equal(normalizeDocumentMaxBytes(0), DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
  assert.equal(normalizeDocumentMaxBytes(-1), DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES)
  assert.equal(formatDocumentFileSize(DEFAULT_DOCUMENT_UPLOAD_MAX_BYTES), '512 MiB')
  assert.equal(formatDocumentFileSize(1536), '1.5 KiB')
  assert.equal(formatDocumentFileSize(17), '17 B')
  assert.equal(formatDocumentFileSize(Number.NaN), '')
})

test('progress labels distinguish network sending from server processing', () => {
  assert.equal(documentUploadPercent(null), null)
  assert.equal(documentUploadPercent({ phase: 'upload', loaded: 25, total: 100 }), 25)
  assert.equal(documentUploadPercent({ phase: 'upload', loaded: 250, total: 100 }), 100)
  assert.equal(documentUploadPercent({ phase: 'upload', loaded: 25, total: null }), null)
  assert.equal(documentUploadPercent({ phase: 'processing', loaded: 100, total: 100 }), null)

  assert.equal(
    documentUploadProgressLabel({ phase: 'upload', loaded: 25, total: 100 }),
    '正在发送文件… 25%',
  )
  assert.equal(
    documentUploadProgressLabel({ phase: 'upload', loaded: 25, total: null }),
    '正在发送文件…',
  )
  const processingLabel = documentUploadProgressLabel({ phase: 'processing', loaded: 100, total: 100 })
  assert.match(processingLabel, /服务器正在解析与登记/)
  assert.match(processingLabel, /不会回滚/)
  assert.doesNotMatch(processingLabel, /已回滚/)

  assert.equal(documentUploadButtonLabel({ phase: 'upload', loaded: 25, total: 100 }), '上传中 25%…')
  assert.equal(documentUploadButtonLabel({ phase: 'upload', loaded: 25, total: null }), '上传中…')
  assert.equal(documentUploadButtonLabel({ phase: 'processing', loaded: 100, total: 100 }), '服务器处理中…')
  assert.equal(documentUploadButtonLabel(null), '上传中…')
})

test('the registration form wires the size hint, progress, cancel, and stale-response guards', () => {
  const uploadBody = sourceBetween('async function uploadDocument(event)', 'async function enrichPages(')

  assert.match(
    mainSource,
    /setDocumentMaxBytes\(normalizeDocumentMaxBytes\(response\?\.max_file_bytes\)\)/,
  )
  assert.match(mainSource, /单文件上限 \{formatDocumentFileSize\(documentMaxBytes\)\}/)
  assert.match(
    mainSource,
    /<Input name="file" type="file"[^>]*onChange=\{handleDocumentFileChange\}/,
  )
  assert.match(
    mainSource,
    /function handleDocumentFileChange\(event\) \{[\s\S]*?setDocumentError\(documentFileSizeError\(file, documentMaxBytes\)\)/,
  )
  assert.match(uploadBody, /const sizeError = documentFileSizeError\(file, documentMaxBytes\)[\s\S]*?setDocumentError\(sizeError\)[\s\S]*?return/)
  assert.ok(uploadBody.indexOf('documentFileSizeError(file, documentMaxBytes)')
    < uploadBody.indexOf('documentsApi.upload('))

  assert.match(uploadBody, /documentUploadRequest\.current = requestId/)
  assert.match(uploadBody, /new AbortController\(\)/)
  assert.match(
    uploadBody,
    /documentUploadRequest\.current === requestId && sessionEpoch\.current === epoch/,
  )
  assert.match(uploadBody, /documentsApi\.upload\(file, metadata, \{[\s\S]*?signal: controller\.signal,[\s\S]*?onProgress: \(progress\) => \{[\s\S]*?if \(isCurrentUpload\(\)\) setDocumentUploadProgress\(progress\)/)
  assert.match(uploadBody, /if \(!isCurrentUpload\(\)\) return[\s\S]*?setDocumentDialogOpen\(false\)/)
  assert.match(uploadBody, /if \(!isAbortError\(error\)\) setDocumentError\(formatUserFacingError\(error, \{ prefix: '文档登记失败' \}\)\)/)

  const cancelBody = sourceBetween('function cancelDocumentUpload()', 'async function uploadDocument(event)')
  assert.match(cancelBody, /documentUploadRequest\.current \+= 1/)
  assert.match(cancelBody, /controller\?\.abort\(\)/)
  assert.match(cancelBody, /setDocumentSaving\(false\)/)
  assert.match(cancelBody, /setDocumentUploadProgress\(null\)/)

  const invalidateBody = sourceBetween('function invalidateSessionRequests()', 'function resetPrivateWorkspaceState()')
  assert.match(invalidateBody, /documentUploadRequest\.current \+= 1/)
  assert.match(invalidateBody, /documentUploadController\.current\?\.abort\(\)/)

  assert.match(mainSource, /title=\{documentUploadProgress\.phase === 'processing' \? '服务器处理中' : '正在上传'\}/)
  assert.match(mainSource, /onClick=\{cancelDocumentUpload\}>取消上传/)
  assert.match(mainSource, /closeDisabled=\{documentSaving\}/)
})
