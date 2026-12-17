import test from 'node:test'
import assert from 'node:assert/strict'
import {
  isSupportedDocumentFileName,
  normalizeSupportedExtensions,
} from '../src/document-formats.js'

test('normalizes the server-provided extension list', () => {
  assert.deepEqual(
    normalizeSupportedExtensions([' .PDF ', '.custom', '.custom', 'invalid', '.UPPER'] ),
    ['.custom', '.pdf', '.upper'],
  )
  assert.deepEqual(normalizeSupportedExtensions(null), [])
})

test('matches filenames against runtime-registered extensions', () => {
  const extensions = ['.pdf', '.custom']
  assert.equal(isSupportedDocumentFileName('folder/source.CUSTOM', extensions), true)
  assert.equal(isSupportedDocumentFileName('source.pdf', extensions), true)
  assert.equal(isSupportedDocumentFileName('source.docx', extensions), false)
  assert.equal(isSupportedDocumentFileName('.custom', extensions), false)
  assert.equal(isSupportedDocumentFileName('source', extensions), false)
})
