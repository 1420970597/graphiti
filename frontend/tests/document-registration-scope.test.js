import { workspaceSource } from './helpers/app-source.js'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { documentsApi } from '../src/api.js'
import { FakeXMLHttpRequest } from './helpers/fake-xhr.js'

let vite
let DocumentRegistrationScopeFields
let DOCUMENT_CORPUS_ID_REQUIRED_ERROR
let DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR
let buildDocumentUploadMetadata
let validateDocumentUploadScopes

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'document-registration-scope-test-entrypoint',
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
    DocumentRegistrationScopeFields,
    DOCUMENT_CORPUS_ID_REQUIRED_ERROR,
    DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR,
    buildDocumentUploadMetadata,
    validateDocumentUploadScopes,
  } = await vite.ssrLoadModule('/src/main.jsx'))
})

after(async () => {
  await vite?.close()
})

const mainSource = workspaceSource

function renderScopeFields(props = {}) {
  return renderToStaticMarkup(React.createElement(DocumentRegistrationScopeFields, {
    corpusIdError: '',
    graphScopeIdError: '',
    corpusIdInputRef: null,
    graphScopeIdInputRef: null,
    onCorpusIdChange: () => {},
    onGraphScopeIdChange: () => {},
    onScopeInvalid: () => {},
    ...props,
  }))
}

function formData(values) {
  return { get: (key) => values[key] ?? null }
}

function scopeInput(markup, name) {
  return markup.match(new RegExp(`<input\\b[^>]*name="${name}"[^>]*>`))?.[0] ?? ''
}

test('document registration scope fields are required and have no silent default value', () => {
  const markup = renderScopeFields()
  const corpusInput = scopeInput(markup, 'corpus_id')
  const graphScopeInput = scopeInput(markup, 'group_id')

  assert.ok(corpusInput, 'corpus_id input should render')
  assert.ok(graphScopeInput, 'group_id input should render')
  assert.match(corpusInput, /\brequired=""/)
  assert.match(graphScopeInput, /\brequired=""/)
  // Native maxlength counts UTF-16 units, so it is twice the 200-code-point
  // server bound and never blocks a valid astral-character scope.
  assert.match(corpusInput, /\bmaxLength="400"/)
  assert.match(graphScopeInput, /\bmaxLength="400"/)
  assert.doesNotMatch(corpusInput, /\bvalue="/)
  assert.doesNotMatch(graphScopeInput, /\bvalue="/)
  assert.doesNotMatch(markup, /public-books/)
  assert.match(markup, /<label\b[^>]*for="([^"]+)"[^>]*>语料库 ID<\/label>/)
  assert.match(markup, /<label\b[^>]*for="([^"]+)"[^>]*>图谱范围 ID<\/label>/)
})

test('document registration scope fields expose visible accessible validation errors', () => {
  const markup = renderScopeFields({
    corpusIdError: DOCUMENT_CORPUS_ID_REQUIRED_ERROR,
    graphScopeIdError: DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR,
  })
  for (const [name, label, error] of [
    ['corpus_id', '语料库 ID', DOCUMENT_CORPUS_ID_REQUIRED_ERROR],
    ['group_id', '图谱范围 ID', DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR],
  ]) {
    const input = scopeInput(markup, name)
    const inputId = input.match(/\bid="([^"]+)"/)?.[1]
    const describedBy = input.match(/\baria-describedby="([^"]+)"/)?.[1]

    assert.ok(inputId, `${name} should have an id`)
    assert.equal(input.includes('aria-invalid="true"'), true)
    assert.ok(describedBy, `${name} should describe its error`)
    assert.match(markup, new RegExp(`<label\\b[^>]*for="${inputId}"[^>]*>${label}</label>`))
    assert.match(markup, new RegExp(`<span id="${describedBy}" class="field-error" role="alert">${error}</span>`))
  }
  assert.match(markup, /class="[^"]*openui-input-error[^"]*"/)
  assert.match(markup, /语料库 ID/)
  assert.match(markup, /图谱范围 ID/)
})

test('blank and whitespace-only document scopes fail validation after normalization', () => {
  const cases = [
    [{ corpus_id: '', group_id: 'graph-a' }, { corpus_id: DOCUMENT_CORPUS_ID_REQUIRED_ERROR }],
    [{ corpus_id: ' \t\n ', group_id: 'graph-a' }, { corpus_id: DOCUMENT_CORPUS_ID_REQUIRED_ERROR }],
    [{ corpus_id: 'corpus-a', group_id: '   ' }, { group_id: DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR }],
    [{ corpus_id: ' corpus-a ', group_id: '' }, { group_id: DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR }],
    [{ corpus_id: '', group_id: '' }, {
      corpus_id: DOCUMENT_CORPUS_ID_REQUIRED_ERROR,
      group_id: DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR,
    }],
    [{ corpus_id: '  ', group_id: '\t' }, {
      corpus_id: DOCUMENT_CORPUS_ID_REQUIRED_ERROR,
      group_id: DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR,
    }],
  ]
  for (const [values, expectedErrors] of cases) {
    const metadata = buildDocumentUploadMetadata(formData(values))
    assert.deepEqual(validateDocumentUploadScopes(metadata), expectedErrors)
  }
  assert.deepEqual(validateDocumentUploadScopes(null), {
    corpus_id: DOCUMENT_CORPUS_ID_REQUIRED_ERROR,
    group_id: DOCUMENT_GRAPH_SCOPE_ID_REQUIRED_ERROR,
  })
})

test('document scopes accept 200 astral code points and reject 201', () => {
  const emoji = '😀'
  assert.deepEqual(
    validateDocumentUploadScopes({ corpus_id: emoji.repeat(200), group_id: emoji.repeat(200) }),
    {},
  )
  const errors = validateDocumentUploadScopes({
    corpus_id: emoji.repeat(201),
    group_id: emoji.repeat(201),
  })
  assert.match(errors.corpus_id, /语料库 ID 最多 200 个字符，当前 201 个字符/)
  assert.match(errors.group_id, /图谱范围 ID 最多 200 个字符，当前 201 个字符/)
})

test('independently specified scopes and existing upload metadata are preserved and normalized', async () => {
  const values = {
    title: '  Field manual  ',
    author: ' Staff college ',
    source_url: ' https://sources.example/book ',
    authorization_note: ' Authorized for offline training. ',
    usage_note: ' Evaluation only. ',
    corpus_id: ' corpus-alpha ',
    group_id: ' graph-beta ',
    chunk_min_characters: '800',
    chunk_max_characters: '4000',
    chunk_overlap_characters: '400',
    chunking_strategy_version: ' recursive-sentence-first-v1 ',
  }
  const metadata = buildDocumentUploadMetadata(formData(values))
  assert.deepEqual(validateDocumentUploadScopes(metadata), {})
  assert.equal(metadata.corpus_id, 'corpus-alpha')
  assert.equal(metadata.group_id, 'graph-beta')
  assert.notEqual(metadata.corpus_id, metadata.group_id)
  assert.equal(metadata.title, 'Field manual')
  assert.equal(metadata.author, 'Staff college')
  assert.equal(metadata.source_url, 'https://sources.example/book')
  assert.equal(metadata.authorization_note, 'Authorized for offline training.')
  assert.equal(metadata.usage_note, 'Evaluation only.')
  assert.equal(metadata.chunking_strategy_version, 'recursive-sentence-first-v1')

  const previousSessionStorage = globalThis.sessionStorage
  const previousXhr = globalThis.XMLHttpRequest
  globalThis.sessionStorage = {
    getItem: (key) => (key === 'graphitiBusinessToken' ? 'token-1' : null),
  }
  globalThis.XMLHttpRequest = FakeXMLHttpRequest
  FakeXMLHttpRequest.reset()
  try {
    const pending = documentsApi.upload(
      new Blob(['hello'], { type: 'text/plain' }),
      metadata,
    )
    const [xhr] = FakeXMLHttpRequest.instances
    assert.equal(xhr.method, 'POST')
    assert.equal(xhr.url, '/api/v1/documents')
    assert.equal(new URL(xhr.url, 'http://localhost').search, '')
    assert.ok(xhr.body instanceof FormData)
    assert.ok(xhr.body.get('file') instanceof Blob)
    assert.equal(xhr.body.get('corpus_id'), 'corpus-alpha')
    assert.equal(xhr.body.get('group_id'), 'graph-beta')
    assert.equal(xhr.body.get('title'), 'Field manual')
    assert.equal(xhr.body.get('author'), 'Staff college')
    assert.equal(xhr.body.get('source_url'), 'https://sources.example/book')
    assert.equal(xhr.body.get('authorization_note'), 'Authorized for offline training.')
    assert.equal(xhr.body.get('usage_note'), 'Evaluation only.')
    assert.equal(xhr.body.get('chunk_min_characters'), '800')
    assert.equal(xhr.body.get('chunk_max_characters'), '4000')
    assert.equal(xhr.body.get('chunk_overlap_characters'), '400')
    assert.equal(xhr.body.get('chunking_strategy_version'), 'recursive-sentence-first-v1')
    xhr.respond({
      status: 201,
      body: {
        document_id: 'doc-1',
        file_name: 'book.txt',
        chunk_count: 1,
        corpus_id: 'corpus-alpha',
        group_id: 'graph-beta',
      },
    })
    const result = await pending
    assert.equal(result.document_id, 'doc-1')
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.XMLHttpRequest = previousXhr
    FakeXMLHttpRequest.reset()
  }
})

test('document upload validates required scopes before any upload request and preserves other defaults', () => {
  const uploadStart = mainSource.indexOf('async function uploadDocument(event)')
  const uploadEnd = mainSource.indexOf('async function enrichPages(', uploadStart)
  assert.notEqual(uploadStart, -1)
  assert.notEqual(uploadEnd, -1)
  const uploadBody = mainSource.slice(uploadStart, uploadEnd)
  const validationIndex = uploadBody.indexOf('validateDocumentUploadScopes(metadata)')
  const requestIndex = uploadBody.indexOf('documentsApi.upload(')
  assert.notEqual(validationIndex, -1)
  assert.ok(requestIndex > validationIndex)
  assert.match(
    uploadBody.slice(validationIndex, requestIndex),
    /if \(scopeErrors\.corpus_id \|\| scopeErrors\.group_id\) \{[\s\S]*?setDocumentError\(''\)[\s\S]*?return\s*\}/,
  )
  assert.match(uploadBody.slice(validationIndex, requestIndex), /setDocumentCorpusIdError\(scopeErrors\.corpus_id \?\? ''\)/)
  assert.match(uploadBody.slice(validationIndex, requestIndex), /setDocumentGraphScopeIdError\(scopeErrors\.group_id \?\? ''\)/)
  assert.match(uploadBody, /setDocumentCorpus\(metadata\.corpus_id\)/)
  assert.match(uploadBody, /setDocumentCorpusInput\(metadata\.corpus_id\)/)
  assert.match(mainSource, /name="graph_scope" required maxLength=\{nativeMaxLength\(GRAPH_SCOPE_MAX_LENGTH\)\} defaultValue="public-books"/)
  assert.doesNotMatch(mainSource, /defaultValue=\{documentCorpus \|\| 'public-books'\}/)
})

test('document registration error handlers clear on nonblank input and reset when opening the dialog', () => {
  assert.match(
    mainSource,
    /function openDocumentDialog\(\) \{[\s\S]*?setDocumentCorpusIdError\(''\)[\s\S]*?setDocumentGraphScopeIdError\(''\)/,
  )
  assert.match(
    mainSource,
    /function handleDocumentCorpusIdChange\(event\) \{\s*if \(documentCorpusIdError && event\.target\.value\.trim\(\)\) setDocumentCorpusIdError\(''\)/s,
  )
  assert.match(
    mainSource,
    /function handleDocumentGraphScopeIdChange\(event\) \{\s*if \(documentGraphScopeIdError && event\.target\.value\.trim\(\)\) setDocumentGraphScopeIdError\(''\)/s,
  )
})
