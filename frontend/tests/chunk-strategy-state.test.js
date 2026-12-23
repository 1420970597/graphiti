import assert from 'node:assert/strict'
import test from 'node:test'
import { documentsApi } from '../src/api.js'
import {
  CHUNK_STRATEGY_OPTIONS,
  CHUNK_STRATEGY_VERSIONS,
  DEFAULT_CHUNK_STRATEGY_VERSION,
  LEGACY_CHUNK_STRATEGY_VERSION,
  buildChunkProfileApplyPayload,
  buildChunkProfileRequest,
  chunkProfileRequestKey,
  createChunkPreviewContext,
  isCurrentChunkProfileRequest,
  isValidChunkPreviewResponse,
  normalizeChunkStrategyVersion,
  parseChunkProfileForm,
  preserveChunkProfileWrite,
  resolveInitialChunkStrategyVersion,
} from '../src/chunkProfileState.js'

const SOURCE_HASH = 'a'.repeat(64)
const PREVIEW_HASH = 'b'.repeat(64)
const SCOPE = {
  documentId: 'doc-1',
  corpusId: 'corpus-1',
  groupId: 'group-1',
}
const BASE_FORM = {
  chunking_strategy_version: 'recursive-sentence-first-v1',
  chunk_min_characters: '120',
  chunk_max_characters: '1200',
  chunk_overlap_characters: '60',
}

function validPreview(overrides = {}) {
  return {
    chunking_strategy_version: 'recursive-sentence-first-v1',
    chunk_min_characters: 120,
    chunk_max_characters: 1200,
    chunk_overlap_characters: 60,
    source_blocks_sha256: SOURCE_HASH,
    preview_sha256: PREVIEW_HASH,
    chunks: [],
    ...overrides,
  }
}

function validChunk(index, overrides = {}) {
  return {
    chunk_id: `corpus-1:doc-1:${index}`,
    document_id: 'doc-1',
    corpus_id: 'corpus-1',
    group_id: 'group-1',
    chunking_strategy_version: 'recursive-sentence-first-v1',
    sequence: index,
    text: `chunk ${index}`,
    ...overrides,
  }
}

test('chunk strategy choices distinguish boundary priorities without legacy input', () => {
  assert.deepEqual(CHUNK_STRATEGY_VERSIONS, [
    'recursive-boundaries-v3',
    'recursive-sentence-first-v2',
    'recursive-boundaries-v2',
    'recursive-sentence-first-v1',
  ])
  assert.equal(DEFAULT_CHUNK_STRATEGY_VERSION, 'recursive-boundaries-v3')
  assert.equal(LEGACY_CHUNK_STRATEGY_VERSION, 'unversioned-legacy')
  assert.deepEqual(CHUNK_STRATEGY_OPTIONS.map((option) => option.value), CHUNK_STRATEGY_VERSIONS)
  const labels = CHUNK_STRATEGY_OPTIONS.map((option) => option.label).join('\n')
  assert.match(labels, /换行优先/)
  assert.match(labels, /句末优先/)
  assert.doesNotMatch(labels, /原版/)
  assert.match(labels, /段落\s*→\s*换行\s*→\s*句末/)
  assert.match(labels, /段落\s*→\s*句末\s*→\s*换行/)
  assert.doesNotMatch(labels, /准确|最佳|更准|推荐/)
  assert.ok(CHUNK_STRATEGY_OPTIONS.every((option) => (
    !option.value.includes(LEGACY_CHUNK_STRATEGY_VERSION)
  )))

  assert.equal(resolveInitialChunkStrategyVersion('recursive-boundaries-v2'), 'recursive-boundaries-v2')
  assert.equal(
    resolveInitialChunkStrategyVersion(' recursive-sentence-first-v1 '),
    'recursive-sentence-first-v1',
  )
  assert.equal(resolveInitialChunkStrategyVersion(LEGACY_CHUNK_STRATEGY_VERSION), DEFAULT_CHUNK_STRATEGY_VERSION)
  assert.equal(resolveInitialChunkStrategyVersion(''), DEFAULT_CHUNK_STRATEGY_VERSION)
  assert.equal(resolveInitialChunkStrategyVersion(undefined), DEFAULT_CHUNK_STRATEGY_VERSION)
  assert.equal(resolveInitialChunkStrategyVersion(2), DEFAULT_CHUNK_STRATEGY_VERSION)

  assert.equal(normalizeChunkStrategyVersion(' recursive-sentence-first-v1 '), 'recursive-sentence-first-v1')
  assert.equal(normalizeChunkStrategyVersion(LEGACY_CHUNK_STRATEGY_VERSION), DEFAULT_CHUNK_STRATEGY_VERSION)
  assert.equal(normalizeChunkStrategyVersion(null), DEFAULT_CHUNK_STRATEGY_VERSION)
})

test('profile request parsing keeps the strategy version as a string and rejects legacy or numeric coercion', () => {
  const request = buildChunkProfileRequest(BASE_FORM)
  assert.deepEqual(request, {
    chunking_strategy_version: 'recursive-sentence-first-v1',
    chunk_min_characters: 120,
    chunk_max_characters: 1200,
    chunk_overlap_characters: 60,
  })
  assert.equal(typeof request.chunking_strategy_version, 'string')
  assert.deepEqual(parseChunkProfileForm(request), request)

  assert.equal(
    buildChunkProfileRequest({ ...BASE_FORM, chunking_strategy_version: LEGACY_CHUNK_STRATEGY_VERSION }),
    null,
  )
  assert.equal(buildChunkProfileRequest({ ...BASE_FORM, chunking_strategy_version: '' }), null)
  assert.equal(buildChunkProfileRequest({ ...BASE_FORM, chunk_min_characters: '12x' }), null)
  assert.equal(buildChunkProfileRequest({ ...BASE_FORM, chunk_max_characters: '' }), null)
  assert.equal(buildChunkProfileRequest({ ...BASE_FORM, chunk_overlap_characters: '1200' }), null)
  assert.equal(buildChunkProfileRequest({ ...BASE_FORM, chunk_max_characters: '255' }), null)
  assert.equal(buildChunkProfileRequest({ ...BASE_FORM, chunk_overlap_characters: '-1' }), null)

  const defaultKey = chunkProfileRequestKey({ ...BASE_FORM, chunking_strategy_version: DEFAULT_CHUNK_STRATEGY_VERSION })
  const sentenceKey = chunkProfileRequestKey(BASE_FORM)
  assert.notEqual(defaultKey, sentenceKey)
  assert.match(sentenceKey, /recursive-sentence-first-v1/)
  assert.notEqual(sentenceKey, chunkProfileRequestKey({ ...BASE_FORM, chunk_max_characters: '1300' }))
  assert.equal(chunkProfileRequestKey({ ...BASE_FORM, chunking_strategy_version: LEGACY_CHUNK_STRATEGY_VERSION }), '')
})

test('preview responses must match requested version, numeric values, and signatures', () => {
  const request = buildChunkProfileRequest(BASE_FORM)
  assert.equal(isValidChunkPreviewResponse(validPreview(), request), true)

  assert.equal(isValidChunkPreviewResponse(validPreview({
    chunking_strategy_version: DEFAULT_CHUNK_STRATEGY_VERSION,
  }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({
    chunking_strategy_version: LEGACY_CHUNK_STRATEGY_VERSION,
  }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunk_min_characters: 121 }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunk_max_characters: 1300 }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunk_overlap_characters: 61 }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunk_min_characters: '120' }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ source_blocks_sha256: '' }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ preview_sha256: '   ' }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ preview_sha256: null }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({
    source_blocks_sha256: 'A'.repeat(64),
  }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({
    source_blocks_sha256: 'g'.repeat(64),
  }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({
    source_blocks_sha256: 'a'.repeat(63),
  }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({
    preview_sha256: 'b'.repeat(65),
  }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({
    preview_sha256: `${'b'.repeat(63)} `,
  }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunks: undefined }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunks: null }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunks: {} }), request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview({ chunks: [] }), request), true)
  assert.equal(isValidChunkPreviewResponse(null, request), false)
  assert.equal(isValidChunkPreviewResponse(validPreview(), null), false)
})

test('preview context validates returned chunks against document scope, strategy, order, and ids once', () => {
  const request = buildChunkProfileRequest(BASE_FORM)
  const contextArgs = {
    request,
    sourceSnapshot: 'doc-1:source',
    profileSnapshot: 'doc-1:saved-profile',
    ...SCOPE,
  }
  const chunks = [validChunk(0), validChunk(1)]
  const validContext = createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks }),
  })
  assert.ok(validContext)
  assert.equal(validContext.chunks, chunks)

  assert.ok(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [] }),
  }))
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: undefined }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0, { document_id: 'doc-2' })] }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0, { corpus_id: 'corpus-2' })] }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0, { group_id: 'group-2' })] }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({
      chunks: [validChunk(0, { chunking_strategy_version: DEFAULT_CHUNK_STRATEGY_VERSION })],
    }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(1), validChunk(0)] }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0, { chunk_id: '' })] }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0, { chunk_id: 'same-id' }), validChunk(1, { chunk_id: 'same-id' })] }),
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0)] }),
    corpusId: undefined,
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0)] }),
    groupId: '',
  }), null)
  assert.equal(createChunkPreviewContext({
    ...contextArgs,
    preview: validPreview({ chunks: [validChunk(0)] }),
    documentId: undefined,
  }), null)
})

test('apply payload requires preview signatures and context to match the current profile and document', () => {
  const request = buildChunkProfileRequest(BASE_FORM)
  const preview = validPreview()
  const contextArgs = {
    preview,
    request,
    sourceSnapshot: 'doc-1:source',
    profileSnapshot: 'doc-1:saved-profile',
    ...SCOPE,
  }
  const context = createChunkPreviewContext(contextArgs)
  assert.ok(context)
  assert.equal(createChunkPreviewContext({ ...contextArgs, preview: validPreview({ preview_sha256: '' }) }), null)

  const applyArgs = {
    preview,
    context,
    request,
    sourceSnapshot: 'doc-1:source',
    profileSnapshot: 'doc-1:saved-profile',
    ...SCOPE,
  }
  const payload = buildChunkProfileApplyPayload(applyArgs)
  assert.deepEqual(payload, {
    chunking_strategy_version: 'recursive-sentence-first-v1',
    chunk_min_characters: 120,
    chunk_max_characters: 1200,
    chunk_overlap_characters: 60,
    source_blocks_sha256: SOURCE_HASH,
    preview_sha256: PREVIEW_HASH,
  })
  assert.equal(typeof payload.chunking_strategy_version, 'string')

  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    request: buildChunkProfileRequest({ ...BASE_FORM, chunking_strategy_version: DEFAULT_CHUNK_STRATEGY_VERSION }),
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    request: buildChunkProfileRequest({ ...BASE_FORM, chunk_max_characters: '1300' }),
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    sourceSnapshot: 'doc-1:new-source',
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    profileSnapshot: 'doc-1:new-profile',
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    documentId: 'doc-2',
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    corpusId: 'corpus-2',
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    groupId: 'group-2',
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    preview: validPreview({ preview_sha256: 'c'.repeat(64) }),
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    preview: validPreview({ source_blocks_sha256: 'd'.repeat(64) }),
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    preview: { ...preview, chunking_strategy_version: DEFAULT_CHUNK_STRATEGY_VERSION },
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    context: null,
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...applyArgs,
    documentId: undefined,
  }), null)
})

test('apply keeps using the validated context snapshot without rescanning every rendered chunk', () => {
  const request = buildChunkProfileRequest(BASE_FORM)
  let chunkFieldReads = 0
  const chunks = [0, 1].map((index) => ({
    chunk_id: `corpus-1:doc-1:${index}`,
    get document_id() {
      chunkFieldReads += 1
      return 'doc-1'
    },
    get corpus_id() {
      chunkFieldReads += 1
      return 'corpus-1'
    },
    get group_id() {
      chunkFieldReads += 1
      return 'group-1'
    },
    get chunking_strategy_version() {
      chunkFieldReads += 1
      return 'recursive-sentence-first-v1'
    },
    sequence: index,
    text: `chunk ${index}`,
  }))
  const preview = validPreview({ chunks })
  const contextArgs = {
    preview,
    request,
    sourceSnapshot: 'doc-1:source',
    profileSnapshot: 'doc-1:saved-profile',
    ...SCOPE,
  }
  const context = createChunkPreviewContext(contextArgs)
  assert.ok(context)
  assert.ok(chunkFieldReads > 0)
  chunkFieldReads = 0

  const applyArgs = { ...contextArgs, context }
  for (let index = 0; index < 3; index += 1) {
    assert.ok(buildChunkProfileApplyPayload(applyArgs))
  }
  assert.equal(chunkFieldReads, 0)

  const orderedPreview = validPreview({ chunks: [validChunk(0), validChunk(1)] })
  const orderedContext = createChunkPreviewContext({ ...contextArgs, preview: orderedPreview })
  assert.ok(orderedContext)
  const orderedApplyArgs = { ...contextArgs, preview: orderedPreview, context: orderedContext }
  assert.ok(buildChunkProfileApplyPayload(orderedApplyArgs))
  assert.equal(buildChunkProfileApplyPayload({
    ...orderedApplyArgs,
    preview: { ...orderedPreview, chunks: [orderedPreview.chunks[1], orderedPreview.chunks[0]] },
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...orderedApplyArgs,
    preview: {
      ...orderedPreview,
      chunks: [{ ...orderedPreview.chunks[0], chunk_id: 'changed-id' }, orderedPreview.chunks[1]],
    },
  }), null)
  assert.equal(buildChunkProfileApplyPayload({
    ...orderedApplyArgs,
    preview: { ...orderedPreview, chunks: undefined },
  }), null)
})

test('stale preview requests are rejected by request id, source snapshot, or profile snapshot', () => {
  const current = {
    requestId: 4,
    latestRequestId: 4,
    sourceSnapshot: 'doc-1:source',
    latestSourceSnapshot: 'doc-1:source',
    profileSnapshot: 'recursive-sentence-first-v1:120:1200:60',
    latestProfileSnapshot: 'recursive-sentence-first-v1:120:1200:60',
  }
  assert.equal(isCurrentChunkProfileRequest(current), true)
  assert.equal(isCurrentChunkProfileRequest({ ...current, requestId: 3 }), false)
  assert.equal(isCurrentChunkProfileRequest({ ...current, sourceSnapshot: 'doc-1:old' }), false)
  assert.equal(isCurrentChunkProfileRequest({ ...current, profileSnapshot: 'recursive-boundaries-v2:120:1200:60' }), false)
  assert.equal(isCurrentChunkProfileRequest({
    requestId: 4,
    latestRequestId: 4,
    sourceSnapshot: 'doc-1:source',
    latestSourceSnapshot: 'doc-1:source',
  }), true)

  const applyState = { loading: true, operation: 'apply', error: '' }
  assert.equal(preserveChunkProfileWrite(applyState), applyState)
  assert.deepEqual(
    preserveChunkProfileWrite({ loading: true, operation: 'preview', error: 'stale' }),
    { loading: false, operation: '', error: '' },
  )
})

test('complete preview and apply request chain sends string strategy version and signatures', async () => {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem: (key) => (key === 'graphitiBusinessToken' ? 'token-1' : null),
  }
  globalThis.fetch = async (url, options) => {
    calls.push({ url: String(url), options })
    return {
      ok: true,
      status: 200,
      json: async () => (
        String(url).endsWith('/chunk-preview')
          ? validPreview()
          : { document_id: 'doc/1', chunking_strategy_version: 'recursive-sentence-first-v1' }
      ),
    }
  }
  try {
    const request = buildChunkProfileRequest(BASE_FORM)
    await documentsApi.previewChunkProfile('doc/1', request)
    const preview = validPreview()
    const context = createChunkPreviewContext({
      preview,
      request,
      sourceSnapshot: 'doc/1:source',
      profileSnapshot: 'doc/1:saved-profile',
      documentId: 'doc/1',
      corpusId: 'corpus-1',
      groupId: 'group-1',
    })
    const payload = buildChunkProfileApplyPayload({
      preview,
      context,
      request,
      sourceSnapshot: 'doc/1:source',
      profileSnapshot: 'doc/1:saved-profile',
      documentId: 'doc/1',
      corpusId: 'corpus-1',
      groupId: 'group-1',
    })
    assert.ok(payload)
    await documentsApi.applyChunkProfile('doc/1', payload)

    assert.equal(calls.length, 2)
    assert.equal(calls[0].url, '/api/v1/documents/doc%2F1/chunk-preview')
    assert.equal(calls[0].options.method, 'POST')
    assert.equal(calls[0].options.headers.Authorization, 'Bearer token-1')
    const previewBody = JSON.parse(calls[0].options.body)
    assert.deepEqual(previewBody, request)
    assert.equal(typeof previewBody.chunking_strategy_version, 'string')
    assert.notEqual(previewBody.chunking_strategy_version, LEGACY_CHUNK_STRATEGY_VERSION)

    assert.equal(calls[1].url, '/api/v1/documents/doc%2F1/chunk-profile')
    assert.equal(calls[1].options.method, 'PUT')
    const applyBody = JSON.parse(calls[1].options.body)
    assert.deepEqual(applyBody, payload)
    assert.equal(applyBody.chunking_strategy_version, 'recursive-sentence-first-v1')
    assert.equal(applyBody.source_blocks_sha256, SOURCE_HASH)
    assert.equal(applyBody.preview_sha256, PREVIEW_HASH)
    assert.equal(applyBody.chunk_min_characters, 120)
    assert.equal(applyBody.chunk_max_characters, 1200)
    assert.equal(applyBody.chunk_overlap_characters, 60)
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
  }
})
