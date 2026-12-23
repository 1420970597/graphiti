import assert from 'node:assert/strict'
import test from 'node:test'

import {
  bindExtractionProfileResponse,
  copyExtractionProfileHash,
  createEmptyExtractionProfileDraft,
  extractionProfileCopyContextKey,
  isCurrentExtractionProfileRequest,
  isExtractionProfileDraftCurrent,
  isExtractionProfileMetaCurrent,
  normalizeExtractionProfileResponse,
  parseExtractionProfileDraft,
  resolveExtractionProfileView,
  shortenExtractionProfileHash,
  summarizeExtractionProfile,
} from '../src/graph-extraction-profile.js'

test('ignores profile save responses after scope changes, request replacement, or session changes', () => {
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-a', 3, 3), true)
  assert.equal(isCurrentExtractionProfileRequest(' books-a ', 'books-a', 3, 3), true)
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-b', 3, 3), false)
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-a', 3, 4), false)
  assert.equal(isCurrentExtractionProfileRequest('', '', 3, 3), false)
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-a', 3, 3, 2, 2), true)
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-a', 3, 3, 2, 3), false)
})

test('normalizes a versioned graph extraction profile response', () => {
  const normalized = normalizeExtractionProfileResponse({
    version: 4,
    sha256: 'digest',
    pinned: true,
    profile: {
      schema_version: 1,
      entities: [{ name: 'Platform', properties: [] }],
      edges: [{ name: 'operates' }],
      edge_type_map: [{ source_type: 'Platform', target_type: 'Platform', edge_types: ['operates'] }],
      custom_extraction_instructions: 'Extract stated relationships only.',
    },
  })

  assert.equal(normalized.version, 4)
  assert.equal(normalized.sha256, 'digest')
  assert.equal(normalized.pinned, true)
  assert.equal(normalized.profile.entities[0].name, 'Platform')
  assert.equal(normalized.profile.custom_extraction_instructions, 'Extract stated relationships only.')
})

test('normalizes an unconfigured scope without treating response metadata as a profile', () => {
  const normalized = normalizeExtractionProfileResponse({
    profile: null,
    version: null,
    sha256: null,
    pinned: false,
    locked: false,
    history: [],
  })

  assert.equal(normalized.profile, null)
  assert.equal(normalized.version, null)
  assert.deepEqual(normalized.history, [])
})

test('parses profile editor values into the API payload shape', () => {
  const profile = parseExtractionProfileDraft({
    schemaVersion: '1',
    entities: '[{"name":"Platform"}]',
    edges: '[{"name":"operates"}]',
    edgeTypeMap: '[{"source_type":"Platform","target_type":"Platform","edge_types":["operates"]}]',
    instructions: ' Extract supported facts. ',
  })

  assert.deepEqual(profile, {
    schema_version: 1,
    entities: [{ name: 'Platform' }],
    edges: [{ name: 'operates' }],
    edge_type_map: [{ source_type: 'Platform', target_type: 'Platform', edge_types: ['operates'] }],
    custom_extraction_instructions: 'Extract supported facts.',
  })
})

test('rejects malformed editor JSON and non-array sections', () => {
  const base = {
    schemaVersion: '1',
    entities: '[]',
    edges: '[]',
    edgeTypeMap: '[]',
    instructions: '',
  }
  assert.throws(() => parseExtractionProfileDraft({ ...base, entities: '{' }), /实体类型必须是有效 JSON/)
  assert.throws(() => parseExtractionProfileDraft({ ...base, edges: '{}' }), /关系类型必须是 JSON 数组/)
  assert.throws(() => parseExtractionProfileDraft({ ...base, schemaVersion: '2' }), /仅支持配置结构版本 1/)
  assert.throws(() => parseExtractionProfileDraft(base), /至少配置一种实体类型/)
})

test('summarizes extraction profile counts and instruction presence', () => {
  assert.deepEqual(summarizeExtractionProfile(null), {
    hasProfile: false,
    entityTypeCount: 0,
    edgeTypeCount: 0,
    edgeTypeMapCount: 0,
    hasInstructions: false,
    isEmpty: true,
  })
  assert.deepEqual(summarizeExtractionProfile({
    entities: [{ name: 'Facility' }, { name: 'Unit' }],
    edges: [{ name: 'LOCATED_IN' }],
    edge_type_map: [{ source_type: 'Unit', target_type: 'Facility', edge_types: ['LOCATED_IN'] }],
    custom_extraction_instructions: '  Extract stated facts only.  ',
  }), {
    hasProfile: true,
    entityTypeCount: 2,
    edgeTypeCount: 1,
    edgeTypeMapCount: 1,
    hasInstructions: true,
    isEmpty: false,
  })
  assert.equal(summarizeExtractionProfile({
    entities: [],
    edges: [],
    edge_type_map: [],
    custom_extraction_instructions: '  ',
  }).isEmpty, true)
})

test('shortens hashes for screen display without mutating the full value', () => {
  const fullHash = '0123456789abcdef'.repeat(4)
  assert.equal(shortenExtractionProfileHash(fullHash), '0123456789ab…')
  assert.equal(shortenExtractionProfileHash('digest'), 'digest')
  assert.equal(shortenExtractionProfileHash('  '), '')
  assert.equal(shortenExtractionProfileHash(null), '')
  assert.equal(shortenExtractionProfileHash(fullHash, 8), '01234567…')
})

test('copies the full extraction profile hash and surfaces clipboard failures', async () => {
  const fullHash = 'fedcba9876543210'.repeat(4)
  let copied = ''
  await copyExtractionProfileHash(fullHash, {
    writeText: async (value) => { copied = value },
  })
  assert.equal(copied, fullHash)
  await assert.rejects(
    () => copyExtractionProfileHash(fullHash, { writeText: async () => { throw new Error('denied') } }),
    /denied/,
  )
  await assert.rejects(() => copyExtractionProfileHash(fullHash, null), /剪贴板/)
  await assert.rejects(
    () => copyExtractionProfileHash('   ', { writeText: async () => {} }),
    /缺少可复制/,
  )
})

test('binds normalized profile responses and drafts to the requested non-empty scope', () => {
  const response = {
    version: 2,
    sha256: 'b'.repeat(64),
    pinned: true,
    locked: true,
    profile: {
      schema_version: 1,
      entities: [{ name: 'Unit' }],
      edges: [],
      edge_type_map: [],
      custom_extraction_instructions: 'Use synthetic facts only.',
    },
  }
  const bound = bindExtractionProfileResponse(response, '  scope-a  ')
  assert.equal(bound.meta.scope, 'scope-a')
  assert.equal(bound.meta.version, 2)
  assert.equal(bound.meta.locked, true)
  assert.equal(bound.draft.scope, 'scope-a')
  assert.equal(bound.draft.instructions, 'Use synthetic facts only.')
  assert.equal(isExtractionProfileMetaCurrent(bound.meta, 'scope-a'), true)
  assert.equal(isExtractionProfileMetaCurrent(bound.meta, 'scope-b'), false)
  assert.equal(isExtractionProfileMetaCurrent(bound.meta, '   '), false)
  assert.equal(isExtractionProfileDraftCurrent(bound.draft, 'scope-a'), true)
  assert.equal(isExtractionProfileDraftCurrent(bound.draft, 'scope-b'), false)

  assert.equal(bindExtractionProfileResponse(response, '  '), null)
  assert.equal(bindExtractionProfileResponse({ profile: 'invalid' }, 'scope-a'), null)
  assert.equal(bindExtractionProfileResponse({ profile: null }, 'scope-b').draft.scope, 'scope-b')
})

test('resolves visible summary, lock, error, saving, and submit state only for the current scope', () => {
  const boundA = bindExtractionProfileResponse({
    version: 3,
    sha256: 'a'.repeat(64),
    pinned: true,
    locked: true,
    profile: { entities: [{ name: 'Facility' }], edges: [], edge_type_map: [] },
  }, 'scope-a')

  const viewA = resolveExtractionProfileView({
    graphScope: 'scope-a',
    meta: boundA.meta,
    draft: boundA.draft,
    state: { scope: 'scope-a', loading: false, error: '' },
  })
  assert.equal(viewA.meta.version, 3)
  assert.equal(viewA.locked, true)
  assert.equal(viewA.ready, true)
  assert.equal(viewA.canSubmit, false)
  assert.equal(viewA.draft.scope, 'scope-a')

  const staleWhileBLoads = resolveExtractionProfileView({
    graphScope: 'scope-b',
    meta: boundA.meta,
    draft: boundA.draft,
    state: { scope: 'scope-a', loading: true, error: '旧范围错误' },
    saving: true,
    savingScope: 'scope-a',
    error: '旧范围保存错误',
    errorScope: 'scope-a',
  })
  assert.equal(staleWhileBLoads.meta, null)
  assert.equal(staleWhileBLoads.locked, false)
  assert.equal(staleWhileBLoads.ready, false)
  assert.equal(staleWhileBLoads.canSubmit, false)
  assert.equal(staleWhileBLoads.draft.scope, 'scope-b')
  assert.equal(staleWhileBLoads.draft.entities, '')
  assert.deepEqual(staleWhileBLoads.state, { scope: 'scope-b', loading: false, error: '' })
  assert.equal(staleWhileBLoads.saving, false)
  assert.equal(staleWhileBLoads.error, '')

  const failedB = resolveExtractionProfileView({
    graphScope: 'scope-b',
    meta: boundA.meta,
    draft: boundA.draft,
    state: { scope: 'scope-b', loading: false, error: '读取失败' },
  })
  assert.equal(failedB.meta, null)
  assert.equal(failedB.ready, false)
  assert.equal(failedB.canSubmit, false)
  assert.equal(failedB.state.error, '读取失败')

  const emptyScope = resolveExtractionProfileView({
    graphScope: '   ',
    meta: boundA.meta,
    draft: boundA.draft,
    state: { scope: '', loading: false, error: '请先填写图谱范围。' },
  })
  assert.equal(emptyScope.meta, null)
  assert.equal(emptyScope.ready, false)
  assert.equal(emptyScope.canSubmit, false)
  assert.equal(emptyScope.draft.scope, '')
  assert.equal(emptyScope.state.error, '请先填写图谱范围。')

  const boundB = bindExtractionProfileResponse({
    version: 4,
    sha256: 'c'.repeat(64),
    profile: { entities: [{ name: 'Unit' }], edges: [], edge_type_map: [] },
  }, 'scope-b')
  const readyB = resolveExtractionProfileView({
    graphScope: 'scope-b',
    meta: boundB.meta,
    draft: boundB.draft,
    state: { scope: 'scope-b', loading: false, error: '' },
  })
  assert.equal(readyB.meta.version, 4)
  assert.equal(readyB.locked, false)
  assert.equal(readyB.ready, true)
  assert.equal(readyB.canSubmit, true)

  const refreshingA = resolveExtractionProfileView({
    graphScope: 'scope-a',
    meta: { ...boundA.meta, locked: false },
    draft: boundA.draft,
    state: { scope: 'scope-a', loading: true, error: '' },
  })
  assert.equal(refreshingA.meta.version, 3)
  assert.equal(refreshingA.ready, true)
  assert.equal(refreshingA.state.loading, true)
  assert.equal(refreshingA.canSubmit, false)
})

test('creates empty editor drafts bound to the active scope', () => {
  assert.deepEqual(createEmptyExtractionProfileDraft(' scope-a '), {
    scope: 'scope-a',
    schemaVersion: '1',
    entities: '',
    edges: '',
    edgeTypeMap: '',
    instructions: '',
  })
})

test('builds copy context keys from scope, version, hash, and session', () => {
  const base = { scope: 'scope-a', version: 1, sha256: 'a'.repeat(64), sessionKey: 'user-1' }
  const key = extractionProfileCopyContextKey(base)
  assert.equal(extractionProfileCopyContextKey({ ...base }), key)
  for (const changed of [
    { scope: 'scope-b' },
    { version: 2 },
    { sha256: 'b'.repeat(64) },
    { sessionKey: 'user-2' },
  ]) {
    assert.notEqual(extractionProfileCopyContextKey({ ...base, ...changed }), key)
  }
})
