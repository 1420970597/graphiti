import assert from 'node:assert/strict'
import test from 'node:test'

import {
  copyExtractionProfileHash,
  isCurrentExtractionProfileRequest,
  normalizeExtractionProfileResponse,
  parseExtractionProfileDraft,
  shortenExtractionProfileHash,
  summarizeExtractionProfile,
} from '../src/graph-extraction-profile.js'

test('ignores profile save responses after scope changes or request replacement', () => {
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-a', 3, 3), true)
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-b', 3, 3), false)
  assert.equal(isCurrentExtractionProfileRequest('books-a', 'books-a', 3, 4), false)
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
