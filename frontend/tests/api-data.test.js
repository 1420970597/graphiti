import assert from 'node:assert/strict'
import test from 'node:test'
import {
  bestCompletionRewardTotal,
  documentSourceFormatLabel,
  formatBestCompletionReward,
  formatRewardScore,
  normalizeIdentity,
  normalizeRecordList,
  normalizeReward,
  normalizeRoleList,
  normalizeSample,
  normalizeSampleList,
  normalizeUser,
  normalizeUserList,
  readUserScopeField,
} from '../src/api-data.js'

test('document format labels keep valid legacy formats and fall back for dirty values', () => {
  assert.equal(documentSourceFormatLabel('pdf'), 'PDF')
  assert.equal(documentSourceFormatLabel(' custom '), 'CUSTOM')
  assert.equal(documentSourceFormatLabel('docx'), 'DOCX')
  assert.equal(documentSourceFormatLabel(undefined), '未知格式')
  assert.equal(documentSourceFormatLabel(null), '未知格式')
  assert.equal(documentSourceFormatLabel(42), '未知格式')
  assert.equal(documentSourceFormatLabel({ format: 'pdf' }), '未知格式')
  assert.equal(documentSourceFormatLabel('   '), '未知格式')
})

test('reward scores reject dirty totals without dropping valid completions', () => {
  assert.equal(formatRewardScore({ total: 0.5 }), '0.500')
  assert.equal(formatRewardScore({ total: '0.25' }), '0.250')
  assert.equal(formatRewardScore({ total: 0 }), '0.000')
  assert.equal(formatRewardScore({ total: Number.NaN }), '未评分')
  assert.equal(formatRewardScore({ total: Number.POSITIVE_INFINITY }), '未评分')
  assert.equal(formatRewardScore({ total: null }), '未评分')
  assert.equal(formatRewardScore({ total: 'not-a-number' }), '未评分')
  assert.equal(formatRewardScore(undefined), '未评分')

  assert.equal(formatBestCompletionReward([
    { reward: { total: 0.2 } },
    { reward: { total: '0.8' } },
    { reward: null },
    null,
  ]), '最高分 0.800')
  assert.equal(formatBestCompletionReward([{ reward: { total: null } }]), '未评分')
  assert.equal(formatBestCompletionReward('dirty'), '未评分')
})

test('best completion totals reduce huge completion arrays without argument spread limits', () => {
  const completions = Array.from({ length: 200_000 }, (_, index) => ({
    reward: index === 199_999 ? { total: 0.999 } : { total: index / 1_000_000 },
  }))
  assert.doesNotThrow(() => bestCompletionRewardTotal(completions))
  assert.equal(bestCompletionRewardTotal(completions), 0.999)
  assert.equal(formatBestCompletionReward(completions), '最高分 0.999')
  assert.equal(bestCompletionRewardTotal([]), null)
})

test('reward normalization keeps nested display fields React-safe', () => {
  const circular = { round: 1 }
  circular.self = circular
  const reward = normalizeReward({
    total: '0.7',
    rationale: 'kept',
    reward_model_version: 7,
    dimensions: { accuracy: 1 },
  })
  assert.equal(reward.total, 0.7)
  assert.equal(reward.rationale, 'kept')
  assert.equal(reward.reward_model_version, '')
  assert.deepEqual(reward.dimensions, { accuracy: 1 })

  const dirty = normalizeReward({ total: Number.NaN, dimensions: circular })
  assert.equal(dirty.total, null)
  assert.equal(dirty.dimensions, null)
  assert.equal(normalizeReward({ total: 1, dimensions: { big: 10n } }).dimensions, null)
  assert.equal(normalizeReward('dirty'), null)
})

test('roles only come from exact strings inside a real array', () => {
  assert.deepEqual(normalizeRoleList(['read_only', 'system_admin']), ['read_only', 'system_admin'])
  assert.deepEqual(normalizeRoleList(['system_admin', 42, null, { role: 'data_admin' }]), ['system_admin'])
  assert.deepEqual(normalizeRoleList('system_admin'), [])
  assert.deepEqual(normalizeRoleList({ 0: 'system_admin', length: 1 }), [])
  assert.deepEqual(normalizeRoleList(undefined), [])
})

test('identity normalization keeps verified fields and never coerces roles or scopes', () => {
  const identity = normalizeIdentity({
    subject: 'alice',
    user_id: 'user-1',
    roles: 'system_admin',
    corpus_ids: 'corpus-a',
    graph_scopes: ['scope-a', 7],
    display_name: 'Alice',
  })
  assert.equal(identity.subject, 'alice')
  assert.equal(identity.user_id, 'user-1')
  assert.equal(identity.display_name, 'Alice')
  assert.deepEqual(identity.roles, [])
  assert.equal(identity.corpus_ids, null)
  assert.deepEqual(identity.graph_scopes, ['scope-a'])
  assert.equal(normalizeIdentity(null), null)
  assert.equal(normalizeIdentity(['system_admin']), null)

  const legacy = normalizeIdentity({
    subject: 'bob',
    roles: ['read_only'],
    corpus_ids: null,
    graph_scopes: null,
  })
  assert.deepEqual(legacy.roles, ['read_only'])
  assert.equal(legacy.corpus_ids, null)
  assert.equal(legacy.graph_scopes, null)
})

test('user records keep legacy fields while dirty roles and scopes stay display-only', () => {
  const user = normalizeUser({
    user_id: 'user-1',
    username: 'alice',
    roles: 'system_admin',
    corpus_ids: ['corpus-a', 2],
    graph_scopes: null,
    is_active: true,
    created_at: '2026-01-01',
  })
  assert.deepEqual(user.roles, [])
  assert.deepEqual(user.corpus_ids, ['corpus-a'])
  assert.equal(user.graph_scopes, null)
  assert.equal(user.is_active, true)
  assert.equal(user.created_at, '2026-01-01')
  assert.equal(user.mutationSafe, false)

  const valid = normalizeUser({
    user_id: 'user-2',
    username: 'bob',
    roles: ['read_only'],
    corpus_ids: null,
    graph_scopes: [],
    is_active: true,
  })
  assert.equal(valid.mutationSafe, true)
  assert.equal(normalizeUser({ ...valid, is_active: 'false' }).mutationSafe, false)
  assert.equal(normalizeUser({ ...valid, roles: [] }).mutationSafe, false)
  assert.equal(normalizeUser({ ...valid, user_id: ' user-2' }).mutationSafe, false)
  assert.equal(normalizeUser({
    user_id: 'user-3',
    username: 'carol',
    roles: ['read_only', null],
    corpus_ids: [],
    graph_scopes: null,
  }).mutationSafe, false)
  assert.equal(normalizeUser({
    user_id: 42,
    username: 'dave',
    roles: ['read_only'],
    corpus_ids: null,
    graph_scopes: null,
  }).mutationSafe, false)
  assert.equal(normalizeUser({
    user_id: 'user-5',
    username: 'erin',
    roles: ['read_only'],
    corpus_ids: 'corpus-a',
    graph_scopes: null,
  }).mutationSafe, false)

  assert.equal(normalizeUser('dirty'), null)
  const list = normalizeUserList([
    { user_id: 'user-1', username: 'alice', roles: ['read_only'] },
    null,
    'dirty',
  ])
  assert.equal(list.length, 1)
  assert.deepEqual(list[0].roles, ['read_only'])
  assert.deepEqual(normalizeUserList({ items: [] }), [])
})

test('an unchanged scope field preserves its original values for an account edit', () => {
  const scopes = ['whole,id', ' surrounded ', 'line\nbreak']
  const emptyScopes = []
  assert.equal(readUserScopeField('whole,id,  surrounded , linebreak', scopes), scopes)
  assert.equal(readUserScopeField('', emptyScopes), emptyScopes)
  assert.equal(readUserScopeField('', null), null)
  assert.deepEqual(readUserScopeField('scope-a, scope-b', scopes), ['scope-a', 'scope-b'])
  assert.equal(readUserScopeField('', undefined), null)
})

test('sample normalization keeps valid completions and evidence arrays safe', () => {
  const sample = normalizeSample({
    sample_id: 'sample-1',
    answer: 'kept',
    completions: [
      { completion_id: 'candidate-a', reward: { total: 0.4 }, answer: 'a' },
      { completion_id: 7, answer: 9 },
      null,
      'dirty',
    ],
    evidence: 'dirty',
    metadata: { graph_scope: 'scope-a' },
  })
  assert.equal(sample.sample_id, 'sample-1')
  assert.equal(sample.answer, 'kept')
  assert.equal(sample.completions.length, 2)
  assert.equal(sample.completions[0].reward.total, 0.4)
  assert.equal(sample.completions[0].reward.dimensions, null)
  assert.equal(sample.completions[1].completion_id, '')
  assert.equal(sample.completions[1].answer, '')
  assert.deepEqual(sample.evidence, [])
  assert.equal(sample.metadata.graph_scope, 'scope-a')

  assert.equal(normalizeSample(null), null)
  assert.deepEqual(normalizeSampleList('dirty'), [])
  assert.equal(normalizeSampleList([null, { sample_id: 's1' }]).length, 1)
})

test('record lists preserve valid legacy records and drop only unusable entries', () => {
  const document = { document_id: 'doc-1', source_format: 'custom', page_count: 0 }
  const legacyDocument = { document_id: 'doc-2', title: 'Legacy without new fields' }
  assert.deepEqual(normalizeRecordList([document, null, 'dirty', legacyDocument]), [
    document,
    legacyDocument,
  ])
  assert.deepEqual(normalizeRecordList({ items: [document] }), [])
  assert.deepEqual(normalizeRecordList(undefined), [])
})
