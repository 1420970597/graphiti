import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  GRAPH_RETRIEVAL_NOTICE,
  canViewGraphRetrievalScore,
  deriveGraphScopeOptions,
  formatGraphRelationRrfScore,
  formatGraphSearchError,
  graphRelationRetrievalMeta,
  graphRelationRetrievalRank,
  graphRelationRrfScore,
  graphScopeOptionLabel,
  isCurrentGraphSearchRequest,
  selectGraphScope,
} from '../src/graph-search-state.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')

test('derives authorized graph scope options from account scope and ingested documents first', () => {
  const documents = [
    { document_id: 'doc-empty', corpus_id: 'corpus-a', group_id: 'scope-empty', ingest_status: 'not_started' },
    { document_id: 'doc-done', corpus_id: 'corpus-a', group_id: 'scope-ingested', ingest_status: 'completed' },
    { document_id: 'doc-other', corpus_id: 'corpus-b', group_id: 'scope-other-account', ingest_status: 'completed' },
  ]
  const preparer = {
    roles: ['data_preparer'],
    corpus_ids: ['corpus-a'],
    graph_scopes: ['scope-assigned', 'scope-ingested', 'scope-empty'],
  }

  assert.deepEqual(deriveGraphScopeOptions(documents, preparer), [
    { value: 'scope-ingested', ingested: true },
    { value: 'scope-empty', ingested: false },
    { value: 'scope-assigned', ingested: false },
  ])

  const admin = { roles: ['data_admin'], corpus_ids: null, graph_scopes: null }
  assert.deepEqual(deriveGraphScopeOptions(documents, admin), [
    { value: 'scope-ingested', ingested: true },
    { value: 'scope-other-account', ingested: true },
    { value: 'scope-empty', ingested: false },
  ])
  assert.equal(graphScopeOptionLabel({ value: 'scope-ingested', ingested: true }), 'scope-ingested（已入图）')
  assert.equal(graphScopeOptionLabel({ value: 'scope-empty', ingested: false }), 'scope-empty')
})

test('selects the preferred ingested scope while preserving manual selections', () => {
  const options = [
    { value: 'scope-ingested', ingested: true },
    { value: 'scope-assigned', ingested: false },
  ]
  assert.equal(selectGraphScope({ currentScope: '', options }), 'scope-ingested')
  assert.equal(selectGraphScope({ currentScope: 'manual-scope', options }), 'manual-scope')
  assert.equal(selectGraphScope({
    currentScope: 'manual-scope',
    options,
    manuallySelected: true,
  }), 'manual-scope')
  assert.equal(selectGraphScope({
    currentScope: '',
    options,
    manuallySelected: true,
  }), '')
  assert.equal(selectGraphScope({
    currentScope: 'scope-assigned',
    options,
    manuallySelected: true,
  }), 'scope-assigned')
  assert.equal(selectGraphScope({
    currentScope: '',
    options,
    documentsLoading: true,
  }), '')
  assert.equal(selectGraphScope({ currentScope: '', options: [] }), '')
})

test('only accepts the latest graph search response for the active session', () => {
  assert.equal(isCurrentGraphSearchRequest({
    requestId: 2,
    activeRequestId: 2,
    sessionEpoch: 4,
    activeSessionEpoch: 4,
  }), true)
  assert.equal(isCurrentGraphSearchRequest({
    requestId: 1,
    activeRequestId: 2,
    sessionEpoch: 4,
    activeSessionEpoch: 4,
  }), false)
  assert.equal(isCurrentGraphSearchRequest({
    requestId: 2,
    activeRequestId: 2,
    sessionEpoch: 3,
    activeSessionEpoch: 4,
  }), false)
})

test('formats unavailable graph backend errors as concise Chinese without hiding other errors', () => {
  assert.equal(formatGraphSearchError(new Error('graph search failed')), '图谱服务暂不可用，请稍后重试。')
  assert.equal(formatGraphSearchError(new Error('Failed to fetch')), '图谱服务暂不可用，请稍后重试。')
  assert.equal(formatGraphSearchError(new Error('请求失败 (502)')), '图谱服务暂不可用，请稍后重试。')
  assert.equal(formatGraphSearchError(new Error('graph scope is not assigned')), '当前账号无权访问该图谱范围。')
  assert.equal(formatGraphSearchError(new Error('图谱服务返回异常')), '图谱服务返回异常')
  assert.equal(formatGraphSearchError(new Error('Internal Error')), '图谱检索失败：Internal Error')
  assert.equal(formatGraphSearchError(null), '图谱检索暂时失败，请稍后重试。')
})

test('only data and system admins can view raw RRF retrieval scores', () => {
  assert.equal(canViewGraphRetrievalScore(['data_admin']), true)
  assert.equal(canViewGraphRetrievalScore(['system_admin']), true)
  assert.equal(canViewGraphRetrievalScore(['reviewer', 'system_admin']), true)
  for (const roles of [[], ['read_only'], ['reviewer'], ['data_preparer'], null, undefined]) {
    assert.equal(canViewGraphRetrievalScore(roles), false)
  }
  assert.equal(graphRelationRrfScore({ rrf_score: 0.5 }, ['data_admin']), 0.5)
  assert.equal(graphRelationRrfScore({ rrf_score: 0.5 }, ['reviewer']), null)
  assert.equal(graphRelationRrfScore({ rrf_score: 0.5 }, null), null)
})

test('retrieval rank uses valid positive integers and falls back to visible list order', () => {
  assert.equal(graphRelationRetrievalRank({ retrieval_rank: 4 }, 0), 4)
  assert.equal(graphRelationRetrievalRank({ retrieval_rank: 1 }, 8), 1)
  const oldServiceRelations = [
    { uuid: 'edge-a' },
    { uuid: 'edge-b' },
    { uuid: 'edge-c' },
  ]
  assert.deepEqual(
    oldServiceRelations.map((relation, index) => graphRelationRetrievalRank(relation, index)),
    [1, 2, 3],
  )
  for (const invalid of [0, -1, 1.5, '2', null, undefined, Number.NaN, Number.POSITIVE_INFINITY, true, {}]) {
    assert.equal(
      graphRelationRetrievalRank({ retrieval_rank: invalid }, 2),
      3,
      `expected fallback for ${String(invalid)}`,
    )
  }
  assert.equal(graphRelationRetrievalRank({}, -1), null)
  assert.equal(graphRelationRetrievalRank(null, 0), 1)
})

test('missing or malformed RRF scores are never fabricated', () => {
  for (const invalid of [null, undefined, '', '0.5', 0, -0.5, Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, true, {}, []]) {
    assert.equal(
      graphRelationRrfScore({ rrf_score: invalid }, ['data_admin']),
      null,
      `expected no score for ${String(invalid)}`,
    )
    assert.equal(formatGraphRelationRrfScore(invalid), '')
  }
  assert.equal(formatGraphRelationRrfScore(0.01639344262295082), '0.01639344262295082')
  assert.equal(formatGraphRelationRrfScore(0.5), '0.5')
})

test('relation retrieval metadata hides scores from non-admins and keeps rank fallback', () => {
  const adminMeta = graphRelationRetrievalMeta(
    { retrieval_rank: 2, rrf_score: 0.01639344262295082 },
    0,
    ['data_admin'],
  )
  assert.deepEqual(adminMeta, {
    rank: 2,
    rankLabel: '第 2 名',
    score: 0.01639344262295082,
    scoreLabel: 'RRF 排序分 0.01639344262295082',
  })
  assert.doesNotMatch(adminMeta.scoreLabel, /概率|可信度|证据强度/)
  assert.doesNotMatch(GRAPH_RETRIEVAL_NOTICE, /概率|可信度|证据强度/)
  assert.match(GRAPH_RETRIEVAL_NOTICE, /仅用于本次检索排序/)
  assert.match(GRAPH_RETRIEVAL_NOTICE, /不代替人工复核/)

  for (const roles of [['reviewer'], ['data_preparer'], ['read_only'], []]) {
    const userMeta = graphRelationRetrievalMeta(
      { retrieval_rank: 2, rrf_score: 0.01639344262295082 },
      0,
      roles,
    )
    assert.equal(userMeta.score, null)
    assert.equal(userMeta.scoreLabel, '')
    assert.equal(userMeta.rankLabel, '第 2 名')
  }

  const fallbackMeta = graphRelationRetrievalMeta({}, 2, ['reviewer'])
  assert.equal(fallbackMeta.rank, 3)
  assert.equal(fallbackMeta.rankLabel, '第 3 名')
  assert.equal(fallbackMeta.scoreLabel, '')

  const malformedScoreMeta = graphRelationRetrievalMeta(
    { retrieval_rank: 1, rrf_score: '0.5' },
    0,
    ['system_admin'],
  )
  assert.equal(malformedScoreMeta.score, null)
  assert.equal(malformedScoreMeta.scoreLabel, '')
})

test('relation list and detail wire rank and admin-gated score into existing hierarchy', () => {
  const documentsStart = mainSource.indexOf('function renderDocuments()')
  assert.notEqual(documentsStart, -1)
  const documents = mainSource.slice(documentsStart, mainSource.indexOf('TabsContent value="coverage"', documentsStart))
  assert.match(documents, /graphRelationRetrievalMeta\(\s*relation,\s*relationIndex,\s*identity\?\.roles \?\? \[\],?\s*\)/)
  assert.match(documents, /条来源证据\{retrieval\.rankLabel \? ` · \$\{retrieval\.rankLabel\}` : ''\}/)
  assert.match(documents, /selectedGraphRetrieval\.rankLabel/)
  assert.match(documents, /selectedGraphRetrieval\.scoreLabel/)
  assert.match(documents, /\{GRAPH_RETRIEVAL_NOTICE\}/)
  assert.match(documents, /本次授权可见结果/)
})

test('help manual explains fusion ranking, source checks, shared entities, and correction scope', () => {
  const helpStart = mainSource.indexOf('function renderHelp()')
  const helpEnd = mainSource.indexOf('const pageBody =', helpStart)
  assert.notEqual(helpStart, -1)
  assert.notEqual(helpEnd, -1)
  const help = mainSource.slice(helpStart, helpEnd)
  assert.match(help, /图谱检索排名与修订/)
  assert.match(help, /全文与向量/)
  assert.match(help, /按名次融合/)
  assert.match(help, /通过来源权限核验/)
  assert.match(help, /仅用于本次排序/)
  assert.match(help, /不代替人工复核/)
  assert.match(help, /共享同一实体/)
  assert.match(help, /多书佐证/)
  assert.match(help, /归并记录/)
  assert.match(help, /仅影响当前一条关系/)
  assert.match(help, /重新复核/)
  assert.doesNotMatch(help, /概率|事实可信度|证据强度/)
})
