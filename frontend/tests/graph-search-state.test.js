import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import {
  GRAPH_RETRIEVAL_NOTICE,
  GRAPH_SEARCH_DEFAULT_LIMIT,
  GRAPH_SEARCH_LIMIT_OPTIONS,
  GRAPH_SEARCH_MAX_LIMIT,
  activeGraphFilterLabels,
  canViewGraphRetrievalScore,
  deriveGraphScopeOptions,
  formatGraphRelationRrfScore,
  formatGraphSearchError,
  graphFilterOptionsFromResult,
  graphRelationRetrievalMeta,
  graphRelationRetrievalRank,
  graphRelationMutationId,
  graphRelationRrfScore,
  graphRelationSourceSummary,
  graphScopeOptionLabel,
  graphSearchFilterDraft,
  graphSearchFilterKey,
  graphSearchResultTruncated,
  graphSearchSnapshot,
  graphSearchSnapshotKey,
  isCurrentGraphSearchRequest,
  normalizeGraphEntity,
  normalizeGraphRelation,
  normalizeGraphSearchFilters,
  normalizeGraphSearchLimit,
  normalizeGraphSearchResult,
  selectGraphScope,
  withGraphSearchFilters,
  withGraphSearchLimit,
} from '../src/graph-search-state.js'

const mainSource = readFileSync(new URL('../src/main.jsx', import.meta.url), 'utf8')
const sourceHashA = 'a'.repeat(64)
const sourceHashB = 'b'.repeat(64)

function sourceEvidence(episodeId, documentId, fileSha256, extra = {}) {
  return {
    episode_id: episodeId,
    document_id: documentId,
    file_sha256: fileSha256,
    ...extra,
  }
}

test('source summary distinguishes multiple fragments in one document from multiple documents', () => {
  const sameBook = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA, { source_title: 'Shared Manual' }),
      sourceEvidence('ep-2', 'doc-a', sourceHashA, { source_title: 'Shared Manual' }),
      sourceEvidence('ep-3', 'doc-a', sourceHashA, { source_title: 'Shared Manual' }),
    ],
  })
  assert.equal(sameBook.label, '3 个片段 · 1 份文档')
  assert.equal(sameBook.fragmentCount, 3)
  assert.equal(sameBook.documentCount, 1)
  assert.equal(sameBook.fileCount, 1)

  const twoDocuments = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-2', 'doc-a', sourceHashA),
      sourceEvidence('ep-3', 'doc-b', sourceHashB),
    ],
  })
  assert.equal(twoDocuments.label, '3 个片段 · 2 份文档')
  assert.equal(twoDocuments.fragmentCount, 3)
  assert.equal(twoDocuments.documentCount, 2)
  assert.equal(twoDocuments.fileCount, 2)
})

test('source summary counts duplicate file registrations once and never identifies files by title', () => {
  const duplicateRegistration = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA, { source_title: 'Same Title' }),
      sourceEvidence('ep-2', 'doc-b', sourceHashA, { source_title: 'Same Title' }),
    ],
  })
  assert.equal(duplicateRegistration.label, '2 个片段 · 2 次登记 · 1 份文件')
  assert.equal(duplicateRegistration.documentCount, 2)
  assert.equal(duplicateRegistration.fileCount, 1)

  const sameTitleDifferentFiles = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA, { source_title: 'Same Title' }),
      sourceEvidence('ep-2', 'doc-b', sourceHashB, { source_title: 'Same Title' }),
    ],
  })
  assert.equal(sameTitleDifferentFiles.label, '2 个片段 · 2 份文档')
  assert.equal(sameTitleDifferentFiles.fileCount, 2)
})

test('source summary deduplicates repeated episodes and conservatively handles incomplete legacy evidence', () => {
  const repeatedEpisode = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-2', 'doc-a', sourceHashA),
    ],
  })
  assert.equal(repeatedEpisode.label, '2 个片段 · 1 份文档')
  assert.equal(repeatedEpisode.fragmentCount, 2)

  const singleRepeated = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
    ],
  })
  assert.equal(singleRepeated.label, '1 条来源证据')
  assert.equal(singleRepeated.fragmentCount, 1)

  const missingDocument = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      { episode_id: 'ep-2', file_sha256: sourceHashA, source_title: 'Historical' },
    ],
  })
  assert.equal(missingDocument.label, '2 个片段')
  assert.equal(missingDocument.documentCount, 1)
  assert.equal(missingDocument.fileCount, null)
  assert.doesNotMatch(missingDocument.label, /文档|文件|登记/)

  const missingHash = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-2', 'doc-a', undefined),
    ],
  })
  assert.equal(missingHash.label, '2 个片段 · 1 份文档')
  assert.equal(missingHash.fileCount, null)
  assert.doesNotMatch(missingHash.label, /文件/)

  const invalidHash = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-2', 'doc-b', 'A'.repeat(64)),
    ],
  })
  assert.equal(invalidHash.label, '2 个片段 · 2 份文档')
  assert.equal(invalidHash.fileCount, null)
  assert.doesNotMatch(invalidHash.label, /文件/)

  const missingEpisode = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      { document_id: 'doc-a', file_sha256: sourceHashA },
    ],
  })
  assert.equal(missingEpisode.label, '2 条来源证据')
  assert.equal(missingEpisode.fileCount, null)
  assert.doesNotMatch(missingEpisode.label, /片段|文档|文件/)
})

test('source summary falls back without claiming file counts when document or episode mappings conflict', () => {
  const documentConflict = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-2', 'doc-a', sourceHashB),
    ],
  })
  assert.equal(documentConflict.label, '2 个片段 · 1 份文档')
  assert.equal(documentConflict.fileCount, null)
  assert.doesNotMatch(documentConflict.label, /份文件|次登记/)

  const episodeConflict = graphRelationSourceSummary({
    evidence: [
      sourceEvidence('ep-1', 'doc-a', sourceHashA),
      sourceEvidence('ep-1', 'doc-b', sourceHashB),
    ],
  })
  assert.equal(episodeConflict.label, '2 条来源证据')
  assert.equal(episodeConflict.fragmentCount, 1)
  assert.equal(episodeConflict.fileCount, null)
})

test('source summary preserves single-evidence wording and handles empty or malformed evidence safely', () => {
  const single = graphRelationSourceSummary({
    evidence: [sourceEvidence('ep-1', 'doc-a', sourceHashA)],
  })
  assert.equal(single.label, '1 条来源证据')
  assert.equal(single.fragmentCount, 1)
  assert.equal(single.documentCount, 1)
  assert.equal(single.fileCount, 1)
  assert.doesNotMatch(single.label, /文档|文件|登记/)

  assert.equal(graphRelationSourceSummary({ evidence: [] }).label, '0 条来源证据')
  assert.equal(graphRelationSourceSummary(null).label, '0 条来源证据')
  const malformed = graphRelationSourceSummary({ evidence: [null] })
  assert.equal(malformed.label, '1 条来源证据')
  assert.equal(malformed.fileCount, null)
})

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
  const current = { requestId: 3, activeRequestId: 3, sessionEpoch: 7, activeSessionEpoch: 7 }
  assert.equal(isCurrentGraphSearchRequest({
    ...current,
    searchKey: 'filter-a',
    activeSearchKey: 'filter-a',
  }), true)
  assert.equal(isCurrentGraphSearchRequest({
    ...current,
    searchKey: 'filter-a',
    activeSearchKey: 'filter-b',
  }), false, 'a response from an older filter snapshot is stale in the same session')
})

test('graph search filter snapshots are exact, optional and reopen into the form', () => {
  assert.deepEqual(normalizeGraphSearchFilters(), { entity_uuid: '', relation_type: '' })
  assert.deepEqual(
    normalizeGraphSearchFilters({ entityUuid: ' entity-1 ', relation_type: ' CONNECTED_TO ' }),
    // Relation names are exact identifiers; only blank values are dropped.
    { entity_uuid: 'entity-1', relation_type: ' CONNECTED_TO ' },
  )
  assert.deepEqual(
    normalizeGraphSearchFilters({ relation_type: '   ' }),
    { entity_uuid: '', relation_type: '' },
  )
  const filters = { entity_uuid: 'entity-1', relation_type: 'CONNECTED_TO' }
  const snapshot = graphSearchSnapshot({ graphScope: ' scope-a ', query: ' alpha ', filters })
  assert.deepEqual(snapshot, {
    graph_scope: 'scope-a',
    query: 'alpha',
    filters,
    filter_key: graphSearchFilterKey(filters),
  })
  assert.notEqual(
    graphSearchFilterKey({ entity_uuid: 'entity-1' }),
    graphSearchFilterKey({ entity_uuid: 'entity-2' }),
  )
  assert.equal(graphSearchSnapshotKey(snapshot), graphSearchSnapshotKey({ ...snapshot }))
  assert.notEqual(
    graphSearchSnapshotKey(snapshot),
    graphSearchSnapshotKey({ ...snapshot, filters: { relation_type: 'CONNECTED_TO' } }),
  )
  assert.deepEqual(graphSearchFilterDraft(snapshot), {
    entityUuid: 'entity-1',
    relationType: 'CONNECTED_TO',
  })
  assert.deepEqual(
    withGraphSearchFilters({ relations: [] }, { relation_type: 'CONNECTED_TO' }),
    {
      relations: [],
      filters: { entity_uuid: '', relation_type: 'CONNECTED_TO' },
      filter_key: graphSearchFilterKey({ relation_type: 'CONNECTED_TO' }),
    },
  )
})

test('graph search page size stays inside the API contract and records truncation', () => {
  assert.equal(GRAPH_SEARCH_DEFAULT_LIMIT, 10)
  assert.equal(GRAPH_SEARCH_MAX_LIMIT, 25)
  assert.deepEqual(
    GRAPH_SEARCH_LIMIT_OPTIONS.map((option) => option.value),
    ['10', '20', '25'],
  )
  assert.ok(GRAPH_SEARCH_LIMIT_OPTIONS.every((option) => (
    normalizeGraphSearchLimit(option.value) === Number(option.value)
  )))

  assert.equal(normalizeGraphSearchLimit(undefined), GRAPH_SEARCH_DEFAULT_LIMIT)
  assert.equal(normalizeGraphSearchLimit('20'), 20)
  assert.equal(normalizeGraphSearchLimit(0), GRAPH_SEARCH_DEFAULT_LIMIT)
  assert.equal(normalizeGraphSearchLimit('not-a-number'), GRAPH_SEARCH_DEFAULT_LIMIT)
  assert.equal(normalizeGraphSearchLimit(100), GRAPH_SEARCH_MAX_LIMIT)

  assert.deepEqual(withGraphSearchLimit({ relations: [] }, 25), {
    relations: [],
    search_limit: 25,
  })
  assert.equal(withGraphSearchLimit({}, 25).search_limit, 25)

  assert.equal(graphSearchResultTruncated({ relations: Array(9).fill({}), search_limit: 10 }), false)
  assert.equal(graphSearchResultTruncated({ relations: Array(10).fill({}), search_limit: 10 }), true)
  assert.equal(graphSearchResultTruncated({ relations: Array(25).fill({}), search_limit: 25 }), true)
  assert.equal(graphSearchResultTruncated(null), false)
})

test('filter choices come only from the returned visible graph objects', () => {
  const options = graphFilterOptionsFromResult({
    entities: [{ uuid: 'entity-1', name: 'Alpha' }],
    relations: [
      {
        name: 'connected_to',
        source_node_uuid: 'entity-1',
        source_name: 'Alpha',
        target_node_uuid: 'entity-2',
        target_name: 'Beta',
      },
      {
        name: 'connected_to',
        source_node_uuid: 'entity-2',
        target_node_uuid: 'entity-1',
      },
      {
        name: 'mentions',
        source_node_uuid: 'entity-1',
        target_node_uuid: 'entity-2',
      },
    ],
  })
  assert.deepEqual(
    options.entities.map((option) => option.value).sort(),
    ['entity-1', 'entity-2'],
  )
  assert.deepEqual(options.relationTypes, [
    { value: 'connected_to', label: 'connected_to · 2 条' },
    { value: 'mentions', label: 'mentions · 1 条' },
  ])
  assert.deepEqual(activeGraphFilterLabels({ entity_uuid: 'abcdefghijkl' }), ['实体 abcdefgh'])
  assert.deepEqual(
    activeGraphFilterLabels({ entity_uuid: 'entity-1', relation_type: 'mentions' }),
    ['实体 entity-1', '关系类型 mentions'],
  )
  assert.deepEqual(activeGraphFilterLabels({}), [])
})

test('filter catalog keeps exact relation names distinct and skips only blank values', () => {
  const options = graphFilterOptionsFromResult({
    relations: [
      { name: ' CONNECTED_TO ', source_node_uuid: 'entity-1', target_node_uuid: 'entity-2' },
      { name: 'CONNECTED_TO', source_node_uuid: 'entity-1', target_node_uuid: 'entity-2' },
      { name: '   ', source_node_uuid: 'entity-1', target_node_uuid: 'entity-2' },
      { name: 7, source_node_uuid: 'entity-1', target_node_uuid: 'entity-2' },
      { name: 'MENTIONS', source_node_uuid: 'entity-1', target_node_uuid: 'entity-2' },
      { name: 'MENTIONS', source_node_uuid: 'entity-2', target_node_uuid: 'entity-1' },
    ],
  })
  const byValue = new Map(options.relationTypes.map((option) => [option.value, option]))
  assert.deepEqual(
    [...byValue.keys()].sort(),
    [' CONNECTED_TO ', 'CONNECTED_TO', 'MENTIONS'],
  )
  assert.equal(byValue.get(' CONNECTED_TO ').label, ' CONNECTED_TO  · 1 条')
  assert.equal(byValue.get('CONNECTED_TO').label, 'CONNECTED_TO · 1 条')
  assert.equal(byValue.get('MENTIONS').label, 'MENTIONS · 2 条')
})

test('formats unavailable graph backend errors as concise Chinese without hiding other errors', () => {
  assert.equal(formatGraphSearchError(new Error('graph search failed')), '图谱服务暂不可用，请稍后重试。')
  assert.equal(formatGraphSearchError(new Error('Failed to fetch')), '图谱服务暂不可用，请稍后重试。')
  assert.equal(formatGraphSearchError(new Error('请求失败 (502)')), '图谱服务暂不可用，请稍后重试。')
  assert.equal(formatGraphSearchError(new Error('graph scope is not assigned')), '当前账号无权访问该图谱范围。')
  assert.equal(formatGraphSearchError(new Error('图谱服务返回异常')), '图谱服务返回异常')
  const unknownError = formatGraphSearchError(new Error('Internal Error'))
  assert.match(unknownError, /^图谱检索失败：请稍后重试/)
  assert.equal(unknownError.includes('Internal Error'), false)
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
  assert.match(help, /来源摘要/)
  assert.match(help, /登记文档/)
  assert.match(help, /文件摘要/)
  assert.match(help, /同文件重复登记/)
  assert.match(help, /不代表事实已证实/)
  assert.doesNotMatch(help, /概率|事实可信度|证据强度/)
})

test('graph search results normalize dirty containers without dropping valid legacy fields', () => {
  const result = normalizeGraphSearchResult({
    graph_scope: 'scope-a',
    query: 'alpha',
    evidence_count: '3',
    candidate_limit: 12,
    candidate_limit_reached: true,
    unverified_source_count: -1,
    legacy_field: 'kept',
    entities: [
      { uuid: 'entity-1', name: 'Alpha', labels: ['Topic', 7], summary: 'kept' },
      null,
      'dirty',
    ],
    relations: [
      {
        uuid: 'relation-1',
        name: 'MENTIONS',
        fact: 'Alpha mentions Beta',
        source_name: 'Alpha',
        target_name: 'Beta',
        source_node_uuid: 'entity-1',
        target_node_uuid: 'entity-2',
        evidence: [{ episode_id: 'episode-1' }, null],
        evidence_review: { status: 'supported', history: [{ status: 'supported' }, 'dirty'] },
        retrieval_rank: 2,
        legacy_field: 'kept',
      },
      null,
    ],
  })

  assert.equal(result.graph_scope, 'scope-a')
  assert.equal(result.query, 'alpha')
  assert.equal(result.legacy_field, 'kept')
  assert.equal(result.evidence_count, 3)
  assert.equal(result.candidate_limit, 12)
  assert.equal(result.candidate_limit_reached, true)
  assert.equal(result.unverified_source_count, 0)

  assert.equal(result.entities.length, 1)
  assert.deepEqual(result.entities[0].labels, ['Topic'])
  assert.equal(result.entities[0].summary, 'kept')

  assert.equal(result.relations.length, 1)
  const relation = result.relations[0]
  assert.equal(relation.legacy_field, 'kept')
  assert.equal(relation.retrieval_rank, 2)
  assert.deepEqual(relation.evidence, [{ episode_id: 'episode-1' }])
  assert.equal(relation.evidence_review.status, 'supported')
  assert.equal(relation.evidence_review.history.length, 1)
})

test('dirty graph results fall back to empty safe containers instead of crashing renderers', () => {
  const empty = normalizeGraphSearchResult(null)
  assert.deepEqual(empty.relations, [])
  assert.deepEqual(empty.entities, [])
  assert.equal(empty.evidence_count, 0)
  assert.equal(empty.candidate_limit_reached, false)
  assert.equal(empty.graph_scope, '')

  const dirty = normalizeGraphSearchResult({
    relations: 'dirty',
    entities: { items: [] },
    evidence_count: Number.NaN,
    candidate_limit_reached: 'true',
  })
  assert.deepEqual(dirty.relations, [])
  assert.deepEqual(dirty.entities, [])
  assert.equal(dirty.candidate_limit_reached, false)

  assert.equal(normalizeGraphRelation('dirty'), null)
  assert.equal(normalizeGraphEntity(null), null)
  const relation = normalizeGraphRelation({ uuid: 'r1', evidence: null })
  assert.deepEqual(relation.evidence, [])
  assert.equal(relation.evidence_review, null)
})

test('graph mutation identity requires a real relation uuid', () => {
  assert.equal(graphRelationMutationId({ uuid: ' relation-1 ' }), 'relation-1')
  assert.equal(graphRelationMutationId({ uuid: '' }), '')
  assert.equal(graphRelationMutationId({ uuid: 7 }), '')
  assert.equal(graphRelationMutationId({}), '')
  assert.equal(graphRelationMutationId(null), '')

  // Placeholder identities stay display-only and never reach the review write.
  // This write guard is defense in depth on a path the harness cannot reach:
  // the dialog only opens for a relation with a real uuid, which the identity
  // function above already rejects.
  assert.match(mainSource, /if \(!graphRelationMutationId\(relation\)\)/)
  assert.match(mainSource, /const relationUuid = graphRelationMutationId\(graphReviewDialog\)/)
  assert.match(mainSource, /graphApi\.reviewRelation\(\s*relationUuid,/)
  assert.match(
    mainSource,
    /expected_correction_revision:\s*relationCorrectionState\(graphReviewDialog\)\.revision/,
  )
})
