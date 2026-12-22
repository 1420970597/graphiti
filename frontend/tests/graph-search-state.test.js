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
  graphRelationMutationId,
  graphRelationRrfScore,
  graphRelationSourceSummary,
  graphScopeOptionLabel,
  isCurrentGraphSearchRequest,
  normalizeGraphEntity,
  normalizeGraphRelation,
  normalizeGraphSearchResult,
  selectGraphScope,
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
  const documents = mainSource.slice(documentsStart, mainSource.indexOf('TabsContent value="profile"', documentsStart))
  assert.match(documents, /graphRelationRetrievalMeta\(\s*relation,\s*relationIndex,\s*identity\?\.roles \?\? \[\],?\s*\)/)
  assert.match(documents, /graphRelationSourceSummary\(relation\)/)
  assert.ok(documents.includes("<small>{relationSourceSummary.label}{retrieval.rankLabel ? ` · ${retrieval.rankLabel}` : ''}</small>"))
  assert.match(documents, /selectedGraphRetrieval\.rankLabel/)
  assert.match(documents, /selectedGraphRetrieval\.scoreLabel/)
  assert.match(documents, /\{GRAPH_RETRIEVAL_NOTICE\}/)
  assert.match(documents, /本次授权可见结果/)
})

test('keeps graph search form, state feedback, summary, and results in one view', () => {
  const documentsStart = mainSource.indexOf('function renderDocuments()')
  assert.notEqual(documentsStart, -1)
  const renderEnd = mainSource.indexOf('function renderGeneration()', documentsStart)
  const documentsView = mainSource.slice(documentsStart, renderEnd)
  const tabListStart = documentsView.indexOf('<TabsList variant="title">')
  const tabListEnd = documentsView.indexOf('</TabsList>', tabListStart)
  const tabList = documentsView.slice(tabListStart, tabListEnd)
  assert.match(tabList, /<TabsTrigger value="documents"/)
  assert.match(tabList, /<TabsTrigger value="entities" text="实体与关系" \/>/)
  assert.match(tabList, /<TabsTrigger value="profile" text="抽取配置" \/>/)
  assert.doesNotMatch(tabList, /value="coverage"/)
  assert.doesNotMatch(documentsView, /TabsContent value="coverage"/)
  assert.doesNotMatch(documentsView, /请先在“实体与关系”页运行检索/)

  const entitiesStart = documentsView.indexOf('<TabsContent value="entities">')
  const entitiesEnd = documentsView.indexOf('<TabsContent value="profile">', entitiesStart)
  assert.notEqual(entitiesStart, -1)
  assert.notEqual(entitiesEnd, -1)
  const entities = documentsView.slice(entitiesStart, entitiesEnd)
  const formStart = entities.indexOf('<form className="toolbar graph-search-toolbar" onSubmit={searchGraph}>')
  const summaryStart = entities.indexOf('graph-results-summary')
  const graphStart = entities.indexOf('<GraphNeighborhood')
  assert.notEqual(formStart, -1)
  assert.ok(summaryStart > formStart)
  assert.ok(graphStart > summaryStart)

  assert.match(entities, /<Field label="图谱范围"><Input value=\{graphScope\} onChange=\{\(event\) => changeGraphScope\(event\.target\.value\)\} list=\{GRAPH_SCOPE_OPTIONS_ID\} placeholder="选择或输入已授权范围" required maxLength=\{200\} \/><\/Field>/)
  assert.match(entities, /<Field label="实体、关系或主题"><Input value=\{graphQuery\} onChange=\{\(event\) => setGraphQuery\(event\.target\.value\)\} required minLength=\{2\} maxLength=\{2000\} placeholder="输入检索主题" \/><\/Field>/)
  assert.match(entities, /<Button variant="primary" iconLeft=\{<Search size=\{15\} \/>\} type="submit" disabled=\{graphState\.loading\}>\{graphState\.loading \? '检索中…' : '检索图谱'\}<\/Button>/)
  assert.ok(entities.indexOf('{graphState.error &&') > formStart)
  assert.ok(entities.indexOf('{graphState.loading &&') > formStart)
  assert.ok(entities.indexOf('{!graphState.loading && !graphState.error && !graphResults &&') > formStart)
  assert.match(entities, /输入图谱范围和主题开始检索；结果将显示在本页，可直接修改条件重新检索。/)

  for (const label of ['命中实体', '命中关系', '关联来源片段', '图谱范围']) {
    assert.ok(entities.includes(`<span>${label}</span>`), `missing summary metric: ${label}`)
  }
  assert.match(entities, /检索候选达到上限/)
  assert.match(entities, /部分来源未通过校验/)
  assert.match(entities, /<div className="graph-query-caption">检索主题：\{graphResults\.query\}<\/div>/)
  assert.match(entities, /<GraphNeighborhood entities=\{graphResults\.entities\} relations=\{graphResults\.relations\}/)
  assert.match(entities, /graph-relation-option/)
  assert.match(entities, /当前检索没有返回关系。/)
})

test('repeat graph searches clear prior results while preserving editable scope, query, and stale guards', () => {
  const clearStart = mainSource.indexOf('function clearGraphSearchState()')
  const clearEnd = mainSource.indexOf('function changeGraphScope(', clearStart)
  assert.notEqual(clearStart, -1)
  assert.notEqual(clearEnd, -1)
  const clearState = mainSource.slice(clearStart, clearEnd)
  assert.match(clearState, /graphSearchRequest\.current \+= 1/)
  assert.match(clearState, /setGraphResults\(null\)/)
  assert.match(clearState, /setGraphState\(\{ loading: false, error: '' \}\)/)
  assert.doesNotMatch(clearState, /setGraphQuery|setGraphScope/)

  const searchStart = mainSource.indexOf('async function searchGraph(event)')
  const searchEnd = mainSource.indexOf('async function rerunGraphSearch(', searchStart)
  assert.notEqual(searchStart, -1)
  assert.notEqual(searchEnd, -1)
  const search = mainSource.slice(searchStart, searchEnd)
  assert.match(search, /event\.preventDefault\(\)/)
  assert.match(search, /clearGraphSearchState\(\)/)
  assert.match(search, /const scope = graphScope\.trim\(\)/)
  assert.match(search, /const query = graphQuery\.trim\(\)/)
  assert.match(search, /await runGraphSearch\(\{ scope, query \}\)/)

  const runStart = mainSource.indexOf('async function runGraphSearch(')
  const runEnd = mainSource.indexOf('async function searchGraph(', runStart)
  const run = mainSource.slice(runStart, runEnd)
  assert.equal((run.match(/isCurrentGraphSearchRequest\(/g) ?? []).length, 2)
})

test('relation list and review dialog reuse the source summary while keeping individual sources and interactions', () => {
  const documentsStart = mainSource.indexOf('function renderDocuments()')
  assert.notEqual(documentsStart, -1)
  const documentsEnd = mainSource.indexOf('function renderGeneration()', documentsStart)
  assert.notEqual(documentsEnd, -1)
  const documents = mainSource.slice(documentsStart, documentsEnd)
  assert.match(documents, /const graphReviewDialogSourceSummary = graphRelationSourceSummary\(graphReviewDialog\)/)
  assert.ok(documents.includes('<span>{graphReviewDialogSourceSummary.label} · {graphResults?.graph_scope}</span>'))
  assert.doesNotMatch(documents, /graphReviewDialog\.evidence\.length\} 条来源证据/)
  assert.match(documents, /graphReviewDialog\.evidence\.map\(\(evidence\) => <GraphReviewSourcePreview/)
  assert.match(documents, /key=\{evidence\.episode_id\}/)
  assert.match(documents, /onLoadPageImage=\{documentsApi\.pageImage\}/)
  assert.match(documents, /onStateChange=/)
  assert.match(documents, /<h3>来源片段 · \{graphReviewDialog\.evidence\.length\}<\/h3>/)
  assert.match(documents, /selectedGraphRelation\.evidence\.map\(/)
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
  assert.match(mainSource, /if \(!graphRelationMutationId\(relation\)\)/)
  assert.match(mainSource, /const relationUuid = graphRelationMutationId\(graphReviewDialog\)/)
  assert.match(mainSource, /graphApi\.reviewRelation\(\s*relationUuid,/)
})
