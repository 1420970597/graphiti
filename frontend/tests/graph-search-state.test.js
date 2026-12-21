import assert from 'node:assert/strict'
import test from 'node:test'
import {
  deriveGraphScopeOptions,
  formatGraphSearchError,
  graphScopeOptionLabel,
  isCurrentGraphSearchRequest,
  selectGraphScope,
} from '../src/graph-search-state.js'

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
