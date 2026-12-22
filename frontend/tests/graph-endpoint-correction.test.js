import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { graphApi } from '../src/api.js'

let vite
let main
let GraphEndpointCorrection
let GraphEndpointCorrectionView
let GraphCorrectionHistory
let CorrectionStatusTag
let GRAPH_CORRECTION_ADMIN_ROLES
let CORRECTION_REASON_MAX_LENGTH
let buildCorrectionCandidates
let buildCorrectionPayload
let canCorrectGraphEndpoints
let classifyCorrectionLoadResponse
let classifyCorrectionSaveResponse
let correctionChangedEndpoints
let correctionContextKey
let correctionExpansionPlan
let correctionResponseEvidenceMatches
let correctionResponseMatchesRelation
let describeCorrectionPayload
let describeRelationCorrection
let formatCorrectionError
let formatCorrectionTime
let isCorrectionResponseCurrent
let isCurrentCorrectionRequest
let isValidCorrectionResponse
let isRelationCorrectionStale
let relationCorrectionState
let relationRawEvidenceSha256
let selectGraphRelationAfterSearch
let shortCorrectionUuid
let wouldCreateDuplicateRelation

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    plugins: [{
      name: 'graph-endpoint-correction-test-entrypoint',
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
  main = await vite.ssrLoadModule('/src/main.jsx')
  ;({
    GraphEndpointCorrection,
    GraphEndpointCorrectionView,
    GraphCorrectionHistory,
    CorrectionStatusTag,
    GRAPH_CORRECTION_ADMIN_ROLES,
    CORRECTION_REASON_MAX_LENGTH,
    buildCorrectionCandidates,
    buildCorrectionPayload,
    canCorrectGraphEndpoints,
    classifyCorrectionLoadResponse,
    classifyCorrectionSaveResponse,
    correctionChangedEndpoints,
    correctionContextKey,
    correctionExpansionPlan,
    correctionResponseEvidenceMatches,
    correctionResponseMatchesRelation,
    describeCorrectionPayload,
    describeRelationCorrection,
    formatCorrectionError,
    formatCorrectionTime,
    isCorrectionResponseCurrent,
    isCurrentCorrectionRequest,
    isValidCorrectionResponse,
    isRelationCorrectionStale,
    relationCorrectionState,
    relationRawEvidenceSha256,
    selectGraphRelationAfterSearch,
    shortCorrectionUuid,
    wouldCreateDuplicateRelation,
  } = await vite.ssrLoadModule('/src/GraphEndpointCorrection.jsx'))
})

after(async () => {
  await vite?.close()
})

const rawEvidenceSha256 = 'a'.repeat(64)
const relation = {
  uuid: 'edge-current-11111111-1111-4111-8111-111111111111',
  name: 'LINKS_TO',
  fact: 'Synthetic current fact',
  source_node_uuid: 'entity-source-22222222-2222-4222-8222-222222222222',
  source_name: 'Synthetic Source',
  target_node_uuid: 'entity-target-33333333-3333-4333-8333-333333333333',
  target_name: 'Synthetic Target',
  correction_revision: 1,
  correction_stale: false,
  raw_evidence_sha256: rawEvidenceSha256,
  evidence_sha256: 'e'.repeat(64),
  evidence: [],
}

const otherRelations = [
  relation,
  {
    uuid: 'edge-other-44444444-4444-4444-8444-444444444444',
    name: 'MENTIONS',
    source_node_uuid: 'entity-other-a-55555555-5555-4555-8555-555555555555',
    source_name: 'Synthetic Other A',
    target_node_uuid: 'entity-other-b-66666666-6666-4666-8666-666666666666',
    target_name: 'Synthetic Other B',
    correction_revision: 0,
    correction_stale: false,
  },
  {
    uuid: 'edge-other-77777777-7777-4777-8777-777777777777',
    name: 'LINKS_TO',
    source_node_uuid: 'entity-other-a-55555555-5555-4555-8555-555555555555',
    source_name: 'Synthetic Other A',
    target_node_uuid: relation.target_node_uuid,
    target_name: relation.target_name,
    correction_revision: 0,
    correction_stale: false,
  },
  {
    uuid: 'edge-other-88888888-8888-4888-8888-888888888888',
    name: 'RELATED_TO',
    source_node_uuid: relation.source_node_uuid,
    source_name: relation.source_name,
    target_node_uuid: relation.target_node_uuid,
    target_name: relation.target_name,
    correction_revision: 0,
    correction_stale: false,
  },
  {
    uuid: 'edge-other-99999999-9999-4999-8999-999999999999',
    name: 'MENTIONS',
    source_node_uuid: 'entity-other-c-aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
    source_name: 'Synthetic Other C',
    target_node_uuid: 'entity-other-d-bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    target_name: 'Synthetic Other D',
    correction_revision: 0,
    correction_stale: false,
  },
]

const historyEntry = {
  graph_scope: 'scope-a',
  edge_uuid: relation.uuid,
  revision: 1,
  action: 'split',
  endpoint: 'source',
  original_source_node_uuid: relation.source_node_uuid,
  original_target_node_uuid: relation.target_node_uuid,
  source_node_uuid: 'entity-new-source-cccccccc-cccc-4ccc-8ccc-cccccccccccc',
  target_node_uuid: relation.target_node_uuid,
  raw_evidence_sha256: rawEvidenceSha256,
  actor: 'admin-a',
  reason: 'source entity was overly merged',
  created_at: '2026-12-21T10:00:00+00:00',
}

const correctionResponse = {
  edge_uuid: relation.uuid,
  revision: 1,
  raw_evidence_sha256: rawEvidenceSha256,
  history: [historyEntry],
}

test('only data and system admins receive the lazy endpoint correction entry', () => {
  assert.deepEqual(GRAPH_CORRECTION_ADMIN_ROLES, ['data_admin', 'system_admin'])
  assert.equal(canCorrectGraphEndpoints(['data_admin']), true)
  assert.equal(canCorrectGraphEndpoints(['system_admin']), true)
  assert.equal(canCorrectGraphEndpoints(['read_only', 'system_admin']), true)
  for (const roles of [[], ['read_only'], ['reviewer'], ['data_preparer'], ['reviewer', 'data_preparer'], null]) {
    assert.equal(canCorrectGraphEndpoints(roles), false)
  }

  let loaderCalls = 0
  for (const roles of [['reviewer'], ['data_preparer'], ['read_only'], []]) {
    const markup = renderToStaticMarkup(React.createElement(GraphEndpointCorrection, {
      relation,
      relations: otherRelations,
      graphScope: 'scope-a',
      roles,
      sessionKey: 'user-1',
      searchKey: 'search-1',
      api: {
        getRelationCorrections: async () => {
          loaderCalls += 1
          return correctionResponse
        },
        updateRelationCorrection: async () => {
          loaderCalls += 1
          return correctionResponse
        },
      },
    }))
    assert.equal(markup, '')
  }
  assert.equal(loaderCalls, 0)

  const adminMarkup = renderToStaticMarkup(React.createElement(GraphEndpointCorrection, {
    relation: { ...relation, correction_revision: 0 },
    relations: otherRelations,
    graphScope: 'scope-a',
    roles: ['data_admin'],
    sessionKey: 'user-1',
    searchKey: 'search-1',
    api: {
      getRelationCorrections: async () => {
        loaderCalls += 1
        return { ...correctionResponse, revision: 0, history: [] }
      },
      updateRelationCorrection: async () => {
        loaderCalls += 1
        return correctionResponse
      },
    },
  }))
  assert.match(adminMarkup, /修订实体/)
  assert.match(adminMarkup, /aria-expanded="false"/)
  assert.doesNotMatch(adminMarkup, /正在读取修订记录/)
  assert.equal(loaderCalls, 0)
})

test('relation correction plans expansion lazily and ignores stale contexts', () => {
  assert.equal(typeof correctionExpansionPlan, 'function')
  assert.deepEqual(correctionExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'idle',
    loadedContextKey: '',
    contextKey: 'ctx-a',
  }), { expanded: true, load: true })
  assert.deepEqual(correctionExpansionPlan({
    expanded: true,
    allowed: true,
    status: 'ready',
    loadedContextKey: 'ctx-a',
    contextKey: 'ctx-a',
  }), { expanded: false, load: false })
  assert.deepEqual(correctionExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'loading',
    loadedContextKey: 'ctx-a',
    contextKey: 'ctx-a',
  }), { expanded: true, load: false })
  assert.deepEqual(correctionExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'error',
    loadedContextKey: 'ctx-a',
    contextKey: 'ctx-a',
  }), { expanded: true, load: true })
  assert.deepEqual(correctionExpansionPlan({
    expanded: false,
    allowed: false,
    status: 'idle',
    loadedContextKey: '',
    contextKey: 'ctx-a',
  }), { expanded: false, load: false })

  const contextKey = correctionContextKey({
    sessionKey: 'user-1',
    graphScope: 'scope-a',
    relationUuid: relation.uuid,
    searchKey: 'search-1',
    revision: 1,
  })
  assert.notEqual(contextKey, correctionContextKey({
    sessionKey: 'user-2',
    graphScope: 'scope-a',
    relationUuid: relation.uuid,
    searchKey: 'search-1',
    revision: 1,
  }))
  assert.notEqual(contextKey, correctionContextKey({
    sessionKey: 'user-1',
    graphScope: 'scope-b',
    relationUuid: relation.uuid,
    searchKey: 'search-1',
    revision: 1,
  }))
  assert.notEqual(contextKey, correctionContextKey({
    sessionKey: 'user-1',
    graphScope: 'scope-a',
    relationUuid: 'edge-other',
    searchKey: 'search-1',
    revision: 1,
  }))
  assert.notEqual(contextKey, correctionContextKey({
    sessionKey: 'user-1',
    graphScope: 'scope-a',
    relationUuid: relation.uuid,
    searchKey: 'search-2',
    revision: 1,
  }))
  assert.notEqual(contextKey, correctionContextKey({
    sessionKey: 'user-1',
    graphScope: 'scope-a',
    relationUuid: relation.uuid,
    searchKey: 'search-1',
    revision: 2,
  }))

  const current = {
    requestId: 2,
    activeRequestId: 2,
    contextKey: 'ctx-a',
    activeContextKey: 'ctx-a',
    sessionKey: 'user-1',
    activeSessionKey: 'user-1',
    allowed: true,
  }
  assert.equal(isCurrentCorrectionRequest(current), true)
  assert.equal(isCurrentCorrectionRequest({ ...current, requestId: 1 }), false)
  assert.equal(isCurrentCorrectionRequest({ ...current, activeContextKey: 'ctx-b' }), false)
  assert.equal(isCurrentCorrectionRequest({ ...current, activeSessionKey: 'user-2' }), false)
  assert.equal(isCurrentCorrectionRequest({ ...current, allowed: false }), false)
})

test('correction API reads and updates the encoded relation path with an explicit status', async () => {
  assert.equal(typeof graphApi.getRelationCorrections, 'function')
  assert.equal(typeof graphApi.updateRelationCorrection, 'function')
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  let nextResponse = { ok: true, status: 200, json: async () => correctionResponse }
  globalThis.sessionStorage = {
    getItem: (key) => (key === 'graphitiBusinessToken' ? 'token-1' : null),
  }
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options })
    return nextResponse
  }
  const payload = {
    expected_revision: 1,
    expected_raw_evidence_sha256: rawEvidenceSha256,
    action: 'split',
    endpoint: 'source',
    reason: 'source entity was overly merged',
  }
  try {
    const read = await graphApi.getRelationCorrections('edge/1 2', 'scope/a')
    assert.equal(read.revision, 1)
    assert.equal(calls[0].url, '/api/v1/graph/relations/edge%2F1%202/corrections?graph_scope=scope%2Fa')
    assert.equal(calls[0].options.method, undefined)
    assert.equal(calls[0].options.headers.Authorization, 'Bearer token-1')

    const saved = await graphApi.updateRelationCorrection('edge/1 2', 'scope/a', payload)
    assert.equal(saved.edge_uuid, relation.uuid)
    assert.equal(calls[1].url, '/api/v1/graph/relations/edge%2F1%202/corrections?graph_scope=scope%2Fa')
    assert.equal(calls[1].options.method, 'PUT')
    assert.equal(calls[1].options.headers.Authorization, 'Bearer token-1')
    assert.deepEqual(JSON.parse(calls[1].options.body), payload)

    nextResponse = {
      ok: false,
      status: 409,
      json: async () => ({ detail: 'relation correction changed; refresh' }),
    }
    await assert.rejects(
      () => graphApi.updateRelationCorrection('edge-1', 'scope-a', payload),
      (error) => {
        assert.equal(error.status, 409)
        assert.match(error.message, /refresh/)
        return true
      },
    )
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
  }
})

test('correction state comes from relation fields and stale history is not current state', () => {
  assert.deepEqual(relationCorrectionState({}), { revision: 0, stale: false })
  assert.deepEqual(relationCorrectionState({ correction_revision: 3, correction_stale: true }), {
    revision: 3,
    stale: true,
  })
  assert.deepEqual(relationCorrectionState({ correction_revision: -1, correction_stale: 'yes' }), {
    revision: 0,
    stale: false,
  })
  assert.deepEqual(describeRelationCorrection({}), {
    revision: 0,
    stale: false,
    label: '原始识别',
    variant: 'neutral',
  })
  assert.equal(describeRelationCorrection({ correction_revision: 2 }).label, '已修订 v2')
  assert.deepEqual(describeRelationCorrection({ correction_revision: 2, correction_stale: true }), {
    revision: 2,
    stale: true,
    label: '修订已过期',
    variant: 'warning',
  })
  assert.equal(isRelationCorrectionStale({ correction_stale: true }), true)
  assert.equal(isRelationCorrectionStale({ correction_revision: 0 }), false)
  assert.equal(shortCorrectionUuid(relation.source_node_uuid), 'entity-s')
  assert.equal(shortCorrectionUuid(relation.source_node_uuid, 12), 'entity-sourc')
  assert.equal(shortCorrectionUuid(''), '')

  const statusHtml = renderToStaticMarkup(React.createElement(CorrectionStatusTag, {
    relation: { correction_revision: 2, correction_stale: true },
  }))
  assert.match(statusHtml, /修订已过期/)
  assert.match(statusHtml, /warning/)
  const originalHtml = renderToStaticMarkup(React.createElement(CorrectionStatusTag, {
    relation: {},
    showOriginal: true,
  }))
  assert.match(originalHtml, /原始识别/)
  const hiddenHtml = renderToStaticMarkup(React.createElement(CorrectionStatusTag, {
    relation: {},
  }))
  assert.equal(hiddenHtml, '')
})

test('correction responses are strictly validated and checked against the visible revision', () => {
  assert.equal(isValidCorrectionResponse(correctionResponse), true)
  assert.equal(isValidCorrectionResponse({ ...correctionResponse, raw_evidence_sha256: 'A'.repeat(64) }), false)
  assert.equal(isValidCorrectionResponse({ ...correctionResponse, raw_evidence_sha256: 'a'.repeat(63) }), false)
  assert.equal(isValidCorrectionResponse({ ...correctionResponse, revision: -1 }), false)
  assert.equal(isValidCorrectionResponse({ ...correctionResponse, revision: 1.5 }), false)
  assert.equal(isValidCorrectionResponse({ ...correctionResponse, history: null }), false)
  assert.equal(isValidCorrectionResponse({
    ...correctionResponse,
    history: [{ ...historyEntry, action: 'replace_all' }],
  }), false)
  assert.equal(isValidCorrectionResponse({
    ...correctionResponse,
    history: [{ ...historyEntry, endpoint: 'both' }],
  }), false)
  assert.equal(isValidCorrectionResponse({
    ...correctionResponse,
    history: [{ ...historyEntry, reason: '   ' }],
  }), false)
  assert.equal(isValidCorrectionResponse({
    ...correctionResponse,
    history: [{ ...historyEntry, actor: '' }],
  }), false)
  assert.equal(isValidCorrectionResponse({
    ...correctionResponse,
    history: [{ ...historyEntry, created_at: '' }],
  }), false)
  assert.equal(isValidCorrectionResponse({
    ...correctionResponse,
    history: [{ ...historyEntry, edge_uuid: 'edge-other' }],
  }), true)

  assert.equal(correctionResponseMatchesRelation(correctionResponse, relation, 'scope-a'), true)
  assert.equal(correctionResponseMatchesRelation(correctionResponse, relation, 'scope-b'), false)
  assert.equal(isCorrectionResponseCurrent(correctionResponse, relation), true)
  assert.equal(isCorrectionResponseCurrent(correctionResponse, { ...relation, correction_revision: 0 }), false)
  assert.equal(classifyCorrectionLoadResponse(correctionResponse, {
    relation,
    graphScope: 'scope-a',
  }), 'ready')
  assert.equal(classifyCorrectionLoadResponse(correctionResponse, {
    relation: { ...relation, correction_revision: 0 },
    graphScope: 'scope-a',
  }), 'conflict')
  assert.equal(classifyCorrectionLoadResponse({
    ...correctionResponse,
    edge_uuid: 'edge-other',
  }, {
    relation,
    graphScope: 'scope-a',
  }), 'invalid')
  assert.equal(classifyCorrectionLoadResponse(correctionResponse, {
    relation,
    graphScope: 'scope-b',
  }), 'invalid')

  const advancedResponse = { ...correctionResponse, revision: 2 }
  assert.equal(classifyCorrectionSaveResponse(advancedResponse, {
    relationUuid: relation.uuid,
    graphScope: 'scope-a',
    previousRevision: 1,
  }), 'saved')
  assert.equal(classifyCorrectionSaveResponse(correctionResponse, {
    relationUuid: relation.uuid,
    graphScope: 'scope-a',
    previousRevision: 1,
  }), 'conflict')
  assert.equal(classifyCorrectionSaveResponse({ ...correctionResponse, revision: 0 }, {
    relationUuid: relation.uuid,
    graphScope: 'scope-a',
    previousRevision: 0,
  }), 'conflict')
  assert.equal(classifyCorrectionSaveResponse(advancedResponse, {
    relationUuid: relation.uuid,
    graphScope: 'scope-b',
    previousRevision: 1,
  }), 'invalid')
})

test('correction evidence must match the raw digest from the search snapshot', () => {
  const changedRawEvidence = 'b'.repeat(64)
  assert.equal(relationRawEvidenceSha256(relation), rawEvidenceSha256)
  assert.equal(relationRawEvidenceSha256({
    raw_evidence_sha256: rawEvidenceSha256,
    evidence_sha256: changedRawEvidence,
    correction_revision: 2,
  }), rawEvidenceSha256)
  assert.equal(relationRawEvidenceSha256({
    correction_revision: 0,
    evidence_sha256: rawEvidenceSha256,
  }), rawEvidenceSha256)
  assert.equal(relationRawEvidenceSha256({
    correction_revision: 1,
    evidence_sha256: rawEvidenceSha256,
  }), '')
  assert.equal(relationRawEvidenceSha256({
    raw_evidence_sha256: 'A'.repeat(64),
    evidence_sha256: rawEvidenceSha256,
    correction_revision: 0,
  }), rawEvidenceSha256)

  const changedRelation = { ...relation, raw_evidence_sha256: changedRawEvidence }
  assert.equal(correctionResponseEvidenceMatches(correctionResponse, relation), true)
  assert.equal(correctionResponseEvidenceMatches(correctionResponse, changedRelation), false)
  assert.equal(correctionResponseMatchesRelation(correctionResponse, changedRelation, 'scope-a'), false)
  assert.equal(isCorrectionResponseCurrent(correctionResponse, changedRelation), false)
  assert.equal(classifyCorrectionLoadResponse(correctionResponse, {
    relation: changedRelation,
    graphScope: 'scope-a',
  }), 'conflict')

  const uncorrectedResponse = { ...correctionResponse, revision: 0, history: [] }
  const uncorrectedRelation = {
    ...relation,
    correction_revision: 0,
    correction_stale: false,
    raw_evidence_sha256: undefined,
    evidence_sha256: rawEvidenceSha256,
  }
  assert.equal(relationRawEvidenceSha256(uncorrectedRelation), rawEvidenceSha256)
  assert.equal(classifyCorrectionLoadResponse(uncorrectedResponse, {
    relation: uncorrectedRelation,
    graphScope: 'scope-a',
  }), 'ready')
  assert.equal(classifyCorrectionLoadResponse({
    ...uncorrectedResponse,
    raw_evidence_sha256: changedRawEvidence,
  }, {
    relation: uncorrectedRelation,
    graphScope: 'scope-a',
  }), 'conflict')

  const missingDigestRelation = {
    ...relation,
    correction_revision: 1,
    correction_stale: false,
    raw_evidence_sha256: undefined,
    evidence_sha256: rawEvidenceSha256,
  }
  assert.equal(relationRawEvidenceSha256(missingDigestRelation), '')
  assert.equal(correctionResponseEvidenceMatches(correctionResponse, missingDigestRelation), false)
  assert.equal(correctionResponseMatchesRelation(correctionResponse, missingDigestRelation, 'scope-a'), false)
  assert.equal(isCorrectionResponseCurrent(correctionResponse, missingDigestRelation), false)
  assert.equal(classifyCorrectionLoadResponse(correctionResponse, {
    relation: missingDigestRelation,
    graphScope: 'scope-a',
  }), 'conflict')

  const invalidDigestRelation = {
    ...relation,
    correction_revision: 0,
    correction_stale: false,
    raw_evidence_sha256: 'not-a-digest',
    evidence_sha256: '',
  }
  assert.equal(relationRawEvidenceSha256(invalidDigestRelation), '')
  assert.equal(correctionResponseEvidenceMatches(uncorrectedResponse, invalidDigestRelation), false)
  assert.equal(correctionResponseMatchesRelation(uncorrectedResponse, invalidDigestRelation, 'scope-a'), false)
  assert.equal(isCorrectionResponseCurrent(uncorrectedResponse, invalidDigestRelation), false)
  assert.equal(classifyCorrectionLoadResponse(uncorrectedResponse, {
    relation: invalidDigestRelation,
    graphScope: 'scope-a',
  }), 'conflict')
  assert.match(
    formatCorrectionError({
      status: 409,
      message: 'relation evidence changed since it was displayed; reload corrections',
    }),
    /原始证据.*重新检索/,
  )
})

test('merge candidates come only from valid endpoints of other visible relations', () => {
  assert.equal(typeof buildCorrectionCandidates, 'function')
  const candidates = buildCorrectionCandidates({
    relations: otherRelations,
    relation,
    endpoint: 'source',
  })
  assert.deepEqual(
    candidates.map((candidate) => candidate.target_uuid),
    [
      'entity-other-b-66666666-6666-4666-8666-666666666666',
      'entity-other-c-aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa',
      'entity-other-d-bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb',
    ],
  )
  assert.equal(candidates.some((candidate) => candidate.target_edge_uuid === relation.uuid), false)
  assert.equal(candidates.some((candidate) => candidate.target_uuid === relation.source_node_uuid), false)
  assert.equal(candidates.some((candidate) => candidate.target_uuid === relation.target_node_uuid), false)
  assert.equal(candidates.some((candidate) => candidate.target_uuid.includes('other-a')), false)
  assert.equal(candidates[0].target_edge_uuid, 'edge-other-44444444-4444-4444-8444-444444444444')
  assert.equal(candidates[0].name, 'Synthetic Other B')
  assert.equal(candidates[0].short_uuid, 'entity-o')
  assert.equal(candidates[0].relation_name, 'MENTIONS')

  const targetCandidates = buildCorrectionCandidates({
    relations: otherRelations,
    relation,
    endpoint: 'target',
  })
  assert.equal(targetCandidates.some((candidate) => candidate.target_uuid === relation.source_node_uuid), false)
  assert.equal(targetCandidates.some((candidate) => candidate.target_uuid === relation.target_node_uuid), false)

  const staleTargetRelations = [
    relation,
    {
      ...otherRelations[1],
      uuid: 'edge-other-stale',
      correction_stale: true,
    },
  ]
  assert.deepEqual(
    buildCorrectionCandidates({
      relations: staleTargetRelations,
      relation,
      endpoint: 'source',
    }),
    [],
  )

  assert.equal(wouldCreateDuplicateRelation({
    relations: otherRelations,
    relation,
    endpoint: 'source',
    targetUuid: 'entity-other-a-55555555-5555-4555-8555-555555555555',
  }), true)
  assert.equal(wouldCreateDuplicateRelation({
    relations: otherRelations,
    relation,
    endpoint: 'source',
    targetUuid: 'entity-other-b-66666666-6666-4666-8666-666666666666',
  }), false)
})

test('correction payloads enforce endpoint, action, reason, merge targets, and stale rules', () => {
  assert.equal(CORRECTION_REASON_MAX_LENGTH, 2000)
  const base = {
    relation,
    relations: otherRelations,
    graphScope: 'scope-a',
    revision: 1,
    rawEvidenceSha256,
  }
  assert.deepEqual(buildCorrectionPayload({
    ...base,
    action: 'split',
    endpoint: 'source',
    reason: '  split source from merged entity  ',
  }), {
    expected_revision: 1,
    expected_raw_evidence_sha256: rawEvidenceSha256,
    action: 'split',
    endpoint: 'source',
    reason: 'split source from merged entity',
  })
  assert.deepEqual(buildCorrectionPayload({
    ...base,
    action: 'restore',
    endpoint: 'target',
    reason: 'restore original target',
    targetValue: 'ignored-for-restore',
  }), {
    expected_revision: 1,
    expected_raw_evidence_sha256: rawEvidenceSha256,
    action: 'restore',
    endpoint: 'target',
    reason: 'restore original target',
  })

  const candidates = buildCorrectionCandidates({
    relations: otherRelations,
    relation,
    endpoint: 'source',
  })
  const mergePayload = buildCorrectionPayload({
    ...base,
    action: 'merge',
    endpoint: 'source',
    reason: ' merge source into another visible entity ',
    targetValue: candidates[0].value,
  })
  assert.deepEqual(mergePayload, {
    expected_revision: 1,
    expected_raw_evidence_sha256: rawEvidenceSha256,
    action: 'merge',
    endpoint: 'source',
    reason: 'merge source into another visible entity',
    target_uuid: candidates[0].target_uuid,
    target_edge_uuid: candidates[0].target_edge_uuid,
  })
  assert.match(candidates[0].label, /Synthetic Other B/)
  assert.match(candidates[0].label, /entity-o/)
  assert.match(candidates[0].label, /MENTIONS/)

  assert.throws(() => buildCorrectionPayload({
    ...base, action: 'split', endpoint: 'source', reason: '   ',
  }), /原因/)
  assert.throws(() => buildCorrectionPayload({
    ...base, action: 'split', endpoint: 'source', reason: 'x'.repeat(2001),
  }), /2000/)
  assert.throws(() => buildCorrectionPayload({
    ...base, action: 'split', endpoint: 'both', reason: 'bad endpoint',
  }), /端点/)
  assert.throws(() => buildCorrectionPayload({
    ...base, action: 'replace', endpoint: 'source', reason: 'bad action',
  }), /方式|动作/)
  assert.throws(() => buildCorrectionPayload({
    ...base, revision: 0, action: 'split', endpoint: 'source', reason: 'stale revision',
  }), /重新检索|版本/)
  assert.throws(() => buildCorrectionPayload({
    ...base, rawEvidenceSha256: 'A'.repeat(64), action: 'split', endpoint: 'source', reason: 'bad hash',
  }), /指纹|摘要|证据/)
  assert.throws(() => buildCorrectionPayload({
    ...base, action: 'merge', endpoint: 'source', reason: 'missing target',
  }), /目标|端点/)
  assert.throws(() => buildCorrectionPayload({
    ...base,
    action: 'merge',
    endpoint: 'source',
    reason: 'raw input is forbidden',
    targetValue: 'entity-other-b-66666666-6666-4666-8666-666666666666',
  }), /目标|端点/)
  assert.throws(() => buildCorrectionPayload({
    ...base,
    action: 'merge',
    endpoint: 'source',
    reason: 'self loop',
    targetValue: JSON.stringify([
      'edge-other-88888888-8888-4888-8888-888888888888',
      relation.source_node_uuid,
    ]),
  }), /目标|端点/)
  assert.throws(() => buildCorrectionPayload({
    ...base,
    action: 'merge',
    endpoint: 'source',
    reason: 'self loop',
    targetValue: JSON.stringify([
      'edge-other-88888888-8888-4888-8888-888888888888',
      relation.target_node_uuid,
    ]),
  }), /目标|端点/)
  assert.throws(() => buildCorrectionPayload({
    ...base,
    action: 'merge',
    endpoint: 'source',
    reason: 'duplicate relation',
    targetValue: JSON.stringify([
      'edge-other-44444444-4444-4444-8444-444444444444',
      'entity-other-a-55555555-5555-4555-8555-555555555555',
    ]),
  }), /目标|端点/)

  const staleRelation = { ...relation, correction_stale: true }
  assert.throws(() => buildCorrectionPayload({
    ...base,
    relation: staleRelation,
    action: 'split',
    endpoint: 'source',
    reason: 'stale split must fail',
  }), /过期|还原/)
  assert.throws(() => buildCorrectionPayload({
    ...base,
    relation: staleRelation,
    action: 'merge',
    endpoint: 'source',
    reason: 'stale merge must fail',
    targetValue: candidates[0].value,
  }), /过期|还原/)
  assert.deepEqual(buildCorrectionPayload({
    ...base,
    relation: staleRelation,
    action: 'restore',
    endpoint: 'source',
    reason: 'restore stale relation',
  }), {
    expected_revision: 1,
    expected_raw_evidence_sha256: rawEvidenceSha256,
    action: 'restore',
    endpoint: 'source',
    reason: 'restore stale relation',
  })
  assert.throws(() => buildCorrectionPayload({
    ...base,
    relation: { ...relation, correction_revision: 0, correction_stale: false },
    revision: 0,
    action: 'restore',
    endpoint: 'source',
    reason: 'nothing to restore',
  }), /还原|修订/)
})

test('stale restore resets both endpoints while fresh restore only accepts changed endpoints', () => {
  const staleRelation = { ...relation, correction_stale: true }
  const stalePayload = buildCorrectionPayload({
    relation: staleRelation,
    relations: otherRelations,
    graphScope: 'scope-a',
    revision: 1,
    rawEvidenceSha256,
    action: 'restore',
    endpoint: '',
    reason: 'restore stale relation endpoints',
  })
  assert.deepEqual(stalePayload, {
    expected_revision: 1,
    expected_raw_evidence_sha256: rawEvidenceSha256,
    action: 'restore',
    endpoint: 'source',
    reason: 'restore stale relation endpoints',
  })
  const staleSummary = describeCorrectionPayload(stalePayload, staleRelation, otherRelations)
  assert.match(staleSummary, /两端/)
  assert.match(staleSummary, /起点/)
  assert.match(staleSummary, /Synthetic Source/)
  assert.match(staleSummary, /终点/)
  assert.match(staleSummary, /Synthetic Target/)
  assert.match(staleSummary, /最新原图/)

  assert.deepEqual(correctionChangedEndpoints([historyEntry]), ['source'])
  assert.deepEqual(correctionChangedEndpoints([{
    ...historyEntry,
    revision: 2,
    action: 'restore',
    source_node_uuid: relation.source_node_uuid,
    target_node_uuid: relation.target_node_uuid,
  }]), [])
  assert.throws(() => buildCorrectionPayload({
    relation,
    relations: otherRelations,
    graphScope: 'scope-a',
    revision: 1,
    rawEvidenceSha256,
    action: 'restore',
    endpoint: 'target',
    reason: 'target was not changed',
    history: [historyEntry],
  }), /已修订|无需还原|端点/)
  assert.deepEqual(buildCorrectionPayload({
    relation,
    relations: otherRelations,
    graphScope: 'scope-a',
    revision: 1,
    rawEvidenceSha256,
    action: 'restore',
    endpoint: 'source',
    reason: 'restore changed source',
    history: [historyEntry],
  }), {
    expected_revision: 1,
    expected_raw_evidence_sha256: rawEvidenceSha256,
    action: 'restore',
    endpoint: 'source',
    reason: 'restore changed source',
  })
  const freshSummary = describeCorrectionPayload({
    action: 'restore',
    endpoint: 'source',
    reason: 'restore changed source',
  }, relation, otherRelations)
  assert.match(freshSummary, /还原原始识别/)
  assert.match(freshSummary, /仅此端点/)
})

test('correction errors are actionable and distinguish conflicts from retries', () => {
  const conflict = formatCorrectionError({ status: 409, message: 'relation correction changed; refresh' })
  assert.match(conflict, /刷新|重新检索/)
  assert.match(formatCorrectionError({ status: 401, message: 'Business login required' }), /登录/)
  assert.match(formatCorrectionError({ status: 403, message: 'insufficient business role' }), /无权/)
  assert.match(formatCorrectionError({ status: 404, message: 'graph relation not found' }), /不存在|不可访问/)
  assert.match(formatCorrectionError({ status: 503, message: 'service unavailable' }), /不可用|稍后重试/)
  assert.match(formatCorrectionError({ message: '' }, 'save'), /重试|失败/)
  assert.match(formatCorrectionError({ status: 422, message: 'bad request' }, 'save'), /无效/)
  assert.match(formatCorrectionError({ status: 500, message: 'failed' }, 'save'), /重试|失败/)
})

test('history markup shows changes, timestamps, actors, and reasons for every action', () => {
  assert.equal(typeof GraphCorrectionHistory, 'function')
  const splitSource = 'entity-v1-source-cccccccc-cccc-4ccc-8ccc-cccccccccccc'
  const splitTarget = 'entity-v2-target-dddddddd-dddd-4ddd-8ddd-dddddddddddd'
  const mergedSource = 'entity-v5-source-eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee'
  const firstEntry = {
    ...historyEntry,
    revision: 1,
    action: 'split',
    endpoint: 'source',
    original_source_node_uuid: relation.source_node_uuid,
    original_target_node_uuid: relation.target_node_uuid,
    source_node_uuid: splitSource,
    target_node_uuid: relation.target_node_uuid,
    raw_evidence_sha256: rawEvidenceSha256,
    actor: 'admin-a',
    reason: 'source entity was overly merged',
    created_at: '2026-12-21T10:00:00+00:00',
  }
  const secondEntry = {
    ...firstEntry,
    revision: 2,
    action: 'split',
    endpoint: 'target',
    source_node_uuid: splitSource,
    target_node_uuid: splitTarget,
    actor: 'admin-b',
    reason: 'target entity was overly merged',
    created_at: '2026-12-21T11:00:00+00:00',
  }
  const thirdEntry = {
    ...secondEntry,
    revision: 3,
    action: 'restore',
    endpoint: 'source',
    source_node_uuid: relation.source_node_uuid,
    target_node_uuid: splitTarget,
    actor: 'admin-c',
    reason: 'restore original source',
    created_at: '2026-12-21T12:00:00+00:00',
  }
  const fourthEntry = {
    ...thirdEntry,
    revision: 4,
    action: 'restore',
    endpoint: 'target',
    source_node_uuid: relation.source_node_uuid,
    target_node_uuid: relation.target_node_uuid,
    actor: 'admin-d',
    reason: 'restore original target',
    created_at: '2026-12-21T13:00:00+00:00',
  }
  const fifthEntry = {
    ...fourthEntry,
    revision: 5,
    action: 'merge',
    endpoint: 'source',
    source_node_uuid: mergedSource,
    target_node_uuid: relation.target_node_uuid,
    actor: 'admin-e',
    reason: 'merge into visible entity',
    created_at: 'not-a-date',
  }
  const html = renderToStaticMarkup(React.createElement(GraphCorrectionHistory, {
    history: [fifthEntry, fourthEntry, thirdEntry, secondEntry, firstEntry],
    revision: 5,
  }))
  const revisionHtml = (revision) => {
    const start = html.indexOf(`修订 v${revision}`)
    assert.notEqual(start, -1)
    const end = html.indexOf('</li>', start)
    assert.notEqual(end, -1)
    return html.slice(start, end)
  }
  assert.ok(html.indexOf('修订 v5') < html.indexOf('修订 v4'))
  assert.ok(html.indexOf('修订 v4') < html.indexOf('修订 v3'))
  assert.ok(html.indexOf('修订 v3') < html.indexOf('修订 v2'))
  assert.ok(html.indexOf('修订 v2') < html.indexOf('修订 v1'))
  assert.match(html, /并入/)
  assert.match(html, /还原原始识别/)
  assert.match(html, /拆为独立实体/)
  assert.match(html, /最新在前/)
  assert.match(html, /admin-a/)
  assert.match(html, /source entity was overly merged/)
  assert.match(html, /admin-b/)
  assert.match(html, /target entity was overly merged/)
  assert.match(html, /admin-c/)
  assert.match(html, /restore original source/)
  assert.match(html, /admin-d/)
  assert.match(html, /restore original target/)
  assert.match(html, /admin-e/)
  assert.match(html, /not-a-date/)
  assert.match(html, /2026/)
  assert.match(html, /起点/)
  assert.match(html, /终点/)
  assert.match(html, /操作者/)
  assert.match(html, /原因/)
  assert.match(html, /时间/)

  const firstHtml = revisionHtml(1)
  assert.match(firstHtml, new RegExp(`${relation.source_node_uuid} → ${splitSource}`))
  assert.doesNotMatch(firstHtml, new RegExp(splitTarget))

  const secondHtml = revisionHtml(2)
  assert.match(secondHtml, new RegExp(`${relation.target_node_uuid} → ${splitTarget}`))
  assert.doesNotMatch(secondHtml, new RegExp(`${relation.source_node_uuid} →`))

  const thirdHtml = revisionHtml(3)
  assert.match(thirdHtml, /还原原始识别/)
  assert.match(thirdHtml, new RegExp(`${splitSource} → ${relation.source_node_uuid}`))
  assert.doesNotMatch(thirdHtml, new RegExp(`${relation.target_node_uuid} → ${splitTarget}`))
  assert.doesNotMatch(thirdHtml, /两端/)

  const fourthHtml = revisionHtml(4)
  assert.match(fourthHtml, /还原原始识别/)
  assert.match(fourthHtml, new RegExp(`${splitTarget} → ${relation.target_node_uuid}`))
  assert.doesNotMatch(fourthHtml, /两端/)
  assert.doesNotMatch(fourthHtml, /两端均与原始识别一致/)

  const fifthHtml = revisionHtml(5)
  assert.match(fifthHtml, /并入/)
  assert.match(fifthHtml, new RegExp(`${relation.source_node_uuid} → ${mergedSource}`))

  assert.equal(formatCorrectionTime(''), '')
  assert.equal(formatCorrectionTime('not-a-date'), 'not-a-date')
  const localTimestamp = new Date(2026, 11, 22, 10, 0, 0).toISOString()
  assert.equal(formatCorrectionTime(localTimestamp), '2026年12月22日 10:00:00')
  const emptyHtml = renderToStaticMarkup(React.createElement(GraphCorrectionHistory, {
    history: [],
    revision: 0,
  }))
  assert.match(emptyHtml, /尚无修订记录/)
})

test('history recognizes stale both-end restores by adjacent raw fingerprints', () => {
  const changedFingerprint = 'b'.repeat(64)
  const firstSource = 'entity-stale-first-cccccccc-cccc-4ccc-8ccc-cccccccccccc'
  const firstEntry = {
    ...historyEntry,
    revision: 1,
    action: 'split',
    endpoint: 'source',
    original_source_node_uuid: relation.source_node_uuid,
    original_target_node_uuid: relation.target_node_uuid,
    source_node_uuid: firstSource,
    target_node_uuid: relation.target_node_uuid,
    raw_evidence_sha256: rawEvidenceSha256,
    actor: 'admin-a',
    reason: 'source entity was overly merged',
    created_at: '2026-12-21T10:00:00+00:00',
  }
  const staleRestore = {
    ...firstEntry,
    revision: 2,
    action: 'restore',
    endpoint: 'source',
    source_node_uuid: relation.source_node_uuid,
    target_node_uuid: relation.target_node_uuid,
    raw_evidence_sha256: changedFingerprint,
    actor: 'admin-b',
    reason: 'restore stale relation endpoints',
    created_at: '2026-12-21T11:00:00+00:00',
  }
  const html = renderToStaticMarkup(React.createElement(GraphCorrectionHistory, {
    history: [staleRestore, firstEntry],
    revision: 2,
  }))
  const restoreStart = html.indexOf('修订 v2')
  const restoreEnd = html.indexOf('</li>', restoreStart)
  const restoreHtml = html.slice(restoreStart, restoreEnd)
  assert.match(restoreHtml, /两端/)
  assert.match(restoreHtml, new RegExp(`${firstSource} → ${relation.source_node_uuid}`))

  const noChangeStaleRestore = {
    ...staleRestore,
    original_source_node_uuid: firstSource,
    source_node_uuid: firstSource,
  }
  const noChangeHtml = renderToStaticMarkup(React.createElement(GraphCorrectionHistory, {
    history: [noChangeStaleRestore, firstEntry],
    revision: 2,
  }))
  assert.match(noChangeHtml, /两端/)
  assert.match(noChangeHtml, /两端均与原始识别一致/)
})

test('history does not fabricate a previous revision when the chain is incomplete', () => {
  const splitSource = 'entity-gap-source-cccccccc-cccc-4ccc-8ccc-cccccccccccc'
  const splitTarget = 'entity-gap-target-dddddddd-dddd-4ddd-8ddd-dddddddddddd'
  const firstEntry = {
    ...historyEntry,
    revision: 1,
    action: 'split',
    endpoint: 'source',
    original_source_node_uuid: relation.source_node_uuid,
    original_target_node_uuid: relation.target_node_uuid,
    source_node_uuid: splitSource,
    target_node_uuid: relation.target_node_uuid,
    raw_evidence_sha256: rawEvidenceSha256,
    actor: 'admin-a',
    reason: 'source entity was overly merged',
    created_at: '2026-12-21T10:00:00+00:00',
  }
  const thirdEntry = {
    ...firstEntry,
    revision: 3,
    action: 'restore',
    endpoint: 'source',
    source_node_uuid: relation.source_node_uuid,
    target_node_uuid: splitTarget,
    actor: 'admin-b',
    reason: 'missing previous revision',
    created_at: '2026-12-21T12:00:00+00:00',
  }
  const orphanHtml = renderToStaticMarkup(React.createElement(GraphCorrectionHistory, {
    history: [thirdEntry],
    revision: 3,
  }))
  assert.match(orphanHtml, /缺少前一修订记录/)
  assert.doesNotMatch(orphanHtml, /→/)
  assert.doesNotMatch(orphanHtml, new RegExp(relation.target_node_uuid))
  assert.doesNotMatch(orphanHtml, /两端/)

  const gapHtml = renderToStaticMarkup(React.createElement(GraphCorrectionHistory, {
    history: [thirdEntry, firstEntry],
    revision: 3,
  }))
  const thirdStart = gapHtml.indexOf('修订 v3')
  const thirdEnd = gapHtml.indexOf('</li>', thirdStart)
  const thirdHtml = gapHtml.slice(thirdStart, thirdEnd)
  assert.match(thirdHtml, /缺少前一修订记录/)
  assert.doesNotMatch(thirdHtml, /→/)
  assert.doesNotMatch(thirdHtml, new RegExp(splitSource))
  const firstStart = gapHtml.indexOf('修订 v1')
  const firstEnd = gapHtml.indexOf('</li>', firstStart)
  const firstHtml = gapHtml.slice(firstStart, firstEnd)
  assert.match(firstHtml, new RegExp(`${relation.source_node_uuid} → ${splitSource}`))
})

test('correction panel shows scoped wording, accessible controls, candidates, and confirmation', () => {
  assert.equal(typeof GraphEndpointCorrectionView, 'function')
  const candidates = buildCorrectionCandidates({
    relations: otherRelations,
    relation,
    endpoint: 'source',
  })
  const form = {
    endpoint: 'source',
    action: 'merge',
    targetValue: candidates[0].value,
    reason: 'merge source endpoint',
  }
  const html = renderToStaticMarkup(React.createElement(GraphEndpointCorrectionView, {
    panelId: 'correction-panel',
    expanded: true,
    relation,
    graphScope: 'scope-a',
    candidates,
    data: correctionResponse,
    loadStatus: 'ready',
    loadError: '',
    form,
    confirming: false,
    pendingPayload: null,
    saving: false,
    saveError: '',
    saveConflict: false,
    successMessage: '',
    onChange: () => {},
    onPrepare: () => {},
    onConfirm: () => {},
    onCancelConfirm: () => {},
    onRefresh: () => {},
    onRetryLoad: () => {},
  }))
  assert.match(html, /aria-expanded="true"/)
  assert.match(html, /role="region"/)
  assert.match(html, /修订实体/)
  assert.match(html, /仅修订当前关系/)
  assert.match(html, /不会替换全图/)
  assert.match(html, /入图时/)
  assert.match(html, /归并记录/)
  assert.match(html, /重新复核/)
  assert.match(html, /Synthetic Source/)
  assert.match(html, /entity-s/)
  assert.match(html, /Synthetic Target/)
  assert.match(html, /entity-t/)
  assert.match(html, /type="radio"/)
  assert.match(html, /拆为独立实体/)
  assert.match(html, /并入另一条可见关系的实体/)
  assert.match(html, /还原原始识别/)
  assert.match(html, /<select/)
  assert.doesNotMatch(html, /<input[^>]*type="text"/)
  assert.match(html, /Synthetic Other B/)
  assert.match(html, /修订原因/)
  assert.match(html, /maxlength="2000"/i)
  assert.match(html, /required/)
  assert.match(html, /提交修订/)
  assert.match(html, /当前修订/)
  assert.match(html, /v1\b/)
  assert.match(html, new RegExp(historyEntry.actor))
  assert.match(html, new RegExp(historyEntry.reason))
  assert.match(html, /拆为独立实体/)
  assert.match(html, new RegExp(historyEntry.source_node_uuid))

  const confirmPayload = buildCorrectionPayload({
    relation,
    relations: otherRelations,
    graphScope: 'scope-a',
    revision: 1,
    rawEvidenceSha256,
    action: 'merge',
    endpoint: 'source',
    reason: 'merge source endpoint',
    targetValue: candidates[0].value,
  })
  const confirmingHtml = renderToStaticMarkup(React.createElement(GraphEndpointCorrectionView, {
    panelId: 'correction-panel',
    expanded: true,
    relation,
    graphScope: 'scope-a',
    candidates,
    data: correctionResponse,
    loadStatus: 'ready',
    loadError: '',
    form,
    confirming: true,
    pendingPayload: confirmPayload,
    saving: false,
    saveError: '',
    saveConflict: false,
    successMessage: '',
    onChange: () => {},
    onPrepare: () => {},
    onConfirm: () => {},
    onCancelConfirm: () => {},
    onRefresh: () => {},
    onRetryLoad: () => {},
  }))
  assert.match(confirmingHtml, /确认实体修订/)
  assert.match(confirmingHtml, /仅影响当前关系/)
  assert.match(confirmingHtml, /确认提交修订/)
  assert.match(confirmingHtml, /返回修改/)
  assert.match(confirmingHtml, /须重新复核/)
  assert.match(confirmingHtml, /merge source endpoint/)

  const staleHtml = renderToStaticMarkup(React.createElement(GraphEndpointCorrectionView, {
    panelId: 'correction-panel',
    expanded: true,
    relation: { ...relation, correction_stale: true },
    graphScope: 'scope-a',
    candidates,
    data: correctionResponse,
    loadStatus: 'ready',
    loadError: '',
    form: { endpoint: 'source', action: 'restore', targetValue: '', reason: 'restore' },
    confirming: false,
    pendingPayload: null,
    saving: false,
    saveError: '',
    saveConflict: false,
    successMessage: '',
    onChange: () => {},
    onPrepare: () => {},
    onConfirm: () => {},
    onCancelConfirm: () => {},
    onRefresh: () => {},
    onRetryLoad: () => {},
  }))
  assert.match(staleHtml, /修订已过期/)
  assert.match(staleHtml, /禁止复核/)
  assert.match(staleHtml, /仅可还原原始识别/)
  assert.match(staleHtml, /两端/)
  assert.match(staleHtml, /最新原图/)
  assert.match(staleHtml, /重新复核/)
  assert.doesNotMatch(staleHtml, /name="correction-panel-endpoint"/)
  assert.match(staleHtml, /<input(?=[^>]*type="radio")(?=[^>]*value="split")(?=[^>]*disabled="")[^>]*>/)
  assert.match(staleHtml, /<input(?=[^>]*type="radio")(?=[^>]*value="merge")(?=[^>]*disabled="")[^>]*>/)
  assert.match(staleHtml, /<input(?=[^>]*type="radio")(?=[^>]*value="restore")(?=[^>]*checked="")[^>]*>/)

  const freshRestoreHtml = renderToStaticMarkup(React.createElement(GraphEndpointCorrectionView, {
    panelId: 'correction-panel',
    expanded: true,
    relation,
    graphScope: 'scope-a',
    candidates,
    data: correctionResponse,
    loadStatus: 'ready',
    loadError: '',
    form: { endpoint: 'source', action: 'restore', targetValue: '', reason: 'restore source' },
    confirming: false,
    pendingPayload: null,
    saving: false,
    saveError: '',
    saveConflict: false,
    successMessage: '',
    onChange: () => {},
    onPrepare: () => {},
    onConfirm: () => {},
    onCancelConfirm: () => {},
    onRefresh: () => {},
    onRetryLoad: () => {},
  }))
  assert.match(freshRestoreHtml, /仅还原所选已修订端点/)
  assert.match(freshRestoreHtml, /未修订，无需还原/)
  assert.match(freshRestoreHtml, /<input(?=[^>]*name="correction-panel-endpoint")(?=[^>]*value="source")(?=[^>]*checked="")[^>]*>/)
  assert.match(freshRestoreHtml, /<input(?=[^>]*name="correction-panel-endpoint")(?=[^>]*value="target")(?=[^>]*disabled="")[^>]*>/)

  const staleRestorePayload = buildCorrectionPayload({
    relation: { ...relation, correction_stale: true },
    relations: otherRelations,
    graphScope: 'scope-a',
    revision: 1,
    rawEvidenceSha256,
    action: 'restore',
    endpoint: '',
    reason: 'restore stale relation',
  })
  const staleConfirmHtml = renderToStaticMarkup(React.createElement(GraphEndpointCorrectionView, {
    panelId: 'correction-panel',
    expanded: true,
    relation: { ...relation, correction_stale: true },
    graphScope: 'scope-a',
    candidates,
    data: correctionResponse,
    loadStatus: 'ready',
    loadError: '',
    form: { endpoint: '', action: 'restore', targetValue: '', reason: 'restore stale relation' },
    confirming: true,
    pendingPayload: staleRestorePayload,
    saving: false,
    saveError: '',
    saveConflict: false,
    successMessage: '',
    onChange: () => {},
    onPrepare: () => {},
    onConfirm: () => {},
    onCancelConfirm: () => {},
    onRefresh: () => {},
    onRetryLoad: () => {},
  }))
  assert.match(staleConfirmHtml, /确认实体修订/)
  assert.match(staleConfirmHtml, /两端/)
  assert.match(staleConfirmHtml, /起点/)
  assert.match(staleConfirmHtml, /Synthetic Source/)
  assert.match(staleConfirmHtml, /终点/)
  assert.match(staleConfirmHtml, /Synthetic Target/)
  assert.match(staleConfirmHtml, /最新原图/)
  assert.match(staleConfirmHtml, /重新复核/)
  assert.match(staleConfirmHtml, /确认提交修订/)

  const conflictHtml = renderToStaticMarkup(React.createElement(GraphEndpointCorrectionView, {
    panelId: 'correction-panel',
    expanded: true,
    relation,
    graphScope: 'scope-a',
    candidates,
    data: null,
    loadStatus: 'conflict',
    loadError: '关系修订版本已变化，请重新检索刷新后再修订。',
    form: { endpoint: '', action: 'split', targetValue: '', reason: '' },
    confirming: false,
    pendingPayload: null,
    saving: false,
    saveError: '',
    saveConflict: false,
    successMessage: '',
    onRefresh: () => {},
    onRetryLoad: () => {},
  }))
  assert.match(conflictHtml, /重新检索刷新/)
  assert.match(conflictHtml, /重新检索/)
  assert.match(conflictHtml, /type="button"/)
})

test('description helpers summarize merge and restore payloads for confirmation', () => {
  const candidates = buildCorrectionCandidates({
    relations: otherRelations,
    relation,
    endpoint: 'source',
  })
  const mergePayload = buildCorrectionPayload({
    relation,
    relations: otherRelations,
    graphScope: 'scope-a',
    revision: 1,
    rawEvidenceSha256,
    action: 'merge',
    endpoint: 'source',
    reason: 'merge source',
    targetValue: candidates[0].value,
  })
  const summary = describeCorrectionPayload(mergePayload, relation, otherRelations)
  assert.match(summary, /起点/)
  assert.match(summary, /Synthetic Other B/)
  assert.match(summary, /entity-o/)
  const restoreSummary = describeCorrectionPayload({
    action: 'restore',
    endpoint: 'target',
    reason: 'restore target',
  }, relation, otherRelations)
  assert.match(restoreSummary, /终点/)
  assert.match(restoreSummary, /还原原始识别/)
  assert.match(restoreSummary, /仅此端点/)
})

test('relation selection after correction prefers the preserved relation when present', () => {
  assert.equal(typeof selectGraphRelationAfterSearch, 'function')
  const relations = [{ uuid: 'edge-a' }, { uuid: 'edge-b' }]
  assert.equal(selectGraphRelationAfterSearch(relations, 'edge-b'), 'edge-b')
  assert.equal(selectGraphRelationAfterSearch(relations, 'edge-gone'), 'edge-a')
  assert.equal(selectGraphRelationAfterSearch([], 'edge-b'), '')
  assert.equal(selectGraphRelationAfterSearch(null, 'edge-b'), '')
})

test('stale correction blocks graph review submission in the main workspace', () => {
  assert.equal(typeof main.canSubmitGraphReview, 'function')
  const base = {
    saving: false,
    evidenceState: { loading: false, error: '' },
    sourceStates: {},
    evidence: [],
  }
  assert.equal(main.canSubmitGraphReview(base), true)
  assert.equal(main.canSubmitGraphReview({ ...base, correctionStale: true }), false)
})

test('endpoint correction styles keep controls compact, keyboard-visible, and overflow-safe', () => {
  const styles = readFileSync(new URL('../src/GraphEndpointCorrection.css', import.meta.url), 'utf8')
  assert.match(styles, /\.graph-endpoint-correction-toggle[\s\S]*?:focus-visible/)
  assert.match(styles, /overflow-wrap:\s*anywhere/)
  assert.match(styles, /word-break:\s*break-word/)
  assert.match(styles, /min-width:\s*0/)
  assert.match(styles, /@media\s*\(max-width:/)
})
