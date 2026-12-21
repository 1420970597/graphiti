import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import { graphApi } from '../src/api.js'

let vite
let GraphResolutionDetails
let GraphResolutionRecords
let canViewGraphResolution
let isCurrentResolutionResponse
let isResolutionResponseMatchingEvidence
let resolutionExpansionPlan
let selectResolutionMatches

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    GraphResolutionDetails,
    GraphResolutionRecords,
    canViewGraphResolution,
    isCurrentResolutionResponse,
    isResolutionResponseMatchingEvidence,
    resolutionExpansionPlan,
    selectResolutionMatches,
  } = await vite.ssrLoadModule('/src/GraphResolutionDetails.jsx'))
})

after(async () => {
  await vite?.close()
})

const relation = {
  uuid: 'edge-current-11111111-1111-4111-8111-111111111111',
  name: 'LINKS_TO',
  source_node_uuid: 'entity-source-22222222-2222-4222-8222-222222222222',
  source_name: 'Synthetic Source',
  target_node_uuid: 'entity-target-33333333-3333-4333-8333-333333333333',
  target_name: 'Synthetic Target',
}

const evidence = {
  episode_id: 'episode-44444444-4444-4444-8444-444444444444',
  document_id: 'doc-55555555-5555-4555-8555-555555555555',
  chunk_id: 'chunk-66666666-6666-4666-8666-666666666666',
  source_title: 'Synthetic Field Manual',
}

const resolutionResponse = {
  episode_id: evidence.episode_id,
  document_id: evidence.document_id,
  chunk_id: evidence.chunk_id,
  available: true,
  entities: [
    {
      extracted_uuid: 'extracted-source-77777777-7777-4777-8777-777777777777',
      resolved_uuid: relation.source_node_uuid,
      candidate_uuids: ['candidate-a-88888888-8888-4888-8888-888888888888', 'candidate-b'],
    },
    {
      extracted_uuid: relation.target_node_uuid,
      resolved_uuid: 'resolved-target-99999999-9999-4999-8999-999999999999',
      candidate_uuids: ['candidate-c'],
    },
    {
      extracted_uuid: 'candidate-only-record',
      resolved_uuid: 'candidate-only-unrelated',
      candidate_uuids: [relation.source_node_uuid],
    },
    {
      extracted_uuid: 'unrelated-extracted',
      resolved_uuid: 'unrelated-resolved',
      candidate_uuids: [],
    },
  ],
  relations: [
    { edge_uuid: relation.uuid, action: 'reused' },
    { edge_uuid: 'other-edge-unrelated', action: 'created' },
  ],
}

test('only data_admin and system_admin can see the compact graph resolution entry', () => {
  assert.equal(typeof canViewGraphResolution, 'function')
  assert.equal(canViewGraphResolution(['data_admin']), true)
  assert.equal(canViewGraphResolution(['system_admin']), true)
  assert.equal(canViewGraphResolution(['read_only', 'system_admin']), true)
  for (const roles of [[], ['read_only'], ['reviewer'], ['data_preparer'], ['reviewer', 'data_preparer']]) {
    assert.equal(canViewGraphResolution(roles), false)
    const markup = renderToStaticMarkup(React.createElement(GraphResolutionDetails, {
      evidence,
      relation,
      graphScope: 'scope-a',
      roles,
    }))
    assert.equal(markup, '')
  }

  const adminMarkup = renderToStaticMarkup(React.createElement(GraphResolutionDetails, {
    evidence,
    relation,
    graphScope: 'scope-a',
    roles: ['data_admin'],
    resolutionLoader: async () => resolutionResponse,
  }))
  assert.match(adminMarkup, /归并记录/)
  assert.match(adminMarkup, /aria-expanded="false"/)
  assert.doesNotMatch(adminMarkup, /正在读取归并记录/)
})

test('resolution lookup is planned only on user expansion and avoids duplicate requests', () => {
  assert.equal(typeof resolutionExpansionPlan, 'function')
  assert.deepEqual(resolutionExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'idle',
    loadedContextKey: '',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: true, load: true })
  assert.deepEqual(resolutionExpansionPlan({
    expanded: true,
    allowed: true,
    status: 'ready',
    loadedContextKey: 'scope-a|relation|episode',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: false, load: false })
  assert.deepEqual(resolutionExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'loading',
    loadedContextKey: 'scope-a|relation|episode',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: true, load: false })
  assert.deepEqual(resolutionExpansionPlan({
    expanded: false,
    allowed: true,
    status: 'ready',
    loadedContextKey: 'old-context',
    contextKey: 'new-context',
  }), { expanded: true, load: true })
  assert.deepEqual(resolutionExpansionPlan({
    expanded: false,
    allowed: false,
    status: 'idle',
    loadedContextKey: '',
    contextKey: 'scope-a|relation|episode',
  }), { expanded: false, load: false })

  let calls = 0
  const markup = renderToStaticMarkup(React.createElement(GraphResolutionDetails, {
    evidence,
    relation,
    graphScope: 'scope-a',
    roles: ['system_admin'],
    resolutionLoader: async () => {
      calls += 1
      return resolutionResponse
    },
  }))
  assert.equal(calls, 0)
  assert.doesNotMatch(markup, /正在读取归并记录/)
  assert.doesNotMatch(markup, /extracted-source-77777777/)
})

test('episode resolution API uses the existing request helper with an encoded episode id', async () => {
  assert.equal(typeof graphApi.getEpisodeResolution, 'function')
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem: (key) => (key === 'graphitiBusinessToken' ? 'token-1' : null),
  }
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options })
    return {
      ok: true,
      status: 200,
      json: async () => resolutionResponse,
    }
  }
  try {
    const result = await graphApi.getEpisodeResolution('episode/1 2', 'scope/a')
    assert.equal(result.episode_id, evidence.episode_id)
    assert.equal(calls.length, 1)
    assert.equal(
      calls[0].url,
      '/api/v1/graph/episodes/episode%2F1%202/resolution?graph_scope=scope%2Fa',
    )
    assert.equal(calls[0].options.headers.Authorization, 'Bearer token-1')
    assert.equal(calls[0].options.method, undefined)
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
  }
})

test('current relation and both endpoints match records while candidates stay candidates', () => {
  assert.equal(typeof selectResolutionMatches, 'function')
  const matches = selectResolutionMatches(resolutionResponse, relation)
  assert.deepEqual(matches.relations, [{ edge_uuid: relation.uuid, action: 'reused' }])
  assert.equal(matches.endpoints.length, 2)
  assert.equal(matches.endpoints[0].role, 'source')
  assert.deepEqual(
    matches.endpoints[0].records.map((record) => record.extracted_uuid),
    ['extracted-source-77777777-7777-4777-8777-777777777777'],
  )
  assert.equal(matches.endpoints[1].role, 'target')
  assert.deepEqual(
    matches.endpoints[1].records.map((record) => record.extracted_uuid),
    [relation.target_node_uuid],
  )
  assert.equal(
    matches.endpoints[0].records.some((record) => record.extracted_uuid === 'candidate-only-record'),
    false,
  )

  const html = renderToStaticMarkup(React.createElement(GraphResolutionRecords, {
    response: resolutionResponse,
    relation,
  }))
  assert.match(html, /当前关系/)
  assert.match(html, /复用/)
  assert.match(html, new RegExp(relation.uuid))
  assert.match(html, /extracted-source-77777777-7777-4777-8777-777777777777/)
  assert.match(html, new RegExp(relation.source_node_uuid))
  assert.match(html, new RegExp(relation.target_node_uuid))
  assert.match(html, /resolved-target-99999999-9999-4999-8999-999999999999/)
  assert.match(html, /候选.*仅候选/)
  assert.match(html, /candidate-a-88888888-8888-4888-8888-888888888888/)
  assert.doesNotMatch(html, /other-edge-unrelated/)
  assert.doesNotMatch(html, /unrelated-resolved/)
  assert.doesNotMatch(html, /candidate-only-unrelated/)
  assert.doesNotMatch(html, /人工审核|已确认/)
})

test('unavailable history and missing matches are never shown as zero or confirmed defaults', () => {
  const unavailableHtml = renderToStaticMarkup(React.createElement(GraphResolutionRecords, {
    response: {
      episode_id: evidence.episode_id,
      document_id: evidence.document_id,
      chunk_id: evidence.chunk_id,
      available: false,
      entities: [],
      relations: [],
    },
    relation,
  }))
  assert.match(unavailableHtml, /历史归并记录不可用/)
  assert.doesNotMatch(unavailableHtml, />0<|0 条|新建|复用|已确认/)

  const noMatchHtml = renderToStaticMarkup(React.createElement(GraphResolutionRecords, {
    response: resolutionResponse,
    relation: {
      ...relation,
      uuid: 'edge-missing',
      source_node_uuid: 'missing-source',
      target_node_uuid: 'missing-target',
    },
  }))
  assert.match(noMatchHtml, /没有归并记录/)
  assert.doesNotMatch(noMatchHtml, /新建|复用|已确认/)
})

test('responses must match the requested evidence identity and contract schema', () => {
  assert.equal(typeof isResolutionResponseMatchingEvidence, 'function')
  assert.equal(isResolutionResponseMatchingEvidence(resolutionResponse, evidence), true)
  assert.equal(isResolutionResponseMatchingEvidence(
    { ...resolutionResponse, episode_id: 'episode-other' },
    evidence,
  ), false)
  assert.equal(isResolutionResponseMatchingEvidence(
    { ...resolutionResponse, document_id: 'doc-other' },
    evidence,
  ), false)
  assert.equal(isResolutionResponseMatchingEvidence(
    { ...resolutionResponse, chunk_id: 'chunk-other' },
    evidence,
  ), false)
  assert.equal(isResolutionResponseMatchingEvidence(
    { ...resolutionResponse, available: 'yes' },
    evidence,
  ), false)
  assert.equal(isResolutionResponseMatchingEvidence(
    {
      ...resolutionResponse,
      entities: [{ extracted_uuid: 'a', resolved_uuid: 'b' }],
    },
    evidence,
  ), false)
  assert.equal(isResolutionResponseMatchingEvidence(
    {
      ...resolutionResponse,
      relations: [{ edge_uuid: relation.uuid, action: 'merged' }],
    },
    evidence,
  ), false)
  assert.equal(isResolutionResponseMatchingEvidence(null, evidence), false)
  assert.equal(isResolutionResponseMatchingEvidence(resolutionResponse, {}), false)
})

test('stale, cross-account, and unauthorized resolution responses are ignored', () => {
  assert.equal(typeof isCurrentResolutionResponse, 'function')
  const current = {
    requestId: 2,
    activeRequestId: 2,
    contextKey: 'scope-a|relation|episode',
    activeContextKey: 'scope-a|relation|episode',
    sessionKey: 'admin-a',
    activeSessionKey: 'admin-a',
    allowed: true,
  }
  assert.equal(isCurrentResolutionResponse(current), true)
  assert.equal(isCurrentResolutionResponse({ ...current, requestId: 1 }), false)
  assert.equal(isCurrentResolutionResponse({ ...current, activeContextKey: 'scope-b|relation|episode' }), false)
  assert.equal(isCurrentResolutionResponse({ ...current, activeSessionKey: 'admin-b' }), false)
  assert.equal(isCurrentResolutionResponse({ ...current, allowed: false }), false)
})

test('resolution detail styles keep entries compact, keyboard-visible, and UUIDs wrapping', () => {
  const styles = readFileSync(new URL('../src/GraphResolutionDetails.css', import.meta.url), 'utf8')
  assert.match(styles, /\.graph-resolution-toggle[\s\S]*?:focus-visible/)
  assert.match(styles, /overflow-wrap:\s*anywhere/)
  assert.match(styles, /word-break:\s*break-word/)
})
