import assert from 'node:assert/strict'
import test from 'node:test'
import { documentsApi, graphApi, scenariosApi } from '../src/api.js'

const SPECIAL_SEGMENT = '样例 1/2?x=3#frag&a=b%c'
const ENCODED_SPECIAL = encodeURIComponent(SPECIAL_SEGMENT)

function setupFetchFixture() {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem() {
      return null
    },
    setItem() {},
    removeItem() {},
  }
  globalThis.fetch = async (url, options = {}) => {
    calls.push({
      url,
      method: options.method ?? 'GET',
      headers: options.headers,
      body: options.body,
    })
    return {
      ok: true,
      status: 200,
      headers: { get: () => null },
      json: async () => ({}),
      blob: async () => new Blob(['synthetic']),
    }
  }
  return {
    calls,
    restore() {
      globalThis.sessionStorage = previousSessionStorage
      globalThis.fetch = previousFetch
    },
  }
}

async function assertTransportCases(cases) {
  const fixture = setupFetchFixture()
  try {
    for (const [index, testCase] of cases.entries()) {
      await testCase.run()
      const call = fixture.calls[index]
      assert.ok(call, testCase.name)
      assert.equal(call.url, testCase.url, testCase.name)
      assert.equal(call.method, testCase.method, testCase.name)
      if ('body' in testCase) assert.equal(call.body, testCase.body, testCase.name)
      if ('idempotencyKey' in testCase) {
        assert.equal(call.headers['Idempotency-Key'], testCase.idempotencyKey, testCase.name)
      }
    }
    assert.equal(fixture.calls.length, cases.length)
  } finally {
    fixture.restore()
  }
}

test('encodes each dynamic path segment once for special synthetic identifiers', async () => {
  const values = { title: '合成模板' }
  const decision = { decision: 'approve' }
  await assertTransportCases([
    {
      name: 'scenariosApi.createVersion',
      method: 'POST',
      url: `/api/v1/scenarios/templates/${ENCODED_SPECIAL}/versions?expected_version=4`,
      body: JSON.stringify(values),
      run: () => scenariosApi.createVersion(SPECIAL_SEGMENT, values, 4),
    },
    {
      name: 'scenariosApi.submitForReview',
      method: 'POST',
      url: `/api/v1/scenarios/templates/${ENCODED_SPECIAL}/versions/${ENCODED_SPECIAL}/submit`,
      run: () => scenariosApi.submitForReview(SPECIAL_SEGMENT, SPECIAL_SEGMENT),
    },
    {
      name: 'scenariosApi.review',
      method: 'POST',
      url: `/api/v1/scenarios/templates/${ENCODED_SPECIAL}/versions/${ENCODED_SPECIAL}/review`,
      body: JSON.stringify(decision),
      run: () => scenariosApi.review(SPECIAL_SEGMENT, SPECIAL_SEGMENT, decision),
    },
    {
      name: 'scenariosApi.diff',
      method: 'GET',
      url: `/api/v1/scenarios/templates/${ENCODED_SPECIAL}/versions/diff?from_version=1&to_version=2`,
      run: () => scenariosApi.diff(SPECIAL_SEGMENT, 1, 2),
    },
    {
      name: 'scenariosApi.publish',
      method: 'POST',
      url: `/api/v1/scenarios/templates/${ENCODED_SPECIAL}/versions/${ENCODED_SPECIAL}/publish`,
      run: () => scenariosApi.publish(SPECIAL_SEGMENT, SPECIAL_SEGMENT),
    },
    {
      name: 'scenariosApi.deactivate',
      method: 'POST',
      url: `/api/v1/scenarios/templates/${ENCODED_SPECIAL}/versions/${ENCODED_SPECIAL}/deactivate`,
      run: () => scenariosApi.deactivate(SPECIAL_SEGMENT, SPECIAL_SEGMENT),
    },
    {
      name: 'scenariosApi.getSnapshot',
      method: 'GET',
      url: `/api/v1/scenarios/instances/${ENCODED_SPECIAL}/snapshots/${ENCODED_SPECIAL}`,
      run: () => scenariosApi.getSnapshot(SPECIAL_SEGMENT, SPECIAL_SEGMENT),
    },
    {
      name: 'scenariosApi.getInstantiation',
      method: 'GET',
      url: `/api/v1/scenarios/instances/${ENCODED_SPECIAL}/snapshots/${ENCODED_SPECIAL}/instantiation`,
      run: () => scenariosApi.getInstantiation(SPECIAL_SEGMENT, SPECIAL_SEGMENT),
    },
    {
      name: 'documentsApi.pageImage',
      method: 'GET',
      url: `/api/v1/documents/${ENCODED_SPECIAL}/pages/${ENCODED_SPECIAL}/image`,
      run: () => documentsApi.pageImage(SPECIAL_SEGMENT, SPECIAL_SEGMENT),
    },
    {
      name: 'documentsApi.pageImage with region',
      method: 'GET',
      url: `/api/v1/documents/${ENCODED_SPECIAL}/pages/${ENCODED_SPECIAL}/image?region=0.1%2C0.2%2C0.8%2C0.9`,
      run: () => documentsApi.pageImage(SPECIAL_SEGMENT, SPECIAL_SEGMENT, {
        region: [0.1, 0.2, 0.8, 0.9],
      }),
    },
    {
      name: 'documentsApi.enrichPage',
      method: 'POST',
      url: `/api/v1/documents/${ENCODED_SPECIAL}/pages/${ENCODED_SPECIAL}/enrich`,
      run: () => documentsApi.enrichPage(SPECIAL_SEGMENT, SPECIAL_SEGMENT),
    },
    {
      name: 'documentsApi.ingest',
      method: 'POST',
      url: `/api/v1/documents/${ENCODED_SPECIAL}/ingest?allow_unresolved_pages=true`,
      idempotencyKey: 'synthetic-idempotency-key',
      run: () => documentsApi.ingest(SPECIAL_SEGMENT, true, 'synthetic-idempotency-key'),
    },
  ])
})

test('keeps ordinary identifiers and numeric segments unchanged', async () => {
  const values = { title: 'Synthetic template' }
  const decision = { decision: 'approve' }
  await assertTransportCases([
    {
      name: 'scenariosApi.createVersion',
      method: 'POST',
      url: '/api/v1/scenarios/templates/template-123/versions?expected_version=2',
      body: JSON.stringify(values),
      run: () => scenariosApi.createVersion('template-123', values, 2),
    },
    {
      name: 'scenariosApi.submitForReview',
      method: 'POST',
      url: '/api/v1/scenarios/templates/template-123/versions/2/submit',
      run: () => scenariosApi.submitForReview('template-123', 2),
    },
    {
      name: 'scenariosApi.review',
      method: 'POST',
      url: '/api/v1/scenarios/templates/template-123/versions/2/review',
      body: JSON.stringify(decision),
      run: () => scenariosApi.review('template-123', 2, decision),
    },
    {
      name: 'scenariosApi.diff',
      method: 'GET',
      url: '/api/v1/scenarios/templates/template-123/versions/diff?from_version=1&to_version=2',
      run: () => scenariosApi.diff('template-123', 1, 2),
    },
    {
      name: 'scenariosApi.publish',
      method: 'POST',
      url: '/api/v1/scenarios/templates/template-123/versions/2/publish',
      run: () => scenariosApi.publish('template-123', 2),
    },
    {
      name: 'scenariosApi.deactivate',
      method: 'POST',
      url: '/api/v1/scenarios/templates/template-123/versions/2/deactivate',
      run: () => scenariosApi.deactivate('template-123', 2),
    },
    {
      name: 'scenariosApi.getSnapshot',
      method: 'GET',
      url: '/api/v1/scenarios/instances/scenario-789/snapshots/2',
      run: () => scenariosApi.getSnapshot('scenario-789', 2),
    },
    {
      name: 'scenariosApi.getInstantiation',
      method: 'GET',
      url: '/api/v1/scenarios/instances/scenario-789/snapshots/2/instantiation',
      run: () => scenariosApi.getInstantiation('scenario-789', 2),
    },
    {
      name: 'documentsApi.pageImage',
      method: 'GET',
      url: '/api/v1/documents/doc-456/pages/3/image',
      run: () => documentsApi.pageImage('doc-456', 3),
    },
    {
      name: 'documentsApi.pageImage with region',
      method: 'GET',
      url: '/api/v1/documents/doc-456/pages/3/image?region=0%2C0%2C0.5%2C0.5',
      run: () => documentsApi.pageImage('doc-456', 3, { region: [0, 0, 0.5, 0.5] }),
    },
    {
      name: 'documentsApi.enrichPage',
      method: 'POST',
      url: '/api/v1/documents/doc-456/pages/3/enrich',
      run: () => documentsApi.enrichPage('doc-456', 3),
    },
    {
      name: 'documentsApi.ingest',
      method: 'POST',
      url: '/api/v1/documents/doc-456/ingest',
      run: () => documentsApi.ingest('doc-456'),
    },
  ])
})

test('graph search sends exact relation filter values and omits blank ones', async () => {
  await assertTransportCases([
    {
      name: 'graphApi.search keeps surrounding whitespace in an exact relation name',
      method: 'GET',
      url: '/api/v1/graph/search?graph_scope=scope-a&query=alpha&limit=10&relation_type=+CONNECTED_TO+',
      run: () => graphApi.search('scope-a', 'alpha', 10, { relation_type: ' CONNECTED_TO ' }),
    },
    {
      name: 'graphApi.search omits a blank relation name',
      method: 'GET',
      url: '/api/v1/graph/search?graph_scope=scope-a&query=alpha&limit=10',
      run: () => graphApi.search('scope-a', 'alpha', 10, { relation_type: '   ' }),
    },
  ])
})
