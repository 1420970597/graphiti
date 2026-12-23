import assert from 'node:assert/strict'
import test from 'node:test'

import { datasetsApi, documentsApi, generationApi, samplesApi, scenariosApi } from '../src/api.js'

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
    calls.push({ url, method: options.method ?? 'GET' })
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

test('list APIs send explicit bounded page parameters', async () => {
  const fixture = setupFetchFixture()
  try {
    await samplesApi.list({ taskId: 'task-1', status: 'approved' })
    await samplesApi.page({
      taskId: 'task-1',
      status: 'approved',
      search: 'needle',
      limit: 25,
      offset: 50,
    })
    await samplesApi.counts({ taskId: 'task-1', status: 'approved', search: 'needle' })
    await documentsApi.list('corpus-a', { search: 'needle', limit: 26, offset: 25 })
    await scenariosApi.list('synthetic', '', { limit: 25, offset: 50 })
    await datasetsApi.listExports({ limit: 21, offset: 20 })
    await datasetsApi.listExports()
    await generationApi.questionCandidates('task-1', { limit: 25, offset: 50, revision: 'rev-1' })
    await generationApi.questionCandidates('task-1')
    assert.deepEqual(fixture.calls, [
      { url: '/api/v1/samples?task_id=task-1&status=approved', method: 'GET' },
      {
        url: '/api/v1/samples/page?limit=25&task_id=task-1&status=approved&search=needle&offset=50',
        method: 'GET',
      },
      {
        url: '/api/v1/samples/counts?task_id=task-1&status=approved&search=needle',
        method: 'GET',
      },
      {
        url: '/api/v1/documents?corpus_id=corpus-a&search=needle&limit=26&offset=25',
        method: 'GET',
      },
      { url: '/api/v1/scenarios/templates?search=synthetic&limit=25&offset=50', method: 'GET' },
      { url: '/api/v1/datasets/exports?limit=21&offset=20', method: 'GET' },
      { url: '/api/v1/datasets/exports?limit=100', method: 'GET' },
      {
        url: '/api/v1/tasks/task-1/question-candidates?limit=25&offset=50&revision=rev-1',
        method: 'GET',
      },
      { url: '/api/v1/tasks/task-1/question-candidates?limit=25', method: 'GET' },
    ])
  } finally {
    fixture.restore()
  }
})
