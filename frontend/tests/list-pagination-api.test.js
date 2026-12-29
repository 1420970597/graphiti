import assert from 'node:assert/strict'
import test from 'node:test'

import { datasetsApi, documentsApi, generationApi, samplesApi, scenariosApi, usersApi } from '../src/api.js'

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
    await datasetsApi.exportOptions({ limit: 100 })
    await documentsApi.stats()
    await usersApi.list({ limit: 25, offset: 25 })
    await generationApi.listTasks({ limit: 25, offset: 50 })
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
      { url: '/api/v1/datasets/export/options?limit=100', method: 'GET' },
      { url: '/api/v1/documents/stats', method: 'GET' },
      { url: '/api/v1/users?limit=25&offset=25', method: 'GET' },
      { url: '/api/v1/tasks?limit=25&offset=50', method: 'GET' },
    ])
  } finally {
    fixture.restore()
  }
})
