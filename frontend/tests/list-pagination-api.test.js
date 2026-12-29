import assert from 'node:assert/strict'
import test from 'node:test'

import { datasetsApi, documentsApi, samplesApi, scenariosApi } from '../src/api.js'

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
    await samplesApi.list({ questionLocked: true })
    await samplesApi.page({ questionLocked: false, limit: 25, offset: 0 })
    await samplesApi.counts({ questionLocked: true })
    await documentsApi.list('corpus-a', { search: 'needle', limit: 26, offset: 25 })
    await scenariosApi.list('synthetic', '', { limit: 25, offset: 50 })
    await datasetsApi.listExports({ limit: 21, offset: 20 })
    await datasetsApi.listExports()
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
      { url: '/api/v1/samples?question_locked=true', method: 'GET' },
      { url: '/api/v1/samples/page?limit=25&question_locked=false', method: 'GET' },
      { url: '/api/v1/samples/counts?question_locked=true', method: 'GET' },
      {
        url: '/api/v1/documents?corpus_id=corpus-a&search=needle&limit=26&offset=25',
        method: 'GET',
      },
      { url: '/api/v1/scenarios/templates?search=synthetic&limit=25&offset=50', method: 'GET' },
      { url: '/api/v1/datasets/exports?limit=21&offset=20', method: 'GET' },
      { url: '/api/v1/datasets/exports?limit=100', method: 'GET' },
    ])
  } finally {
    fixture.restore()
  }
})

test('question review APIs patch encoded sample paths with JSON bodies', async () => {
  const previousSessionStorage = globalThis.sessionStorage
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.sessionStorage = {
    getItem: () => null,
    setItem() {},
    removeItem() {},
  }
  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, method: options.method, headers: options.headers, body: options.body })
    return {
      ok: true,
      status: 200,
      headers: { get: () => null },
      json: async () => ({}),
    }
  }
  try {
    await samplesApi.updateQuestion('sample/with space', { question: 'Edited?' })
    await samplesApi.setQuestionLock('sample/with space', { locked: true, reason: 'Checked' })
    assert.deepEqual(calls, [
      {
        url: '/api/v1/samples/sample%2Fwith%20space/question',
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: 'Edited?' }),
      },
      {
        url: '/api/v1/samples/sample%2Fwith%20space/question/lock',
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ locked: true, reason: 'Checked' }),
      },
    ])
  } finally {
    globalThis.sessionStorage = previousSessionStorage
    globalThis.fetch = previousFetch
  }
})
