import assert from 'node:assert/strict'
import test from 'node:test'
import { jobsApi } from '../src/api.js'
import {
  jobEventsMetadataFromHeaders,
  jobListMetadataFromHeaders,
  mergeJobEvents,
  readJobEventsMetadata,
  readJobListMetadata,
} from '../src/job-pagination.js'

function headers(values = {}) {
  const normalized = Object.fromEntries(
    Object.entries(values).map(([key, value]) => [key.toLowerCase(), String(value)]),
  )
  return {
    get(name) {
      return normalized[String(name).toLowerCase()] ?? null
    },
  }
}

function setupFetch(handler) {
  const previousFetch = globalThis.fetch
  const calls = []
  globalThis.fetch = async (url, options = {}) => {
    calls.push({ url, options })
    return handler(url)
  }
  return {
    calls,
    restore() {
      globalThis.fetch = previousFetch
    },
  }
}

function jsonResponse(payload, headerValues = {}) {
  return {
    ok: true,
    status: 200,
    headers: headers(headerValues),
    json: async () => payload,
  }
}

test('job list metadata is read from response headers without changing the array body', async () => {
  const payload = [{ job_id: 'job-old' }]
  const fixture = setupFetch(() => jsonResponse(payload, {
    'X-Total-Count': '60',
    'X-Limit': '25',
    'X-Offset': '25',
    'X-Next-Offset': '50',
  }))
  try {
    const result = await jobsApi.list({ limit: 25, offset: 25 })
    assert.deepEqual(result, payload)
    assert.equal(Object.keys(result).includes('jobListPageMetadata'), false)
    assert.deepEqual(readJobListMetadata(result), {
      total: 60,
      limit: 25,
      offset: 25,
      nextOffset: 50,
      hasMore: true,
    })
    assert.equal(fixture.calls[0].url, '/api/v1/jobs?limit=25&offset=25')
  } finally {
    fixture.restore()
  }
})

test('job list metadata handles final pages, empty pages, and old servers without headers', () => {
  assert.deepEqual(
    jobListMetadataFromHeaders(
      headers({ 'X-Total-Count': '3', 'X-Limit': '25', 'X-Offset': '0' }),
      { limit: 25, offset: 0 },
    ),
    { total: 3, limit: 25, offset: 0, nextOffset: null, hasMore: false },
  )
  assert.deepEqual(
    jobListMetadataFromHeaders(
      headers({ 'X-Total-Count': '3', 'X-Limit': '25', 'X-Offset': '50' }),
      { limit: 25, offset: 50 },
    ),
    { total: 3, limit: 25, offset: 50, nextOffset: null, hasMore: false },
  )
  assert.deepEqual(
    jobListMetadataFromHeaders(headers(), { limit: 25, offset: 25 }),
    { total: null, limit: 25, offset: 25, nextOffset: null, hasMore: false },
  )
  const invalidNext = jobListMetadataFromHeaders(
    headers({ 'X-Offset': '10', 'X-Next-Offset': '10' }),
    { limit: 25, offset: 10 },
  )
  assert.equal(invalidNext.nextOffset, null)
  assert.equal(invalidNext.hasMore, false)
})

test('job events read continuation headers and preserve the existing array body', async () => {
  const payload = [{ event_id: 9 }, { event_id: 10 }]
  const fixture = setupFetch((url) => jsonResponse(payload, {
    'X-Total-Count': '14',
    'X-Limit': url.includes('limit=10') ? '10' : '2',
    'X-Has-More': 'true',
    'X-Next-Before-Event-Id': '9',
  }))
  try {
    const result = await jobsApi.events('job-1', 2, { beforeEventId: 12 })
    assert.deepEqual(result, payload)
    assert.deepEqual(readJobEventsMetadata(result), {
      total: 14,
      limit: 2,
      hasMore: true,
      nextBeforeEventId: 9,
    })
    assert.equal(
      fixture.calls[0].url,
      '/api/v1/jobs/job-1/events?limit=2&before_event_id=12',
    )
    const initial = await jobsApi.events('job-1')
    assert.equal(fixture.calls[1].url, '/api/v1/jobs/job-1/events?limit=10')
    assert.deepEqual(readJobEventsMetadata(initial), {
      total: 14,
      limit: 10,
      hasMore: true,
      nextBeforeEventId: 9,
    })
  } finally {
    fixture.restore()
  }
})

test('job events metadata defaults to non-truncated when headers are absent', () => {
  assert.deepEqual(
    jobEventsMetadataFromHeaders(headers(), { limit: 10 }),
    { total: null, limit: 10, hasMore: false, nextBeforeEventId: null },
  )
  assert.deepEqual(
    jobEventsMetadataFromHeaders(
      headers({
        'X-Total-Count': '14',
        'X-Limit': '10',
        'X-Has-More': 'false',
      }),
      { limit: 10 },
    ),
    { total: 14, limit: 10, hasMore: false, nextBeforeEventId: null },
  )
  assert.deepEqual(
    jobEventsMetadataFromHeaders(
      headers({
        'X-Total-Count': '14',
        'X-Limit': '10',
        'X-Has-More': 'true',
        'X-Next-Before-Event-Id': '4',
      }),
      { limit: 10 },
    ),
    { total: 14, limit: 10, hasMore: true, nextBeforeEventId: 4 },
  )
})

test('merging event pages deduplicates by event_id and keeps newest first', () => {
  const merged = mergeJobEvents(
    [{ event_id: 5 }, { event_id: 4 }, { event_id: 4 }],
    [{ event_id: 3 }, { event_id: 4, status: 'updated' }, { event_id: 6 }],
  )
  assert.deepEqual(merged.map((event) => event.event_id), [6, 5, 4, 3])
  assert.equal(merged.find((event) => event.event_id === 4).status, 'updated')
  assert.deepEqual(mergeJobEvents(null, [{ event_id: 'bad' }, null]), [])
})
