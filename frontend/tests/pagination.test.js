import assert from 'node:assert/strict'
import test from 'node:test'

import {
  clampPageOffset,
  listMetadataFromHeaders,
  mergeTaskSampleCounts,
  readListMetadata,
  withListMetadata,
  nextPageOffset,
  pageRangeLabel,
  pageRequestKey,
  previousPageOffset,
  probePageSize,
  splitProbedPage,
} from '../src/pagination.js'

test('a probed page keeps the requested records and reports that more exist', () => {
  assert.deepEqual(splitProbedPage(['a', 'b', 'c'], 2), {
    items: ['a', 'b'],
    hasMore: true,
  })
  assert.deepEqual(splitProbedPage(['a', 'b'], 2), {
    items: ['a', 'b'],
    hasMore: false,
  })
  assert.deepEqual(splitProbedPage(['a'], 2), { items: ['a'], hasMore: false })
  assert.deepEqual(splitProbedPage(null, 2), { items: [], hasMore: false })
  assert.equal(probePageSize(20), 21)
})

test('request keys separate filters, tasks, and offsets so late pages cannot settle', () => {
  const first = pageRequestKey({ filter: 'needs_review', offset: 0 })
  assert.notEqual(first, pageRequestKey({ filter: 'needs_review', offset: 25 }))
  assert.notEqual(first, pageRequestKey({ filter: 'approved', offset: 0 }))
  assert.notEqual(first, pageRequestKey({ taskId: 'task-a', offset: 0 }))
  assert.notEqual(first, pageRequestKey({ filter: 'needs_review', search: 'needle', offset: 0 }))
  assert.equal(first, pageRequestKey({ filter: 'needs_review', offset: 0 }))
})

test('page navigation stays inside the available range', () => {
  assert.equal(nextPageOffset({ offset: 0, pageSize: 25, hasMore: true }), 25)
  assert.equal(nextPageOffset({ offset: 25, pageSize: 25, hasMore: false }), null)
  assert.equal(previousPageOffset({ offset: 25, pageSize: 25 }), 0)
  assert.equal(previousPageOffset({ offset: 0, pageSize: 25 }), 0)
  assert.equal(clampPageOffset(120, 30, 25), 25)
  assert.equal(clampPageOffset(20, 30, 25), 20)
  assert.equal(clampPageOffset(-2, 30, 25), 0)
  assert.equal(clampPageOffset(20, 0, 25), 20)
})

test('page range labels state the loaded window and the known total', () => {
  assert.equal(pageRangeLabel({ offset: 0, itemCount: 25, total: 80 }), '1–25 / 80 条')
  assert.equal(pageRangeLabel({ offset: 25, itemCount: 10, total: 35 }), '26–35 / 35 条')
  assert.equal(pageRangeLabel({ offset: 0, itemCount: 10 }), '1–10 条')
  assert.equal(pageRangeLabel({ offset: 0, itemCount: 0, total: 0 }), '0 / 0 条')
  assert.equal(pageRangeLabel({ offset: 0, itemCount: 0 }), '暂无记录')
})

test('task rows receive one grouped count and default missing tasks to zero', () => {
  const tasks = [
    { task_id: 'task-a', status: 'review' },
    { task_id: 'task-b', status: 'completed' },
    { task_id: 'task-c', status: 'completed' },
  ]
  assert.deepEqual(mergeTaskSampleCounts(tasks, { 'task-a': 3, 'task-b': 0 }), [
    { task_id: 'task-a', status: 'review', sampleCount: 3 },
    { task_id: 'task-b', status: 'completed', sampleCount: 0 },
    { task_id: 'task-c', status: 'completed', sampleCount: 0 },
  ])
  assert.deepEqual(
    mergeTaskSampleCounts(tasks, { 'task-a': -1, 'task-b': 'many' })
      .map((task) => task.sampleCount),
    [0, 0, 0],
  )
  assert.deepEqual(mergeTaskSampleCounts(null, null), [])
})

test('generic list metadata reads X-Total-Count headers without changing array bodies', () => {
  const headerValues = {
    'x-total-count': '60',
    'x-limit': '25',
    'x-offset': '25',
    'x-next-offset': '50',
  }
  const headers = { get: (name) => headerValues[String(name).toLowerCase()] ?? null }
  assert.deepEqual(listMetadataFromHeaders(headers, { limit: 25, offset: 25 }), {
    total: 60,
    limit: 25,
    offset: 25,
    nextOffset: 50,
    hasMore: true,
  })
  const records = [{ id: 'a' }]
  withListMetadata(records, { total: 60, hasMore: true })
  assert.deepEqual(records, [{ id: 'a' }])
  assert.deepEqual(readListMetadata(records), { total: 60, hasMore: true })
  assert.deepEqual(listMetadataFromHeaders({ get: () => null }, { limit: 25, offset: 50 }), {
    total: null,
    limit: 25,
    offset: 50,
    nextOffset: null,
    hasMore: false,
  })
})
