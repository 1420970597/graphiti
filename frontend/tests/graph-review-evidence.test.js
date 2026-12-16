import assert from 'node:assert/strict'
import test from 'node:test'

import { loadGraphReviewEvidence } from '../src/graph-review-evidence.js'

test('graph evidence lookup batches more than 100 chunks with bounded concurrency', async () => {
  const evidence = Array.from({ length: 650 }, (_, index) => ({
    document_id: 'doc-a',
    chunk_id: `chunk-${index}`,
    chunk_sha256: `hash-${index}`,
  }))
  let inFlight = 0
  let maxInFlight = 0
  const calls = []
  const loaded = await loadGraphReviewEvidence({ evidence }, async (documentId, chunkIds) => {
    calls.push({ documentId, chunkIds })
    inFlight += 1
    maxInFlight = Math.max(maxInFlight, inFlight)
    await new Promise((resolve) => setTimeout(resolve, 1))
    inFlight -= 1
    return chunkIds.map((chunkId) => ({
      chunk_id: chunkId,
      text: `full source for ${chunkId}`,
      text_sha256: `hash-${chunkId.slice('chunk-'.length)}`,
    }))
  })

  assert.equal(calls.length, 7)
  assert.ok(calls.every(({ documentId, chunkIds }) => documentId === 'doc-a' && chunkIds.length <= 100))
  assert.equal(maxInFlight, 4)
  assert.equal(loaded.length, evidence.length)
  assert.equal(loaded[649].full_excerpt, 'full source for chunk-649')
})

test('graph evidence lookup rejects a source chunk whose fingerprint changed', async () => {
  await assert.rejects(
    loadGraphReviewEvidence({
      evidence: [{ document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: 'expected' }],
    }, async () => [{ chunk_id: 'chunk-1', text: 'changed source', text_sha256: 'actual' }]),
    /来源分块已变化/,
  )
})
