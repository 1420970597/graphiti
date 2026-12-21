import assert from 'node:assert/strict'
import test from 'node:test'

import { loadGraphReviewEvidence } from '../src/graph-review-evidence.js'

function hashFor(index) {
  return index.toString(16).padStart(64, '0')
}

function chunkFor(documentId, chunkId, index, text = `full source for ${chunkId}`) {
  return {
    document_id: documentId,
    chunk_id: chunkId,
    text,
    text_sha256: hashFor(index),
  }
}

test('graph evidence lookup batches more than 100 chunks with bounded concurrency', async () => {
  const evidence = Array.from({ length: 650 }, (_, index) => ({
    document_id: 'doc-a',
    chunk_id: `chunk-${index}`,
    chunk_sha256: hashFor(index),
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
    return chunkIds.map((chunkId) => chunkFor(
      documentId,
      chunkId,
      Number(chunkId.slice('chunk-'.length)),
    ))
  })

  assert.equal(calls.length, 7)
  assert.ok(calls.every(({ documentId, chunkIds }) => documentId === 'doc-a' && chunkIds.length <= 100))
  assert.equal(maxInFlight, 4)
  assert.equal(loaded.length, evidence.length)
  assert.equal(loaded[649].full_excerpt, 'full source for chunk-649')
})

test('graph evidence lookup rejects a source chunk whose fingerprint changed', async () => {
  const rawText = 'CONFIDENTIAL RAW SOURCE TEXT'
  await assert.rejects(
    loadGraphReviewEvidence({
      evidence: [{ document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: hashFor(1) }],
    }, async (documentId) => [chunkFor(documentId, 'chunk-1', 2, rawText)]),
    (error) => {
      assert.match(error.message, /来源分块已变化/)
      assert.ok(!error.message.includes(rawText))
      return true
    },
  )
})

test('graph evidence lookup validates evidence references and expected summaries before requesting chunks', async () => {
  let calls = 0
  const getChunks = async () => {
    calls += 1
    return []
  }

  await assert.rejects(
    loadGraphReviewEvidence({
      evidence: [{ document_id: '', chunk_id: 'chunk-1', chunk_sha256: hashFor(1) }],
    }, getChunks),
    /缺少文档或分块标识/,
  )
  await assert.rejects(
    loadGraphReviewEvidence({
      evidence: [{ document_id: 'doc-a', chunk_id: '', chunk_sha256: hashFor(1) }],
    }, getChunks),
    /缺少文档或分块标识/,
  )
  await assert.rejects(
    loadGraphReviewEvidence({ evidence: [null] }, getChunks),
    /缺少文档或分块标识/,
  )
  await assert.rejects(
    loadGraphReviewEvidence({}, getChunks),
    /缺少文档或分块标识/,
  )
  for (const badHash of ['hash-1', 'A'.repeat(64), 'a'.repeat(63), 'a'.repeat(65), 'g'.repeat(64), '', undefined]) {
    await assert.rejects(
      loadGraphReviewEvidence({
        evidence: [{ document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: badHash }],
      }, getChunks),
      /有效分块摘要/,
    )
  }
  await assert.rejects(
    loadGraphReviewEvidence({
      evidence: [
        { document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: hashFor(1) },
        { document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: hashFor(2) },
      ],
    }, getChunks),
    /来源分块已变化/,
  )
  assert.equal(calls, 0)
})

test('graph evidence lookup rejects wrong-bound, unrelated, duplicate, and missing response chunks without exposing raw text', async () => {
  const rawText = 'RAW SOURCE TEXT MUST NOT APPEAR IN ERRORS'
  const evidence = {
    evidence: [{ document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: hashFor(1) }],
  }
  const validChunk = chunkFor('doc-a', 'chunk-1', 1, rawText)

  await assert.rejects(
    loadGraphReviewEvidence(evidence, async () => [{ ...validChunk, document_id: 'doc-b' }]),
    (error) => {
      assert.match(error.message, /与当前文档或分块标识不一致/)
      assert.ok(!error.message.includes(rawText))
      return true
    },
  )
  await assert.rejects(
    loadGraphReviewEvidence(evidence, async () => [{ ...validChunk, chunk_id: 'chunk-2' }]),
    /与当前文档或分块标识不一致/,
  )
  await assert.rejects(
    loadGraphReviewEvidence(evidence, async () => [validChunk, { ...validChunk }]),
    /与当前文档或分块标识不一致/,
  )
  await assert.rejects(
    loadGraphReviewEvidence(evidence, async () => [validChunk, chunkFor('doc-a', 'chunk-2', 2, 'extra')]),
    /与当前文档或分块标识不一致/,
  )
  await assert.rejects(
    loadGraphReviewEvidence(evidence, async () => []),
    /来源分块已变化/,
  )
  await assert.rejects(
    loadGraphReviewEvidence({
      evidence: [
        { document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: hashFor(1) },
        { document_id: 'doc-a', chunk_id: 'chunk-2', chunk_sha256: hashFor(2) },
      ],
    }, async (documentId) => [chunkFor(documentId, 'chunk-1', 1)]),
    /来源分块已变化/,
  )
  await assert.rejects(
    loadGraphReviewEvidence(evidence, async () => ({ chunks: [validChunk] })),
    /响应无效/,
  )
})

test('graph evidence lookup validates response text and both summary formats', async () => {
  const evidence = {
    evidence: [{ document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: hashFor(1) }],
  }
  const validChunk = chunkFor('doc-a', 'chunk-1', 1)

  for (const badText of ['', undefined, null, 42, { text: 'x' }]) {
    await assert.rejects(
      loadGraphReviewEvidence(evidence, async () => [{ ...validChunk, text: badText }]),
      /缺少正文文本/,
    )
  }
  for (const badHash of ['', 'A'.repeat(64), 'a'.repeat(63), 'a'.repeat(65), 'g'.repeat(64), undefined, null]) {
    await assert.rejects(
      loadGraphReviewEvidence(evidence, async () => [{ ...validChunk, text_sha256: badHash }]),
      /缺少有效摘要/,
    )
  }
})

test('graph evidence lookup allows multiple evidence entries to reuse one chunk lookup', async () => {
  const sharedHash = hashFor(7)
  const evidence = [
    { document_id: 'doc-a', chunk_id: 'chunk-7', chunk_sha256: sharedHash, excerpt: 'first' },
    { document_id: 'doc-a', chunk_id: 'chunk-7', chunk_sha256: sharedHash, excerpt: 'second' },
  ]
  const calls = []
  const loaded = await loadGraphReviewEvidence({ evidence }, async (documentId, chunkIds) => {
    calls.push({ documentId, chunkIds })
    return chunkIds.map((chunkId) => ({
      document_id: documentId,
      chunk_id: chunkId,
      text: 'shared source text',
      text_sha256: sharedHash,
    }))
  })

  assert.deepEqual(calls, [{ documentId: 'doc-a', chunkIds: ['chunk-7'] }])
  assert.equal(loaded.length, 2)
  assert.equal(loaded[0].excerpt, 'first')
  assert.equal(loaded[1].excerpt, 'second')
  assert.ok(loaded.every((item) => item.full_excerpt === 'shared source text'))
})

test('graph evidence lookup maps chunks returned in arbitrary order to evidence entries', async () => {
  const evidence = Array.from({ length: 3 }, (_, index) => ({
    document_id: 'doc-a',
    chunk_id: `chunk-${index}`,
    chunk_sha256: hashFor(index),
  }))
  const loaded = await loadGraphReviewEvidence({ evidence }, async (documentId, chunkIds) => (
    [...chunkIds].reverse().map((chunkId) => chunkFor(
      documentId,
      chunkId,
      Number(chunkId.slice('chunk-'.length)),
      `text:${chunkId}`,
    ))
  ))

  assert.deepEqual(loaded.map((item) => item.full_excerpt), [
    'text:chunk-0',
    'text:chunk-1',
    'text:chunk-2',
  ])
})

test('graph evidence lookup isolates identical chunk ids across documents', async () => {
  const evidence = [
    { document_id: 'doc-a', chunk_id: 'chunk-1', chunk_sha256: hashFor(1) },
    { document_id: 'doc-b', chunk_id: 'chunk-1', chunk_sha256: hashFor(2) },
  ]
  const calls = []
  const loaded = await loadGraphReviewEvidence({ evidence }, async (documentId, chunkIds) => {
    calls.push({ documentId, chunkIds })
    return chunkIds.map((chunkId) => chunkFor(
      documentId,
      chunkId,
      documentId === 'doc-a' ? 1 : 2,
      `text from ${documentId}`,
    ))
  })

  assert.equal(calls.length, 2)
  assert.deepEqual(loaded.map((item) => item.full_excerpt), ['text from doc-a', 'text from doc-b'])
})
