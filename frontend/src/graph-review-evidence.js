const CHUNK_LOOKUP_BATCH_SIZE = 100
const CHUNK_LOOKUP_CONCURRENCY = 4
const SHA256_PATTERN = /^[0-9a-f]{64}$/

function validateEvidenceItem(item) {
  if (
    !item
    || typeof item !== 'object'
    || Array.isArray(item)
    || typeof item.document_id !== 'string'
    || item.document_id.length === 0
    || typeof item.chunk_id !== 'string'
    || item.chunk_id.length === 0
  ) {
    throw new Error('来源记录缺少文档或分块标识')
  }
  if (typeof item.chunk_sha256 !== 'string' || !SHA256_PATTERN.test(item.chunk_sha256)) {
    throw new Error('来源记录缺少有效分块摘要')
  }
}

function validateChunkBatch(requestedDocumentId, requestedChunkIds, expectedHashes, chunks) {
  if (!Array.isArray(chunks)) throw new Error('来源分块响应无效')
  const requestedIds = new Set(requestedChunkIds)
  const chunksById = new Map()
  for (const chunk of chunks) {
    if (
      !chunk
      || typeof chunk !== 'object'
      || Array.isArray(chunk)
      || chunk.document_id !== requestedDocumentId
      || typeof chunk.chunk_id !== 'string'
      || !requestedIds.has(chunk.chunk_id)
      || chunksById.has(chunk.chunk_id)
    ) {
      throw new Error('来源分块与当前文档或分块标识不一致')
    }
    if (typeof chunk.text !== 'string' || chunk.text.length === 0) {
      throw new Error('来源分块响应缺少正文文本')
    }
    if (typeof chunk.text_sha256 !== 'string' || !SHA256_PATTERN.test(chunk.text_sha256)) {
      throw new Error('来源分块响应缺少有效摘要')
    }
    if (chunk.text_sha256 !== expectedHashes.get(chunk.chunk_id)) {
      throw new Error('来源分块已变化，请重新检索')
    }
    chunksById.set(chunk.chunk_id, chunk)
  }
  for (const chunkId of requestedIds) {
    if (!chunksById.has(chunkId)) {
      throw new Error('来源分块已变化，请重新检索')
    }
  }
  return chunksById
}

export async function loadGraphReviewEvidence(relation, getChunks) {
  if (!relation || typeof relation !== 'object' || !Array.isArray(relation.evidence)) {
    throw new Error('来源记录缺少文档或分块标识')
  }
  const evidence = relation.evidence
  for (const item of evidence) validateEvidenceItem(item)
  if (typeof getChunks !== 'function') throw new Error('完整来源读取不可用')

  const chunksByDocument = new Map()
  const expectedHashesByDocument = new Map()
  for (const item of evidence) {
    if (!chunksByDocument.has(item.document_id)) {
      chunksByDocument.set(item.document_id, new Set())
      expectedHashesByDocument.set(item.document_id, new Map())
    }
    const expectedHashes = expectedHashesByDocument.get(item.document_id)
    if (expectedHashes.has(item.chunk_id) && expectedHashes.get(item.chunk_id) !== item.chunk_sha256) {
      throw new Error('来源分块已变化，请重新检索')
    }
    expectedHashes.set(item.chunk_id, item.chunk_sha256)
    chunksByDocument.get(item.document_id).add(item.chunk_id)
  }

  const requests = [...chunksByDocument].flatMap(([documentId, chunkIds]) => {
    const ids = [...chunkIds]
    const documentHashes = expectedHashesByDocument.get(documentId)
    return Array.from({ length: Math.ceil(ids.length / CHUNK_LOOKUP_BATCH_SIZE) }, (_, index) => {
      const batchIds = ids.slice(index * CHUNK_LOOKUP_BATCH_SIZE, (index + 1) * CHUNK_LOOKUP_BATCH_SIZE)
      return {
        documentId,
        chunkIds: batchIds,
        expectedHashes: new Map(batchIds.map((chunkId) => [chunkId, documentHashes.get(chunkId)])),
      }
    })
  })
  const results = Array(requests.length)
  let nextRequest = 0
  async function loadNextBatch() {
    while (nextRequest < requests.length) {
      const index = nextRequest++
      const { documentId, chunkIds, expectedHashes } = requests[index]
      const chunks = await getChunks(documentId, chunkIds)
      results[index] = validateChunkBatch(documentId, chunkIds, expectedHashes, chunks)
    }
  }
  await Promise.all(
    Array.from({ length: Math.min(CHUNK_LOOKUP_CONCURRENCY, requests.length) }, loadNextBatch),
  )

  const chunksByDocumentId = new Map()
  requests.forEach(({ documentId }, index) => {
    if (!chunksByDocumentId.has(documentId)) chunksByDocumentId.set(documentId, new Map())
    for (const [chunkId, chunk] of results[index]) {
      chunksByDocumentId.get(documentId).set(chunkId, chunk)
    }
  })

  return evidence.map((item) => {
    const chunk = chunksByDocumentId.get(item.document_id)?.get(item.chunk_id)
    if (!chunk || chunk.text_sha256 !== item.chunk_sha256) {
      throw new Error('来源分块已变化，请重新检索')
    }
    return { ...item, full_excerpt: chunk.text }
  })
}
