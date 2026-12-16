const CHUNK_LOOKUP_BATCH_SIZE = 100
const CHUNK_LOOKUP_CONCURRENCY = 4

export async function loadGraphReviewEvidence(relation, getChunks) {
  const chunksByDocument = new Map()
  for (const item of relation.evidence) {
    if (!item.document_id || !item.chunk_id) throw new Error('来源记录缺少文档或分块标识')
    if (!chunksByDocument.has(item.document_id)) chunksByDocument.set(item.document_id, new Set())
    chunksByDocument.get(item.document_id).add(item.chunk_id)
  }

  const requests = [...chunksByDocument].flatMap(([documentId, chunkIds]) => {
    const ids = [...chunkIds]
    return Array.from({ length: Math.ceil(ids.length / CHUNK_LOOKUP_BATCH_SIZE) }, (_, index) => ({
      documentId,
      chunkIds: ids.slice(index * CHUNK_LOOKUP_BATCH_SIZE, (index + 1) * CHUNK_LOOKUP_BATCH_SIZE),
    }))
  })
  const results = Array(requests.length)
  let nextRequest = 0
  async function loadNextBatch() {
    while (nextRequest < requests.length) {
      const index = nextRequest++
      const { documentId, chunkIds } = requests[index]
      results[index] = await getChunks(documentId, chunkIds)
    }
  }
  await Promise.all(
    Array.from({ length: Math.min(CHUNK_LOOKUP_CONCURRENCY, requests.length) }, loadNextBatch),
  )

  const chunksByDocumentId = new Map([...chunksByDocument.keys()].map((documentId) => [documentId, new Map()]))
  requests.forEach(({ documentId }, index) => {
    for (const chunk of results[index]) chunksByDocumentId.get(documentId).set(chunk.chunk_id, chunk)
  })

  return relation.evidence.map((item) => {
    const chunk = chunksByDocumentId.get(item.document_id)?.get(item.chunk_id)
    if (!chunk || chunk.text_sha256 !== item.chunk_sha256) {
      throw new Error('来源分块已变化，请重新检索')
    }
    return { ...item, full_excerpt: chunk.text }
  })
}
