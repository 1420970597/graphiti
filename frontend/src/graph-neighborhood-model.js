export const UNATTRIBUTED_DOCUMENT_TITLE = '未关联文档'
export const GRAPH_NEIGHBORHOOD_CAVEAT =
  '共享节点仅表示该端点 UUID 在当前检索结果中关联了多份文档的来源，不代表同一事实已被多书证实，也不代表已覆盖全图。'

export function shortGraphId(value, length = 8) {
  const text = String(value ?? '').trim()
  if (!text) return ''
  return text.length > length ? text.slice(0, length) : text
}

function cleanText(value) {
  return typeof value === 'string' ? value.trim() : ''
}

function normalizePageRange(evidence) {
  const rawStart = evidence?.page_start
  const rawEnd = evidence?.page_end
  const start = Number.isInteger(rawStart) && rawStart > 0 ? rawStart : null
  const end = Number.isInteger(rawEnd) && rawEnd > 0 ? rawEnd : null
  if (start === null && end === null) return null
  const lower = start ?? end
  const upper = end ?? start
  return lower <= upper ? { start: lower, end: upper } : { start: upper, end: lower }
}

export function mergePageRanges(ranges = []) {
  const valid = ranges
    .filter((range) => Number.isInteger(range?.start) && Number.isInteger(range?.end))
    .map((range) => ({
      start: Math.min(range.start, range.end),
      end: Math.max(range.start, range.end),
    }))
    .sort((left, right) => left.start - right.start || left.end - right.end)
  const merged = []
  for (const range of valid) {
    const previous = merged[merged.length - 1]
    if (previous && range.start <= previous.end + 1) {
      previous.end = Math.max(previous.end, range.end)
    } else {
      merged.push({ ...range })
    }
  }
  return merged
}

export function formatPageRanges(ranges = []) {
  const merged = mergePageRanges(ranges)
  if (!merged.length) return '页码未记录'
  return `第 ${merged
    .map(({ start, end }) => (start === end ? String(start) : `${start}-${end}`))
    .join('、')} 页`
}

function collectDocumentGroups(entries = []) {
  const groups = new Map()
  for (const entry of entries) {
    const evidence = entry?.evidence
    if (!evidence || typeof evidence !== 'object') continue
    const relationUuid = cleanText(entry.relationUuid)
    const documentId = cleanText(evidence.document_id)
    const sourceTitle = cleanText(evidence.source_title)
    const title = sourceTitle || documentId || UNATTRIBUTED_DOCUMENT_TITLE
    const key = documentId ? `document:${documentId}` : `unattributed:${title}`
    let group = groups.get(key)
    if (!group) {
      group = {
        key,
        documentId,
        title,
        pageRanges: [],
        relationIds: new Set(),
        evidenceCount: 0,
      }
      groups.set(key, group)
    } else if (
      sourceTitle
      && (!group.title || group.title === group.documentId || group.title === UNATTRIBUTED_DOCUMENT_TITLE)
    ) {
      group.title = sourceTitle
    }
    const pageRange = normalizePageRange(evidence)
    if (pageRange) group.pageRanges.push(pageRange)
    group.evidenceCount += 1
    if (relationUuid) group.relationIds.add(relationUuid)
  }

  return [...groups.values()].map((group) => ({
    key: group.key,
    documentId: group.documentId,
    title: group.title,
    shortDocumentId: shortGraphId(group.documentId),
    displayTitle: group.title,
    pageRanges: mergePageRanges(group.pageRanges),
    pageLabel: formatPageRanges(group.pageRanges),
    evidenceCount: group.evidenceCount,
    relationIds: [...group.relationIds],
  }))
}

export function relationTouchesEntity(relation, entityUuid) {
  const id = cleanText(entityUuid)
  if (!id) return false
  return relation?.source_node_uuid === id || relation?.target_node_uuid === id
}

export function relationUsesDocument(relation, documentKey) {
  if (!documentKey) return true
  return Array.isArray(relation?.documentKeys) && relation.documentKeys.includes(documentKey)
}

export function buildGraphNeighborhoodModel(entities = [], relations = []) {
  const nodesByUuid = new Map()

  function ensureNode(uuid, name) {
    const id = cleanText(uuid)
    if (!id) return null
    let node = nodesByUuid.get(id)
    if (!node) {
      node = {
        uuid: id,
        name: cleanText(name) || id,
        labels: [],
        summary: '',
        relationIds: new Set(),
        evidenceEntries: [],
      }
      nodesByUuid.set(id, node)
    } else if (node.name === id && cleanText(name)) {
      node.name = cleanText(name)
    }
    return node
  }

  for (const entity of Array.isArray(entities) ? entities : []) {
    const node = ensureNode(entity?.uuid, entity?.name)
    if (!node) continue
    if (Array.isArray(entity.labels)) node.labels = [...entity.labels]
    if (typeof entity.summary === 'string') node.summary = entity.summary
  }

  const relationModels = []
  const allEvidenceEntries = []

  for (const relation of Array.isArray(relations) ? relations : []) {
    if (!relation || !cleanText(relation.uuid)) continue
    const sourceUuid = cleanText(relation.source_node_uuid)
    const targetUuid = cleanText(relation.target_node_uuid)
    const sourceNode = ensureNode(sourceUuid, relation.source_name)
    const targetNode = ensureNode(targetUuid, relation.target_name)
    const evidenceEntries = (Array.isArray(relation.evidence) ? relation.evidence : [])
      .filter((evidence) => evidence && typeof evidence === 'object')
      .map((evidence) => ({ evidence, relationUuid: relation.uuid }))
    const relationDocuments = collectDocumentGroups(evidenceEntries)

    const touchedNodeIds = new Set()
    for (const node of [sourceNode, targetNode]) {
      if (!node || touchedNodeIds.has(node.uuid)) continue
      touchedNodeIds.add(node.uuid)
      node.relationIds.add(relation.uuid)
      node.evidenceEntries.push(...evidenceEntries)
    }
    allEvidenceEntries.push(...evidenceEntries)

    relationModels.push({
      uuid: relation.uuid,
      name: cleanText(relation.name) || '未命名关系',
      fact: typeof relation.fact === 'string' ? relation.fact : '',
      source_node_uuid: sourceUuid,
      source_name: cleanText(relation.source_name) || sourceNode?.name || sourceUuid,
      target_node_uuid: targetUuid,
      target_name: cleanText(relation.target_name) || targetNode?.name || targetUuid,
      evidenceCount: evidenceEntries.length,
      documents: relationDocuments,
      documentKeys: relationDocuments.map((document) => document.key),
      documentIds: [...new Set(relationDocuments
        .map((document) => document.documentId)
        .filter(Boolean))],
    })
  }

  const globalDocuments = collectDocumentGroups(allEvidenceEntries)
  const titleCounts = new Map()
  for (const document of globalDocuments) {
    if (!document.documentId) continue
    titleCounts.set(document.title, (titleCounts.get(document.title) ?? 0) + 1)
  }

  function decorateDocument(document) {
    const duplicateTitle = Boolean(document.documentId) && (titleCounts.get(document.title) ?? 0) > 1
    const shortDocumentId = shortGraphId(document.documentId)
    return {
      ...document,
      shortDocumentId,
      displayTitle: duplicateTitle
        ? `${document.title}（${shortDocumentId}）`
        : document.title,
    }
  }

  const decoratedGlobalDocuments = globalDocuments.map(decorateDocument)
  const documentDisplayByKey = new Map(
    decoratedGlobalDocuments.map((document) => [document.key, document.displayTitle]),
  )

  for (const relation of relationModels) {
    relation.documents = relation.documents.map((document) => ({
      ...document,
      shortDocumentId: shortGraphId(document.documentId),
      displayTitle: documentDisplayByKey.get(document.key) ?? document.title,
    }))
  }

  const nodes = [...nodesByUuid.values()].map((node) => {
    const documents = collectDocumentGroups(node.evidenceEntries).map((document) => ({
      ...document,
      shortDocumentId: shortGraphId(document.documentId),
      displayTitle: documentDisplayByKey.get(document.key) ?? document.title,
    }))
    const documentCount = documents.filter((document) => document.documentId).length
    return {
      uuid: node.uuid,
      name: node.name,
      labels: node.labels,
      summary: node.summary,
      shortUuid: shortGraphId(node.uuid),
      relationIds: [...node.relationIds],
      documents,
      documentCount,
      isShared: documentCount >= 2,
    }
  })

  const nameCounts = new Map()
  for (const node of nodes) {
    nameCounts.set(node.name, (nameCounts.get(node.name) ?? 0) + 1)
  }
  const decoratedNodes = nodes.map((node) => {
    const hasDuplicateName = (nameCounts.get(node.name) ?? 0) > 1
    const displayName = hasDuplicateName
      ? `${node.name}（${node.shortUuid}）`
      : node.name
    return {
      ...node,
      hasDuplicateName,
      displayName,
      graphLabel: node.isShared
        ? `${displayName}\n跨文档来源 ${node.documentCount} 份`
        : displayName,
    }
  })

  const nodeByUuid = Object.fromEntries(decoratedNodes.map((node) => [node.uuid, node]))
  const relationByUuid = Object.fromEntries(
    relationModels.map((relation) => [relation.uuid, relation]),
  )

  return {
    nodes: decoratedNodes,
    sharedNodes: decoratedNodes.filter((node) => node.isShared),
    relations: relationModels,
    documents: decoratedGlobalDocuments,
    nodeByUuid,
    relationByUuid,
    totalDocumentCount: decoratedGlobalDocuments.filter((document) => document.documentId).length,
  }
}

export function relatedRelationsForSelection(model, entityUuid, documentKey = '') {
  const relations = Array.isArray(model?.relations) ? model.relations : []
  const id = cleanText(entityUuid)
  if (!id) return relations
  return relations.filter((relation) => (
    relationTouchesEntity(relation, id) && relationUsesDocument(relation, documentKey)
  ))
}

export function selectionGraphState(model, entityUuid, documentKey = '') {
  const id = cleanText(entityUuid)
  const related = relatedRelationsForSelection(model, id, documentKey)
  if (!id) {
    return {
      hasSelection: false,
      hasDocumentFilter: false,
      relationIds: related.map((relation) => relation.uuid),
      connectedNodeIds: [],
    }
  }
  const relationIds = related.map((relation) => relation.uuid)
  const connectedNodeIds = new Set([id])
  for (const relation of related) {
    connectedNodeIds.add(relation.source_node_uuid)
    connectedNodeIds.add(relation.target_node_uuid)
  }
  return {
    hasSelection: true,
    hasDocumentFilter: Boolean(documentKey),
    relationIds,
    connectedNodeIds: [...connectedNodeIds],
  }
}
