import assert from 'node:assert/strict'
import test from 'node:test'

import {
  GRAPH_NEIGHBORHOOD_CAVEAT,
  buildGraphNeighborhoodModel,
  formatPageRanges,
  mergePageRanges,
  relatedRelationsForSelection,
  selectionGraphState,
} from '../src/graph-neighborhood-model.js'

const entities = [
  { uuid: '11111111-aaaa-4000-8000-000000000001', name: 'Synthetic Alpha', labels: ['Entity'], summary: 'First synthetic alpha' },
  { uuid: '22222222-bbbb-4000-8000-000000000002', name: 'Synthetic Alpha', labels: ['Entity'], summary: 'Second synthetic alpha' },
  { uuid: '33333333-cccc-4000-8000-000000000003', name: 'Synthetic Beta', labels: ['Entity'], summary: '' },
  { uuid: '44444444-dddd-4000-8000-000000000004', name: 'Synthetic Gamma', labels: ['Entity'], summary: '' },
  { uuid: '55555555-eeee-4000-8000-000000000005', name: 'Synthetic Delta', labels: ['Entity'], summary: '' },
]

const relations = [
  {
    uuid: 'relation-one',
    name: 'LINKS_TO',
    fact: 'Synthetic fact one',
    source_node_uuid: entities[0].uuid,
    source_name: entities[0].name,
    target_node_uuid: entities[2].uuid,
    target_name: entities[2].name,
    evidence: [
      { document_id: 'doc-one', source_title: 'Synthetic Book One', page_start: 12, page_end: 12 },
      { document_id: 'doc-one', source_title: 'Synthetic Book One', page_start: 18, page_end: 20 },
    ],
  },
  {
    uuid: 'relation-two',
    name: 'MENTIONS',
    fact: 'Synthetic fact two',
    source_node_uuid: entities[0].uuid,
    source_name: entities[0].name,
    target_node_uuid: entities[3].uuid,
    target_name: entities[3].name,
    evidence: [
      { document_id: 'doc-two', source_title: 'Synthetic Book Two', page_start: 5, page_end: 5 },
    ],
  },
  {
    uuid: 'relation-three',
    name: 'MENTIONS',
    fact: 'Synthetic fact three',
    source_node_uuid: entities[1].uuid,
    source_name: entities[1].name,
    target_node_uuid: entities[2].uuid,
    target_name: entities[2].name,
    evidence: [
      { document_id: 'doc-one', source_title: 'Synthetic Book One', page_start: 30, page_end: 30 },
    ],
  },
  {
    uuid: 'relation-four',
    name: 'REFERENCES',
    fact: 'Synthetic fact four',
    source_node_uuid: entities[4].uuid,
    source_name: entities[4].name,
    target_node_uuid: entities[3].uuid,
    target_name: entities[3].name,
    evidence: [
      { document_id: 'doc-three', source_title: 'Synthetic Book Three', page_start: 7, page_end: 7 },
      { document_id: 'doc-three', source_title: 'Synthetic Book Three', page_start: 8, page_end: 8 },
    ],
  },
]

test('aggregates endpoint UUID evidence by document, title, and page range', () => {
  const model = buildGraphNeighborhoodModel(entities, relations)
  assert.equal(model.nodes.length, 5)
  assert.equal(model.relations.length, 4)
  assert.equal(model.totalDocumentCount, 3)

  const firstAlpha = model.nodeByUuid[entities[0].uuid]
  assert.equal(firstAlpha.isShared, true)
  assert.equal(firstAlpha.documentCount, 2)
  assert.deepEqual(firstAlpha.relationIds, ['relation-one', 'relation-two'])
  assert.deepEqual(firstAlpha.documents.map((document) => document.documentId), ['doc-one', 'doc-two'])
  assert.equal(firstAlpha.documents[0].title, 'Synthetic Book One')
  assert.equal(firstAlpha.documents[0].pageLabel, '第 12、18-20 页')
  assert.equal(firstAlpha.documents[1].title, 'Synthetic Book Two')
  assert.equal(firstAlpha.documents[1].pageLabel, '第 5 页')

  const secondAlpha = model.nodeByUuid[entities[1].uuid]
  assert.equal(secondAlpha.isShared, false)
  assert.equal(secondAlpha.documentCount, 1)
  assert.deepEqual(secondAlpha.documents.map((document) => document.documentId), ['doc-one'])
  assert.equal(secondAlpha.documents[0].pageLabel, '第 30 页')
  assert.notEqual(firstAlpha.displayName, secondAlpha.displayName)
  assert.match(firstAlpha.displayName, /11111111/)
  assert.match(secondAlpha.displayName, /22222222/)

  const beta = model.nodeByUuid[entities[2].uuid]
  assert.equal(beta.isShared, false)
  assert.equal(beta.documentCount, 1)
  assert.deepEqual(beta.relationIds, ['relation-one', 'relation-three'])
  assert.equal(beta.documents[0].pageLabel, '第 12、18-20、30 页')

  const delta = model.nodeByUuid[entities[4].uuid]
  assert.equal(delta.isShared, false)
  assert.equal(delta.documentCount, 1)
  assert.equal(delta.documents[0].pageLabel, '第 7-8 页')

  assert.deepEqual(model.sharedNodes.map((node) => node.uuid), [entities[0].uuid, entities[3].uuid])
  assert.equal(model.nodeByUuid[entities[3].uuid].isShared, true)
})

test('keeps relation evidence scoped to that relation instead of merging endpoint documents', () => {
  const model = buildGraphNeighborhoodModel(entities, relations)
  const firstRelation = model.relationByUuid['relation-one']
  const secondRelation = model.relationByUuid['relation-two']
  const thirdRelation = model.relationByUuid['relation-three']

  assert.deepEqual(firstRelation.documentIds, ['doc-one'])
  assert.deepEqual(firstRelation.documentKeys, ['document:doc-one'])
  assert.equal(firstRelation.documents[0].pageLabel, '第 12、18-20 页')
  assert.deepEqual(secondRelation.documentIds, ['doc-two'])
  assert.deepEqual(thirdRelation.documentIds, ['doc-one'])
  assert.equal(
    firstRelation.documents.some((document) => document.documentId === 'doc-two'),
    false,
  )
  assert.match(GRAPH_NEIGHBORHOOD_CAVEAT, /共享并不表示同一事实获多书证实/)
  assert.match(GRAPH_NEIGHBORHOOD_CAVEAT, /仅本次检索结果/)
  assert.match(GRAPH_NEIGHBORHOOD_CAVEAT, /不代表覆盖全图/)
  assert.ok(GRAPH_NEIGHBORHOOD_CAVEAT.length <= 36)
})

test('locates related edges for a keyboard-selected entity and per-book document filter', () => {
  const model = buildGraphNeighborhoodModel(entities, relations)

  assert.deepEqual(
    relatedRelationsForSelection(model, entities[0].uuid).map((relation) => relation.uuid),
    ['relation-one', 'relation-two'],
  )
  assert.deepEqual(
    relatedRelationsForSelection(model, entities[0].uuid, 'document:doc-one').map((relation) => relation.uuid),
    ['relation-one'],
  )
  assert.deepEqual(
    relatedRelationsForSelection(model, entities[0].uuid, 'document:doc-two').map((relation) => relation.uuid),
    ['relation-two'],
  )
  assert.deepEqual(
    relatedRelationsForSelection(model, entities[1].uuid, 'document:doc-one').map((relation) => relation.uuid),
    ['relation-three'],
  )
  assert.equal(relatedRelationsForSelection(model, '').length, 4)

  const entityState = selectionGraphState(model, entities[0].uuid)
  assert.equal(entityState.hasSelection, true)
  assert.equal(entityState.hasDocumentFilter, false)
  assert.deepEqual(entityState.relationIds, ['relation-one', 'relation-two'])
  assert.deepEqual(
    entityState.connectedNodeIds,
    [entities[0].uuid, entities[2].uuid, entities[3].uuid],
  )

  const bookState = selectionGraphState(model, entities[0].uuid, 'document:doc-two')
  assert.equal(bookState.hasSelection, true)
  assert.equal(bookState.hasDocumentFilter, true)
  assert.deepEqual(bookState.relationIds, ['relation-two'])
  assert.deepEqual(bookState.connectedNodeIds, [entities[0].uuid, entities[3].uuid])
})

test('separates same-title documents with different document IDs', () => {
  const sharedTitleEntities = [
    { uuid: 'aaaaaaaa-0000-4000-8000-000000000001', name: 'Entity One' },
    { uuid: 'bbbbbbbb-0000-4000-8000-000000000002', name: 'Entity Two' },
    { uuid: 'cccccccc-0000-4000-8000-000000000003', name: 'Entity Three' },
  ]
  const sharedTitleRelations = [
    {
      uuid: 'relation-a',
      name: 'REL_A',
      source_node_uuid: sharedTitleEntities[0].uuid,
      target_node_uuid: sharedTitleEntities[1].uuid,
      evidence: [{ document_id: 'doc-aaaa1111', source_title: 'Repeated Title', page_start: 2, page_end: 2 }],
    },
    {
      uuid: 'relation-b',
      name: 'REL_B',
      source_node_uuid: sharedTitleEntities[0].uuid,
      target_node_uuid: sharedTitleEntities[2].uuid,
      evidence: [{ document_id: 'doc-bbbb2222', source_title: 'Repeated Title', page_start: 9, page_end: 9 }],
    },
  ]
  const model = buildGraphNeighborhoodModel(sharedTitleEntities, sharedTitleRelations)
  const node = model.nodeByUuid[sharedTitleEntities[0].uuid]
  assert.equal(node.documents.length, 2)
  assert.equal(node.documentCount, 2)
  assert.equal(node.isShared, true)
  assert.deepEqual(
    node.documents.map((document) => document.documentId),
    ['doc-aaaa1111', 'doc-bbbb2222'],
  )
  assert.match(node.documents[0].displayTitle, /doc-aaaa/)
  assert.match(node.documents[1].displayTitle, /doc-bbbb/)
  assert.notEqual(node.documents[0].displayTitle, node.documents[1].displayTitle)
})

test('formats merged page ranges for single-document multi-page sources', () => {
  assert.deepEqual(
    mergePageRanges([{ start: 5, end: 5 }, { start: 3, end: 4 }, { start: 10, end: 12 }]),
    [{ start: 3, end: 5 }, { start: 10, end: 12 }],
  )
  assert.equal(formatPageRanges([{ start: 12, end: 12 }, { start: 18, end: 20 }]), '第 12、18-20 页')
  assert.equal(formatPageRanges([]), '页码未记录')
})
