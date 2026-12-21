import assert from 'node:assert/strict'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'

let vite
let GraphNeighborhood

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({ GraphNeighborhood } = await vite.ssrLoadModule('/src/GraphNeighborhood.jsx'))
})

after(async () => {
  await vite?.close()
})

const entities = [
  { uuid: '11111111-aaaa-4000-8000-000000000001', name: 'Synthetic Alpha', labels: ['Entity'], summary: '' },
  { uuid: '22222222-bbbb-4000-8000-000000000002', name: 'Synthetic Alpha', labels: ['Entity'], summary: '' },
  { uuid: '33333333-cccc-4000-8000-000000000003', name: 'Synthetic Beta', labels: ['Entity'], summary: '' },
]

const relations = [
  {
    uuid: 'relation-one',
    name: 'LINKS_TO',
    fact: 'Synthetic fact',
    source_node_uuid: entities[0].uuid,
    source_name: entities[0].name,
    target_node_uuid: entities[2].uuid,
    target_name: entities[2].name,
    evidence: [{ document_id: 'doc-one', source_title: 'Synthetic Book One', page_start: 4, page_end: 4 }],
  },
  {
    uuid: 'relation-two',
    name: 'MENTIONS',
    fact: 'Another synthetic fact',
    source_node_uuid: entities[0].uuid,
    source_name: entities[0].name,
    target_node_uuid: entities[2].uuid,
    target_name: entities[2].name,
    evidence: [{ document_id: 'doc-two', source_title: 'Synthetic Book Two', page_start: 8, page_end: 8 }],
  },
  {
    uuid: 'relation-three',
    name: 'LINKS_TO',
    fact: 'Third synthetic fact',
    source_node_uuid: entities[1].uuid,
    source_name: entities[1].name,
    target_node_uuid: entities[2].uuid,
    target_name: entities[2].name,
    evidence: [{ document_id: 'doc-one', source_title: 'Synthetic Book One', page_start: 4, page_end: 4 }],
  },
  {
    uuid: 'relation-four',
    name: 'MENTIONS',
    fact: 'Fourth synthetic fact',
    source_node_uuid: entities[1].uuid,
    source_name: entities[1].name,
    target_node_uuid: entities[2].uuid,
    target_name: entities[2].name,
    evidence: [{ document_id: 'doc-two', source_title: 'Synthetic Book Two', page_start: 8, page_end: 8 }],
  },
]

test('renders keyboard-selectable shared entities, canvas controls, and caveat copy', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: 'relation-one',
    onSelectRelation: () => {},
  }))

  assert.match(markup, /跨文档共享节点/)
  assert.match(markup, /Synthetic Alpha（11111111）/)
  assert.match(markup, /Synthetic Alpha（22222222）/)
  assert.match(markup, /aria-pressed="false"/)
  assert.match(markup, /适应画布/)
  assert.match(markup, /重置视图/)
  assert.match(markup, /不代表同一事实已被多书证实/)
  assert.match(markup, /不代表已覆盖全图/)
  assert.doesNotMatch(markup, /谢菲尔德|海军作战指南|舰队与近岸战斗/)
})

test('does not claim shared nodes when the current result has none', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities: [{ uuid: '44444444-dddd-4000-8000-000000000004', name: 'Synthetic Gamma', labels: ['Entity'], summary: '' }],
    relations: [{
      uuid: 'relation-single',
      name: 'SINGLE',
      fact: 'Synthetic single-document fact',
      source_node_uuid: '44444444-dddd-4000-8000-000000000004',
      target_node_uuid: '44444444-dddd-4000-8000-000000000004',
      evidence: [{ document_id: 'doc-one', source_title: 'Synthetic Book One', page_start: 1, page_end: 1 }],
    }],
    selectedRelationId: 'relation-single',
    onSelectRelation: () => {},
  }))

  assert.match(markup, /当前检索结果中没有跨文档共享节点/)
  assert.doesNotMatch(markup, /Synthetic Gamma（/)
})
