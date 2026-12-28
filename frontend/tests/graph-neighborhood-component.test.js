import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { after, before, test } from 'node:test'
import React from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { createServer } from 'vite'
import {
  createHookHarness,
  findElement,
  textOf,
} from './helpers/hook-harness.js'
import { buildGraphNeighborhoodModel } from '../src/graph-neighborhood-model.js'

let vite
let GraphNeighborhood
let estimateGraphNodeBox
let fitExplicitSelection
let revealRelationEvidence
let syncSelectedRelationEdge

before(async () => {
  vite = await createServer({
    root: new URL('..', import.meta.url).pathname,
    appType: 'custom',
    logLevel: 'error',
    optimizeDeps: { noDiscovery: true },
    server: { middlewareMode: true, watch: null, hmr: false },
    ssr: { noExternal: ['@openuidev/react-ui'] },
  })
  ;({
    GraphNeighborhood,
    estimateGraphNodeBox,
    fitExplicitSelection,
    revealRelationEvidence,
    syncSelectedRelationEdge,
  } = await vite.ssrLoadModule('/src/GraphNeighborhood.jsx'))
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

test('renders keyboard-selectable entities, canvas controls, and one prominent caveat notice', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: 'relation-one',
    onSelectRelation: () => {},
  }))

  assert.match(markup, /图中实体/)
  assert.match(markup, /Synthetic Alpha（11111111）/)
  assert.match(markup, /Synthetic Alpha（22222222）/)
  assert.match(markup, /aria-pressed="false"/)
  assert.match(markup, /适应画布/)
  assert.match(markup, /重置视图/)
  assert.match(markup, /class="graph-neighborhood-notice"[^>]*>共享并不表示同一事实获多书证实；仅本次检索结果，不代表覆盖全图。<\/p>/)
  assert.match(markup, /本次 3 实体 · 4 关系/)
  assert.match(markup, /2 份文档 · UUID 11111111/)
  assert.equal((markup.match(/多书证实/g) || []).length, 1)
  assert.doesNotMatch(markup, /谢菲尔德|海军作战指南|舰队与近岸战斗/)
})

test('compresses visible explanations while keeping long rules in expandable help', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: 'relation-one',
    onSelectRelation: () => {},
  }))
  const visibleMarkup = markup.replace(/<details[\s\S]*?<\/details>/g, '')

  assert.match(
    markup,
    /<details[^>]*class="graph-neighborhood-help"[^>]*>[\s\S]*?<summary>规则说明<\/summary>[\s\S]*?单书多页只计一份文档[\s\S]*?<\/details>/,
  )
  assert.match(visibleMarkup, /本次 3 实体 · 4 关系/)
  assert.match(visibleMarkup, /UUID 11111111/)
  assert.doesNotMatch(visibleMarkup, /按当前检索结果的关系端点 UUID/)
  assert.doesNotMatch(visibleMarkup, /选择共享实体后，可按来源文档逐书定位相关边/)
  assert.doesNotMatch(visibleMarkup, /点击书名可定位该文档下相关边/)
  assert.doesNotMatch(visibleMarkup, /同名实体按 UUID 分别展示/)
  assert.doesNotMatch(visibleMarkup, /单书多页只计一份文档/)
  assert.doesNotMatch(visibleMarkup, /选择共享实体后/)
})

test('renders a keyboard-operable explicit evidence jump only when a relation is selected', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: 'relation-one',
    onSelectRelation: () => {},
  }))
  assert.match(
    markup,
    /<button(?=[^>]*type="button")[^>]*aria-controls="graph-relation-relation-one"[^>]*>[\s\S]*?查看关系证据[\s\S]*?<\/button>/,
  )

  const noSelectionMarkup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: '',
    onSelectRelation: () => {},
  }))
  assert.doesNotMatch(noSelectionMarkup, /查看关系证据/)
})

test('selected relation sync only updates edge highlight without moving canvas or page', () => {
  assert.equal(typeof syncSelectedRelationEdge, 'function')
  const calls = []
  const edge = {
    length: 1,
    select: () => calls.push('select'),
  }
  const graph = {
    elements: (selector) => {
      calls.push(`elements:${selector}`)
      return { unselect: () => calls.push('unselect') }
    },
    getElementById: (id) => {
      calls.push(`getElementById:${id}`)
      return edge
    },
    center: () => calls.push('center'),
    fit: () => calls.push('fit'),
  }

  syncSelectedRelationEdge(graph, 'relation-one')
  assert.deepEqual(calls, [
    'elements:edge',
    'unselect',
    'getElementById:relation:relation-one',
    'select',
  ])

  calls.length = 0
  syncSelectedRelationEdge(graph, '')
  assert.deepEqual(calls, ['elements:edge', 'unselect'])
})

test('explicit entity and document filters still fit only their focused relations locally', () => {
  assert.equal(typeof fitExplicitSelection, 'function')
  const model = buildGraphNeighborhoodModel(entities, relations)
  const edges = model.relations.map((relation) => ({
    relationId: relation.uuid,
    data: (key) => (key === 'relationId' ? relation.uuid : undefined),
  }))
  const fitCalls = []
  const graph = {
    edges: () => ({
      filter: (predicate) => {
        const matched = edges.filter((edge) => predicate(edge))
        const collection = {
          length: matched.length,
          connectedNodes: () => matched.map((edge) => `nodes:${edge.relationId}`),
          union: (nodes) => ({ edges: matched, nodes }),
        }
        return collection
      },
    }),
    fit: (elements, padding) => fitCalls.push([elements, padding]),
  }

  assert.equal(fitExplicitSelection(graph, model, '', ''), false)
  assert.equal(fitCalls.length, 0)

  assert.equal(fitExplicitSelection(graph, model, entities[0].uuid, ''), true)
  assert.equal(fitCalls.length, 1)
  assert.equal(fitCalls[0][1], 56)
  assert.deepEqual(
    fitCalls[0][0].edges.map((edge) => edge.relationId),
    ['relation-one', 'relation-two'],
  )

  const documentKey = model.nodeByUuid[entities[0].uuid].documents
    .find((document) => document.documentId === 'doc-one').key
  assert.equal(fitExplicitSelection(graph, model, entities[0].uuid, documentKey), true)
  assert.equal(fitCalls.length, 2)
  assert.deepEqual(
    fitCalls[1][0].edges.map((edge) => edge.relationId),
    ['relation-one'],
  )
})

test('explicit evidence jump focuses the relation detail and honors reduced motion', () => {
  assert.equal(typeof revealRelationEvidence, 'function')
  const calls = []
  const target = {
    setAttribute: (name, value) => calls.push(['setAttribute', name, value]),
    focus: (options) => calls.push(['focus', options]),
    scrollIntoView: (options) => calls.push(['scrollIntoView', options]),
  }
  const fakeDocument = {
    getElementById: (id) => {
      calls.push(['getElementById', id])
      return target
    },
  }

  assert.equal(revealRelationEvidence('relation-one', {
    document: fakeDocument,
    window: {
      matchMedia: (query) => {
        calls.push(['matchMedia', query])
        return { matches: true }
      },
    },
  }), true)
  assert.deepEqual(calls, [
    ['getElementById', 'graph-relation-relation-one'],
    ['setAttribute', 'tabindex', '-1'],
    ['focus', { preventScroll: true }],
    ['matchMedia', '(prefers-reduced-motion: reduce)'],
    ['scrollIntoView', { behavior: 'auto', block: 'start' }],
  ])

  calls.length = 0
  assert.equal(revealRelationEvidence('relation-two', {
    document: fakeDocument,
    window: { matchMedia: () => ({ matches: false }) },
  }), true)
  assert.deepEqual(calls, [
    ['getElementById', 'graph-relation-relation-two'],
    ['setAttribute', 'tabindex', '-1'],
    ['focus', { preventScroll: true }],
    ['scrollIntoView', { behavior: 'smooth', block: 'start' }],
  ])

  calls.length = 0
  assert.equal(revealRelationEvidence('relation-missing', {
    document: { getElementById: () => null },
    window: { matchMedia: () => ({ matches: false }) },
  }), false)
  assert.deepEqual(calls, [])
})

test('node boxes keep long and shared labels readable without deprecated label sizing', () => {
  assert.equal(typeof estimateGraphNodeBox, 'function')
  const shortBox = estimateGraphNodeBox('Synthetic Beta')
  const sharedBox = estimateGraphNodeBox('Synthetic Alpha（11111111）\n跨文档来源 2 份')
  const longBox = estimateGraphNodeBox('Synthetic Alpha（11111111）')

  assert.ok(shortBox.width >= 56 && shortBox.width <= 160)
  assert.ok(shortBox.height >= 16)
  assert.ok(sharedBox.height > shortBox.height)
  assert.ok(longBox.width <= 160)
  assert.ok(longBox.height >= shortBox.height)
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

const singleDocumentEntities = [
  { uuid: '44444444-dddd-4000-8000-000000000004', name: 'Synthetic Gamma', labels: ['Entity'], summary: '' },
  { uuid: '55555555-eeee-4000-8000-000000000005', name: 'Synthetic Delta', labels: ['Entity'], summary: '' },
]

const singleDocumentRelations = [
  {
    uuid: 'relation-single',
    name: 'MENTIONS',
    fact: 'Single-document synthetic fact',
    source_node_uuid: singleDocumentEntities[0].uuid,
    source_name: singleDocumentEntities[0].name,
    target_node_uuid: singleDocumentEntities[1].uuid,
    target_name: singleDocumentEntities[1].name,
    evidence: [{ document_id: 'doc-single', source_title: 'Synthetic Book Single', page_start: 2, page_end: 2 }],
  },
]

test('renders non-shared entities as keyboard-focusable selection controls beside the canvas', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities: singleDocumentEntities,
    relations: singleDocumentRelations,
    selectedRelationId: '',
    onSelectRelation: () => {},
  }))

  assert.match(markup, /图中实体/)
  assert.match(markup, /共享 0 个/)
  assert.match(markup, /当前检索结果中没有跨文档共享节点/)
  assert.match(markup, /role="img"/)
  assert.doesNotMatch(markup, /graph-neighborhood-canvas[^>]*tabindex/)

  const buttons = [...markup.matchAll(/<button\b[\s\S]*?<\/button>/g)].map((match) => match[0])
  for (const entity of singleDocumentEntities) {
    const control = buttons.find((button) => button.includes(`UUID ${entity.uuid}`))
    assert.ok(control, `entity ${entity.uuid} should have a list control`)
    const openingTag = control.match(/^<button\b[^>]*>/)[0]
    assert.match(openingTag, /type="button"/)
    assert.match(openingTag, /aria-pressed="false"/)
    assert.match(openingTag, /class="[^"]*graph-neighborhood-entity-button[^"]*"/)
  }
  const gammaControl = buttons.find(
    (button) => button.includes(`UUID ${singleDocumentEntities[0].uuid}`),
  )
  assert.match(gammaControl, /单文档 · UUID 44444444/)
})

function exerciseEntitySelectionDetailFlow({
  entities: flowEntities,
  relations: flowRelations,
  entityUuid,
  entityName,
  documentTitle,
  relationUuid,
  relationName,
}) {
  const selectedRelations = []
  const harness = createHookHarness(GraphNeighborhood, {
    entities: flowEntities,
    relations: flowRelations,
    selectedRelationId: '',
    onSelectRelation: (uuid) => selectedRelations.push(uuid),
  }, { runEffects: false })

  const entityButton = () => findElement(harness.tree, (element) => (
    element.props?.['aria-pressed'] !== undefined
    && typeof element.props?.onClick === 'function'
    && String(element.props?.['aria-label'] ?? '').includes(`UUID ${entityUuid}`)
  ))
  const documentButton = () => findElement(harness.tree, (element) => (
    typeof element.props?.onClick === 'function'
    && String(element.props?.['aria-label'] ?? '').includes(documentTitle)
  ))

  const entityControl = entityButton()
  assert.ok(entityControl, `entity ${entityUuid} should render a selection control`)
  assert.equal(entityControl.props.type, 'button')
  assert.equal(entityControl.props['aria-pressed'], false)

  entityControl.props.onClick()

  assert.deepEqual(selectedRelations, [relationUuid])
  assert.equal(entityButton().props['aria-pressed'], true)
  let text = textOf(harness.tree)
  assert.ok(text.includes(`${entityName} 的来源文档`))
  assert.ok(text.includes(documentTitle))
  assert.ok(text.includes(relationName))

  const bookControl = documentButton()
  assert.ok(bookControl, `document ${documentTitle} should render a selection control`)
  assert.equal(bookControl.props['aria-pressed'], false)
  bookControl.props.onClick()

  assert.equal(documentButton().props['aria-pressed'], true)
  text = textOf(harness.tree)
  assert.ok(text.includes('当前文档相关边'))

  entityButton().props.onClick()
  assert.equal(entityButton().props['aria-pressed'], false)
  assert.ok(!textOf(harness.tree).includes(`${entityName} 的来源文档`))
}

test('shared and non-shared entity controls share the same selection detail flow', () => {
  exerciseEntitySelectionDetailFlow({
    entities: [entities[0], entities[2]],
    relations: relations.slice(0, 2),
    entityUuid: entities[0].uuid,
    entityName: entities[0].name,
    documentTitle: 'Synthetic Book One',
    relationUuid: 'relation-one',
    relationName: 'LINKS_TO',
  })
  exerciseEntitySelectionDetailFlow({
    entities: singleDocumentEntities,
    relations: singleDocumentRelations,
    entityUuid: singleDocumentEntities[0].uuid,
    entityName: singleDocumentEntities[0].name,
    documentTitle: 'Synthetic Book Single',
    relationUuid: 'relation-single',
    relationName: 'MENTIONS',
  })
})

test('renders one compact selected relation row next to the canvas with visible names only', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: 'relation-one',
    onSelectRelation: () => {},
  }))

  const rows = markup.match(/<p class="graph-neighborhood-selected-relation"[^>]*>[\s\S]*?<\/p>/g) || []
  assert.equal(rows.length, 1)
  const rowText = rows[0].replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim()
  assert.match(rowText, /Synthetic Alpha（11111111）\s*→\s*LINKS_TO\s*→\s*Synthetic Beta/)
  assert.doesNotMatch(rows[0], /relation-one|11111111-aaaa|Synthetic fact|doc-one/)
  const canvasIndex = markup.indexOf('graph-neighborhood-canvas')
  const rowIndex = markup.indexOf('graph-neighborhood-selected-relation')
  const noticeIndex = markup.indexOf('graph-neighborhood-notice')
  assert.ok(canvasIndex !== -1 && rowIndex > canvasIndex && rowIndex < noticeIndex)

  const unselectedMarkup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: '',
    onSelectRelation: () => {},
  }))
  assert.doesNotMatch(unselectedMarkup, /graph-neighborhood-selected-relation/)

  const unknownMarkup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: 'relation-not-in-model',
    onSelectRelation: () => {},
  }))
  assert.doesNotMatch(unknownMarkup, /graph-neighborhood-selected-relation/)
})

test('renders small OpenUI lucide zoom controls with exact labels beside existing controls', () => {
  const markup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: 'relation-one',
    onSelectRelation: () => {},
  }))
  const buttons = [...markup.matchAll(/<button\b[\s\S]*?<\/button>/g)].map((match) => match[0])
  const zoomIn = buttons.find((button) => button.includes('aria-label="放大关联视图"'))
  const zoomOut = buttons.find((button) => button.includes('aria-label="缩小关联视图"'))
  assert.ok(zoomIn)
  assert.ok(zoomOut)
  for (const button of [zoomIn, zoomOut]) {
    const openingTag = button.match(/^<button\b[^>]*>/)[0]
    assert.match(openingTag, /class="[^"]*openui-icon-button-small[^"]*"/)
    assert.match(openingTag, /type="button"/)
  }
  assert.match(zoomIn, /lucide[^"]*zoom-in/)
  assert.match(zoomOut, /lucide[^"]*zoom-out/)

  const statusStart = markup.indexOf('graph-neighborhood-status')
  const actionsStart = markup.indexOf('graph-neighborhood-actions')
  assert.ok(statusStart !== -1 && actionsStart > statusStart)
  const statusMarkup = markup.slice(statusStart, actionsStart)
  assert.match(statusMarkup, /aria-label="放大关联视图"/)
  assert.match(statusMarkup, /aria-label="缩小关联视图"/)
  const actionsMarkup = markup.slice(actionsStart)
  assert.match(actionsMarkup, /查看关系证据/)
  assert.match(actionsMarkup, /适应画布/)
  assert.match(actionsMarkup, /重置视图/)

  const noSelectionMarkup = renderToStaticMarkup(React.createElement(GraphNeighborhood, {
    entities,
    relations,
    selectedRelationId: '',
    onSelectRelation: () => {},
  }))
  assert.match(noSelectionMarkup, /aria-label="放大关联视图"/)
  assert.match(noSelectionMarkup, /aria-label="缩小关联视图"/)
  assert.doesNotMatch(noSelectionMarkup, /查看关系证据/)
})

test('selected relation row keeps readable 14px wrapping text and visible zoom focus styling', () => {
  const css = readFileSync(new URL('../src/GraphNeighborhood.css', import.meta.url), 'utf8')
  const selectedRule = css.match(/\.graph-neighborhood-selected-relation\s*\{([^}]*)\}/)
  assert.ok(selectedRule)
  const fontSize = selectedRule[1].match(/font-size:\s*([0-9.]+)px/)
  assert.ok(fontSize && Number(fontSize[1]) >= 14)
  assert.match(selectedRule[1], /overflow-wrap:\s*anywhere/)
  assert.doesNotMatch(selectedRule[1], /white-space:\s*nowrap|overflow:\s*hidden|text-overflow/)
  assert.match(css, /\.graph-neighborhood-zoom button:focus-visible/)
})
