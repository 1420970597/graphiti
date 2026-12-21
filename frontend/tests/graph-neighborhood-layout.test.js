import assert from 'node:assert/strict'
import test from 'node:test'
import cytoscape from 'cytoscape'
import {
  GRAPH_FIT_PADDING,
  GRAPH_OVERLAP_GAP,
  applyGraphNodeOverlapResolution,
  findOverlappingNodePairs,
  fitGraphToContent,
  readGraphNodeLayout,
  resolveGraphNodeOverlaps,
} from '../src/graph-neighborhood-layout.js'

function centeredEntry(id, x, y, width, height) {
  return {
    id,
    x,
    y,
    bounds: {
      x1: x - width / 2,
      y1: y - height / 2,
      x2: x + width / 2,
      y2: y + height / 2,
    },
  }
}

function assertNoOverlaps(entries, gap = GRAPH_OVERLAP_GAP) {
  assert.deepEqual(findOverlappingNodePairs(entries, gap), [])
}

function positionsOf(result, entries) {
  return entries.map((entry) => {
    const position = result.positions.get(entry.id)
    assert.ok(position, `missing position for ${entry.id}`)
    assert.ok(Number.isFinite(position.x) && Number.isFinite(position.y))
    return { id: entry.id, x: position.x, y: position.y }
  })
}

function resolveAndVerify(entries, options = {}) {
  const result = resolveGraphNodeOverlaps(entries, options)
  const gap = options.gap ?? GRAPH_OVERLAP_GAP
  const resolved = entries.map((entry) => {
    const position = result.positions.get(entry.id)
    const offsetX = entry.x - entry.bounds.x1
    const offsetY = entry.y - entry.bounds.y1
    return {
      ...entry,
      x: position.x,
      y: position.y,
      bounds: {
        x1: position.x - offsetX,
        y1: position.y - offsetY,
        x2: position.x + (entry.bounds.x2 - entry.x),
        y2: position.y + (entry.bounds.y2 - entry.y),
      },
    }
  })
  assertNoOverlaps(resolved, gap)
  return { result, resolved }
}

test('already separated nodes stay exactly in place, including at the gap boundary', () => {
  const entries = [
    centeredEntry('a', 0, 0, 100, 40),
    centeredEntry('b', 100 + GRAPH_OVERLAP_GAP, 0, 100, 40),
    centeredEntry('c', -300, 250, 60, 30),
  ]
  const result = resolveGraphNodeOverlaps(entries)

  assert.deepEqual(result.movedIds, [])
  assert.equal(result.usedFallback, false)
  assert.equal(result.remainingPairs.length, 0)
  for (const entry of entries) {
    assert.deepEqual(result.positions.get(entry.id), { x: entry.x, y: entry.y })
  }
})

test('same-coordinate nodes resolve deterministically with stable ids regardless of input order', () => {
  const entries = [
    centeredEntry('node-c', 40, 40, 90, 36),
    centeredEntry('node-a', 40, 40, 90, 36),
    centeredEntry('node-b', 40, 40, 90, 36),
  ]
  const forward = resolveAndVerify(entries)
  const reversed = resolveAndVerify([...entries].reverse())

  assert.deepEqual(
    positionsOf(forward.result, entries),
    positionsOf(reversed.result, entries),
  )
  assert.ok(forward.result.movedIds.length >= 2)
  assert.equal(forward.result.remainingPairs.length, 0)
})

test('long and asymmetric label bounds are separated using the full external boxes', () => {
  const entries = [
    {
      id: 'long-label',
      x: 0,
      y: 0,
      bounds: { x1: -140, y1: -36, x2: 120, y2: 48 },
    },
    {
      id: 'neighbor',
      x: 80,
      y: 6,
      bounds: { x1: 62, y1: -8, x2: 104, y2: 24 },
    },
  ]
  const { result, resolved } = resolveAndVerify(entries)

  assert.ok(result.movedIds.length > 0)
  assert.deepEqual(findOverlappingNodePairs(entries), [
    {
      a: 'long-label',
      b: 'neighbor',
      overlapX: 42 + GRAPH_OVERLAP_GAP,
      overlapY: 32 + GRAPH_OVERLAP_GAP,
    },
  ])
  const longNode = resolved.find((entry) => entry.id === 'long-label')
  assert.ok(longNode.bounds.x2 - longNode.bounds.x1 >= 260)
  assert.ok(longNode.bounds.y2 - longNode.bounds.y1 >= 84)
})

test('disconnected components resolve independently and leave separated components untouched', () => {
  const entries = [
    centeredEntry('left-1', 0, 0, 100, 40),
    centeredEntry('left-2', 20, 4, 100, 40),
    centeredEntry('right-1', 800, 600, 100, 40),
    centeredEntry('right-2', 900 + GRAPH_OVERLAP_GAP, 600, 100, 40),
  ]
  const { result } = resolveAndVerify(entries)

  assert.deepEqual(result.positions.get('left-1'), { x: 0, y: 0 })
  assert.ok(result.movedIds.includes('left-2'))
  assert.deepEqual(result.positions.get('right-1'), { x: 800, y: 600 })
  assert.deepEqual(result.positions.get('right-2'), { x: 900 + GRAPH_OVERLAP_GAP, y: 600 })
})

test('dense clusters resolve all conflicts deterministically without moving separated nodes', () => {
  const entries = []
  for (let index = 0; index < 9; index += 1) {
    entries.push(centeredEntry(`dense-${index}`, 50, 50, 80 + (index % 3) * 20, 32 + (index % 2) * 12))
  }
  entries.push(centeredEntry('far-away', 1200, -700, 100, 40))

  const resolved = resolveAndVerify(entries)
  assert.equal(resolved.result.remainingPairs.length, 0)
  assert.deepEqual(resolved.result.positions.get('far-away'), { x: 1200, y: -700 })

  const reversed = resolveAndVerify([...entries].reverse())
  assert.deepEqual(
    positionsOf(resolved.result, entries),
    positionsOf(reversed.result, entries),
  )
})

test('boundary cases stay finite and resolved for empty, single, touching, and extreme coordinates', () => {
  assert.deepEqual(resolveGraphNodeOverlaps([]).movedIds, [])
  assert.deepEqual(resolveGraphNodeOverlaps([centeredEntry('only', 0, 0, 10, 10)]).movedIds, [])

  const touching = [
    centeredEntry('touch-a', 0, 0, 100, 40),
    centeredEntry('touch-b', 100, 0, 100, 40),
  ]
  const touchingResult = resolveGraphNodeOverlaps(touching, { gap: 0 })
  assert.deepEqual(touchingResult.movedIds, [])
  assertNoOverlaps(touching, 0)

  const extreme = [
    centeredEntry('extreme-a', 1e7, -1e7, 120, 48),
    centeredEntry('extreme-b', 1e7 + 4, -1e7 + 2, 120, 48),
  ]
  const { result } = resolveAndVerify(extreme)
  for (const entry of extreme) {
    const position = result.positions.get(entry.id)
    assert.ok(Number.isFinite(position.x) && Number.isFinite(position.y))
    assert.ok(Math.abs(position.x) < 1e8 && Math.abs(position.y) < 1e8)
  }

  const blocked = [
    centeredEntry('pack-a', 0, 0, 80, 40),
    centeredEntry('pack-b', 5, 0, 80, 40),
    centeredEntry('blocker', 0, 0, 400, 400),
  ]
  const blockedResult = resolveAndVerify(blocked)
  assertNoOverlaps(blockedResult.resolved)
})

test('fit allows zooming out below the manual minimum to include the complete graph', () => {
  let minZoom = 0.35
  const fitCalls = []
  const elements = {
    boundingBox: () => ({ x1: 0, y1: 0, x2: 1200, y2: 500, w: 1200, h: 500 }),
  }
  const graph = {
    elements: () => elements,
    width: () => 336,
    height: () => 260,
    minZoom: (value) => {
      if (value === undefined) return minZoom
      minZoom = value
      return graph
    },
    fit: (target, padding) => fitCalls.push([target, padding]),
  }

  assert.equal(fitGraphToContent(graph), true)
  assert.ok(minZoom < 0.35)
  assert.ok(minZoom <= (336 - 2 * GRAPH_FIT_PADDING) / 1200)
  assert.deepEqual(fitCalls, [[elements, GRAPH_FIT_PADDING]])

  const wideDesktopGraph = {
    elements: () => elements,
    width: () => 1400,
    height: () => 800,
    minZoom: () => 0.35,
    fit: () => {},
  }
  assert.equal(fitGraphToContent(wideDesktopGraph), true)
})

test('headless Cytoscape external bounds include padding and border before fitting', () => {
  const elements = [
    {
      data: {
        id: 'alpha',
        label: 'Synthetic Alpha\n跨文档来源 2 份',
        width: 120,
        height: 32,
      },
    },
    {
      data: {
        id: 'beta',
        label: 'Synthetic Beta',
        width: 90,
        height: 16,
      },
    },
    {
      data: {
        id: 'gamma',
        label: 'Synthetic Gamma',
        width: 90,
        height: 16,
      },
    },
  ]
  const graph = cytoscape({
    headless: true,
    styleEnabled: true,
    elements,
    style: [
      {
        selector: 'node',
        style: {
          'background-color': '#e3f0e9',
          'border-color': '#77a99a',
          'border-width': 1.5,
          color: '#263f3d',
          label: 'data(label)',
          'font-size': 12,
          'font-weight': 600,
          'text-wrap': 'wrap',
          'text-max-width': 160,
          width: 'data(width)',
          height: 'data(height)',
          padding: '12px',
          shape: 'round-rectangle',
          'text-valign': 'center',
          'text-halign': 'center',
        },
      },
    ],
  })
  graph.getElementById('alpha').position({ x: 0, y: 0 })
  graph.getElementById('beta').position({ x: 12, y: 2 })
  graph.getElementById('gamma').position({ x: 600, y: 400 })

  const before = readGraphNodeLayout(graph)
  const alpha = before.find((entry) => entry.id === 'alpha')
  const beta = before.find((entry) => entry.id === 'beta')
  assert.ok(alpha.bounds.x2 - alpha.bounds.x1 > 120 + 24)
  assert.ok(alpha.bounds.y2 - alpha.bounds.y1 > 32 + 24)
  assert.ok(findOverlappingNodePairs(before, GRAPH_OVERLAP_GAP).length > 0)

  const result = applyGraphNodeOverlapResolution(graph)
  assert.ok(result.movedIds.length > 0)
  const after = readGraphNodeLayout(graph)
  assert.deepEqual(findOverlappingNodePairs(after, GRAPH_OVERLAP_GAP), [])
  assert.deepEqual(
    after.find((entry) => entry.id === 'gamma'),
    before.find((entry) => entry.id === 'gamma'),
  )
  assert.deepEqual(graph.getElementById('gamma').position(), { x: 600, y: 400 })
  graph.destroy()
})

test('headless Cytoscape separated graph is not moved by the geometry pass', () => {
  const graph = cytoscape({
    headless: true,
    styleEnabled: true,
    elements: [
      { data: { id: 'one', width: 80, height: 24 } },
      { data: { id: 'two', width: 80, height: 24 } },
    ],
    style: [
      {
        selector: 'node',
        style: {
          'border-width': 1.5,
          width: 'data(width)',
          height: 'data(height)',
          padding: '12px',
        },
      },
    ],
  })
  graph.getElementById('one').position({ x: -200, y: 0 })
  graph.getElementById('two').position({ x: 200, y: 0 })
  const before = readGraphNodeLayout(graph)
  const result = applyGraphNodeOverlapResolution(graph)
  assert.deepEqual(result.movedIds, [])
  assert.deepEqual(readGraphNodeLayout(graph), before)
  graph.destroy()
})

test('headless Cytoscape COSE layout is de-overlapped after layout and before fit', () => {
  const elements = []
  for (let index = 0; index < 12; index += 1) {
    elements.push({
      data: {
        id: `synthetic-${index}`,
        label: index === 2
          ? 'Synthetic Shared Entity（12345678）\n跨文档来源 2 份'
          : `Synthetic Entity ${String(index).padStart(2, '0')}`,
        width: index === 2 ? 156 : 88 + (index % 3) * 16,
        height: index === 2 ? 32 : 16,
      },
    })
  }
  const edges = [
    [0, 1], [1, 2], [2, 3], [3, 4], [4, 5],
    [6, 7], [7, 8], [8, 9], [9, 10], [10, 11],
  ]
  for (const [source, target] of edges) {
    elements.push({
      data: {
        id: `edge-${source}-${target}`,
        source: `synthetic-${source}`,
        target: `synthetic-${target}`,
      },
    })
  }
  const graph = cytoscape({
    headless: true,
    styleEnabled: true,
    elements,
    layout: { name: 'null' },
    style: [
      {
        selector: 'node',
        style: {
          'background-color': '#e3f0e9',
          'border-color': '#77a99a',
          'border-width': 1.5,
          color: '#263f3d',
          label: 'data(label)',
          'font-size': 12,
          'font-weight': 600,
          'text-wrap': 'wrap',
          'text-max-width': 160,
          width: 'data(width)',
          height: 'data(height)',
          padding: '12px',
          shape: 'round-rectangle',
          'text-valign': 'center',
          'text-halign': 'center',
        },
      },
      {
        selector: 'edge',
        style: {
          'curve-style': 'bezier',
          'line-color': '#8a9a97',
          'target-arrow-color': '#8a9a97',
          'target-arrow-shape': 'triangle',
          width: 1.5,
        },
      },
    ],
  })
  graph.layout({
    name: 'cose',
    animate: false,
    fit: false,
    padding: 36,
    idealEdgeLength: 115,
    nodeRepulsion: 4_000,
    componentSpacing: 70,
  }).run()

  const before = readGraphNodeLayout(graph)
  const result = applyGraphNodeOverlapResolution(graph)
  const after = readGraphNodeLayout(graph)
  assert.ok(before.every((entry) => (
    Number.isFinite(entry.x) && Number.isFinite(entry.y)
  )))
  assert.ok(result.remainingPairs.length === 0)
  assert.deepEqual(findOverlappingNodePairs(after, GRAPH_OVERLAP_GAP), [])
  graph.destroy()
})
