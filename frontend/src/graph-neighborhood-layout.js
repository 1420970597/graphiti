export const GRAPH_OVERLAP_GAP = 10
export const GRAPH_FIT_PADDING = 40
const EPSILON = 1e-6

function compareIds(left, right) {
  if (left < right) return -1
  if (left > right) return 1
  return 0
}

function finiteOr(value, fallback) {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback
}

function normalizeEntries(entries) {
  const list = Array.isArray(entries) ? entries : []
  return list
    .map((entry, index) => {
      const id = entry?.id == null ? `node-${index}` : String(entry.id)
      const x = finiteOr(entry?.x, 0)
      const y = finiteOr(entry?.y, 0)
      const rawBounds = entry?.bounds ?? {}
      let x1 = finiteOr(rawBounds.x1, x)
      let y1 = finiteOr(rawBounds.y1, y)
      let x2 = finiteOr(rawBounds.x2, x)
      let y2 = finiteOr(rawBounds.y2, y)
      if (x1 > x2) [x1, x2] = [x2, x1]
      if (y1 > y2) [y1, y2] = [y2, y1]
      return {
        id,
        x,
        y,
        left: x - x1,
        right: x2 - x,
        top: y - y1,
        bottom: y2 - y,
        order: index,
      }
    })
    .sort(
      (left, right) => left.y - right.y
        || left.x - right.x
        || compareIds(left.id, right.id)
        || left.order - right.order,
    )
}

function boundsAt(node, x = node.x, y = node.y) {
  return {
    x1: x - node.left,
    y1: y - node.top,
    x2: x + node.right,
    y2: y + node.bottom,
  }
}

function overlapBetween(leftBox, rightBox, gap) {
  const overlapX = Math.min(leftBox.x2, rightBox.x2)
    - Math.max(leftBox.x1, rightBox.x1)
    + gap
  const overlapY = Math.min(leftBox.y2, rightBox.y2)
    - Math.max(leftBox.y1, rightBox.y1)
    + gap
  if (overlapX <= EPSILON || overlapY <= EPSILON) return null
  return { overlapX, overlapY }
}

function overlapsAt(node, x, y, other, gap) {
  return Boolean(overlapBetween(
    boundsAt(node, x, y),
    boundsAt(other),
    gap,
  ))
}

function collectOverlapPairs(nodes, gap) {
  const pairs = []
  for (let leftIndex = 0; leftIndex < nodes.length; leftIndex += 1) {
    for (let rightIndex = leftIndex + 1; rightIndex < nodes.length; rightIndex += 1) {
      const left = nodes[leftIndex]
      const right = nodes[rightIndex]
      const overlap = overlapBetween(boundsAt(left), boundsAt(right), gap)
      if (!overlap) continue
      pairs.push({ a: left, b: right, ...overlap })
    }
  }
  return pairs
}

function publicPair(pair) {
  return {
    a: pair.a.id,
    b: pair.b.id,
    overlapX: pair.overlapX,
    overlapY: pair.overlapY,
  }
}

export function findOverlappingNodePairs(entries, gap = GRAPH_OVERLAP_GAP) {
  const safeGap = Math.max(0, finiteOr(gap, GRAPH_OVERLAP_GAP))
  const nodes = normalizeEntries(entries)
  return collectOverlapPairs(nodes, safeGap).map(publicPair)
}

function pushPastVerticalBlockers(node, placed, gap) {
  const nodeBox = boundsAt(node)
  let maxRight = -Infinity
  for (const other of placed) {
    const otherBox = boundsAt(other)
    const overlapY = Math.min(nodeBox.y2, otherBox.y2)
      - Math.max(nodeBox.y1, otherBox.y1)
      + gap
    if (overlapY <= EPSILON) continue
    maxRight = Math.max(maxRight, otherBox.x2)
  }
  if (!Number.isFinite(maxRight)) return { x: node.x, y: node.y }
  return { x: maxRight + gap + node.left, y: node.y }
}

export function resolveGraphNodeOverlaps(entries, options = {}) {
  const gap = Math.max(0, finiteOr(options.gap, GRAPH_OVERLAP_GAP))
  const nodes = normalizeEntries(entries)
  const initial = new Map(nodes.map((node) => [node.id, { x: node.x, y: node.y }]))
  const placed = []
  let usedFallback = false

  for (const node of nodes) {
    const blockers = placed.filter((other) => (
      overlapsAt(node, node.x, node.y, other, gap)
    ))
    if (!blockers.length) {
      placed.push(node)
      continue
    }

    let best = null
    for (const blocker of blockers) {
      const candidates = [
        { x: blocker.x + blocker.right + gap + node.left, y: node.y },
        { x: blocker.x - blocker.left - gap - node.right, y: node.y },
        { x: node.x, y: blocker.y + blocker.bottom + gap + node.top },
        { x: node.x, y: blocker.y - blocker.top - gap - node.bottom },
      ]
      for (const candidate of candidates) {
        const deltaX = candidate.x - node.x
        const deltaY = candidate.y - node.y
        const distance = deltaX * deltaX + deltaY * deltaY
        if (best && distance >= best.distance) continue
        if (placed.some((other) => (
          overlapsAt(node, candidate.x, candidate.y, other, gap)
        ))) continue
        best = { x: candidate.x, y: candidate.y, distance }
      }
    }
    if (!best) {
      best = pushPastVerticalBlockers(node, placed, gap)
      usedFallback = true
    }
    node.x = best.x
    node.y = best.y
    placed.push(node)
  }

  const remaining = collectOverlapPairs(nodes, gap)
  const movedIds = nodes
    .filter((node) => {
      const origin = initial.get(node.id)
      return Math.abs(node.x - origin.x) > EPSILON || Math.abs(node.y - origin.y) > EPSILON
    })
    .map((node) => node.id)

  return {
    positions: new Map(nodes.map((node) => [node.id, { x: node.x, y: node.y }])),
    movedIds,
    usedFallback,
    remainingPairs: remaining.map(publicPair),
  }
}

export function readGraphNodeLayout(graph) {
  if (!graph || typeof graph.nodes !== 'function') return []
  return graph.nodes().map((node) => {
    const position = node.position()
    const bounds = typeof node.boundingBox === 'function'
      ? node.boundingBox({
        includeLabels: true,
        includeOverlays: true,
        includeUnderlays: true,
        includeOutlines: true,
      })
      : { x1: position.x, y1: position.y, x2: position.x, y2: position.y }
    return {
      id: node.id(),
      x: position.x,
      y: position.y,
      bounds: {
        x1: bounds.x1,
        y1: bounds.y1,
        x2: bounds.x2,
        y2: bounds.y2,
      },
    }
  })
}

export function applyGraphNodeOverlapResolution(graph, options = {}) {
  const entries = readGraphNodeLayout(graph)
  const result = resolveGraphNodeOverlaps(entries, options)
  if (!result.movedIds.length || !graph || typeof graph.nodes !== 'function') {
    return result
  }
  const movedIds = new Set(result.movedIds)
  const apply = () => {
    graph.nodes().forEach((node) => {
      if (!movedIds.has(node.id())) return
      const position = result.positions.get(node.id())
      if (!position) return
      node.position({ x: position.x, y: position.y })
    })
  }
  if (typeof graph.batch === 'function') graph.batch(apply)
  else apply()
  return result
}

export function fitGraphToContent(graph, padding = GRAPH_FIT_PADDING) {
  if (!graph || typeof graph.fit !== 'function') return false
  const elements = typeof graph.elements === 'function' ? graph.elements() : null
  if (!elements) return false
  const bounds = typeof elements.boundingBox === 'function'
    ? elements.boundingBox()
    : null
  const width = typeof graph.width === 'function' ? graph.width() : 0
  const height = typeof graph.height === 'function' ? graph.height() : 0
  if (
    bounds
    && Number.isFinite(bounds.w) && Number.isFinite(bounds.h)
    && bounds.w > 0 && bounds.h > 0
    && width > padding * 2 && height > padding * 2
  ) {
    const fitZoom = Math.min(
      (width - padding * 2) / bounds.w,
      (height - padding * 2) / bounds.h,
    )
    if (
      Number.isFinite(fitZoom) && fitZoom > 0
      && typeof graph.minZoom === 'function'
      && typeof graph.minZoom() === 'number'
      && fitZoom < graph.minZoom()
    ) {
      graph.minZoom(fitZoom * 0.999)
    }
  }
  graph.fit(elements, padding)
  return true
}

export const GRAPH_READABLE_ZOOM = 1.2
export const GRAPH_ZOOM_STEP = 0.25

export function nextGraphZoom(currentZoom, direction, bounds = {}) {
  const current = finiteOr(currentZoom, 1)
  const minZoom = finiteOr(bounds.minZoom, 0.35)
  const maxZoom = finiteOr(bounds.maxZoom, 2)
  const lower = Math.min(minZoom, maxZoom)
  const upper = Math.max(minZoom, maxZoom)
  let target
  if (direction === 'in') {
    target = current < 1
      ? Math.max(GRAPH_READABLE_ZOOM, current + GRAPH_ZOOM_STEP)
      : current + GRAPH_ZOOM_STEP
  } else if (direction === 'out') {
    target = current - GRAPH_ZOOM_STEP
  } else {
    target = current
  }
  return Math.min(upper, Math.max(lower, target))
}

function graphNodePoint(graph, id) {
  if (!id || typeof graph.getElementById !== 'function') return null
  const node = graph.getElementById(id)
  if (!node || node.length === 0) return null
  const position = typeof node.position === 'function' ? node.position() : null
  if (
    !position
    || !Number.isFinite(position.x)
    || !Number.isFinite(position.y)
  ) {
    return null
  }
  return { x: position.x, y: position.y }
}

export function zoomGraphAroundSelection(graph, model, options = {}) {
  if (!graph || typeof graph.zoom !== 'function') return null
  const currentZoom = Number(graph.zoom())
  if (!Number.isFinite(currentZoom) || currentZoom <= 0) return null
  const minZoom = typeof graph.minZoom === 'function' ? Number(graph.minZoom()) : 0.35
  const maxZoom = typeof graph.maxZoom === 'function' ? Number(graph.maxZoom()) : 2
  const nextZoom = nextGraphZoom(currentZoom, options.direction, { minZoom, maxZoom })
  if (!Number.isFinite(nextZoom) || Math.abs(nextZoom - currentZoom) < EPSILON) {
    return null
  }
  const width = typeof graph.width === 'function' ? Number(graph.width()) : 0
  const height = typeof graph.height === 'function' ? Number(graph.height()) : 0
  if (!(width > 0) || !(height > 0)) return null
  const pan = typeof graph.pan === 'function' ? graph.pan() : null
  if (!pan || !Number.isFinite(pan.x) || !Number.isFinite(pan.y)) return null

  let focus = null
  const entityUuid = typeof options.entityUuid === 'string' ? options.entityUuid : ''
  if (entityUuid && model?.nodeByUuid?.[entityUuid]) {
    focus = graphNodePoint(graph, entityUuid)
  }
  if (!focus) {
    const relationId = typeof options.relationId === 'string' ? options.relationId : ''
    const relation = relationId ? model?.relationByUuid?.[relationId] : null
    if (relation) {
      const source = graphNodePoint(graph, relation.source_node_uuid)
      const target = graphNodePoint(graph, relation.target_node_uuid)
      if (source && target) {
        focus = {
          x: (source.x + target.x) / 2,
          y: (source.y + target.y) / 2,
        }
      }
    }
  }
  if (!focus) {
    focus = {
      x: (width / 2 - pan.x) / currentZoom,
      y: (height / 2 - pan.y) / currentZoom,
    }
  }
  if (!Number.isFinite(focus.x) || !Number.isFinite(focus.y)) return null
  const nextPan = {
    x: width / 2 - focus.x * nextZoom,
    y: height / 2 - focus.y * nextZoom,
  }
  if (typeof graph.viewport === 'function') {
    graph.viewport({ zoom: nextZoom, pan: nextPan })
  } else {
    graph.zoom(nextZoom)
    if (typeof graph.pan === 'function') graph.pan(nextPan)
  }
  return { zoom: nextZoom, pan: nextPan, focus }
}
