import React, { useEffect, useId, useMemo, useRef, useState } from 'react'
import { ArrowDownToLine, Maximize2, RotateCcw, ZoomIn, ZoomOut } from 'lucide-react'
import { Button } from '@openuidev/react-ui/Button'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Tag } from '@openuidev/react-ui/Tag'
import {
  GRAPH_NEIGHBORHOOD_CAVEAT,
  buildGraphNeighborhoodModel,
  relatedRelationsForSelection,
  selectionGraphState,
  shortGraphId,
} from './graph-neighborhood-model.js'
import {
  applyGraphNodeOverlapResolution,
  fitGraphToContent,
  zoomGraphAroundSelection,
} from './graph-neighborhood-layout.js'
import './GraphNeighborhood.css'

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)'
const MAX_NODE_TEXT_WIDTH = 160
const MIN_NODE_TEXT_WIDTH = 56
const NODE_LINE_HEIGHT = 16

function graphCharacterWidth(character) {
  return /[\u2e80-\u9fff\uf900-\ufaff\uff00-\uffef]/u.test(character) ? 12 : 7
}

export function estimateGraphNodeBox(label) {
  const paragraphs = String(label ?? '').split('\n')
  let maxLineWidth = MIN_NODE_TEXT_WIDTH
  let lineCount = 0
  for (const paragraph of paragraphs) {
    let currentWidth = 0
    let paragraphLines = 1
    for (const character of Array.from(paragraph)) {
      const width = graphCharacterWidth(character)
      if (currentWidth > 0 && currentWidth + width > MAX_NODE_TEXT_WIDTH) {
        paragraphLines += 1
        currentWidth = 0
      }
      currentWidth += width
      maxLineWidth = Math.max(maxLineWidth, currentWidth)
    }
    lineCount += paragraphLines
  }
  return {
    width: Math.min(MAX_NODE_TEXT_WIDTH, Math.ceil(maxLineWidth)),
    height: Math.max(1, lineCount) * NODE_LINE_HEIGHT,
  }
}

function relationVisibleName(model, nodeUuid, fallbackName) {
  const node = model?.nodeByUuid?.[nodeUuid]
  return node?.displayName || fallbackName || ''
}

export function syncSelectedRelationEdge(graph, selectedRelationId) {
  if (!graph) return
  graph.elements('edge').unselect()
  if (!selectedRelationId) return
  const edge = graph.getElementById(`relation:${selectedRelationId}`)
  if (edge.length) edge.select()
}

export function fitExplicitSelection(graph, model, entityUuid, documentKey = '') {
  if (!graph || !entityUuid) return false
  const highlight = selectionGraphState(model, entityUuid, documentKey)
  const relationIds = new Set(highlight.relationIds)
  if (!relationIds.size) return false
  const matchingEdges = graph.edges().filter(
    (edge) => relationIds.has(edge.data('relationId')),
  )
  if (!matchingEdges.length) return false
  const focusedElements = matchingEdges.union(matchingEdges.connectedNodes())
  graph.fit(focusedElements, 56)
  return true
}

export function revealRelationEvidence(selectedRelationId, environment = {}) {
  const relationId = typeof selectedRelationId === 'string' ? selectedRelationId.trim() : ''
  if (!relationId) return false
  const doc = environment.document ?? globalThis.document
  const view = environment.window ?? globalThis.window
  const target = doc?.getElementById?.(`graph-relation-${relationId}`)
  if (!target) return false
  target.setAttribute?.('tabindex', '-1')
  target.focus?.({ preventScroll: true })
  const reducedMotion = view?.matchMedia?.(REDUCED_MOTION_QUERY)?.matches ?? false
  target.scrollIntoView?.({
    behavior: reducedMotion ? 'auto' : 'smooth',
    block: 'start',
  })
  return true
}

function GraphNeighborhood({ entities, relations, selectedRelationId, onSelectRelation }) {
  const containerRef = useRef(null)
  const graphRef = useRef(null)
  const onSelectRelationRef = useRef(onSelectRelation)
  const selectEntityRef = useRef(() => {})
  const previousSelectionRef = useRef({ entityUuid: '', documentKey: '' })
  const caveatId = useId()
  const [selectedEntityUuid, setSelectedEntityUuid] = useState('')
  const [selectedDocumentKey, setSelectedDocumentKey] = useState('')
  const [graphReady, setGraphReady] = useState(false)
  const [graphError, setGraphError] = useState('')
  const model = useMemo(
    () => buildGraphNeighborhoodModel(entities, relations),
    [entities, relations],
  )
  const selectedNode = selectedEntityUuid ? model.nodeByUuid[selectedEntityUuid] ?? null : null
  const activeEntityUuid = selectedNode?.uuid ?? ''
  const activeDocumentKey = selectedNode?.documents.some(
    (document) => document.key === selectedDocumentKey,
  ) ? selectedDocumentKey : ''
  const relatedRelations = useMemo(
    () => relatedRelationsForSelection(model, activeEntityUuid, activeDocumentKey),
    [activeDocumentKey, activeEntityUuid, model],
  )
  const selectedRelation = selectedRelationId
    ? model.relationByUuid[selectedRelationId] ?? null
    : null
  const selectedRelationSourceName = selectedRelation
    ? relationVisibleName(model, selectedRelation.source_node_uuid, selectedRelation.source_name)
    : ''
  const selectedRelationTargetName = selectedRelation
    ? relationVisibleName(model, selectedRelation.target_node_uuid, selectedRelation.target_name)
    : ''

  onSelectRelationRef.current = onSelectRelation

  useEffect(() => {
    setSelectedEntityUuid('')
    setSelectedDocumentKey('')
  }, [model])

  function fitGraph() {
    const graph = graphRef.current
    if (!graph) return
    fitGraphToContent(graph)
  }

  function zoomGraph(direction) {
    const graph = graphRef.current
    if (!graph || !graphReady) return
    zoomGraphAroundSelection(graph, model, {
      direction,
      entityUuid: activeEntityUuid,
      relationId: selectedRelation?.uuid ?? '',
    })
  }

  function selectEntity(uuid) {
    const node = model.nodeByUuid[uuid]
    if (!node) return
    if (activeEntityUuid === uuid) {
      setSelectedEntityUuid('')
      setSelectedDocumentKey('')
      return
    }
    setSelectedEntityUuid(uuid)
    setSelectedDocumentKey('')
    const nextRelated = relatedRelationsForSelection(model, uuid, '')
    if (
      nextRelated.length
      && !nextRelated.some((relation) => relation.uuid === selectedRelationId)
    ) {
      onSelectRelationRef.current?.(nextRelated[0].uuid)
    }
  }

  function selectDocument(documentKey) {
    if (!selectedNode) return
    const nextDocumentKey = activeDocumentKey === documentKey ? '' : documentKey
    setSelectedDocumentKey(nextDocumentKey)
    const nextRelated = relatedRelationsForSelection(model, selectedNode.uuid, nextDocumentKey)
    if (
      nextRelated.length
      && !nextRelated.some((relation) => relation.uuid === selectedRelationId)
    ) {
      onSelectRelationRef.current?.(nextRelated[0].uuid)
    }
  }

  function resetView() {
    setSelectedEntityUuid('')
    setSelectedDocumentKey('')
    fitGraph()
  }

  selectEntityRef.current = selectEntity

  useEffect(() => {
    if (!containerRef.current) return undefined
    let active = true
    let graph
    setGraphError('')
    import('cytoscape').then(({ default: cytoscape }) => {
      if (!active || !containerRef.current) return
      const elements = [
        ...model.nodes.map((node) => ({
          data: {
            id: node.uuid,
            label: node.graphLabel,
            kind: 'entity',
            shared: node.isShared ? 'yes' : 'no',
            ...estimateGraphNodeBox(node.graphLabel),
          },
          classes: node.isShared ? 'shared-node' : '',
        })),
        ...model.relations.map((relation) => ({
          data: {
            id: `relation:${relation.uuid}`,
            relationId: relation.uuid,
            source: relation.source_node_uuid,
            target: relation.target_node_uuid,
            label: relation.name,
          },
          classes: 'relation-edge',
        })),
      ]
      graph = cytoscape({
        container: containerRef.current,
        elements,
        layout: { name: 'null' },
        minZoom: 0.35,
        maxZoom: 2,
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
              'width': 'data(width)',
              'height': 'data(height)',
              padding: '12px',
              shape: 'round-rectangle',
              'text-valign': 'center',
              'text-halign': 'center',
            },
          },
          {
            selector: 'node.shared-node',
            style: {
              'background-color': '#d8ece4',
              'border-color': '#087f76',
              'border-width': 2.5,
            },
          },
          {
            selector: 'node.is-focused',
            style: {
              'background-color': '#c2e3d6',
              'border-color': '#075b53',
              'border-width': 3.5,
              color: '#12332f',
            },
          },
          {
            selector: 'node.is-dimmed',
            style: { opacity: 0.22 },
          },
          {
            selector: 'edge',
            style: {
              'curve-style': 'bezier',
              'line-color': '#8a9a97',
              'target-arrow-color': '#8a9a97',
              'target-arrow-shape': 'triangle',
              width: 1.5,
              label: 'data(label)',
              color: '#445552',
              'font-size': 10,
              'min-zoomed-font-size': 8,
              'text-background-color': '#fff',
              'text-background-opacity': 0.92,
              'text-background-padding': 2,
              'text-rotation': 'autorotate',
            },
          },
          {
            selector: 'edge.is-focused',
            style: {
              'line-color': '#08796d',
              'target-arrow-color': '#08796d',
              width: 2.6,
              color: '#075b53',
              'font-weight': 600,
            },
          },
          {
            selector: 'edge.is-book-match',
            style: {
              'line-color': '#08796d',
              'target-arrow-color': '#08796d',
              width: 3,
              color: '#075b53',
              'font-weight': 700,
            },
          },
          {
            selector: 'edge.is-dimmed',
            style: { opacity: 0.18 },
          },
          {
            selector: 'edge:selected',
            style: {
              'line-color': '#08796d',
              'target-arrow-color': '#08796d',
              width: 3.5,
              color: '#075b53',
              'font-weight': 700,
            },
          },
        ],
      })
      graph.on('tap', 'edge', (event) => {
        onSelectRelationRef.current?.(event.target.data('relationId'))
      })
      graph.on('tap', 'node', (event) => {
        selectEntityRef.current?.(event.target.id())
      })
      graphRef.current = graph
      const layout = graph.layout({
        name: 'cose',
        animate: false,
        fit: false,
        padding: 36,
        idealEdgeLength: 115,
        nodeRepulsion: 4_000,
        componentSpacing: 70,
      })
      layout.one('layoutstop', () => {
        if (!active || !containerRef.current) return
        applyGraphNodeOverlapResolution(graph)
        fitGraphToContent(graph)
        setGraphReady(true)
      })
      layout.run()
    }).catch(() => {
      if (active) setGraphError('关联视图加载失败，请用关系列表查看证据。')
    })
    return () => {
      active = false
      graph?.destroy()
      graphRef.current = null
      setGraphReady(false)
    }
  }, [model])

  useEffect(() => {
    const graph = graphRef.current
    if (!graphReady || !graph) return
    const highlight = selectionGraphState(model, activeEntityUuid, activeDocumentKey)
    const relationIds = new Set(highlight.relationIds)
    const connectedNodeIds = new Set(highlight.connectedNodeIds)
    graph.batch(() => {
      graph.nodes().forEach((node) => {
        node.removeClass('is-focused is-dimmed')
        if (!highlight.hasSelection) return
        if (node.id() === activeEntityUuid) node.addClass('is-focused')
        else if (!connectedNodeIds.has(node.id())) node.addClass('is-dimmed')
      })
      graph.edges().forEach((edge) => {
        edge.removeClass('is-focused is-book-match is-dimmed')
        if (!highlight.hasSelection) return
        if (!relationIds.has(edge.data('relationId'))) {
          edge.addClass('is-dimmed')
        } else if (highlight.hasDocumentFilter) {
          edge.addClass('is-book-match')
        } else {
          edge.addClass('is-focused')
        }
      })
    })
  }, [activeDocumentKey, activeEntityUuid, graphReady, model])

  useEffect(() => {
    const graph = graphRef.current
    if (!graphReady || !graph) return
    syncSelectedRelationEdge(graph, selectedRelationId)
  }, [graphReady, model, selectedRelationId])

  useEffect(() => {
    const graph = graphRef.current
    if (!graphReady || !graph) return
    const previous = previousSelectionRef.current
    if (
      previous.entityUuid === activeEntityUuid
      && previous.documentKey === activeDocumentKey
    ) return
    previousSelectionRef.current = {
      entityUuid: activeEntityUuid,
      documentKey: activeDocumentKey,
    }
    fitExplicitSelection(graph, model, activeEntityUuid, activeDocumentKey)
  }, [activeDocumentKey, activeEntityUuid, graphReady, model])

  return <div className="graph-neighborhood">
    <div className="graph-neighborhood-toolbar">
      <div className="graph-neighborhood-status">
        <div className="graph-neighborhood-legend">
          <span>本次 {model.nodes.length} 实体 · {model.relations.length} 关系</span>
        </div>
        <div className="graph-neighborhood-zoom" role="group" aria-label="关联视图缩放">
          <IconButton
            variant="secondary"
            size="small"
            type="button"
            icon={<ZoomOut size={16} />}
            aria-label="缩小关联视图"
            title="缩小关联视图"
            onClick={() => zoomGraph('out')}
          />
          <IconButton
            variant="secondary"
            size="small"
            type="button"
            icon={<ZoomIn size={16} />}
            aria-label="放大关联视图"
            title="放大关联视图"
            onClick={() => zoomGraph('in')}
          />
        </div>
      </div>
      <div className="graph-neighborhood-actions">
        {selectedRelation && <Button
          variant="secondary"
          size="small"
          type="button"
          iconLeft={<ArrowDownToLine size={14} />}
          aria-controls={`graph-relation-${selectedRelationId}`}
          onClick={() => revealRelationEvidence(selectedRelationId)}
        >查看关系证据</Button>}
        <Button
          variant="secondary"
          size="small"
          type="button"
          iconLeft={<Maximize2 size={14} />}
          onClick={fitGraph}
        >适应画布</Button>
        <Button
          variant="tertiary"
          size="small"
          type="button"
          iconLeft={<RotateCcw size={14} />}
          onClick={resetView}
        >重置视图</Button>
      </div>
    </div>
    <div className="graph-neighborhood-workspace">
      <div className="graph-neighborhood-canvas-column">
        <div
          className="graph-canvas graph-neighborhood-canvas"
          ref={containerRef}
          role="img"
          aria-label={`${model.nodes.length} 个实体、${model.relations.length} 条关系的关联视图；仅本次检索结果`}
          aria-describedby={caveatId}
        />
        {selectedRelation && <p className="graph-neighborhood-selected-relation">
          <span>{selectedRelationSourceName}</span>
          <span className="graph-neighborhood-selected-relation-arrow">{' → '}</span>
          <strong className="graph-neighborhood-selected-relation-type">{selectedRelation.name}</strong>
          <span className="graph-neighborhood-selected-relation-arrow">{' → '}</span>
          <span>{selectedRelationTargetName}</span>
        </p>}
        {graphError && <p className="error-note">{graphError}</p>}
        <p className="graph-neighborhood-notice" id={caveatId} role="note">
          {GRAPH_NEIGHBORHOOD_CAVEAT}
        </p>
        <details className="graph-neighborhood-help">
          <summary>规则说明</summary>
          <p>
            统计规则：按关系两端汇总来源；单书多页只计一份文档；同名实体或文档以短 UUID 区分展示。
          </p>
        </details>
      </div>
      <aside className="graph-neighborhood-panel" aria-label="图中实体与来源文档">
        <section className="graph-neighborhood-block">
          <div className="graph-neighborhood-block-heading">
            <h3>图中实体</h3>
            <Tag
              size="sm"
              variant={model.sharedNodes.length ? 'success' : 'neutral'}
              text={`${model.nodes.length} 个 · 共享 ${model.sharedNodes.length} 个`}
            />
          </div>
          {model.nodes.length > 0 ? <div
            className="graph-neighborhood-entity-list"
            role="group"
            aria-label="图中全部实体"
          >
            {model.nodes.map((node) => {
              const selected = activeEntityUuid === node.uuid
              const sourceSummary = node.isShared
                ? `${node.documentCount} 份文档`
                : node.documents.length
                  ? '单文档'
                  : '无来源文档'
              const sourceLabel = node.isShared
                ? `${node.documentCount} 份文档来源`
                : node.documents.length
                  ? '单文档来源'
                  : '无来源文档'
              return <Button
                key={node.uuid}
                type="button"
                variant="secondary"
                size="small"
                className={`graph-neighborhood-entity-button${selected ? ' is-selected' : ''}`}
                aria-pressed={selected}
                aria-label={`${node.name}，UUID ${node.uuid}，${sourceLabel}`}
                onClick={() => selectEntity(node.uuid)}
              >
                <span className="graph-neighborhood-entity-name">{node.displayName}</span>
                <span className="graph-neighborhood-entity-meta">
                  {sourceSummary} · UUID {node.shortUuid}
                </span>
              </Button>
            })}
          </div> : <p className="graph-neighborhood-empty">当前检索结果中没有实体。</p>}
          {model.nodes.length > 0 && model.sharedNodes.length === 0
            && <p className="graph-neighborhood-empty">当前检索结果中没有跨文档共享节点。</p>}
        </section>
        {selectedNode && <section className="graph-neighborhood-block">
          <div className="graph-neighborhood-block-heading">
            <h3>{selectedNode.displayName} 的来源文档</h3>
            <Tag
              size="sm"
              variant={selectedNode.isShared ? 'success' : 'neutral'}
              text={selectedNode.isShared
                ? `${selectedNode.documentCount} 份文档`
                : selectedNode.documents.length ? '单文档' : '无来源文档'}
            />
          </div>
          <p className="graph-neighborhood-uuid">UUID {selectedNode.uuid}</p>
          {selectedNode.documents.length > 0 ? <div
            className="graph-neighborhood-document-list"
            role="group"
            aria-label={`${selectedNode.name} 的来源文档`}
          >
            {selectedNode.documents.map((document) => {
              const selected = activeDocumentKey === document.key
              return <Button
                key={document.key}
                type="button"
                variant="secondary"
                size="small"
                className={`graph-neighborhood-document-button${selected ? ' is-selected' : ''}`}
                aria-pressed={selected}
                aria-label={`${document.displayTitle}，${document.pageLabel}，${document.relationIds.length} 条相关关系`}
                onClick={() => selectDocument(document.key)}
              >
                <span className="graph-neighborhood-document-title">{document.displayTitle}</span>
                <span className="graph-neighborhood-document-meta">
                  {document.pageLabel} · {document.relationIds.length} 条相关关系
                </span>
                {document.documentId && <span className="graph-neighborhood-document-id">
                  文档 {shortGraphId(document.documentId)} · {document.evidenceCount} 条来源
                </span>}
              </Button>
            })}
          </div> : <p className="graph-neighborhood-empty">该实体在当前结果中没有来源文档记录。</p>}
          <div className="graph-neighborhood-related-heading">
            <h4>{activeDocumentKey ? '当前文档相关边' : '相关边'}</h4>
            <span>{relatedRelations.length} 条</span>
          </div>
          {relatedRelations.length > 0 ? <div
            className="graph-neighborhood-related-list"
            role="group"
            aria-label="相关边"
          >
            {relatedRelations.map((relation) => {
              const selected = relation.uuid === selectedRelationId
              const sourceDocuments = relation.documents
                .map((document) => document.displayTitle)
                .join('、') || '未关联文档'
              return <Button
                key={relation.uuid}
                type="button"
                variant="secondary"
                size="small"
                className={`graph-neighborhood-relation-button${selected ? ' is-selected' : ''}`}
                aria-pressed={selected}
                onClick={() => onSelectRelationRef.current?.(relation.uuid)}
              >
                <strong>{relation.name}</strong>
                <span>{relation.source_name} → {relation.target_name}</span>
                <small>来源：{sourceDocuments}</small>
              </Button>
            })}
          </div> : <p className="graph-neighborhood-empty">该文档下没有相关边。</p>}
        </section>}
      </aside>
    </div>
  </div>
}

export { GraphNeighborhood }
export default GraphNeighborhood
