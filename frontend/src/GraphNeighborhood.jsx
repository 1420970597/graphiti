import React, { useEffect, useId, useMemo, useRef, useState } from 'react'
import { Maximize2, RotateCcw } from 'lucide-react'
import { Button } from '@openuidev/react-ui/Button'
import { Tag } from '@openuidev/react-ui/Tag'
import {
  GRAPH_NEIGHBORHOOD_CAVEAT,
  buildGraphNeighborhoodModel,
  relatedRelationsForSelection,
  selectionGraphState,
  shortGraphId,
} from './graph-neighborhood-model.js'
import './GraphNeighborhood.css'

const REDUCED_MOTION_QUERY = '(prefers-reduced-motion: reduce)'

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

  onSelectRelationRef.current = onSelectRelation

  useEffect(() => {
    setSelectedEntityUuid('')
    setSelectedDocumentKey('')
  }, [model])

  function fitGraph() {
    const graph = graphRef.current
    if (!graph) return
    graph.fit(graph.elements(), 40)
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
        layout: {
          name: 'cose',
          animate: false,
          fit: true,
          padding: 36,
          idealEdgeLength: 115,
          nodeRepulsion: 4_000,
          componentSpacing: 70,
        },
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
              width: 'label',
              height: 'label',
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
      setGraphReady(true)
    }).catch(() => {
      if (active) setGraphError('关联视图加载失败，请使用下方关系列表查看证据。')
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
    graph.elements('edge').unselect()
    if (!selectedRelationId) return
    const edge = graph.getElementById(`relation:${selectedRelationId}`)
    if (edge.length) {
      edge.select()
      graph.center(edge)
      window.requestAnimationFrame(() => {
        document.getElementById(`graph-relation-${selectedRelationId}`)?.scrollIntoView({
          block: 'nearest',
          behavior: window.matchMedia(REDUCED_MOTION_QUERY).matches ? 'auto' : 'smooth',
        })
      })
    }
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
    if (!activeEntityUuid) return
    const highlight = selectionGraphState(model, activeEntityUuid, activeDocumentKey)
    const relationIds = new Set(highlight.relationIds)
    if (!relationIds.size) return
    const matchingEdges = graph.edges().filter(
      (edge) => relationIds.has(edge.data('relationId')),
    )
    if (!matchingEdges.length) return
    const focusedElements = matchingEdges.union(matchingEdges.connectedNodes())
    graph.fit(focusedElements, 56)
  }, [activeDocumentKey, activeEntityUuid, graphReady, model])

  return <div className="graph-neighborhood">
    <div className="graph-neighborhood-toolbar">
      <div className="graph-neighborhood-legend">
        <Tag size="sm" variant="success" text="跨文档共享节点" />
        <span>按当前检索结果的关系端点 UUID 汇总来源文档</span>
      </div>
      <div className="graph-neighborhood-actions">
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
          aria-label={`${model.nodes.length} 个实体与 ${model.relations.length} 条关系的关联视图；仅展示当前检索结果，可在共享实体列表中键盘选择来源`}
          aria-describedby={caveatId}
        />
        {graphError && <p className="error-note">{graphError}</p>}
        <p className="graph-neighborhood-caveat" id={caveatId}>{GRAPH_NEIGHBORHOOD_CAVEAT}</p>
      </div>
      <aside className="graph-neighborhood-panel" aria-label="跨文档共享实体与来源文档">
        <section className="graph-neighborhood-block">
          <div className="graph-neighborhood-block-heading">
            <h3>跨文档共享节点</h3>
            <Tag
              size="sm"
              variant={model.sharedNodes.length ? 'success' : 'neutral'}
              text={`${model.sharedNodes.length} 个`}
            />
          </div>
          <p className="graph-neighborhood-hint">
            仅基于本次检索返回的 {model.nodes.length} 个实体、{model.relations.length} 条关系，不代表全图覆盖。
            同名实体按 UUID 分别展示；单书多页只计一份文档。
          </p>
          {model.sharedNodes.length > 0 ? <div
            className="graph-neighborhood-entity-list"
            role="group"
            aria-label="跨文档共享实体"
          >
            {model.sharedNodes.map((node) => {
              const selected = activeEntityUuid === node.uuid
              return <Button
                key={node.uuid}
                type="button"
                variant="secondary"
                size="small"
                className={`graph-neighborhood-entity-button${selected ? ' is-selected' : ''}`}
                aria-pressed={selected}
                aria-label={`${node.name}，UUID ${node.uuid}，${node.documentCount} 份文档来源`}
                onClick={() => selectEntity(node.uuid)}
              >
                <span className="graph-neighborhood-entity-name">{node.displayName}</span>
                <span className="graph-neighborhood-entity-meta">
                  {node.documentCount} 份文档 · UUID {node.shortUuid}
                </span>
              </Button>
            })}
          </div> : <p className="graph-neighborhood-empty">当前检索结果中没有跨文档共享节点。</p>}
        </section>
        {selectedNode ? <section className="graph-neighborhood-block">
          <div className="graph-neighborhood-block-heading">
            <h3>{selectedNode.name} 的来源文档</h3>
            <Tag
              size="sm"
              variant={selectedNode.isShared ? 'success' : 'neutral'}
              text={selectedNode.isShared ? `${selectedNode.documentCount} 份文档` : '单文档'}
            />
          </div>
          <p className="graph-neighborhood-hint">
            UUID {selectedNode.uuid}。按该实体 UUID 汇总关联关系的来源；点击书名可定位该文档下相关边。
          </p>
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
                  文档 {shortGraphId(document.documentId)} · {document.evidenceCount} 条来源记录
                </span>}
              </Button>
            })}
          </div> : <p className="graph-neighborhood-empty">该实体在当前结果的关系中没有来源文档记录。</p>}
          <div className="graph-neighborhood-related-heading">
            <h4>{activeDocumentKey ? '当前文档相关边' : '相关关系边'}</h4>
            <span>{relatedRelations.length} 条</span>
          </div>
          {relatedRelations.length > 0 ? <div
            className="graph-neighborhood-related-list"
            role="group"
            aria-label="相关关系边"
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
                <small>本条关系来源：{sourceDocuments}</small>
              </Button>
            })}
          </div> : <p className="graph-neighborhood-empty">该实体在此文档下没有关联关系边。</p>}
        </section> : <p className="graph-neighborhood-hint">
          选择共享实体后，可按来源文档逐书定位相关边，并联动关系详情与证据。
        </p>}
      </aside>
    </div>
  </div>
}

export { GraphNeighborhood }
export default GraphNeighborhood
