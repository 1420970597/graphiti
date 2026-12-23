import React, { useState } from 'react'
import { ClipboardCheck } from 'lucide-react'
import { Button } from '@openuidev/react-ui/Button'
import { Tag } from '@openuidev/react-ui/Tag'
import {
  formatIngestionDiagnosticCopyText,
  normalizeIngestionDiagnostic,
} from './ingestion-diagnostics.js'

export function IngestionFailureDiagnostics({
  diagnostic,
  documentId = '',
  jobId = '',
  compact = false,
}) {
  const [copyState, setCopyState] = useState('idle')
  const normalized = normalizeIngestionDiagnostic(diagnostic, { documentId })
  if (!normalized) return null

  async function copyDiagnostic() {
    const text = formatIngestionDiagnosticCopyText(normalized, { jobId, documentId })
    try {
      if (!globalThis.navigator?.clipboard?.writeText) throw new Error('clipboard unavailable')
      await globalThis.navigator.clipboard.writeText(text)
      setCopyState('copied')
    } catch {
      setCopyState('failed')
    }
  }

  const pageLabel = normalized.pageStart !== null && normalized.pageEnd !== null
    ? `第 ${normalized.pageStart}-${normalized.pageEnd} 页`
    : ''
  return <section
    className={`ingestion-diagnostic${compact ? ' is-compact' : ''}`}
    aria-label="图谱入库失败诊断"
  >
    <div className="ingestion-diagnostic-heading">
      <div className="ingestion-diagnostic-tags">
        <Tag
          size="sm"
          variant={normalized.retryable ? 'warning' : 'danger'}
          text={normalized.retryLabel}
        />
        <code>{normalized.code}</code>
      </div>
      <Button
        variant="secondary"
        size="small"
        iconLeft={<ClipboardCheck size={13} />}
        onClick={copyDiagnostic}
      >
        {copyState === 'copied' ? '已复制诊断' : '复制诊断'}
      </Button>
    </div>
    <strong className="ingestion-diagnostic-summary">{normalized.summary}</strong>
    <dl className="ingestion-diagnostic-fields">
      <div><dt>失败阶段</dt><dd>{normalized.stageLabel}</dd></div>
      {normalized.documentId && <div><dt>文档</dt><dd>{normalized.documentId}</dd></div>}
      {normalized.chunkId && <div>
        <dt>分块</dt>
        <dd>{normalized.chunkId}{pageLabel ? `（${pageLabel}）` : ''}</dd>
      </div>}
      <div><dt>处理建议</dt><dd>{normalized.guidance}</dd></div>
    </dl>
    {copyState === 'copied' && <span className="ingestion-diagnostic-copy-state" role="status">已复制脱敏诊断</span>}
    {copyState === 'failed' && <span className="ingestion-diagnostic-copy-state" role="status">复制失败，请手动选择诊断文本</span>}
  </section>
}
