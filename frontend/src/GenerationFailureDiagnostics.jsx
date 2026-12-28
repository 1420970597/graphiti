import React, { useState } from 'react'
import { ClipboardCheck } from 'lucide-react'
import { Button } from '@openuidev/react-ui/Button'
import { Tag } from '@openuidev/react-ui/Tag'
import {
  formatGenerationDiagnosticCopyText,
  normalizeGenerationDiagnostic,
} from './generation-diagnostics.js'

export function GenerationFailureDiagnostics({
  diagnostic,
  taskId = '',
  jobId = '',
  compact = false,
}) {
  const [copyState, setCopyState] = useState('idle')
  const normalized = normalizeGenerationDiagnostic(diagnostic, { taskId, jobId })
  if (!normalized) return null

  async function copyDiagnostic() {
    const text = formatGenerationDiagnosticCopyText(normalized, { taskId, jobId })
    try {
      if (!globalThis.navigator?.clipboard?.writeText) throw new Error('clipboard unavailable')
      await globalThis.navigator.clipboard.writeText(text)
      setCopyState('copied')
    } catch {
      setCopyState('failed')
    }
  }

  return <section
    className={`generation-diagnostic${compact ? ' is-compact' : ''}`}
    aria-label="生成任务失败诊断"
  >
    <div className="generation-diagnostic-heading">
      <div className="generation-diagnostic-tags">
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
    <strong className="generation-diagnostic-summary">{normalized.summary}</strong>
    <dl className="generation-diagnostic-fields">
      <div><dt>失败阶段</dt><dd>{normalized.stageLabel}</dd></div>
      {normalized.taskId && <div><dt>任务</dt><dd>{normalized.taskId}</dd></div>}
      {normalized.jobId && <div><dt>作业</dt><dd>{normalized.jobId}</dd></div>}
      <div><dt>处理建议</dt><dd>{normalized.guidance}</dd></div>
    </dl>
    {copyState === 'copied' && <span className="generation-diagnostic-copy-state" role="status">已复制脱敏诊断</span>}
    {copyState === 'failed' && <span className="generation-diagnostic-copy-state" role="status">复制失败，请手动选择诊断文本</span>}
  </section>
}
