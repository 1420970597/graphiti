import React, { useEffect, useId, useRef, useState } from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { Input } from '@openuidev/react-ui/Input'
import { Label } from '@openuidev/react-ui/Label'
import { Tag } from '@openuidev/react-ui/Tag'
import { documentsApi } from './api.js'
import { formatDisplayDateTime } from './date-format.js'

export const DELETION_REQUEST_ADMIN_ROLES = ['data_admin', 'system_admin']
export const DELETION_REQUEST_MAX_REASON_LENGTH = 2_000
export const DELETION_REQUEST_SEMANTICS =
  '本请求只登记待审核的删除意向：不会删除原文件、页面、抽取文本、图谱、样本或导出，也不会启动后台任务或改变来源导出策略。下游影响尚未评估。'

export function canRequestDocumentDeletion(roles = []) {
  const safeRoles = Array.isArray(roles) ? roles : []
  return DELETION_REQUEST_ADMIN_ROLES.some((role) => safeRoles.includes(role))
}

export function normalizeDeletionRequestReason(reason) {
  const normalized = String(reason ?? '').trim()
  if (!normalized) throw new Error('登记删除请求必须填写原因。')
  if (normalized.length > DELETION_REQUEST_MAX_REASON_LENGTH) {
    throw new Error(`删除请求原因不能超过 ${DELETION_REQUEST_MAX_REASON_LENGTH} 个字符。`)
  }
  return normalized
}

export function buildDocumentDeletionRequestPayload({ sourceSnapshotSha256, reason }) {
  const snapshot = String(sourceSnapshotSha256 ?? '').trim()
  if (!/^[0-9a-f]{64}$/.test(snapshot)) {
    throw new Error('当前来源版本不可用，请刷新文档详情后重试。')
  }
  return {
    source_snapshot_sha256: snapshot,
    reason: normalizeDeletionRequestReason(reason),
  }
}

export function shortSourceSnapshot(value) {
  const snapshot = String(value ?? '')
  return snapshot ? `${snapshot.slice(0, 12)}…` : ''
}

export function describeDeletionRequestMatch(request) {
  if (!request) return 'none'
  return request.source_matches_current ? 'pending' : 'mismatched'
}

function formatRequestTimestamp(value) {
  return formatDisplayDateTime(value)
}

export function DocumentDeletionRequest({
  documentId,
  document,
  initialView = null,
  canManage,
  roles,
  api = documentsApi,
  onRequestCreated,
}) {
  const targetDocumentId = documentId ?? document?.document_id ?? ''
  const providedMatches = Boolean(initialView && initialView.document_id === targetDocumentId)
  const canEdit = canManage ?? canRequestDocumentDeletion(roles)
  const reasonId = useId()
  const requestRef = useRef(0)
  const submitRef = useRef(0)
  const submittingRef = useRef(false)
  const mountedRef = useRef(true)
  const [view, setView] = useState(providedMatches ? initialView : null)
  const [reason, setReason] = useState('')
  const [loadState, setLoadState] = useState({
    loading: Boolean(targetDocumentId) && !providedMatches,
    error: '',
  })
  const [submitState, setSubmitState] = useState({ submitting: false, error: '', receipt: null })
  const [reloadToken, setReloadToken] = useState(0)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestRef.current += 1
      submitRef.current += 1
    }
  }, [])

  useEffect(() => {
    const requestId = ++requestRef.current
    if (!targetDocumentId) {
      setView(null)
      setLoadState({ loading: false, error: '' })
      return undefined
    }
    const matchingProvided =
      reloadToken === 0 && initialView?.document_id === targetDocumentId ? initialView : null
    if (matchingProvided) {
      setView(matchingProvided)
      setLoadState({ loading: false, error: '' })
      return undefined
    }
    let active = true
    setView(null)
    setLoadState({ loading: true, error: '' })
    const loader = api?.getDeletionRequest ?? documentsApi.getDeletionRequest
    Promise.resolve()
      .then(() => loader(targetDocumentId))
      .then((result) => {
        if (!active || requestRef.current !== requestId) return
        setView(result)
        setLoadState({ loading: false, error: '' })
      })
      .catch((error) => {
        if (!active || requestRef.current !== requestId) return
        setView(null)
        setLoadState({
          loading: false,
          error: error?.message || '读取删除请求失败。',
        })
      })
    return () => {
      active = false
      requestRef.current += 1
    }
  }, [targetDocumentId, reloadToken])

  useEffect(() => {
    submitRef.current += 1
    submittingRef.current = false
    // Keep the same state values when the document changes before any draft or
    // receipt exists so a document switch does not cause an extra render.
    setReason((current) => (current ? '' : current))
    setSubmitState((current) => (
      current.submitting || current.error || current.receipt
        ? { submitting: false, error: '', receipt: null }
        : current
    ))
  }, [targetDocumentId])

  async function submitRequest(event) {
    event.preventDefault()
    if (!canEdit || !targetDocumentId || !view || submitState.submitting) return
    if (submittingRef.current) return
    let payload
    try {
      payload = buildDocumentDeletionRequestPayload({
        sourceSnapshotSha256: view.current_source_snapshot_sha256,
        reason,
      })
    } catch (error) {
      setSubmitState({ submitting: false, error: error.message, receipt: null })
      return
    }
    const requestId = ++submitRef.current
    submittingRef.current = true
    setSubmitState({ submitting: true, error: '', receipt: null })
    try {
      const saver = api?.createDeletionRequest ?? documentsApi.createDeletionRequest
      const result = await saver(targetDocumentId, payload)
      if (!mountedRef.current || submitRef.current !== requestId) return
      submittingRef.current = false
      setReason('')
      setView((current) => ({
        ...(current ?? { document_id: targetDocumentId }),
        request: {
          request_id: result.request_id,
          status: result.status,
          requested_at: result.requested_at,
          source_matches_current: true,
          downstream_impact: result.downstream_impact,
        },
      }))
      setSubmitState({ submitting: false, error: '', receipt: result })
      onRequestCreated?.(result)
    } catch (error) {
      if (!mountedRef.current || submitRef.current !== requestId) return
      submittingRef.current = false
      setSubmitState({
        submitting: false,
        error: error?.message || '登记删除请求失败。',
        receipt: null,
      })
      if (error?.status === 409) {
        // The preview no longer matches the persisted source or request: clear
        // it instead of inviting a retry with stale values.
        setView(null)
        setReloadToken((value) => value + 1)
      }
    }
  }

  const request = view?.request ?? null
  const matchState = describeDeletionRequestMatch(request)
  const canSubmit = Boolean(
    canEdit
    && view?.current_source_snapshot_sha256
    && matchState !== 'mismatched'
    && !submitState.submitting,
  )
  const intakeCounts = {
    pageCount: Array.isArray(document?.pages) ? document.pages.length : null,
    sourceBlockCount: Array.isArray(document?.source_blocks) ? document.source_blocks.length : null,
    chunkCount: Array.isArray(document?.chunks) ? document.chunks.length : null,
  }

  return <section className="document-deletion-request" aria-label="处理副本删除请求">
    <div className="document-deletion-request-heading">
      <div className="document-deletion-request-title">
        <h3>处理副本删除请求</h3>
        {request
          ? <Tag
            size="sm"
            variant={matchState === 'pending' ? 'warning' : 'danger'}
            text={matchState === 'pending' ? '待审核意向' : '来源不一致'}
          />
          : <Tag size="sm" variant="neutral" text="尚无请求" />}
        <Tag size="sm" variant="neutral" text="仅登记" />
      </div>
      {view && <span className="document-deletion-request-meta">
        文档状态 {view.document_status} · 图谱状态 {view.ingest_status}
      </span>}
    </div>
    <p className="document-deletion-request-note" role="note">{DELETION_REQUEST_SEMANTICS}</p>
    {!targetDocumentId && <p className="secondary-text">缺少文档标识。</p>}
    {loadState.loading && <div className="loading-state">正在读取删除请求…</div>}
    {loadState.error && <div className="detail-error-row">
      <Callout variant="danger" title="删除请求不可用" description={loadState.error} />
      <Button variant="secondary" size="small" type="button" onClick={() => setReloadToken((value) => value + 1)}>重试读取</Button>
    </div>}
    {view && <div className="document-deletion-request-summary">
      <div><strong>当前来源版本</strong><span>{view.current_source_snapshot_sha256 ? shortSourceSnapshot(view.current_source_snapshot_sha256) : '仅管理员可见'}</span></div>
      <div><strong>已存内容规模</strong><span>
        {intakeCounts.pageCount == null ? '页数未知' : `${intakeCounts.pageCount} 页`}
        {intakeCounts.sourceBlockCount == null ? '' : ` · ${intakeCounts.sourceBlockCount} 个结构块`}
        {intakeCounts.chunkCount == null ? '' : ` · ${intakeCounts.chunkCount} 个片段`}
      </span></div>
      <div><strong>下游影响</strong><span>未评估</span></div>
    </div>}
    {request && <div className={`document-deletion-request-record${matchState === 'mismatched' ? ' is-mismatched' : ''}`}>
      <div><strong>请求 ID</strong><span>{request.request_id}</span></div>
      <div><strong>登记时间</strong><span>{formatRequestTimestamp(request.requested_at)}</span></div>
      <div><strong>请求状态</strong><span>{request.status === 'pending' ? '待审核（尚未执行）' : request.status}</span></div>
    </div>}
    {request && matchState === 'mismatched' && <Callout
      variant="warning"
      title="请求来源与当前文档不一致"
      description="该待审核请求记录的是较早的来源版本。历史请求会保留，本页不会覆盖它；请由数据管理员人工复核后再处理。"
    />}
    {canEdit && view && matchState !== 'mismatched' && !request && <form className="document-deletion-request-form" onSubmit={submitRequest}>
      <FormControl className="field-control document-deletion-request-reason">
        <Label htmlFor={reasonId}>登记原因（必填）</Label>
        <Input
          id={reasonId}
          value={reason}
          maxLength={DELETION_REQUEST_MAX_REASON_LENGTH}
          required
          disabled={submitState.submitting}
          placeholder="记录权利人或数据管理员提出的删除原因"
          onChange={(event) => {
            setReason(event.target.value)
            if (submitState.error) {
              setSubmitState((current) => ({ ...current, error: '' }))
            }
          }}
        />
      </FormControl>
      {submitState.error && <Callout variant="danger" title="删除请求未登记" description={submitState.error} />}
      <div className="document-deletion-request-actions">
        <span className="document-deletion-request-meta">仅数据与系统管理员可登记；提交时核对当前来源版本。</span>
        <Button
          variant="secondary"
          size="small"
          type="submit"
          disabled={!canSubmit || !reason.trim()}
        >{submitState.submitting ? '登记中…' : '登记待审核删除请求'}</Button>
      </div>
    </form>}
    {submitState.receipt && <div className="document-deletion-request-receipt" role="status">
      <strong>已登记待审核请求</strong>
      <span>请求 ID {submitState.receipt.request_id}</span>
      <span>{submitState.receipt.page_count} 页 · {submitState.receipt.source_block_count} 个结构块 · {submitState.receipt.chunk_count} 个片段</span>
      <span>来源版本 {shortSourceSnapshot(submitState.receipt.source_snapshot_sha256)} · 下游影响未评估</span>
    </div>}
  </section>
}

export default DocumentDeletionRequest
