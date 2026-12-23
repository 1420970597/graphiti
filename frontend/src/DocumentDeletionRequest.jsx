import React, { useEffect, useId, useMemo, useRef, useState } from 'react'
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
export const DELETION_REQUEST_AMBIGUOUS_ERROR =
  '提交结果未知：请求可能已在服务器登记。页面已重新读取当前状态，请以显示结果为准，不要直接重复提交。'

export function canRequestDocumentDeletion(roles = []) {
  const safeRoles = Array.isArray(roles) ? roles : []
  return DELETION_REQUEST_ADMIN_ROLES.some((role) => safeRoles.includes(role))
}

export function normalizeDeletionRequestReason(reason) {
  const normalized = String(reason ?? '').trim()
  if (!normalized) throw new Error('登记删除请求必须填写原因。')
  if (normalized.includes('\u0000')) {
    throw new Error('删除请求原因不能包含 NUL 字符。')
  }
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

function textFingerprint(value) {
  const text = String(value ?? '')
  let hash = 2166136261
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index)
    hash = Math.imul(hash, 16777619)
  }
  return `${text.length}:${(hash >>> 0).toString(16)}`
}

function listLength(value) {
  return Array.isArray(value) ? value.length : 0
}

// Stable, cheap identity of everything the deletion panel displays or
// submits: status, OCR/enrichment state, source blocks and adopted chunks.
// A new object with identical content keeps the same signature, so a refresh
// that returns unchanged content still re-reads the intake view (object
// identity), while submit invalidation stays tied to real content changes.
export function documentSourceSignature(document) {
  if (!document) return ''
  const parts = [
    document.document_id,
    document.status,
    document.ingest_status,
    document.page_count,
    document.parser_version,
    document.chunking_strategy_version,
    document.chunk_min_characters,
    document.chunk_max_characters,
    document.chunk_overlap_characters,
    document.integrity_report ? JSON.stringify(document.integrity_report) : '',
  ]
  for (const page of Array.isArray(document.pages) ? document.pages : []) {
    parts.push(
      page?.page_number,
      page?.ocr_status,
      page?.image_status,
      page?.ocr_confidence ?? '',
      textFingerprint(page?.text),
      textFingerprint(page?.image_description),
      listLength(page?.text_blocks),
      listLength(page?.layout_items),
    )
  }
  for (const block of Array.isArray(document.source_blocks) ? document.source_blocks : []) {
    parts.push(
      block?.block_id,
      block?.sequence,
      block?.block_type,
      textFingerprint(block?.text),
      Array.isArray(block?.section_path) ? block.section_path.join('\u241f') : '',
      block?.locator?.kind,
      block?.locator?.page_start ?? '',
      block?.locator?.page_end ?? '',
      block?.locator?.block_start ?? '',
      block?.locator?.block_end ?? '',
      block?.locator?.char_start ?? '',
      block?.locator?.char_end ?? '',
      block?.locator?.part_path ?? '',
      block?.locator?.part_role ?? '',
    )
  }
  for (const chunk of Array.isArray(document.chunks) ? document.chunks : []) {
    parts.push(
      chunk?.chunk_id,
      chunk?.sequence,
      chunk?.text_sha256,
      chunk?.page_start ?? '',
      chunk?.page_end ?? '',
      listLength(chunk?.source_locators),
    )
  }
  return parts.join('\u241f')
}

function formatRequestTimestamp(value) {
  return formatDisplayDateTime(value)
}

function emptySubmitState() {
  return { submitting: false, error: '', receipt: null, ambiguous: false }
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
  const detailSignature = useMemo(() => documentSourceSignature(document), [document])
  const initialDocumentRef = useRef(document)
  const initialDetailSignatureRef = useRef(detailSignature)
  const providedMatches = Boolean(
    initialView
    && initialView.document_id === targetDocumentId
    && document === initialDocumentRef.current
    && detailSignature === initialDetailSignatureRef.current,
  )
  const canEdit = canManage ?? canRequestDocumentDeletion(roles)
  const reasonId = useId()
  const requestRef = useRef(0)
  const submitRef = useRef(0)
  const submittingRef = useRef(false)
  const mountedRef = useRef(true)
  // The unsettled POST, if any. A same-document detail refresh marks it
  // unowned instead of dropping it: its receipt must never be published, but
  // it still blocks duplicates until it settles and then triggers one read.
  const mutationRef = useRef(null)
  const detailDocumentRef = useRef(document)
  const documentIdRef = useRef(targetDocumentId)
  const [view, setView] = useState(providedMatches ? initialView : null)
  const [reason, setReason] = useState('')
  const [loadState, setLoadState] = useState({
    loading: Boolean(targetDocumentId) && !providedMatches,
    error: '',
  })
  const [submitState, setSubmitState] = useState(emptySubmitState)
  // Set after a 409: the intake GET may already carry a new source digest
  // while the on-screen document summary is still from the old detail. No
  // submission may pair those two until the detail is refreshed.
  const [sourceStale, setSourceStale] = useState(false)
  const [reloadToken, setReloadToken] = useState(0)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestRef.current += 1
      submitRef.current += 1
      mutationRef.current = null
    }
  }, [])

  useEffect(() => {
    const requestId = ++requestRef.current
    if (!targetDocumentId) {
      setView(null)
      setLoadState({ loading: false, error: '' })
      return undefined
    }
    const matchingProvided = reloadToken === 0 && providedMatches
    if (matchingProvided) {
      setView(initialView)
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
  }, [targetDocumentId, document, detailSignature, reloadToken])

  useEffect(() => {
    if (detailDocumentRef.current === document) return
    const previousDocumentId = detailDocumentRef.current?.document_id
    detailDocumentRef.current = document
    // Only a same-document refresh matters here; a document switch is a
    // different draft and is reset by the targetDocumentId effect below.
    if (previousDocumentId !== document?.document_id) return
    // An explicit 刷新详情 clears the stale-summary gate even when the
    // fetched content is identical to what was already on screen.
    setSourceStale(false)
    const mutation = mutationRef.current
    if (mutation && mutation.documentId === document?.document_id) {
      mutation.unowned = true
    }
  }, [document])

  useEffect(() => {
    if (documentIdRef.current === targetDocumentId) return
    documentIdRef.current = targetDocumentId
    submitRef.current += 1
    submittingRef.current = false
    mutationRef.current = null
    setSourceStale(false)
    // A different document is a different draft: clear it.
    setReason((current) => (current ? '' : current))
    setSubmitState((current) => (
      current.submitting || current.error || current.receipt || current.ambiguous
        ? emptySubmitState()
        : current
    ))
  }, [targetDocumentId])

  function settleMutation(
    requestId,
    documentId,
    submittedSnapshot,
    { receipt = null, error = null },
  ) {
    if (!mountedRef.current) return
    const mutation = mutationRef.current
    if (!mutation || mutation.requestId !== requestId) return
    mutationRef.current = null
    if (documentIdRef.current !== documentId) return
    const owned = submitRef.current === requestId && !mutation.unowned
    submittingRef.current = false
    if (!owned) {
      // A refreshed view no longer owns this mutation: never publish its
      // receipt, keep any failure visible, and reconcile from the latest read.
      if (error) {
        const ambiguous = error?.status === undefined || error?.status === null
        setSubmitState({
          ...emptySubmitState(),
          error: ambiguous
            ? DELETION_REQUEST_AMBIGUOUS_ERROR
            : error?.message || '登记删除请求失败。',
          ambiguous,
        })
      } else {
        setSubmitState((current) => ({ ...current, submitting: false }))
      }
      setReloadToken((value) => value + 1)
      return
    }
    if (receipt) {
      setReason('')
      setSubmitState({ ...emptySubmitState(), receipt })
      onRequestCreated?.(receipt)
      if (receipt?.source_snapshot_sha256 === submittedSnapshot) {
        setView((current) => {
          if (!current || current.current_source_snapshot_sha256 !== submittedSnapshot) {
            return current
          }
          return {
            ...current,
            request: {
              request_id: receipt.request_id,
              status: receipt.status,
              requested_at: receipt.requested_at,
              source_matches_current: true,
              downstream_impact: receipt.downstream_impact,
            },
          }
        })
      } else {
        // Never claim a late receipt matches what is on screen.
        setView(null)
        setReloadToken((value) => value + 1)
      }
      return
    }
    if (error?.status === 409) {
      // The preview no longer matches the persisted source or request:
      // clear it and reload the authorized view. Keep the failure visible
      // even when the reload finds another pending request, and do not pair
      // the reloaded digest with the old detail's counts.
      setView(null)
      setSourceStale(true)
      setReloadToken((value) => value + 1)
      setSubmitState({
        ...emptySubmitState(),
        error: error?.message || '登记删除请求失败。',
      })
      return
    }
    if (error?.status === undefined || error?.status === null) {
      // Transport failure: the mutation may already have been recorded, so
      // do not report a definite failure or invite a blind retry.
      setView(null)
      setReloadToken((value) => value + 1)
      setSubmitState({
        ...emptySubmitState(),
        error: DELETION_REQUEST_AMBIGUOUS_ERROR,
        ambiguous: true,
      })
      return
    }
    setSubmitState({
      ...emptySubmitState(),
      error: error?.message || '登记删除请求失败。',
    })
  }

  async function submitRequest(event) {
    event.preventDefault()
    if (!canEdit || !targetDocumentId || !view || sourceStale) return
    if (submittingRef.current) return
    let payload
    try {
      payload = buildDocumentDeletionRequestPayload({
        sourceSnapshotSha256: view.current_source_snapshot_sha256,
        reason,
      })
    } catch (error) {
      setSubmitState({ ...emptySubmitState(), error: error.message })
      return
    }
    const requestId = ++submitRef.current
    const submittedSnapshot = view.current_source_snapshot_sha256
    const submittedDocumentId = targetDocumentId
    submittingRef.current = true
    mutationRef.current = {
      requestId,
      documentId: submittedDocumentId,
      unowned: false,
    }
    setSubmitState({ ...emptySubmitState(), submitting: true })
    try {
      const saver = api?.createDeletionRequest ?? documentsApi.createDeletionRequest
      const result = await saver(targetDocumentId, payload)
      settleMutation(requestId, submittedDocumentId, submittedSnapshot, { receipt: result })
    } catch (error) {
      settleMutation(requestId, submittedDocumentId, submittedSnapshot, { error })
    }
  }

  const request = view?.request ?? null
  const matchState = describeDeletionRequestMatch(request)
  const requestTagState = loadState.loading
    ? 'loading'
    : loadState.error || !view
      ? 'unknown'
      : request
        ? matchState
        : 'none'
  const requestTags = {
    loading: { variant: 'neutral', text: '正在读取' },
    unknown: { variant: 'neutral', text: '状态未知' },
    none: { variant: 'neutral', text: '尚无请求' },
    pending: { variant: 'warning', text: '待审核意向' },
    mismatched: { variant: 'danger', text: '来源不一致' },
  }
  const requestTag = requestTags[requestTagState]
  const canSubmit = Boolean(
    canEdit
    && view?.current_source_snapshot_sha256
    && matchState !== 'mismatched'
    && !sourceStale
    && !loadState.loading
    && !loadState.error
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
        <Tag size="sm" variant={requestTag.variant} text={requestTag.text} />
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
        {sourceStale
          ? '文档详情已过期，请刷新详情后确认'
          : <>
            {intakeCounts.pageCount == null ? '页数未知' : `${intakeCounts.pageCount} 页`}
            {intakeCounts.sourceBlockCount == null ? '' : ` · ${intakeCounts.sourceBlockCount} 个结构块`}
            {intakeCounts.chunkCount == null ? '' : ` · ${intakeCounts.chunkCount} 个片段`}
          </>}
      </span></div>
      <div><strong>下游影响</strong><span>未评估</span></div>
    </div>}
    {sourceStale && <Callout
      variant="warning"
      title="来源版本已更新"
      description="当前来源摘要来自新的读取，但页面上的文档详情还是旧的。请先刷新文档详情，再登记删除请求。"
    />}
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
    {submitState.error && <Callout
      variant="danger"
      title={submitState.ambiguous ? '提交结果未知' : '删除请求未登记'}
      description={submitState.error}
    />}
    {canEdit && view && matchState !== 'mismatched' && !request && <form className="document-deletion-request-form" onSubmit={submitRequest}>
      <FormControl className="field-control document-deletion-request-reason">
        <Label htmlFor={reasonId}>登记原因（必填）</Label>
        <Input
          id={reasonId}
          value={reason}
          required
          disabled={submitState.submitting}
          placeholder="记录权利人或数据管理员提出的删除原因"
          onChange={(event) => {
            setReason(event.target.value)
            if (submitState.error) {
              setSubmitState((current) => ({ ...current, error: '', ambiguous: false }))
            }
          }}
        />
      </FormControl>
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
