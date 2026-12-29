import React, { useEffect, useId, useRef, useState } from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { FormControl } from '@openuidev/react-ui/FormControl'
import { Input } from '@openuidev/react-ui/Input'
import { Label } from '@openuidev/react-ui/Label'
import { Tag } from '@openuidev/react-ui/Tag'
import { documentsApi } from './api.js'
import { formatDisplayDateTime } from './date-format.js'
import { formatUserFacingError } from './user-facing-errors.js'

export const EXPORT_POLICY_ADMIN_ROLES = ['data_admin', 'system_admin']
export const EXPORT_POLICY_MAX_REASON_LENGTH = 2_000
export const EXPORT_REVOCATION_WARNING =
  '禁用后将立即撤销引用该文档的既有导出并清空其内容；重新启用不会恢复已撤销的导出。'

export function canManageDocumentExportPolicy(roles = []) {
  const safeRoles = Array.isArray(roles) ? roles : []
  return EXPORT_POLICY_ADMIN_ROLES.some((role) => safeRoles.includes(role))
}

export function buildDocumentExportPolicyUpdate({ exportEnabled, reason }) {
  if (typeof exportEnabled !== 'boolean') {
    throw new Error('导出策略状态必须为布尔值。')
  }
  const normalizedReason = String(reason ?? '').trim()
  if (!normalizedReason) {
    throw new Error('修改文档导出策略必须填写原因。')
  }
  if (normalizedReason.length > EXPORT_POLICY_MAX_REASON_LENGTH) {
    throw new Error(`修改原因不能超过 ${EXPORT_POLICY_MAX_REASON_LENGTH} 个字符。`)
  }
  return {
    export_enabled: exportEnabled,
    reason: normalizedReason,
  }
}

export function needsExportRevocationWarning(policy, exportEnabled) {
  return Boolean(policy?.export_enabled) && exportEnabled === false
}

function formatPolicyTimestamp(value) {
  return formatDisplayDateTime(value)
}

export function DocumentExportPolicy({
  documentId,
  document,
  initialPolicy = null,
  policy: suppliedPolicy = null,
  canManage,
  canEdit,
  editable,
  roles,
  api = documentsApi,
  onPolicyChange,
  onSaved,
}) {
  const targetDocumentId = documentId ?? document?.document_id ?? ''
  const providedPolicy = initialPolicy ?? suppliedPolicy
  const providedMatches = Boolean(
    providedPolicy && providedPolicy.document_id === targetDocumentId,
  )
  const canEditPolicy = canManage ?? canEdit ?? editable ?? canManageDocumentExportPolicy(roles)
  const reasonId = useId()
  const requestRef = useRef(0)
  const saveRequestRef = useRef(0)
  const savingRef = useRef(false)
  const mountedRef = useRef(true)
  const [policy, setPolicy] = useState(providedMatches ? providedPolicy : null)
  const [draftEnabled, setDraftEnabled] = useState(
    providedMatches ? Boolean(providedPolicy.export_enabled) : true,
  )
  const [reason, setReason] = useState('')
  const [loadState, setLoadState] = useState({
    loading: Boolean(targetDocumentId) && !providedMatches,
    error: '',
  })
  const [saveState, setSaveState] = useState({ saving: false, error: '' })
  const [reloadToken, setReloadToken] = useState(0)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      requestRef.current += 1
      saveRequestRef.current += 1
      savingRef.current = false
    }
  }, [])

  useEffect(() => {
    const requestId = ++requestRef.current
    saveRequestRef.current += 1
    savingRef.current = false
    setSaveState({ saving: false, error: '' })
    setReason('')
    if (!targetDocumentId) {
      setPolicy(null)
      setLoadState({ loading: false, error: '' })
      return undefined
    }
    const matchingProvided = providedPolicy?.document_id === targetDocumentId
      ? providedPolicy
      : null
    if (matchingProvided && reloadToken === 0) {
      setPolicy(matchingProvided)
      setDraftEnabled(Boolean(matchingProvided.export_enabled))
      setLoadState({ loading: false, error: '' })
      return undefined
    }
    let active = true
    setPolicy(null)
    setDraftEnabled(true)
    setLoadState({ loading: true, error: '' })
    const loader = api?.getExportPolicy ?? documentsApi.getExportPolicy
    Promise.resolve()
      .then(() => loader(targetDocumentId))
      .then((result) => {
        if (!active || requestRef.current !== requestId) return
        setPolicy(result)
        setDraftEnabled(Boolean(result.export_enabled))
        setLoadState({ loading: false, error: '' })
      })
      .catch((error) => {
        if (!active || requestRef.current !== requestId) return
        setPolicy(null)
        setLoadState({
          loading: false,
          error: formatUserFacingError(error, {
            fallback: '读取导出策略失败，请稍后重试；如持续失败，请联系管理员。',
          }),
        })
      })
    return () => {
      active = false
      requestRef.current += 1
    }
  }, [targetDocumentId, reloadToken])

  async function submitPolicy(event) {
    event.preventDefault()
    if (!canEditPolicy || !targetDocumentId || !policy || saveState.saving || savingRef.current) return
    let payload
    try {
      payload = buildDocumentExportPolicyUpdate({
        exportEnabled: draftEnabled,
        reason,
      })
    } catch (error) {
      setSaveState({ saving: false, error: formatUserFacingError(error) })
      return
    }
    if (
      needsExportRevocationWarning(policy, draftEnabled)
      && typeof window !== 'undefined'
      && typeof window.confirm === 'function'
    ) {
      const documentLabel = document?.title || document?.file_name || targetDocumentId
      const confirmed = window.confirm(
        `${EXPORT_REVOCATION_WARNING}\n\n确认禁用「${documentLabel}」的来源导出？`,
      )
      if (!confirmed) return
    }
    const requestId = ++saveRequestRef.current
    savingRef.current = true
    setSaveState({ saving: true, error: '' })
    try {
      const saver = api?.updateExportPolicy ?? documentsApi.updateExportPolicy
      const result = await saver(targetDocumentId, payload)
      if (!mountedRef.current || saveRequestRef.current !== requestId) return
      setPolicy(result)
      setDraftEnabled(Boolean(result.export_enabled))
      setReason('')
      setSaveState({ saving: false, error: '' })
      ;(onPolicyChange ?? onSaved)?.(result)
    } catch (error) {
      if (!mountedRef.current || saveRequestRef.current !== requestId) return
      setSaveState({
        saving: false,
        error: formatUserFacingError(error, {
          fallback: '保存导出策略失败，请稍后重试；如持续失败，请联系管理员。',
        }),
      })
    } finally {
      if (mountedRef.current && saveRequestRef.current === requestId) {
        savingRef.current = false
      }
    }
  }

  const currentEnabled = policy ? Boolean(policy.export_enabled) : null
  const warningText = currentEnabled === false && draftEnabled
    ? '重新启用只允许新的导出，之前已撤销的导出不会恢复。'
    : EXPORT_REVOCATION_WARNING
  const showRevocationHint = Boolean(
    canEditPolicy
    && policy
    && (currentEnabled || (currentEnabled === false && draftEnabled)),
  )

  return <section className="document-export-policy" aria-label="文档导出策略">
    <div className="document-export-policy-heading">
      <div className="document-export-policy-title">
        <h3>导出策略</h3>
        {policy && <Tag
          size="sm"
          variant={policy.export_enabled ? 'success' : 'danger'}
          text={policy.export_enabled ? '允许导出' : '禁止导出'}
        />}
        {policy && !canEditPolicy && <Tag size="sm" variant="neutral" text="只读" />}
      </div>
      {policy && <span className="document-export-policy-meta">
        {policy.updated_by ? `更新人 ${policy.updated_by}` : ''}
        {policy.updated_at ? `${policy.updated_by ? ' · ' : ''}${formatPolicyTimestamp(policy.updated_at)}` : ''}
      </span>}
    </div>
    {!targetDocumentId && <p className="secondary-text">缺少文档标识。</p>}
    {loadState.loading && <div className="loading-state">正在读取导出策略…</div>}
    {loadState.error && <div className="detail-error-row">
      <Callout variant="danger" title="导出策略不可用" description={loadState.error} />
      <Button variant="secondary" size="small" type="button" onClick={() => setReloadToken((value) => value + 1)}>重试读取</Button>
    </div>}
    {policy && <div className="document-export-policy-summary">
      <span>原因：{policy.reason}</span>
      <span>文档：{document?.title || document?.file_name || targetDocumentId}</span>
    </div>}
    {policy && canEditPolicy && <form className="document-export-policy-form" onSubmit={submitPolicy}>
      <div className="document-export-policy-row">
        <label className="checkbox-row document-export-policy-toggle">
          <input
            type="checkbox"
            checked={draftEnabled}
            disabled={saveState.saving}
            onChange={(event) => setDraftEnabled(event.target.checked)}
          />
          允许引用该文档的来源进入数据集导出
        </label>
        <FormControl className="field-control document-export-policy-reason">
          <Label htmlFor={reasonId}>修改原因（必填）</Label>
          <Input
            id={reasonId}
            value={reason}
            maxLength={EXPORT_POLICY_MAX_REASON_LENGTH}
            required
            disabled={saveState.saving}
            placeholder="记录禁用、恢复或策略调整原因"
            onChange={(event) => {
              setReason(event.target.value)
              if (saveState.error) setSaveState((current) => ({ ...current, error: '' }))
            }}
          />
        </FormControl>
      </div>
      {showRevocationHint && <p className="document-export-policy-hint" role="note">{warningText}</p>}
      {saveState.error && <Callout variant="danger" title="导出策略未保存" description={saveState.error} />}
      <div className="document-export-policy-actions">
        <span className="document-export-policy-meta">仅数据与系统管理员可修改</span>
        <Button
          variant="secondary"
          size="small"
          type="submit"
          disabled={saveState.saving || !reason.trim()}
        >{saveState.saving ? '保存中…' : '保存导出策略'}</Button>
      </div>
    </form>}
  </section>
}

export default DocumentExportPolicy
