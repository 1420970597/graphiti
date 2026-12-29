import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { TableCell, TableRow } from '@openuidev/react-ui/Table'
import { Plus, RefreshCw } from 'lucide-react'
import { normalizeRoleList } from './api-data.js'
import { formatDisplayDateTime } from './date-format.js'
import { generationTemplateKindLabel, generationTemplateKey } from './generation-template-state.js'

export function GenerationTemplateLibrary({
  DataTable,
  EmptyRow,
  StatusTag,
  action,
  identity,
  items,
  onDisable,
  onEnable,
  onOpenCreate,
  onOpenReview,
  onOpenVersion,
  onPublish,
  onRefresh,
  onSubmitForReview,
  registryState,
}) {
  const roles = normalizeRoleList(identity?.roles)
  const canManage = roles.some((role) => ['data_admin', 'system_admin'].includes(role))
  const canReview = roles.some((role) => ['reviewer', 'system_admin'].includes(role))
  const pendingAction = (template, name) => action === `${generationTemplateKey(template)}:${name}`
  return (
    <section className="panel page-panel">
      <div className="panel-heading">
        <div>
          <h2>版本化生成模板</h2>
          <p>Think 步骤与公文答案模板分别版本化；新版本需审核后发布启用。任务和样本会固定所选版本及其内容快照。</p>
        </div>
        <div className="button-row">
          <Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={onRefresh}>刷新模板</Button>
          {canManage && <Button variant="primary" size="small" iconLeft={<Plus size={15} />} onClick={onOpenCreate}>新建模板</Button>}
        </div>
      </div>
      {registryState.error && <Callout variant="danger" title="读取生成模板失败" description={registryState.error} />}
      <DataTable headers={['模板', '类型', '版本', '状态', '审核信息', '最近更新', '操作']}>
        {registryState.loading && <EmptyRow colSpan={7}>正在读取生成模板…</EmptyRow>}
        {!registryState.loading && !registryState.error && items.map((template) => {
          const key = generationTemplateKey(template)
          const actionPending = action?.startsWith(`${key}:`)
          return (
            <TableRow key={key}>
              <TableCell>
                <strong>{template.name}</strong>
                <div className="secondary-text">{template.description || '未填写说明'}</div>
                <div className="secondary-text template-content-preview">
                  {template.content.length > 160 ? `${template.content.slice(0, 160)}…` : template.content}
                </div>
              </TableCell>
              <TableCell>{generationTemplateKindLabel(template.template_kind)}</TableCell>
              <TableCell>v{template.version}</TableCell>
              <TableCell>
                <StatusTag status={template.status} />
                <div className="secondary-text">{template.enabled ? '已启用' : '未启用'}</div>
              </TableCell>
              <TableCell>
                <div>指定审核者：{template.reviewer || '未指定'}</div>
                <div>实际审核：{template.reviewed_by || '尚未审核'}</div>
                {template.review_note && <div className="secondary-text">审核意见：{template.review_note}</div>}
              </TableCell>
              <TableCell><time dateTime={template.updated_at}>{formatDisplayDateTime(template.updated_at)}</time></TableCell>
              <TableCell className="row-actions">
                {canManage && (
                  <Button
                    variant="tertiary"
                    size="small"
                    disabled={actionPending}
                    onClick={() => onOpenVersion(template)}
                  >
                    新版本
                  </Button>
                )}
                {canManage && ['draft', 'rejected'].includes(template.status) && (
                  <Button
                    variant="secondary"
                    size="small"
                    disabled={actionPending}
                    onClick={() => onSubmitForReview(template)}
                  >
                    {pendingAction(template, 'submit') ? '提交中…' : '提交审核'}
                  </Button>
                )}
                {canReview && template.status === 'in_review' && (
                  <Button
                    variant="secondary"
                    size="small"
                    disabled={actionPending}
                    onClick={() => onOpenReview(template)}
                  >
                    审核
                  </Button>
                )}
                {canManage && template.status === 'approved' && (
                  <Button
                    variant="primary"
                    size="small"
                    disabled={actionPending}
                    onClick={() => onPublish(template)}
                  >
                    {pendingAction(template, 'publish') ? '发布中…' : '发布启用'}
                  </Button>
                )}
                {canManage && template.status === 'published' && (
                  <Button
                    variant="tertiary"
                    size="small"
                    disabled={actionPending}
                    onClick={() => onDisable(template)}
                  >
                    {pendingAction(template, 'disable') ? '停用中…' : '停用'}
                  </Button>
                )}
                {canManage && template.status === 'inactive' && (
                  <Button
                    variant="secondary"
                    size="small"
                    disabled={actionPending}
                    onClick={() => onEnable(template)}
                  >
                    {pendingAction(template, 'enable') ? '启用中…' : '启用'}
                  </Button>
                )}
              </TableCell>
            </TableRow>
          )
        })}
        {!registryState.loading && !registryState.error && items.length === 0 && (
          <EmptyRow colSpan={7}>当前没有可见的生成模板。{canManage ? '新建模板并提交审核后即可发布启用。' : '请等待管理员发布可用模板。'}</EmptyRow>
        )}
      </DataTable>
    </section>
  )
}
