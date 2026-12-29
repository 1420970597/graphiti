import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { Input } from '@openuidev/react-ui/Input'
import { TableCell, TableRow } from '@openuidev/react-ui/Table'
import { TextArea } from '@openuidev/react-ui/TextArea'
import { Check, Plus, RefreshCw, Search, X } from 'lucide-react'
import { normalizeRoleList } from '../api-data.js'
import { formatDisplayDateTime } from '../date-format.js'
import { SCENARIO_SEARCH_MAX_LENGTH, nativeMaxLength } from '../input-limits.js'
import { DEFAULT_PAGE_SIZE, pageRangeLabel, previousPageOffset } from '../pagination.js'
import { scenarioDiffVersionOptions } from '../scenario-diff-state.js'
import { canInstantiateScenario } from '../scenario-instance-state.js'
import { ScenarioInstanceChangeList, ScenarioInstanceFields } from '../ScenarioInstanceFields.jsx'
import { ScenarioRowActions, scenarioDeactivateConfirmation } from '../ScenarioRowActions.jsx'

export default function renderScenariosPage(app) {
  const {
    closeScenarioInstantiation,
    confirmDeactivateScenario,
    decideScenarioReview,
    graphScope,
    handleScenarioNameChange,
    handleScenarioNameInvalid,
    identity,
    loadScenarioDiff,
    loadScenarios,
    openScenarioForm,
    openScenarioReview,
    page,
    publishScenario,
    reloadScenarios,
    requestDeactivateScenario,
    requestInstantiateScenario,
    saveScenario,
    scenarioAction,
    scenarioDeactivateReturnFocus,
    scenarioDeactivateTarget,
    scenarioDialog,
    scenarioDiff,
    scenarioError,
    scenarioInstantiateTarget,
    scenarioInstantiationScopes,
    scenarioNameError,
    scenarioNameInput,
    scenarioPage,
    scenarioReviewDialog,
    scenarioReviewError,
    scenarioReviewNote,
    scenarioReviewSaving,
    scenarioSaving,
    scenarioSearch,
    scenarioState,
    scenarios,
    setScenarioDeactivateTarget,
    setScenarioDialog,
    setScenarioDiff,
    setScenarioReviewDialog,
    setScenarioReviewNote,
    submitScenarioForReview,
    submitScenarioInstantiation,
    updateScenarioInstantiationField,
    updateScenarioSearch,
  } = app
  const {
    DataTable,
    DropdownField,
    EmptyRow,
    Field,
    Modal,
    PageHeader,
    ScenarioDraftForm,
    StatusTag,
    navigation,
  } = app


  const roles = normalizeRoleList(identity?.roles)
  const canManageScenarios = roles.some((role) => ['data_admin', 'system_admin'].includes(role))
  const canReviewScenarios = roles.some((role) => ['reviewer', 'system_admin'].includes(role))
  const canInstantiateScenarios = canInstantiateScenario(roles)
  const scenarioDeactivatePending = Boolean(
    scenarioDeactivateTarget
    && scenarioAction === `${scenarioDeactivateTarget.templateId}:${scenarioDeactivateTarget.version}:deactivate`,
  )
  const scenarioDeactivateDetails = scenarioDeactivateTarget
    ? scenarioDeactivateConfirmation({
      template_id: scenarioDeactivateTarget.templateId,
      name: scenarioDeactivateTarget.name,
      version: scenarioDeactivateTarget.version,
    })
    : null
  const scenarioDiffVersions = scenarioDiff
    ? scenarioDiffVersionOptions({
      fromVersion: scenarioDiff.fromVersion,
      toVersion: scenarioDiff.toVersion,
    })
    : null
  const scenarioDiffChanges = Array.isArray(scenarioDiff?.changes)
    ? scenarioDiff.changes.filter((change) => change && typeof change === 'object' && !Array.isArray(change))
    : []
  return (
    <>
      <PageHeader eyebrow="场景配置" title="场景库" action={canManageScenarios && <Button variant="primary" iconLeft={<Plus size={16} />} onClick={() => openScenarioForm()}>新建场景</Button>} />
      <section className="panel page-panel">
        <div className="toolbar">
          <div className="search-control"><Search size={16} /><Input aria-label="搜索场景模板" placeholder="搜索场景名称或说明" value={scenarioSearch} onChange={(event) => updateScenarioSearch(event.target.value)} maxLength={nativeMaxLength(SCENARIO_SEARCH_MAX_LENGTH)} /></div>
          <Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={reloadScenarios}>刷新</Button>
        </div>
        {scenarioState.error && <Callout variant="danger" title="读取场景失败" description={scenarioState.error} />}
        <DataTable headers={['场景模板', '版本', '态势 / 兵力字段', '最近更新', '状态', '操作']}>
          {scenarioState.loading && <EmptyRow colSpan={6}>正在读取场景模板…</EmptyRow>}
          {!scenarioState.loading && !scenarioState.error && scenarios.map((scenario) => {
            const configCount = Object.keys(scenario.initial_situation ?? {}).length + (scenario.forces ?? []).length
            return <TableRow key={`${scenario.template_id}-${scenario.version}`}>
              <TableCell><strong>{scenario.name}</strong><div className="secondary-text">{scenario.description || '未填写说明'}</div></TableCell>
              <TableCell>v{scenario.version}</TableCell>
              <TableCell>{configCount} 项</TableCell>
              <TableCell><time dateTime={scenario.updated_at}>{formatDisplayDateTime(scenario.updated_at)}</time></TableCell>
              <TableCell><StatusTag status={scenario.status} />{scenario.review_note && <div className="secondary-text">审核意见：{scenario.review_note}</div>}</TableCell>
              <TableCell className="row-actions">
                <ScenarioRowActions
                  scenario={scenario}
                  canManageScenarios={canManageScenarios}
                  canReviewScenarios={canReviewScenarios}
                  canInstantiateScenarios={canInstantiateScenarios}
                  scenarioAction={scenarioAction}
                  scenarioReviewSaving={scenarioReviewSaving}
                  scenarioDiffLoading={Boolean(scenarioDiff?.loading)}
                  onReview={openScenarioReview}
                  onSubmitForReview={submitScenarioForReview}
                  onPublish={publishScenario}
                  onClone={openScenarioForm}
                  onDeactivate={requestDeactivateScenario}
                  onViewDiff={loadScenarioDiff}
                  onInstantiate={requestInstantiateScenario}
                />
              </TableCell>
            </TableRow>
          })}
          {!scenarioState.loading && !scenarioState.error && scenarios.length === 0 && <EmptyRow colSpan={6}>尚无场景模板。新建模板后可以继续建立版本并发布。</EmptyRow>}
        </DataTable>
        <div className="table-footer">
          <span>{scenarioState.error ? '结果未能读取' : pageRangeLabel({ offset: scenarioPage.offset, itemCount: scenarios.length, total: scenarioPage.total })}</span>
          <div className="page-navigation">
            <Button variant="secondary" size="small" disabled={scenarioPage.offset === 0 || scenarioState.loading} onClick={() => loadScenarios({ offset: previousPageOffset({ offset: scenarioPage.offset, pageSize: DEFAULT_PAGE_SIZE }) })}>上一页</Button>
            <Button variant="secondary" size="small" disabled={!scenarioPage.hasMore || scenarioState.loading} onClick={() => loadScenarios({ offset: scenarioPage.offset + DEFAULT_PAGE_SIZE })}>下一页</Button>
          </div>
          <span>任务引用已发布版本及固定快照</span>
        </div>
      </section>
      {scenarioDialog && <Modal title={scenarioDialog.title} description="保存会创建一个新场景版本，不会修改已使用的快照。" onClose={() => setScenarioDialog(null)} closeDisabled={scenarioSaving}>
        <ScenarioDraftForm
          dialog={scenarioDialog}
          saving={scenarioSaving}
          error={scenarioError}
          nameError={scenarioNameError}
          nameInputRef={scenarioNameInput}
          onNameChange={handleScenarioNameChange}
          onNameInvalid={handleScenarioNameInvalid}
          onSubmit={saveScenario}
          onCancel={() => setScenarioDialog(null)}
        />
      </Modal>}
      {scenarioReviewDialog && <Modal
        title={`审核「${scenarioReviewDialog.name}」v${scenarioReviewDialog.version}`}
        description="审核通过后，数据管理员还需单独发布此版本。拒绝时必须记录审核理由。"
        onClose={() => setScenarioReviewDialog(null)}
        closeDisabled={scenarioReviewSaving}
      >
        <div className="form-grid">
          <Field label="审核意见（拒绝时必填）"><TextArea value={scenarioReviewNote} onChange={(event) => setScenarioReviewNote(event.target.value)} rows={4} maxLength={2000} placeholder="记录需要修订的场景字段或拒绝原因" /></Field>
          {scenarioReviewError && <Callout variant="danger" title="审核未完成" description={scenarioReviewError} />}
          <div className="modal-actions">
            <Button variant="secondary" type="button" onClick={() => setScenarioReviewDialog(null)} disabled={scenarioReviewSaving}>取消</Button>
            <Button variant="tertiary" type="button" onClick={() => decideScenarioReview(false)} disabled={scenarioReviewSaving || !scenarioReviewNote.trim()} iconLeft={<X size={15} />}>{scenarioReviewSaving ? '正在保存…' : '退回修改'}</Button>
            <Button variant="primary" type="button" onClick={() => decideScenarioReview(true)} disabled={scenarioReviewSaving} iconLeft={<Check size={15} />}>{scenarioReviewSaving ? '正在保存…' : '审核通过'}</Button>
          </div>
        </div>
      </Modal>}
      {scenarioDeactivateTarget && <Modal
        title={scenarioDeactivateDetails.title}
        description="停用前请核对目标场景与版本；停用操作不会修改已有快照和任务，但新任务将不能再使用该版本。"
        onClose={() => setScenarioDeactivateTarget(null)}
        closeDisabled={scenarioDeactivatePending}
        onCloseAutoFocus={(event) => {
          const trigger = scenarioDeactivateReturnFocus.current
          scenarioDeactivateReturnFocus.current = null
          if (trigger?.isConnected) {
            event.preventDefault()
            trigger.focus()
          }
        }}
      >
        <div className="form-grid">
          <div className="detail-block">
            <h3>停用目标</h3>
            <p><strong>{scenarioDeactivateDetails.target}</strong></p>
            {scenarioDeactivateDetails.templateLabel && <p className="muted-copy">{scenarioDeactivateDetails.templateLabel}</p>}
          </div>
          <Callout variant="danger" title="停用影响" description={scenarioDeactivateDetails.impact} />
          {scenarioDeactivateTarget.error && <Callout variant="danger" title="停用未完成" description={scenarioDeactivateTarget.error} />}
          <div className="modal-actions">
            <Button variant="secondary" type="button" disabled={scenarioDeactivatePending} onClick={() => setScenarioDeactivateTarget(null)}>取消</Button>
            <Button variant="primary" buttonType="destructive" type="button" disabled={scenarioDeactivatePending} onClick={() => confirmDeactivateScenario()}>{scenarioDeactivatePending ? '停用中…' : '确认停用'}</Button>
          </div>
        </div>
      </Modal>}
      {scenarioInstantiateTarget && <Modal
        title={`实例化「${scenarioInstantiateTarget.name || '未命名场景'}」v${scenarioInstantiateTarget.version}`}
        description="基于已发布的不可变版本创建场景快照；实例参数与允许覆盖字段合并后会重新执行结构、引用和跨字段校验。"
        onClose={closeScenarioInstantiation}
        closeDisabled={scenarioInstantiateTarget.saving}
        className="export-manifest-modal"
      >
        <form className="form-grid" onSubmit={submitScenarioInstantiation}>
          <Field label="图谱范围 ID">
            <Input
              name="graph_scope"
              required
              maxLength={200}
              value={scenarioInstantiateTarget.graphScope}
              onChange={(event) => updateScenarioInstantiationField('graphScope', event.target.value)}
              disabled={scenarioInstantiateTarget.saving}
              placeholder="必须与已入图文档的 graph scope 一致"
            />
          </Field>
          {scenarioInstantiationScopes !== null && <p className="secondary-text">当前账号授权范围：{scenarioInstantiationScopes.join('、') || '未分配范围'}。超出范围会被服务端拒绝。</p>}
          <ScenarioInstanceFields
            template={scenarioInstantiateTarget.template}
            draft={scenarioInstantiateTarget.draft}
            onFieldChange={(field, value) => updateScenarioInstantiationField(field, value)}
            disabled={scenarioInstantiateTarget.saving}
          />
          {scenarioInstantiateTarget.error && <Callout variant="danger" title="实例化未完成" description={scenarioInstantiateTarget.error} />}
          {scenarioInstantiateTarget.result ? <div className="detail-block">
            <h3>服务端已创建场景快照</h3>
            <p><strong>{scenarioInstantiateTarget.result.summary}</strong></p>
            <p className="muted-copy">场景 {scenarioInstantiateTarget.result.scenarioId} · 图谱范围 {scenarioInstantiateTarget.result.graphScope || '未返回'}</p>
            <ScenarioInstanceChangeList changes={scenarioInstantiateTarget.result.changes} emptyText="实例与模板字段一致，无覆盖差异。" />
          </div> : <p className="secondary-text">提交前不会写入任何快照；结果以服务端返回的固定模板版本和差异为准。</p>}
          <div className="modal-actions">
            <Button variant="secondary" type="button" onClick={closeScenarioInstantiation} disabled={scenarioInstantiateTarget.saving}>关闭</Button>
            <Button variant="primary" type="submit" disabled={scenarioInstantiateTarget.saving}>{scenarioInstantiateTarget.saving ? '正在创建快照…' : '创建场景快照'}</Button>
          </div>
        </form>
      </Modal>}
      {scenarioDiff && <Modal
        title={`版本差异 · ${scenarioDiff.name}`}
        description={`对比 v${scenarioDiff.fromVersion} 与 v${scenarioDiff.toVersion}`}
        onClose={() => setScenarioDiff(null)}
        className="export-manifest-modal"
      >
        <div className="form-grid">
          {scenarioDiffVersions?.status === 'unavailable' && <Callout variant="warning" title="版本选项不可用" description={scenarioDiffVersions.message} />}
          {scenarioDiffVersions && scenarioDiffVersions.status !== 'unavailable' && <DropdownField
            label="基准版本"
            value={String(scenarioDiffVersions.fromVersion)}
            onValueChange={(value) => loadScenarioDiff(
              scenarioDiff.templateId,
              scenarioDiff.name,
              Number(value),
              scenarioDiffVersions.toVersion,
            )}
            options={scenarioDiffVersions.options}
          />}
          {scenarioDiffVersions?.truncated && <Callout variant="info" title="版本选项已截断" description={scenarioDiffVersions.message} />}
          {scenarioDiff.loading && <div className="loading-state">正在读取版本差异…</div>}
          {scenarioDiff.error && <Callout variant="danger" title="版本差异读取失败" description={scenarioDiff.error} />}
          {!scenarioDiff.loading && !scenarioDiff.error && !scenarioDiffChanges.length && <div className="empty-state">这两个版本没有字段差异。</div>}
          {!scenarioDiff.loading && !scenarioDiff.error && scenarioDiffChanges.map((change) => <div className="detail-block" key={change.path}>
            <h3>{change.path || '根对象'}</h3>
            <div className="form-two-col">
              <div><div className="muted-copy">v{scenarioDiff.fromVersion}</div><pre>{change.before_present ? JSON.stringify(change.before, null, 2) : '（未设置）'}</pre></div>
              <div><div className="muted-copy">v{scenarioDiff.toVersion}</div><pre>{change.after_present ? JSON.stringify(change.after, null, 2) : '（未设置）'}</pre></div>
            </div>
          </div>)}
        </div>
      </Modal>}
    </>
  )
}
