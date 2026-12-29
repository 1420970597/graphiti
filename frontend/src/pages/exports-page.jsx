import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Input } from '@openuidev/react-ui/Input'
import { TableCell, TableRow } from '@openuidev/react-ui/Table'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import { Ban, Download, FileText, PackageOpen, RefreshCw, ShieldCheck } from 'lucide-react'
import { formatDisplayDateTime } from '../date-format.js'
import { formatDocumentFileSize } from '../document-formats.js'
import { EXPORT_HISTORY_PAGE_SIZE, pageRangeLabel, previousPageOffset } from '../pagination.js'
import { exportOptionTruncationSummary } from '../export-options.js'
import { formatExportPreviewWarnings, formatExportSampleIssue } from '../user-facing-errors.js'

export default function renderExportsPage(app) {
  const {
    changeExportFilter,
    currentDatasetExportRequest,
    exportOptions,
    exportOptionsState,
    downloadExportRecord,
    exportCorpusIds,
    exportCoverageUnits,
    exportDataset,
    exportFormat,
    exportGraphScopes,
    exportHistory,
    exportHistoryPage,
    exportHistoryState,
    exportInstruction,
    exportPreview,
    exportPreviewState,
    exportRevokeError,
    exportRevokeReason,
    exportRevokeSaving,
    exportRevokeTarget,
    exportSampleIds,
    exportScenarioSnapshotKey,
    exportState,
    exportTaskId,
    exportTrainerOnly,
    identity,
    includeThink,
    navigate,
    openExportRevoke,
    page,
    previewDatasetExport,
    reloadExportHistory,
    reloadSamples,
    revokeExportRecord,
    selectedExportManifest,
    setExportCorpusIds,
    setExportCoverageUnits,
    setExportFormat,
    setExportGraphScopes,
    setExportInstruction,
    setExportRevokeReason,
    setExportRevokeTarget,
    setExportSampleIds,
    setExportScenarioSnapshotKey,
    setExportTaskId,
    setExportTrainerOnly,
    setIncludeThink,
    setSelectedExportManifest,
  } = app
  const {
    DataTable,
    DropdownField,
    EmptyRow,
    Field,
    Modal,
    MultiSelectField,
    PageHeader,
    getWorkspaceCapabilities,
    navigation,
    resolveDatasetExportAvailability,
    selectCurrentExportPreview,
  } = app

  const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
  const canExport = capabilities.exportPreview
  const canDownloadExports = capabilities.exportDownload
  const canRevokeExports = capabilities.exportRevoke
  const request = currentDatasetExportRequest()
  const filterOptions = exportOptions ?? {
    tasks: [], sampleIds: [], scenarioSnapshots: [], coverageUnits: [],
    corpusIds: [], graphScopes: [], approvedTotal: null, anyTruncated: false,
  }
  const approvedTotal = Number.isInteger(filterOptions.approvedTotal)
    ? filterOptions.approvedTotal
    : null
  const currentExportPreview = selectCurrentExportPreview(exportPreview, request)
  const currentMatchingCount = Number.isInteger(currentExportPreview?.matching_approved_sample_count)
    ? currentExportPreview.matching_approved_sample_count
    : null
  const displayedMatchingCount = currentMatchingCount ?? approvedTotal
  const exportOptionWarning = exportOptionTruncationSummary(filterOptions)
  const currentExportAvailability = resolveDatasetExportAvailability(currentExportPreview)
  const exportPreviewWarnings = formatExportPreviewWarnings(
    currentExportPreview?.warnings,
    currentExportPreview?.warning_codes ?? currentExportPreview?.warning_reason_codes,
  )
  const previewSampleIssues = currentExportPreview?.sample_issues
  const exportPreviewSampleIssues = Array.isArray(previewSampleIssues)
    ? previewSampleIssues.map(formatExportSampleIssue)
    : []
  return <>
    <PageHeader eyebrow="数据集" title="数据集导出" action={<><Button variant="tertiary" size="small" iconLeft={<FileText size={15} />} onClick={() => navigate('help')}>格式说明</Button><Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={reloadSamples}>刷新样本</Button></>} />
    <section className="panel">
      <div className="panel-heading"><div><h2>导出筛选</h2><p>服务端仅导出已批准且通过来源证据校验的样本</p></div>{!currentExportPreview && !exportOptionsState.loading && !exportOptionsState.error && <Tag size="sm" variant={approvedTotal ? 'success' : 'neutral'} text={`${approvedTotal ?? 0} 条已批准（服务端统计）`} />}</div>
      {exportOptionsState.error && <Callout variant="danger" title="导出筛选选项读取失败" description={exportOptionsState.error} />}
      {exportOptionWarning && <Callout variant="warning" title="筛选选项已截断" description={exportOptionWarning} />}
      {!canExport && <Callout variant="info" title="只读导出历史" description="当前账号仅可查看导出记录，不能运行预检或下载数据集。" />}
      {canExport && <form className="form-grid" onSubmit={exportDataset}>
        <div className="form-two-col">
          <DropdownField label="数据格式" value={exportFormat} onValueChange={(value) => changeExportFilter(setExportFormat, value)} options={[{ value: 'alpaca', label: 'Alpaca SFT（JSONL）' }, { value: 'sharegpt', label: 'ShareGPT SFT（JSONL）' }, { value: 'grpo', label: 'GRPO（Parquet）' }, { value: 'dpo', label: 'DPO（JSONL）' }, { value: 'llamafactory_sft', label: 'LLaMA-Factory SFT（ZIP）' }, { value: 'llamafactory_dpo', label: 'LLaMA-Factory DPO（ZIP）' }]} />
          <DropdownField label="任务范围" value={exportTaskId || '__all__'} onValueChange={(value) => changeExportFilter(setExportTaskId, value === '__all__' ? '' : value)} options={[{ value: '__all__', label: '全部任务' }, ...filterOptions.tasks.map((taskId) => ({ value: taskId, label: taskId }))]} />
        </div>
        <div className="form-two-col">
          <DropdownField label="场景 / 快照版本" value={exportScenarioSnapshotKey || '__all__'} onValueChange={(value) => changeExportFilter(setExportScenarioSnapshotKey, value === '__all__' ? '' : value)} options={[{ value: '__all__', label: '全部场景快照' }, ...filterOptions.scenarioSnapshots]} />
          <MultiSelectField label="覆盖单元" values={exportCoverageUnits} onValuesChange={(values) => changeExportFilter(setExportCoverageUnits, values)} options={filterOptions.coverageUnits} />
        </div>
        <div className="form-two-col">
          <MultiSelectField label="样本 ID（可选定范围）" values={exportSampleIds} onValuesChange={(values) => changeExportFilter(setExportSampleIds, values)} options={filterOptions.sampleIds} />
          <MultiSelectField label="语料库" values={exportCorpusIds} onValuesChange={(values) => changeExportFilter(setExportCorpusIds, values)} options={filterOptions.corpusIds} />
        </div>
        <div className="form-two-col">
          <MultiSelectField label="图谱范围" values={exportGraphScopes} onValuesChange={(values) => changeExportFilter(setExportGraphScopes, values)} options={filterOptions.graphScopes ?? []} />
          <div className="checkbox-field">
            <span className="field-label">think 导出策略</span>
            <label className="checkbox-row"><input type="checkbox" checked={includeThink} onChange={(event) => changeExportFilter(setIncludeThink, event.target.checked)} />{includeThink ? '在支持的格式中包含 think 字段（取消勾选将跳过 think 步骤）' : '跳过 think 步骤：不导出 think 字段（仅影响支持的格式）'}</label>
          </div>
        </div>
        {['alpaca', 'llamafactory_sft'].includes(exportFormat) && <div className="form-two-col">
          <Field label="Alpaca instruction（可选）">
            <Input value={exportInstruction} onChange={(event) => changeExportFilter(setExportInstruction, event.target.value)} maxLength={5000} placeholder="留空则不注入 instruction；填写后覆盖每条记录的 instruction" />
          </Field>
          <div className="checkbox-field">
            <span className="field-label">instruction 策略</span>
            <p className="secondary-text">默认使用样本自身的 instruction，空值保持为空，不按语言注入默认文本。此处的值会覆盖本次导出所有记录的 instruction，并写入导出 manifest。</p>
          </div>
        </div>}
        {exportFormat === 'grpo' && <Callout variant="info" title="Parquet 依赖" description="服务端需安装 Parquet 可选依赖。" />}
        {['dpo', 'llamafactory_dpo'].includes(exportFormat) && <Callout variant="info" title="偏好对要求" description="导出样本需包含有效的人类偏好对。" />}
        {['llamafactory_sft', 'llamafactory_dpo'].includes(exportFormat) && <Callout variant="info" title="LLaMA-Factory ZIP 包" description="ZIP 包含 data.jsonl（每行一条 JSON 记录）与 dataset_info.json（官方列映射）；SFT 的 instruction 映射为 prompt（官方默认模板中的 user 内容，SFT 没有 system 列），DPO 的 instruction 映射为 system。metadata_json 仅用于追溯，不映射到训练字段；只包含当前筛选的已批准样本。" />}
        {['llamafactory_sft', 'llamafactory_dpo'].includes(exportFormat) && <div className="checkbox-field">
          <span className="field-label">下载内容</span>
          <label className="checkbox-row"><input type="checkbox" aria-label="仅训练列副本" checked={exportTrainerOnly} onChange={(event) => changeExportFilter(setExportTrainerOnly, event.target.checked)} />仅训练列副本（去除 metadata_json；规范包仍保留在导出历史）</label>
          <p className="secondary-text">默认下载含 metadata_json 的规范包。副本只移除该非训练列，不脱敏训练文本，也不是权威归档；manifest 记录副本与规范包的来源哈希。</p>
        </div>}
        <div className="export-summary"><strong>{displayedMatchingCount ?? '—'}</strong><span>{currentExportPreview ? `条样本匹配预检。${currentExportPreview.eligible_sample_count} 条通过，${currentExportPreview.invalid_sample_count} 条未通过，schema ${currentExportPreview.schema_version}。${Number.isInteger(currentExportPreview.estimated_artifact_bytes) ? `预计产物 ${formatDocumentFileSize(currentExportPreview.estimated_artifact_bytes)}${currentExportPreview.artifact_estimate_exceeds_limit ? (currentExportPreview.artifact_estimate_kind === 'container_approximation' ? '（估算可能超限，实际产物以导出时重新测量为准）' : '（已达上限）') : ''}，产物上限 ${formatDocumentFileSize(currentExportPreview.artifact_byte_limit)}，样本上限 ${currentExportPreview.sample_limit} 条。` : ''}` : exportOptionsState.loading ? '正在读取服务端筛选聚合…' : exportOptionsState.error ? '筛选聚合暂不可用；仍可运行服务端预检获取当前筛选结果。' : '条已批准样本（服务端聚合总计）。运行预检后显示当前筛选的精确计数、校验结果与体积估算。'}</span></div>
        {exportPreviewState.error && <Callout variant="danger" title="导出预检失败" description={exportPreviewState.error} />}
        {exportPreviewState.cancelled && <Callout variant="info" title="预检已取消" description="已中止本次导出预检，可重新运行预检。" />}
        {exportPreviewWarnings.map((warning, index) => <Callout key={`${index}-${warning}`} variant="warning" title="预检提醒" description={warning} />)}
        {exportPreviewSampleIssues.length > 0 && <section className="export-preview-issues"><div className="panel-heading"><div><h3>样本校验结果</h3><p>{currentExportPreview.sample_issues_truncated ? '仅显示前 100 条有问题的样本。' : '显示需要关注的样本。'}</p></div></div>{exportPreviewSampleIssues.map((issue, issueIndex) => <article key={issue.sample_id || issueIndex}><strong>{issue.sample_id}</strong>{issue.errors.map((error, errorIndex) => <p className="error-note" key={`error-${errorIndex}`}>{error}</p>)}{issue.warnings.map((warning, warningIndex) => <p className="secondary-text" key={`warning-${warningIndex}`}>{warning}</p>)}</article>)}</section>}
        {exportOptionsState.loading && <div className="loading-state">正在读取服务端筛选聚合…</div>}
        {exportState.error && <Callout variant="danger" title="导出失败" description={exportState.error} />}
        {exportState.cancelled && <Callout variant="info" title="导出已取消等待" description="已中止等待导出；服务端可能仍会生成导出，请刷新导出历史确认。" />}
        {exportState.fileName && <Callout variant="success" title="文件已下载" description={exportState.artifactKind === 'trainer-only-projection'
          ? `${exportState.fileName} · 仅训练列副本 · 投影 schema ${exportState.projectionSchemaVersion || '服务端未返回版本号'} · 规范包 ${exportState.schemaVersion || '版本未知'} 已保留在导出历史${exportState.exportId ? `（导出 ID ${exportState.exportId}）` : ''}`
          : `${exportState.fileName} · schema ${exportState.schemaVersion || '服务端未返回版本号'}`} />}
        {currentExportPreview && !currentExportAvailability.canDownload && <Callout variant="warning" title={currentExportAvailability.title} description={currentExportAvailability.description} />}
        <div className="form-submit-row"><span>服务端将在下载前再次验证来源和 schema。</span><div className="review-button-row"><Button variant="secondary" type="button" iconLeft={<ShieldCheck size={15} />} disabled={exportPreviewState.loading || exportOptionsState.loading} onClick={previewDatasetExport}>{exportPreviewState.loading ? '预检中…' : '运行预检'}</Button>{exportPreviewState.loading && <Button variant="secondary" type="button" onClick={cancelDatasetExportPreview}>取消预检</Button>}<Button variant="primary" type="submit" disabled={exportState.loading || exportPreviewState.loading || exportOptionsState.loading || !currentExportAvailability.canDownload} iconLeft={<PackageOpen size={15} />}>{exportState.loading ? '正在导出…' : '确认并下载'}</Button>{exportState.loading && <Button variant="secondary" type="button" onClick={cancelDatasetExport}>取消导出</Button>}</div></div>
      </form>}
    </section>
    <section className="panel page-panel">
      <div className="panel-heading"><div><h2>导出历史</h2><p>已保存的清单及可用下载</p></div><Button variant="secondary" size="small" iconLeft={<RefreshCw size={14} />} onClick={() => reloadExportHistory()} disabled={exportHistoryState.loading}>刷新</Button></div>
      {exportHistoryState.error && <Callout variant="danger" title="导出记录操作失败" description={exportHistoryState.error} />}
      {exportHistoryState.refreshError && <Callout variant="danger" title="导出历史刷新失败" description={exportHistoryState.refreshError} />}
      <DataTable headers={['导出 ID', '格式 / Schema', '样本', '创建时间', '有效期', '文件 SHA-256', '操作']}>
        {exportHistoryState.loading && exportHistory.length === 0 && <EmptyRow colSpan={7}>正在读取导出清单…</EmptyRow>}
        {!exportHistoryState.loading && !exportHistoryState.error && !exportHistoryState.refreshError && exportHistory.length === 0 && <EmptyRow colSpan={7}>当前授权范围内没有导出记录。</EmptyRow>}
        {exportHistory.map((manifest) => {
          const expired = new Date(manifest.expires_at).getTime() <= Date.now()
          const revoked = Boolean(manifest.revoked_at)
          const available = !expired && !revoked
          const busy = exportHistoryState.actionId === manifest.export_id
          return <TableRow key={manifest.export_id}>
            <TableCell><strong>{manifest.export_id}</strong><div className="secondary-text">{manifest.actor}</div></TableCell>
            <TableCell>{manifest.format}<div className="secondary-text">{manifest.schema_version}</div>{manifest.validation?.trainer_only_projection && <div className="secondary-text">规范包（曾派生仅训练列副本）</div>}</TableCell>
            <TableCell>{manifest.sample_count}</TableCell>
            <TableCell>{formatDisplayDateTime(manifest.created_at)}</TableCell>
            <TableCell><Tag size="sm" variant={available ? 'success' : 'neutral'} text={revoked ? '已撤销' : expired ? '已过期' : formatDisplayDateTime(manifest.expires_at)} /></TableCell>
            <TableCell><span className="export-file-hash">{manifest.file_sha256}</span></TableCell>
            <TableCell><div className="export-history-actions">
              <IconButton icon={<FileText size={14} />} aria-label="查看导出清单" title="查看导出清单" variant="tertiary" onClick={() => setSelectedExportManifest(manifest)} />
              {canDownloadExports && <IconButton icon={<Download size={14} />} aria-label="下载此导出" title={available ? '下载此导出' : '此导出已过期或撤销'} variant="tertiary" disabled={!available || busy} onClick={() => downloadExportRecord(manifest)} />}
              {canRevokeExports && available && <IconButton icon={<Ban size={14} />} aria-label="撤销此导出" title="撤销此导出" variant="tertiary" disabled={busy} onClick={() => openExportRevoke(manifest)} />}
            </div></TableCell>
          </TableRow>
        })}
      </DataTable>
      <div className="table-footer">
        <span>{pageRangeLabel({ offset: exportHistoryPage.offset, itemCount: exportHistory.length })}{exportHistoryPage.hasMore ? ' · 还有更早的导出记录' : ''}</span>
        <div className="page-navigation">
          <Button variant="secondary" size="small" disabled={exportHistoryPage.offset === 0 || exportHistoryState.loading} onClick={() => reloadExportHistory({ offset: previousPageOffset({ offset: exportHistoryPage.offset, pageSize: EXPORT_HISTORY_PAGE_SIZE }) })}>上一页</Button>
          <Button variant="secondary" size="small" disabled={!exportHistoryPage.hasMore || exportHistoryState.loading} onClick={() => reloadExportHistory({ offset: exportHistoryPage.offset + EXPORT_HISTORY_PAGE_SIZE })}>下一页</Button>
        </div>
        <span>范围按当前身份权限过滤</span>
      </div>
    </section>
    {selectedExportManifest && <Modal title="导出清单" description={`${selectedExportManifest.format} · ${selectedExportManifest.sample_count} 条样本`} onClose={() => setSelectedExportManifest(null)} className="export-manifest-modal">
      <pre className="export-manifest-json">{JSON.stringify(selectedExportManifest, null, 2)}</pre>
    </Modal>}
    {exportRevokeTarget && <Modal title="撤销导出下载" description="撤销后后续下载会被拒绝，原始清单仍保留在审计记录中。" onClose={() => setExportRevokeTarget(null)} closeDisabled={exportRevokeSaving}>
      <form className="form-grid" onSubmit={revokeExportRecord}>
        <Field label="撤销原因"><TextArea value={exportRevokeReason} onChange={(event) => setExportRevokeReason(event.target.value)} rows={3} minLength={1} maxLength={500} required /></Field>
        {exportRevokeError && <Callout variant="danger" title="撤销失败" description={exportRevokeError} />}
        <div className="modal-actions"><Button variant="secondary" type="button" onClick={() => setExportRevokeTarget(null)} disabled={exportRevokeSaving}>取消</Button><Button variant="secondary" type="submit" iconLeft={<Ban size={14} />} disabled={!exportRevokeReason.trim() || exportRevokeSaving}>{exportRevokeSaving ? '正在撤销…' : '确认撤销'}</Button></div>
      </form>
    </Modal>}
  </>
}
