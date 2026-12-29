import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Input } from '@openuidev/react-ui/Input'
import { TableCell, TableRow } from '@openuidev/react-ui/Table'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@openuidev/react-ui/Tabs'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import { Check, Eye, FileText, RefreshCw, Sparkles, X } from 'lucide-react'
import { GenerationTemplateLibrary } from '../GenerationTemplateLibrary.jsx'
import { resolveGenerationDiagnostic } from '../generation-diagnostics.js'
import { generationTemplateKey as generationTemplateKeyOf } from '../generation-template-state.js'
import { describeGenerationAttemptCount, describeGenerationCandidateQuestionCount, describeGenerationCoverageSummary, describeGenerationCoverageTableEmpty, describeGenerationFailureReason, describeGenerationGoalUnitCoverage, describeGenerationInstantiation, describeGenerationIterationPolicy, describeGenerationMetric, describeGenerationStopReason, describeGenerationStoredSampleCount, describeGenerationUncoveredGoals, generationThinkTemplateControlProps } from '../generation-results-state.js'
import { GenerationFailureDiagnostics } from '../GenerationFailureDiagnostics.jsx'
import { isActiveJob } from '../job-session-state.js'
import { COVERAGE_GOALS_MAX_BYTES, COVERAGE_GOALS_TEXTAREA_MAX_LENGTH, COVERAGE_GOAL_MAX_ENTRIES, COVERAGE_GOAL_MAX_LENGTH, GRAPH_SCOPE_MAX_LENGTH, nativeMaxLength } from '../input-limits.js'
import { DEFAULT_PAGE_SIZE, pageRangeLabel, previousPageOffset } from '../pagination.js'
import { syncScenarioInstanceFormState, updateScenarioInstanceFormDraft } from '../scenario-instance-state.js'
import { ScenarioInstanceChangeList, ScenarioInstanceFields } from '../ScenarioInstanceFields.jsx'

export default function renderGenerationPage(app) {
  const {
    cancelJob,
    closeGenerationTaskDetails,
    closeGenerationTemplateDialog,
    createGenerationTask,
    decideGenerationTemplateReview,
    generationAnswerTemplateKey,
    generationClarification,
    generationCoverageIteration,
    generationError,
    generationFailure,
    generationIncludeThink,
    generationInstantiationState,
    generationMultiTurn,
    generationResult,
    generationSaving,
    generationSnapshotState,
    generationTab,
    generationTaskDetail,
    generationTaskPage,
    generationTaskState,
    generationTasks,
    generationTemplateAction,
    generationTemplateDialog,
    generationTemplateError,
    generationTemplateForm,
    generationTemplateKey,
    generationTemplateNotice,
    generationTemplateRegistryState,
    generationTemplateReviewNote,
    generationTemplateSaving,
    generationThinkTemplateKey,
    generationTemplates,
    graphScope,
    identity,
    jobs,
    loadGenerationSnapshot,
    loadGenerationTaskPage,
    loadMoreGenerationTaskSamples,
    mutateGenerationTemplate,
    navigate,
    openGenerationTaskDetails,
    openGenerationTemplateCreate,
    openGenerationTemplateReview,
    openGenerationTemplateVersion,
    page,
    publishedGenerationTemplates,
    publishedTemplates,
    refreshGenerationTasks,
    reloadGenerationTemplates,
    samples,
    saveGenerationTemplate,
    scenarioInstanceFormState,
    selectedGenerationAnswerTemplate,
    selectedGenerationTemplate,
    selectedGenerationTemplateKey,
    selectedGenerationThinkTemplate,
    setGenerationAnswerTemplateKey,
    setGenerationClarification,
    setGenerationCoverageIteration,
    setGenerationIncludeThink,
    setGenerationMultiTurn,
    setGenerationTab,
    setGenerationTemplateKey,
    setGenerationTemplateReviewNote,
    setGenerationThinkTemplateKey,
    setScenarioInstanceFormState,
    templateState,
    updateGenerationTemplateForm,
  } = app
  const {
    DataTable,
    DropdownField,
    EmptyRow,
    Field,
    GenerationCoverageInventories,
    GenerationUncoveredUnits,
    JobProgress,
    Modal,
    PageHeader,
    StatusTag,
    generationSnapshotPanelState,
    generationTemplatePanelState,
    getWorkspaceCapabilities,
  } = app

  const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
  const templatePanelState = generationTemplatePanelState(templateState, publishedTemplates)
  const thinkTemplateOptions = [
    { value: 'custom', label: '自定义模板（使用下方文本）' },
    ...publishedGenerationTemplates
      .filter((item) => item.template_kind === 'think')
      .map((item) => ({
        value: generationTemplateKeyOf(item),
        label: `${item.name} · v${item.version}${item.reviewed_by ? ` · 审核 ${item.reviewed_by}` : ''}`,
      })),
  ]
  const answerTemplateOptions = [
    { value: 'custom', label: '自定义模板（使用下方文本）' },
    ...publishedGenerationTemplates
      .filter((item) => item.template_kind === 'answer')
      .map((item) => ({
        value: generationTemplateKeyOf(item),
        label: `${item.name} · v${item.version}${item.reviewed_by ? ` · 审核 ${item.reviewed_by}` : ''}`,
      })),
  ]
  const thinkTemplateControlProps = generationThinkTemplateControlProps(generationIncludeThink)
  const thinkCustomRequired = thinkTemplateControlProps.required && !selectedGenerationThinkTemplate
  const answerCustomRequired = !selectedGenerationAnswerTemplate
  const snapshotPanelState = generationResult
    ? generationSnapshotPanelState(generationResult, generationSnapshotState)
    : 'idle'
  const generationFailureReason = generationResult
    ? describeGenerationFailureReason(generationResult)
    : ''
  const activeGenerationJobs = jobs.filter((job) => job.job_type === 'dataset_generation' && isActiveJob(job))
  return <>
    <PageHeader eyebrow="训练样本" title="数据生成" action={<><Button variant="tertiary" size="small" iconLeft={<FileText size={15} />} onClick={() => navigate('help')}>格式说明</Button><Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={refreshGenerationTasks}>刷新任务</Button></>} />
    {activeGenerationJobs.map((job) => <section className="panel" key={job.job_id}>
      <div className="panel-heading"><div><h2>生成任务正在处理</h2><p>任务 {job.task_id} · 图谱范围 {job.graphScope || '受服务端任务记录约束'}</p></div></div>
      <JobProgress job={job} onCancel={cancelJob} canCancel={capabilities.documentWrites} />
    </section>)}
    <Tabs value={generationTab} onValueChange={setGenerationTab} className="workflow-tabs">
      <TabsList variant="title" aria-label="数据生成工作区">
        <TabsTrigger value="configure" text="任务配置" />
        <TabsTrigger value="results" text={<>最近结果 {generationResult && <span className="tab-count">1</span>}</>} />
        <TabsTrigger value="tasks" text={<>任务历史 <span className="tab-count">{generationTaskPage.total ?? generationTasks.length}</span></>} />
        <TabsTrigger value="templates" text={<>生成模板 <span className="tab-count">{generationTemplateRegistryState.total ?? generationTemplates.length}</span></>} />
      </TabsList>
      <TabsContent value="configure" forceMount>
        <section className="panel">
          <div className="panel-heading"><div><h2>创建生成任务</h2></div><Tag size="sm" variant="neutral" text="服务端模型配置" /></div>
          {!capabilities.documentWrites && <Callout variant="info" title="只读任务视图" description="当前账号仅可查看生成结果与任务历史，不能创建生成任务。" />}
          {capabilities.documentWrites && templatePanelState === 'loading' && <div className="loading-state">正在读取已发布的场景版本…</div>}
          {capabilities.documentWrites && templatePanelState === 'error' && <div className="detail-error-row"><Callout variant="danger" title="场景模板读取失败" description={templateState.error} /><Button variant="secondary" size="small" onClick={reloadGenerationTemplates}>重试读取模板</Button></div>}
          {capabilities.documentWrites && templatePanelState === 'empty' && <div className="empty-state">当前没有可用的已发布场景版本。请先在场景库配置并发布一个版本。</div>}
          {capabilities.documentWrites && templatePanelState === 'ready' && templateState.truncated && <Callout variant="warning" title="已发布场景版本已截断" description={`服务端仅返回前 ${publishedTemplates.length} 个已发布场景版本，共 ${templateState.total} 个。请前往场景库确认或整理模板后重试。`} />}
          {capabilities.documentWrites && templatePanelState === 'ready' && <form className="form-grid" onSubmit={createGenerationTask}>
            <div className="form-two-col">
              <DropdownField label="已发布场景版本" value={generationTemplateKey} onValueChange={setGenerationTemplateKey} required options={publishedTemplates.map((item) => ({ value: `${item.template_id}:${item.version}`, label: `${item.name} · v${item.version}` }))} />
              <Field label="图谱范围 ID"><Input name="graph_scope" required maxLength={nativeMaxLength(GRAPH_SCOPE_MAX_LENGTH)} defaultValue="public-books" placeholder="必须与已入图文档的 graph scope 一致" /></Field>
            </div>
            <ScenarioInstanceFields
              template={selectedGenerationTemplate}
              draft={syncScenarioInstanceFormState(scenarioInstanceFormState, selectedGenerationTemplateKey).draft}
              onFieldChange={(field, value) => setScenarioInstanceFormState((current) => updateScenarioInstanceFormDraft(
                syncScenarioInstanceFormState(current, selectedGenerationTemplateKey),
                field,
                value,
              ))}
            />
            <div className="form-two-col">
              <Field label="问题数量（1–50）"><Input name="question_count" type="number" min="1" max="50" defaultValue="5" required /></Field>
              <Field label="数据集 instruction"><Input name="instruction" maxLength={5000} placeholder="可留空；导出时默认保留空 instruction，可在导出页覆盖" /></Field>
            </div>
            <Field label="图谱覆盖目标，每行一项" hint={`最多 ${COVERAGE_GOAL_MAX_ENTRIES} 项，每项最多 ${COVERAGE_GOAL_MAX_LENGTH} 字符，合计最多 ${COVERAGE_GOALS_MAX_BYTES} 字节（UTF-8）。`}><TextArea name="coverage_goals" rows={3} required maxLength={COVERAGE_GOALS_TEXTAREA_MAX_LENGTH} defaultValue="覆盖场景涉及的关键实体及其关系\n覆盖跨来源书籍中可关联的实体关系" /></Field>
            {generationTemplateRegistryState.loading && <div className="loading-state">正在读取已发布生成模板…</div>}
            {generationTemplateRegistryState.error && <Callout variant="warning" title="生成模板库读取失败" description={`${generationTemplateRegistryState.error} 可继续使用自定义模板。`} />}
            <div className="form-two-col">
              <DropdownField label="已发布 think 步骤模板（可选）" value={generationThinkTemplateKey} onValueChange={setGenerationThinkTemplateKey} disabled={!generationIncludeThink} options={thinkTemplateOptions} />
              <DropdownField label="已发布公文答案模板（可选）" value={generationAnswerTemplateKey} onValueChange={setGenerationAnswerTemplateKey} options={answerTemplateOptions} />
            </div>
            {(selectedGenerationThinkTemplate || selectedGenerationAnswerTemplate) && <p className="provenance-line">
              {selectedGenerationThinkTemplate && `think 模板 ${selectedGenerationThinkTemplate.name} v${selectedGenerationThinkTemplate.version} · 审核者 ${selectedGenerationThinkTemplate.reviewed_by || selectedGenerationThinkTemplate.reviewer || '未记录'}`}
              {selectedGenerationThinkTemplate && selectedGenerationAnswerTemplate && ' · '}
              {selectedGenerationAnswerTemplate && `答案模板 ${selectedGenerationAnswerTemplate.name} v${selectedGenerationAnswerTemplate.version} · 审核者 ${selectedGenerationAnswerTemplate.reviewed_by || selectedGenerationAnswerTemplate.reviewer || '未记录'}`}
              。任务入队时会固定所选精确版本快照。
            </p>}
            <div className="form-two-col">
              <Field label="思维过程模板版本"><Input name="think_template_version" required={thinkCustomRequired} disabled={!generationIncludeThink || Boolean(selectedGenerationThinkTemplate)} maxLength={100} defaultValue="think.v1" /></Field>
              <Field label="答案模板版本"><Input name="answer_template_version" required={answerCustomRequired} disabled={Boolean(selectedGenerationAnswerTemplate)} maxLength={100} defaultValue="answer.v1" /></Field>
            </div>
            <details className="advanced-fields"><summary>编辑自定义生成模板</summary><div className="form-grid">
              <Field label="思维过程模板"><TextArea name="think_template" rows={4} required={thinkCustomRequired} disabled={!generationIncludeThink || Boolean(selectedGenerationThinkTemplate)} maxLength={10000} defaultValue="按模板步骤检索给定图谱证据，逐步说明证据与问题之间的关系。只引用已提供的证据，不补充外部事实。" /></Field>
              <Field label="答案模板"><TextArea name="answer_template" rows={4} required={answerCustomRequired} disabled={Boolean(selectedGenerationAnswerTemplate)} maxLength={10000} defaultValue="仅依据给定证据和所选场景，按规范公文结构形成训练回答。区分证据事实、推断与限制，不补造事实，不生成针对现实对象的可执行行动指令。" /></Field>
            </div></details>
            <label className="checkbox-row"><input name="include_think" type="checkbox" checked={generationIncludeThink} onChange={(event) => setGenerationIncludeThink(event.target.checked)} />在本批生成样本中保留模板生成的 think 字段</label>
            {!generationIncludeThink && <p className="secondary-text">已关闭 think 生成：思维过程模板与版本已禁用，请求不会提交这两个字段。</p>}
            <label className="checkbox-row"><input name="multi_turn_enabled" type="checkbox" checked={generationMultiTurn} onChange={(event) => setGenerationMultiTurn(event.target.checked)} />生成多轮对话样本（默认不追加用户输入）</label>
            {generationMultiTurn && <div className="form-grid">
              <Field label="默认 assistant 回合数（1–8）" hint="未提供显式多轮步骤 JSON 时按此数量生成 assistant 回合。"><Input name="multi_turn_assistant_turns" type="number" min="1" max="8" step="1" defaultValue="2" required /></Field>
              <label className="checkbox-row"><input name="clarification_enabled" type="checkbox" checked={generationClarification} onChange={(event) => setGenerationClarification(event.target.checked)} />启用澄清/需求确认 user 回合（独立开关，默认关闭）</label>
              {generationClarification && <div className="form-grid">
                <Field label="澄清触发规则 JSON（可选）" hint="仅在显式配置且确定性触发条件命中时插入澄清/确认 user 回合；每条规则须声明触发类型、判定条件、待澄清字段和响应来源（user_provided 或 synthetic_user_simulator 需 source_ref；scenario_field 仅声明 scenario_field_path，不使用 source_ref，回合来源引用会绑定冻结场景证据）。未提供来源时不会虚构实际用户响应。"><TextArea name="clarification_triggers" rows={5} maxLength={100000} placeholder='例如 [{"trigger_id":"clarify-scope","kind":"missing_requirement","reason":"缺少作用范围","pending_fields":["scope"],"predicate":"scenario_field_missing_or_blank","field_path":"/initial_situation/scope","response":{"kind":"user_provided","source_ref":"operator:1","content":"东区"}}]' /></Field>
              </div>}
              <div className="form-two-col">
                <Field label="隐式决策链路 ID（可选）"><Input name="decision_chain_id" maxLength={200} placeholder="可留空；填写时须同时填写版本" /></Field>
                <Field label="决策链路版本（可选）"><Input name="decision_chain_version" type="number" min="1" step="1" placeholder="正整数" /></Field>
              </div>
              <Field label="链路—场景组合 ID（可选）"><Input name="scenario_chain_pair_id" maxLength={300} placeholder="可留空；用于保留样本与隐式组合的关联" /></Field>
              <details className="advanced-fields"><summary>配置多轮步骤与模拟工具 JSON</summary><div className="form-grid">
                <Field label="多轮步骤 JSON（可选）" hint="留空使用默认 assistant 回合；提供时按有序步骤执行 system、assistant、tool_call，每步保存目的/上下文/证据要求/继续与终止条件。"><TextArea name="multi_turn_steps" rows={5} maxLength={100000} placeholder='例如 [{"step_id":"s1","kind":"assistant","purpose":"整理证据"}]' /></Field>
                <Field label="模拟工具声明 JSON（可选）" hint="仅生成和校验训练对话，不执行外部业务系统；工具必须声明 name、schema_version、parameters_schema、response_schema、simulated_response 与 response_source。"><TextArea name="multi_turn_tools" rows={5} maxLength={100000} placeholder='例如 [{"name":"lookup","schema_version":"lookup.v1","parameters_schema":{"type":"object","properties":{}},"response_schema":{"type":"object"},"simulated_response":{},"response_source":{"kind":"controlled_simulation","source_ref":"fixture-1"}}]' /></Field>
              </div></details>
              <p className="secondary-text">工具调用/响应与 system 交互均由显式配置驱动；工具结果来自声明的受控模拟、用户提供或已批准只读快照并标明来源，系统不会执行外部业务工具。启用澄清/需求确认开关后，仅按显式规则与响应来源生成带标记的 user 回合，不虚构实际用户响应。</p>
            </div>}
            <label className="checkbox-row"><input name="coverage_iteration_enabled" type="checkbox" checked={generationCoverageIteration} onChange={(event) => setGenerationCoverageIteration(event.target.checked)} />启用有界覆盖缺口迭代（默认关闭，保持单轮生成）</label>
            {generationCoverageIteration && <div className="form-grid">
              <div className="form-two-col">
                <Field label="每目标最多生成轮次（1–4）"><Input name="coverage_max_rounds" type="number" min="1" max="4" step="1" defaultValue="2" required /></Field>
                <Field label="覆盖阈值（%，0–100）"><Input name="coverage_threshold_percent" type="number" min="0" max="100" step="0.01" defaultValue="100" required /></Field>
              </div>
              <Field label="候选尝试上限（可选，1–200）"><Input name="coverage_max_attempts" type="number" min="1" max="200" step="1" placeholder="留空则使用问题数量 × 轮次得到的显式上限" /></Field>
              <p className="secondary-text">阈值按配置目标的已验证候选关系单元中被已入库样本答案证据覆盖的比例计算，按万分位精度比较。覆盖仍只限配置目标检索结果，不代表全图覆盖，也不等于人工审核验收。</p>
            </div>}
            {generationFailure && <GenerationFailureDiagnostics diagnostic={generationFailure} />}
            {generationError && <Callout variant="danger" title="生成未完成" description={generationError} />}
            <div className="form-submit-row"><Button variant="primary" type="submit" disabled={generationSaving || templateState.loading} iconLeft={<Sparkles size={15} />}>{generationSaving ? '正在提交任务…' : '确认并排队'}</Button></div>
          </form>}
        </section>
      </TabsContent>
      <TabsContent value="results" forceMount>
      {generationResult ? <section className="panel">
      <div className="panel-heading"><div><h2>最近生成结果</h2><p>任务 {generationResult.task_id}</p></div><StatusTag status={generationResult.status} /></div>
      <div className="metric-grid compact-metrics"><div className="metric"><span>有效候选数</span><strong>{describeGenerationCandidateQuestionCount(generationResult)}</strong><small>覆盖目标生成问题合计</small></div><div className="metric"><span>问题生成调用</span><strong>{describeGenerationMetric(generationResult.question_generation_call_count)}</strong><small>有界轮次内的模型调用</small></div><div className="metric"><span>候选尝试</span><strong>{describeGenerationAttemptCount(generationResult)}</strong><small>实际 / 显式上限</small></div><div className="metric"><span>二次检索证据</span><strong>{describeGenerationMetric(generationResult.retrieved_evidence_count)}</strong><small>问题二次检索，不含目标初检</small></div><div className="metric"><span>近重复过滤</span><strong>{describeGenerationMetric(generationResult.duplicate_question_count)}</strong><small>跨覆盖目标与轮次</small></div><div className="metric"><span>无证据问题</span><strong>{describeGenerationMetric(generationResult.unsupported_question_count)}</strong><small>未进入样本</small></div><div className="metric"><span>已入库样本</span><strong>{describeGenerationStoredSampleCount(generationResult)}</strong><small>实际持久化</small></div><div className="metric"><span>场景快照</span><strong>{snapshotPanelState === 'ready' ? `v${generationResult.snapshot.snapshot_version}` : snapshotPanelState === 'loading' ? '读取中' : snapshotPanelState === 'error' ? '读取失败' : '未返回'}</strong><small>{snapshotPanelState === 'ready' ? generationResult.snapshot.scenario_id : snapshotPanelState === 'error' ? '可重试读取' : generationResult.task_id}</small></div></div>
      {snapshotPanelState === 'error' && <div className="detail-error-row"><Callout variant="danger" title="场景快照读取失败" description={generationSnapshotState.error || '服务端未返回场景快照'} /><Button variant="secondary" size="small" onClick={() => loadGenerationSnapshot(generationResult)}>重试读取快照</Button></div>}
      {snapshotPanelState === 'idle' && <p className="secondary-text">任务未返回场景快照，无法展示固定的模板版本。</p>}
      {snapshotPanelState === 'ready' && <details className="generation-coverage-details">
        <summary>实例差异 · {describeGenerationInstantiation(generationResult, generationInstantiationState)}</summary>
        {generationResult.snapshot?.has_instantiation === true && generationInstantiationState.error && <Callout variant="warning" title="实例差异不可用" description={generationInstantiationState.error} />}
        {generationResult.snapshot?.has_instantiation === true && generationResult.instantiation && <ScenarioInstanceChangeList changes={generationResult.instantiation.diff ?? []} emptyText="该快照与模板字段一致，无实例覆盖差异。" />}
        {generationResult.snapshot?.has_instantiation === true && !generationInstantiationState.loading && !generationInstantiationState.error && !generationResult.instantiation && <p className="secondary-text">尚未读取到已保存的实例差异。</p>}
        {generationResult.snapshot?.has_instantiation !== true && <p className="secondary-text">历史快照未记录实例差异。</p>}
      </details>}
      {generationFailureReason && <p className="provenance-line">未生成样本原因：{generationFailureReason}</p>}
      {generationResult?.status === 'failed' && <GenerationFailureDiagnostics diagnostic={resolveGenerationDiagnostic({ result: generationResult })} taskId={generationResult.task_id} />}
      <details className="generation-coverage-details">
        <summary>覆盖详情 · {describeGenerationCoverageSummary(generationResult)}</summary>
        <Callout variant="warning" title="覆盖说明" description={generationResult.coverage_note || '覆盖范围说明不可用。请勿据此宣称图谱内容已穷尽。'} />
        <div className="provenance-line">停止原因：{describeGenerationStopReason(generationResult.stop_reason)} · 未覆盖配置目标：{describeGenerationUncoveredGoals(generationResult)}</div>
        <div className="provenance-line">覆盖迭代策略：{describeGenerationIterationPolicy(generationResult)} · 问题生成调用 {describeGenerationMetric(generationResult.question_generation_call_count)} 次 · 候选尝试 {describeGenerationAttemptCount(generationResult)}</div>
        <div className="provenance-line">关系覆盖仅统计本次目标检索返回的关系；单元覆盖只来自已入库样本的答案证据，不代表人工已接受。</div>
        {Array.isArray(generationResult.uncovered_coverage_unit_ids) && !!generationResult.uncovered_coverage_unit_ids.length && <GenerationUncoveredUnits result={generationResult} />}
        <GenerationCoverageInventories result={generationResult} />
        <DataTable headers={['覆盖目标', '命中', '检索证据', '生成问题', '近重复', '无证据', '入库样本', '单元覆盖', '轮次', '状态']}>
          {(Array.isArray(generationResult.coverage) ? generationResult.coverage : []).map((item) => <TableRow key={item.goal}>
            <TableCell><strong>{item.goal}</strong></TableCell>
            <TableCell>{item.matched ? '是' : '否'}</TableCell>
            <TableCell>{describeGenerationMetric(item.evidence_count)}</TableCell>
            <TableCell>{describeGenerationMetric(item.generated_question_count)}</TableCell>
            <TableCell>{describeGenerationMetric(item.duplicate_question_count)}</TableCell>
            <TableCell>{describeGenerationMetric(item.unsupported_question_count)}</TableCell>
            <TableCell>{describeGenerationMetric(item.supported_sample_count)}</TableCell>
            <TableCell>{describeGenerationGoalUnitCoverage(item)}</TableCell>
            <TableCell>{describeGenerationMetric(item.generation_rounds)}</TableCell>
            <TableCell>{item.status === 'covered' ? '有证据并生成' : item.status === 'no_evidence' ? '无检索证据' : item.status === 'no_questions' ? '未生成问题' : '没有可用样本'}</TableCell>
          </TableRow>)}
          {!generationResult.coverage?.length && <EmptyRow colSpan={10}>{describeGenerationCoverageTableEmpty(generationResult)}</EmptyRow>}
        </DataTable>
        {generationResult.snapshot && <div className="provenance-line">场景模板 {generationResult.snapshot.template_id} v{generationResult.snapshot.template_version} · 图谱范围 {generationResult.graphScope}</div>}
      </details>
    </section> : <div className="empty-state">生成任务完成后，覆盖报告和来源信息会显示在这里。</div>}
      </TabsContent>
      <TabsContent value="tasks" forceMount>
        <section className="panel page-panel">
          <div className="panel-heading"><div><h2>生成任务</h2></div></div>
          {generationTaskState.error && <Callout variant="danger" title="任务状态读取失败" description={generationTaskState.error} />}
          <DataTable headers={['任务 ID', '类型', '图谱范围', '场景快照', '样本数', '进度', '状态', '详情']}>
            {generationTaskState.loading && <EmptyRow colSpan={8}>正在读取任务状态…</EmptyRow>}
            {!generationTaskState.loading && generationTasks.map((task) => <TableRow key={task.task_id}><TableCell>{task.task_id}</TableCell><TableCell>{task.task_type}</TableCell><TableCell>{task.graph_scope}</TableCell><TableCell>{task.scenario_id} · v{task.scenario_snapshot_version}</TableCell><TableCell>{task.sampleCount}</TableCell><TableCell>{task.progress}%</TableCell><TableCell><StatusTag status={task.status} />{task.error && <GenerationFailureDiagnostics compact diagnostic={resolveGenerationDiagnostic({ task })} taskId={task.task_id} />}</TableCell><TableCell><IconButton icon={<Eye size={15} />} aria-label={`查看任务 ${task.task_id} 详情`} title="查看任务详情" variant="tertiary" onClick={() => openGenerationTaskDetails(task.task_id)} /></TableCell></TableRow>)}
            {!generationTaskState.loading && !generationTaskState.error && !generationTasks.length && <EmptyRow colSpan={8}>当前授权范围内没有生成任务。</EmptyRow>}
          </DataTable>
          <div className="table-footer">
            <span>{pageRangeLabel({ offset: generationTaskPage.offset, itemCount: generationTasks.length, total: generationTaskPage.total })}{generationTaskPage.hasMore ? ' · 还有更早的任务' : ''}</span>
            <div className="page-navigation">
              <Button variant="secondary" size="small" disabled={generationTaskPage.offset === 0 || generationTaskState.loading} onClick={() => loadGenerationTaskPage(previousPageOffset({ offset: generationTaskPage.offset, pageSize: DEFAULT_PAGE_SIZE }))}>上一页</Button>
              <Button variant="secondary" size="small" disabled={!generationTaskPage.hasMore || generationTaskState.loading} onClick={() => loadGenerationTaskPage(generationTaskPage.nextOffset ?? generationTaskPage.offset + DEFAULT_PAGE_SIZE)}>下一页</Button>
            </div>
            <span>样本数按任务聚合统计</span>
          </div>
        </section>
      </TabsContent>
      <TabsContent value="templates" forceMount>
        {!generationTemplateDialog && generationTemplateNotice && <Callout variant="info" title="模板操作已完成" description={generationTemplateNotice} />}
        {!generationTemplateDialog && generationTemplateError && <Callout variant="danger" title="模板操作未完成" description={generationTemplateError} />}
        {generationTemplateRegistryState.truncated && <Callout variant="warning" title="生成模板列表已截断" description={`服务端仅返回前 ${generationTemplates.length} 个生成模板版本，共 ${generationTemplateRegistryState.total} 个。请收窄模板类型/状态筛选或联系管理员整理模板。`} />}
        <GenerationTemplateLibrary
          DataTable={DataTable}
          EmptyRow={EmptyRow}
          StatusTag={StatusTag}
          action={generationTemplateAction}
          identity={identity}
          items={generationTemplates}
          onDisable={(template) => mutateGenerationTemplate(template, 'disable')}
          onEnable={(template) => mutateGenerationTemplate(template, 'enable')}
          onOpenCreate={openGenerationTemplateCreate}
          onOpenReview={openGenerationTemplateReview}
          onOpenVersion={openGenerationTemplateVersion}
          onPublish={(template) => mutateGenerationTemplate(template, 'publish')}
          onRefresh={reloadGenerationTemplates}
          onSubmitForReview={(template) => mutateGenerationTemplate(template, 'submit')}
          registryState={generationTemplateRegistryState}
        />
      </TabsContent>
    </Tabs>
    {generationTaskDetail.open && <Modal title="生成任务详情" description={generationTaskDetail.taskId} className="generation-task-modal" onClose={closeGenerationTaskDetails}>
      {generationTaskDetail.loading && <div className="loading-state">正在读取任务详情…</div>}
      {generationTaskDetail.error && <Callout variant="danger" title="任务详情不可用" description={generationTaskDetail.error} />}
      {generationTaskDetail.task && <div className="generation-task-detail">
        <div className="generation-task-facts">
          <div><span>状态</span><StatusTag status={generationTaskDetail.task.status} /></div>
          <div><span>任务类型</span><strong>{generationTaskDetail.task.task_type}</strong></div>
          <div><span>图谱范围</span><strong>{generationTaskDetail.task.graph_scope}</strong></div>
          <div><span>场景快照</span><strong>{generationTaskDetail.task.scenario_id} · v{generationTaskDetail.task.scenario_snapshot_version}</strong></div>
          <div><span>进度</span><strong>{generationTaskDetail.task.progress}%</strong></div>
          <div><span>样本数</span><strong>{generationTaskDetail.total ?? generationTaskDetail.samples.length}</strong></div>
        </div>
        {generationTaskDetail.task.error && <GenerationFailureDiagnostics diagnostic={resolveGenerationDiagnostic({ task: generationTaskDetail.task })} taskId={generationTaskDetail.task.task_id} />}
        <DataTable headers={['样本 ID', '问题', '状态']}>
          {generationTaskDetail.samples.map((sample) => <TableRow key={sample.sample_id}><TableCell>{sample.sample_id}</TableCell><TableCell><span className="task-sample-question">{sample.question}</span></TableCell><TableCell><StatusTag status={sample.status} /></TableCell></TableRow>)}
          {!generationTaskDetail.samples.length && <EmptyRow colSpan={3}>该任务尚未生成样本。</EmptyRow>}
        </DataTable>
        <div className="table-footer">
          <span>{pageRangeLabel({ offset: 0, itemCount: generationTaskDetail.samples.length, total: generationTaskDetail.total })}</span>
          {generationTaskDetail.nextOffset !== null && <Button variant="secondary" size="small" onClick={loadMoreGenerationTaskSamples} disabled={generationTaskDetail.loadingMore}>{generationTaskDetail.loadingMore ? '正在读取…' : '加载更多样本'}</Button>}
        </div>
      </div>}
    </Modal>}
    {generationTemplateDialog && ['create', 'version'].includes(generationTemplateDialog.mode) && <Modal
      title={generationTemplateDialog.mode === 'version'
        ? `创建「${generationTemplateDialog.template?.name || '生成模板'}」新版本`
        : '新建生成模板'}
      description="保存会创建不可变的新版本内容；提交审核并发布启用后，才能在生成任务中选择该版本。"
      onClose={closeGenerationTemplateDialog}
      closeDisabled={generationTemplateSaving}
    >
      <form className="form-grid" onSubmit={saveGenerationTemplate}>
        <div className="form-two-col">
          <DropdownField
            label="模板类型"
            value={generationTemplateForm.template_kind}
            onValueChange={(value) => updateGenerationTemplateForm('template_kind', value)}
            disabled={generationTemplateDialog.mode === 'version'}
            options={[
              { value: 'think', label: 'Think 步骤模板' },
              { value: 'answer', label: '公文答案模板' },
            ]}
            required
          />
          <Field label="指定审核者（可选）"><Input value={generationTemplateForm.reviewer} onChange={(event) => updateGenerationTemplateForm('reviewer', event.target.value)} maxLength={200} placeholder="记录负责审核的账号或角色" disabled={generationTemplateSaving} /></Field>
        </div>
        <Field label="模板名称"><Input value={generationTemplateForm.name} onChange={(event) => updateGenerationTemplateForm('name', event.target.value)} maxLength={200} required disabled={generationTemplateSaving} /></Field>
        <Field label="模板说明（可选）"><Input value={generationTemplateForm.description} onChange={(event) => updateGenerationTemplateForm('description', event.target.value)} maxLength={2000} disabled={generationTemplateSaving} /></Field>
        <Field label="模板内容" hint="Think 步骤模板只定义分析步骤，不混入答案公文格式；答案模板定义正文行文规范。任务会固定所选版本内容快照和 SHA-256。">
          <TextArea value={generationTemplateForm.content} onChange={(event) => updateGenerationTemplateForm('content', event.target.value)} rows={7} maxLength={10000} required disabled={generationTemplateSaving} />
        </Field>
        {generationTemplateError && <Callout variant="danger" title="模板保存失败" description={generationTemplateError} />}
        <div className="modal-actions">
          <Button variant="secondary" type="button" onClick={closeGenerationTemplateDialog} disabled={generationTemplateSaving}>取消</Button>
          <Button variant="primary" type="submit" disabled={generationTemplateSaving}>{generationTemplateSaving ? '正在保存…' : '保存模板版本'}</Button>
        </div>
      </form>
    </Modal>}
    {generationTemplateDialog?.mode === 'review' && <Modal
      title={`审核「${generationTemplateDialog.template?.name || '生成模板'}」v${generationTemplateDialog.template?.version ?? ''}`}
      description="审核通过后，数据管理员还需单独发布启用该版本。拒绝时必须记录审核理由。"
      onClose={closeGenerationTemplateDialog}
      closeDisabled={generationTemplateSaving}
    >
      <div className="form-grid">
        <div className="detail-block">
          <h3>待审核模板版本</h3>
          <p><strong>{generationTemplateDialog.template?.name}</strong></p>
          <p className="muted-copy">{generationTemplateDialog.template?.description || '未填写说明'}</p>
          <p>指定审核者：{generationTemplateDialog.template?.reviewer || '未指定'}</p>
          <pre className="template-review-content">{generationTemplateDialog.template?.content}</pre>
        </div>
        <Field label="审核意见（拒绝时必填）"><TextArea value={generationTemplateReviewNote} onChange={(event) => setGenerationTemplateReviewNote(event.target.value)} rows={4} maxLength={2000} placeholder="记录需要修订的模板内容或拒绝原因" disabled={generationTemplateSaving} /></Field>
        {generationTemplateError && <Callout variant="danger" title="审核未完成" description={generationTemplateError} />}
        <div className="modal-actions">
          <Button variant="secondary" type="button" onClick={closeGenerationTemplateDialog} disabled={generationTemplateSaving}>取消</Button>
          <Button variant="tertiary" type="button" onClick={() => decideGenerationTemplateReview(false)} disabled={generationTemplateSaving || !generationTemplateReviewNote.trim()} iconLeft={<X size={15} />}>{generationTemplateSaving ? '正在保存…' : '退回修改'}</Button>
          <Button variant="primary" type="button" onClick={() => decideGenerationTemplateReview(true)} disabled={generationTemplateSaving} iconLeft={<Check size={15} />}>{generationTemplateSaving ? '正在保存…' : '审核通过'}</Button>
        </div>
      </div>
    </Modal>}
  </>
}
