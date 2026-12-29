import React from 'react'
import { Button } from '@openuidev/react-ui/Button'
import { Callout } from '@openuidev/react-ui/Callout'
import { IconButton } from '@openuidev/react-ui/IconButton'
import { Input } from '@openuidev/react-ui/Input'
import { Tag } from '@openuidev/react-ui/Tag'
import { TextArea } from '@openuidev/react-ui/TextArea'
import { Check, Plus, RefreshCw, Search, X } from 'lucide-react'
import { formatBestCompletionReward, formatRewardScore } from '../api-data.js'
import { MAX_BATCH_REVIEW_SELECTION, formatBatchReviewOutcome, formatBatchReviewSummary, isBatchReviewEligible, toggleBatchReviewSelection } from '../batch-review.js'
import { GraphEvidenceSourceMeta } from '../GraphEvidenceSource.jsx'
import { CANDIDATE_ANSWER_MAX_LENGTH, CANDIDATE_ID_MAX_LENGTH, RUBRIC_VERSION_MAX_LENGTH, SAMPLE_QUESTION_MAX_LENGTH, SAMPLE_SEARCH_MAX_LENGTH, nativeMaxLength, rubricHint } from '../input-limits.js'
import { pageRangeLabel } from '../pagination.js'
import { describeConversationHeader, describeConversationTurn } from '../multi-turn-conversation.js'
import { normalizeQuestionReview } from '../question-review-state.js'
import { STAGE_EVIDENCE_UNAVAILABLE, STAGE_EVIDENCE_UNRECORDED, resolveReviewStageEvidence } from '../review-stage-evidence.js'
import { nextCandidateCompletionId } from '../scoring-candidates.js'

function ConversationReviewBlock({ conversation }) {
  const header = describeConversationHeader(conversation)
  if (header.status !== 'available') {
    return <div className="detail-block"><h3>多轮对话回合</h3><p className="muted-copy">会话未记录可展示的回合。</p></div>
  }
  return <div className="detail-block multi-turn-conversation">
    <h3>多轮对话回合</h3>
    {header.lines.map((line, index) => <div className="provenance-line" key={`conversation-header-${index}`}>{line}</div>)}
    {conversation.turns.map((turn, index) => {
      const info = describeConversationTurn(turn)
      return <article className="evidence-item" key={turn?.turn_id || `turn-${index}`}>
        <div><strong>{info.heading}</strong></div>
        {info.lines.map((line, lineIndex) => <p className="review-evidence-excerpt" key={`${index}-line-${lineIndex}`}>{line}</p>)}
        {info.toolCalls.map((call) => <p className="review-evidence-excerpt" key={call.key}>{call.label} · 参数：{call.arguments || '未记录'}</p>)}
        {info.toolResult && <p className="review-evidence-excerpt">{info.toolResult.label}{!info.toolResult.sourceAvailable ? '（来源不可用）' : ''}</p>}
      </article>
    })}
  </div>
}

export default function renderReviewPage(app) {
  const {
    batchReviewReason,
    batchReviewRun,
    batchReviewSelection,
    batchReviewState,
    batchReviewWindowAcceptsInput,
    batchReviewWindowReady,
    candidateInputs,
    identity,
    invalidateReviewWindow,
    loadSamplePage,
    page,
    preferenceSelection,
    questionAction,
    questionDraft,
    questionError,
    questionLockFilter,
    questionNotice,
    questionReason,
    questionSaving,
    reloadSamples,
    resetBatchReviewSelection,
    reviewError,
    reviewReason,
    reviewSamples,
    reviewSaving,
    reviewTokens,
    sampleDetailState,
    sampleFilter,
    samplePage,
    sampleSearch,
    sampleState,
    cancelSampleScore,
    saveQuestionEdit,
    scoreCancelled,
    scoreError,
    scoreSaving,
    scoreSelectedSample,
    selectedSample,
    selectedSampleId,
    setBatchReviewReason,
    setBatchReviewSelection,
    setCandidateInputs,
    setPreferenceSelection,
    setQuestionDraft,
    setQuestionLockFilter,
    setQuestionReason,
    setReviewError,
    setReviewReason,
    setSampleDetailReload,
    setSampleFilter,
    setSampleSearch,
    setScoreError,
    setSelectedSampleId,
    submitBatchReview,
    submitSampleReview,
    toggleQuestionLock,
    updateCandidate,
    visibleReviewSamples,
  } = app
  const {
    DropdownField,
    Field,
    PageHeader,
    StatusTag,
    getWorkspaceCapabilities,
    isSelectedSampleDetailReady,
  } = app


  const capabilities = getWorkspaceCapabilities(identity?.roles ?? [])
  const selectedDetailReady = isSelectedSampleDetailReady(selectedSample, selectedSampleId, sampleDetailState)
  const stageEvidence = selectedDetailReady ? resolveReviewStageEvidence(selectedSample) : null
  const questionReview = selectedDetailReady ? normalizeQuestionReview(selectedSample) : null
  const questionChanged = selectedDetailReady
    && String(questionDraft ?? '').trim() !== String(selectedSample.question ?? '').trim()
  const thinkDisabled = selectedSample?.metadata?.include_think === false
  // Placeholder completion IDs are display-only: a preference pair must be
  // backed by real, answered candidates or it would submit an ambiguous write.
  const candidateOptions = selectedDetailReady
    ? (selectedSample.completions ?? []).filter((item) => item.completion_id && item.answer)
    : []
  const batchSelectionCount = batchReviewSelection.size
  const batchAtLimit = batchSelectionCount >= MAX_BATCH_REVIEW_SELECTION
  const preferenceSelected = Boolean(preferenceSelection.chosen || preferenceSelection.rejected)
  let preferenceProblem = ''
  if (preferenceSelected) {
    if (!preferenceSelection.chosen || !preferenceSelection.rejected) {
      preferenceProblem = '请同时选择 chosen 和 rejected 两个候选。'
    } else if (preferenceSelection.chosen === preferenceSelection.rejected) {
      preferenceProblem = 'chosen 与 rejected 必须选择不同候选。'
    } else {
      const chosen = candidateOptions.find((item) => item.completion_id === preferenceSelection.chosen)
      const rejected = candidateOptions.find((item) => item.completion_id === preferenceSelection.rejected)
      if (!chosen || !rejected) preferenceProblem = '请选择两个已评分候选。'
      else if (chosen.answer === rejected.answer) preferenceProblem = 'chosen 与 rejected 的答案文本必须不同。'
    }
    if (!preferenceProblem && !reviewReason.trim()) {
      preferenceProblem = '设置 DPO 偏好对并批准时必须填写审核原因。'
    }
  }
  const scoreList = selectedDetailReady && selectedSample.rubric
    ? <div className="score-list"><h4>已保存评分</h4>{selectedSample.completions?.map((item, index) => <article key={item.completion_id || `completion-${index}`}><div><strong>{item.completion_id || '未命名候选'}</strong><Tag size="sm" variant="info" text={formatRewardScore(item.reward)} /></div><p>{item.reward?.rationale || '未提供评分说明'}</p><small>{item.reward?.reward_model_version || '未记录模型版本'} · {item.reward?.dimensions ? JSON.stringify(item.reward.dimensions) : '未提供维度详情'}</small></article>)}</div>
    : null
  return <>
    <PageHeader eyebrow="质量控制" title="审核与评分" action={<Button variant="secondary" size="small" iconLeft={<RefreshCw size={15} />} onClick={reloadSamples}>刷新样本</Button>} />
    <Callout variant="warning" title="审核门槛" description="导出端只选择已批准样本，且会再次校验来源证据和格式。教师模型评分不是人工批准的替代。" />
    <div className="review-workspace">
    <section className="panel page-panel review-queue">
      <div className="toolbar review-queue-toolbar">
        <DropdownField label="审核状态" value={sampleFilter || '__all__'} onValueChange={(value) => { invalidateReviewWindow(); resetBatchReviewSelection(); setSampleFilter(value === '__all__' ? '' : value) }} options={[{ value: '__all__', label: '全部状态' }, { value: 'draft', label: '草稿' }, { value: 'needs_review', label: '待审核' }, { value: 'approved', label: '已批准' }, { value: 'rejected', label: '已拒绝' }]} />
        <DropdownField label="问题锁定" value={questionLockFilter || '__all__'} onValueChange={(value) => { invalidateReviewWindow(); resetBatchReviewSelection(); setQuestionLockFilter(value === '__all__' ? '' : value) }} options={[{ value: '__all__', label: '全部锁定状态' }, { value: 'locked', label: '已锁定' }, { value: 'unlocked', label: '未锁定' }]} />
        <div className="search-control"><Search size={15} /><Input aria-label="搜索样本" placeholder="搜索问题或样本 ID" value={sampleSearch} onChange={(event) => { invalidateReviewWindow(); resetBatchReviewSelection(); setSampleSearch(event.target.value) }} maxLength={nativeMaxLength(SAMPLE_SEARCH_MAX_LENGTH)} /></div>
        <span className="toolbar-count">{sampleState.loading ? '读取中…' : `已加载 ${reviewSamples.length}${samplePage.total === null ? '' : ` / ${samplePage.total}`} 条`}</span>
      </div>
      {sampleState.error && <Callout variant="danger" title="读取审核队列失败" description={sampleState.error} />}
      {capabilities.sampleReview && <section className="batch-review-bar" aria-label="批量审核">
        <div className="batch-review-heading"><strong>批量审核</strong><span className="secondary-text" aria-live="polite">已选择 {batchSelectionCount} / {MAX_BATCH_REVIEW_SELECTION} 条（仅限当前可见的待审核样本）</span></div>
        <Field label="批量拒绝原因（仅拒绝时记录，拒绝必填）"><TextArea value={batchReviewReason} onChange={(event) => setBatchReviewReason(event.target.value)} rows={2} maxLength={2000} placeholder="共享的拒绝原因；批量批准不使用并记录此原因" /></Field>
        <div className="batch-review-actions">
          <Button variant="primary" size="small" disabled={!batchSelectionCount || batchReviewState.running || !batchReviewWindowReady} onClick={() => submitBatchReview('approved')} iconLeft={<Check size={15} />}>{batchReviewState.running && batchReviewState.action === 'approved' ? '批量提交中…' : '批量批准所选'}</Button>
          <Button variant="secondary" size="small" disabled={!batchSelectionCount || batchReviewState.running || !batchReviewWindowReady || !batchReviewReason.trim()} onClick={() => submitBatchReview('rejected')} iconLeft={<X size={15} />}>{batchReviewState.running && batchReviewState.action === 'rejected' ? '批量提交中…' : '批量拒绝所选'}</Button>
          <Button variant="tertiary" size="small" disabled={!batchSelectionCount || batchReviewState.running} onClick={resetBatchReviewSelection}>清除选择</Button>
        </div>
        {batchReviewState.error && <Callout variant="danger" title="批量审核未开始" description={batchReviewState.error} />}
        {batchReviewState.summary && <Callout variant={batchReviewState.summary.unknown || batchReviewState.summary.unauthorized ? 'warning' : 'info'} title="批量审核结果" description={formatBatchReviewSummary(batchReviewState.summary)} />}
        {batchReviewState.outcomes.length > 0 && <ul className="batch-review-outcomes" aria-label="批量审核逐条结果">{batchReviewState.outcomes.map((outcome) => <li key={outcome.sampleId}><code>{outcome.sampleId}</code><span>{formatBatchReviewOutcome(outcome)}</span>{outcome.result === 'completed' && outcome.reason && <span className="secondary-text">拒绝原因：{outcome.reason}</span>}{outcome.message && <span className="secondary-text">{outcome.message}</span>}</li>)}</ul>}
      </section>}
      <div className="review-queue-list" role="group" aria-label="待审核样本">
        {sampleState.loading && <div className="empty-state">正在读取样本…</div>}
        {!sampleState.loading && !sampleState.error && visibleReviewSamples.map((sample, sampleIndex) => {
          const bestScoreLabel = formatBestCompletionReward(sample.completions)
          const rowQuestionReview = normalizeQuestionReview(sample)
          const selectable = Boolean(sample.sample_id)
          const batchEligible = capabilities.sampleReview && isBatchReviewEligible(sample, reviewTokens)
          const batchChecked = batchEligible && batchReviewSelection.has(sample.sample_id)
          const batchSelectable = batchEligible && batchReviewWindowReady && !batchReviewState.running && (batchChecked || !batchAtLimit)
          return <div className="review-queue-row" key={sample.sample_id || `sample-${sampleIndex}`}>
            {capabilities.sampleReview && <label className="review-batch-checkbox" title={batchSelectable ? '选择此样本进行批量审核' : '只有成功加载的当前窗口中的待审核样本可批量审核'}>
              <input
                type="checkbox"
                checked={batchChecked}
                disabled={!batchSelectable}
                aria-label={`选择样本 ${sample.sample_id || sampleIndex + 1} 进行批量审核`}
                onChange={() => {
                  if (!batchReviewWindowAcceptsInput() || batchReviewRun.current) return
                  setBatchReviewSelection((current) => toggleBatchReviewSelection(current, sample.sample_id, reviewTokens[sample.sample_id]))
                }}
              />
            </label>}
            <button type="button" disabled={!selectable} title={selectable ? undefined : '样本缺少有效标识，只能查看列表信息'} aria-pressed={selectedSampleId === sample.sample_id} className={`review-queue-item${selectedSampleId === sample.sample_id ? ' is-selected' : ''}`} onClick={() => { if (!selectable) return; setSelectedSampleId(sample.sample_id); setScoreError(''); setReviewError('') }}>
              <span className="review-queue-item-header"><span className="review-queue-question">{sample.question}</span><span className="review-queue-status"><StatusTag status={sample.status} /></span></span>
              <span className="review-queue-meta">{sample.evidence?.length ?? 0} 条证据 · {sample.completions?.length ?? 0} 个候选 · {bestScoreLabel}{rowQuestionReview.locked ? ' · 问题已锁定' : ''}{rowQuestionReview.edited ? ' · 问题已修订' : ''}</span>
            </button>
          </div>
        })}
        {!sampleState.loading && !sampleState.error && !visibleReviewSamples.length && <div className="empty-state">当前没有匹配的样本。</div>}
      </div>
      <div className="table-footer">
        <span>{pageRangeLabel({ offset: 0, itemCount: reviewSamples.length, total: samplePage.total })}</span>
        {samplePage.nextOffset !== null && <Button variant="secondary" size="small" onClick={() => loadSamplePage({ append: true })} disabled={sampleState.loading || batchReviewState.running}>{batchReviewState.running ? '批量审核中…' : sampleState.loading ? '读取中…' : '加载更多样本'}</Button>}
      </div>
    </section>
    {selectedSampleId && <section className="panel review-detail-panel">
      <div className="panel-heading"><div><h2>样本审核详情</h2><p>{selectedDetailReady ? selectedSample.sample_id : selectedSampleId}</p></div>{selectedDetailReady && <StatusTag status={selectedSample.status} />}</div>
      {sampleDetailState.loading && <div className="loading-state">正在读取样本详情…</div>}
      {sampleDetailState.error && <div className="detail-error-row"><Callout variant="danger" title="样本详情不可用" description={sampleDetailState.error} /><Button variant="secondary" size="small" onClick={() => setSampleDetailReload((current) => current + 1)}>重试读取</Button></div>}
      {selectedDetailReady && <div className="review-detail-grid">
        <div className="review-content">
          <div className="detail-block review-question-block">
            <div className="review-question-heading">
              <h3>问题</h3>
              <div className="review-question-tags">
                {questionReview?.locked && <Tag size="sm" variant="warning" text="问题已锁定" />}
                {questionReview?.edited && <Tag size="sm" variant="info" text="问题已修订" />}
              </div>
            </div>
            {capabilities.sampleReview ? <div className="question-review-editor">
              <Field label="问题文本" hint="保存修订会保留原问题、修订差异与审核记录，并将样本重置为待审核；锁定后不可编辑。">
                <TextArea
                  aria-label="编辑问题"
                  value={questionDraft}
                  onChange={(event) => setQuestionDraft(event.target.value)}
                  rows={5}
                  disabled={questionSaving || Boolean(questionReview?.locked)}
                  maxLength={nativeMaxLength(SAMPLE_QUESTION_MAX_LENGTH)}
                />
              </Field>
              <Field label="修订或锁定说明，可选">
                <Input
                  aria-label="问题修订或锁定说明"
                  value={questionReason}
                  onChange={(event) => setQuestionReason(event.target.value)}
                  disabled={questionSaving}
                  maxLength={2000}
                />
              </Field>
              {questionError && <Callout variant="danger" title="问题操作未完成" description={questionError} />}
              {questionNotice && <Callout variant="info" title="问题操作已完成" description={questionNotice} />}
              <div className="question-review-actions">
                <Button
                  variant="primary"
                  size="small"
                  type="button"
                  disabled={questionSaving || Boolean(questionReview?.locked) || !questionChanged}
                  onClick={saveQuestionEdit}
                >{questionSaving && questionAction === 'edit' ? '正在保存…' : '保存问题修订'}</Button>
                <Button
                  variant="secondary"
                  size="small"
                  type="button"
                  disabled={questionSaving}
                  onClick={toggleQuestionLock}
                >{questionSaving && questionAction !== 'edit' ? '正在更新锁定…' : questionReview?.locked ? '取消锁定' : '锁定问题'}</Button>
              </div>
            </div> : <>
              <p>{selectedSample.question}</p>
              <p className="muted-copy">当前账号仅可查看问题与证据，不能编辑、锁定或审核。</p>
            </>}
            {questionReview?.edited && <div className="question-review-original">
              <h4>原始生成问题</h4>
              <p>{questionReview.originalQuestion}</p>
            </div>}
            {questionReview?.revisions.length > 0 && <details className="question-review-history">
              <summary>问题修订记录（{questionReview.revisions.length}）</summary>
              <ol>{questionReview.revisions.map((revision) => <li key={revision.revision}>
                <div className="review-history-meta"><strong>第 {revision.revision} 次修订</strong><span>{revision.actor || '未记录操作者'} · {revision.edited_at || '未记录时间'}</span></div>
                <p><span className="secondary-text">修改前：</span>{revision.previous_question}</p>
                <p><span className="secondary-text">修改后：</span>{revision.question}</p>
                {revision.reason && <p className="secondary-text">说明：{revision.reason}</p>}
              </li>)}</ol>
            </details>}
            {questionReview?.reviewHistory.length > 0 && <details className="question-review-history">
              <summary>审核记录（{questionReview.reviewHistory.length}）</summary>
              <ol>{questionReview.reviewHistory.map((entry, index) => <li key={`${entry.reviewed_at}-${index}`}>
                <div className="review-history-meta"><StatusTag status={entry.status} /><span>{entry.actor || '未记录操作者'} · {entry.reviewed_at || '未记录时间'}</span></div>
                {entry.reason && <p className="secondary-text">原因：{entry.reason}</p>}
              </li>)}</ol>
            </details>}
          </div>
          <div className="detail-block"><h3>场景上下文</h3><pre>{selectedSample.scenario_context || '样本未返回场景上下文'}</pre></div>
          {selectedSample.think && !thinkDisabled && <div className="detail-block"><h3>模板生成的 think</h3><pre>{selectedSample.think}</pre></div>}
          <div className="detail-block"><h3>答案</h3><pre>{selectedSample.answer || '尚无最终答案'}</pre></div>
          {selectedSample.conversation && <ConversationReviewBlock conversation={selectedSample.conversation} />}
          <div className="detail-block review-stage-evidence">
            <h3>阶段输入证据</h3>
            {stageEvidence?.status === 'unrecorded' && <p className="muted-copy">{STAGE_EVIDENCE_UNRECORDED}</p>}
            {stageEvidence?.status === 'unavailable' && <Callout variant="warning" title="阶段输入证据不可用" description={STAGE_EVIDENCE_UNAVAILABLE} />}
            {stageEvidence?.status === 'recorded' && <>
              {stageEvidence.note && <p className="review-stage-evidence-note">{stageEvidence.note}</p>}
              {stageEvidence.stages.map((stage) => <section className="review-stage-section" key={stage.stage} aria-label={`${stage.title}输入证据`}>
                <div className="review-stage-heading"><h4>{stage.title}</h4></div>
                {stage.versionLine && <div className="provenance-line">{stage.versionLine}</div>}
                {stage.goalLine && <div className="provenance-line">{stage.goalLine}</div>}
                {stage.sources.map((source) => <article className="evidence-item review-stage-source" data-stage={stage.stage} data-source-key={source.key} key={`${stage.stage}:${source.key}`}>
                  <div><Tag size="sm" variant="neutral" text={source.ref.kind} /><GraphEvidenceSourceMeta title={source.ref.source_title || source.ref.document_id || source.ref.source_id} pageStart={source.ref.page_start} pageEnd={source.ref.page_end} locators={source.ref.source_locators} /></div>
                  {source.ref.field_path && <p className="review-evidence-field-path">场景字段：{source.ref.field_path}</p>}
                  {source.ref.excerpt && <p className="review-evidence-excerpt">摘录：{source.ref.excerpt}</p>}
                </article>)}
              </section>)}
            </>}
          </div>
          <div className="detail-block"><h3>来源证据</h3>{selectedSample.evidence?.length ? selectedSample.evidence.map((ref, index) => <article className="evidence-item" key={`${ref.source_id}-${index}`}><div><Tag size="sm" variant="neutral" text={ref.kind} /><GraphEvidenceSourceMeta title={ref.source_title || ref.document_id || ref.source_id} pageStart={ref.page_start} pageEnd={ref.page_end} locators={ref.source_locators} /></div>{ref.field_path && <p className="review-evidence-field-path">场景字段：{ref.field_path}</p>}<p className="review-evidence-excerpt">{ref.excerpt ? `摘录：${ref.excerpt}` : ref.field_path ? '未记录摘录文本' : '无摘录文本'}</p>{(ref.authorization_note || ref.usage_note) && <div className="source-declaration-line">{ref.authorization_note ? `授权说明：${ref.authorization_note}` : ''}{ref.authorization_note && ref.usage_note ? ' · ' : ''}{ref.usage_note ? `用途说明：${ref.usage_note}` : ''}</div>}</article>) : <p className="muted-copy">未返回来源证据。</p>}</div>
          <div className="detail-block"><h3>生成来源</h3><pre>{JSON.stringify(selectedSample.provenance, null, 2)}</pre><div className="provenance-line">场景 {selectedSample.scenario_id} v{selectedSample.scenario_version}</div></div>
          {selectedSample.metadata?.preference_reason && <div className="detail-block preference-summary">
            <h3>偏好选择理由</h3>
            <p>{selectedSample.metadata.preference_reason}</p>
            <div className="provenance-line">chosen {selectedSample.metadata.chosen_completion_id || '未记录'} · rejected {selectedSample.metadata.rejected_completion_id || '未记录'}{selectedSample.metadata.preference_reviewer ? ` · 选择人 ${selectedSample.metadata.preference_reviewer}` : ''}</div>
          </div>}
        </div>
        <div className="review-actions">
          {!capabilities.teacherScoring && !capabilities.sampleReview && <Callout variant="info" title="只读模式" description="当前账号可查看样本与证据，不能评分或审核。" />}
          {capabilities.teacherScoring && <section className="review-subpanel"><div className="panel-heading"><div><h3>教师奖励模型评分</h3><p>至少提交两个候选答案，评分结果记录模型版本。</p></div></div>
            <form className="form-grid" key={selectedSample.sample_id} onSubmit={scoreSelectedSample}>
              <Field label="评分标准版本"><Input name="rubric_version" defaultValue={selectedSample.rubric?.version ?? 'rubric.v1'} required maxLength={nativeMaxLength(RUBRIC_VERSION_MAX_LENGTH)} /></Field>
              <details className="advanced-fields"><summary>高级评分标准</summary><div className="form-grid">
                <Field label="维度名称与说明 JSON" hint={rubricHint()}><TextArea name="dimensions" rows={4} defaultValue={JSON.stringify(selectedSample.rubric?.dimensions ?? { evidence: '是否准确使用给定图谱证据', format: '是否符合指定表达格式', scope: '是否遵守场景和证据范围' }, null, 2)} required /></Field>
                <Field label="维度权重 JSON，可留空使用等权" hint="权重必须覆盖全部维度名，且为有限非负数。"><TextArea name="weights" rows={3} defaultValue={JSON.stringify(selectedSample.rubric?.weights ?? {}, null, 2)} /></Field>
              </div></details>
              <Field label="最低通过分，可选（0–1）"><Input name="minimum_score" type="number" min="0" max="1" step="0.01" defaultValue={selectedSample.rubric?.minimum_score ?? ''} /></Field>
              {candidateInputs.map((candidate, index) => <div className="candidate-form" key={`${selectedSample.sample_id}-${index}`}><div className="candidate-heading"><strong>候选 {index + 1}</strong>{candidateInputs.length > 2 && <IconButton icon={<X size={15} />} aria-label={`移除候选 ${index + 1}`} title="移除候选" variant="tertiary" type="button" onClick={() => setCandidateInputs((current) => current.filter((_, candidateIndex) => candidateIndex !== index))} />}</div><Field label="候选 ID"><Input value={candidate.completion_id} onChange={(event) => updateCandidate(index, 'completion_id', event.target.value)} required maxLength={nativeMaxLength(CANDIDATE_ID_MAX_LENGTH)} /></Field><Field label="答案"><TextArea value={candidate.answer} rows={4} onChange={(event) => updateCandidate(index, 'answer', event.target.value)} required maxLength={nativeMaxLength(CANDIDATE_ANSWER_MAX_LENGTH)} /></Field><Field label="think，可留空"><TextArea value={candidate.think} rows={2} onChange={(event) => updateCandidate(index, 'think', event.target.value)} maxLength={nativeMaxLength(CANDIDATE_ANSWER_MAX_LENGTH)} /></Field></div>)}
              <Button variant="secondary" type="button" disabled={candidateInputs.length >= 20} onClick={() => setCandidateInputs((current) => [...current, { completion_id: nextCandidateCompletionId(current), answer: '', think: '' }])}><Plus size={14} /> 添加候选</Button>
              {scoreError && <Callout variant="danger" title="评分失败" description={scoreError} />}
              {scoreCancelled && <Callout variant="info" title="评分已取消" description="已中止等待评分；服务端可能仍会完成评分，请刷新样本确认最终结果。" />}
              <Button variant="primary" type="submit" disabled={scoreSaving || ['approved', 'rejected'].includes(selectedSample.status)}>{scoreSaving ? '正在评分…' : '确认发送至教师模型评分'}</Button>
              {scoreSaving && <Button variant="secondary" type="button" onClick={cancelSampleScore}>取消评分</Button>}
            </form>
            {scoreList}
          </section>}
          {!capabilities.teacherScoring && <section className="review-subpanel"><div className="panel-heading"><div><h3>教师奖励模型评分</h3><p>当前账号仅可查看评分结果。</p></div></div>{scoreList || <p className="muted-copy">尚无教师评分。</p>}</section>}
          {capabilities.sampleReview ? <section className="review-subpanel"><div className="panel-heading"><div><h3>人工审核</h3><p>只允许人工明确更新样本状态。</p></div></div>
            {candidateOptions.length >= 2 ? <div className="form-two-col"><DropdownField label="DPO chosen 候选" value={preferenceSelection.chosen || '__none__'} onValueChange={(value) => setPreferenceSelection((current) => ({ ...current, chosen: value === '__none__' ? '' : value }))} options={[{ value: '__none__', label: '不设置偏好对' }, ...candidateOptions.map((item) => ({ value: item.completion_id, label: item.completion_id }))]} /><DropdownField label="DPO rejected 候选" value={preferenceSelection.rejected || '__none__'} onValueChange={(value) => setPreferenceSelection((current) => ({ ...current, rejected: value === '__none__' ? '' : value }))} options={[{ value: '__none__', label: '不设置偏好对' }, ...candidateOptions.map((item) => ({ value: item.completion_id, label: item.completion_id }))]} /></div> : <p className="secondary-text">至少需要两个已评分候选才能设置 DPO 偏好对。</p>}
            <Field label="审核原因（拒绝或设置 DPO 偏好对时必填）"><TextArea value={reviewReason} onChange={(event) => setReviewReason(event.target.value)} rows={3} maxLength={2000} placeholder="拒绝或设置 DPO 偏好对时保存；普通批准不记录原因" /></Field>
            {preferenceProblem && <p className="error-note">{preferenceProblem}</p>}
            {selectedSample.review_reason && <div className="secondary-text">{selectedSample.status === 'rejected' ? '拒绝原因' : '上次拒绝原因'}：{selectedSample.review_reason}</div>}
            {reviewError && <Callout variant="danger" title="审核状态未更新" description={reviewError} />}
            <div className="review-button-row"><Button variant="primary" disabled={reviewSaving || selectedSample.status === 'approved' || Boolean(preferenceProblem)} onClick={() => submitSampleReview('approved')} iconLeft={<Check size={15} />}>{reviewSaving ? '保存中…' : '批准样本'}</Button><Button variant="secondary" disabled={reviewSaving || selectedSample.status === 'rejected' || !reviewReason.trim()} onClick={() => submitSampleReview('rejected')} iconLeft={<X size={15} />}>拒绝样本</Button></div>
          </section> : capabilities.teacherScoring && <p className="secondary-text">当前账号仅可进行教师评分，不能审核样本。</p>}
        </div>
      </div>}
    </section>}
    </div>
  </>
}
