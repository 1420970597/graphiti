const JOB_TYPE_LABELS = {
  document_ingest: '文档入图',
  page_enrichment: '页面视觉识别',
  dataset_generation: '样本生成',
}

const JOB_STAGE_LABELS = {
  queued: '等待工作进程领取',
  retry_wait: '等待自动重试',
  parsing: '解析文档',
  ingesting: '写入图谱',
  ingestion_chunk_failed: '写入图谱失败',
  page_enrichment: '页面视觉识别',
  completed: '已完成',
  review: '待审核',
  retrieving_coverage_evidence: '检索覆盖证据',
  generating_questions: '生成问题',
  generating_answers: '生成答案',
  question_generation: '生成问题',
  think_generation: '生成分析内容',
  answer_generation: '生成答案',
  document_ingestion: '写入图谱',
  scoring: '教师评分',
  failed: '处理失败',
  cancelled: '已取消',
  succeeded: '已完成',
}

const TERMINAL_STAGE_LABELS = new Set(['已完成', '处理失败', '已取消', '待审核'])

function stageLabelFor(stage) {
  const key = String(stage ?? '').trim()
  if (!key) return ''
  return JOB_STAGE_LABELS[key] ?? ''
}

export function hasFailedGenerationResultWithoutSamples(job = {}) {
  if (job?.job_type !== 'dataset_generation') return false
  if (String(job?.status ?? '').trim() !== 'succeeded') return false
  const result = job?.result?.result ?? job?.result
  return String(result?.status ?? '').trim() === 'failed'
    && Array.isArray(result?.sample_ids)
    && result.sample_ids.length === 0
}

function describeJobStageLabelWith(job, failedGenerationResult) {
  const status = String(job?.status ?? '').trim()
  const rawStage = String(job?.stage ?? '').trim()
  const stageLabel = stageLabelFor(rawStage)

  if (status === 'succeeded') {
    if (failedGenerationResult) return '已返回诊断，未生成样本'
    return rawStage === 'review' ? '待审核' : '已完成'
  }
  if (status === 'failed') {
    if (stageLabel && !TERMINAL_STAGE_LABELS.has(stageLabel)) {
      return stageLabel.endsWith('失败') ? stageLabel : `${stageLabel}失败`
    }
    return '处理失败'
  }
  if (status === 'cancelled') return '已取消'
  if (status === 'queued') return '等待工作进程领取'
  if (status === 'retry_wait') return '等待自动重试'
  if (status === 'running') {
    if (stageLabel && !TERMINAL_STAGE_LABELS.has(stageLabel)) return stageLabel
    return '正在处理'
  }
  return stageLabel || '状态待确认'
}

export function describeJobStageLabel(job = {}) {
  return describeJobStageLabelWith(job, hasFailedGenerationResultWithoutSamples(job))
}

function documentLabel(document) {
  if (!document) return ''
  const title = String(document.title ?? '').trim()
  return title || String(document.file_name ?? '').trim()
}

export function describeRecentJob(job = {}, documents = []) {
  const documentId = String(job?.document_id ?? '').trim()
  const taskId = String(job?.task_id ?? '').trim()
  const jobId = String(job?.job_id ?? '').trim()
  const document = documentId
    ? (Array.isArray(documents) ? documents : []).find((item) => item?.document_id === documentId)
    : null
  const typeLabel = JOB_TYPE_LABELS[job?.job_type] ?? '后台任务'
  const failedGenerationResult = hasFailedGenerationResultWithoutSamples(job)
  const stageLabel = describeJobStageLabelWith(job, failedGenerationResult)
  const status = failedGenerationResult ? 'failed' : job?.status ?? ''
  const statusLabel = failedGenerationResult ? '未生成样本' : ''
  const isDocumentJob = Boolean(documentId)
    || job?.job_type === 'document_ingest'
    || job?.job_type === 'page_enrichment'
  const title = isDocumentJob
    ? (documentLabel(document) || typeLabel)
    : typeLabel
  const stageIncludesType = stageLabel === typeLabel || stageLabel.startsWith(typeLabel)
  const subtitle = title === typeLabel || stageIncludesType
    ? stageLabel
    : `${typeLabel} · ${stageLabel}`

  const idParts = []
  if (documentId) idParts.push(`文档 ID ${documentId}`)
  if (taskId) idParts.push(`任务 ID ${taskId}`)
  if (jobId) idParts.push(`作业 ID ${jobId}`)
  const idText = idParts.join(' · ')
  const tooltip = idText ? `${title} · ${subtitle}\n${idText}` : `${title} · ${subtitle}`

  return {
    title,
    typeLabel,
    stageLabel,
    subtitle,
    status,
    statusLabel,
    idText,
    tooltip,
    documentId,
    taskId,
    jobId,
  }
}
