const SAFE_CODE = /^[A-Z][A-Z0-9_]{2,63}$/
const SAFE_IDENTIFIER = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,119}$/
const SAFE_UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i

export const GENERATION_STAGE_LABELS = {
  preflight: '任务准备',
  graph_retrieval: '图谱检索',
  question_generation: '生成问题',
  think_generation: '生成分析内容',
  answer_generation: '生成答案',
  sample_validation: '样本校验',
  sample_persistence: '样本保存',
  unknown: '生成处理',
}

export const GENERATION_CODE_CATALOG = {
  GEN_TASK_INVALID: {
    stage: 'preflight',
    retryable: false,
    summary: '生成任务不存在或与当前作业不匹配。',
    guidance: '刷新任务列表，并针对当前场景快照和图谱范围重新创建生成任务。',
  },
  GEN_PROVIDER_CONFIG_INVALID: {
    stage: 'preflight',
    retryable: false,
    summary: '模型服务配置无效。',
    guidance: '检查模型服务地址、凭据和参数后，重新创建生成任务。',
  },
  GEN_JOB_TIMEOUT: {
    stage: 'unknown',
    retryable: true,
    summary: '生成任务超过时间限制。',
    guidance: '可减少问题数量或覆盖预算后重试；若持续超时，请检查模型与图谱服务延迟。',
  },
  GEN_MODEL_RATE_LIMITED: {
    stage: 'unknown',
    retryable: true,
    summary: '模型服务触发限流。',
    guidance: '任务会自动退避重试；若持续限流，请检查模型服务配额后再重试。',
  },
  GEN_MODEL_AUTH_FAILED: {
    stage: 'unknown',
    retryable: false,
    summary: '模型服务拒绝了当前凭据。',
    guidance: '检查模型 API Key、服务地址和模型访问权限后重试。',
  },
  GEN_MODEL_REQUEST_REJECTED: {
    stage: 'unknown',
    retryable: false,
    summary: '模型服务拒绝了本次请求。',
    guidance: '检查模型 ID、请求限制与结构化输出设置后重试。',
  },
  GEN_MODEL_UNAVAILABLE: {
    stage: 'unknown',
    retryable: true,
    summary: '模型或图谱服务暂时不可用。',
    guidance: '任务会自动退避重试；若服务持续不可用，请检查模型与图谱服务后重试。',
  },
  GEN_MODEL_EMPTY_RESPONSE: {
    stage: 'unknown',
    retryable: true,
    summary: '配置的模型返回了空响应。',
    guidance: '任务会自动进行有界重试；若持续失败，请检查模型服务可用性与输出 token 上限。',
  },
  GEN_MODEL_REFUSED: {
    stage: 'unknown',
    retryable: false,
    summary: '配置的模型拒绝处理本次请求。',
    guidance: '检查场景内容与模型安全设置，或更换模型后重试。',
  },
  GEN_MODEL_RESPONSE_INVALID: {
    stage: 'unknown',
    retryable: false,
    summary: '模型返回结构不符合要求。',
    guidance: '确认所配置模型支持所需的 JSON 输出和当前模板，然后重试。',
  },
  GEN_GRAPH_RETRIEVAL_FAILED: {
    stage: 'graph_retrieval',
    retryable: true,
    summary: '图谱证据检索失败。',
    guidance: '任务会自动重试；若持续失败，请检查图谱连接与配置的图谱范围。',
  },
  GEN_NO_COVERAGE_EVIDENCE: {
    stage: 'graph_retrieval',
    retryable: false,
    summary: '所有覆盖目标均未检索到已验证的图谱证据。',
    guidance: '检查图谱范围与覆盖目标，确认文档证据已入图后，重新创建生成任务。',
  },
  GEN_QUESTION_GENERATION_FAILED: {
    stage: 'question_generation',
    retryable: false,
    summary: '已匹配覆盖目标的问题生成失败。',
    guidance: '查看覆盖报告；调整覆盖目标或模板后，重新创建生成任务。',
  },
  GEN_NO_USABLE_QUESTIONS: {
    stage: 'question_generation',
    retryable: false,
    summary: '所有已匹配覆盖目标均未生成可用问题。',
    guidance: '查看覆盖报告与模型输出；调整覆盖目标或模板后，重新创建生成任务。',
  },
  GEN_THINK_GENERATION_FAILED: {
    stage: 'think_generation',
    retryable: false,
    summary: '分析内容生成失败。',
    guidance: '检查思维过程模板与模型输出上限后，重新创建生成任务。',
  },
  GEN_THINK_VALIDATION_FAILED: {
    stage: 'think_generation',
    retryable: true,
    summary: '生成的分析内容未通过确定性校验。',
    guidance: '检查思维模板结构、引用要求与模型输出，并在有界尝试次数内重试。',
  },
  GEN_ANSWER_GENERATION_FAILED: {
    stage: 'answer_generation',
    retryable: false,
    summary: '答案生成失败。',
    guidance: '检查答案模板与模型输出上限后，重新创建生成任务。',
  },
  GEN_ANSWER_VALIDATION_FAILED: {
    stage: 'answer_generation',
    retryable: true,
    summary: '生成的答案未通过确定性校验。',
    guidance: '检查答案模板结构、引用要求与提供的证据，并在有界尝试次数内重试。',
  },
  GEN_SOURCE_INVALIDATED: {
    stage: 'answer_generation',
    retryable: false,
    summary: '生成样本时来源或关系复核已失效。',
    guidance: '重新核对图谱关系复核与语料来源文档后，再创建新的生成任务。',
  },
  GEN_NO_SUPPORTED_SAMPLES: {
    stage: 'answer_generation',
    retryable: false,
    summary: '生成的问题均未检索到可用于答案的证据。',
    guidance: '核对生成问题的图谱证据后，重新创建生成任务。',
  },
  GEN_SAMPLE_VALIDATION_FAILED: {
    stage: 'sample_validation',
    retryable: false,
    summary: '生成的样本在入库前未通过校验。',
    guidance: '检查生成模板与场景快照后，重新创建生成任务。',
  },
  GEN_SAMPLE_PERSISTENCE_FAILED: {
    stage: 'sample_persistence',
    retryable: true,
    summary: '生成的样本无法保存。',
    guidance: '任务会自动重试；若持续失败，请检查数据库可用性后重试。',
  },
  GEN_INTERNAL_FAILED: {
    stage: 'unknown',
    retryable: true,
    summary: '生成过程中发生内部错误。',
    guidance: '可重试任务；若持续失败，请将复制的诊断提供给管理员。',
  },
}

const LEGACY_ERROR_DIAGNOSTICS = [
  [/^Task failed while calling the configured graph or model service$/, 'GEN_INTERNAL_FAILED'],
  [/^The model provider rate-limited/, 'GEN_MODEL_RATE_LIMITED'],
  [/^The model provider rejected the request credentials/, 'GEN_MODEL_AUTH_FAILED'],
  [/^The task request was rejected/, 'GEN_MODEL_REQUEST_REJECTED'],
  [/^external provider returned HTTP 429$/, 'GEN_MODEL_RATE_LIMITED'],
  [/^external provider returned HTTP 5\d\d$/, 'GEN_MODEL_UNAVAILABLE'],
  [/^external provider returned HTTP 4\d\d$/, 'GEN_MODEL_REQUEST_REJECTED'],
  [/^job timed out/, 'GEN_JOB_TIMEOUT'],
  [/^think-generation model returned empty content$/, 'GEN_MODEL_EMPTY_RESPONSE', 'think_generation'],
  [/^answer-generation model returned empty content$/, 'GEN_MODEL_EMPTY_RESPONSE', 'answer_generation'],
  [/^No verified graph evidence was retrieved/, 'GEN_NO_COVERAGE_EVIDENCE'],
  [/^No usable questions were generated/, 'GEN_NO_USABLE_QUESTIONS'],
  [/^No generated question had retrievable evidence/, 'GEN_NO_SUPPORTED_SAMPLES'],
  [/^Task failed; retry the request or contact an administrator$/, 'GEN_INTERNAL_FAILED'],
]

const RESULT_FAILURE_DIAGNOSTICS = {
  no_verified_graph_evidence: ['GEN_NO_COVERAGE_EVIDENCE', 'graph_retrieval'],
  no_usable_questions: ['GEN_NO_USABLE_QUESTIONS', 'question_generation'],
  no_supported_samples: ['GEN_NO_SUPPORTED_SAMPLES', 'answer_generation'],
}

const TASK_STATUS_STAGES = {
  queued: 'preflight',
  parsing: 'preflight',
  ingesting: 'preflight',
  question_generation: 'question_generation',
  think_generation: 'think_generation',
  answer_generation: 'answer_generation',
  review: 'sample_persistence',
  completed: 'sample_persistence',
}

function safeUuid(value) {
  if (typeof value !== 'string') return ''
  const trimmed = value.trim()
  return SAFE_UUID.test(trimmed) ? trimmed.toLowerCase() : ''
}

function safeIdentifier(value) {
  if (typeof value !== 'string') return ''
  const trimmed = value.trim()
  return SAFE_IDENTIFIER.test(trimmed) ? trimmed : ''
}

function stageLabelFor(stage) {
  return GENERATION_STAGE_LABELS[stage] ?? GENERATION_STAGE_LABELS.unknown
}

function finalizeDiagnostic({ code, stage, retryable, taskId = '', jobId = '' }) {
  if (!SAFE_CODE.test(code)) return null
  const catalog = GENERATION_CODE_CATALOG[code] ?? null
  const resolvedStage = typeof stage === 'string' && GENERATION_STAGE_LABELS[stage]
    ? stage
    : catalog?.stage ?? 'unknown'
  const resolvedRetryable = typeof retryable === 'boolean'
    ? retryable
    : Boolean(catalog?.retryable)
  return {
    code,
    stage: resolvedStage,
    stageLabel: stageLabelFor(resolvedStage),
    retryable: resolvedRetryable,
    retryLabel: resolvedRetryable ? '可重试的临时失败' : '确定性失败，不会自动重试',
    summary: catalog?.summary ?? '生成任务失败，服务端返回了未分类的错误码。',
    guidance: catalog?.guidance ?? '请查看任务处理记录或联系管理员，并提供任务 ID 与错误码。',
    taskId: safeUuid(taskId),
    jobId: safeIdentifier(jobId),
    knownCode: Boolean(catalog),
  }
}

export function normalizeGenerationDiagnostic(value, fallback = {}) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  return finalizeDiagnostic({
    code: typeof value.code === 'string' ? value.code : '',
    stage: value.stage,
    retryable: typeof value.retryable === 'boolean' ? value.retryable : undefined,
    taskId: value.task_id ?? value.taskId ?? fallback.taskId,
    jobId: value.job_id ?? value.jobId ?? fallback.jobId,
  })
}

export function parseGenerationErrorText(text) {
  if (typeof text !== 'string') return null
  const match = text.trim().match(
    /^Graphiti generation failed \[([A-Z0-9_]+)\] \(([^)]*)\): (.*?)(?: Guidance: (.*))?$/,
  )
  if (!match) return null
  const metadata = {}
  for (const entry of match[2].split(';')) {
    const separator = entry.indexOf('=')
    if (separator <= 0) continue
    metadata[entry.slice(0, separator).trim()] = entry.slice(separator + 1).trim()
  }
  return finalizeDiagnostic({
    code: match[1],
    stage: metadata.stage,
    retryable: metadata.retryable === 'yes' ? true : metadata.retryable === 'no' ? false : undefined,
    taskId: metadata.task,
  })
}

function legacyGenerationDiagnostic(text, taskStatus) {
  if (typeof text !== 'string') return null
  const message = text.trim()
  if (!message) return null
  for (const [pattern, code, stage] of LEGACY_ERROR_DIAGNOSTICS) {
    if (!pattern.test(message)) continue
    return finalizeDiagnostic({
      code,
      stage: stage ?? TASK_STATUS_STAGES[String(taskStatus ?? '').trim()] ?? 'unknown',
    })
  }
  return null
}

export function resolveGenerationDiagnostic({ task = null, job = null, result = null } = {}) {
  const taskId = safeUuid(task?.task_id) || safeUuid(job?.task_id)
  const jobId = safeIdentifier(job?.job_id)
  for (const text of [task?.error, job?.error]) {
    const parsed = parseGenerationErrorText(text)
    if (parsed) return finalizeDiagnostic({ ...parsed, taskId: parsed.taskId || taskId, jobId })
  }
  for (const text of [task?.error, job?.error]) {
    const legacy = legacyGenerationDiagnostic(text, task?.status ?? job?.status)
    if (legacy) return finalizeDiagnostic({ ...legacy, taskId, jobId })
  }
  if (String(result?.status ?? '').trim() === 'failed') {
    const [code, stage] = RESULT_FAILURE_DIAGNOSTICS[String(result?.stop_reason ?? '').trim()]
      ?? ['GEN_INTERNAL_FAILED', 'unknown']
    return finalizeDiagnostic({ code, stage, taskId: taskId || safeUuid(result?.task_id), jobId })
  }
  const hasError = [task?.error, job?.error].some(
    (value) => typeof value === 'string' && value.trim(),
  )
  if (!hasError) return null
  return finalizeDiagnostic({
    code: 'GEN_UNCLASSIFIED',
    stage: TASK_STATUS_STAGES[String(task?.status ?? '').trim()] ?? 'unknown',
    taskId,
    jobId,
  })
}

export function formatGenerationDiagnosticText(diagnostic) {
  if (!diagnostic) return ''
  return `${diagnostic.stageLabel} · ${diagnostic.code}：${diagnostic.summary} ${diagnostic.guidance}`
}

export function formatGenerationDiagnosticCopyText(diagnostic, context = {}) {
  if (!diagnostic) return ''
  const lines = [
    '生成任务失败诊断',
    `错误码: ${diagnostic.code}`,
    `失败阶段: ${diagnostic.stageLabel} (${diagnostic.stage})`,
    `重试分类: ${diagnostic.retryLabel}`,
  ]
  const taskId = safeUuid(context.taskId) || diagnostic.taskId
  const jobId = safeIdentifier(context.jobId) || diagnostic.jobId
  if (taskId) lines.push(`任务: ${taskId}`)
  if (jobId) lines.push(`作业: ${jobId}`)
  lines.push(`摘要: ${diagnostic.summary}`)
  lines.push(`处理建议: ${diagnostic.guidance}`)
  return lines.join('\n')
}
