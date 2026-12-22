const SAFE_IDENTIFIER = /^[A-Za-z0-9][A-Za-z0-9_.:-]{0,119}$/
const SAFE_CODE = /^[A-Z][A-Z0-9_]{2,63}$/

export const INGESTION_STAGE_LABELS = {
  preflight: '入图前检查',
  source_validation: '来源校验',
  configuration: '配置校验',
  provenance: '来源一致性校验',
  extraction: '图谱抽取',
  validation: '模型输出校验',
  graph_write: '图谱写入',
  graph_verification: '写入结果校验',
  chunk_ingestion: '分块入库',
}

export const INGESTION_CODE_CATALOG = {
  INGEST_DOCUMENT_NOT_FOUND: {
    stage: 'preflight',
    retryable: false,
    summary: '未找到待入库的文档。',
    guidance: '刷新文档列表后，为仍存在的文档重新提交入图任务。',
  },
  INGEST_DOCUMENT_SCOPE_MISMATCH: {
    stage: 'preflight',
    retryable: false,
    summary: '入图任务与文档或范围不匹配。',
    guidance: '刷新文档信息，并使用当前的语料库和图谱范围重新提交入图任务。',
  },
  INGEST_DOCUMENT_IN_PROGRESS: {
    stage: 'preflight',
    retryable: false,
    summary: '该文档正在入图。',
    guidance: '等待当前入图任务完成，或先取消当前任务后再重新提交。',
  },
  INGEST_DOCUMENT_NOT_READY: {
    stage: 'preflight',
    retryable: false,
    summary: '文档尚未满足入图前置条件。',
    guidance: '补齐文档结构、完成待确认页面处理或调整分块配置后，再重新提交入图任务。',
  },
  INGEST_NO_CHUNKS: {
    stage: 'preflight',
    retryable: false,
    summary: '文档没有可提取的文本分块。',
    guidance: '确认文档已解析出文本内容并生成分块，再重新提交入图任务。',
  },
  INGEST_SOURCE_INTEGRITY_FAILED: {
    stage: 'source_validation',
    retryable: false,
    summary: '文档来源完整性校验失败。',
    guidance: '重新解析或重新上传文档，确认页面与分块完整后再提交入图任务。',
  },
  INGEST_SOURCE_SNAPSHOT_MISMATCH: {
    stage: 'source_validation',
    retryable: false,
    summary: '文档来源快照在任务排队后发生变化，旧任务不能继续使用当前文档。',
    guidance: '重新提交入图任务，使任务固定使用最新的文档来源快照。',
  },
  INGEST_SOURCE_SNAPSHOT_INVALID: {
    stage: 'source_validation',
    retryable: false,
    summary: '文档来源快照无效，无法继续当前入图任务。',
    guidance: '重新提交入图任务，并使用有效的当前来源快照。',
  },
  INGEST_EMBEDDING_CONFIG_CHANGED: {
    stage: 'configuration',
    retryable: false,
    summary: '嵌入配置在任务排队后发生变化。',
    guidance: '恢复原嵌入配置，或使用当前配置重新提交入图任务。',
  },
  INGEST_EMBEDDING_PROFILE_CONFLICT: {
    stage: 'configuration',
    retryable: false,
    summary: '图谱范围已绑定不同的嵌入模型或维度。',
    guidance: '新建图谱范围，或重建现有图谱后再调整嵌入配置。',
  },
  INGEST_VECTOR_DIMENSION_MISMATCH: {
    stage: 'configuration',
    retryable: false,
    summary: '图谱范围中存在维度不兼容的向量。',
    guidance: '新建图谱范围，或使用当前嵌入模型重建现有图谱后再提交入图任务。',
  },
  INGEST_EXTRACTION_PROFILE_INVALID: {
    stage: 'configuration',
    retryable: false,
    summary: '图谱抽取配置无效或在任务排队后发生变化。',
    guidance: '为当前已固定的图谱抽取配置重新创建入图任务，或恢复原抽取配置。',
  },
  INGEST_PROVENANCE_CONFLICT: {
    stage: 'provenance',
    retryable: false,
    summary: '已有图谱事实的内容、来源或范围与当前分块冲突。',
    guidance: '新建图谱范围，或先显式替代或退役旧图谱事实后再重新入图该分块。',
  },
  INGEST_GRAPH_STATE_AMBIGUOUS: {
    stage: 'graph_verification',
    retryable: false,
    summary: '无法验证上次图谱写入是否完成，已停止自动重复抽取。',
    guidance: '检查该图谱范围和该文档的既有 episode 与事实，解决状态冲突或改用新图谱范围后再重试。',
  },
  INGEST_MODEL_REFUSED: {
    stage: 'extraction',
    retryable: false,
    summary: '配置的模型拒绝处理该文档分块。',
    guidance: '检查分块内容和模型安全设置，或更换模型后重新提交。',
  },
  INGEST_MODEL_RESPONSE_INVALID: {
    stage: 'validation',
    retryable: false,
    summary: '模型返回结构不符合抽取 schema 要求。',
    guidance: '确认所配置模型支持 JSON 结构化输出和当前抽取 schema，调整模型或图谱抽取配置后重新提交。',
  },
  INGEST_MODEL_RESPONSE_NOT_JSON: {
    stage: 'validation',
    retryable: false,
    summary: '模型未返回有效的 JSON 抽取结果。',
    guidance: '确认所配置模型支持该抽取提示的 JSON 输出，或更换兼容模型后重新提交。',
  },
  INGEST_VALIDATION_FAILED: {
    stage: 'validation',
    retryable: false,
    summary: '入图输入或模型输出未通过校验。',
    guidance: '检查图谱抽取配置、模型输出格式与文档元数据后重新提交入图任务。',
  },
  INGEST_MODEL_EMPTY_RESPONSE: {
    stage: 'extraction',
    retryable: true,
    summary: '配置的模型返回了空响应。',
    guidance: '任务会自动进行有界重试；若持续失败，请检查模型服务可用性与输出 token 上限后重新提交。',
  },
  INGEST_MODEL_RATE_LIMITED: {
    stage: 'extraction',
    retryable: true,
    summary: '模型服务触发限流。',
    guidance: '任务会自动退避重试；若持续限流，请检查模型服务配额后重新提交。',
  },
  INGEST_MODEL_AUTH_FAILED: {
    stage: 'extraction',
    retryable: false,
    summary: '模型服务拒绝了当前凭据。',
    guidance: '检查模型 API Key、服务地址和模型访问权限后重新提交。',
  },
  INGEST_MODEL_REQUEST_REJECTED: {
    stage: 'extraction',
    retryable: false,
    summary: '模型服务拒绝了本次请求。',
    guidance: '检查模型 ID、请求限制与结构化输出设置后重新提交。',
  },
  INGEST_MODEL_UNAVAILABLE: {
    stage: 'extraction',
    retryable: true,
    summary: '模型服务暂时不可用。',
    guidance: '任务会自动退避重试；若服务持续不可用，请检查模型服务后重新提交。',
  },
  INGEST_GRAPH_WRITE_FAILED: {
    stage: 'graph_write',
    retryable: true,
    summary: '向图谱写入抽取结果失败。',
    guidance: '任务会自动重试；若图谱服务持续不可用，请检查图谱连接后重新提交。',
  },
  INGEST_CHUNK_FAILED: {
    stage: 'chunk_ingestion',
    retryable: true,
    summary: '处理文档分块时入图失败。',
    guidance: '任务会自动重试；若持续失败，请查看该任务的处理记录日志并检查模型与图谱服务。',
  },
}

function safeIdentifier(value) {
  if (typeof value !== 'string') return ''
  const trimmed = value.trim()
  return SAFE_IDENTIFIER.test(trimmed) ? trimmed : ''
}

function safePage(value) {
  return Number.isInteger(value) && value >= 1 ? value : null
}

function stageLabelFor(stage) {
  return INGESTION_STAGE_LABELS[stage] ?? '入图处理'
}

function finalizeDiagnostic({
  code,
  stage,
  retryable,
  documentId = '',
  chunkId = '',
  pageStart = null,
  pageEnd = null,
}) {
  if (!SAFE_CODE.test(code)) return null
  const catalog = INGESTION_CODE_CATALOG[code] ?? null
  const resolvedStage = catalog?.stage ?? (typeof stage === 'string' && INGESTION_STAGE_LABELS[stage] ? stage : 'validation')
  const resolvedRetryable = typeof retryable === 'boolean' ? retryable : Boolean(catalog?.retryable)
  const resolvedSummary = catalog?.summary ?? '图谱入图失败，服务端返回了未分类的错误码。'
  const resolvedGuidance = catalog?.guidance ?? '请查看处理记录日志确认失败阶段，检查模型与图谱服务后重新提交入图任务。'
  let start = safePage(pageStart)
  let end = safePage(pageEnd)
  if (start === null || end === null || end < start) {
    start = null
    end = null
  }
  return {
    code,
    stage: resolvedStage,
    stageLabel: stageLabelFor(resolvedStage),
    retryable: resolvedRetryable,
    retryLabel: resolvedRetryable ? '可重试的临时失败' : '确定性失败，不会自动重试',
    summary: resolvedSummary,
    guidance: resolvedGuidance,
    documentId: safeIdentifier(documentId),
    chunkId: safeIdentifier(chunkId),
    pageStart: start,
    pageEnd: end,
    knownCode: Boolean(catalog),
  }
}

export function normalizeIngestionDiagnostic(value, fallback = {}) {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return null
  return finalizeDiagnostic({
    code: typeof value.code === 'string' ? value.code : '',
    stage: value.stage,
    retryable: typeof value.retryable === 'boolean' ? value.retryable : undefined,
    documentId: value.document_id ?? value.documentId ?? fallback.documentId,
    chunkId: value.chunk_id ?? value.chunkId ?? fallback.chunkId,
    pageStart: value.page_start ?? value.pageStart ?? fallback.pageStart,
    pageEnd: value.page_end ?? value.pageEnd ?? fallback.pageEnd,
  })
}

export function parseIngestionErrorText(text) {
  if (typeof text !== 'string') return null
  const match = text.trim().match(
    /^Graphiti ingestion failed \[([A-Z0-9_]+)\] \(([^)]*)\): (.*?)(?: Guidance: (.*))?$/,
  )
  if (!match) return null
  const metadata = {}
  for (const entry of match[2].split(';')) {
    const separator = entry.indexOf('=')
    if (separator <= 0) continue
    metadata[entry.slice(0, separator).trim()] = entry.slice(separator + 1).trim()
  }
  const pages = metadata.pages?.match(/^(\d+)-(\d+)$/)
  return finalizeDiagnostic({
    code: match[1],
    stage: metadata.stage,
    retryable: metadata.retryable === 'yes' ? true : metadata.retryable === 'no' ? false : undefined,
    documentId: metadata.document,
    chunkId: metadata.chunk,
    pageStart: pages ? Number(pages[1]) : null,
    pageEnd: pages ? Number(pages[2]) : null,
  })
}

export function resolveIngestionDiagnostic({ document = null, job = null } = {}) {
  const documentId = job?.document_id || document?.document_id || ''
  const fromJobError = parseIngestionErrorText(job?.error || '')
  if (fromJobError) {
    return finalizeDiagnostic({
      code: fromJobError.code,
      stage: fromJobError.stage,
      retryable: fromJobError.retryable,
      documentId: fromJobError.documentId || documentId,
      chunkId: fromJobError.chunkId,
      pageStart: fromJobError.pageStart,
      pageEnd: fromJobError.pageEnd,
    })
  }
  const fromDocument = normalizeIngestionDiagnostic(document?.ingest_diagnostic, { documentId })
  if (fromDocument) return fromDocument
  const fromDocumentError = parseIngestionErrorText(document?.ingest_error || '')
  if (!fromDocumentError) return null
  return finalizeDiagnostic({
    code: fromDocumentError.code,
    stage: fromDocumentError.stage,
    retryable: fromDocumentError.retryable,
    documentId: fromDocumentError.documentId || documentId,
    chunkId: fromDocumentError.chunkId,
    pageStart: fromDocumentError.pageStart,
    pageEnd: fromDocumentError.pageEnd,
  })
}

export function formatIngestionDiagnosticCopyText(diagnostic, context = {}) {
  if (!diagnostic) return ''
  const lines = [
    '图谱入库失败诊断',
    `错误码: ${diagnostic.code}`,
    `失败阶段: ${diagnostic.stageLabel} (${diagnostic.stage})`,
    `重试分类: ${diagnostic.retryLabel}`,
  ]
  const documentId = safeIdentifier(context.documentId) || diagnostic.documentId
  const chunkId = safeIdentifier(context.chunkId) || diagnostic.chunkId
  const jobId = safeIdentifier(context.jobId)
  if (documentId) lines.push(`文档: ${documentId}`)
  if (chunkId) lines.push(`分块: ${chunkId}`)
  if (diagnostic.pageStart !== null && diagnostic.pageEnd !== null) {
    lines.push(`页码: 第 ${diagnostic.pageStart}-${diagnostic.pageEnd} 页`)
  }
  if (jobId) lines.push(`作业: ${jobId}`)
  lines.push(`摘要: ${diagnostic.summary}`)
  lines.push(`处理建议: ${diagnostic.guidance}`)
  return lines.join('\n')
}
