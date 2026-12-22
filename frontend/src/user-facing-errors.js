import {
  normalizeIngestionDiagnostic,
  parseIngestionErrorText,
  resolveIngestionDiagnostic,
} from './ingestion-diagnostics.js'

const LOGIN_CREDENTIALS_MESSAGE =
  '用户名或密码不正确，请检查后重试；如多次失败，请稍后再试或联系管理员。'
const LOGIN_INVALID_INPUT_MESSAGE = '登录信息格式无效，请检查用户名和密码后重试。'
const LOGIN_FORBIDDEN_MESSAGE = '当前账号无法登录，请联系管理员确认账号状态。'
const LOGIN_RATE_LIMIT_MESSAGE = '登录尝试过于频繁，请稍后重试。'
const LOGIN_SERVICE_MESSAGE = '登录服务暂时不可用，请稍后重试；如持续失败，请联系管理员。'
const LOGIN_NETWORK_MESSAGE = '无法连接登录服务，请检查网络后重试。'
const LOGIN_FALLBACK_MESSAGE = '登录失败，请稍后重试；如仍无法登录，请联系管理员。'
const SESSION_INVALID_MESSAGE = '登录状态已失效，请重新登录。'
const SESSION_SERVICE_MESSAGE = '登录验证服务暂时不可用，请稍后重试，或重新登录。'
const SESSION_NETWORK_MESSAGE = '无法连接登录验证服务，请检查网络后重试，或重新登录。'
const SESSION_UNKNOWN_MESSAGE = '暂时无法验证登录状态，请稍后重试，或重新登录。'

const EXPORT_SCOPE_WARNING_TEXT = '仅统计当前账号可访问范围内已批准的样本。'
const EXPORT_CODE_VERSION_WARNING_TEXT =
  '生产环境尚未配置明确的代码版本（BUSINESS_CODE_VERSION 或 VCS_REF），正式导出会被拒绝；请联系管理员配置实际发布版本后重新预检。'
const EXPORT_THINK_WARNING_TEXT = '当前输出设置会省略该样本的 think 字段。'
const EXPORT_ESTIMATE_WARNING_TEXT =
  '预计产物体积可能超过单次导出上限。ZIP/Parquet 等容器格式按单样本分别估算，可能高估共享容器；实际导出会重新测量真实产物并以其为准，如仍超限请减少样本或更换格式。'
const EXPORT_UNKNOWN_WARNING_TEXT =
  '预检返回了未识别的提醒，请检查筛选条件或样本状态后重新运行预检；如仍无法判断，请联系管理员。'
const EXPORT_FALLBACK_SAMPLE_ERROR_TEXT =
  '该样本未通过导出预检校验，请修复样本来源、审核状态或格式问题后重新运行预检；如无法判断，请联系管理员。'
const EXPORT_FALLBACK_SAMPLE_WARNING_TEXT =
  '该样本存在未识别的预检提醒，请检查样本内容或导出设置后重新运行预检。'

const EXPORT_WARNING_TEXTS = new Map([
  [
    "only approved samples within the caller's accessible scopes are considered.",
    EXPORT_SCOPE_WARNING_TEXT,
  ],
  [
    'production code version must be explicitly configured and cannot be unknown',
    EXPORT_CODE_VERSION_WARNING_TEXT,
  ],
  [
    "configured output omits this sample's think field.",
    EXPORT_THINK_WARNING_TEXT,
  ],
])

const INGESTION_FALLBACK_MESSAGE =
  '图谱入库失败：请查看文档详情或处理记录中的诊断，确认原因后重试。'

function responseStatus(error) {
  return Number.isInteger(error?.status) ? error.status : null
}

function errorMessage(error) {
  return typeof error?.message === 'string' ? error.message : ''
}

function normalizeLegacyMessage(value) {
  if (typeof value !== 'string') return ''
  return value
    .replace(/[\u2018\u2019]/g, "'")
    .trim()
    .replace(/\s+/g, ' ')
}

function isNetworkFailure(error) {
  if (responseStatus(error) !== null) return false
  if (error?.name === 'TypeError') return true
  return /fetch|network|connection|offline|timeout/i.test(errorMessage(error))
}

function formatDiagnosticText(diagnostic) {
  const summary = String(diagnostic?.summary ?? '').trim()
  const guidance = String(diagnostic?.guidance ?? '').trim()
  if (!summary) return guidance
  if (!guidance) return summary
  return /[。！？；.!?;:]$/.test(summary) ? `${summary}${guidance}` : `${summary} ${guidance}`
}

function warningTextForCode(code) {
  const normalized = typeof code === 'string' ? code.trim().toUpperCase() : ''
  if (!normalized) return ''
  if (
    normalized.includes('CODE_VERSION')
    || (normalized.includes('PRODUCTION') && normalized.includes('VERSION'))
  ) {
    return EXPORT_CODE_VERSION_WARNING_TEXT
  }
  if (
    normalized.includes('THINK')
    && (normalized.includes('OMIT') || normalized.includes('MISSING') || normalized.includes('SKIP'))
  ) {
    return EXPORT_THINK_WARNING_TEXT
  }
  if (
    normalized.includes('SCOPE')
    && (
      normalized.includes('APPROVED')
      || normalized.includes('CALLER')
      || normalized.includes('ACCESS')
    )
  ) {
    return EXPORT_SCOPE_WARNING_TEXT
  }
  if (normalized.includes('DISABLED_SOURCE')) {
    return '样本引用了已禁用导出的来源文档；请检查文档导出策略或调整筛选范围后重新预检。'
  }
  return ''
}

function stableWarningFields(value, fallbackCode = '') {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    return { code: fallbackCode, message: value }
  }
  return {
    code: value.reason_code ?? value.warning_code ?? value.code ?? fallbackCode,
    message: value.message ?? value.detail ?? value.text ?? '',
  }
}

function formatExportSampleIssueMessage(value, kind = 'error', reasonCode = '') {
  const { code, message } = stableWarningFields(value, reasonCode)
  const codeText = warningTextForCode(code)
  if (codeText) return codeText

  const normalized = normalizeLegacyMessage(message)
  const lower = normalized.toLowerCase()
  if (lower.includes('production code version must be explicitly configured')) {
    return EXPORT_CODE_VERSION_WARNING_TEXT
  }
  if (lower.includes("configured output omits this sample's think field")) {
    return EXPORT_THINK_WARNING_TEXT
  }
  if (
    lower.startsWith('disabled export source documents:')
    || lower.startsWith('dataset export references disabled source documents:')
  ) {
    return '样本引用了已禁用导出的来源文档；请检查文档导出策略或调整筛选范围后重新预检。'
  }
  if (
    lower.startsWith('graph relation ')
    || lower.includes('sample graph edge')
    || lower.includes('sample graph edge verification failed')
  ) {
    return '图谱关系证据未通过校验；请检查关系来源证据或复核状态后重新运行预检，或调整筛选范围。'
  }
  if (
    lower.startsWith('stage source')
    || lower.startsWith('stage_sources')
    || lower.startsWith('generation stage ')
    || lower.startsWith('sample graph_version')
    || lower.startsWith('sample prompt_version')
    || lower.startsWith('sample think field')
    || lower.startsWith('sample metadata')
  ) {
    return '样本的生成阶段溯源信息与任务或输出配置不一致；请重新生成样本或检查任务配置后重新运行预检。'
  }
  if (lower.startsWith('teacher_scoring')) {
    return '教师评分证据校验未通过；请重新评分或检查样本证据后重新运行预检。'
  }
  if (lower.startsWith('sample ') || lower.startsWith('scenario snapshot ')) {
    return '样本与任务、场景快照、来源或导出筛选范围不一致；请刷新样本并重新运行预检。'
  }
  if (
    lower.startsWith('chosen and rejected')
    || lower.startsWith('dpo preference')
    || lower.startsWith('teacher-scored completion')
  ) {
    return '偏好样本校验未通过；请检查人工偏好对、教师评分候选和审核原因后重新运行预检。'
  }
  if (lower.startsWith('export sample validation failed')) {
    return '样本未通过导出格式校验；请检查样本字段、格式配置后重新运行预检。'
  }
  if (lower.startsWith('export source provenance bindings')) {
    return '导出样本的来源绑定无法验证；请刷新样本和文档后重新运行预检，如仍失败请联系管理员。'
  }
  if (lower === 'no approved samples match the export filter') {
    return '当前筛选范围内没有已批准样本；请先完成样本审核批准或调整筛选范围后重试。'
  }
  return kind === 'warning'
    ? EXPORT_FALLBACK_SAMPLE_WARNING_TEXT
    : EXPORT_FALLBACK_SAMPLE_ERROR_TEXT
}

export function formatLoginFailure(error) {
  if (error?.name === 'TimeoutError') return '登录请求超时，请检查网络后重试。'
  const status = responseStatus(error)
  if (status === 401) return LOGIN_CREDENTIALS_MESSAGE
  if (status === 400 || status === 422) return LOGIN_INVALID_INPUT_MESSAGE
  if (status === 403) return LOGIN_FORBIDDEN_MESSAGE
  if (status === 429) return LOGIN_RATE_LIMIT_MESSAGE
  if (status !== null && status >= 500) return LOGIN_SERVICE_MESSAGE
  if (isNetworkFailure(error)) return LOGIN_NETWORK_MESSAGE
  return LOGIN_FALLBACK_MESSAGE
}

export function isSessionCredentialRejection(error) {
  const status = responseStatus(error)
  return status === 401 || status === 403
}

export function formatSessionVerificationFailure(error) {
  if (error?.name === 'TimeoutError') return '验证登录状态超时，请重试。'
  const status = responseStatus(error)
  if (status === 401 || status === 403) return SESSION_INVALID_MESSAGE
  if (status !== null && status >= 500) return SESSION_SERVICE_MESSAGE
  if (isNetworkFailure(error)) return SESSION_NETWORK_MESSAGE
  return SESSION_UNKNOWN_MESSAGE
}

export function formatExportPreviewWarning(value, fallbackCode = '') {
  const { code, message } = stableWarningFields(value, fallbackCode)
  const codeText = warningTextForCode(code)
  if (codeText) return codeText

  const normalized = normalizeLegacyMessage(message)
  if (!normalized) return EXPORT_UNKNOWN_WARNING_TEXT
  const lower = normalized.toLowerCase()
  const known = EXPORT_WARNING_TEXTS.get(lower)
  if (known) return known
  if (lower.includes('production code version must be explicitly configured')) {
    return EXPORT_CODE_VERSION_WARNING_TEXT
  }
  if (lower.includes('only approved samples within the caller')) {
    return EXPORT_SCOPE_WARNING_TEXT
  }
  if (lower.includes("configured output omits this sample's think field")) {
    return EXPORT_THINK_WARNING_TEXT
  }
  if (lower.includes('estimated artifact exceeds the export byte limit')) {
    return EXPORT_ESTIMATE_WARNING_TEXT
  }
  return EXPORT_UNKNOWN_WARNING_TEXT
}

export function formatExportPreviewWarnings(warnings, warningCodes = []) {
  if (!Array.isArray(warnings)) return []
  const codes = Array.isArray(warningCodes) ? warningCodes : []
  return warnings.flatMap((warning, index) => {
    const structured = warning && typeof warning === 'object' && !Array.isArray(warning)
    const nonemptyText = typeof warning === 'string' && warning.trim() !== ''
    return structured || nonemptyText ? [formatExportPreviewWarning(warning, codes[index])] : []
  })
}

export function formatExportSampleIssue(issue) {
  if (!issue || typeof issue !== 'object' || Array.isArray(issue)) {
    return { sample_id: '', errors: [], warnings: [] }
  }
  const errorCodes = Array.isArray(issue.error_codes) ? issue.error_codes : []
  const warningCodes = Array.isArray(issue.warning_codes) ? issue.warning_codes : []
  return {
    sample_id: typeof issue.sample_id === 'string' ? issue.sample_id : '',
    errors: (Array.isArray(issue.errors) ? issue.errors : []).map((error, index) => (
      formatExportSampleIssueMessage(error, 'error', errorCodes[index])
    )),
    warnings: (Array.isArray(issue.warnings) ? issue.warnings : []).map((warning, index) => (
      formatExportSampleIssueMessage(warning, 'warning', warningCodes[index])
    )),
  }
}

export function formatExportPreparationFailure(error) {
  const message = errorMessage(error).trim()
  if (message === '场景快照筛选值无效' || message === '场景快照版本无效') return message
  return formatExportFailure(error, 'preview')
}

export function formatExportFailure(error, operation = 'export') {
  if (error?.name === 'TimeoutError') {
    return operation === 'preview'
      ? '导出预检超时，请稍后重试。'
      : '导出请求超时，服务端可能已生成导出，请刷新导出历史确认后再操作。'
  }
  const status = responseStatus(error)
  const normalized = normalizeLegacyMessage(errorMessage(error))
  const lower = normalized.toLowerCase()
  if (lower.includes('production code version must be explicitly configured')) {
    return '生产环境尚未配置明确的代码版本（BUSINESS_CODE_VERSION 或 VCS_REF），无法继续导出；请联系管理员配置实际发布版本后重新运行预检。'
  }
  if (
    lower.includes('parquet')
    && (lower.includes('unavailable') || lower.includes('dependency') || lower.includes('pyarrow'))
  ) {
    return '当前环境缺少 Parquet 导出或校验依赖，请改用 JSONL/ZIP 格式，或联系管理员安装依赖后重试。'
  }
  if (lower === 'no approved samples match the export filter') {
    return '当前筛选范围内没有已批准样本，无法导出；请先完成样本审核批准或调整筛选范围。'
  }
  if (lower.startsWith('export sample validation failed')) {
    return '部分样本未通过导出校验，请查看预检结果并修复问题后重试。'
  }
  if (lower === 'export source provenance bindings could not be verified') {
    return '导出样本的来源或任务绑定无法验证，请刷新样本后重新运行预检；如仍失败，请联系管理员。'
  }
  if (
    lower.startsWith('disabled export source documents:')
    || lower.startsWith('dataset export references disabled source documents:')
  ) {
    return '导出引用了已禁用导出的来源文档，请检查来源导出策略或调整筛选范围后重试。'
  }
  if (lower === 'dataset export has been revoked') {
    return '该导出已被撤销，无法继续下载；请重新运行预检并生成新的导出。'
  }
  if (lower === 'dataset export has expired') {
    return '该导出已过期，无法继续下载；请重新运行预检并生成新的导出。'
  }
  if (lower === 'dataset export not found') {
    return '未找到该导出记录，请刷新导出历史后重试。'
  }
  if (lower === 'dataset export integrity check failed') {
    return '导出文件完整性校验失败，请重新生成导出；如持续失败，请联系管理员。'
  }

  const preview = operation === 'preview'
  const service = preview ? '导出预检服务' : '导出服务'
  if (status === 401) return '登录状态已失效，请重新登录后重试。'
  if (status === 403) {
    return preview
      ? '当前账号无权对该筛选执行导出预检，请调整筛选范围或联系管理员。'
      : '当前账号无权执行该导出操作，请调整筛选范围或联系管理员。'
  }
  if (status === 404) {
    return preview
      ? '导出预检所需的资源不存在或已变更，请刷新样本与文档后重试。'
      : '未找到导出所需的资源，请刷新样本、文档或导出历史后重试。'
  }
  if (status === 409) {
    return '当前筛选的数据已变化、来源存在冲突或导出条件不再满足，请刷新样本并重新预检后重试。'
  }
  if (status === 422) {
    return preview
      ? '导出预检请求或样本校验未通过，请检查筛选条件和样本状态后重试。'
      : '导出请求或样本校验未通过，请查看预检结果并修复问题后重试。'
  }
  if (status === 429) return '导出请求过于频繁，请稍后重试。'
  if (status === 501) {
    return '服务端缺少导出所需可选依赖，请改用兼容格式或联系管理员安装依赖后重试。'
  }
  if (status !== null && status >= 500) {
    return `${service}暂时不可用，请稍后重试；如持续失败，请联系管理员。`
  }
  if (isNetworkFailure(error)) return `无法连接${service}，请检查网络后重试。`
  return preview
    ? '导出预检失败，请稍后重试；如持续失败，请联系管理员并查看服务端日志。'
    : '导出失败，请稍后重试；如持续失败，请联系管理员并查看服务端日志。'
}

export function formatIngestionFailureToast(job) {
  const diagnostic = resolveIngestionDiagnostic({ job })
  if (diagnostic) return `图谱入库失败：${formatDiagnosticText(diagnostic)}`
  return INGESTION_FALLBACK_MESSAGE
}

export function formatIngestionSubmitFailure(error) {
  if (error?.name === 'TimeoutError') {
    return '图谱入库提交超时，服务端可能已受理，请刷新处理记录确认后再提交。'
  }
  const structured = normalizeIngestionDiagnostic(
    error?.ingestion_diagnostic ?? error?.diagnostic,
  )
  if (structured) return `图谱入库失败：${formatDiagnosticText(structured)}`

  const parsed = parseIngestionErrorText(errorMessage(error))
  if (parsed) return `图谱入库失败：${formatDiagnosticText(parsed)}`

  const status = responseStatus(error)
  const normalized = normalizeLegacyMessage(errorMessage(error)).toLowerCase()
  if (normalized.includes('no extractable text chunks')) {
    return '图谱入库失败：文档没有可提取的文本分块，请先确认文档解析结果或分块配置后重试。'
  }
  if (normalized.includes('source structure is incomplete')) {
    return '图谱入库失败：文档页码结构不完整，请先重新解析并补齐页面结构后重试。'
  }
  if (
    normalized.includes('pages still need ocr or image review')
    || normalized.includes('allow_unresolved_pages')
  ) {
    return '图谱入库失败：文档仍有待识别页面，请先完成页面识别，或确认仅使用已提取文本继续入图后重试。'
  }
  if (status === 401) {
    return '图谱入库失败：登录状态已失效，请重新登录后再提交入图任务。'
  }
  if (status === 403) {
    return '图谱入库失败：当前账号无权对该文档提交入图任务，请联系管理员分配对应语料库和图谱范围。'
  }
  if (status === 404) {
    return '图谱入库失败：未找到该文档，可能已被删除；请刷新文档列表后重新提交入图任务。'
  }
  if (status === 409) {
    return '图谱入库失败：文档当前状态或来源信息不允许开始入图，请刷新文档列表并确认文档状态后重试。'
  }
  if (status === 422) {
    return '图谱入库失败：文档当前不满足入图条件，请确认解析结果、来源完整性和分块配置后重试。'
  }
  if (status === 429) {
    return '图谱入库失败：入图请求过于频繁，请稍后重试。'
  }
  if (status !== null && status >= 500) {
    return '图谱入库失败：入图服务暂时不可用，请稍后重试；如持续失败，请联系管理员。'
  }
  if (isNetworkFailure(error)) {
    return '图谱入库失败：无法连接入图服务，请检查网络后重试。'
  }
  return '图谱入库失败：请稍后重试；如持续失败，请查看文档详情或处理记录中的诊断，或联系管理员。'
}
