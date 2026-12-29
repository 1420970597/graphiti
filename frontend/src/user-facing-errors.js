import {
  INGESTION_STAGE_LABELS,
  normalizeIngestionDiagnostic,
  parseIngestionErrorText,
  resolveIngestionDiagnostic,
} from './ingestion-diagnostics.js'

const USER_FACING_ERROR_FALLBACK =
  '操作失败，请稍后重试；如持续失败，请联系管理员并查看服务端日志。'
const UNKNOWN_STATUS_LABEL = '状态待确认'
const UNKNOWN_STAGE_LABEL = '阶段待确认'

export const USER_FACING_STATUS_LABELS = {
  draft: '草稿',
  in_review: '待审核',
  needs_review: '待审核',
  approved: '已通过',
  rejected: '已拒绝',
  supported: '证据支持',
  partially_supported: '部分支持',
  unsupported: '证据不支持',
  stale_review: '证据已变化',
  queued: '排队中',
  retry_wait: '等待重试',
  running: '处理中',
  succeeded: '已完成',
  question_generation: '生成问题',
  think_generation: '生成思维过程',
  answer_generation: '生成答案',
  scoring: '教师评分',
  review: '待审核',
  parsing: '解析文档',
  ingesting: '写入图谱',
  cancelled: '已取消',
  published: '已发布',
  inactive: '已停用',
  completed: '已完成',
  processing: '处理中',
  failed: '处理失败',
  parsed: '待入图谱',
  not_started: '待入图谱',
  not_required: '无需 OCR',
  pending: '待 OCR',
  unresolved: '待识别',
  not_applicable: '无图像内容',
  ingested: '已写入',
  skipped_already_ingested: '已存在，跳过',
  claimed: '已领取',
  enqueued: '已排队',
  lease_reclaimed: '已恢复',
  retry_scheduled: '等待重试',
}

export const USER_FACING_STAGE_LABELS = {
  ...INGESTION_STAGE_LABELS,
  queued: '等待工作进程领取',
  retry_wait: '等待自动重试',
  document_ingestion: '写入图谱',
  ingesting: '写入图谱',
  parsing: '解析文档',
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
  scoring: '教师评分',
  sample_persistence: '样本入库',
  failed: '处理失败',
  cancelled: '已取消',
  succeeded: '已完成',
  idle: '空闲',
  running: '处理中',
}

const KNOWN_ERROR_PATTERNS = [
  [/username or password is invalid/i, '用户名或密码不正确，请检查后重试。'],
  [/too many login attempts|too many requests|rate[- ]?limit/i, '操作过于频繁，请稍后重试。'],
  [/current password is (?:invalid|incorrect)/i, '当前密码不正确，请重新输入。'],
  [
    /business session is invalid or expired|business login required|session is invalid|login required/i,
    '登录状态已失效，请重新登录后重试。',
  ],
  [/business csrf validation failed|csrf/i, '页面安全校验已失效，请刷新页面后重试。'],
  [/invalid authentication request/i, '登录信息格式无效，请检查用户名和密码后重试。'],
  [
    /business api role configuration is invalid/i,
    '系统角色配置无效，请联系管理员检查权限配置。',
  ],
  [
    /business audit record could not be persisted/i,
    '服务暂时不可用，无法保存操作记录，请稍后重试；如持续失败，请联系管理员。',
  ],
  [
    /insufficient business role|permission denied|not authorized|forbidden/i,
    '当前账号无权执行该操作，请联系管理员确认权限。',
  ],
  [
    /scope is not assigned|outside (?:your|this) (?:graph )?scope/i,
    '当前账号无权访问该范围，请联系管理员分配对应语料库和图谱范围。',
  ],
  [/username already exists/i, '用户名已存在，请更换用户名后重试。'],
  [/user not found/i, '未找到该用户，可能已被删除；请刷新用户列表后重试。'],
  [/session not found/i, '未找到该会话，可能已过期或被撤销；请刷新会话列表后重试。'],
  [
    /password must be between 12 and 1024 characters/i,
    '新密码长度必须为 12 至 1024 个字符。',
  ],
  [
    /password must not be a published example placeholder/i,
    '密码不能使用示例占位值，请设置新的密码。',
  ],
  [/password must contain only valid unicode text/i, '密码包含无效字符，请重新输入。'],
  [/username must /i, '用户名格式无效，请检查用户名后重试。'],
  [/^password must /i, '密码格式无效，请检查密码后重试。'],
  [/at least one role is required/i, '至少需要选择一个角色。'],
  [
    /the last active system administrator cannot be removed/i,
    '不能移除最后一个启用的系统管理员。',
  ],
  [
    /user update contains unsupported or missing fields/i,
    '用户更新信息无效，请刷新用户列表后重试。',
  ],
  [
    /password, roles, and is_active cannot be null/i,
    '密码、角色和启用状态不能为空。',
  ],
  [/scenario_review_separation cannot be null/i, '场景审核四眼原则设置不能为空。'],
  [/export_download_validity_days cannot be null/i, '导出下载有效期设置不能为空。'],
  [
    /a review note is required when rejecting a scenario template/i,
    '拒绝场景版本时必须填写审核理由。',
  ],
  [
    /a review note is required when rejecting a generation template/i,
    '拒绝生成模板版本时必须填写审核意见。',
  ],
  [
    /use the submission and review operations for this template state/i,
    '当前模板状态不允许该操作，请刷新后重试。',
  ],
  [/scenario template already exists/i, '场景模板名称或标识已存在，请更换后重试。'],
  [/generation template already exists/i, '生成模板名称或标识已存在，请更换后重试。'],
  [
    /scenario template not found/i,
    '未找到该场景模板，可能已被删除；请刷新场景列表后重试。',
  ],
  [
    /scenario template version not found/i,
    '未找到该场景模板版本，请刷新场景列表后重试。',
  ],
  [
    /generation template version not found/i,
    '未找到该生成模板版本，请刷新模板列表后重试。',
  ],
  [
    /generation template not found/i,
    '未找到该生成模板，可能已被删除；请刷新模板列表后重试。',
  ],
  [
    /scenario snapshot not found/i,
    '未找到该场景快照，可能已被删除；请刷新后重试。',
  ],
  [/scenario instance not found/i, '未找到该场景实例，请刷新后重试。'],
  [/dataset task not found/i, '未找到该生成任务，请刷新任务列表后重试。'],
  [/job not found/i, '未找到该后台任务，请刷新任务列表后重试。'],
  [
    /template_id cannot be changed when creating a template version/i,
    '创建新版本时不能修改模板标识，请刷新后重试。',
  ],
  [
    /template_kind cannot be changed when creating a generation template version/i,
    '创建新版本时不能修改模板类型，请刷新后重试。',
  ],
  [
    /scenario template changed from version/i,
    '场景模板已被其他操作更新，请刷新场景列表后重试。',
  ],
  [
    /generation template changed from version/i,
    '生成模板已被其他操作更新，请刷新模板列表后重试。',
  ],
  [
    /cannot transition scenario template from/i,
    '当前场景模板状态不允许该操作，请刷新场景列表后重试。',
  ],
  [
    /cannot transition generation template from/i,
    '当前生成模板状态不允许该操作，请刷新模板列表后重试。',
  ],
  [
    /scenario template submission has no trusted submitter record/i,
    '该场景版本缺少可信提交记录，请由数据管理员重新提交审核。',
  ],
  [
    /scenario template review separation is enabled/i,
    '已开启四眼原则：提交人不能审核自己提交的场景版本，请由其他审核人处理。',
  ],
  [
    /scenario template (?:submission|review) requires a stable authenticated user id/i,
    '当前账号身份信息不完整，无法完成场景审核，请重新登录或联系管理员。',
  ],
  [
    /generation template submission has no trusted submitter record/i,
    '该生成模板版本缺少可信提交记录，请由数据管理员重新提交审核。',
  ],
  [
    /generation template review separation/i,
    '已开启四眼原则：提交人不能审核自己提交的生成模板版本，请由其他审核人处理。',
  ],
  [
    /generation template (?:submission|review) requires a stable authenticated user id/i,
    '当前账号身份信息不完整，无法完成模板审核，请重新登录或联系管理员。',
  ],
  [
    /scenario instances require a published template version/i,
    '场景实例必须使用已发布的场景模板版本。',
  ],
  [
    /scenario override contains a non-editable field/i,
    '场景实例包含不可覆盖的字段，请检查后重试。',
  ],
  [
    /scenario instances with the same scenario_id must use the same graph scope/i,
    '同一场景实例必须使用相同的图谱范围。',
  ],
  [
    /scenario instances with the same scenario_id must use the same template version/i,
    '同一场景实例必须使用相同的模板版本。',
  ],
  [/instance template version does not match path/i, '实例模板版本与路径不一致，请刷新后重试。'],
  [
    /task graph scope must match a scenario snapshot with an assigned graph scope/i,
    '任务图谱范围必须与场景快照已分配的图谱范围一致。',
  ],
  [
    /task must reference an existing scenario snapshot/i,
    '任务必须引用已存在的场景快照，请刷新后重试。',
  ],
  [
    /scenario snapshot graph scope must match task graph scope/i,
    '场景快照的图谱范围与任务不一致，请重新选择场景快照。',
  ],
  [/task already has generated samples/i, '该任务已生成样本，不能重复生成。'],
  [
    /question_count must be at least the number of coverage goals/i,
    '问题数量必须不少于覆盖目标数量。',
  ],
  [/coverage goals must be unique/i, '覆盖目标不能重复。'],
  [
    /answer_template is required|answer_template must not be blank/i,
    '请填写答案模板及版本。',
  ],
  [
    /think_template is required|think_template must not be blank/i,
    '启用思维过程时必须填写思维过程模板及版本。',
  ],
  [
    /decision_chain_id and decision_chain_version must be paired/i,
    '决策链路 ID 与版本必须同时填写。',
  ],
  [
    /clarification_triggers require clarification_enabled|clarification_enabled requires output_mode multi_turn/i,
    '澄清触发规则必须在多轮模式并启用澄清开关时使用。',
  ],
  [
    /multi_turn_tools require configured multi_turn_steps/i,
    '配置模拟工具声明前必须先配置多轮步骤。',
  ],
  [
    /configured multi_turn_steps must end with an assistant step/i,
    '多轮步骤必须以 assistant 回合结尾。',
  ],
  [
    /configured system step is only allowed once at the start/i,
    'system 步骤只能配置在开头且仅一次。',
  ],
  [
    /document not found/i,
    '未找到该文档，可能已被删除；请刷新文档列表后重试。',
  ],
  [
    /document has no extractable text chunks/i,
    '文档没有可提取的文本分块，请确认解析结果或分块配置后重试。',
  ],
  [/page enrichment is only available for PDF files/i, '页面视觉识别仅支持 PDF 文档。'],
  [
    /page enrichment is only allowed before graph ingestion starts/i,
    '图谱入库开始后不能再进行页面视觉识别。',
  ],
  [
    /document ingestion is already in progress/i,
    '该文档正在入图，请等待当前任务完成或先取消任务。',
  ],
  [/LLM_MODEL_ID is required/i, '服务端尚未配置模型，请联系管理员配置后重试。'],
  [
    /provider configuration is invalid/i,
    '模型服务配置无效，请联系管理员检查配置后重试。',
  ],
  [
    /dataset export has been revoked/i,
    '该导出已被撤销，无法继续下载；请重新运行预检并生成新的导出。',
  ],
  [
    /dataset export has expired/i,
    '该导出已过期，无法继续下载；请重新运行预检并生成新的导出。',
  ],
  [/dataset export not found/i, '未找到该导出记录，请刷新导出历史后重试。'],
  [
    /dataset export integrity check failed/i,
    '导出文件完整性校验失败，请重新生成导出；如持续失败，请联系管理员。',
  ],
  [
    /no approved samples match the export filter/i,
    '当前筛选范围内没有已批准样本；请先完成样本审核批准或调整筛选范围。',
  ],
  [
    /only approved samples can be exported/i,
    '仅已批准样本可以导出，请先完成样本审核批准。',
  ],
  [
    /export sample validation failed/i,
    '部分样本未通过导出校验，请查看预检结果并修复问题后重试。',
  ],
  [
    /export source provenance bindings could not be verified/i,
    '导出样本的来源或任务绑定无法验证，请刷新样本后重新运行预检；如仍失败，请联系管理员。',
  ],
  [
    /export sample|dataset export references disabled source documents|disabled export source documents:/i,
    '导出引用了已禁用导出的来源文档，请检查来源导出策略或调整筛选范围后重试。',
  ],
  [
    /stored dataset samples exceed the export working set/i,
    '导出样本范围超出工作集上限，请联系管理员或收窄筛选范围后重试。',
  ],
  [
    /trainer-only projection exceeds the allowed artifact size/i,
    '仅训练列副本超过允许的产物大小上限，请减少样本或改用规范包后再试。',
  ],
  [
    /generated export failed validation|trainer-only projection failed/i,
    '生成的导出文件未通过校验，请重新运行预检或联系管理员。',
  ],
  [
    /production code version must be explicitly configured/i,
    '生产环境尚未配置明确的代码版本（BUSINESS_CODE_VERSION 或 VCS_REF），请联系管理员配置实际发布版本后重试。',
  ],
  [
    /parquet.*(?:unavailable|dependency|pyarrow)/i,
    '当前环境缺少 Parquet 导出或校验依赖，请改用 JSONL/ZIP 格式，或联系管理员安装依赖后重试。',
  ],
  [
    /document source changed/i,
    '文档来源已变化，无法登记删除请求；请刷新文档详情后重试。',
  ],
  [
    /stored document is inconsistent; reload the document before requesting deletion/i,
    '文档存储状态异常；请刷新文档详情后重试。',
  ],
  [
    /a different deletion request is already pending for this document/i,
    '该文档已有待处理的删除请求，无法重复登记；请刷新后查看当前请求状态。',
  ],
  [/source snapshot must be a lowercase sha-256/i, '当前来源版本无效，请刷新文档详情后重试。'],
  [/invalid deletion request/i, '删除请求内容无效，请检查填写原因后重试。'],
  [
    /page enrichment failed for page/i,
    '页面视觉识别失败，请稍后重试该页面。',
  ],
  [/page changed; retry enrichment/i, '页面内容已变化，请刷新后重试页面视觉识别。'],
  [/PDF page rendering failed/i, 'PDF 页面渲染失败，请稍后重试。'],
  [/PDF page not found/i, '未找到该 PDF 页面，请刷新后重试。'],
  [/page images are only available for PDF files/i, '仅 PDF 文档支持页面图像预览。'],
  [
    /task failed; retry the request or contact an administrator/i,
    '任务处理失败，请稍后重试；如持续失败，请联系管理员。',
  ],
  [
    /task failed while calling the configured graph or model service/i,
    '调用图谱或模型服务失败，请检查服务状态后重试。',
  ],
  [
    /the task request was rejected; verify the job configuration/i,
    '任务请求被拒绝，请检查任务配置后重试。',
  ],
  [
    /the model provider rejected the request credentials/i,
    '模型服务拒绝了当前凭据，请检查模型配置后重试。',
  ],
  [/the model provider rate-limited/i, '模型服务触发限流，请稍后重试。'],
  [/cancelled by user/i, '任务已被用户中止。'],
  [
    /document could not be parsed/i,
    '文档解析失败，请确认文件内容与格式匹配后重试。',
  ],
  [
    /supported formats are/i,
    '不支持该文档格式，请选择服务端支持的格式后重新上传。',
  ],
  [
    /file extension and PDF content do not match/i,
    '文件扩展名与 PDF 内容不一致，请确认文件类型后重试。',
  ],
  [
    /Idempotency-Key must contain/i,
    '请求重复标识格式无效，请刷新页面后重试。',
  ],
  [
    /provider configuration is (?:invalid|unverifiable|drift)/i,
    '模型服务配置无效或已变化，请联系管理员检查配置后重试。',
  ],
  [
    /graph episode (?:resolution|source) is unavailable/i,
    '来源片段归并记录暂不可用，请稍后重试。',
  ],
  [
    /relation correction is not allowed/i,
    '当前关系不允许执行该修订操作，请重新检索确认后重试。',
  ],
  [
    /sample revision|dataset sample stale|stale review/i,
    '样本内容或审核状态已变化，请刷新审核队列后重试。',
  ],
  [
    /scenario template status changed concurrently/i,
    '场景模板状态已被其他操作更新，请刷新后重试。',
  ],
  [
    /generation template status changed concurrently/i,
    '生成模板状态已被其他操作更新，请刷新后重试。',
  ],
  [/graph relation not found/i, '关系不存在或已不可访问，请重新检索。'],
  [/graph episode not found/i, '来源片段不存在或已不可访问，请重新检索。'],
  [
    /relation (?:correction|evidence) changed|relation changed since it was displayed|stale revision|refresh before/i,
    '关系修订或证据已变化，请重新检索刷新后再操作。',
  ],
  [/relation correction.*stale|correction.*stale/i, '关系修订已过期，请重新检索刷新后重试。'],
  [
    /relation has no complete verified evidence/i,
    '该关系缺少完整的已验证证据，无法复核或修订。',
  ],
  [
    /relation corrections are unavailable|relation correction could not be persisted/i,
    '修订服务暂不可用，请稍后重试。',
  ],
  [
    /graph search failed|graph search timed out|graph search capacity/i,
    '图谱服务暂不可用，请稍后重试。',
  ],
  [
    /dataset sample changed; reload before reviewing/i,
    '样本内容已变化，请刷新审核队列后重新确认。',
  ],
  [
    /sample scenario snapshot is invalid|sample scenario context is invalid/i,
    '样本的场景上下文无效，请刷新后重试。',
  ],
  [/dataset sample not found/i, '未找到该样本，可能已被删除；请刷新审核队列后重试。'],
  [
    /unexpected token|json\.parse|json parse|valid json|malformed json/i,
    'JSON 解析失败，请检查填写内容格式后重试。',
  ],
]

function formatUserFacingErrorCore(error, fallback) {
  const raw = normalizeLegacyMessage(rawErrorMessage(error))
  const status = httpStatus(error)
  if (raw) {
    const ingestionDiagnostic = parseIngestionErrorText(raw)
    if (ingestionDiagnostic) return formatDiagnosticText(ingestionDiagnostic)
    for (const [pattern, message] of KNOWN_ERROR_PATTERNS) {
      if (pattern.test(raw)) return message
    }
    const apiFallback = /^(?:请求失败|导出失败|下载失败|上传失败|导出预检失败)\s*\(\d{3}\)$/.test(raw)
    if (!apiFallback && isLocalizedMessage(raw)) return raw
  }
  if (error?.name === 'TimeoutError' || /请求超时|timed out|timeout/i.test(raw)) {
    return '请求超时，请稍后重试；如为提交操作，服务端可能已处理，请刷新确认结果后再重试。'
  }
  if (status === 504) {
    return '网关超时，服务端可能已处理，请稍后重试；如为提交操作，请刷新确认结果后再重试。'
  }
  if (error?.name === 'AbortError') return '操作已取消。'
  if (
    isNetworkFailure(error)
    || /failed to fetch|fetch failed|networkerror|load failed|network request failed|service unavailable/i.test(raw)
  ) {
    return '无法连接服务，请检查网络后重试。'
  }
  if (status !== null) {
    if (status === 400) return '请求内容无效，请检查填写内容后重试。'
    if (status === 401) return '登录状态已失效，请重新登录后重试。'
    if (status === 403) return '当前账号无权执行该操作，请联系管理员确认权限。'
    if (status === 404) return '请求的资源不存在或已被删除，请刷新后重试。'
    if (status === 409) return '当前数据状态已变化或存在冲突，请刷新后重试。'
    if (status === 410) return '请求的资源已失效，请刷新后重试。'
    if (status === 412) return '数据状态已变化，请刷新后重试。'
    if (status === 413) return '提交内容过大，请缩小文件或填写内容后重试。'
    if (status === 415) return '文件或内容格式不受支持，请检查后重试。'
    if (status === 422) return '请求参数或提交内容无效，请检查填写内容后重试。'
    if (status === 429) return '操作过于频繁，请稍后重试。'
    if (status === 501) return '服务端缺少所需依赖，请联系管理员配置后重试。'
    if (status >= 500) return '服务暂时不可用，请稍后重试；如持续失败，请联系管理员。'
    if (status >= 400) return '请求未能完成，请检查输入后重试；如持续失败，请联系管理员。'
  }
  return fallback
}

export function formatUserFacingError(error, options = {}) {
  const { prefix, fallback } = errorFormatOptions(options)
  const core = formatUserFacingErrorCore(error, fallback || USER_FACING_ERROR_FALLBACK)
  return withErrorPrefix(core, prefix)
}

function ownLabel(labels, key, fallback) {
  return key && Object.prototype.hasOwnProperty.call(labels, key) ? labels[key] : fallback
}

export function formatUserFacingStatus(status, fallback = UNKNOWN_STATUS_LABEL) {
  const key = typeof status === 'string' ? status.trim() : ''
  return ownLabel(USER_FACING_STATUS_LABELS, key, fallback)
}

export function formatUserFacingStage(stage, fallback = UNKNOWN_STAGE_LABEL) {
  const key = typeof stage === 'string' ? stage.trim() : ''
  return ownLabel(USER_FACING_STAGE_LABELS, key, fallback)
}

export function formatUserFacingStatusLabel(status, fallback = UNKNOWN_STATUS_LABEL) {
  return formatUserFacingStatus(status, fallback)
}

export function formatUserFacingStageLabel(stage, fallback = UNKNOWN_STAGE_LABEL) {
  return formatUserFacingStage(stage, fallback)
}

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

function rawErrorMessage(error) {
  if (typeof error === 'string') return error
  if (typeof error?.message === 'string') return error.message
  if (typeof error?.detail === 'string') return error.detail
  return ''
}

function statusNumber(value) {
  if (Number.isInteger(value)) return value
  if (typeof value === 'string' && /^\d{3}$/.test(value.trim())) return Number(value.trim())
  return null
}

function httpStatus(error) {
  const status = statusNumber(error?.status) ?? statusNumber(error?.statusCode)
  if (status !== null) return status
  const match = rawErrorMessage(error).match(
    /(?:请求失败|导出失败|下载失败|上传失败|导出预检失败) \((\d{3})\)/,
  )
  return match ? Number(match[1]) : null
}

function isLocalizedMessage(message) {
  return /[\u3400-\u9fff]/.test(message)
    && !/[A-Za-z]{3,}\s+[A-Za-z]{2,}\s+[A-Za-z]{2,}/.test(message)
    && !/Traceback|Exception|SyntaxError|TypeError|Internal Server Error|Error:|Stack trace/i.test(message)
}

function errorFormatOptions(options) {
  if (typeof options === 'string') return { prefix: '', fallback: options.trim() }
  if (!options || typeof options !== 'object') return { prefix: '', fallback: '' }
  return {
    prefix: typeof options.prefix === 'string' ? options.prefix.trim() : '',
    fallback: typeof options.fallback === 'string' ? options.fallback.trim() : '',
  }
}

function withErrorPrefix(message, prefix) {
  if (!prefix) return message
  if (message === prefix || message.startsWith(`${prefix}：`)) return message
  return `${prefix}：${message}`
}

function isNetworkFailure(error) {
  if (responseStatus(error) !== null || httpStatus(error) !== null) return false
  if (error?.name === 'TypeError') return true
  return /fetch|network|connection|offline|timeout/i.test(rawErrorMessage(error))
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
  if (status === 504) {
    return preview
      ? '导出预检超时，请稍后重试。'
      : '导出请求超时，服务端可能已生成导出，请刷新导出历史确认后再操作。'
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
  if (status === 504) {
    return '图谱入库提交超时，服务端可能已受理，请刷新处理记录确认后再提交。'
  }
  if (status !== null && status >= 500) {
    return '图谱入库失败：入图服务暂时不可用，请稍后重试；如持续失败，请联系管理员。'
  }
  if (isNetworkFailure(error)) {
    return '图谱入库失败：无法连接入图服务，请检查网络后重试。'
  }
  return '图谱入库失败：请稍后重试；如持续失败，请查看文档详情或处理记录中的诊断，或联系管理员。'
}
